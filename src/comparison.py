"""Baseline prior, NGBoost, LightGBM dan TabPFN + ROS pada validation pasien terpisah."""

import argparse
import json
import os
import time
from importlib.metadata import PackageNotFoundError, version

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from scipy import sparse
from sklearn.model_selection import train_test_split

from src.mining import binary_metrics, make_feature_adapter, positive_probability
from src.preprocess import ROOT, write_json
from src.profile_data import md_table
from src.revision import class_counts
from src.week12 import choose_threshold


MODELS = ("Dummy_prior", "NGBoost", "LightGBM", "TabPFN")
TABPFN_VERSIONS = ("v2", "v3.5", "v3.5-fast")


def make_models(seed=42, device="auto", model_path=None, tabpfn_version="v2", tabpfn_estimators=4):
    from lightgbm import LGBMClassifier
    from ngboost import NGBClassifier
    from ngboost.distns import Bernoulli
    from sklearn.dummy import DummyClassifier
    from sklearn.tree import DecisionTreeRegressor
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    # Runner otomatis tidak membuka login browser interaktif.
    os.environ.setdefault("TABPFN_NO_BROWSER", "1")
    if tabpfn_version not in TABPFN_VERSIONS or tabpfn_estimators < 1:
        raise ValueError("Versi TabPFN tidak didukung atau jumlah estimator kurang dari 1.")
    options = {"device": device, "random_state": seed, "n_estimators": tabpfn_estimators,
               "inference_config": {"SUBSAMPLE_SAMPLES": None},
               "memory_saving_mode": "auto", "fit_mode": "fit_preprocessors"}
    if model_path is not None:
        options["model_path"] = str(model_path)
    return {
        "Dummy_prior": DummyClassifier(strategy="prior"),
        "NGBoost": NGBClassifier(
            Dist=Bernoulli,
            Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=seed),
            n_estimators=150, learning_rate=.03, minibatch_frac=.75,
            random_state=seed, verbose=False),
        "LightGBM": LGBMClassifier(
            objective="binary", n_estimators=500, learning_rate=.03,
            num_leaves=31, min_child_samples=40, colsample_bytree=.9,
            reg_lambda=1., random_state=seed, n_jobs=2, verbosity=-1),
        "TabPFN": (TabPFNClassifier(**options) if model_path is not None else
                   TabPFNClassifier.create_default_for_version(ModelVersion(tabpfn_version), **options)),
    }


def prepare_tabpfn(x, y, seed=42, train_limit=None, *, sampling_strategy="minority"):
    """Batas opsional sebelum ROS; indeks mengacu ke train asli, tidak ke validation."""
    indices = np.arange(len(y))
    if train_limit is not None:
        if train_limit < 4:
            raise ValueError("tabpfn_train_limit minimal 4, atau None untuk seluruh train.")
        if train_limit < len(y):
            indices, _ = train_test_split(indices, train_size=train_limit,
                                          stratify=y, random_state=seed)
    sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=seed)
    features, labels = sampler.fit_resample(x[indices], y[indices])
    return features, labels, indices, sampler


def predict_tabpfn(model, features, batch_size=256):
    if batch_size < 1:
        raise ValueError("Ukuran batch prediksi harus minimal 1.")
    probabilities = []
    batches = (len(features) + batch_size - 1) // batch_size
    for batch, start in enumerate(range(0, len(features), batch_size), start=1):
        probabilities.append(positive_probability(model, features[start:start + batch_size]))
        if batch == 1 or batch % 10 == 0 or batch == batches:
            print(f"TabPFN prediksi validation: batch {batch}/{batches}", flush=True)
    return np.concatenate(probabilities)


def verify_full_tabpfn_train(model, expected_rows):
    """Tolak klaim full-train jika ada sampling internal atau baris hilang."""
    config = model.get_inference_config()
    if config.SUBSAMPLE_SAMPLES is not None:
        raise ValueError("TabPFN mengaktifkan subsampling internal; eksperimen full-train ditolak.")
    if model.n_train_samples_ != expected_rows:
        raise ValueError("Jumlah baris fit TabPFN tidak sama dengan seluruh train hasil ROS.")
    row_indices = model.ensemble_preprocessor_.subsample_row_indices
    sizes = []
    if row_indices is not None:
        for indices in row_indices:
            if indices is None:
                sizes.append(expected_rows)
            else:
                indices = np.asarray(indices)
                if (indices.ndim != 1 or len(indices) != expected_rows
                        or not np.array_equal(np.sort(indices), np.arange(expected_rows))):
                    raise ValueError("Anggota ensemble TabPFN hanya menerima subset train.")
                sizes.append(len(indices))
    return {"verified": True, "fitted_rows": int(model.n_train_samples_),
            "internal_subsample_samples": None,
            "member_row_counts": sizes or [expected_rows] * len(model.ensemble_preprocessor_.configs),
            "checkpoint_max_samples": int(config.MAX_NUMBER_OF_SAMPLES)}


def run(data, output, seed=42, device="auto", tabpfn_train_limit=500, model_path=None,
        tabpfn_version="v2", tabpfn_estimators=4, tabpfn_prediction_batch_size=256,
        require_full_train=False):
    if require_full_train and tabpfn_train_limit is not None:
        raise ValueError("Full-train memerlukan tabpfn_train_limit=None; subset tidak diizinkan.")
    if tabpfn_prediction_batch_size < 1:
        raise ValueError("Ukuran batch prediksi harus minimal 1.")
    if (output / "experiment.json").exists() or (output / "progress.json").exists():
        raise FileExistsError(f"Output eksperimen sudah ada: {output}. Gunakan lokasi output baru.")
    meta = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    if meta["target_mode"] != "binary":
        raise ValueError("Perbandingan ini membutuhkan target binary.")
    matrices, targets, patients = {}, {}, {}
    for split in ("train", "validation"):
        matrices[split] = sparse.load_npz(data / f"X_{split}.npz").astype(np.float32)
        targets[split] = pd.read_csv(data / f"y_{split}.csv").target.to_numpy()
        ids = pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        if len(ids) != len(targets[split]) or matrices[split].shape[0] != len(ids):
            raise ValueError("X, y dan ID tidak sejajar.")
        if ids.patient_nbr.isna().any() or set(np.unique(targets[split])) != {0, 1}:
            raise ValueError("ID pasien harus lengkap dan setiap split harus memiliki kelas 0/1.")
        patients[split] = set(ids.patient_nbr)
    if patients["train"] & patients["validation"]:
        raise ValueError("Pasien overlap train/validation.")
    if matrices["train"].shape[1] != matrices["validation"].shape[1]:
        raise ValueError("Jumlah fitur antarset berbeda.")

    adapter = make_feature_adapter(matrices["train"], seed=seed)
    dense = {split: adapter.transform(x).astype(np.float32) for split, x in matrices.items()}
    y_train, y_val = targets["train"], targets["validation"]
    x_ros, y_ros, indices, sampler = prepare_tabpfn(
        dense["train"], y_train, seed, tabpfn_train_limit)
    models = make_models(seed, device, model_path, tabpfn_version, tabpfn_estimators)
    if tuple(models) != MODELS:
        raise ValueError("Eksperimen harus memuat tepat empat model yang ditentukan.")
    output.mkdir(parents=True, exist_ok=True)
    # Simpan artefak di dalam output agar setiap lokasi eksperimen berdiri sendiri.
    model_dir = output / "models"
    model_dir.mkdir(exist_ok=True)
    joblib.dump(adapter, model_dir / "feature_adapter.joblib")
    joblib.dump(sampler, model_dir / "tabpfn_oversampler.joblib")
    np.save(model_dir / "tabpfn_original_train_indices.npy", indices[sampler.sample_indices_])
    details, rows, threshold_rows = {}, [], []
    for name, model in models.items():
        representation = "SVD + scaling" if name in ("NGBoost", "TabPFN") else "preprocessed sparse"
        train = dense["train"] if name == "NGBoost" else matrices["train"]
        validation = dense["validation"] if name in ("NGBoost", "TabPFN") else matrices["validation"]
        labels = y_train
        if name == "TabPFN":
            train, labels = x_ros, y_ros
        print(f"Training {name}: {len(labels):,} baris; {representation}", flush=True)
        info = {"training_rows": len(labels), "train_class_counts": class_counts(labels),
                "representation": representation, "oversampled": name == "TabPFN",
                "parameters": json.loads(json.dumps(model.get_params(), default=repr))}
        if name == "TabPFN" and device == "cuda":
            import torch
            if torch.cuda.is_available():
                try:
                    torch.cuda.reset_peak_memory_stats()
                    free, total = torch.cuda.mem_get_info()
                    info["gpu"] = {"name": torch.cuda.get_device_name(),
                                   "free_bytes_before_fit": int(free), "total_bytes": int(total)}
                except Exception as error:
                    info["gpu_diagnostics_error"] = f"{type(error).__name__}: {error}"
        start = time.perf_counter()
        try:
            model.fit(train, labels)
            if name == "TabPFN" and require_full_train:
                info["full_train_audit"] = verify_full_tabpfn_train(model, len(labels))
            probability = (predict_tabpfn(model, validation, tabpfn_prediction_batch_size) if name == "TabPFN" else
                           positive_probability(model, validation))
            scores = binary_metrics(y_val, probability)
            cutoff, candidates = (.5, 0) if name == "Dummy_prior" else choose_threshold(y_val, probability)
            # Gunakan format persistensi resmi TabPFN, bukan pickle estimator PyTorch.
            if name == "TabPFN":
                from tabpfn.model_loading import save_fitted_tabpfn_model
                save_fitted_tabpfn_model(model, model_dir / "TabPFN.tabpfn_fit")
            else:
                joblib.dump(model, model_dir / f"{name}.joblib")
            pd.DataFrame({"y_true": y_val, "probability": probability,
                          "y_pred": (probability >= .5).astype(int)}).to_csv(
                              model_dir / f"validation_predictions_{name}.csv", index=False)
            info.update(status="completed", metrics=scores, selected_threshold=cutoff,
                        threshold_candidates=candidates)
            rows.append({"model": name, "status": "completed", "set": "validation", "threshold": .5, **scores})
            threshold_rows.append({"model": name, "set": "validation", "threshold": cutoff,
                                   **binary_metrics(y_val, probability, cutoff)})
            print(f"{name}: ROC-AUC={scores['roc_auc']:.4f}, AP={scores['average_precision']:.4f}, F1={scores['f1']:.4f}", flush=True)
        except Exception as error:
            # Kegagalan bobot/perangkat tidak boleh berubah menjadi skor model palsu.
            info.update(status="failed", error=f"{type(error).__name__}: {error}")
            if name == "TabPFN" and "out of memory" in str(error).lower():
                info["failure_kind"] = "out_of_memory"
                info["next_step"] = ("Coba GPU dengan memori lebih besar atau batch prediksi lebih kecil. "
                                     "Runner tidak mengurangi train dan tidak beralih ke CPU secara otomatis.")
            rows.append({"model": name, "status": "failed", "set": "validation", "threshold": .5})
            print(f"{name} GAGAL: {info['error']}", flush=True)
        info["seconds_fit_and_predict_and_save"] = time.perf_counter() - start
        if "gpu" in info:
            try:
                info["gpu"]["peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
                info["gpu"]["peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
            except Exception as error:
                info["gpu_diagnostics_error"] = f"{type(error).__name__}: {error}"
        details[name] = info
        write_json(output / "progress.json", details)

    table = pd.DataFrame(rows)
    table.to_csv(output / "validation_metrics.csv", index=False)
    threshold_table = pd.DataFrame(threshold_rows)
    threshold_table.to_csv(output / "validation_threshold_metrics.csv", index=False)
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "ngboost", "lightgbm", "tabpfn", "torch", "imbalanced-learn"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    experiment = {
        "stage": "four-model comparison", "seed": seed, "evaluation_set": "validation",
        "status": "completed" if all(row["status"] == "completed" for row in rows) else "incomplete",
        "test_evaluated": False, "threshold": .5, "primary_ranking_metric": "roc_auc",
        "secondary_ranking_metric": "average_precision", "preprocessing": meta,
        "tabpfn_checkpoint": str(model_path) if model_path is not None else f"TabPFN {tabpfn_version} default classifier",
        "tabpfn_estimators": tabpfn_estimators,
        "tabpfn_prediction_batch_size": tabpfn_prediction_batch_size,
        "tabpfn_full_train_required": require_full_train,
        "tabpfn_internal_subsampling_requested": None,
        "feature_adapter": {"fit_on": "original train only", "components": dense["train"].shape[1]},
        "oversampling": {"model": "TabPFN", "method": "RandomOverSampler", "fit_on": "train only",
                         "original_train_rows": len(y_train), "selected_train_rows": len(indices),
                         "train_subset_used": len(indices) < len(y_train),
                         "train_limit_before_oversampling": tabpfn_train_limit,
                         "before": class_counts(y_train[indices]), "after": class_counts(y_ros),
                         "validation_resampled": False, "test_resampled": False},
        "threshold_selection": {"selected_on": "validation", "rule": "maximum positive-class F1; highest cutoff on ties",
                                "independent_evaluation": False, "baseline_threshold": .5},
        "experiments": details, "versions": packages,
    }
    write_json(output / "experiment.json", experiment)
    display = table.reindex(columns=["model", "status", "accuracy", "balanced_accuracy", "roc_auc",
                                     "average_precision", "precision", "recall", "f1"])
    for column in display.columns[2:]:
        display[column] = display[column].map(lambda value: f"{value:.4f}" if pd.notna(value) else "belum tersedia")
    report = ["# Perbandingan empat model", "",
              "Model: Baseline prior (Dummy_prior), NGBoost, LightGBM, dan TabPFN + RandomOverSampler. "
              "Rotation Forest diganti dalam eksperimen aktif ini. Evaluasi pada validation dengan pasien "
              "terpisah; runner tidak membaca fitur/target test.", "", md_table(display), "",
              "Tabel memakai ambang 0,5. ROC-AUC menjadi metrik ranking utama; AP, precision, recall dan F1 "
              "tetap dilaporkan karena kelas positif jarang. Target 0,8–0,9 adalah sasaran ROC-AUC, "
              "bukan hasil yang dijamin. Accuracy tinggi baseline dapat disertai recall nol.", "",
              "LightGBM dan baseline memakai seluruh fitur sparse hasil preprocessing. NGBoost dan TabPFN "
              "memakai SVD + scaling yang di-fit pada train asli. Ini membandingkan pipeline; "
              "representasi fitur berbeda sehingga bukan isolasi pengaruh algoritma saja.", "",
              f"TabPFN: {len(indices):,} dari {len(y_train):,} baris train asli dipilih sebelum ROS; "
              f"sesudah ROS menjadi {len(y_ros):,} baris, distribusi {class_counts(y_ros)}. "
              "Pembatasan train, jika digunakan, adalah subset terstratifikasi dengan seed tetap "
              "dan perlu dipertimbangkan saat membandingkan model yang memakai seluruh train. "
              "Validation tidak di-resample. Probabilitas setelah ROS belum dikalibrasi ulang.", "",
              f"Checkpoint: TabPFN {tabpfn_version}, {tabpfn_estimators} estimator; "
              f"ukuran batch validation {tabpfn_prediction_batch_size}. "
              f"Mode seluruh train diwajibkan: {require_full_train}. "
              "Batch validation hanya membagi prediksi untuk menghemat memori, tidak mengurangi train. "
              "Pada mode full-train, jumlah baris fit dan sampling internal diperiksa sebelum skor diterima.", "",
              "Ambang F1 dipilih pada validation dan disimpan di validation_threshold_metrics.csv. "
              "Skor pada ambang terpilih memakai data yang sama dengan pemilihan sehingga optimistis, "
              "bukan estimasi uji independen. Test proyek pernah dipakai pada eksperimen historis.", "",
              f"Status eksperimen: **{experiment['status']}**. Model gagal tidak mempunyai skor.", ""]
    if not threshold_table.empty:
        threshold_view = threshold_table[["model", "threshold", "precision", "recall", "f1"]].copy()
        for column in threshold_view.columns[1:]:
            threshold_view[column] = threshold_view[column].map(lambda value: f"{value:.6f}")
        report += ["## Ambang F1 yang dipilih pada validation", "", md_table(threshold_view), "",
                   "Tabel ini menggunakan validation yang juga dipakai memilih ambang; "
                   "hasilnya bukan estimasi uji independen. AP dan ROC-AUC tidak berubah karena pemilihan ambang.", ""]
    for name, info in details.items():
        if info["status"] == "failed":
            report += [f"## {name} belum selesai", "", info["error"], ""]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=type(ROOT), default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=type(ROOT), default=ROOT / "results/four-models")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    train_options = parser.add_mutually_exclusive_group()
    train_options.add_argument("--tabpfn-train-limit", type=int, default=500,
                        help="Batas subset train TabPFN sebelum ROS; default 500 untuk CPU. Mengubah cakupan perbandingan.")
    train_options.add_argument("--tabpfn-full-train", action="store_true",
                               help="Gunakan seluruh train sebelum ROS dan verifikasi tidak ada subsampling internal.")
    parser.add_argument("--tabpfn-version", choices=TABPFN_VERSIONS, default="v2")
    parser.add_argument("--tabpfn-estimators", type=int, default=4)
    parser.add_argument("--tabpfn-prediction-batch-size", type=int, default=256)
    parser.add_argument("--tabpfn-model-path", type=type(ROOT), default=None,
                        help="Checkpoint lokal opsional; default mekanisme bobot resmi TabPFN.")
    args = parser.parse_args()
    table = run(args.data, args.output, args.seed, args.device,
                None if args.tabpfn_full_train else args.tabpfn_train_limit,
                args.tabpfn_model_path, args.tabpfn_version, args.tabpfn_estimators,
                args.tabpfn_prediction_batch_size, require_full_train=args.tabpfn_full_train)
    if (table.status != "completed").any():
        raise SystemExit("Eksperimen belum lengkap; lihat report.md untuk model yang gagal.")


if __name__ == "__main__":
    main()
