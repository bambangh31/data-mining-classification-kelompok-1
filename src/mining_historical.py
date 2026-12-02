"""Reproduksi historis Week 11: NGBoost/Rotation Forest, validation saja."""

import argparse
import json
import time
import warnings
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.tree import DecisionTreeRegressor

from src.mining import (binary_metrics, calibration_bins, make_feature_adapter,
                        plt, positive_probability)
from src.preprocess import ROOT, write_json
from src.profile_data import md_table


def make_models(seed=42):
    """Factory historis Week 11/12; model aktif ada di src.comparison.make_models."""
    # Import saat training agar tes metrik/adapter tidak memuat numba.
    from aeon.classification.sklearn import RotationForestClassifier
    from ngboost import NGBClassifier
    from ngboost.distns import Bernoulli
    return {
        "Dummy_prior": DummyClassifier(strategy="prior"),
        "NGBoost": NGBClassifier(Dist=Bernoulli,
            Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=seed),
            n_estimators=150, learning_rate=0.03, minibatch_frac=0.75,
            random_state=seed, verbose=False),
        "Rotation_Forest": RotationForestClassifier(n_estimators=20, n_jobs=2, random_state=seed),
    }



def run(data_dir, output, seed=42):
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    if meta["target_mode"] != "binary":
        raise ValueError("Percobaan week 11 menggunakan target binary. Buat preprocessing binary terlebih dahulu.")
    x_train = sparse.load_npz(data_dir / "X_train.npz")
    x_val = sparse.load_npz(data_dir / "X_validation.npz")
    y_train = pd.read_csv(data_dir / "y_train.csv").target.to_numpy()
    y_val = pd.read_csv(data_dir / "y_validation.csv").target.to_numpy()
    if set(np.unique(y_train)) != {0, 1}:
        raise ValueError("Train harus memuat label biner 0 dan 1.")
    train_ids = pd.read_csv(data_dir / "ids_train.csv", dtype=str)
    val_ids = pd.read_csv(data_dir / "ids_validation.csv", dtype=str)
    if set(train_ids.patient_nbr) & set(val_ids.patient_nbr):
        raise ValueError("Pasien overlap train/validation.")
    if x_train.shape[0] != len(y_train) or x_val.shape[0] != len(y_val) or x_train.shape[1] != x_val.shape[1]:
        raise ValueError("Dimensi X/y tidak konsisten.")
    if len(train_ids) != len(y_train) or len(val_ids) != len(y_val):
        raise ValueError("Metadata ID dan target tidak sejajar.")
    print("Fit adapter SVD 32 + scaling pada train...", flush=True)
    adapter = make_feature_adapter(x_train, seed=seed)
    x_train = adapter.transform(x_train).astype(np.float32)
    x_val = adapter.transform(x_val).astype(np.float32)
    models = make_models(seed)
    output.mkdir(parents=True, exist_ok=True)
    model_dir = data_dir / "models_paper"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(adapter, model_dir / "feature_adapter.joblib")
    rows, details = [], {}
    calibration = []
    for name, model in models.items():
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_train, y_train)
        if any(issubclass(item.category, ConvergenceWarning) for item in caught):
            raise RuntimeError(f"{name} belum konvergen; jangan gunakan hasilnya sebagai hasil final.")
        joblib.dump(model, model_dir / f"{name}.joblib")
        probability = positive_probability(model, x_val)
        scores = binary_metrics(y_val, probability)
        rows.append({"model": name, "set": "validation", **scores})
        params = json.loads(json.dumps(model.get_params(), default=repr))
        details[name] = {"parameters": params, "seconds_fit_and_predict": time.perf_counter() - start,
                         "warnings": [str(item.message) for item in caught], "metrics": scores}
        calibration.extend({"model": name, **row} for row in calibration_bins(y_val, probability))
        pd.DataFrame({"y_true": y_val, "probability": probability,
                      "y_pred": (probability >= 0.5).astype(int)}).to_csv(model_dir / f"validation_predictions_{name}.csv", index=False)
        joblib.dump(model, model_dir / f"{name}.joblib")
        print(f"{name}: AP={scores['average_precision']:.4f}, F1={scores['f1']:.4f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "validation_metrics.csv", index=False)
    calibration_table = pd.DataFrame(calibration)
    calibration_table.to_csv(output / "validation_calibration.csv", index=False)
    write_json(output / "experiment.json", {
        "stage": "week-11 initial experiment", "evaluation_set": "validation", "test_evaluated": False,
        "seed": seed, "threshold": 0.5, "threshold_tuned": False,
        "raw_csv_sha256": meta["raw_csv_sha256"], "preprocessing": meta,
        "primary_ranking_metric": "average_precision", "experiments": details,
        "algorithm_revision": "NGBoost and Rotation Forest; prior LR/RF run archived",
        "versions": {package: version(package) for package in ["numpy", "pandas", "scipy", "scikit-learn", "ngboost", "aeon"]},
        "feature_adapter": {"method": "TruncatedSVD + StandardScaler, fit train only",
                            "components": int(x_train.shape[1]), "random_state": seed,
                            "explained_variance_ratio_sum": float(adapter[0].explained_variance_ratio_.sum())},
        "class_reweighting": False, "probability_calibration_fitted": False,
    })
    display = table[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier_score", "log_loss"]].copy()
    for col in display.columns[1:]:
        display[col] = display[col].map(lambda value: f"{value:.4f}")
    best = table.loc[table.average_precision.idxmax(), "model"]
    report = ["# Percobaan awal week 11", "", "Evaluasi pada validation; tidak membaca X_test/y_test.", "",
              md_table(display), "", "## Interpretasi", "",
              f"- Average precision tertinggi pada percobaan ini: **{best}**.",
              f"- Prevalensi kelas positif validation: {y_val.mean():.4f}; ini acuan AP prediktor skor konstan.",
              "- Dummy mayoritas dapat memiliki akurasi tinggi sambil tidak mengenali kasus positif.",
              "- Threshold 0,5 tetap; tidak ada class weighting atau oversampling. Baca precision/recall bersama.",
              "- Dummy_prior memprediksi probabilitas prevalensi train, bukan selalu probabilitas nol.",
              "- Kedua algoritma memakai adapter SVD 32 komponen + scaling yang sama, di-fit hanya pada train.",
              "- Brier score dan log loss lebih kecil lebih baik; model probabilistik tidak otomatis terkalibrasi.",
              "- Hasil LR/RF lama menggunakan representasi dan pembobotan berbeda; bukan perbandingan terkontrol dengan eksperimen ini.",
              "- Average precision adalah ringkasan kurva precision-recall, bukan integrasi trapezoid PR-AUC.",
              "- Skor ini dari satu split dan konfigurasi awal, bukan hasil tuning, CV atau uji final.",
              "- Week 12 dapat menambah validasi berbasis pasien, tuning dan analisis kesalahan; test tetap disimpan.", "",
              "![Confusion matrix validation](validation_confusion_matrices.png)", ""]
    report += ["![Kurva kalibrasi validation](validation_calibration.png)", ""]
    (output / "report.md").write_text("\n".join(report), encoding="utf-8")
    fig, axes = plt.subplots(1, len(rows), figsize=(12, 3.8), layout="constrained")
    for ax, row in zip(axes, rows):
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, f"{count:,}", ha="center", va="center",
                    color="white" if count > matrix.max() / 2 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Lainnya", "<30"], yticklabels=["Lainnya", "<30"],
               title=row["model"].replace("_", " "), xlabel="Prediksi", ylabel="Aktual")
    fig.savefig(output / "validation_confusion_matrices.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4.5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Kalibrasi ideal")
    for name, group in calibration_table.groupby("model", sort=False):
        ax.plot(group.mean_probability, group.positive_fraction, marker="o", label=name.replace("_", " "))
    ax.set(xlabel="Rata-rata probabilitas (bin)", ylabel="Proporsi positif aktual", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
    fig.savefig(output / "validation_calibration.png", dpi=160)
    plt.close(fig)
    return table



def historical_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=type(ROOT), default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=type(ROOT), default=ROOT / "results/week-11")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run(args.data, args.output, args.seed)



if __name__ == "__main__":
    historical_main()
