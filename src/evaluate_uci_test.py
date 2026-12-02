"""Score NGBoost, LightGBM, and TabPFN with frozen Colab validation thresholds."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import auc, precision_recall_curve

from src.comparison import MODELS as ARCHIVE_MODELS
from src.mining import binary_metrics, positive_probability
from src.week12 import choose_threshold


ARTIFACTS = {
    "Dummy_prior": "Dummy_prior.joblib",
    "NGBoost": "NGBoost.joblib",
    "LightGBM": "LightGBM.joblib",
    "TabPFN": "TabPFN.tabpfn_fit",
}
REPORTED_MODELS = ("NGBoost", "LightGBM", "TabPFN")


def freeze(archive, data, output):
    experiment = json.loads(archive.read("experiment.json"))
    meta = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    if experiment["preprocessing"] != meta or experiment["evaluation_set"] != "validation":
        raise ValueError("Preprocessing harus cocok dengan eksperimen validation Colab.")
    if experiment["status"] != "completed" or experiment["test_evaluated"]:
        raise ValueError("Diperlukan arsip Colab empat model yang selesai pada validation.")

    patients, counts = {}, {}
    for split in ("train", "validation", "test"):
        ids = pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        if ids.patient_nbr.isna().any():
            raise ValueError(f"ID pasien kosong pada {split}.")
        patients[split] = set(ids.patient_nbr)
        counts[split] = {"rows": len(ids), "patients": len(patients[split])}
        if any(counts[split][key] != meta["splits"][split][key] for key in counts[split]):
            raise ValueError(f"Jumlah kunjungan atau pasien berbeda dari metadata pada {split}.")
    overlap = {f"{a}/{b}": len(patients[a] & patients[b]) for a, b in combinations(patients, 2)}
    if any(overlap.values()):
        raise ValueError(f"ID pasien tumpang tindih: {overlap}")
    ledger_bytes = archive.read("validation_threshold_metrics.csv")
    ledger = pd.read_csv(BytesIO(ledger_bytes), float_precision="round_trip").set_index("model")
    if tuple(ledger.index) != ARCHIVE_MODELS or set(ledger["set"]) != {"validation"}:
        raise ValueError("Tabel ambang harus memuat empat model validation.")
    y_val = pd.read_csv(data / "y_validation.csv").target.to_numpy()
    references = {}
    for name in ARCHIVE_MODELS:
        reference = pd.read_csv(
            BytesIO(archive.read(f"models/validation_predictions_{name}.csv")),
            float_precision="round_trip",
        )
        if not np.array_equal(reference.y_true, y_val):
            raise ValueError(f"Label validation berbeda untuk {name}.")
        dtype = np.float32 if name == "TabPFN" else np.float64
        references[name] = reference.probability.to_numpy(dtype=dtype)
        selected = 0.5 if name == "Dummy_prior" else choose_threshold(y_val, references[name])[0]
        if selected != ledger.at[name, "threshold"]:
            raise ValueError(f"Ambang arsip berbeda dari ambang validation untuk {name}.")

    protocol = {
        "source_archive_sha256": sha256(Path(archive.filename).read_bytes()).hexdigest(),
        "validation_thresholds_sha256": sha256(ledger_bytes).hexdigest(),
        "model_sha256": {name: sha256(archive.read(f"models/{filename}")).hexdigest()
                         for name, filename in ARTIFACTS.items()},
        "adapter_sha256": sha256(archive.read("models/feature_adapter.joblib")).hexdigest(),
        "thresholds": ledger.threshold.to_dict(),
        "split_counts": counts,
        "patient_overlap": overlap,
        "historical_test_reuse": "Week 12 previously evaluated the UCI test partition.",
    }
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen_protocol.json"
    if frozen.exists():
        if json.loads(frozen.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Protokol output berbeda. Gunakan direktori output baru.")
    else:
        frozen.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return protocol, references


def load_tabpfn(archive, device):
    from tabpfn.model_loading import get_cache_dir, load_fitted_tabpfn_model

    contents = archive.read("models/TabPFN.tabpfn_fit")
    with TemporaryDirectory() as tmp, ZipFile(BytesIO(contents)) as original:
        portable = Path(tmp) / ARTIFACTS["TabPFN"]
        with ZipFile(portable, "w") as repacked:
            for member in original.namelist():
                payload = original.read(member)
                if member == "init_params.json":
                    params = json.loads(payload)
                    # The archive records a local path from the original Colab runtime.
                    params["model_path"] = str(get_cache_dir() / Path(params["model_path"]).name)
                    payload = json.dumps(params)
                repacked.writestr(member, payload)
        return load_fitted_tabpfn_model(portable, device=device)


def evaluate(source, data, output, names, device):
    with ZipFile(source) as archive:
        protocol, references = freeze(archive, data, output)
        x_val = sparse.load_npz(data / "X_validation.npz").astype(np.float32)
        x_test = sparse.load_npz(data / "X_test.npz").astype(np.float32)
        y_test = pd.read_csv(data / "y_test.csv").target.to_numpy()
        if x_test.shape != (len(y_test), x_val.shape[1]) or len(y_test) != protocol["split_counts"]["test"]["rows"]:
            raise ValueError("Fitur, label, dan ID test harus sejajar.")
        adapter = joblib.load(BytesIO(archive.read("models/feature_adapter.joblib")))
        for name in names:
            metrics_file = output / f"test_metrics_{name}.csv"
            if metrics_file.exists():
                print(f"{name}: metrik telah tersimpan.", flush=True)
                continue
            threshold = protocol["thresholds"][name]
            if name == "TabPFN":
                print("TabPFN: memuat artefak dan memeriksa satu batch validation.", flush=True)
                model = load_tabpfn(archive, device)
                config = json.loads(archive.read("experiment.json"))
                batch_size = config["tabpfn_prediction_batch_size"]
                val = adapter.transform(x_val[:batch_size]).astype(np.float32)
                actual = positive_probability(model, val)
                # CUDA kernels and precision can differ across GPU models.
                np.testing.assert_allclose(actual, references[name][:batch_size], atol=0.01, rtol=0.05)
                features = adapter.transform(x_test).astype(np.float32)
                batches = []
                for start in range(0, x_test.shape[0], batch_size):
                    batches.append(positive_probability(model, features[start:start + batch_size]))
                    print(f"TabPFN test {min(start + batch_size, x_test.shape[0])}/{x_test.shape[0]}", flush=True)
                probability = np.concatenate(batches)
            else:
                model = joblib.load(BytesIO(archive.read(f"models/{ARTIFACTS[name]}")))
                if name == "NGBoost":
                    val = adapter.transform(x_val).astype(np.float32)
                    features = adapter.transform(x_test).astype(np.float32)
                else:
                    val, features = x_val, x_test
                np.testing.assert_allclose(positive_probability(model, val), references[name], atol=1e-7, rtol=1e-6)
                probability = positive_probability(model, features)
            metrics = binary_metrics(y_test, probability, threshold)
            precision, recall, _ = precision_recall_curve(y_test, probability)
            row = {"model": name, "set": "test", "threshold": threshold, **metrics,
                   "pr_auc": auc(recall, precision)}
            pd.DataFrame([row]).to_csv(metrics_file, index=False)
            print(f"{name}: F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}", flush=True)

    tables = [pd.read_csv(output / f"test_metrics_{name}.csv", float_precision="round_trip")
              for name in REPORTED_MODELS if (output / f"test_metrics_{name}.csv").exists()]
    pd.concat(tables, ignore_index=True).to_csv(output / "test_metrics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Trusted export from the saved Colab run.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=REPORTED_MODELS, default=REPORTED_MODELS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    evaluate(args.archive, args.data, args.output, args.models, args.device)


if __name__ == "__main__":
    main()
