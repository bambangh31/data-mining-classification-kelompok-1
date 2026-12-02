"""Check class weighting and threshold feasibility on the frozen UCI validation split."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import precision_recall_curve

from src.comparison import make_models
from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.week12 import choose_threshold


MODELS = ("NGBoost", "LightGBM", "TabPFN")


def metrics(name, configuration, labels, scores):
    threshold, _ = choose_threshold(labels, scores)
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    precision, recall = precision[:len(thresholds)], recall[:len(thresholds)]
    return {
        "model": name,
        "configuration": configuration,
        "threshold": threshold,
        **binary_metrics(labels, scores, threshold),
        "max_precision_at_recall_08": float(precision[recall >= .8].max()),
        "thresholds_with_precision_and_recall_over_08": int(np.count_nonzero((precision > .8) & (recall > .8))),
    }


def run(archive_path, data, output):
    with ZipFile(archive_path) as archive:
        adapter = joblib.load(BytesIO(archive.read("models/feature_adapter.joblib")))
        train = sparse.load_npz(data / "X_train.npz").astype(np.float32)
        validation = sparse.load_npz(data / "X_validation.npz").astype(np.float32)
        y_train = pd.read_csv(data / "y_train.csv").target.to_numpy()
        y_val = pd.read_csv(data / "y_validation.csv").target.to_numpy()
        patient_sets = [set(pd.read_csv(data / f"ids_{split}.csv", dtype=str).patient_nbr)
                        for split in ("train", "validation")]
        if patient_sets[0] & patient_sets[1] or train.shape[0] != len(y_train) or validation.shape[0] != len(y_val):
            raise ValueError("Invalid UCI partitions.")

        rows = []
        for name in MODELS:
            reference = pd.read_csv(
                BytesIO(archive.read(f"models/validation_predictions_{name}.csv")),
                float_precision="round_trip",
            )
            if not np.array_equal(reference.y_true.to_numpy(), y_val):
                raise ValueError(f"Validation labels differ for {name}.")
            dtype = np.float32 if name == "TabPFN" else np.float64
            rows.append(metrics(name, "colab_reference", y_val, reference.probability.to_numpy(dtype=dtype)))

    models = make_models(device="cpu")
    positive_weight = float(np.sqrt((y_train == 0).sum() / (y_train == 1).sum()))
    sample_weight = np.where(y_train == 1, positive_weight, 1.0)
    inputs = {
        "NGBoost": (adapter.transform(train).astype(np.float32), adapter.transform(validation).astype(np.float32)),
        "LightGBM": (train, validation),
    }
    for name, (train_features, val_features) in inputs.items():
        print(f"Training {name} with positive class weight {positive_weight:.4f}", flush=True)
        model = models[name]
        model.fit(train_features, y_train, sample_weight=sample_weight)
        row = metrics(name, "sqrt_class_weight", y_val, positive_probability(model, val_features))
        rows.append(row)
        print(f"{name}: F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "archive_sha256": sha256(archive_path.read_bytes()).hexdigest(),
        "training_rows": len(y_train),
        "validation_rows": len(y_val),
        "positive_training_weight": positive_weight,
        "negative_training_weight": 1.0,
        "threshold_selection": "Maximum validation F1; also checked every distinct score cutoff for the joint target.",
        "test_evaluated": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Trusted export of the existing Colab run.")
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/readmission-class-weights")
    args = parser.parse_args()
    run(args.archive, args.data, args.output)
