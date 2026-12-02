"""Evaluate two threshold-selection rules with patient-grouped validation folds."""

import argparse
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from src.cirrhosis_diabetes_readmission import balanced_threshold
from src.preprocess import ROOT, write_json
from src.readmission_class_weights import MODELS
from src.week12 import choose_threshold, sha


def load_validation_scores(archive_path: Path, data: Path):
    labels = pd.read_csv(data / "y_validation.csv")["target"].to_numpy()
    identifiers = pd.read_csv(data / "ids_validation.csv", dtype=str)
    train_patients = set(pd.read_csv(data / "ids_train.csv", dtype=str)["patient_nbr"])
    patients = identifiers["patient_nbr"]
    if (len(labels) != len(identifiers) or patients.isna().any()
            or identifiers["encounter_id"].duplicated().any() or train_patients.intersection(patients)):
        raise ValueError("The archived validation predictions require disjoint patient partitions.")

    scores = {}
    with ZipFile(archive_path) as archive:
        for model in MODELS:
            prediction_file = f"models/validation_predictions_{model}.csv"
            predictions = pd.read_csv(BytesIO(archive.read(prediction_file)), float_precision="round_trip")
            if not np.array_equal(labels, predictions["y_true"]):
                raise ValueError(f"Validation targets differ from the saved scores for {model}.")
            scores[model] = predictions["probability"].to_numpy()
    return labels, patients, scores


def run(archive_path: Path, data: Path, output: Path):
    labels, patients, archived_scores = load_validation_scores(archive_path, data)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = list(splitter.split(labels, labels, patients))
    if any(set(patients.iloc[fit]) & set(patients.iloc[holdout]) for fit, holdout in folds):
        raise ValueError("Patient overlap in validation folds.")

    rules = {"max_f1": lambda y, p: choose_threshold(y, p)[0],
             "max_min_precision_recall": balanced_threshold}
    metrics, cutoffs = [], []
    for model, scores in archived_scores.items():
        for name, select_threshold in rules.items():
            decisions = np.zeros(len(scores), dtype=bool)
            for fold, (fit, holdout) in enumerate(folds, start=1):
                cutoff = select_threshold(labels[fit], scores[fit])
                decisions[holdout] = scores[holdout] >= cutoff
                cutoffs.append({"model": model, "rule": name, "fold": fold, "threshold": cutoff,
                                "held_out_rows": len(holdout)})
            tn, fp, fn, tp = confusion_matrix(labels, decisions, labels=[0, 1]).ravel()
            metrics.append({"model": model, "rule": name,
                            "precision": precision_score(labels, decisions, zero_division=0),
                            "recall": recall_score(labels, decisions),
                            "f1": f1_score(labels, decisions),
                            "tn": tn, "fp": fp, "fn": fn, "tp": tp})

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics).to_csv(output / "validation_metrics.csv", index=False)
    pd.DataFrame(cutoffs).to_csv(output / "fold_thresholds.csv", index=False)
    write_json(output / "experiment.json", {
        "archive_sha256": sha(archive_path), "rows": len(labels), "positives": int(labels.sum()),
        "patients": patients.nunique(), "folds": len(folds), "seed": 42, "test_evaluated": False,
        "method": "Frozen Colab model scores. Each validation patient's cutoff is selected "
                  "using the other four validation folds.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-threshold-validation")
    args = parser.parse_args()
    run(args.archive, args.data, args.output)
