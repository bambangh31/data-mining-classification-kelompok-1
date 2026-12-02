"""Check whether archived UCI model scores complement one another."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold

from src.cirrhosis_diabetes_readmission import validation_percentile
from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.uci_threshold_validation import load_validation_scores
from src.week12 import choose_threshold, sha


SEED = 42
EQUAL = np.full(3, 1 / 3)
WEIGHTS = [EQUAL, *(np.array(w) / 5 for w in product(range(1, 4), repeat=3) if sum(w) == 5)]


def run(archive: Path, data: Path, output: Path):
    labels, patients, scores = load_validation_scores(archive, data)
    if len(scores) != len(EQUAL):
        raise ValueError("Expected the three archived readmission models.")
    methods = (*scores, "equal_mean_percentile", "selected_mean_percentile")
    decisions = {name: np.zeros(len(labels), dtype=bool) for name in methods}
    fold_metrics = []
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (fit, held_out) in enumerate(splitter.split(labels, labels, patients), start=1):
        if set(patients.iloc[fit]) & set(patients.iloc[held_out]):
            raise ValueError("Patient overlap in validation folds.")
        yf, yh = labels[fit], labels[held_out]
        ranked_fit = np.column_stack([validation_percentile(s[fit], s[fit]) for s in scores.values()])
        ranked_held = np.column_stack([validation_percentile(s[fit], s[held_out]) for s in scores.values()])
        selected = max(WEIGHTS, key=lambda w: average_precision_score(yf, ranked_fit @ w))
        fold_scores = {name: (s[fit], s[held_out], None) for name, s in scores.items()}
        for name, weights in zip(methods[-2:], (EQUAL, selected)):
            fold_scores[name] = (ranked_fit @ weights, ranked_held @ weights, weights)
        for name, (sf, sh, weights) in fold_scores.items():
            cutoff, _ = choose_threshold(yf, sf)
            decisions[name][held_out] = sh >= cutoff
            result = binary_metrics(yh, sh, cutoff)
            fold_metrics.append({
                "fold": fold, "method": name, "threshold": cutoff, **result,
                **({f"weight_{model}": weight for model, weight in zip(scores, weights)}
                   if weights is not None else {}),
            })

    fold_table = pd.DataFrame(fold_metrics)
    summary = []
    for name, predicted in decisions.items():
        tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
        rows = fold_table.loc[fold_table.method.eq(name)]
        summary.append({
            "method": name, "precision": precision_score(labels, predicted, zero_division=0),
            "recall": recall_score(labels, predicted), "f1": f1_score(labels, predicted),
            "mean_fold_roc_auc": rows["roc_auc"].mean(),
            "mean_fold_average_precision": rows["average_precision"].mean(),
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        })
    detected = np.column_stack([decisions[name][labels == 1] for name in scores]).sum(axis=1)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(output / "validation_metrics.csv", index=False)
    fold_table.to_csv(output / "fold_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "archive_sha256": sha(archive), "seed": SEED, "folds": splitter.n_splits,
        "validation_rows": len(labels), "validation_positives": int(labels.sum()),
        "test_evaluated": False,
        "selection": "Highest average precision among fixed weight candidates on the other four folds.",
        "threshold": "Maximum F1 on the other four folds.", "weight_order": list(scores),
        "candidate_weights": [w.tolist() for w in WEIGHTS],
        "positives_detected_by_n_individual_models": np.bincount(detected, minlength=4).tolist(),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-score-combination")
    args = parser.parse_args()
    run(args.archive, args.data, args.output)
