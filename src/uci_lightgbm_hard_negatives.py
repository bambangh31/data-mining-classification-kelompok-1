"""Test higher weights for difficult negatives identified inside the UCI training split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import ROOT, build_transformer, write_json
from src.readmission_class_weights import metrics
from src.uci_lightgbm_search import PARAMETERS, high_recall_threshold, load_uci_partitions
from src.week12 import choose_threshold, sha


SEED = 42
HARD_WEIGHT = 3.0


def run(data: Path, output: Path):
    inputs, labels, patients, frequency = load_uci_partitions(data)
    train, validation = inputs.values()
    yt, yv = labels.values()
    outer = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    fit, calibration = next(outer.split(train, yt, patients["train"]))
    fit_data, fit_labels, fit_patients = train.iloc[fit], yt[fit], patients["train"].iloc[fit]
    draft_predictions = np.full(len(fit), np.nan)
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for subfit, holdout in inner.split(fit_data, fit_labels, fit_patients):
        transform, _ = build_transformer(fit_data.iloc[subfit], frequency)
        xt = transform.fit_transform(fit_data.iloc[subfit])
        xh = transform.transform(fit_data.iloc[holdout])
        draft = LGBMClassifier(**PARAMETERS).fit(xt, fit_labels[subfit])
        draft_predictions[holdout] = draft.booster_.predict(xh)
    cutoff, _ = choose_threshold(fit_labels, draft_predictions)
    negatives = fit_labels == 0
    difficult = negatives & (draft_predictions >= cutoff)
    if not 0 < difficult.sum() < negatives.sum():
        raise ValueError("Expected a nontrivial set of difficult negatives.")
    focused_weights = np.where(difficult, HARD_WEIGHT, 1.0)
    variants = {
        "binary_reference": np.ones(len(fit)),
        "uniform_negative_weight": np.where(negatives, focused_weights[negatives].mean(), 1.0),
        "hard_negative_weight": focused_weights,
    }
    print(f"Identified {difficult.sum()} difficult negatives using held-out training patients.", flush=True)

    transform, _ = build_transformer(fit_data, frequency)
    xf = transform.fit_transform(fit_data)
    xc = transform.transform(train.iloc[calibration])
    xv = transform.transform(validation)
    results = []
    for name, weights in variants.items():
        model = LGBMClassifier(**PARAMETERS).fit(xf, fit_labels, sample_weight=weights / weights.mean())
        calibration_scores = model.booster_.predict(xc)
        scores = model.booster_.predict(xv)
        descriptive = metrics("LightGBM", name, yv, scores)
        f1_cutoff, _ = choose_threshold(yt[calibration], calibration_scores)
        recall_cutoff, _, _ = high_recall_threshold(yt[calibration], calibration_scores)
        for criterion, threshold in (("max_f1", f1_cutoff), ("recall_at_least_08", recall_cutoff)):
            results.append({
                "configuration": name, "threshold_rule": criterion, "threshold": threshold,
                **binary_metrics(yv, scores, threshold),
                "max_precision_at_recall_08": descriptive["max_precision_at_recall_08"],
                "thresholds_with_both_over_08": descriptive["thresholds_with_precision_and_recall_over_08"],
            })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "data_sha256": sha(data / "cleaned.csv"), "seed": SEED,
        "fit_rows": len(fit), "calibration_rows": len(calibration), "validation_rows": len(yv),
        "negative_fit_rows": int(negatives.sum()), "hard_negative_rows": int(difficult.sum()),
        "hard_negative_weight": HARD_WEIGHT, "scoring_folds": inner.n_splits,
        "method": "Negatives at or above maximum-F1 cutoff in patient-grouped out-of-fold fit scores.",
        "thresholds": "Both cutoffs selected using a separate patient-held-out portion of training.",
        "test_evaluated": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-hard-negatives")
    args = parser.parse_args()
    run(args.data, args.output)
