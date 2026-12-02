"""Compare full-data LightGBM with balanced undersampling ensembles on UCI."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupShuffleSplit

from src.mining import binary_metrics
from src.preprocess import ROOT, build_transformer, write_json
from src.readmission_class_weights import metrics
from src.uci_lightgbm_search import PARAMETERS, high_recall_threshold, load_uci_partitions
from src.week12 import choose_threshold, sha


SEED = 42


def run(data: Path, output: Path):
    inputs, labels, patients, frequency = load_uci_partitions(data)
    train, validation = inputs.values()
    yt, yv = labels.values()
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    fit, calibration = next(split.split(train, yt, patients["train"]))
    transform, _ = build_transformer(train.iloc[fit], frequency)
    xf = transform.fit_transform(train.iloc[fit])
    xc = transform.transform(train.iloc[calibration])
    xv = transform.transform(validation)
    fit_labels = yt[fit]

    reference = LGBMClassifier(**PARAMETERS).fit(xf, fit_labels)
    full = (reference.booster_.predict(xc), reference.booster_.predict(xv))
    positives = np.flatnonzero(fit_labels == 1)
    negatives = np.flatnonzero(fit_labels == 0)
    rng = np.random.default_rng(SEED)
    groups = np.array_split(rng.permutation(negatives), int(np.ceil(len(negatives) / len(positives))))
    member_scores = []
    for number, group in enumerate(groups, start=1):
        subset = rng.permutation(np.concatenate((positives, group)))
        model = LGBMClassifier(**PARAMETERS).fit(xf[subset], fit_labels[subset])
        member_scores.append((model.booster_.predict(xc), model.booster_.predict(xv)))
        print(f"Completed undersampled model {number}/{len(groups)}", flush=True)
    ensemble = tuple(np.mean(scores, axis=0) for scores in zip(*member_scores))
    variants = {"full_training": full, "first_undersampled_member": member_scores[0],
                "mean_undersampled_members": ensemble}

    rows = []
    for name, (calibration_scores, validation_scores) in variants.items():
        audit = metrics("LightGBM", name, yv, validation_scores)
        f1_cutoff, _ = choose_threshold(yt[calibration], calibration_scores)
        recall_cutoff, _, _ = high_recall_threshold(yt[calibration], calibration_scores)
        for criterion, cutoff in (("max_f1", f1_cutoff), ("recall_at_least_08", recall_cutoff)):
            result = binary_metrics(yv, validation_scores, cutoff)
            result.pop("brier_score")
            result.pop("log_loss")
            rows.append({
                "configuration": name, "threshold_rule": criterion, "threshold": cutoff, **result,
                "max_precision_at_recall_08": audit["max_precision_at_recall_08"],
                "thresholds_with_both_over_08": audit["thresholds_with_precision_and_recall_over_08"],
            })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "data_sha256": sha(data / "cleaned.csv"), "seed": SEED, "parameters": PARAMETERS,
        "fit_rows": len(fit), "fit_positives": len(positives),
        "negative_rows_per_member": [len(group) for group in groups],
        "calibration_rows": len(calibration), "validation_rows": len(yv), "test_evaluated": False,
        "method": "All training positives and a distinct partition of training negatives per member.",
        "thresholds": "Selected in an internal calibration split with disjoint patients.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-undersampling")
    args = parser.parse_args()
    run(args.data, args.output)
