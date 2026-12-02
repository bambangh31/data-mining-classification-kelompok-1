"""Measure random oversampling for NGBoost with direct clinical inputs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from sklearn.model_selection import GroupShuffleSplit

from src.comparison import make_models
from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.readmission_class_weights import metrics
from src.uci_lightgbm_search import high_recall_threshold
from src.uci_ngboost_clinical import SEED, fit_clinical_encoder, load_clinical_partitions
from src.week12 import choose_threshold, sha


def run(data: Path, output: Path):
    raw, _, labels = load_clinical_partitions(data)
    train, validation = raw.values()
    yt, yv = labels.values()
    patients = pd.read_csv(data / "ids_train.csv", dtype=str)["patient_nbr"]
    fit, calibration = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(
        train, yt, patients,
    ))
    encoder = fit_clinical_encoder(train.iloc[fit])
    xf, xc, xv = (
        encoder.transform(part).astype(np.float32)
        for part in (train.iloc[fit], train.iloc[calibration], validation)
    )
    results, fitted_counts = [], {}
    for name, ratio in (("original", None), ("ros_0_25", .25), ("ros_1_00", 1.0)):
        fit_x, fit_y = xf, yt[fit]
        if ratio is not None:
            fit_x, fit_y = RandomOverSampler(sampling_strategy=ratio, random_state=SEED).fit_resample(
                fit_x, fit_y,
            )
        fitted_counts[name] = {"rows": len(fit_y), "positives": int(fit_y.sum())}
        print(f"Training {name}: {len(fit_y)} rows", flush=True)
        model = make_models(seed=SEED)["NGBoost"].fit(fit_x, fit_y)
        calibration_score = positive_probability(model, xc)
        score = positive_probability(model, xv)
        cutoff_audit = metrics("NGBoost", name, yv, score)
        f1_cutoff, _ = choose_threshold(yt[calibration], calibration_score)
        recall_cutoff, _, _ = high_recall_threshold(yt[calibration], calibration_score)
        for rule, threshold in (("max_f1", f1_cutoff), ("recall_at_least_08", recall_cutoff)):
            results.append({
                "configuration": name, "threshold_rule": rule, "threshold": threshold,
                **binary_metrics(yv, score, threshold),
                **{key: cutoff_audit[key] for key in ("max_precision_at_recall_08",
                                                      "thresholds_with_precision_and_recall_over_08")},
            })
        print(f"Completed {name}: F1={results[-2]['f1']:.4f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "source_sha256": sha(data / "cleaned.csv"), "seed": SEED,
        "original_fit_rows": len(fit), "internal_calibration_rows": len(calibration),
        "validation_rows": len(yv), "test_evaluated": False, "fit_counts": fitted_counts,
        "ros_ratio_definition": "Post-oversampling minority count divided by majority count.",
        "thresholds": "Fixed on the patient-held-out calibration part of training.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-ngboost-oversampling")
    args = parser.parse_args()
    run(args.data, args.output)
