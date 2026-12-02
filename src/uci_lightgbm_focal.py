"""Compare binary cross-entropy and focal loss with LightGBM on UCI."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.model_selection import GroupShuffleSplit

from src.mining import binary_metrics
from src.preprocess import ROOT, build_transformer, write_json
from src.readmission_class_weights import metrics
from src.uci_lightgbm_search import PARAMETERS, high_recall_threshold, load_uci_partitions
from src.week12 import choose_threshold, sha


def focal_derivatives(labels, margin, gamma):
    direction = 2.0 * labels - 1.0
    p = expit(direction * margin).clip(1e-12, 1 - 1e-12)
    q = 1.0 - p
    log_p = np.log(p)
    focus = q ** gamma
    gradient = direction * focus * (gamma * p * log_p - q)
    hessian = p * focus * (q * (2 * gamma + 1 + gamma * log_p) - gamma ** 2 * p * log_p)
    return gradient, hessian


def fit_focal(features, labels, gamma):
    sign_labels = np.array([0.0, 1.0])
    prevalence = labels.mean()
    proportions = np.array([1 - prevalence, prevalence])
    initial_margin = brentq(
        lambda margin: proportions @ focal_derivatives(sign_labels, margin, gamma)[0], -20, 20,
    )

    def objective(y_true, raw_score):
        gradient, hessian = focal_derivatives(y_true, raw_score + initial_margin, gamma)
        # Focal loss can have negative curvature. Use positive curvature for tree fitting.
        return gradient, np.maximum(hessian, 1e-6)

    model = LGBMClassifier(**(PARAMETERS | {"objective": objective})).fit(features, labels)
    return model, initial_margin


def run(data: Path, output: Path):
    inputs, labels, patients, frequency = load_uci_partitions(data)
    train, validation = inputs.values()
    yt, yv = labels.values()
    split = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42)
    fit, calibration = next(split.split(train, yt, patients["train"]))
    transform, _ = build_transformer(train.iloc[fit], frequency)
    xf = transform.fit_transform(train.iloc[fit])
    xc = transform.transform(train.iloc[calibration])
    xv = transform.transform(validation)
    reference = LGBMClassifier(**PARAMETERS).fit(xf, yt[fit])
    predictions = {"binary": (reference.booster_.predict(xc), reference.booster_.predict(xv))}
    initial_margins = {}
    for gamma in (1, 2):
        model, margin = fit_focal(xf, yt[fit], gamma)
        name = f"focal_gamma_{gamma}"
        initial_margins[name] = margin
        predictions[name] = tuple(expit(model.booster_.predict(x) + margin) for x in (xc, xv))
        print(f"Finished {name}", flush=True)

    rows = []
    for name, (calibration_scores, validation_scores) in predictions.items():
        audit = metrics("LightGBM", name, yv, validation_scores)
        f1_cutoff, _ = choose_threshold(yt[calibration], calibration_scores)
        high_recall_cutoff, _, _ = high_recall_threshold(yt[calibration], calibration_scores)
        for criterion, cutoff in (("max_f1", f1_cutoff), ("recall_at_least_08", high_recall_cutoff)):
            result = binary_metrics(yv, validation_scores, cutoff)
            if name != "binary":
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
        "data_sha256": sha(data / "cleaned.csv"), "seed": 42, "parameters": PARAMETERS,
        "fit_rows": len(fit), "calibration_rows": len(calibration), "validation_rows": len(yv),
        "focal_initial_margins": initial_margins, "focal_class_weights": "equal",
        "thresholds": "Locked on a patient-held-out part of UCI training.",
        "test_evaluated": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-focal")
    args = parser.parse_args()
    run(args.data, args.output)
