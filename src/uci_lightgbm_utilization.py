"""Compare pooled LightGBM with LightGBM fitted by prior inpatient utilization."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import ROOT, build_transformer, write_json
from src.readmission_class_weights import metrics
from src.uci_lightgbm_search import PARAMETERS, load_uci_partitions
from src.week12 import choose_threshold, sha


SEED = 42
METHODS = ("pooled", "by_previous_inpatient_visits")


def fit_and_score(train, yt, evaluation, frequency):
    transform, _ = build_transformer(train, frequency)
    xt = transform.fit_transform(train)
    xe = transform.transform(evaluation)
    model = LGBMClassifier(**PARAMETERS).fit(xt, yt)
    scores = {METHODS[0]: model.booster_.predict(xe)}
    has_prior_train = train["number_inpatient"].gt(0).to_numpy()
    has_prior_evaluation = evaluation["number_inpatient"].gt(0).to_numpy()
    segmented = np.full(len(evaluation), np.nan)
    for has_prior in (False, True):
        fit = has_prior_train == has_prior
        evaluate = has_prior_evaluation == has_prior
        model = LGBMClassifier(**PARAMETERS).fit(xt[fit], yt[fit])
        segmented[evaluate] = model.booster_.predict(xe[evaluate])
    scores[METHODS[1]] = segmented
    return scores


def run(data: Path, output: Path):
    inputs, labels, groups, frequency = load_uci_partitions(data)
    train, validation = inputs.values()
    yt, yv = labels.values()
    training_scores = {name: np.full(len(yt), np.nan) for name in METHODS}
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (fit, holdout) in enumerate(splitter.split(train, yt, groups["train"]), start=1):
        scores = fit_and_score(train.iloc[fit], yt[fit], train.iloc[holdout], frequency)
        for name, prediction in scores.items():
            training_scores[name][holdout] = prediction
        print(f"Training fold {fold} complete", flush=True)
    thresholds = {name: choose_threshold(yt, scores)[0] for name, scores in training_scores.items()}

    results, subgroup_results = [], []
    has_prior = validation["number_inpatient"].gt(0).to_numpy()
    for name, scores in fit_and_score(train, yt, validation, frequency).items():
        cutoff = thresholds[name]
        audit = metrics("LightGBM", name, yv, scores)
        results.append({
            "configuration": name, "threshold": cutoff, **binary_metrics(yv, scores, cutoff),
            "max_precision_at_recall_08": audit["max_precision_at_recall_08"],
            "thresholds_with_both_over_08": audit["thresholds_with_precision_and_recall_over_08"],
        })
        for prior in (False, True):
            mask = has_prior == prior
            subgroup_results.append({
                "configuration": name, "prior_inpatient_visit": prior, "rows": int(mask.sum()),
                "positives": int(yv[mask].sum()), **binary_metrics(yv[mask], scores[mask], cutoff),
            })

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    pd.DataFrame(subgroup_results).to_csv(output / "validation_by_prior_visits.csv", index=False)
    write_json(output / "experiment.json", {
        "source_sha256": sha(data / "cleaned.csv"), "seed": SEED,
        "train_rows": len(yt), "validation_rows": len(yv),
        "test_evaluated": False, "patient_overlap": 0,
        "routing": "At least one inpatient visit in the pre-encounter history.",
        "threshold": "One global F1-maximizing threshold per method from patient-grouped training predictions.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-utilization")
    args = parser.parse_args()
    run(args.data, args.output)
