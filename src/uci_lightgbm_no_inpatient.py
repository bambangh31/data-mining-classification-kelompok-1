"""Evaluate CPU LightGBM variants for UCI encounters with number_inpatient = 0."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from src.discharge_features import diagnosis_features, medication_features, visit_features
from src.mining import binary_metrics
from src.preprocess import ROOT, build_transformer, write_json
from src.uci_lightgbm_search import PARAMETERS, SEED, load_uci_partitions
from src.week12 import choose_threshold


MODELS = ("baseline", "discharge_history", "discharge_history_weighted")
PARAMS = {
    **PARAMETERS, "device_type": "cpu", "n_estimators": 450, "num_leaves": 23,
    "min_child_samples": 120, "reg_lambda": 8.0, "colsample_bytree": 0.7,
    "force_col_wise": True, "n_jobs": 6,
}
HISTORY_COLUMNS = ["time_in_hospital", "num_medications", "number_emergency", "number_outpatient"]
RECALL_TARGETS = {"all": 0.4, "no_inpatient": 0.3}


def earlier_encounter_features(frame, patients, encounter_ids):
    order = np.argsort(encounter_ids, kind="stable")
    previous = frame.iloc[order][HISTORY_COLUMNS].groupby(patients[order], sort=False)
    history = previous.shift().add_prefix("previous_")
    history["earlier_encounters"] = previous.cumcount()
    return history.reindex(frame.index)


def fit_and_predict(frame, numeric, categories, y, no_inpatient, train, evaluate, frequency):
    transform, _ = build_transformer(frame.iloc[train], frequency)
    base_train = transform.fit_transform(frame.iloc[train])
    base_eval = transform.transform(frame.iloc[evaluate])
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=frequency, dtype=np.float32)
    extra_train = sparse.hstack(
        [base_train, numeric[train], encoder.fit_transform(categories.iloc[train])], format="csr"
    )
    extra_eval = sparse.hstack(
        [base_eval, numeric[evaluate], encoder.transform(categories.iloc[evaluate])], format="csr"
    )
    focus_weights = np.where(no_inpatient[train], 2.0, 1.0)
    configurations = (
        (base_train, base_eval, None),
        (extra_train, extra_eval, None),
        (extra_train, extra_eval, focus_weights / focus_weights.mean()),
    )
    scores = {}
    for name, (fit, score, weights) in zip(MODELS, configurations):
        model = lgb.LGBMClassifier(**PARAMS).fit(fit, y[train], sample_weight=weights)
        scores[name] = model.booster_.predict(score)
    return scores


def measure(y, probabilities, threshold, recall_target):
    metrics = binary_metrics(y, probabilities, threshold)
    if recall_target is not None:
        precision, recall, _ = precision_recall_curve(y, probabilities)
        closest = np.flatnonzero(recall >= recall_target)[-1]
        metrics.update(precision_at_target_recall=precision[closest], target_recall=recall_target)
    return metrics


def run(data, output):
    inputs, labels, groups, frequency = load_uci_partitions(data)
    frame = pd.concat(inputs.values(), ignore_index=True)
    y = np.concatenate(list(labels.values()))
    patients = np.concatenate([values.to_numpy(dtype=np.int64) for values in groups.values()])
    ids = np.concatenate([
        pd.read_csv(data / f"ids_{split}.csv")["encounter_id"].to_numpy()
        for split in inputs
    ])
    no_inpatient = frame["number_inpatient"].eq(0).to_numpy()
    other = frame["number_inpatient"].gt(0).to_numpy()
    if not (no_inpatient | other).all():
        raise ValueError("Missing or invalid number_inpatient in the UCI development cohort.")
    numeric = sparse.csr_matrix(pd.concat([
        visit_features(frame), medication_features(frame),
        earlier_encounter_features(frame, patients, ids),
    ], axis=1).to_numpy(dtype=np.float32))
    categories = diagnosis_features(frame)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (train, evaluate) in enumerate(outer.split(frame, y, patients), start=1):
        if np.intersect1d(patients[train], patients[evaluate]).size:
            raise ValueError(f"Patient overlap in outer fold {fold}.")
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        calibration = {model: np.full(len(train), np.nan) for model in MODELS}
        for fit, holdout in inner.split(frame.iloc[train], y[train], patients[train]):
            scores = fit_and_predict(
                frame, numeric, categories, y, no_inpatient, train[fit], train[holdout], frequency
            )
            for model, values in scores.items():
                calibration[model][holdout] = values
        scores = fit_and_predict(frame, numeric, categories, y, no_inpatient, train, evaluate, frequency)
        masks = {"all": np.ones(len(evaluate), dtype=bool),
                 "no_inpatient": no_inpatient[evaluate], "prior_inpatient": other[evaluate]}
        for model, probabilities in scores.items():
            fit_scores = calibration[model]
            global_cutoff, _ = choose_threshold(y[train], fit_scores)
            focus = no_inpatient[train]
            subgroup_cutoff, _ = choose_threshold(y[train][focus], fit_scores[focus])
            for subgroup, mask in masks.items():
                labels_eval = y[evaluate][mask]
                rows.append({
                    "fold": fold, "model": model, "group": subgroup, "policy": "global_f1",
                    "rows": int(mask.sum()), "positives": int(labels_eval.sum()), "threshold": global_cutoff,
                    **measure(labels_eval, probabilities[mask], global_cutoff, RECALL_TARGETS.get(subgroup)),
                })
            # Keep the same global decision for the other visits under the focus policy.
            routed = np.where(no_inpatient[evaluate], probabilities >= subgroup_cutoff,
                              probabilities >= global_cutoff)
            for subgroup in ("all", "no_inpatient"):
                mask = masks[subgroup]
                y_group = y[evaluate][mask]
                decision_metrics = binary_metrics(y_group, routed[mask].astype(float))
                rows.append({
                    "fold": fold, "model": model, "group": subgroup, "policy": "subgroup_f1",
                    "rows": int(mask.sum()), "positives": int(y_group.sum()), "threshold": subgroup_cutoff,
                    **{key: decision_metrics[key] for key in ("precision", "recall", "f1", "tn", "fp", "fn", "tp")},
                })
        print(f"Fold {fold}/5 complete", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output / "fold_metrics.csv", index=False)
    metrics = ["precision", "recall", "f1", "average_precision", "precision_at_target_recall"]
    summary = results.groupby(["model", "policy", "group"], sort=False)[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(output / "summary.csv")
    write_json(output / "experiment.json", {
        "device": "cpu", "lightgbm_version": lgb.__version__, "parameters": PARAMS,
        "rows": len(y), "patients": int(np.unique(patients).size),
        "no_inpatient_rows": int(no_inpatient.sum()), "no_inpatient_positives": int(y[no_inpatient].sum()),
        "seed": SEED, "outer_folds": 5, "threshold_inner_folds": 3,
        "holdout_evaluated": False, "variants": list(MODELS),
        "relative_weight_for_no_inpatient": 2.0,
        "historical_features": "Previous encounters ordered by encounter ID. ID itself and past labels are excluded.",
        "precision_at_target_recall": RECALL_TARGETS,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-no-inpatient")
    args = parser.parse_args()
    run(args.data, args.output)
