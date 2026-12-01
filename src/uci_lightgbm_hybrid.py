"""Hybrid routing: baseline for prior inpatient visits, specialist for number_inpatient = 0."""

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


def pick(y, scores, mask):
    return choose_threshold(y[mask], scores[mask])[0]


def run(data, output):
    inputs, labels, groups, frequency = load_uci_partitions(data)
    frame = pd.concat(inputs.values(), ignore_index=True)
    y = np.concatenate(list(labels.values()))
    patients = np.concatenate([v.to_numpy(dtype=np.int64) for v in groups.values()])
    ids = np.concatenate([pd.read_csv(data / f"ids_{s}.csv")["encounter_id"].to_numpy() for s in inputs])
    zero = frame["number_inpatient"].eq(0).to_numpy()
    numeric = sparse.csr_matrix(pd.concat([
        visit_features(frame), medication_features(frame),
        earlier_encounter_features(frame, patients, ids)], axis=1).to_numpy(dtype=np.float32))
    categories = diagnosis_features(frame)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (train, evaluate) in enumerate(outer.split(frame, y, patients), start=1):
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        cal = {m: np.full(len(train), np.nan) for m in MODELS}
        for fit, hold in inner.split(frame.iloc[train], y[train], patients[train]):
            sc = fit_and_predict(frame, numeric, categories, y, zero, train[fit], train[hold], frequency)
            for m, v in sc.items():
                cal[m][hold] = v
        sc = fit_and_predict(frame, numeric, categories, y, zero, train, evaluate, frequency)
        z_tr, z_ev = zero[train], zero[evaluate]
        for special in ("discharge_history", "discharge_history_weighted"):
            for mode in ("shared_cutoff", "group_cutoffs"):
                if mode == "shared_cutoff":
                    # Calibrate on the blended inner scores so one cutoff serves both groups.
                    blend_cal = np.where(z_tr, cal[special], cal["baseline"])
                    cut = choose_threshold(y[train], blend_cal)[0]
                    cuts = (cut, cut)
                else:
                    cuts = (pick(y[train], cal[special], z_tr), pick(y[train], cal["baseline"], ~z_tr))
                pred = np.where(z_ev, sc[special] >= cuts[0], sc["baseline"] >= cuts[1])
                for group, mask in (("all", np.ones(len(evaluate), bool)), ("no_inpatient", z_ev), ("prior_inpatient", ~z_ev)):
                    m = binary_metrics(y[evaluate][mask], pred[mask].astype(float))
                    rows.append({"fold": fold, "model": f"hybrid_{special}", "policy": mode, "group": group,
                                 **{k: m[k] for k in ("precision", "recall", "f1", "tn", "fp", "fn", "tp")}})
        print(f"Fold {fold}/5 complete", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output / "fold_metrics.csv", index=False)
    summary = results.groupby(["model", "policy", "group"], sort=False)[["precision", "recall", "f1"]].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(output / "summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-hybrid")
    args = parser.parse_args()
    run(args.data, args.output)
