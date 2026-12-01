"""Blend the Round 4 stacking OOF score with the CPU specialist score."""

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


def pct(reference, values):
    ref = np.sort(reference)
    return np.searchsorted(ref, values, side="right") / len(ref)


def run(data, output):
    inputs, labels, groups, frequency = load_uci_partitions(data)
    frame = pd.concat(inputs.values(), ignore_index=True)
    y = np.concatenate(list(labels.values()))
    patients = np.concatenate([v.to_numpy(dtype=np.int64) for v in groups.values()])
    ids = np.concatenate([pd.read_csv(data / f"ids_{s}.csv")["encounter_id"].to_numpy() for s in inputs])
    zero = frame["number_inpatient"].eq(0).to_numpy()
    oof = np.load(ROOT / "results/round4/oof_predictions.npz")
    if not np.array_equal(oof["y_dev"], y):
        raise ValueError("Round 4 OOF rows are not aligned with the UCI development frame.")
    stack = oof["Stack_NonNeg_FE4"]
    numeric = sparse.csr_matrix(pd.concat([
        visit_features(frame), medication_features(frame),
        earlier_encounter_features(frame, patients, ids)], axis=1).to_numpy(dtype=np.float32))
    categories = diagnosis_features(frame)
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(outer.split(frame, y, patients))
    special = np.zeros(len(y))
    for fold, (train, evaluate) in enumerate(folds, start=1):
        sc = fit_and_predict(frame, numeric, categories, y, zero, train, evaluate, frequency)
        special[evaluate] = sc["discharge_history_weighted"]
        print(f"Specialist fold {fold}/5", flush=True)
    from sklearn.metrics import average_precision_score
    rows = []
    weights = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    for fold, (fit, held) in enumerate(folds, start=1):
        a_fit, a_held = pct(stack[fit], stack[fit]), pct(stack[fit], stack[held])
        b_fit, b_held = pct(special[fit], special[fit]), pct(special[fit], special[held])
        for scope in ("all_rows", "no_inpatient_only"):
            def mix(w, a, b, z):
                return (1 - w) * a + w * b if scope == "all_rows" else np.where(z, (1 - w) * a + w * b, a)
            best = max(weights, key=lambda w: average_precision_score(y[fit], mix(w, a_fit, b_fit, zero[fit])))
            s_fit, s_held = mix(best, a_fit, b_fit, zero[fit]), mix(best, a_held, b_held, zero[held])
            cut = choose_threshold(y[fit], s_fit)[0]
            p, r, _ = precision_recall_curve(y[held], s_held)
            for group, mask in (("all", np.ones(len(held), bool)), ("no_inpatient", zero[held]), ("prior_inpatient", ~zero[held])):
                m = binary_metrics(y[held][mask], s_held[mask], cut)
                rows.append({"fold": fold, "scope": scope, "weight": best, "group": group,
                             "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                             "ap": average_precision_score(y[held][mask], s_held[mask])})
        cut = choose_threshold(y[fit], a_fit)[0]
        for group, mask in (("all", np.ones(len(held), bool)), ("no_inpatient", zero[held]), ("prior_inpatient", ~zero[held])):
            m = binary_metrics(y[held][mask], a_held[mask], cut)
            rows.append({"fold": fold, "scope": "stack_only", "weight": 0.0, "group": group,
                         "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                         "ap": average_precision_score(y[held][mask], a_held[mask])})
    output.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(output / "fold_metrics.csv", index=False)
    summ = res.groupby(["scope", "group"], sort=False)[["precision", "recall", "f1", "ap", "weight"]].agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(output / "summary.csv")
    print(summ.round(4).to_string())
    paired = res.pivot_table(index=["fold", "group"], columns="scope", values="f1")
    print((paired["all_rows"] - paired["stack_only"]).groupby("group").agg(["mean", "min"]).round(4))
    print((paired["no_inpatient_only"] - paired["stack_only"]).groupby("group").agg(["mean", "min"]).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-stack-specialist-blend")
    args = parser.parse_args()
    run(args.data, args.output)
