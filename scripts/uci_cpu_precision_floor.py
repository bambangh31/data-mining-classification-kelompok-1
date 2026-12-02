"""Evaluate F1 thresholds with a minimum precision on the UCI no-inpatient subgroup."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from scripts.uci_round4_cpu_ranking import PARAMS as FE4_RANKING_PARAMS, load_development_data
from scripts.uci_round4_push import ClinicalFeatureBuilderFE4
from src.discharge_features import diagnosis_features, medication_features, visit_features
from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.uci_lightgbm_no_inpatient import MODELS, earlier_encounter_features, fit_and_predict
from src.uci_lightgbm_search import SEED, load_uci_partitions
from src.week12 import choose_threshold


MIN_PRECISION = 0.2167
FE4_PARAMS = {**FE4_RANKING_PARAMS, "objective": "binary", "random_state": SEED}
CANDIDATES = (*MODELS, "lightgbm_fe4")
METRICS = ["accuracy", "precision", "recall", "f1", "average_precision"]


def constrained_cutoff(labels, scores, minimum):
    precision, recall, cutoffs = precision_recall_curve(labels, scores)
    eligible = np.flatnonzero(precision[:-1] >= minimum)
    if not eligible.size:
        return np.nextafter(1.0, np.inf), 0.0, 0.0, False
    p, r = precision[eligible], recall[eligible]
    f1 = 2 * p * r / (p + r)
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1]
    return cutoffs[eligible[best]], p[best], f1[best], True


def fe4_matrix_pair(numeric, categories, train, evaluate, frequency):
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=frequency, dtype=np.float32)
    fit = sparse.hstack([numeric[train], encoder.fit_transform(categories.iloc[train])], format="csr")
    score = sparse.hstack([numeric[evaluate], encoder.transform(categories.iloc[evaluate])], format="csr")
    return fit, score


def fe4_scores(numeric, categories, y, train, evaluate, frequency):
    fit, score = fe4_matrix_pair(numeric, categories, train, evaluate, frequency)
    model = lgb.LGBMClassifier(**FE4_PARAMS).fit(fit, y[train])
    return model.booster_.predict(score)


def run(data, output):
    inputs, labels, groups, frequency = load_uci_partitions(data)
    frame = pd.concat(inputs.values(), ignore_index=True)
    y = np.concatenate(list(labels.values()))
    patients = np.concatenate([group.to_numpy(dtype=np.int64) for group in groups.values()])
    raw, raw_y = load_development_data(data)
    if not np.array_equal(y, raw_y) or not np.array_equal(patients, raw["patient_nbr"]):
        raise ValueError("The simple and FE4 inputs must represent the same development encounters.")

    focus = frame["number_inpatient"].eq(0).to_numpy()
    simple_numeric = sparse.csr_matrix(pd.concat([
        visit_features(frame), medication_features(frame),
        earlier_encounter_features(frame, patients, raw["encounter_id"].to_numpy()),
    ], axis=1).to_numpy(dtype=np.float32))
    simple_categories = diagnosis_features(frame)
    fe4 = ClinicalFeatureBuilderFE4().transform(raw).drop(columns=["patient_nbr", "encounter_id"])
    fe4_categories = fe4.select_dtypes(exclude="number").fillna("__MISSING__").astype(str)
    fe4_numeric = sparse.csr_matrix(fe4.select_dtypes(include="number").to_numpy(dtype=np.float32))

    def predict(train, evaluate):
        scores = fit_and_predict(
            frame, simple_numeric, simple_categories, y, focus, train, evaluate, frequency,
        )
        scores["lightgbm_fe4"] = fe4_scores(fe4_numeric, fe4_categories, y, train, evaluate, frequency)
        return scores

    rows = []
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train, evaluate) in enumerate(outer.split(frame, y, patients), 1):
        if np.intersect1d(patients[train], patients[evaluate]).size:
            raise ValueError(f"Patient overlap in outer fold {fold}.")
        inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
        calibration = {name: np.full(len(train), np.nan) for name in CANDIDATES}
        for fit, holdout in inner.split(frame.iloc[train], y[train], patients[train]):
            for name, values in predict(train[fit], train[holdout]).items():
                calibration[name][holdout] = values
        if not all(np.isfinite(scores).all() for scores in calibration.values()):
            raise ValueError(f"Missing or invalid calibration scores in fold {fold}.")

        calibrate_focus = focus[train]
        eval_focus = focus[evaluate]
        y_cal = y[train][calibrate_focus]
        y_eval = y[evaluate][eval_focus]
        choices = {
            name: constrained_cutoff(y_cal, scores[calibrate_focus], MIN_PRECISION)
            for name, scores in calibration.items()
        }
        selected = max(choices, key=lambda name: (choices[name][2], choices[name][1]))
        scores = predict(train, evaluate)

        def evaluate_policy(policy, name, cutoff, calibration_precision, calibration_f1, feasible):
            metrics = binary_metrics(y_eval, scores[name][eval_focus], cutoff)
            return {
                "fold": fold, "policy": policy, "model": name, "rows": len(y_eval),
                "positives": int(y_eval.sum()), "threshold": cutoff, "inner_feasible": feasible,
                "inner_precision": calibration_precision, "inner_f1": calibration_f1,
                "at_precision_floor": metrics["precision"] >= MIN_PRECISION,
                **{key: metrics[key] for key in (*METRICS, "tn", "fp", "fn", "tp")},
            }

        baseline_cutoff, _ = choose_threshold(y[train], calibration["baseline"])
        base_metrics = binary_metrics(y_cal, calibration["baseline"][calibrate_focus], baseline_cutoff)
        rows.append(evaluate_policy(
            "global_f1_reference", "baseline", baseline_cutoff, base_metrics["precision"], base_metrics["f1"], True,
        ))
        unconstrained_cutoff, _ = choose_threshold(y_cal, calibration["lightgbm_fe4"][calibrate_focus])
        fe4_cal = binary_metrics(y_cal, calibration["lightgbm_fe4"][calibrate_focus], unconstrained_cutoff)
        rows.append(evaluate_policy(
            "fe4_unconstrained_f1", "lightgbm_fe4", unconstrained_cutoff, fe4_cal["precision"], fe4_cal["f1"], True,
        ))
        for name, choice in choices.items():
            rows.append(evaluate_policy("precision_floor", name, *choice))
        rows.append(evaluate_policy("inner_selected", selected, *choices[selected]))
        print(f"Fold {fold}/5 complete. Inner-selected model: {selected}.", flush=True)

    results = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "fold_metrics.csv", index=False)
    configs = results.assign(
        configuration=results["policy"].where(results["policy"].ne("precision_floor"), results["model"]),
    ).groupby("configuration", sort=False)
    summary = configs[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary["folds_at_precision_floor"] = configs["at_precision_floor"].sum()
    for key in ("tn", "fp", "fn", "tp"):
        summary[key] = configs[key].sum()
    summary.to_csv(output / "summary.csv")
    write_json(output / "experiment.json", {
        "precision_floor": MIN_PRECISION, "seed": SEED, "outer_folds": 5, "threshold_inner_folds": 3,
        "focus": "number_inpatient = 0", "focus_rows": int(focus.sum()), "focus_positives": int(y[focus].sum()),
        "device": "cpu", "holdout_evaluated": False, "fe4_parameters": FE4_PARAMS,
        "fe4_features": "Round 4 clinical and longitudinal features with fold-trained one-hot encoding",
        "threshold_tie_break": "Higher threshold for equal F1",
        "model_selection": "Highest constrained F1, then highest precision, on inner out-of-fold scores",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-cpu-precision-floor")
    args = parser.parse_args()
    run(args.data, args.output)
