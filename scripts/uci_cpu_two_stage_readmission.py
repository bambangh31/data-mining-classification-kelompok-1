"""Evaluate direct and two-stage early-readmission risk with patient-grouped CPU LightGBM."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from scripts.uci_cpu_precision_floor import FE4_PARAMS, fe4_matrix_pair
from scripts.uci_round4_cpu_ranking import load_development_data
from scripts.uci_round4_push import ClinicalFeatureBuilderFE4
from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.uci_lightgbm_search import SEED
from src.week12 import choose_threshold


MODELS = ("direct_binary", "two_stage", "equal_blend")
TARGET = 0.80
METRICS = ("accuracy", "precision", "recall", "f1", "average_precision")


def predict(numeric, categories, early, any_readmission, fit, evaluate, frequency):
    x_fit, x_evaluate = fe4_matrix_pair(numeric, categories, fit, evaluate, frequency)
    early_fit = early[fit]
    any_fit = any_readmission[fit]
    direct = lgb.LGBMClassifier(**FE4_PARAMS).fit(x_fit, early_fit)
    occurrence = lgb.LGBMClassifier(**FE4_PARAMS).fit(x_fit, any_fit)
    timing = lgb.LGBMClassifier(**FE4_PARAMS).fit(x_fit[any_fit], early_fit[any_fit])
    score_direct = direct.booster_.predict(x_evaluate)
    score_factorized = occurrence.booster_.predict(x_evaluate) * timing.booster_.predict(x_evaluate)
    return {
        "direct_binary": score_direct,
        "two_stage": score_factorized,
        "equal_blend": (score_direct + score_factorized) / 2,
    }


def describe_curve(y, scores):
    precision, recall, _ = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return {
        "exploratory_max_f1": float(f1.max()),
        "max_precision_at_recall_80": float(p[r >= TARGET].max()),
        "max_recall_at_precision_80": float(r[p >= TARGET].max(initial=0)),
        "thresholds_with_precision_and_recall_over_80": int(np.count_nonzero((p > TARGET) & (r > TARGET))),
    }


def run(data, archive, output):
    frame, early = load_development_data(data)
    labels = pd.read_csv(data / "cleaned.csv", usecols=["encounter_id", "readmitted"]).set_index(
        "encounter_id", verify_integrity=True,
    ).loc[frame["encounter_id"], "readmitted"]
    if not labels.isin(["<30", ">30", "NO"]).all() or not np.array_equal(early, labels.eq("<30")):
        raise ValueError("Misaligned development labels or unexpected readmission value.")
    any_readmission = labels.isin(["<30", ">30"]).to_numpy()
    patients = frame["patient_nbr"].to_numpy()
    focus = frame["number_inpatient"].eq("0").to_numpy()
    schema = json.loads((data / "feature_schema.json").read_text(encoding="utf-8"))
    frequency = schema["rare_category_min_frequency"]
    features = ClinicalFeatureBuilderFE4().transform(frame).drop(columns=["patient_nbr", "encounter_id"])
    categories = features.select_dtypes(exclude="number").fillna("__MISSING__").astype(str)
    numeric = sparse.csr_matrix(features.select_dtypes(include="number").to_numpy(dtype=np.float32))
    with np.load(archive / "oof_predictions.npz") as previous:
        if not np.array_equal(early, previous["y_dev"]):
            raise ValueError("Development labels differ from the Round 4 archive.")
        historical = {"Round4_LightGBM": previous["LGB_LeafWise_FE4"], "Round4_stacking": previous["Stack_LogReg_FE4"]}

    oof = {name: np.full(len(early), np.nan) for name in MODELS}
    rows = []
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for fold, (fit, evaluate) in enumerate(outer.split(frame, early, patients), 1):
        if np.intersect1d(patients[fit], patients[evaluate]).size:
            raise ValueError(f"Patient overlap in fold {fold}.")
        with np.load(archive / f"fold_{fold}_preds.npz") as earlier_fold:
            if not np.array_equal(historical["Round4_LightGBM"][evaluate], earlier_fold["LGB_LeafWise_FE4"]):
                raise ValueError(f"Fold {fold} does not match the Round 4 archive.")
        inner = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
        calibration = {name: np.full(len(fit), np.nan) for name in MODELS}
        for in_fit, in_eval in inner.split(frame.iloc[fit], early[fit], patients[fit]):
            prediction = predict(numeric, categories, early, any_readmission, fit[in_fit], fit[in_eval], frequency)
            for name, score in prediction.items():
                calibration[name][in_eval] = score
        if not all(np.isfinite(scores).all() for scores in calibration.values()):
            raise ValueError(f"Incomplete inner predictions in fold {fold}.")

        predictions = predict(numeric, categories, early, any_readmission, fit, evaluate, frequency)
        for name, estimate in predictions.items():
            oof[name][evaluate] = estimate
            for label, fit_mask, eval_mask in (
                ("all", np.ones(len(fit), dtype=bool), np.ones(len(evaluate), dtype=bool)),
                ("no_inpatient", focus[fit], focus[evaluate]),
            ):
                cutoff, _ = choose_threshold(early[fit][fit_mask], calibration[name][fit_mask])
                metrics = binary_metrics(early[evaluate][eval_mask], estimate[eval_mask], cutoff)
                rows.append({
                    "fold": fold, "group": label, "model": name, "threshold": cutoff,
                    **{key: metrics[key] for key in (*METRICS, "tn", "fp", "fn", "tp")},
                })
        print(f"Fold {fold}/5: all three methods evaluated.", flush=True)

    results = pd.DataFrame(rows)
    summary = results.groupby(["group", "model"], sort=False)[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    curve_rows = []
    for label, mask in [("all", np.ones(len(early), dtype=bool)), ("no_inpatient", focus)]:
        for name, scores in (oof | historical).items():
            if not np.isfinite(scores).all():
                raise ValueError(f"Missing outer predictions for {name}.")
            curve_rows.append({"group": label, "model": name, **describe_curve(early[mask], scores[mask])})

    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "fold_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv")
    pd.DataFrame(curve_rows).to_csv(output / "target_80_exploratory.csv", index=False)
    write_json(output / "experiment.json", {
        "device": "cpu", "parameters": FE4_PARAMS, "seed": SEED,
        "target": "<30 vs NO and >30",
        "two_stage": "P(readmitted) times P(<30 given readmitted).",
        "rows": len(early), "patients": int(np.unique(patients).size),
        "early_readmissions": int(early.sum()), "any_recorded_readmissions": int(any_readmission.sum()),
        "no_inpatient_rows": int(focus.sum()), "outer_folds": 5, "threshold_inner_folds": 3,
        "holdout_evaluated": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--archive", type=Path, default=ROOT / "results/round4")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-cpu-two-stage-readmission")
    args = parser.parse_args()
    run(args.data, args.archive, args.output)
