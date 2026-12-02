"""Audit UCI threshold results and compare pooled and subgroup CatBoost CPU models."""

import argparse
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.model_selection import StratifiedGroupKFold

from scripts.uci_cpu_precision_floor import MIN_PRECISION, METRICS, constrained_cutoff
from scripts.uci_round4_cpu_ranking import load_development_data
from scripts.uci_round4_push import CB_COMPACT_CATS, ClinicalFeatureBuilderFE4
from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.uci_lightgbm_search import SEED


PARAMS = {
    "task_type": "CPU", "iterations": 270, "depth": 5, "learning_rate": 0.07,
    "l2_leaf_reg": 10.0, "border_count": 32, "rsm": 0.65, "one_hot_max_size": 12,
    "max_ctr_complexity": 1, "cat_features": CB_COMPACT_CATS,
    "thread_count": 6, "random_seed": SEED, "verbose": False, "allow_writing_files": False,
}
MODELS = ("catboost_pooled", "catboost_subgroup")


def run(data, raw, reference, output):
    frame, y = load_development_data(data)
    source_columns = ["encounter_id", "patient_nbr", "number_inpatient", "readmitted"]
    source = pd.read_csv(raw, usecols=source_columns).set_index("encounter_id", verify_integrity=True)
    original = source.loc[frame["encounter_id"]]
    patients = frame["patient_nbr"].to_numpy()
    focus = frame["number_inpatient"].astype(int).eq(0).to_numpy()
    assert np.array_equal(patients, original["patient_nbr"])
    assert np.array_equal(frame["number_inpatient"].astype(int), original["number_inpatient"])
    assert np.array_equal(y, original["readmitted"].eq("<30"))
    if (set(pd.read_csv(data / "ids_test.csv")["patient_nbr"]) & set(patients)):
        raise ValueError("Development and test patients overlap.")

    builder = ClinicalFeatureBuilderFE4()
    full_features = builder.transform(frame).set_index("encounter_id")
    visit_count = frame.groupby("patient_nbr")["encounter_id"].transform("size")
    last_visit = frame.groupby("patient_nbr")["encounter_id"].transform("max")
    preceding = frame.loc[visit_count.gt(1) & frame["encounter_id"].lt(last_visit)]
    truncated_features = builder.transform(preceding).set_index("encounter_id")
    assert_frame_equal(full_features.loc[truncated_features.index], truncated_features, check_exact=False)
    numeric = full_features.select_dtypes(include="number").drop(columns="patient_nbr")
    categories = full_features[CB_COMPACT_CATS].fillna("__MISSING__").astype(str)
    features = pd.concat([numeric, categories], axis=1)

    old = pd.read_csv(reference / "fold_metrics.csv")
    for key, value in {
        "accuracy": (old.tp + old.tn) / old.rows,
        "precision": old.tp / (old.tp + old.fp),
        "recall": old.tp / (old.tp + old.fn),
        "f1": 2 * old.tp / (2 * old.tp + old.fp + old.fn),
    }.items():
        assert np.allclose(old[key], value)
    limited = old["policy"].isin(["precision_floor", "inner_selected"])
    assert old.loc[limited, "inner_precision"].ge(MIN_PRECISION).all()
    ref = old.loc[
        old["policy"].eq("global_f1_reference")
        | (old["policy"].eq("precision_floor") & old["model"].isin(["baseline", "lightgbm_fe4"]))
    ].copy()
    ref["configuration"] = ref["model"].map({"baseline": "lightgbm_base_same_floor", "lightgbm_fe4": "lightgbm_fe4_same_floor"})
    ref.loc[ref["policy"].eq("global_f1_reference"), "configuration"] = "lightgbm_base_global_f1"

    def predict(model, train, evaluate):
        fit = train[focus[train]] if model == "catboost_subgroup" else train
        classifier = CatBoostClassifier(**PARAMS).fit(features.iloc[fit], y[fit])
        return classifier.predict_proba(features.iloc[evaluate])[:, 1]

    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for fold, (train, evaluate) in enumerate(outer.split(features, y, patients), 1):
        assert not np.intersect1d(patients[train], patients[evaluate]).size
        eval_focus = evaluate[focus[evaluate]]
        assert ref.loc[ref.fold.eq(fold), "rows"].eq(len(eval_focus)).all()
        assert ref.loc[ref.fold.eq(fold), "positives"].eq(y[eval_focus].sum()).all()
        for model in MODELS:
            calibration = np.full(len(train), np.nan)
            inner = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
            for fit, holdout in inner.split(features.iloc[train], y[train], patients[train]):
                assert not np.intersect1d(patients[train[fit]], patients[train[holdout]]).size
                subgroup_holdout = holdout[focus[train[holdout]]]
                calibration[subgroup_holdout] = predict(model, train[fit], train[subgroup_holdout])
            train_focus = focus[train]
            assert np.isfinite(calibration[train_focus]).all()
            cutoff, inner_p, inner_f1, feasible = constrained_cutoff(
                y[train][train_focus], calibration[train_focus], MIN_PRECISION,
            )
            scores = predict(model, train, eval_focus)
            result = binary_metrics(y[eval_focus], scores, cutoff)
            rows.append({
                "fold": fold, "policy": "precision_floor", "model": model, "configuration": model,
                "rows": len(eval_focus), "positives": int(y[eval_focus].sum()), "threshold": cutoff,
                "inner_feasible": feasible, "inner_precision": inner_p, "inner_f1": inner_f1,
                "at_precision_floor": result["precision"] >= MIN_PRECISION,
                **{key: result[key] for key in (*METRICS, "tn", "fp", "fn", "tp")},
            })
            print(f"Fold {fold}/5: {model} evaluated.", flush=True)

    result = pd.concat([ref, pd.DataFrame(rows)], ignore_index=True)
    configs = result.groupby("configuration", sort=False)
    summary = configs[METRICS].agg(["mean", "std"])
    summary.columns = ["_".join(key) for key in summary.columns]
    summary["folds_at_precision_floor"] = configs["at_precision_floor"].sum()
    for key in ("tn", "fp", "fn", "tp"):
        summary[key] = configs[key].sum()
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "fold_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv")
    write_json(output / "audit.json", {
        "raw_label_mismatches": 0, "raw_subgroup_mismatches": 0, "development_test_patient_overlap": 0,
        "development_rows": len(y), "focus_rows": int(focus.sum()), "focus_positives": int(y[focus].sum()),
        "preceding_encounters_in_future_row_removal_check": len(preceding),
        "previous_confusion_matrix_metrics_recomputed": len(old),
        "outer_folds": 5, "inner_folds": 3, "precision_floor": MIN_PRECISION,
        "set_test_evaluated": False, "catboost_parameters": PARAMS,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--raw", type=Path, default=ROOT / "data/uci/diabetic_data.csv")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/uci-cpu-precision-floor")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-cpu-catboost-audit")
    args = parser.parse_args()
    run(args.data, args.raw, args.reference, args.output)
