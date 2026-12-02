"""Compare EBM and LightGBM on the same compact UCI feature set and patient folds.

This experiment additionally uses interpret-core==0.7.8.
"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

from interpret.glassbox import ExplainableBoostingClassifier
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold

from scripts.uci_cpu_precision_floor import fe4_scores
from scripts.uci_cpu_two_stage_readmission import METRICS, describe_curve
from scripts.uci_round4_cpu_ranking import load_development_data
from scripts.uci_round4_push import ClinicalFeatureBuilderFE4
from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.uci_lightgbm_search import SEED
from src.week12 import choose_threshold


NUMERIC = (
    "age_num", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses", "n_meds_active",
    "insulin_active", "med_change_flag", "comorb_count", "prior_enc_count", "log_enc_id_gap",
    "mean_inp_prior", "prev_los", "cum_short_gap_15_incl",
)
CATEGORIES = (
    "discharge_disposition_id", "admission_source_id", "admission_type_id",
    "medical_specialty", "diag_1_grp", "diag_2_grp", "diag_3_grp", "A1Cresult", "max_glu_serum",
)
INTERACTIONS = [
    ("number_inpatient", "discharge_disposition_id"), ("prior_enc_count", "log_enc_id_gap"),
    ("prior_enc_count", "number_inpatient"), ("age_num", "discharge_disposition_id"),
    ("diag_1_grp", "discharge_disposition_id"), ("number_inpatient", "number_emergency"),
]
EBM_PARAMS = {
    "feature_types": ["continuous"] * len(NUMERIC) + ["nominal"] * len(CATEGORIES),
    "interactions": INTERACTIONS, "max_bins": 64, "max_interaction_bins": 16,
    "max_rounds": 700, "learning_rate": 0.04, "min_samples_leaf": 25,
    "validation_size": 0, "outer_bags": 1, "n_jobs": 4, "random_state": SEED,
}
MODELS = ("lightgbm_compact", "ebm", "equal_blend")


def run(data, archive, output):
    frame, y = load_development_data(data)
    patients = frame["patient_nbr"].to_numpy()
    focus = frame["number_inpatient"].eq("0").to_numpy()
    schema = json.loads((data / "feature_schema.json").read_text(encoding="utf-8"))
    frequency = schema["rare_category_min_frequency"]
    features = ClinicalFeatureBuilderFE4().transform(frame)
    numeric_frame = features[list(NUMERIC)].replace([np.inf, -np.inf], np.nan)
    numeric = sparse.csr_matrix(numeric_frame.to_numpy(dtype=np.float32))
    categories = features[list(CATEGORIES)].fillna("__MISSING__").astype(str)
    ebm_features = pd.concat([numeric_frame, categories], axis=1)
    with np.load(archive / "oof_predictions.npz") as historical:
        if not np.array_equal(y, historical["y_dev"]):
            raise ValueError("Development labels differ from the Round 4 archive.")
        reference = historical["LGB_LeafWise_FE4"]

    def predict(train, evaluate):
        ebm = ExplainableBoostingClassifier(**EBM_PARAMS).fit(ebm_features.iloc[train], y[train])
        p_ebm = ebm.predict_proba(ebm_features.iloc[evaluate])[:, 1]
        p_lgbm = fe4_scores(numeric, categories, y, train, evaluate, frequency)
        return {"lightgbm_compact": p_lgbm, "ebm": p_ebm, "equal_blend": (p_ebm + p_lgbm) / 2}

    rows = []
    oof = {name: np.full(len(y), np.nan) for name in MODELS}
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for fold, (train, evaluate) in enumerate(outer.split(frame, y, patients), 1):
        if np.intersect1d(patients[train], patients[evaluate]).size:
            raise ValueError(f"Patient overlap in fold {fold}.")
        with np.load(archive / f"fold_{fold}_preds.npz") as earlier:
            if not np.array_equal(reference[evaluate], earlier["LGB_LeafWise_FE4"]):
                raise ValueError(f"Fold {fold} does not match the Round 4 archive.")
        inner = StratifiedGroupKFold(3, shuffle=True, random_state=SEED)
        fit, calibration = next(inner.split(frame.iloc[train], y[train], patients[train]))
        fit, calibration = train[fit], train[calibration]
        if np.intersect1d(patients[fit], patients[calibration]).size:
            raise ValueError(f"Calibration patient overlap in fold {fold}.")
        calibration_scores = predict(fit, calibration)
        print(f"Fold {fold}/5: patient-held-out thresholds ready.", flush=True)
        predictions = predict(train, evaluate)
        for name, scores in predictions.items():
            oof[name][evaluate] = scores
            for group, fit_mask, eval_mask in (
                ("all", np.ones(len(calibration), dtype=bool), np.ones(len(evaluate), dtype=bool)),
                ("no_inpatient", focus[calibration], focus[evaluate]),
            ):
                threshold, _ = choose_threshold(y[calibration][fit_mask], calibration_scores[name][fit_mask])
                result = binary_metrics(y[evaluate][eval_mask], scores[eval_mask], threshold)
                rows.append({
                    "fold": fold, "group": group, "model": name, "threshold": threshold,
                    **{key: result[key] for key in (*METRICS, "tp", "tn", "fp", "fn")},
                })
        print(f"Fold {fold}/5: evaluated.", flush=True)

    results = pd.DataFrame(rows)
    summary = results.groupby(["group", "model"], sort=False)[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    curves = []
    for group, mask in [("all", np.ones(len(y), dtype=bool)), ("no_inpatient", focus)]:
        for model, scores in (oof | {"round4_lightgbm": reference}).items():
            if not np.isfinite(scores).all():
                raise ValueError(f"Missing evaluation scores for {model}.")
            curves.append({"group": group, "model": model, **describe_curve(y[mask], scores[mask])})

    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "fold_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv")
    pd.DataFrame(curves).to_csv(output / "target_80_exploratory.csv", index=False)
    write_json(output / "experiment.json", {
        "device": "CPU", "interpret_core_version": version("interpret-core"), "ebm_parameters": EBM_PARAMS,
        "numeric_features": list(NUMERIC), "categorical_features": list(CATEGORIES),
        "rows": len(y), "patients": int(np.unique(patients).size), "outer_folds": 5,
        "threshold_selection": "Maximize F1 on one prespecified patient-held-out split inside each outer training fold.",
        "target": "<30 vs >30 and NO", "holdout_evaluated": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--archive", type=Path, default=ROOT / "results/round4")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-cpu-ebm-readmission")
    args = parser.parse_args()
    run(args.data, args.archive, args.output)
