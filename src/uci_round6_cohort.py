"""Compare the project and documented restricted UCI cohorts with LightGBM FE4."""

import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts.uci_round3_pipeline import SEED, load_cleaned_splits
from scripts.uci_round4_push import ClinicalFeatureBuilderFE4, FoldFeatureBundleFE4, fit_predict_leafwise
from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.uci_annual_utilization import paired_f1_interval
from src.uci_round5_blend import historical_cutoff

OUTPUT = ROOT / "results" / "round6"
REFERENCE = "project"
RESTRICTED = "documented_restrictions"
DISCHARGE_CODES = (11, 13, 14, 19, 20, 21)
VALID_GENDERS = ("Female", "Male")


def eligible_encounters():
    raw = pd.read_csv(
        ROOT / "data" / "raw" / "diabetic_data.csv",
        usecols=["encounter_id", "gender", "discharge_disposition_id"],
    )
    if raw.encounter_id.duplicated().any():
        raise ValueError("Raw encounter identifiers must be unique")
    keep = raw.gender.isin(VALID_GENDERS) & ~raw.discharge_disposition_id.isin(DISCHARGE_CODES)
    return pd.Index(raw.loc[keep, "encounter_id"])


def features(frame):
    return ClinicalFeatureBuilderFE4().transform(frame.drop(columns=["readmitted", "y"]))


def predict(fit_features, y_fit, eval_features, top_k_ohe):
    bundle = FoldFeatureBundleFE4(top_k_ohe=top_k_ohe).fit_transform_pair(
        fit_features, y_fit, eval_features, sparse_only=True,
    )
    score = fit_predict_leafwise(bundle["X_tr_fs"], y_fit, bundle["X_va_fs"])
    if len(score) != len(eval_features) or not np.isfinite(score).all():
        raise ValueError("Unexpected LightGBM predictions")
    return score


def describe(frame):
    return {"encounters": len(frame), "patients": int(frame.patient_nbr.nunique()),
            "positives": int(frame.y.sum())}


def main():
    dev, test, _, _, _ = load_cleaned_splits()
    eligible = eligible_encounters()
    dev_mask = dev.encounter_id.isin(eligible).to_numpy()
    test_mask = test.encounter_id.isin(eligible).to_numpy()
    if dev_mask.sum() + test_mask.sum() != len(eligible):
        raise ValueError("Documented raw cohort does not match the project subset")

    project_indices = np.arange(len(dev))
    variant_indices = {REFERENCE: project_indices, RESTRICTED: project_indices[dev_mask]}
    y_dev = dev.y.to_numpy()
    groups = dev.patient_nbr.to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(dev, y_dev, groups))
    for fit, held in folds:
        if np.intersect1d(groups[fit], groups[held]).size:
            raise ValueError("Patient overlap within development folds")

    config_path = ROOT / "results" / "round4" / "cv_results.json"
    top_k_ohe = json.loads(config_path.read_text(encoding="utf-8"))["top_k_ohe"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "target": "readmitted <30 days",
        "model": "LGB_LeafWise_FE4",
        "top_k_ohe": top_k_ohe,
        "lightgbm_version": version("lightgbm"),
        "fold_seed": SEED,
        "folds": len(folds),
        "threshold_rule": "maximize pooled development OOF F1 on the same ascending 0.05–0.55 grid",
        "excluded_discharge_codes": DISCHARGE_CODES,
        "valid_genders": VALID_GENDERS,
        "history": "rebuild FE4 encounter history within each cohort",
        "development": {name: describe(dev.iloc[rows]) for name, rows in variant_indices.items()},
        "raw_documented_cohort_encounters": len(eligible),
        "article_cohort_encounters": 75081,
        "test_history": "Previously evaluated historical test partition",
        "primary_comparison": "both models on the same retained historical test encounters",
    }
    write_json(OUTPUT / "protocol.json", protocol)
    dev_features = {name: features(dev.iloc[rows]) for name, rows in variant_indices.items()}
    oof = {name: np.full(len(dev), np.nan) for name in variant_indices}
    for name, rows in variant_indices.items():
        model_features = dev_features[name]
        for fold_number, (fit, held) in enumerate(folds, 1):
            print(f"{name}: development fold {fold_number} / {len(folds)}", flush=True)
            fit_mask = np.isin(rows, fit)
            held_mask = np.isin(rows, held)
            oof[name][rows[held_mask]] = predict(
                model_features.iloc[fit_mask], y_dev[rows[fit_mask]],
                model_features.iloc[held_mask], top_k_ohe,
            )
        if not np.isfinite(oof[name][rows]).all():
            raise ValueError(f"Missing out-of-fold scores for {name}")

    cutoffs = {name: historical_cutoff(y_dev[rows], oof[name][rows])
               for name, rows in variant_indices.items()}
    protocol["locked_thresholds"] = cutoffs
    write_json(OUTPUT / "protocol.json", protocol)

    shared_test = test.loc[test_mask]
    scores = {}
    for name, evaluation in ((REFERENCE, test), (RESTRICTED, shared_test)):
        print(f"{name}: full development fit and historical test scoring", flush=True)
        rows = variant_indices[name]
        scores[name] = predict(dev_features[name], y_dev[rows], features(evaluation), top_k_ohe)

    y_test = test.y.to_numpy()
    y_shared = y_test[test_mask]
    cases = (
        ("full_test", REFERENCE, y_test, scores[REFERENCE]),
        ("shared_test", REFERENCE, y_shared, scores[REFERENCE][test_mask]),
        ("shared_test", RESTRICTED, y_shared, scores[RESTRICTED]),
    )
    metrics = pd.DataFrame([
        {"evaluation": label, "cohort": name, "encounters": len(y), "positives": int(y.sum()),
         "threshold": cutoffs[name], **binary_metrics(y, score, cutoffs[name])}
        for label, name, y, score in cases
    ])
    before = scores[REFERENCE][test_mask] >= cutoffs[REFERENCE]
    after = scores[RESTRICTED] >= cutoffs[RESTRICTED]
    delta = metrics.iloc[2].f1 - metrics.iloc[1].f1
    interval = paired_f1_interval(y_shared, before, after, shared_test.patient_nbr.to_numpy())
    metrics.to_csv(OUTPUT / "test_metrics.csv", index=False)
    write_json(OUTPUT / "comparison.json", {
        "full_test": describe(test), "shared_test": describe(shared_test),
        "delta_f1": float(delta), "paired_patient_bootstrap_ci95": interval,
        "project_total": describe(pd.concat([dev, test], ignore_index=True)),
        "restricted_total": describe(pd.concat([dev.loc[dev_mask], shared_test], ignore_index=True)),
    })
    print(metrics[["evaluation", "cohort", "threshold", "accuracy", "precision", "recall", "f1"]]
          .to_string(index=False), flush=True)
    print(f"Paired F1 delta: {delta:.6f}, 95% CI: {interval}", flush=True)


if __name__ == "__main__":
    main()
