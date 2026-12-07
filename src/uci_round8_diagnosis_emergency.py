"""Test targeted diagnosis and prior emergency-use interactions with LightGBM FE4."""

import hashlib
import json
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold

from scripts.uci_round3_pipeline import RAW_NUMERIC
from scripts.uci_round4_push import ClinicalFeatureBuilderFE4, FoldFeatureBundleFE4, fit_predict_leafwise
from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_annual_utilization import paired_f1_interval
from src.uci_round5_blend import DATA_DIR, RESULTS, SEED, SINGLE, load_dev

OUTPUT = RESULTS / "round8"
REFERENCE = "fe4"
INTERACTIONS = "fe4_diagnosis_emergency"
MODELS = (REFERENCE, INTERACTIONS)
DIAGNOSES = (
    "diabetes", "circulatory", "respiratory", "digestive", "genitourinary", "neoplasms",
    "musculoskeletal", "injury", "infectious", "mental", "endocrine_other", "external_supp", "other",
)


def load_development():
    ids, y = load_dev()
    cleaned = pd.read_csv(DATA_DIR / "cleaned.csv", dtype=str, keep_default_na=False, na_values=[""])
    cleaned["encounter_id"] = cleaned.encounter_id.astype(np.int64)
    cleaned["patient_nbr"] = cleaned.patient_nbr.astype(np.int64)
    cleaned = cleaned.set_index("encounter_id", verify_integrity=True).loc[ids.encounter_id].reset_index()
    if not np.array_equal(cleaned.patient_nbr, ids.patient_nbr) or not np.array_equal(cleaned.readmitted == "<30", y):
        raise ValueError("Clinical rows do not align with development IDs and targets")
    for column in RAW_NUMERIC:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").astype(np.float64)
    return cleaned.drop(columns="readmitted"), y


def interaction_features(fe, focus):
    has_er = fe.number_emergency.to_numpy() >= 1
    repeat_er = fe.number_emergency.to_numpy() >= 2
    diagnoses = fe[["diag_1_grp", "diag_2_grp", "diag_3_grp"]].to_numpy()
    columns = {}
    for category in DIAGNOSES:
        present = (diagnoses == category).any(axis=1) & focus
        columns[f"{category}_er_0"] = present & ~has_er
        columns[f"{category}_er_1"] = present & has_er & ~repeat_er
        columns[f"{category}_er_2plus"] = present & repeat_er
    return sparse.csr_matrix(np.column_stack(list(columns.values())), dtype=np.float32), list(columns)


def score_fold(fit, held, fe, extras, y, top_k):
    matrices = FoldFeatureBundleFE4(top_k_ohe=top_k).fit_transform_pair(
        fe.iloc[fit], y[fit], fe.iloc[held], sparse_only=True,
    )
    base_fit, base_eval = matrices["X_tr_fs"], matrices["X_va_fs"]
    return {
        REFERENCE: fit_predict_leafwise(base_fit, y[fit], base_eval),
        INTERACTIONS: fit_predict_leafwise(
            sparse.hstack([base_fit, extras[fit]], format="csr"), y[fit],
            sparse.hstack([base_eval, extras[held]], format="csr"),
        ),
    }


def main():
    frame, y = load_development()
    patients = frame.patient_nbr.to_numpy()
    focus = (frame.number_inpatient.eq(0) & frame.discharge_disposition_id.eq("1")).to_numpy()
    audit = pd.read_csv(RESULTS / "round7" / "subgroup_errors.csv")
    expected = audit.loc[audit.dimension.eq("prior_inpatient_and_discharge") & audit.group.eq("0 / Home")].iloc[0]
    if focus.sum() != expected.encounters or y[focus].sum() != expected.positives:
        raise ValueError("Focus group no longer matches the Round 7 audit")
    config = json.loads((RESULTS / "round4" / "cv_results.json").read_text(encoding="utf-8"))
    cutoff = config["locked_max_f1_thresholds"][SINGLE]
    top_k = config["top_k_ohe"]
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(frame, y, patients))
    fe = ClinicalFeatureBuilderFE4().transform(frame)
    extras, interaction_names = interaction_features(fe, focus)
    if extras[~focus].nnz or extras.shape[1] != len(interaction_names):
        raise ValueError("Interaction matrix violates the focus-group rule")

    protocol = {
        "target": "readmitted <30 days", "models": MODELS, "classifier": SINGLE,
        "folds": len(folds), "fold_seed": SEED, "top_k_ohe": top_k,
        "threshold": cutoff, "threshold_source": "Historical Round 4 threshold fixed for both variants",
        "focus": "no recorded prior inpatient visit and discharge home (code 1)",
        "features": interaction_names,
        "feature_placement": "Append after common fold-specific FE4 fitting and feature selection",
        "lightgbm_version": version("lightgbm"), "test_evaluated": False,
        "selection_note": "Exploratory OOF comparison. The subgroup was identified using the same development cohort.",
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "protocol.json", protocol)
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    digest.update(y.tobytes())
    digest.update(json.dumps(protocol, sort_keys=True).encode())
    for source in (__file__, "scripts/uci_round4_push.py", "scripts/uci_round3_pipeline.py"):
        with open(source, "rb") as file:
            digest.update(file.read())
    signature = digest.hexdigest()

    scores = {model: np.full(len(y), np.nan) for model in MODELS}
    fold_rows = []
    matched = {model: np.zeros(len(y), dtype=bool) for model in MODELS}
    for i, (fit, held) in enumerate(folds, 1):
        if np.intersect1d(patients[fit], patients[held]).size:
            raise ValueError(f"Patient overlap in fold {i}")
        path = OUTPUT / f"fold_{i}_scores.npz"
        predictions = None
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved["signature"].item() == signature and np.array_equal(saved["held"], held):
                    predictions = {model: saved[model] for model in MODELS}
        if predictions is None:
            print(f"Training paired LightGBM models in fold {i}/{len(folds)}", flush=True)
            predictions = score_fold(fit, held, fe, extras, y, top_k)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, signature=signature, held=held, **predictions)
            temp.replace(path)
        focus_held = held[focus[held]]
        alerts = np.count_nonzero(predictions[REFERENCE][focus[held]] >= cutoff)
        for model, score in predictions.items():
            scores[model][held] = score
            for scope, mask in (("all", np.ones(len(held), dtype=bool)), ("focus", focus[held])):
                fold_rows.append({"fold": i, "model": model, "scope": scope,
                                  **binary_metrics(y[held][mask], score[mask], cutoff)})
            ranked = np.argsort(-score[focus[held]], kind="stable")
            matched[model][focus_held[ranked[:alerts]]] = True
        print(f"Verified checkpoint for fold {i}/{len(folds)}", flush=True)

    summary = pd.DataFrame([
        {"model": model, "scope": scope, "rows": int(mask.sum()), "positives": int(y[mask].sum()),
         "threshold": cutoff, **binary_metrics(y[mask], score[mask], cutoff)}
        for model, score in scores.items()
        for scope, mask in (("all", np.ones(len(y), dtype=bool)), ("focus", focus))
    ])
    deltas = {}
    for scope, mask in (("all", np.ones(len(y), dtype=bool)), ("focus", focus)):
        baseline, variant = [binary_metrics(y[mask], scores[model][mask], cutoff) for model in MODELS]
        deltas[scope] = {
            "delta_f1": variant["f1"] - baseline["f1"],
            "delta_recall": variant["recall"] - baseline["recall"],
            "delta_average_precision": variant["average_precision"] - baseline["average_precision"],
            "delta_f1_bootstrap_ci95": paired_f1_interval(
                y[mask], scores[REFERENCE][mask] >= cutoff, scores[INTERACTIONS][mask] >= cutoff, patients[mask],
            ),
        }
    matched_counts = {model: {"alerts": int(flags.sum()), "true_positives": int(y[flags].sum())}
                      for model, flags in matched.items()}
    if matched_counts[REFERENCE]["alerts"] != matched_counts[INTERACTIONS]["alerts"]:
        raise ValueError("The focus-group alert budgets do not match")
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUTPUT / "fold_metrics.csv", index=False)
    write_json(OUTPUT / "comparison.json", {
        "deltas": deltas, "focus_fold_matched_alerts": matched_counts,
        "historical_test_evaluated": False,
    })
    print(summary[["model", "scope", "f1", "recall", "average_precision", "tp", "fp"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
