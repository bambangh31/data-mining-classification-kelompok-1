"""Patient-grouped LightGBM/NGBoost experiment for <30-day readmission at inpatient >=2."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import NUMERIC, TARGET, make_target, write_json
from src.uci_feature_experiments import DATA_DIR, OUTPUT_DIR, SEED, _icd9_group, make_preprocessor
from src.uci_push_ge2_v2 import add_causal_escalation_features, run_ngb_5fold_w1
from src.uci_push_performance import HIGH_CARD_COLS, build_unified_features, fit_target_freq_encodings


OUT_DIR = OUTPUT_DIR / "high_risk_ge2_push_v3"
SPLITS = ("train", "validation", "test")
FOLDS = 7


def load_predictors():
    clean = DATA_DIR / "cleaned.csv"
    raw = pd.read_csv(clean, dtype=str, usecols=lambda col: col != TARGET)
    raw[NUMERIC] = raw[NUMERIC].apply(pd.to_numeric)
    raw = raw.set_index("encounter_id", verify_integrity=True)
    ids = {name: pd.read_csv(DATA_DIR / f"ids_{name}.csv", dtype=str) for name in SPLITS}
    patients = pd.concat([part.assign(split=name) for name, part in ids.items()])
    if patients.encounter_id.duplicated().any() or patients.groupby("patient_nbr").split.nunique().max() != 1:
        raise ValueError("An encounter or patient appears in multiple partitions.")
    frames = {}
    for name, part in ids.items():
        frame = raw.loc[part.encounter_id].reset_index(drop=True)
        if not frame.patient_nbr.equals(part.patient_nbr):
            raise ValueError(f"Patient IDs are misaligned in {name}.")
        frames[name] = frame.drop(columns="patient_nbr")

    train_ids = set(ids["train"].encounter_id)
    train_outcomes = pd.concat([
        chunk.loc[chunk.encounter_id.isin(train_ids)]
        for chunk in pd.read_csv(clean, dtype=str, usecols=["encounter_id", TARGET], chunksize=10000)
    ]).set_index("encounter_id").loc[ids["train"].encounter_id]
    outcomes = make_target(train_outcomes, "multiclass").to_numpy()
    if not np.array_equal(outcomes == 2, load_target("train")):
        raise ValueError("Multiclass and binary training outcomes are misaligned.")
    return frames, ids, outcomes


def load_target(name):
    return pd.read_csv(DATA_DIR / f"y_{name}.csv").target.to_numpy()


def add_clinical_detail(raw, history, ids):
    features = raw[[
        "age", "admission_type_id", "num_lab_procedures", "num_medications", "number_outpatient",
        "change", "A1Cresult", "max_glu_serum",
    ]].copy()
    for col in ("diag_1", "diag_2", "diag_3"):
        code = raw[col].fillna("missing")
        features[f"{col}_stem"] = code.str.split(".", n=1, regex=False).str[0]
        features[f"{col}_group"] = _icd9_group(raw[col])
    for other in ("diag_2", "diag_3"):
        features[f"diag_1_{other}_groups"] = features["diag_1_group"] + "|" + features[f"{other}_group"]
    features["admission_discharge"] = (
        raw.admission_source_id.fillna("missing") + "|" + raw.discharge_disposition_id.fillna("missing")
    )
    features["inpt_share"] = raw.number_inpatient / (
        1 + raw.number_inpatient + raw.number_emergency + raw.number_outpatient
    )
    features["inpt_vs_observed_prior"] = raw.number_inpatient - history.hist_prior_encounters

    order = np.argsort(ids.encounter_id.to_numpy(dtype=np.int64), kind="stable")
    patients = ids.patient_nbr.iloc[order]
    for col in ("number_inpatient", "number_emergency", "number_outpatient"):
        sorted_values = raw[col].iloc[order]
        prior_max = sorted_values.groupby(patients).cummax().groupby(patients).shift()
        features[f"{col}_past_max"] = prior_max
        features[f"{col}_above_past_max"] = raw[col] - prior_max
    diagnosis = features.diag_1_stem.iloc[order]
    features["past_same_primary_diagnosis"] = diagnosis.groupby([patients, diagnosis]).cumcount()
    return features


def run_lightgbm(bases, details, top, y_multi, groups, masks):
    train, val, test = (bases[name] for name in SPLITS)
    early = (y_multi == 2).astype(int)
    configs = {
        "LGB_Top40": ("top", "binary", 23, 80, 1.0, False),
        "LGB_Full_NewHistory": ("full", "binary", 23, 80, 1.0, False),
        "LGB_Full_ExtraTrees": ("full", "binary", 31, 60, 1.0, True),
        "LGB_Full_CohortWeighted": ("full", "binary", 15, 100, 1.7, False),
        "LGB_Full_ThreeClass": ("full", "multiclass", 17, 90, 1.0, False),
        "LGB_Full_TwoStage": ("full", "two_stage", 15, 100, 1.0, False),
    }
    scores = {name: [np.zeros(len(frame)) for frame in (train, val, test)] for name in configs}
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (fit, hold) in enumerate(cv.split(train, y_multi, groups), start=1):
        started = perf_counter()
        fit_enc, eval_enc = fit_target_freq_encodings(
            train.iloc[fit], early[fit], groups[fit], [train.iloc[hold], val, test], HIGH_CARD_COLS, smoothing=25,
        )
        fold_frames = [pd.concat([frame, encoding, detail], axis=1) for frame, encoding, detail in zip(
            (train.iloc[fit], train.iloc[hold], val, test), (fit_enc, *eval_enc),
            (details["train"].iloc[fit], details["train"].iloc[hold], details["validation"], details["test"]),
        )]
        matrices = {}
        for view, subset in (("top", top), ("full", list(fold_frames[0].columns))):
            data = [frame[subset] for frame in fold_frames]
            prep = make_preprocessor(data[0], min_frequency=18)
            matrices[view] = [prep.fit_transform(data[0]), *(prep.transform(frame) for frame in data[1:])]

        # Use the held-out patients for early stopping, never for the feature encodings.
        for name, (view, objective, leaves, min_leaf, weight, extra) in configs.items():
            x_fit, x_hold, x_val, x_test = matrices[view]

            def predict(labels, fit_rows, hold_rows, task="binary", positive=1):
                model = lgb.LGBMClassifier(
                    objective=task, n_estimators=1300, learning_rate=0.035, num_leaves=leaves,
                    min_child_samples=min_leaf, subsample=0.85, subsample_freq=1,
                    colsample_bytree=0.70, reg_alpha=1.2, reg_lambda=12, extra_trees=extra,
                    random_state=SEED + fold, n_jobs=4, verbosity=-1, force_col_wise=True,
                )
                fit_weights = np.where(masks["train"][fit][fit_rows], weight, 1)
                model.fit(
                    x_fit[fit_rows], labels[fit][fit_rows], sample_weight=fit_weights,
                    eval_set=[(x_hold[hold_rows], labels[hold][hold_rows])],
                    callbacks=[lgb.early_stopping(45, verbose=False)],
                )
                return np.concatenate([
                    model.predict_proba(matrix, validate_features=False)[:, positive]
                    for matrix in (x_hold, x_val, x_test)
                ])

            if objective == "two_stage":
                any_readmission = (y_multi > 0).astype(int)
                probability = predict(any_readmission, slice(None), slice(None)) * predict(
                    early, any_readmission[fit] > 0, any_readmission[hold] > 0,
                )
            else:
                labels = y_multi if objective == "multiclass" else early
                positive = 2 if objective == "multiclass" else 1
                probability = predict(labels, slice(None), slice(None), objective, positive)
            scores[name][0][hold], val_score, test_score = np.split(probability, [len(hold), len(hold) + len(val)])
            scores[name][1] += val_score / FOLDS
            scores[name][2] += test_score / FOLDS
        print(f"LightGBM fold {fold}/{FOLDS}: {perf_counter() - started:.1f}s", flush=True)
    return scores


def calibrate_cutoff(train_scores, val_scores, y_train, y_val):
    """Favor broad F1 plateaus across OOF and validation instead of a single score cutoff."""
    grid = np.unique(np.quantile(val_scores, np.linspace(0.12, 0.70, 117)))

    def f1_curve(scores, target):
        decisions = scores[:, None] >= grid
        return 2 * (decisions.T @ target) / (decisions.sum(axis=0) + target.sum())

    train_curve = f1_curve(train_scores, y_train)
    val_curve = f1_curve(val_scores, y_val)
    smooth = np.convolve(0.3 * train_curve + 0.7 * val_curve, np.ones(9) / 9, mode="valid")
    index = int(smooth.argmax()) + 4
    return float(grid[index]), float(smooth.max())


def stack(scores, names, mask, y):
    matrices = [np.column_stack([scores[name][index] for name in names]) for index in range(3)]
    matrices = [logit(matrix.clip(1e-6, 1 - 1e-6)) for matrix in matrices]
    model = LogisticRegression(C=0.3, max_iter=500).fit(matrices[0][mask], y[mask])
    return [model.predict_proba(matrix)[:, 1] for matrix in matrices], {
        "intercept": float(model.intercept_[0]), "coefficients": dict(zip(names, model.coef_[0].tolist())),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, ids, y_multi = load_predictors()
    y_train = load_target("train")
    y_val = load_target("validation")
    groups = ids["train"].patient_nbr.to_numpy()
    masks = {name: frame.number_inpatient.to_numpy() >= 2 for name, frame in frames.items()}
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    pruned = json.loads((OUTPUT_DIR / "performance_push_pruned/pruned_summary.json").read_text(encoding="utf-8"))
    bases, details = {}, {}
    for name in SPLITS:
        raw, part = frames[name], ids[name]
        base = build_unified_features(raw, part, summary["kept_features_stage2"], summary["best_fe_groups"])
        extra = add_causal_escalation_features(raw, part, base)
        bases[name] = pd.concat([base, extra], axis=1)
        details[name] = add_clinical_detail(raw, base, part)
    top = pruned["selected_features"] + extra.columns.tolist()
    print(f"Partitions: {[(name, len(frames[name]), masks[name].sum()) for name in SPLITS]}", flush=True)

    # NGBoost uses compact diagnosis categories and drops all target/frequency encoded inputs.
    ngb_columns = [col for col in top if col in bases["train"].columns]
    train, val, test = (bases[name][ngb_columns] for name in SPLITS)
    print("Fitting NGBoost D5", flush=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        ngb = executor.submit(run_ngb_5fold_w1, train, y_train, groups, val, test)
        scores = run_lightgbm(bases, details, top, y_multi, groups, masks)
        oof, validation, test_scores, seconds = ngb.result()
    scores["NGBoost_D5"] = [oof, validation, test_scores]
    print(f"NGBoost D5: {seconds:.1f}s", flush=True)

    costs = {}
    lgb_names = [name for name in scores if name.startswith("LGB_")]
    scores["Blend_LGB_NGB"] = [np.mean([values[i] for values in scores.values()], axis=0) for i in range(3)]
    for name, members in (("Stack_LGB", lgb_names), ("Stack_LGB_NGB", [*lgb_names, "NGBoost_D5"])):
        scores[name], costs[name] = stack(scores, members, masks["train"], y_train)

    rows = []
    for name, (oof, validation, _) in scores.items():
        threshold, selection_score = calibrate_cutoff(
            oof[masks["train"]], validation[masks["validation"]], y_train[masks["train"]], y_val[masks["validation"]],
        )
        val_metrics = binary_metrics(y_val[masks["validation"]], validation[masks["validation"]], threshold)
        rows.append({"model": name, "threshold": threshold, "selection_score": selection_score,
                     **{f"val_{key}_ge2": value for key, value in val_metrics.items()}})
        print(f"{name}: validation F1={val_metrics['f1']:.4f}, selection score={selection_score:.4f}", flush=True)

    rows.sort(key=lambda row: row["selection_score"], reverse=True)
    winner = rows[0]["model"]
    protocol = {
        "selected_model": winner, "locked_threshold": rows[0]["threshold"],
        "selection": "Maximum smoothed F1 (70% validation, 30% training OOF)",
        "threshold_grid": "Validation probability quantiles from 0.12 to 0.70, 117 points, 9-point moving average",
        "lightgbm_folds": FOLDS, "ngboost_folds": 5, "seed": SEED,
        "patient_disjoint": True, "test_labels_used_for_selection": False,
        "test_split_reused_from_v2": True, "stack": costs,
    }
    write_json(OUT_DIR / "ge2_push_v3_selection.json", protocol)
    y_test = load_target("test")
    for row in rows:
        probability = scores[row["model"]][2]
        metrics = binary_metrics(y_test[masks["test"]], probability[masks["test"]], row["threshold"])
        row.update({f"test_{key}_ge2": value for key, value in metrics.items()})
        row["test_roc_auc_all"] = roc_auc_score(y_test, probability)
    pd.DataFrame(rows).to_csv(OUT_DIR / "ge2_push_v3_metrics.csv", index=False)
    np.savez_compressed(OUT_DIR / "ge2_push_v3_scores.npz", **{name: values[2] for name, values in scores.items()})
    print(f"Selected {winner}: test F1={rows[0]['test_f1_ge2']:.4f}; results in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
