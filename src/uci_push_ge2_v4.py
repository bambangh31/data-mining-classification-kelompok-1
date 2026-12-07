"""Compare cohort-adapted LightGBM models with the locked two-stage v3 model."""

from __future__ import annotations

import json
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_push_ge2_v3 import (
    FOLDS, HIGH_CARD_COLS, OUT_DIR as V3_DIR, OUTPUT_DIR, SEED, SPLITS,
    add_causal_escalation_features, add_clinical_detail, build_unified_features,
    calibrate_cutoff, fit_target_freq_encodings, load_predictors, load_target, make_preprocessor,
)


OUT_DIR = OUTPUT_DIR / "high_risk_ge2_push_v4"
CONTROL = "V3_TwoStage_Locked"


def train_candidates(features, matrices, outcomes, groups, masks):
    early = (outcomes == 2).astype(int)
    any_readmission = (outcomes > 0).astype(int)
    names = (CONTROL, "V4_TwoStage_Weighted", "V4_Specialist", "V4_Native_ThreeClass")
    scores = {name: [np.zeros(len(features[split])) for split in SPLITS] for name in names}
    cv = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    train = features["train"]
    others = [features[split] for split in SPLITS[1:]]
    for fold, (fit, hold) in enumerate(cv.split(train, outcomes, groups), start=1):
        started = perf_counter()
        train_enc, other_enc = fit_target_freq_encodings(
            matrices["train"].iloc[fit], early[fit], groups[fit],
            [matrices["train"].iloc[hold], *(matrices[split] for split in SPLITS[1:])], HIGH_CARD_COLS, smoothing=25,
        )
        fold_frames = [pd.concat([frame, encoding], axis=1) for frame, encoding in zip(
            (train.iloc[fit], train.iloc[hold], *others), (train_enc, *other_enc),
        )]
        # Preserve the v3 feature order so the locked control can be reproduced.
        columns = list(matrices["train"].columns) + train_enc.columns.tolist()
        columns.extend(col for col in train if col not in matrices["train"])
        fold_frames = [frame[columns] for frame in fold_frames]
        prep = make_preprocessor(fold_frames[0], min_frequency=18)
        encoded = [prep.fit_transform(fold_frames[0]), *(prep.transform(frame) for frame in fold_frames[1:])]
        cats = fold_frames[0].select_dtypes(exclude="number").columns
        categories = {col: pd.CategoricalDtype(fold_frames[0][col].value_counts().loc[lambda s: s >= 15].index) for col in cats}
        native = [frame.astype(categories) for frame in fold_frames]
        ge2_fit, ge2_hold = masks["train"][fit], masks["train"][hold]

        def fit_predict(target, data, fit_rows=slice(None), hold_rows=slice(None), *, weight=1.0,
                        leaves=15, min_leaf=100, objective="binary", cls=1, extra_trees=False):
            model = lgb.LGBMClassifier(
                objective=objective, n_estimators=1300, learning_rate=0.035, num_leaves=leaves,
                min_child_samples=min_leaf, subsample=0.85, subsample_freq=1,
                colsample_bytree=0.70, reg_alpha=1.2, reg_lambda=12, extra_trees=extra_trees,
                random_state=SEED + fold, n_jobs=4, verbosity=-1, force_col_wise=True,
            )
            xf, xh, _, _ = data
            model.fit(
                xf[fit_rows], target[fit][fit_rows], sample_weight=np.where(ge2_fit[fit_rows], weight, 1.0),
                eval_set=[(xh[hold_rows], target[hold][hold_rows])],
                callbacks=[lgb.early_stopping(45, verbose=False)],
            )
            return np.concatenate([model.predict_proba(x)[:, cls] for x in data[1:]])

        any_fit, any_hold = any_readmission[fit] > 0, any_readmission[hold] > 0
        baseline = fit_predict(any_readmission, encoded) * fit_predict(early, encoded, any_fit, any_hold)
        weighted = fit_predict(any_readmission, encoded, weight=2.0) * fit_predict(
            early, encoded, any_fit, any_hold, weight=2.0, extra_trees=True,
        )
        specialist = fit_predict(early, encoded, ge2_fit, ge2_hold, leaves=9, min_leaf=65, extra_trees=True)
        multiclass = fit_predict(outcomes, native, weight=1.5, leaves=19, objective="multiclass", cls=2)
        for name, prediction in zip(names, (baseline, weighted, specialist, multiclass)):
            h, v, t = np.split(prediction, [len(hold), len(hold) + len(others[0])])
            scores[name][0][hold] = h
            scores[name][1] += v / FOLDS
            scores[name][2] += t / FOLDS
        print(f"LightGBM fold {fold}/{FOLDS}: {perf_counter() - started:.1f}s", flush=True)
    return scores


def paired_interval(y, first, second, groups):
    _, index = np.unique(groups, return_inverse=True)
    counts = [np.bincount(index, weights=w) for w in (2*y*first, y+first, 2*y*second, y+second)]
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(counts[0]), size=(4000, len(counts[0])))
    tp1, denom1, tp2, denom2 = (value[draws].sum(axis=1) for value in counts)
    return np.quantile(tp1/denom1 - tp2/denom2, [0.025, 0.975]).tolist()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw, ids, outcomes = load_predictors()
    masks = {split: raw[split].number_inpatient.ge(2).to_numpy() for split in SPLITS}
    train_mask, val_mask, test_mask = (masks[split] for split in SPLITS)
    y_train, y_val = (load_target(split)[masks[split]] for split in SPLITS[:2])
    spec = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    v3_lock = json.loads((V3_DIR / "ge2_push_v3_selection.json").read_text(encoding="utf-8"))
    bases, features = {}, {}
    for split in SPLITS:
        frame, part = raw[split], ids[split]
        history = build_unified_features(frame, part, spec["kept_features_stage2"], spec["best_fe_groups"])
        bases[split] = pd.concat([history, add_causal_escalation_features(frame, part, history)], axis=1)
        features[split] = pd.concat([bases[split], add_clinical_detail(frame, history, part)], axis=1)
    scores = train_candidates(features, bases, outcomes, ids["train"].patient_nbr.to_numpy(), masks)
    with np.load(V3_DIR / "ge2_push_v3_scores.npz") as prior:
        np.testing.assert_allclose(scores[CONTROL][2], prior[v3_lock["selected_model"]], atol=1e-10, rtol=1e-9)
    print("Reproduced the locked v3 model scores.", flush=True)

    base, weighted, specialist, native = scores.values()
    scores["V4_Conservative_Blend"] = [0.55*a + 0.20*b + 0.10*c + 0.15*d for a,b,c,d in zip(base, weighted, specialist, native)]
    stack_inputs = [
        np.column_stack([
            *(logit(values[i].clip(1e-6, 1-1e-6)) for values in (base, weighted, specialist, native)),
            np.log1p(raw[split].number_inpatient),
            np.log1p(features[split].hist_prior_encounters),
        ])
        for i, split in enumerate(SPLITS)
    ]
    meta = LogisticRegression(C=0.18, max_iter=500).fit(stack_inputs[0][train_mask], y_train)
    scores["V4_Cohort_Stack"] = [meta.predict_proba(matrix)[:, 1] for matrix in stack_inputs]

    rows = []
    for name, (oof, val, _) in scores.items():
        cutoff, selection = calibrate_cutoff(oof[train_mask], val[val_mask], y_train, y_val)
        if name == CONTROL:
            np.testing.assert_allclose(cutoff, v3_lock["locked_threshold"], rtol=0, atol=1e-12)
        vm = binary_metrics(y_val, val[val_mask], cutoff)
        rows.append({"model": name, "cutoff": cutoff, "selection": selection, "val_f1": vm["f1"]})
        print(f"{name}: validation F1={vm['f1']:.4f}, selection={selection:.4f}", flush=True)

    rows.sort(key=lambda row: row["selection"], reverse=True)
    winner = rows[0]["model"]
    write_json(OUT_DIR / "selection.json", {
        "selected_model": winner, "locked_threshold": rows[0]["cutoff"],
        "selection_rule": "Highest smoothed F1 (70% validation, 30% grouped training OOF), including locked v3",
        "test_split_previously_used": True, "test_labels_used_for_selection": False,
        "stack_coefficients": meta.coef_[0].tolist(), "stack_intercept": float(meta.intercept_[0]),
        "lightgbm_folds": FOLDS, "seed": SEED,
    })
    y_test = load_target("test")[test_mask]
    control = scores[CONTROL][2][test_mask] >= v3_lock["locked_threshold"]
    groups = ids["test"].patient_nbr.to_numpy()[test_mask]
    for row in rows:
        p = scores[row["model"]][2][test_mask]
        row.update({f"test_{key}": value for key, value in binary_metrics(y_test, p, row["cutoff"]).items()})
        row["delta_f1_ci_low"], row["delta_f1_ci_high"] = paired_interval(y_test, p >= row["cutoff"], control, groups)
    pd.DataFrame(rows).to_csv(OUT_DIR / "metrics.csv", index=False)
    np.savez_compressed(OUT_DIR / "predictions.npz", **{
        f"{name}__{split}": values[i] for name, values in scores.items() for i, split in enumerate(SPLITS)
    })
    print(f"Selected {winner}: test F1={rows[0]['test_f1']:.4f}; results in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
