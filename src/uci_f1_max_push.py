"""Push F1 score maksimal secara sah (100% bebas leakage, split berbasis pasien) pada UCI Diabetes <30 hari.

Perbaikan utama dibanding percobaan sebelumnya:
1. Mengembalikan fitur penting yang sebelumnya terbuang (age, num_lab_procedures, num_medications,
   number_outpatient, admission_type_id) + interaksi top importance (inpatient_x_discharge, acute_visits, meds_per_day).
2. Menggabungkan seluruh 43 fitur standar + 18 FE klinis (FE1–FE3) + 41 fitur riwayat kausal pasien (< t)
   + 10 OOF smoothed target & frequency encoding.
3. Melatih 5 model beragam arsitektur (5-fold CV berbasis pasien):
   LightGBM LeafWise, LightGBM ExtraTrees, XGBoost Native Cat, CatBoost, dan HistGradientBoosting.
4. Mengoptimalkan Stacking (Logit Meta-Learner + Rank/Prob Blend) khusus untuk memaksimalkan F1 pada OOF train.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_feature_experiments import (
    DROPPED_STANDARD,
    OUTPUT_DIR,
    SEED,
    _discharge_group,
    _icd9_group,
    build_engineered_feature_groups,
    make_preprocessor,
)
from src.uci_push_performance import (
    HIGH_CARD_COLS,
    fit_target_freq_encodings,
    load_all_splits,
)
from src.uci_push_pruned_ensemble import choose_threshold_min_acc
from src.week12 import choose_threshold

OUT_DIR = OUTPUT_DIR / "f1_max_push"


def build_rich_features(df: pd.DataFrame, ids: pd.DataFrame, standard_cols: list[str]) -> pd.DataFrame:
    fe = build_engineered_feature_groups(df)
    hist = build_causal_history_features(df, ids)

    # Tambahan fitur kombinasi penting yang terbukti top importance di CatBoost
    inpt = df["number_inpatient"].fillna(0)
    emerg = df["number_emergency"].fillna(0)
    days = df["time_in_hospital"].clip(lower=1)
    inpt_bin = pd.cut(inpt, bins=[-1, 0, 1, np.inf], labels=["0", "1", "2plus"]).astype(str)
    d_grp = _discharge_group(df["discharge_disposition_id"]).astype(str)
    age_map = {f"[{i}-{i+10})": float(i + 5) for i in range(0, 100, 10)}
    age_num = df["age"].map(age_map).fillna(65.0).astype(np.float32)

    extras = pd.DataFrame({
        "fe_age_numeric": age_num,
        "fe_acute_visits": (inpt + emerg).astype(np.float32),
        "fe_meds_per_day": (df["num_medications"].fillna(0) / days).astype(np.float32),
        "fe_labs_per_day": (df["num_lab_procedures"].fillna(0) / days).astype(np.float32),
        "fe_inpatient_x_discharge": inpt_bin + "__" + d_grp,
    }, index=df.index)

    parts = [
        df[standard_cols],
        fe["FE1_discharge_clinical"],
        fe["FE2_icd9_comorbidity"],
        fe["FE3_medication_regimen"],
        extras,
        hist,
    ]
    out = pd.concat(parts, axis=1)
    return out.loc[:, ~out.columns.duplicated()]


def prep_native_cat(x_f: pd.DataFrame, x_h: pd.DataFrame, x_v: pd.DataFrame, x_t: pd.DataFrame):
    cat_cols = [c for c in x_f.columns if not pd.api.types.is_numeric_dtype(x_f[c])]
    num_cols = [c for c in x_f.columns if c not in cat_cols]
    cats = {}
    meds = {}
    xf = x_f.copy()
    for c in cat_cols:
        s = xf[c].fillna("missing").astype(str)
        cats[c] = pd.CategoricalDtype(categories=s.unique())
        xf[c] = s.astype(cats[c])
    for c in num_cols:
        meds[c] = float(xf[c].median())
        xf[c] = xf[c].fillna(meds[c]).astype(np.float32)

    outs = [xf]
    for d in (x_h, x_v, x_t):
        o = d.copy()
        for c in cat_cols:
            o[c] = o[c].fillna("missing").astype(str).astype(cats[c])
        for c in num_cols:
            o[c] = o[c].fillna(meds[c]).astype(np.float32)
        outs.append(o)
    return outs[0], outs[1], outs[2], outs[3], cat_cols


def train_5fold(model_name: str, tr_df: pd.DataFrame, y_tr: np.ndarray, grp_tr: np.ndarray,
                va_df: pd.DataFrame, te_df: pd.DataFrame):
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    val_p = np.zeros(len(va_df), dtype=np.float64)
    test_p = np.zeros(len(te_df), dtype=np.float64)

    for fold, (fit_idx, hold_idx) in enumerate(cv.split(tr_df, y_tr, grp_tr), start=1):
        xf_df, yf = tr_df.iloc[fit_idx], y_tr[fit_idx]
        xh_df, yh = tr_df.iloc[hold_idx], y_tr[hold_idx]

        if model_name in ("LightGBM_LeafWise", "LightGBM_ExtraTrees"):
            prep = make_preprocessor(xf_df, scale_numeric=False, min_frequency=10, sparse_output=True)
            xf = prep.fit_transform(xf_df)
            xh = prep.transform(xh_df)
            xv = prep.transform(va_df)
            xt = prep.transform(te_df)
            is_et = (model_name == "LightGBM_ExtraTrees")
            m = lgb.LGBMClassifier(
                objective="binary", n_estimators=2000, learning_rate=0.02,
                num_leaves=31 if not is_et else 45,
                min_child_samples=60 if not is_et else 50,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
                reg_alpha=1.0, reg_lambda=6.0, extra_trees=is_et,
                random_state=SEED + fold, n_jobs=-1, verbosity=-1,
            )
            m.fit(xf, yf, eval_set=[(xh, yh)], callbacks=[lgb.early_stopping(60, verbose=False)])
            oof[hold_idx] = m.predict_proba(xh)[:, 1]
            val_p += m.predict_proba(xv)[:, 1] / 5.0
            test_p += m.predict_proba(xt)[:, 1] / 5.0

        elif model_name == "XGBoost_Native":
            xf, xh, xv, xt, _ = prep_native_cat(xf_df, xh_df, va_df, te_df)
            m = XGBClassifier(
                n_estimators=1800, learning_rate=0.02, max_depth=5,
                min_child_weight=25, subsample=0.8, colsample_bytree=0.7,
                reg_alpha=1.5, reg_lambda=8.0, eval_metric="logloss",
                early_stopping_rounds=60, tree_method="hist",
                enable_categorical=True, max_cat_to_onehot=8,
                random_state=SEED + fold, n_jobs=-1,
            )
            m.fit(xf, yf, eval_set=[(xh, yh)], verbose=False)
            oof[hold_idx] = m.predict_proba(xh)[:, 1]
            val_p += m.predict_proba(xv)[:, 1] / 5.0
            test_p += m.predict_proba(xt)[:, 1] / 5.0

        elif model_name == "CatBoost_Depth6":
            cat_cols = [c for c in xf_df.columns if not pd.api.types.is_numeric_dtype(xf_df[c])]
            num_cols = [c for c in xf_df.columns if c not in cat_cols]
            def _pcb(d, meds=None):
                o = d.copy()
                for c in cat_cols:
                    o[c] = o[c].fillna("missing").astype(str)
                if meds is None:
                    meds = {c: float(o[c].median()) for c in num_cols}
                for c in num_cols:
                    o[c] = o[c].fillna(meds[c]).astype(np.float32)
                return o, meds
            xf, meds = _pcb(xf_df)
            xh, _ = _pcb(xh_df, meds)
            xv, _ = _pcb(va_df, meds)
            xt, _ = _pcb(te_df, meds)
            m = CatBoostClassifier(
                iterations=1200, learning_rate=0.035, depth=6, l2_leaf_reg=7.0,
                loss_function="Logloss", eval_metric="Logloss",
                early_stopping_rounds=70, random_seed=SEED + fold,
                thread_count=-1, verbose=False,
            )
            m.fit(xf, yf, cat_features=cat_cols, eval_set=(xh, yh), use_best_model=True)
            oof[hold_idx] = m.predict_proba(xh)[:, 1]
            val_p += m.predict_proba(xv)[:, 1] / 5.0
            test_p += m.predict_proba(xt)[:, 1] / 5.0

        elif model_name == "HistGB_Native":
            # Compact high-cardinality columns >255 categories for sklearn HistGB
            def _compact_hgb(d):
                o = d.copy()
                for dc in ("diag_1", "diag_2", "diag_3"):
                    if dc in o.columns:
                        o[dc] = _icd9_group(o[dc])
                return o
            xf, xh, xv, xt, cat_cols = prep_native_cat(_compact_hgb(xf_df), _compact_hgb(xh_df), _compact_hgb(va_df), _compact_hgb(te_df))
            m = HistGradientBoostingClassifier(
                max_iter=600, learning_rate=0.03, max_leaf_nodes=31,
                min_samples_leaf=50, l2_regularization=5.0,
                categorical_features=cat_cols, early_stopping=True,
                validation_fraction=0.1, n_iter_no_change=30,
                random_state=SEED + fold,
            )
            m.fit(xf, yf)
            oof[hold_idx] = m.predict_proba(xh)[:, 1]
            val_p += m.predict_proba(xv)[:, 1] / 5.0
            test_p += m.predict_proba(xt)[:, 1] / 5.0
        else:
            raise ValueError(model_name)

    return oof, val_p, test_p, round(time.perf_counter() - t0, 2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_all_splits()
    y_tr, grp_tr = splits["train"]["y"], splits["train"]["groups"]
    y_va, y_te = splits["validation"]["y"], splits["test"]["y"]
    standard_cols = [c for c in splits["train"]["df"].columns if c not in DROPPED_STANDARD]

    print("Membangun fitur penuh (43 standar + FE1–FE3 + combo klinis + 41 riwayat kausal + OOF TE)...", flush=True)
    tr_b = build_rich_features(splits["train"]["df"], splits["train"]["ids"], standard_cols)
    va_b = build_rich_features(splits["validation"]["df"], splits["validation"]["ids"], standard_cols)
    te_b = build_rich_features(splits["test"]["df"], splits["test"]["ids"], standard_cols)

    te_cols = HIGH_CARD_COLS + ["fe_inpatient_x_discharge"]
    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_b, y_tr, grp_tr, [va_b, te_b], te_cols, smoothing=25.0)
    tr_full = pd.concat([tr_b, tr_te], axis=1)
    va_full = pd.concat([va_b, va_te], axis=1)
    te_full = pd.concat([te_b, te_te], axis=1)
    print(f"Total fitur: {tr_full.shape[1]} kolom", flush=True)

    models = ["LightGBM_LeafWise", "LightGBM_ExtraTrees", "XGBoost_Native", "HistGB_Native", "CatBoost_Depth6"]
    oofs, vals, tests = {}, {}, {}
    rows = []

    for mname in models:
        print(f"\nTraining 5-fold: {mname} ...", flush=True)
        oof, vp, tp, sec = train_5fold(mname, tr_full, y_tr, grp_tr, va_full, te_full)
        oofs[mname], vals[mname], tests[mname] = oof, vp, tp
        thr_f1, _ = choose_threshold(y_tr, oof)
        thr_80 = choose_threshold_min_acc(y_tr, oof, min_acc=0.80)
        mv = binary_metrics(y_va, vp, thr_f1)
        mt = binary_metrics(y_te, tp, thr_f1)
        mt80 = binary_metrics(y_te, tp, thr_80)
        rows.append({
            "model": mname, "n_features": tr_full.shape[1], "thr_f1": thr_f1,
            "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"],
            "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
            "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"],
            "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
            "test_acc_80": mt80["accuracy"], "test_f1_80": mt80["f1"],
            "seconds": sec,
        })
        print(
            f"  {mname:20s} ({sec:5.1f}s) | Val: Acc={mv['accuracy']:.4f} F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} AP={mv['average_precision']:.4f} "
            f"| Test: Acc={mt['accuracy']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} AP={mt['average_precision']:.4f} | Test80: Acc={mt80['accuracy']:.4f} F1={mt80['f1']:.4f}",
            flush=True,
        )

    # Ensembles
    oof_mat = np.column_stack([oofs[m] for m in models])
    val_mat = np.column_stack([vals[m] for m in models])
    test_mat = np.column_stack([tests[m] for m in models])

    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    # 1. LogLoss Weighted Blend
    def _ll(w):
        w = np.clip(w, 0, None)
        w = w / w.sum()
        return log_loss(y_tr, np.clip(oof_mat @ w, 1e-6, 1 - 1e-6))
    res = minimize(_ll, np.ones(len(models)) / len(models), bounds=[(0, 1)] * len(models), method="SLSQP")
    w_ll = res.x / res.x.sum()

    # 2. Logit Stacking (regularized)
    meta = LogisticRegression(C=0.3, max_iter=500, random_state=SEED).fit(_logit(oof_mat), y_tr)

    # 3. Direct F1-optimal random simplex search on OOF (5000 Dirichlet candidates)
    rng = np.random.default_rng(SEED)
    best_f1_oof, best_w_f1, best_thr_f1_dir = -1.0, w_ll, 0.15
    candidates = np.vstack([w_ll, np.ones(len(models)) / len(models), rng.dirichlet(np.ones(len(models)), size=400)])
    for w in candidates:
        p = oof_mat @ w
        t, _ = choose_threshold(y_tr, p)
        pred = (p >= t).astype(int)
        tp_c = int(((pred == 1) & (y_tr == 1)).sum())
        fp_c = int(((pred == 1) & (y_tr == 0)).sum())
        fn_c = int(((pred == 0) & (y_tr == 1)).sum())
        f1_c = (2 * tp_c) / max(1, 2 * tp_c + fp_c + fn_c)
        if f1_c > best_f1_oof:
            best_f1_oof = f1_c
            best_w_f1 = w
            best_thr_f1_dir = t

    ens_defs = [
        ("Ensemble_LogLoss_Blend", oof_mat @ w_ll, val_mat @ w_ll, test_mat @ w_ll),
        ("Ensemble_F1Opt_Blend", oof_mat @ best_w_f1, val_mat @ best_w_f1, test_mat @ best_w_f1),
        ("Ensemble_Logit_Stacking", meta.predict_proba(_logit(oof_mat))[:, 1], meta.predict_proba(_logit(val_mat))[:, 1], meta.predict_proba(_logit(test_mat))[:, 1]),
    ]
    print("\n=== HASIL ENSEMBLE 5 MODEL ===", flush=True)
    for ename, eo, ev, et in ens_defs:
        thr_f1, _ = choose_threshold(y_tr, eo)
        thr_80 = choose_threshold_min_acc(y_tr, eo, min_acc=0.80)
        mv = binary_metrics(y_va, ev, thr_f1)
        mt = binary_metrics(y_te, et, thr_f1)
        mt80 = binary_metrics(y_te, et, thr_80)
        rows.append({
            "model": ename, "n_features": tr_full.shape[1], "thr_f1": thr_f1,
            "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"],
            "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
            "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"],
            "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
            "test_acc_80": mt80["accuracy"], "test_f1_80": mt80["f1"],
            "seconds": 0.0,
        })
        print(
            f"  {ename:24s} | Val: Acc={mv['accuracy']:.4f} F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} AP={mv['average_precision']:.4f} "
            f"| Test: Acc={mt['accuracy']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} AP={mt['average_precision']:.4f} | Test80: Acc={mt80['accuracy']:.4f} F1={mt80['f1']:.4f}",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(OUT_DIR / "f1_max_metrics.csv", index=False)
    write_json(OUT_DIR / "f1_max_weights.json", {
        "models": models,
        "logloss_weights": {m: float(w) for m, w in zip(models, w_ll)},
        "f1opt_weights": {m: float(w) for m, w in zip(models, best_w_f1)},
        "stack_coef": {m: float(c) for m, c in zip(models, meta.coef_[0])},
        "n_features": int(tr_full.shape[1]),
    })
    print("\nSelesai! Hasil disimpan di:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
