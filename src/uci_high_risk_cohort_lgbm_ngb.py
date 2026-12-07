"""Eksperimen khusus Kohort Risiko Tinggi (number_inpatient >= 2) pada UCI Diabetes
(target readmitted < 30 hari, model khusus LightGBM & NGBoost + Ensemble 2-Model).

Pembagian pasien tetap 100% terpisah (0 overlap pasien antara train, validation, dan test).
Riwayat kausal pasien dihitung terlebih dahulu pada seluruh kunjungan pasien (< t) sebelum
memfilter kohort number_inpatient >= 2, sehingga informasi masa lalu tetap utuh & 100% bebas leakage.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeRegressor

from src.mining import binary_metrics, positive_probability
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
from src.uci_push_performance import HIGH_CARD_COLS, fit_target_freq_encodings, load_all_splits
from src.week12 import choose_threshold

OUT_DIR = OUTPUT_DIR / "high_risk_inpatient_ge2"


def build_cohort_features(df: pd.DataFrame, ids: pd.DataFrame, standard_cols: list[str]) -> pd.DataFrame:
    fe = build_engineered_feature_groups(df)
    hist = build_causal_history_features(df, ids)

    inpt = df["number_inpatient"].fillna(0)
    emerg = df["number_emergency"].fillna(0)
    outpt = df["number_outpatient"].fillna(0)
    days = df["time_in_hospital"].clip(lower=1)
    d_grp = _discharge_group(df["discharge_disposition_id"]).astype(str)
    age_map = {f"[{i}-{i+10})": float(i + 5) for i in range(0, 100, 10)}

    extras = pd.DataFrame({
        "fe_age_numeric": df["age"].map(age_map).fillna(65.0).astype(np.float32),
        "fe_acute_visits": (inpt + emerg).astype(np.float32),
        "fe_total_visits": (inpt + emerg + outpt).astype(np.float32),
        "fe_inpatient_share": (inpt / (inpt + emerg + outpt + 1.0)).astype(np.float32),
        "fe_meds_per_day": (df["num_medications"].fillna(0) / days).astype(np.float32),
        "fe_labs_per_day": (df["num_lab_procedures"].fillna(0) / days).astype(np.float32),
        "fe_inpatient_bin_ge2": pd.cut(inpt, bins=[1, 2, 3, 5, np.inf], labels=["2", "3", "4_5", "6plus"]).astype(str),
        "fe_inpatient_x_discharge": pd.cut(inpt, bins=[1, 2, 3, np.inf], labels=["2", "3", "4plus"]).astype(str) + "__" + d_grp,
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


def rank_features_lgb(tr_df: pd.DataFrame, y_tr: np.ndarray, grp_tr: np.ndarray) -> pd.DataFrame:
    cat_cols = [c for c in tr_df.columns if not pd.api.types.is_numeric_dtype(tr_df[c])]
    num_cols = [c for c in tr_df.columns if c not in cat_cols]
    X = tr_df.copy()
    for c in cat_cols:
        X[c] = X[c].fillna("missing").astype(str).astype("category")
    for c in num_cols:
        X[c] = X[c].fillna(X[c].median()).astype(np.float32)

    cv = StratifiedGroupKFold(n_splits=5)
    gains = np.zeros(X.shape[1], dtype=np.float64)
    for fold, (fi, hi) in enumerate(cv.split(X, y_tr, grp_tr), start=1):
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=1000, learning_rate=0.02,
            num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=8.0,
            random_state=SEED + fold, n_jobs=-1, verbosity=-1,
        )
        m.fit(X.iloc[fi], y_tr[fi], eval_set=[(X.iloc[hi], y_tr[hi])], callbacks=[lgb.early_stopping(50, verbose=False)])
        gains += m.booster_.feature_importance(importance_type="gain") / 5.0
    imp = pd.DataFrame({"feature": X.columns, "gain": gains}).sort_values("gain", ascending=False).reset_index(drop=True)
    return imp


def run_lgb_5fold(cfg: dict, tr_df: pd.DataFrame, y_tr: np.ndarray, grp_tr: np.ndarray,
                  va_df: pd.DataFrame, te_df: pd.DataFrame):
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    vp = np.zeros(len(va_df), dtype=np.float64)
    tp = np.zeros(len(te_df), dtype=np.float64)
    for fold, (fi, hi) in enumerate(cv.split(tr_df, y_tr, grp_tr), start=1):
        prep = make_preprocessor(tr_df.iloc[fi], scale_numeric=False, min_frequency=10, sparse_output=True)
        xf = prep.fit_transform(tr_df.iloc[fi])
        xh = prep.transform(tr_df.iloc[hi])
        xv = prep.transform(va_df)
        xt = prep.transform(te_df)
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=2000, learning_rate=cfg["lr"],
            num_leaves=cfg["num_leaves"], min_child_samples=cfg["min_child_samples"],
            subsample=0.8, subsample_freq=1, colsample_bytree=cfg["colsample"],
            reg_alpha=cfg["reg_alpha"], reg_lambda=cfg["reg_lambda"],
            extra_trees=cfg.get("extra_trees", False),
            random_state=SEED + fold, n_jobs=-1, verbosity=-1,
        )
        m.fit(xf, y_tr[fi], eval_set=[(xh, y_tr[hi])], callbacks=[lgb.early_stopping(60, verbose=False)])
        oof[hi] = m.predict_proba(xh)[:, 1]
        vp += m.predict_proba(xv)[:, 1] / 5.0
        tp += m.predict_proba(xt)[:, 1] / 5.0
    return oof, vp, tp, round(time.perf_counter() - t0, 2)


def run_ngb_5fold(cfg: dict, tr_df: pd.DataFrame, y_tr: np.ndarray, grp_tr: np.ndarray,
                  va_df: pd.DataFrame, te_df: pd.DataFrame):
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    vp = np.zeros(len(va_df), dtype=np.float64)
    tp = np.zeros(len(te_df), dtype=np.float64)

    def _compact(d):
        o = d.copy()
        for dc in ("diag_1", "diag_2", "diag_3"):
            if dc in o.columns:
                o[dc] = _icd9_group(o[dc])
        return o

    tr_c, va_c, te_c = _compact(tr_df), _compact(va_df), _compact(te_df)
    for fold, (fi, hi) in enumerate(cv.split(tr_c, y_tr, grp_tr), start=1):
        prep = make_preprocessor(tr_c.iloc[fi], scale_numeric=False, min_frequency=50, sparse_output=False)
        xf = np.asarray(prep.fit_transform(tr_c.iloc[fi]), dtype=np.float32)
        xh = np.asarray(prep.transform(tr_c.iloc[hi]), dtype=np.float32)
        xv = np.asarray(prep.transform(va_c), dtype=np.float32)
        xt = np.asarray(prep.transform(te_c), dtype=np.float32)
        m = NGBClassifier(
            Dist=Bernoulli,
            Base=DecisionTreeRegressor(max_depth=cfg["max_depth"], min_samples_leaf=cfg["min_samples_leaf"], random_state=SEED + fold),
            n_estimators=cfg["n_estimators"], learning_rate=cfg["lr"],
            minibatch_frac=0.75, col_sample=cfg.get("col_sample", 0.8),
            random_state=SEED + fold, verbose=False,
        )
        m.fit(xf, y_tr[fi])
        oof[hi] = positive_probability(m, xh)
        vp += positive_probability(m, xv) / 5.0
        tp += positive_probability(m, xt) / 5.0
    return oof, vp, tp, round(time.perf_counter() - t0, 2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_all_splits()
    standard_cols = [c for c in splits["train"]["df"].columns if c not in DROPPED_STANDARD]

    # Bangun fitur penuh dulu pada seluruh kunjungan (agar riwayat kausal < t akurat), lalu filter number_inpatient >= 2
    tr_all = build_cohort_features(splits["train"]["df"], splits["train"]["ids"], standard_cols)
    va_all = build_cohort_features(splits["validation"]["df"], splits["validation"]["ids"], standard_cols)
    te_all = build_cohort_features(splits["test"]["df"], splits["test"]["ids"], standard_cols)

    m_tr = splits["train"]["df"]["number_inpatient"].to_numpy() >= 2
    m_va = splits["validation"]["df"]["number_inpatient"].to_numpy() >= 2
    m_te = splits["test"]["df"]["number_inpatient"].to_numpy() >= 2

    tr_b, y_tr, grp_tr = tr_all.loc[m_tr].reset_index(drop=True), splits["train"]["y"][m_tr], splits["train"]["groups"][m_tr]
    va_b, y_va = va_all.loc[m_va].reset_index(drop=True), splits["validation"]["y"][m_va]
    te_b, y_te = te_all.loc[m_te].reset_index(drop=True), splits["test"]["y"][m_te]

    print(f"Kohort Risiko Tinggi (number_inpatient >= 2):", flush=True)
    print(f"  Train={len(y_tr):,} (pos={y_tr.sum():,}, {y_tr.mean():.2%}) | Val={len(y_va):,} (pos={y_va.sum():,}, {y_va.mean():.2%}) | Test={len(y_te):,} (pos={y_te.sum():,}, {y_te.mean():.2%})", flush=True)

    # OOF target & freq encoding khusus pada kohort >= 2
    te_cols = HIGH_CARD_COLS + ["fe_inpatient_x_discharge"]
    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_b, y_tr, grp_tr, [va_b, te_b], te_cols, smoothing=15.0)
    tr_full = pd.concat([tr_b, tr_te], axis=1)
    va_full = pd.concat([va_b, va_te], axis=1)
    te_full = pd.concat([te_b, te_te], axis=1)

    print("\n=== 1. Baseline 43 Fitur Standar Khusus Kohort >= 2 ===", flush=True)
    base_lgb_cfg = {"lr": 0.02, "num_leaves": 15, "min_child_samples": 40, "colsample": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0}
    base_ngb_cfg = {"max_depth": 3, "min_samples_leaf": 30, "n_estimators": 150, "lr": 0.03, "col_sample": 0.85}
    rows = []

    for label, fn, cfg in [
        ("LGB_Baseline_43fitur", run_lgb_5fold, base_lgb_cfg),
        ("NGB_Baseline_43fitur", run_ngb_5fold, base_ngb_cfg),
    ]:
        oof, vp, tp, sec = fn(cfg, tr_full[standard_cols], y_tr, grp_tr, va_full[standard_cols], te_full[standard_cols])
        thr, _ = choose_threshold(y_tr, oof)
        mv, mt = binary_metrics(y_va, vp, thr), binary_metrics(y_te, tp, thr)
        rows.append({"model": label, "n_features": len(standard_cols), "thr_oof": thr,
                     "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
                     "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"], "seconds": sec})
        print(f"  {label:24s} | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} | Test Acc={mt['accuracy']:.4f} Prec={mt['precision']:.4f} Rec={mt['recall']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f}", flush=True)

    print("\n=== 2. Pruning Gain Importance Khusus Kohort >= 2 (LightGBM Sweep) ===", flush=True)
    imp = rank_features_lgb(tr_full, y_tr, grp_tr)
    imp.to_csv(OUT_DIR / "feature_importance_ge2.csv", index=False)
    print("Top 12 fitur kohort >= 2:", imp["feature"].head(12).tolist(), flush=True)

    best_k, best_val_score = 30, -1.0
    sweep_rows = []
    for k in (15, 25, 35, 50, tr_full.shape[1]):
        cols_k = imp["feature"].head(k).tolist()
        oof, vp, tp, sec = run_lgb_5fold(base_lgb_cfg, tr_full[cols_k], y_tr, grp_tr, va_full[cols_k], te_full[cols_k])
        thr, _ = choose_threshold(y_tr, oof)
        mv, mt = binary_metrics(y_va, vp, thr), binary_metrics(y_te, tp, thr)
        sweep_rows.append({"top_k": k, "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
                           "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"]})
        print(f"  Top-{k:3d} | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} AP={mv['average_precision']:.4f} | Test F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f}", flush=True)
        if mv["roc_auc"] > best_val_score:
            best_val_score, best_k = mv["roc_auc"], k
    pd.DataFrame(sweep_rows).to_csv(OUT_DIR / "pruning_sweep_ge2.csv", index=False)
    print(f">>> Jumlah fitur terbaik pada Validasi: Top-{best_k}", flush=True)

    cols_best = imp["feature"].head(best_k).tolist()

    print(f"\n=== 3. Tuning LightGBM & NGBoost pada Top-{best_k} Fitur Kohort >= 2 ===", flush=True)
    lgb_cfgs = [
        ("LGB_T1_Leaves15_Reg", {"lr": 0.015, "num_leaves": 15, "min_child_samples": 45, "colsample": 0.65, "reg_alpha": 1.5, "reg_lambda": 10.0}),
        ("LGB_T2_Leaves7_StrongReg", {"lr": 0.015, "num_leaves": 7, "min_child_samples": 60, "colsample": 0.65, "reg_alpha": 2.0, "reg_lambda": 15.0}),
        ("LGB_T3_ExtraTrees15", {"lr": 0.02, "num_leaves": 15, "min_child_samples": 40, "colsample": 0.70, "reg_alpha": 1.5, "reg_lambda": 10.0, "extra_trees": True}),
    ]
    ngb_cfgs = [
        ("NGB_T1_D3_200", {"max_depth": 3, "min_samples_leaf": 35, "n_estimators": 200, "lr": 0.025, "col_sample": 0.80}),
        ("NGB_T2_D4_200", {"max_depth": 4, "min_samples_leaf": 45, "n_estimators": 200, "lr": 0.025, "col_sample": 0.75}),
        ("NGB_T3_D5_200", {"max_depth": 5, "min_samples_leaf": 60, "n_estimators": 200, "lr": 0.025, "col_sample": 0.75}),
    ]

    preds = {}
    best_lgb, best_lgb_auc = None, -1.0
    best_ngb, best_ngb_auc = None, -1.0

    for name, cfg in lgb_cfgs:
        oof, vp, tp, sec = run_lgb_5fold(cfg, tr_full[cols_best], y_tr, grp_tr, va_full[cols_best], te_full[cols_best])
        preds[name] = (oof, vp, tp)
        thr, _ = choose_threshold(y_tr, oof)
        mv, mt = binary_metrics(y_va, vp, thr), binary_metrics(y_te, tp, thr)
        rows.append({"model": name, "n_features": best_k, "thr_oof": thr,
                     "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
                     "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"], "seconds": sec})
        print(f"  {name:24s} ({sec:4.1f}s) | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} | Test Acc={mt['accuracy']:.4f} Prec={mt['precision']:.4f} Rec={mt['recall']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f}", flush=True)
        if mv["roc_auc"] > best_lgb_auc:
            best_lgb_auc, best_lgb = mv["roc_auc"], name

    for name, cfg in ngb_cfgs:
        oof, vp, tp, sec = run_ngb_5fold(cfg, tr_full[cols_best], y_tr, grp_tr, va_full[cols_best], te_full[cols_best])
        preds[name] = (oof, vp, tp)
        thr, _ = choose_threshold(y_tr, oof)
        mv, mt = binary_metrics(y_va, vp, thr), binary_metrics(y_te, tp, thr)
        rows.append({"model": name, "n_features": best_k, "thr_oof": thr,
                     "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
                     "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"], "seconds": sec})
        print(f"  {name:24s} ({sec:4.1f}s) | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} | Test Acc={mt['accuracy']:.4f} Prec={mt['precision']:.4f} Rec={mt['recall']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f}", flush=True)
        if mv["roc_auc"] > best_ngb_auc:
            best_ngb_auc, best_ngb = mv["roc_auc"], name

    print(f"\n=== 4. Ensemble 2-Model ({best_lgb} + {best_ngb}) pada Kohort >= 2 ===", flush=True)
    lo, lv, lt = preds[best_lgb]
    no, nv, nt = preds[best_ngb]
    oof_2, val_2, te_2 = np.column_stack([lo, no]), np.column_stack([lv, nv]), np.column_stack([lt, nt])

    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    res = minimize(lambda w: log_loss(y_tr, np.clip(oof_2 @ (w / w.sum()), 1e-6, 1 - 1e-6)),
                   np.array([0.5, 0.5]), bounds=[(0, 1), (0, 1)], method="SLSQP")
    w2 = res.x / res.x.sum()
    meta = LogisticRegression(C=0.5, max_iter=500, random_state=SEED).fit(_logit(oof_2), y_tr)

    for ename, eo, ev, et in [
        ("Ensemble_LGB_NGB_Blend", oof_2 @ w2, val_2 @ w2, te_2 @ w2),
        ("Ensemble_LGB_NGB_Stack", meta.predict_proba(_logit(oof_2))[:, 1], meta.predict_proba(_logit(val_2))[:, 1], meta.predict_proba(_logit(te_2))[:, 1]),
    ]:
        thr, _ = choose_threshold(y_tr, eo)
        mv, mt = binary_metrics(y_va, ev, thr), binary_metrics(y_te, et, thr)
        rows.append({"model": ename, "n_features": best_k, "thr_oof": thr,
                     "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
                     "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"], "seconds": 0.0})
        print(f"  {ename:24s} | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} | Test Acc={mt['accuracy']:.4f} Prec={mt['precision']:.4f} Rec={mt['recall']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} AP={mt['average_precision']:.4f}", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / "high_risk_ge2_metrics.csv", index=False)
    write_json(OUT_DIR / "summary.json", {
        "cohort": "number_inpatient >= 2",
        "train_n": int(len(y_tr)), "val_n": int(len(y_va)), "test_n": int(len(y_te)),
        "best_k": best_k, "selected_features": cols_best,
        "best_lgb": best_lgb, "best_ngb": best_ngb,
        "blend_weights": {best_lgb: float(w2[0]), best_ngb: float(w2[1])},
    })
    print("\nSelesai! Hasil disimpan di:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
