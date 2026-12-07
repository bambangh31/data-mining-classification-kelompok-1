"""Lanjutan eksperimen khusus LightGBM & NGBoost pada UCI Diabetes (readmitted < 30 hari, Top-35 fitur):
1. Hyperparameter tuning LightGBM (regularisasi, leaves, min_child_samples) pada 5-fold CV berbasis pasien.
2. Hyperparameter tuning NGBoost Direct (depth 3/4/5, n_estimators 250-350, min_samples_leaf) pada 5-fold CV.
3. Ensemble 2-model khusus (LightGBM + NGBoost: Weighted Blend & Logit Stacking).
4. Verifikasi pada set uji independen (n = 14.978) + analisis kesalahan per kelompok number_inpatient (0, 1, 2+).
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
from src.uci_feature_experiments import OUTPUT_DIR, SEED, _icd9_group, make_preprocessor
from src.uci_push_performance import (
    HIGH_CARD_COLS,
    build_unified_features,
    fit_target_freq_encodings,
    load_all_splits,
)
from src.uci_push_pruned_ensemble import choose_threshold_min_acc
from src.week12 import choose_threshold

OUT_DIR = OUTPUT_DIR / "lgbm_ngboost_continue"


def run_lgb_cfg(cfg: dict, tr_df: pd.DataFrame, y_tr: np.ndarray, grp_tr: np.ndarray,
                va_df: pd.DataFrame, te_df: pd.DataFrame):
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    vp = np.zeros(len(va_df), dtype=np.float64)
    tp = np.zeros(len(te_df), dtype=np.float64)

    for fold, (fit_idx, hold_idx) in enumerate(cv.split(tr_df, y_tr, grp_tr), start=1):
        prep = make_preprocessor(tr_df.iloc[fit_idx], scale_numeric=False, min_frequency=10, sparse_output=True)
        xf = prep.fit_transform(tr_df.iloc[fit_idx])
        xh = prep.transform(tr_df.iloc[hold_idx])
        xv = prep.transform(va_df)
        xt = prep.transform(te_df)
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=2500, learning_rate=cfg["lr"],
            num_leaves=cfg["num_leaves"], min_child_samples=cfg["min_child_samples"],
            subsample=0.8, subsample_freq=1, colsample_bytree=cfg["colsample"],
            reg_alpha=cfg["reg_alpha"], reg_lambda=cfg["reg_lambda"],
            extra_trees=cfg.get("extra_trees", False),
            random_state=SEED + fold, n_jobs=-1, verbosity=-1,
        )
        m.fit(xf, y_tr[fit_idx], eval_set=[(xh, y_tr[hold_idx])], callbacks=[lgb.early_stopping(70, verbose=False)])
        oof[hold_idx] = m.predict_proba(xh)[:, 1]
        vp += m.predict_proba(xv)[:, 1] / 5.0
        tp += m.predict_proba(xt)[:, 1] / 5.0
    return oof, vp, tp, round(time.perf_counter() - t0, 2)


def run_ngb_cfg(cfg: dict, tr_df: pd.DataFrame, y_tr: np.ndarray, grp_tr: np.ndarray,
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
    for fold, (fit_idx, hold_idx) in enumerate(cv.split(tr_c, y_tr, grp_tr), start=1):
        prep = make_preprocessor(tr_c.iloc[fit_idx], scale_numeric=False, min_frequency=250, sparse_output=False)
        xf = np.asarray(prep.fit_transform(tr_c.iloc[fit_idx]), dtype=np.float32)
        xh = np.asarray(prep.transform(tr_c.iloc[hold_idx]), dtype=np.float32)
        xv = np.asarray(prep.transform(va_c), dtype=np.float32)
        xt = np.asarray(prep.transform(te_c), dtype=np.float32)
        m = NGBClassifier(
            Dist=Bernoulli,
            Base=DecisionTreeRegressor(
                max_depth=cfg["max_depth"],
                min_samples_leaf=cfg["min_samples_leaf"],
                random_state=SEED + fold,
            ),
            n_estimators=cfg["n_estimators"],
            learning_rate=cfg["lr"],
            minibatch_frac=0.75,
            col_sample=cfg.get("col_sample", 0.85),
            random_state=SEED + fold,
            verbose=False,
        )
        m.fit(xf, y_tr[fit_idx])
        oof[hold_idx] = positive_probability(m, xh)
        vp += positive_probability(m, xv) / 5.0
        tp += positive_probability(m, xt) / 5.0
    return oof, vp, tp, round(time.perf_counter() - t0, 2)


def subgroup_report(y_true: np.ndarray, probs: np.ndarray, thr: float, inpatient_s: pd.Series, model_name: str) -> list[dict]:
    pred = (probs >= thr).astype(int)
    bins = np.where(inpatient_s == 0, "0", np.where(inpatient_s == 1, "1", "2+"))
    out = []
    for grp in ("0", "1", "2+"):
        mask = (bins == grp)
        yt, yp = y_true[mask], pred[mask]
        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        tn = int(((yp == 0) & (yt == 0)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        out.append({
            "model": model_name, "inpatient_group": grp, "n": int(mask.sum()),
            "positives": int(yt.sum()), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        })
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    pruned = json.loads((OUTPUT_DIR / "performance_push_pruned/pruned_summary.json").read_text(encoding="utf-8"))
    kept, best_fe, top35 = summary["kept_features_stage2"], summary["best_fe_groups"], pruned["selected_features"]

    splits = load_all_splits()
    y_tr, grp_tr = splits["train"]["y"], splits["train"]["groups"]
    y_va, y_te = splits["validation"]["y"], splits["test"]["y"]

    tr_b = build_unified_features(splits["train"]["df"], splits["train"]["ids"], kept, best_fe)
    va_b = build_unified_features(splits["validation"]["df"], splits["validation"]["ids"], kept, best_fe)
    te_b = build_unified_features(splits["test"]["df"], splits["test"]["ids"], kept, best_fe)
    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_b, y_tr, grp_tr, [va_b, te_b], HIGH_CARD_COLS, smoothing=25.0)

    tr35 = pd.concat([tr_b, tr_te], axis=1)[top35]
    va35 = pd.concat([va_b, va_te], axis=1)[top35]
    te35 = pd.concat([te_b, te_te], axis=1)[top35]

    print("=== 1. TUNING LIGHTGBM (Top-35 Fitur, 5-fold CV) ===", flush=True)
    lgb_grid = [
        {"name": "LGB_T1_Default31", "lr": 0.02, "num_leaves": 31, "min_child_samples": 60, "colsample": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"name": "LGB_T2_Shallow15_Reg", "lr": 0.015, "num_leaves": 15, "min_child_samples": 100, "colsample": 0.65, "reg_alpha": 2.0, "reg_lambda": 12.0},
        {"name": "LGB_T3_Balanced23", "lr": 0.015, "num_leaves": 23, "min_child_samples": 80, "colsample": 0.65, "reg_alpha": 1.5, "reg_lambda": 10.0},
        {"name": "LGB_T4_ExtraTrees31", "lr": 0.02, "num_leaves": 31, "min_child_samples": 70, "colsample": 0.7, "reg_alpha": 1.5, "reg_lambda": 8.0, "extra_trees": True},
    ]
    tuning_rows = []
    lgb_preds = {}
    best_lgb_name, best_lgb_auc = None, -1.0

    for cfg in lgb_grid:
        oof, vp, tp, sec = run_lgb_cfg(cfg, tr35, y_tr, grp_tr, va35, te35)
        thr_f1, _ = choose_threshold(y_tr, oof)
        thr_80 = choose_threshold_min_acc(y_tr, oof, min_acc=0.80)
        mv = binary_metrics(y_va, vp, thr_f1)
        mt = binary_metrics(y_te, tp, thr_f1)
        mt80 = binary_metrics(y_te, tp, thr_80)
        lgb_preds[cfg["name"]] = (oof, vp, tp)
        tuning_rows.append({
            "family": "LightGBM", "config": cfg["name"], "seconds": sec, "thr_f1": thr_f1,
            "val_acc": mv["accuracy"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
            "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
            "test_acc_80": mt80["accuracy"], "test_f1_80": mt80["f1"],
        })
        print(f"  {cfg['name']:22s} ({sec:5.1f}s) | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} | Test F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} AP={mt['average_precision']:.4f} | Test80: Acc={mt80['accuracy']:.4f} F1={mt80['f1']:.4f}", flush=True)
        if mv["roc_auc"] > best_lgb_auc:
            best_lgb_auc, best_lgb_name = mv["roc_auc"], cfg["name"]

    print("\n=== 2. TUNING NGBOOST DIRECT (Top-35 Fitur, 5-fold CV) ===", flush=True)
    ngb_grid = [
        {"name": "NGB_T1_D3_150", "max_depth": 3, "min_samples_leaf": 30, "n_estimators": 150, "lr": 0.035, "col_sample": 0.85},
        {"name": "NGB_T2_D4_180", "max_depth": 4, "min_samples_leaf": 50, "n_estimators": 180, "lr": 0.03, "col_sample": 0.80},
        {"name": "NGB_T3_D5_180", "max_depth": 5, "min_samples_leaf": 80, "n_estimators": 180, "lr": 0.03, "col_sample": 0.75},
    ]
    ngb_preds = {}
    best_ngb_name, best_ngb_auc = None, -1.0

    for cfg in ngb_grid:
        oof, vp, tp, sec = run_ngb_cfg(cfg, tr35, y_tr, grp_tr, va35, te35)
        thr_f1, _ = choose_threshold(y_tr, oof)
        thr_80 = choose_threshold_min_acc(y_tr, oof, min_acc=0.80)
        mv = binary_metrics(y_va, vp, thr_f1)
        mt = binary_metrics(y_te, tp, thr_f1)
        mt80 = binary_metrics(y_te, tp, thr_80)
        ngb_preds[cfg["name"]] = (oof, vp, tp)
        tuning_rows.append({
            "family": "NGBoost", "config": cfg["name"], "seconds": sec, "thr_f1": thr_f1,
            "val_acc": mv["accuracy"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
            "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
            "test_acc_80": mt80["accuracy"], "test_f1_80": mt80["f1"],
        })
        print(f"  {cfg['name']:22s} ({sec:5.1f}s) | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} | Test F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} AP={mt['average_precision']:.4f} | Test80: Acc={mt80['accuracy']:.4f} F1={mt80['f1']:.4f}", flush=True)
        if mv["roc_auc"] > best_ngb_auc:
            best_ngb_auc, best_ngb_name = mv["roc_auc"], cfg["name"]

    print(f"\n=== 3. ENSEMBLE 2 MODEL KHUSUS: {best_lgb_name} + {best_ngb_name} ===", flush=True)
    # Juga gabungkan LGB_T2 + LGB_T4 + best NGB untuk variasi 2 keluarga
    l_oof, l_val, l_te = lgb_preds[best_lgb_name]
    n_oof, n_val, n_te = ngb_preds[best_ngb_name]

    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    # Weighted blend optimal logloss
    oof_2 = np.column_stack([l_oof, n_oof])
    val_2 = np.column_stack([l_val, n_val])
    te_2 = np.column_stack([l_te, n_te])
    res = minimize(lambda w: log_loss(y_tr, np.clip(oof_2 @ (w / w.sum()), 1e-6, 1 - 1e-6)),
                   np.array([0.7, 0.3]), bounds=[(0, 1), (0, 1)], method="SLSQP")
    w2 = res.x / res.x.sum()

    meta2 = LogisticRegression(C=0.5, max_iter=500, random_state=SEED).fit(_logit(oof_2), y_tr)

    ens_list = [
        ("Ensemble_LGB_NGB_Blend", oof_2 @ w2, val_2 @ w2, te_2 @ w2),
        ("Ensemble_LGB_NGB_Stack", meta2.predict_proba(_logit(oof_2))[:, 1], meta2.predict_proba(_logit(val_2))[:, 1], meta2.predict_proba(_logit(te_2))[:, 1]),
    ]
    sub_rows = []
    # Subgroup analysis untuk best LGB, best NGB, dan Ensemble Stack
    inpt_te = splits["test"]["df"]["number_inpatient"]
    sub_rows += subgroup_report(y_te, l_te, choose_threshold(y_tr, l_oof)[0], inpt_te, best_lgb_name)
    sub_rows += subgroup_report(y_te, n_te, choose_threshold(y_tr, n_oof)[0], inpt_te, best_ngb_name)

    for ename, eo, ev, et in ens_list:
        thr_f1, _ = choose_threshold(y_tr, eo)
        thr_80 = choose_threshold_min_acc(y_tr, eo, min_acc=0.80)
        mv = binary_metrics(y_va, ev, thr_f1)
        mt = binary_metrics(y_te, et, thr_f1)
        mt80 = binary_metrics(y_te, et, thr_80)
        tuning_rows.append({
            "family": "Ensemble_2Model", "config": ename, "seconds": 0.0, "thr_f1": thr_f1,
            "val_acc": mv["accuracy"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
            "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
            "test_acc_80": mt80["accuracy"], "test_f1_80": mt80["f1"],
        })
        print(f"  {ename:22s} | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} | Test F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} AP={mt['average_precision']:.4f} | Test80: Acc={mt80['accuracy']:.4f} F1={mt80['f1']:.4f}", flush=True)
        if ename == "Ensemble_LGB_NGB_Stack":
            sub_rows += subgroup_report(y_te, et, thr_f1, inpt_te, ename)

    pd.DataFrame(tuning_rows).to_csv(OUT_DIR / "tuning_and_ensemble_metrics.csv", index=False)
    pd.DataFrame(sub_rows).to_csv(OUT_DIR / "test_subgroup_error_analysis.csv", index=False)
    write_json(OUT_DIR / "summary.json", {
        "best_lgb": best_lgb_name,
        "best_ngb": best_ngb_name,
        "blend_weights": {best_lgb_name: float(w2[0]), best_ngb_name: float(w2[1])},
        "stack_coef": {best_lgb_name: float(meta2.coef_[0][0]), best_ngb_name: float(meta2.coef_[0][1])},
    })
    print("\n=== 4. ANALISIS KESALAHAN PER KELOMPOK number_inpatient (SET UJI) ===", flush=True)
    print(pd.DataFrame(sub_rows).to_string(index=False), flush=True)
    print("\nSelesai! Disimpan di:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
