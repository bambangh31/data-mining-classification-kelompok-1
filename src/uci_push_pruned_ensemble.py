"""Pruning pada 85 fitur terpadu (berdasarkan gain importance 5-fold di train) +
uji lintas model (LightGBM, XGBoost, CatBoost, NGBoost) + Stacking +
perbandingan 2 kebijakan ambang OOF: F1-optimal vs High-Accuracy (>= 80%).
100% bebas leakage, split berbasis pasien.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_feature_experiments import OUTPUT_DIR, SEED
from src.uci_push_performance import (
    HIGH_CARD_COLS,
    build_unified_features,
    fit_target_freq_encodings,
    load_all_splits,
    run_cv_model,
)
from src.week12 import choose_threshold

OUT_DIR = OUTPUT_DIR / "performance_push_pruned"


def choose_threshold_min_acc(y_true: np.ndarray, probs: np.ndarray, min_acc: float = 0.80) -> float:
    """Pilih ambang pada OOF train yang memaksimalkan F1 dengan syarat Accuracy >= min_acc."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    grid = np.unique(np.quantile(probs, np.linspace(0.50, 0.98, 240)))
    best_thr, best_f1 = 0.5, -1.0
    for thr in grid:
        pred = (probs >= thr).astype(int)
        acc = (pred == y_true).mean()
        if acc < min_acc:
            continue
        tp = int(((pred == 1) & (y_true == 1)).sum())
        fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum())
        f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


def compute_native_lgb_importance(tr_df: pd.DataFrame, y_tr: np.ndarray, grp_tr: np.ndarray) -> pd.DataFrame:
    """Hitung rata-rata gain importance per fitur asli (5-fold CV di train saja)."""
    cat_cols = [c for c in tr_df.columns if not pd.api.types.is_numeric_dtype(tr_df[c])]
    num_cols = [c for c in tr_df.columns if c not in cat_cols]
    X = tr_df.copy()
    for c in cat_cols:
        X[c] = X[c].fillna("missing").astype(str).astype("category")
    for c in num_cols:
        X[c] = X[c].fillna(X[c].median()).astype(np.float32)

    cv = StratifiedGroupKFold(n_splits=5)
    gains = np.zeros(X.shape[1], dtype=np.float64)
    for fold, (fit_idx, hold_idx) in enumerate(cv.split(X, y_tr, grp_tr), start=1):
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=1500, learning_rate=0.025,
            num_leaves=31, min_child_samples=60, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
            random_state=SEED + fold, n_jobs=-1, verbosity=-1,
        )
        m.fit(
            X.iloc[fit_idx], y_tr[fit_idx],
            eval_set=[(X.iloc[hold_idx], y_tr[hold_idx])],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        gains += m.booster_.feature_importance(importance_type="gain") / 5.0

    imp = pd.DataFrame({"feature": X.columns, "gain_importance": gains})
    imp["share_pct"] = (imp["gain_importance"] / imp["gain_importance"].sum() * 100).round(3)
    return imp.sort_values("gain_importance", ascending=False).reset_index(drop=True)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    kept = summary["kept_features_stage2"]
    best_fe = summary["best_fe_groups"]

    splits = load_all_splits()
    y_tr, grp_tr = splits["train"]["y"], splits["train"]["groups"]
    y_va, y_te = splits["validation"]["y"], splits["test"]["y"]

    tr_base = build_unified_features(splits["train"]["df"], splits["train"]["ids"], kept, best_fe)
    va_base = build_unified_features(splits["validation"]["df"], splits["validation"]["ids"], kept, best_fe)
    te_base = build_unified_features(splits["test"]["df"], splits["test"]["ids"], kept, best_fe)

    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_base, y_tr, grp_tr, [va_base, te_base], HIGH_CARD_COLS, smoothing=25.0)
    tr_full = pd.concat([tr_base, tr_te], axis=1)
    va_full = pd.concat([va_base, va_te], axis=1)
    te_full = pd.concat([te_base, te_te], axis=1)

    print("=== LANGKAH 1: Ranking Gain Importance 85 Fitur Terpadu (Train 5-fold) ===", flush=True)
    imp_df = compute_native_lgb_importance(tr_full, y_tr, grp_tr)
    imp_df.to_csv(OUT_DIR / "feature_importance_85.csv", index=False)
    print(imp_df.head(20).to_string(index=False), flush=True)

    print("\n=== LANGKAH 2: Sweep Pruning Top-K Fitur pada LightGBM & XGBoost (Validasi) ===", flush=True)
    sweep_rows = []
    best_k, best_avg_auc = 85, -1.0
    for k in (25, 35, 45, 55, 65, 85):
        cols_k = imp_df["feature"].head(k).tolist()
        oof_l, vp_l, tp_l, sec_l = run_cv_model("LightGBM_ES", tr_full[cols_k], y_tr, grp_tr, va_full[cols_k], te_full[cols_k])
        thr_l, _ = choose_threshold(y_tr, oof_l)
        ml_va = binary_metrics(y_va, vp_l, thr_l)

        oof_x, vp_x, tp_x, sec_x = run_cv_model("XGBoost", tr_full[cols_k], y_tr, grp_tr, va_full[cols_k], te_full[cols_k])
        thr_x, _ = choose_threshold(y_tr, oof_x)
        mx_va = binary_metrics(y_va, vp_x, thr_x)

        avg_auc = 0.5 * (ml_va["roc_auc"] + mx_va["roc_auc"])
        sweep_rows.append({
            "top_k": k,
            "lgb_val_acc": ml_va["accuracy"], "lgb_val_f1": ml_va["f1"], "lgb_val_auc": ml_va["roc_auc"], "lgb_val_ap": ml_va["average_precision"],
            "xgb_val_acc": mx_va["accuracy"], "xgb_val_f1": mx_va["f1"], "xgb_val_auc": mx_va["roc_auc"], "xgb_val_ap": mx_va["average_precision"],
            "mean_val_auc": avg_auc,
        })
        print(
            f"  Top-{k:2d} | LGB Val: Acc={ml_va['accuracy']:.4f}, F1={ml_va['f1']:.4f}, AUC={ml_va['roc_auc']:.4f} "
            f"| XGB Val: Acc={mx_va['accuracy']:.4f}, F1={mx_va['f1']:.4f}, AUC={mx_va['roc_auc']:.4f} | Mean AUC={avg_auc:.4f}",
            flush=True,
        )
        if avg_auc > best_avg_auc:
            best_avg_auc = avg_auc
            best_k = k

    pd.DataFrame(sweep_rows).to_csv(OUT_DIR / "pruning_sweep_lgb_xgb.csv", index=False)
    print(f"\n>>> Jumlah fitur pruned terbaik berdasarkan Mean Val AUC: Top-{best_k} (Mean AUC={best_avg_auc:.4f})", flush=True)

    cols_best = imp_df["feature"].head(best_k).tolist()
    print(f"\n=== LANGKAH 3: Train 4 Model + Stacking pada Top-{best_k} Fitur + 2 Kebijakan Ambang ===", flush=True)
    model_names = ["LightGBM_ES", "XGBoost", "CatBoost", "NGBoost_Direct"]
    oofs, vals, tests = {}, {}, {}
    final_rows = []

    for mname in model_names:
        print(f"  Training 5-fold {mname} (Top-{best_k})...", flush=True)
        oof, vp, tp, sec = run_cv_model(mname, tr_full[cols_best], y_tr, grp_tr, va_full[cols_best], te_full[cols_best])
        oofs[mname], vals[mname], tests[mname] = oof, vp, tp
        for policy_name, thr in [
            ("F1_Optimal", choose_threshold(y_tr, oof)[0]),
            ("HighAcc_80pct", choose_threshold_min_acc(y_tr, oof, min_acc=0.80)),
        ]:
            mv = binary_metrics(y_va, vp, thr)
            mt = binary_metrics(y_te, tp, thr)
            final_rows.append({
                "model": mname, "n_features": best_k, "policy": policy_name, "threshold_oof": thr,
                "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
                "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
                "seconds": sec,
            })
            print(
                f"    {mname:15s} [{policy_name:13s}] thr={thr:.4f} | Val Acc={mv['accuracy']:.4f}, F1={mv['f1']:.4f}, AUC={mv['roc_auc']:.4f} "
                f"| Test Acc={mt['accuracy']:.4f}, F1={mt['f1']:.4f}, AUC={mt['roc_auc']:.4f}, AP={mt['average_precision']:.4f}",
                flush=True,
            )

    # Stacking (logit space)
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    oof_mat = np.column_stack([oofs[m] for m in model_names])
    val_mat = np.column_stack([vals[m] for m in model_names])
    test_mat = np.column_stack([tests[m] for m in model_names])

    meta = LogisticRegression(C=0.5, max_iter=500, random_state=SEED).fit(_logit(oof_mat), y_tr)
    st_oof = meta.predict_proba(_logit(oof_mat))[:, 1]
    st_val = meta.predict_proba(_logit(val_mat))[:, 1]
    st_test = meta.predict_proba(_logit(test_mat))[:, 1]

    for policy_name, thr in [
        ("F1_Optimal", choose_threshold(y_tr, st_oof)[0]),
        ("HighAcc_80pct", choose_threshold_min_acc(y_tr, st_oof, min_acc=0.80)),
    ]:
        mv = binary_metrics(y_va, st_val, thr)
        mt = binary_metrics(y_te, st_test, thr)
        final_rows.append({
            "model": "Ensemble_Logit_Stacking", "n_features": best_k, "policy": policy_name, "threshold_oof": thr,
            "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
            "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
            "seconds": 0.0,
        })
        print(
            f"    Stacking        [{policy_name:13s}] thr={thr:.4f} | Val Acc={mv['accuracy']:.4f}, F1={mv['f1']:.4f}, AUC={mv['roc_auc']:.4f} "
            f"| Test Acc={mt['accuracy']:.4f}, F1={mt['f1']:.4f}, AUC={mt['roc_auc']:.4f}, AP={mt['average_precision']:.4f}",
            flush=True,
        )

    pd.DataFrame(final_rows).to_csv(OUT_DIR / "pruned_final_metrics.csv", index=False)
    write_json(OUT_DIR / "pruned_summary.json", {
        "best_k": best_k,
        "selected_features": cols_best,
        "stack_coef": {m: float(c) for m, c in zip(model_names, meta.coef_[0])},
        "stack_intercept": float(meta.intercept_[0]),
    })
    print("\nSelesai! Semua hasil disimpan di:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
