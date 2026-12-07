"""Lanjutan Tahap 5 khusus LightGBM & NGBoost (Top-35 fitur, target readmitted < 30 hari):
1. Uji ambang terpisah per sub-kelompok (number_inpatient = 0, 1, 2+) yang dipilih murni di OOF train.
2. Uji model spesialis terpisah (model khusus inpatient=0 vs inpatient>=1) vs model global pada LightGBM & NGBoost.
3. Analisis klinis Top-Decile Lift (Top 5%, 10%, 20% pasien risiko tertinggi) & kalibrasi probabilitas (Brier Score & ECE)
   pada set uji independen (n = 14.978).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.mining import binary_metrics
from src.uci_feature_experiments import OUTPUT_DIR, SEED
from src.uci_lgbm_ngboost_continue import run_lgb_cfg, run_ngb_cfg, subgroup_report
from src.uci_push_performance import (
    HIGH_CARD_COLS,
    build_unified_features,
    fit_target_freq_encodings,
    load_all_splits,
)
from src.week12 import choose_threshold

OUT_DIR = OUTPUT_DIR / "lgbm_ngboost_subgroup_ext"


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs < hi if i < n_bins - 1 else probs <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - probs[mask].mean())
    return float(ece)


def top_k_lift_table(y_true: np.ndarray, probs: np.ndarray, model_name: str) -> list[dict]:
    base_rate = float(y_true.mean())
    order = np.argsort(-probs)
    rows = []
    for pct in (0.05, 0.10, 0.15, 0.20, 0.30):
        k = max(1, int(round(len(y_true) * pct)))
        top_idx = order[:k]
        tp = int(y_true[top_idx].sum())
        prec = tp / k
        rec = tp / int(y_true.sum())
        f1 = (2 * prec * rec) / max(1e-9, prec + rec)
        rows.append({
            "model": model_name,
            "top_pct": f"Top {int(pct*100)}%",
            "n_flagged": k,
            "tp_caught": tp,
            "precision_ppv": round(prec, 4),
            "recall_captured": round(rec, 4),
            "f1_at_topk": round(f1, 4),
            "lift_vs_random": round(prec / base_rate, 2),
        })
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    pruned = json.loads((OUTPUT_DIR / "performance_push_pruned/pruned_summary.json").read_text(encoding="utf-8"))
    kept, best_fe, top35 = summary["kept_features_stage2"], summary["best_fe_groups"], pruned["selected_features"]

    splits = load_all_splits()
    y_tr, grp_tr = splits["train"]["y"], splits["train"]["groups"]
    y_va, y_te = splits["validation"]["y"], splits["test"]["y"]
    inpt_tr = splits["train"]["df"]["number_inpatient"].to_numpy()
    inpt_va = splits["validation"]["df"]["number_inpatient"].to_numpy()
    inpt_te = splits["test"]["df"]["number_inpatient"].to_numpy()

    tr_b = build_unified_features(splits["train"]["df"], splits["train"]["ids"], kept, best_fe)
    va_b = build_unified_features(splits["validation"]["df"], splits["validation"]["ids"], kept, best_fe)
    te_b = build_unified_features(splits["test"]["df"], splits["test"]["ids"], kept, best_fe)
    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_b, y_tr, grp_tr, [va_b, te_b], HIGH_CARD_COLS, smoothing=25.0)

    tr35 = pd.concat([tr_b, tr_te], axis=1)[top35]
    va35 = pd.concat([va_b, va_te], axis=1)[top35]
    te35 = pd.concat([te_b, te_te], axis=1)[top35]

    lgb_cfg = {"lr": 0.02, "num_leaves": 31, "min_child_samples": 60, "colsample": 0.7, "reg_alpha": 1.0, "reg_lambda": 5.0}
    ngb_cfg = {"max_depth": 5, "min_samples_leaf": 80, "n_estimators": 180, "lr": 0.03, "col_sample": 0.75}

    print("=== 1. Model Global Terbaik (LightGBM & NGBoost D5) ===", flush=True)
    l_oof, l_va, l_te, _ = run_lgb_cfg(lgb_cfg, tr35, y_tr, grp_tr, va35, te35)
    n_oof, n_va, n_te, _ = run_ngb_cfg(ngb_cfg, tr35, y_tr, grp_tr, va35, te35)

    # --- 2. Uji Ambang Terpisah per Sub-Kelompok (0, 1, 2+) pada OOF train ---
    print("\n=== 2. Uji Ambang Global vs Ambang Per Sub-Kelompok (0, 1, 2+) ===", flush=True)
    comp_rows = []
    for mname, oof, vp, tp in [("LightGBM_Global", l_oof, l_va, l_te), ("NGBoost_D5_Global", n_oof, n_va, n_te)]:
        g_thr, _ = choose_threshold(y_tr, oof)
        mt_g = binary_metrics(y_te, tp, g_thr)
        comp_rows.append({
            "model": mname, "strategy": "Global_Threshold", "test_acc": mt_g["accuracy"],
            "test_prec": mt_g["precision"], "test_rec": mt_g["recall"], "test_f1": mt_g["f1"],
            "test_auc": mt_g["roc_auc"], "test_brier": brier_score_loss(y_te, tp), "test_ece": compute_ece(y_te, tp),
        })

        # Pilih ambang optimal per sub-kelompok di OOF train
        sub_thrs = {}
        for g_lbl, mask_tr in [("0", inpt_tr == 0), ("1", inpt_tr == 1), ("2+", inpt_tr >= 2)]:
            t_g, _ = choose_threshold(y_tr[mask_tr], oof[mask_tr])
            sub_thrs[g_lbl] = float(t_g)

        pred_sub = np.zeros(len(y_te), dtype=int)
        for g_lbl, mask_te in [("0", inpt_te == 0), ("1", inpt_te == 1), ("2+", inpt_te >= 2)]:
            pred_sub[mask_te] = (tp[mask_te] >= sub_thrs[g_lbl]).astype(int)

        tp_c = int(((pred_sub == 1) & (y_te == 1)).sum())
        fp_c = int(((pred_sub == 1) & (y_te == 0)).sum())
        fn_c = int(((pred_sub == 0) & (y_te == 1)).sum())
        tn_c = int(((pred_sub == 0) & (y_te == 0)).sum())
        acc_s = (tp_c + tn_c) / len(y_te)
        prec_s = tp_c / max(1, tp_c + fp_c)
        rec_s = tp_c / max(1, tp_c + fn_c)
        f1_s = 2 * tp_c / max(1, 2 * tp_c + fp_c + fn_c)
        comp_rows.append({
            "model": mname, "strategy": f"Subgroup_Thresholds ({sub_thrs['0']:.3f}/{sub_thrs['1']:.3f}/{sub_thrs['2+']:.3f})",
            "test_acc": acc_s, "test_prec": prec_s, "test_rec": rec_s, "test_f1": f1_s,
            "test_auc": mt_g["roc_auc"], "test_brier": brier_score_loss(y_te, tp), "test_ece": compute_ece(y_te, tp),
        })
        print(f"  {mname:18s} Global thr={g_thr:.4f} -> Test Acc={mt_g['accuracy']:.4f}, F1={mt_g['f1']:.4f}", flush=True)
        print(f"  {mname:18s} SubGrp thrs={sub_thrs} -> Test Acc={acc_s:.4f}, F1={f1_s:.4f}", flush=True)

    # --- 3. Model Spesialis LightGBM (khusus inpatient=0 vs inpatient>=1) ---
    print("\n=== 3. Uji Model Spesialis LightGBM (inpatient=0 vs inpatient>=1) ===", flush=True)
    m0_tr, m0_va, m0_te = (inpt_tr == 0), (inpt_va == 0), (inpt_te == 0)
    m1_tr, m1_va, m1_te = ~m0_tr, ~m0_va, ~m0_te

    oof_s0, va_s0, te_s0, _ = run_lgb_cfg(lgb_cfg, tr35.loc[m0_tr], y_tr[m0_tr], grp_tr[m0_tr], va35.loc[m0_va], te35.loc[m0_te])
    oof_s1, va_s1, te_s1, _ = run_lgb_cfg(lgb_cfg, tr35.loc[m1_tr], y_tr[m1_tr], grp_tr[m1_tr], va35.loc[m1_va], te35.loc[m1_te])

    sp_oof = np.zeros(len(y_tr), dtype=np.float64)
    sp_te = np.zeros(len(y_te), dtype=np.float64)
    sp_oof[m0_tr], sp_oof[m1_tr] = oof_s0, oof_s1
    sp_te[m0_te], sp_te[m1_te] = te_s0, te_s1

    sp_thr, _ = choose_threshold(y_tr, sp_oof)
    mt_sp = binary_metrics(y_te, sp_te, sp_thr)
    comp_rows.append({
        "model": "LightGBM_Specialists_0_vs_1plus", "strategy": "Global_Threshold",
        "test_acc": mt_sp["accuracy"], "test_prec": mt_sp["precision"], "test_rec": mt_sp["recall"],
        "test_f1": mt_sp["f1"], "test_auc": mt_sp["roc_auc"],
        "test_brier": brier_score_loss(y_te, sp_te), "test_ece": compute_ece(y_te, sp_te),
    })
    print(f"  LightGBM Specialists -> Test Acc={mt_sp['accuracy']:.4f}, F1={mt_sp['f1']:.4f}, AUC={mt_sp['roc_auc']:.4f}", flush=True)

    # --- 4. Top-Decile Clinical Lift Table ---
    print("\n=== 4. Analisis Klinis Top-Decile Lift (Set Uji, prevalensi dasar 11.56%) ===", flush=True)
    blend_te = 0.7 * l_te + 0.3 * n_te
    lift_rows = (
        top_k_lift_table(y_te, l_te, "LightGBM_Top35")
        + top_k_lift_table(y_te, n_te, "NGBoost_D5_Top35")
        + top_k_lift_table(y_te, blend_te, "Ensemble_LGB_NGB")
    )
    lift_df = pd.DataFrame(lift_rows)
    print(lift_df.to_string(index=False), flush=True)

    pd.DataFrame(comp_rows).to_csv(OUT_DIR / "subgroup_strategy_comparison.csv", index=False)
    lift_df.to_csv(OUT_DIR / "clinical_top_decile_lift.csv", index=False)
    print("\nSelesai! Hasil disimpan di:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
