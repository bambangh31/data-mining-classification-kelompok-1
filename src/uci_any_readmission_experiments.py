"""Eksperimen 3 Tahap (Korelasi & Top-4, Forward Selection & Pruning, Feature Engineering Klinis + Riwayat Kausal)
serta uji lintas model (LightGBM, XGBoost, CatBoost, NGBoost, Stacking — tanpa TabPFN)
pada dataset UCI Diabetes dengan target SAH: Any Readmission ('<30' atau '>30' vs 'NO').

Split pasien tetap 100% identik (70.071 train, 15.065 validation, 14.978 test, 0 overlap pasien).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.mining import binary_metrics
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_feature_experiments import (
    CANDIDATE_QUEUE,
    DATA_DIR,
    DROPPED_STANDARD,
    SEED,
    TOP4_FEATURES,
    build_engineered_feature_groups,
    cramers_v_corrected,
    eval_lightgbm_oof,
)
from src.uci_push_performance import HIGH_CARD_COLS, fit_target_freq_encodings, run_cv_model
from src.week12 import choose_threshold

OUT_DIR = ROOT / "results/uci-any-readmission-experiments"


def load_any_readmission_splits():
    cleaned = DATA_DIR / "cleaned.csv"
    df = pd.read_csv(cleaned, dtype=str, keep_default_na=False)
    df = df.replace({"": np.nan})
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index(IDS[0], verify_integrity=True)

    splits = {}
    for split in ("train", "validation", "test"):
        ids = pd.read_csv(DATA_DIR / f"ids_{split}.csv", dtype=str)
        part = df.loc[ids["encounter_id"]].reset_index(drop=True)
        assert part["patient_nbr"].equals(ids["patient_nbr"]), f"Patient mismatch in {split}"
        y = part[TARGET].isin(["<30", ">30"]).astype("int8").to_numpy()
        splits[split] = {
            "df": part.drop(columns=["patient_nbr", TARGET]),
            "ids": ids.copy(),
            "y": y,
            "groups": ids["patient_nbr"].to_numpy(),
            "patients": set(ids["patient_nbr"]),
        }
    assert not (splits["train"]["patients"] & splits["validation"]["patients"])
    assert not (splits["train"]["patients"] & splits["test"]["patients"])
    assert not (splits["validation"]["patients"] & splits["test"]["patients"])
    standard_cols = [c for c in splits["train"]["df"].columns if c not in DROPPED_STANDARD]
    return splits, standard_cols


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits, standard_cols = load_any_readmission_splits()
    tr_df, y_tr, grp_tr = splits["train"]["df"], splits["train"]["y"], splits["train"]["groups"]
    va_df, y_va = splits["validation"]["df"], splits["validation"]["y"]
    te_df, y_te = splits["test"]["df"], splits["test"]["y"]

    print(f"Target: Any Readmission (<30 atau >30 vs NO)", flush=True)
    print(f"Prevalensi positif: Train={y_tr.mean():.2%}, Val={y_va.mean():.2%}, Test={y_te.mean():.2%}", flush=True)

    # --- TAHAP 1: Korelasi Top Fitur vs Target & Antar Top-4 ---
    print("\n=== TAHAP 1: Analisis Korelasi & Uji Gabungan Top-4 ===", flush=True)
    top11 = TOP4_FEATURES + CANDIDATE_QUEUE[:7]
    target_s = pd.Series(y_tr, name="any_readmission")
    assoc_rows = []
    for col in top11:
        s = pd.qcut(tr_df[col], q=5, duplicates="drop") if (col in NUMERIC and tr_df[col].nunique() > 10) else tr_df[col]
        cv = cramers_v_corrected(s, target_s)
        assoc_rows.append({"feature": col, "cramers_v_vs_target": round(cv, 4)})
    assoc_df = pd.DataFrame(assoc_rows).sort_values("cramers_v_vs_target", ascending=False)
    assoc_df.to_csv(OUT_DIR / "tahap1_korelasi_target.csv", index=False)
    print(assoc_df.head(8).to_string(index=False), flush=True)

    # Urutkan kandidat berdasarkan Cramér's V target pada Any Readmission
    ranked_all = assoc_df["feature"].tolist() + [c for c in CANDIDATE_QUEUE if c not in top11]
    top4_any = ranked_all[:4]
    queue_any = ranked_all[4:]
    print("Top-4 fitur untuk Any Readmission:", top4_any, flush=True)

    # Matriks Cramér's V antar Top-4
    top4_mat = pd.DataFrame(index=top4_any, columns=top4_any, dtype=float)
    for c1 in top4_any:
        for c2 in top4_any:
            if c1 == c2:
                top4_mat.loc[c1, c2] = 1.0
            else:
                s1 = pd.qcut(tr_df[c1], q=5, duplicates="drop") if (c1 in NUMERIC and tr_df[c1].nunique() > 10) else tr_df[c1]
                s2 = pd.qcut(tr_df[c2], q=5, duplicates="drop") if (c2 in NUMERIC and tr_df[c2].nunique() > 10) else tr_df[c2]
                top4_mat.loc[c1, c2] = round(cramers_v_corrected(s1, s2), 4)
    top4_mat.to_csv(OUT_DIR / "tahap1_top4_cramers_v.csv")

    # --- TAHAP 2: Forward Selection & Pruning Bertahap (LightGBM) ---
    print("\n=== TAHAP 2: Forward Selection & Pruning Bertahap (LightGBM) ===", flush=True)
    fwd_rows = []
    base = eval_lightgbm_oof(tr_df[standard_cols], y_tr, grp_tr, va_df[standard_cols], y_va)
    fwd_rows.append({"step": "S0_Baseline_43fitur", "added_feature": "-", "decision": "BASELINE", **base})
    print(f"  Baseline 43 fitur : Acc={base['accuracy']:.4f}, Prec={base['precision']:.4f}, Rec={base['recall']:.4f}, F1={base['f1']:.4f}, AUC={base['roc_auc']:.4f}, AP={base['average_precision']:.4f}", flush=True)

    cur = eval_lightgbm_oof(tr_df[top4_any], y_tr, grp_tr, va_df[top4_any], y_va)
    fwd_rows.append({"step": "S1_Top4_Inti", "added_feature": "+".join(top4_any), "decision": "INTI", **cur})
    print(f"  Top-4 Inti        : Acc={cur['accuracy']:.4f}, Prec={cur['precision']:.4f}, Rec={cur['recall']:.4f}, F1={cur['f1']:.4f}, AUC={cur['roc_auc']:.4f}, AP={cur['average_precision']:.4f}", flush=True)

    kept = list(top4_any)
    dropped = []
    best_auc, best_f1 = cur["roc_auc"], cur["f1"]

    for idx, feat in enumerate(queue_any, start=2):
        trial = kept + [feat]
        res = eval_lightgbm_oof(tr_df[trial], y_tr, grp_tr, va_df[trial], y_va)
        d_auc = res["roc_auc"] - best_auc
        d_f1 = res["f1"] - best_f1
        if d_auc >= 0.0005 or (d_f1 >= 0.0010 and d_auc >= -0.0010):
            dec = "DIPERTAHANKAN"
            kept.append(feat)
            best_auc = max(best_auc, res["roc_auc"])
            best_f1 = max(best_f1, res["f1"])
        else:
            dec = "DIHAPUS (PRUNED)"
            dropped.append(feat)
        fwd_rows.append({"step": f"S{idx:02d}_Add_{feat}", "added_feature": feat, "decision": dec, **res})
        print(f"  +{feat:22s} -> Acc={res['accuracy']:.4f}, F1={res['f1']:.4f} ({d_f1:+.4f}), AUC={res['roc_auc']:.4f} ({d_auc:+.4f}) [{dec}]", flush=True)

    pd.DataFrame(fwd_rows).to_csv(OUT_DIR / "tahap2_forward_selection_lgbm.csv", index=False)
    print(f"Terpilih Tahap 2 ({len(kept)} fitur): {kept}", flush=True)

    # --- TAHAP 3: Feature Engineering Klinis + Riwayat Kausal + OOF TE (Ablation) ---
    print("\n=== TAHAP 3: Feature Engineering Klinis & Riwayat Kausal (Ablation) ===", flush=True)
    fe_tr = build_engineered_feature_groups(tr_df)
    fe_va = build_engineered_feature_groups(va_df)
    fe_te = build_engineered_feature_groups(te_df)

    h_tr = build_causal_history_features(tr_df, splits["train"]["ids"])
    h_va = build_causal_history_features(va_df, splits["validation"]["ids"])
    h_te = build_causal_history_features(te_df, splits["test"]["ids"])

    fe_rows = []
    r0 = eval_lightgbm_oof(tr_df[kept], y_tr, grp_tr, va_df[kept], y_va)
    fe_rows.append({"eksperimen": "FE0", "kegiatan": f"Baseline Tahap 2 ({len(kept)} fitur terpilih)", **r0})
    print(f"  FE0 ({len(kept)} fitur): Acc={r0['accuracy']:.4f}, Prec={r0['precision']:.4f}, Rec={r0['recall']:.4f}, F1={r0['f1']:.4f}, AUC={r0['roc_auc']:.4f}, AP={r0['average_precision']:.4f}", flush=True)

    helpful_fe = []
    for gname in fe_tr:
        xtr_g = pd.concat([tr_df[kept], fe_tr[gname]], axis=1)
        xva_g = pd.concat([va_df[kept], fe_va[gname]], axis=1)
        r = eval_lightgbm_oof(xtr_g, y_tr, grp_tr, xva_g, y_va)
        if (r["roc_auc"] - r0["roc_auc"] > 0.0003) or (r["f1"] - r0["f1"] > 0.001):
            helpful_fe.append(gname)
        fe_rows.append({"eksperimen": f"+ {gname}", "kegiatan": f"Tambah {gname}", **r})
        print(f"  +{gname:34s}: Acc={r['accuracy']:.4f}, F1={r['f1']:.4f}, AUC={r['roc_auc']:.4f}, AP={r['average_precision']:.4f}", flush=True)

    def _dedup(dfs):
        d = pd.concat(dfs, axis=1)
        return d.loc[:, ~d.columns.duplicated()]

    use_fe = helpful_fe if helpful_fe else ["FE1_discharge_clinical", "FE2_icd9_comorbidity", "FE3_medication_regimen"]
    tr_fe = _dedup([tr_df[kept], *(fe_tr[g] for g in use_fe)])
    va_fe = _dedup([va_df[kept], *(fe_va[g] for g in use_fe)])
    te_fe = _dedup([te_df[kept], *(fe_te[g] for g in use_fe)])

    r_fe = eval_lightgbm_oof(tr_fe, y_tr, grp_tr, va_fe, y_va)
    fe_rows.append({"eksperimen": "FE_Terpilih", "kegiatan": f"Terpilih ({len(kept)}) + {'+'.join(use_fe)}", **r_fe})
    print(f"  FE_Terpilih ({tr_fe.shape[1]}): Acc={r_fe['accuracy']:.4f}, F1={r_fe['f1']:.4f}, AUC={r_fe['roc_auc']:.4f}, AP={r_fe['average_precision']:.4f}", flush=True)

    # + Riwayat Kausal
    tr_hist = _dedup([tr_fe, h_tr])
    va_hist = _dedup([va_fe, h_va])
    te_hist = _dedup([te_fe, h_te])
    r_hist = eval_lightgbm_oof(tr_hist, y_tr, grp_tr, va_hist, y_va)
    fe_rows.append({"eksperimen": "+ Riwayat_Kausal", "kegiatan": "FE_Terpilih + 41 fitur riwayat kausal (< t)", **r_hist})
    print(f"  +Riwayat_Kausal ({tr_hist.shape[1]}): Acc={r_hist['accuracy']:.4f}, F1={r_hist['f1']:.4f}, AUC={r_hist['roc_auc']:.4f}, AP={r_hist['average_precision']:.4f}", flush=True)

    # + OOF Target & Freq Encoding
    te_cols = [c for c in HIGH_CARD_COLS if c in tr_hist.columns]
    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_hist, y_tr, grp_tr, [va_hist, te_hist], te_cols, smoothing=25.0)
    tr_all = _dedup([tr_hist, tr_te])
    va_all = _dedup([va_hist, va_te])
    te_all = _dedup([te_hist, te_te])
    r_all = eval_lightgbm_oof(tr_all, y_tr, grp_tr, va_all, y_va)
    fe_rows.append({"eksperimen": "+ OOF_TargetFreq", "kegiatan": "FE_Terpilih + Riwayat Kausal + OOF Target/Freq", **r_all})
    print(f"  +OOF_TargetFreq ({tr_all.shape[1]}): Acc={r_all['accuracy']:.4f}, F1={r_all['f1']:.4f}, AUC={r_all['roc_auc']:.4f}, AP={r_all['average_precision']:.4f}", flush=True)

    pd.DataFrame(fe_rows).to_csv(OUT_DIR / "tahap3_feature_engineering_ablation.csv", index=False)

    # --- TAHAP 4: Lintas Model (LightGBM, XGBoost, CatBoost, NGBoost + Stacking) pada Validasi & Test ---
    print(f"\n=== TAHAP 4: Uji Lintas Model + Stacking pada Fitur Terbaik ({tr_all.shape[1]} fitur) ===", flush=True)
    model_names = ["LightGBM_ES", "XGBoost", "CatBoost", "NGBoost_Direct"]
    oofs, vals, tests = {}, {}, {}
    m_rows = []

    for mname in model_names:
        print(f"  Training 5-fold {mname}...", flush=True)
        oof, vp, tp, sec = run_cv_model(mname, tr_all, y_tr, grp_tr, va_all, te_all)
        oofs[mname], vals[mname], tests[mname] = oof, vp, tp
        thr_f1, _ = choose_threshold(y_tr, oof)
        mv = binary_metrics(y_va, vp, thr_f1)
        mt = binary_metrics(y_te, tp, thr_f1)
        mt05 = binary_metrics(y_te, tp, 0.5)
        m_rows.append({
            "model": mname, "n_features": tr_all.shape[1], "threshold_oof": thr_f1,
            "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
            "test_acc_05": mt05["accuracy"], "test_f1_05": mt05["f1"],
            "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
            "seconds": sec,
        })
        print(
            f"    {mname:15s} ({sec:5.1f}s) | Val: Acc={mv['accuracy']:.4f} F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} "
            f"| Test(F1-Opt): Acc={mt['accuracy']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} | Test(0.5): Acc={mt05['accuracy']:.4f} F1={mt05['f1']:.4f}",
            flush=True,
        )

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
    st_thr, _ = choose_threshold(y_tr, st_oof)
    mv = binary_metrics(y_va, st_val, st_thr)
    mt = binary_metrics(y_te, st_test, st_thr)
    mt05 = binary_metrics(y_te, st_test, 0.5)
    m_rows.append({
        "model": "Ensemble_Logit_Stacking", "n_features": tr_all.shape[1], "threshold_oof": st_thr,
        "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
        "test_acc_05": mt05["accuracy"], "test_f1_05": mt05["f1"],
        "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
        "seconds": 0.0,
    })
    print(
        f"    Stacking        | Val: Acc={mv['accuracy']:.4f} F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} "
        f"| Test(F1-Opt): Acc={mt['accuracy']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} | Test(0.5): Acc={mt05['accuracy']:.4f} F1={mt05['f1']:.4f}",
        flush=True,
    )

    pd.DataFrame(m_rows).to_csv(OUT_DIR / "tahap4_lintas_model_test.csv", index=False)
    write_json(OUT_DIR / "summary.json", {
        "target": "any_readmission (<30 or >30 vs NO)",
        "top4_any": top4_any,
        "kept_stage2": kept,
        "dropped_stage2": dropped,
        "helpful_fe": use_fe,
        "final_n_features": int(tr_all.shape[1]),
    })
    print("\nSelesai! Semua hasil disimpan di:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
