"""Eksperimen Perbaikan TabPFN v2 & Kalibrasi Probabilitas (Tanpa Menyentuh Test).

Membandingkan secara adil (nol irisan pasien, cross-fit calibrator & threshold):
1. TabPFN_Broken_SVD32_ROS_500 : Replikasi pola lama (SVD-32 + ROS 1:1 -> duplikasi eksak merusak kalibrasi)
2. TabPFN_FE3_ROS_1500_Raw     : Subset lebih besar + fitur klinis FE3 langsung (tanpa SVD) + ROS 1:1
3. TabPFN_FE3_ROS_1500_Prior   : Sama seperti (2) + koreksi prior Bayes (log-odds shift)
4. TabPFN_FE3_ROS_1500_Platt   : Sama seperti (2) + kalibrasi Platt out-of-fold
5. TabPFN_FE3_NoROS_2500_Raw   : Subset lebih besar (2.500 baris unik) + FE3 langsung + TANPA ROS
6. TabPFN_FE3_NoROS_2500_Platt : Sama seperti (5) + kalibrasi Platt out-of-fold
7. TabPFN_FE3_NoROS_2500_Iso   : Sama seperti (5) + kalibrasi Isotonic out-of-fold

Catatan: Pada GPU T4 (Colab), cukup ubah --train-limit 10000 --val-limit 15065 --device cuda.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from imblearn.over_sampling import RandomOverSampler
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

from scripts.uci_round3_pipeline import (
    DATA_DIR,
    OUT_DIR,
    SEED,
    HybridClinicalPreprocessor,
    compute_all_metrics,
    load_cleaned_splits,
)

warnings.filterwarnings("ignore")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")

# 25 fitur klinis & TE terkuat untuk context window TabPFN yang ringkas (tanpa SVD)
TABPFN_TOP_FEATS = [
    "number_inpatient", "prior_enc_count", "log_enc_id_gap", "total_inp_incl_hist",
    "visit_freq_proxy", "number_emergency", "number_outpatient", "time_in_hospital",
    "num_medications", "num_lab_procedures", "num_procedures", "number_diagnoses",
    "age_num", "lace_proxy", "comorb_count", "n_meds_active", "n_meds_changed",
    "dc_home", "dc_snf_rehab", "te_discharge_disposition_id", "te_int_dc_diag1",
    "te_int_dc_inp", "te_diag_1", "te_medical_specialty", "te_int_diag1_los",
]


def bayes_prior_correction(probs: np.ndarray, pi_true: float, pi_train: float) -> np.ndarray:
    """Koreksi prior log-odds eksak setelah oversampling (Saerens et al., 2002)."""
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    shift = np.log(pi_true / (1.0 - pi_true)) - np.log(pi_train / (1.0 - pi_train))
    return expit(logit(p) + shift)


def crossfit_eval(y_val: np.ndarray, g_val: np.ndarray, raw_probs: np.ndarray, mode: str = "raw",
                  pi_true: float = 0.1134, pi_train: float = 0.5) -> dict:
    """Evaluasi 5-fold cross-fit berbasis pasien di set validasi agar calibrator & threshold zero-leakage."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(raw_probs, y_val, g_val))
    cal_probs = np.zeros_like(raw_probs, dtype=np.float64)

    if mode == "raw":
        cal_probs[:] = raw_probs
    elif mode == "prior":
        cal_probs[:] = bayes_prior_correction(raw_probs, pi_true=pi_true, pi_train=pi_train)
    elif mode == "platt":
        for tr_i, va_i in folds:
            lr = LogisticRegression(C=1e4, max_iter=500).fit(
                logit(np.clip(raw_probs[tr_i], 1e-6, 1 - 1e-6)).reshape(-1, 1), y_val[tr_i]
            )
            cal_probs[va_i] = lr.predict_proba(
                logit(np.clip(raw_probs[va_i], 1e-6, 1 - 1e-6)).reshape(-1, 1)
            )[:, 1]
    elif mode == "isotonic":
        for tr_i, va_i in folds:
            iso = IsotonicRegression(out_of_bounds="clip").fit(raw_probs[tr_i], y_val[tr_i])
            cal_probs[va_i] = iso.predict(raw_probs[va_i])
    else:
        raise ValueError(mode)

    fold_rows = []
    for tr_i, va_i in folds:
        cand = np.unique(np.concatenate([
            np.linspace(0.02, 0.55, 80),
            np.quantile(cal_probs[tr_i], np.linspace(0.10, 0.98, 89)),
        ]))
        thr = float(max(cand, key=lambda t: fbeta_score(y_val[tr_i], cal_probs[tr_i] >= t, beta=1.0, zero_division=0)))
        fold_rows.append(compute_all_metrics(y_val[va_i], cal_probs[va_i], thr))

    df_r = pd.DataFrame(fold_rows)
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "ap", "brier", "log_loss", "ece", "threshold"]
    summary = {k: {"mean": float(df_r[k].mean()), "std": float(df_r[k].std(ddof=1))} for k in keys}
    return summary


def sample_patient_grouped(df: pd.DataFrame, y: np.ndarray, limit: int, seed: int) -> np.ndarray:
    """Sampling cepat O(N) berbasis pasien unik dengan stratifikasi kasar (ada/tidaknya kelas positif)."""
    if limit >= len(y):
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    p_df = pd.DataFrame({"p": df["patient_nbr"].to_numpy(), "y": y})
    p_stats = p_df.groupby("p", sort=False)["y"].agg(["count", "max"]).reset_index()
    pos_p = p_stats.loc[p_stats["max"] == 1].sample(frac=1.0, random_state=seed)
    neg_p = p_stats.loc[p_stats["max"] == 0].sample(frac=1.0, random_state=seed + 1)

    target_pos_rows = int(round(limit * (p_stats.loc[p_stats["max"] == 1, "count"].sum() / len(y))))
    chosen_pos = pos_p.loc[pos_p["count"].cumsum() <= target_pos_rows, "p"]
    rem = max(1, limit - int(p_df["p"].isin(chosen_pos).sum()))
    chosen_neg = neg_p.loc[neg_p["count"].cumsum() <= rem, "p"]
    chosen = set(chosen_pos).union(set(chosen_neg))
    return np.flatnonzero(df["patient_nbr"].isin(chosen).to_numpy())


def predict_batched(model: TabPFNClassifier, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
    out = []
    for s in range(0, len(X), batch_size):
        out.append(model.predict_proba(X[s:s + batch_size])[:, 1])
    return np.concatenate(out)


def make_tabpfn(device: str = "cpu", n_estimators: int = 2) -> TabPFNClassifier:
    return TabPFNClassifier.create_default_for_version(
        ModelVersion("v2"),
        device=device,
        random_state=SEED,
        n_estimators=n_estimators,
        ignore_pretraining_limits=True,
        inference_config={"SUBSAMPLE_SAMPLES": None},
        memory_saving_mode="auto",
        fit_mode="fit_preprocessors",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--n-estimators", type=int, default=2)
    parser.add_argument("--val-limit", type=int, default=2500)
    args = parser.parse_args()

    t0 = time.time()
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    dev_df, _, tr_ids, va_ids, _ = load_cleaned_splits()
    idx_df = dev_df.set_index("encounter_id")
    tr_df = idx_df.loc[tr_ids].reset_index()
    va_df = idx_df.loc[va_ids].reset_index()

    y_tr = tr_df["y"].to_numpy(dtype=np.int32)
    y_va = va_df["y"].to_numpy(dtype=np.int32)
    X_tr_raw = tr_df.drop(columns=["readmitted", "y"])
    X_va_raw = va_df.drop(columns=["readmitted", "y"])

    # Evaluasi pada subset pasien-terpisah dari validation (tanpa menyentuh test!)
    val_sub = sample_patient_grouped(va_df, y_va, args.val_limit, SEED)
    y_eval = y_va[val_sub]
    g_eval = va_df["patient_nbr"].to_numpy()[val_sub]
    pi_true = float(y_tr.mean())
    print(f"[TabPFN] Train pool={len(y_tr):,} (pi={pi_true:.4f}) | Val eval slice={len(y_eval):,} "
          f"(pos={y_eval.sum()}, patients={len(np.unique(g_eval)):,}) | device={args.device}", flush=True)

    # 1. Replikasi pola lama: SVD-32 + 500 baris + ROS 1:1
    X_sp_tr = sp.load_npz(DATA_DIR / "X_train.npz").astype(np.float32)
    X_sp_va = sp.load_npz(DATA_DIR / "X_validation.npz").astype(np.float32)[val_sub]
    svd = TruncatedSVD(n_components=32, random_state=SEED)
    scaler_svd = StandardScaler()
    Z_tr_svd = scaler_svd.fit_transform(svd.fit_transform(X_sp_tr)).astype(np.float32)
    Z_va_svd = scaler_svd.transform(svd.transform(X_sp_va)).astype(np.float32)

    sub_500 = sample_patient_grouped(tr_df, y_tr, 500, SEED)
    X_ros_500, y_ros_500 = RandomOverSampler(random_state=SEED).fit_resample(Z_tr_svd[sub_500], y_tr[sub_500])
    print(f"  [1/3] Fitting TabPFN SVD-32 + ROS ({len(sub_500)} -> {len(y_ros_500)} rows)...", flush=True)
    m_old = make_tabpfn(args.device, args.n_estimators).fit(X_ros_500, y_ros_500)
    p_old = predict_batched(m_old, Z_va_svd)

    # 2. Fitur klinis FE3 langsung (fit STRICTLY pada train)
    prep = HybridClinicalPreprocessor(feature_set="fe3", use_ohe=False, output_mode="dense", random_state=SEED)
    X_fe3_tr = prep.fit_transform(X_tr_raw, y_tr)
    X_fe3_va = prep.transform(X_va_raw.iloc[val_sub])
    feat_idx = [prep.feature_names_.index(c) for c in TABPFN_TOP_FEATS if c in prep.feature_names_]
    X_fe3_tr_top = X_fe3_tr[:, feat_idx].astype(np.float32)
    X_fe3_va_top = X_fe3_va[:, feat_idx].astype(np.float32)

    # 2a. FE3 + 1.000 baris + ROS 1:1 (~1.770 baris)
    sub_1000 = sample_patient_grouped(tr_df, y_tr, 1000, SEED + 1)
    X_ros_1000, y_ros_1000 = RandomOverSampler(random_state=SEED).fit_resample(X_fe3_tr_top[sub_1000], y_tr[sub_1000])
    print(f"  [2/3] Fitting TabPFN FE3 + ROS ({len(sub_1000)} -> {len(y_ros_1000)} rows, {len(feat_idx)} feats)...", flush=True)
    m_ros = make_tabpfn(args.device, args.n_estimators).fit(X_ros_1000, y_ros_1000)
    p_ros = predict_batched(m_ros, X_fe3_va_top)

    # 2b. FE3 + 2.000 baris unik + TANPA ROS (distribusi prior asli!)
    sub_2000 = sample_patient_grouped(tr_df, y_tr, 2000, SEED + 2)
    print(f"  [3/3] Fitting TabPFN FE3 TANPA ROS ({len(sub_2000)} unique rows, {len(feat_idx)} feats)...", flush=True)
    m_noros = make_tabpfn(args.device, args.n_estimators).fit(X_fe3_tr_top[sub_2000], y_tr[sub_2000])
    p_noros = predict_batched(m_noros, X_fe3_va_top)

    results = {
        "TabPFN_Old_SVD32_ROS500_Raw": crossfit_eval(y_eval, g_eval, p_old, mode="raw"),
        "TabPFN_FE3_ROS1000_Raw": crossfit_eval(y_eval, g_eval, p_ros, mode="raw"),
        "TabPFN_FE3_ROS1000_PriorCorr": crossfit_eval(
            y_eval, g_eval, p_ros, mode="prior", pi_true=pi_true, pi_train=float(y_ros_1000.mean())
        ),
        "TabPFN_FE3_ROS1000_Platt": crossfit_eval(y_eval, g_eval, p_ros, mode="platt"),
        "TabPFN_FE3_NoROS2000_Raw": crossfit_eval(y_eval, g_eval, p_noros, mode="raw"),
        "TabPFN_FE3_NoROS2000_Platt": crossfit_eval(y_eval, g_eval, p_noros, mode="platt"),
        "TabPFN_FE3_NoROS2000_Isotonic": crossfit_eval(y_eval, g_eval, p_noros, mode="isotonic"),
    }

    print("\n=== TABPFN v2 DIAGNOSTIC & CALIBRATION FIX (5-fold cross-fit on Val slice) ===", flush=True)
    for name, s in results.items():
        print(
            f"{name:30s} | thr={s['threshold']['mean']:.4f} | "
            f"F1={s['f1']['mean']:.4f}±{s['f1']['std']:.4f} | "
            f"AUC={s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} | "
            f"AP={s['ap']['mean']:.4f}±{s['ap']['std']:.4f} | "
            f"Brier={s['brier']['mean']:.4f} | LL={s['log_loss']['mean']:.4f} | ECE={s['ece']['mean']:.4f}",
            flush=True,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "device": args.device,
        "n_estimators": args.n_estimators,
        "val_eval_rows": int(len(y_eval)),
        "val_eval_positives": int(y_eval.sum()),
        "val_eval_patients": int(len(np.unique(g_eval))),
        "train_sizes": {
            "old_svd_ros_before": int(len(sub_500)), "old_svd_ros_after": int(len(y_ros_500)),
            "fe3_ros_before": int(len(sub_1000)), "fe3_ros_after": int(len(y_ros_1000)),
            "fe3_noros": int(len(sub_2000)),
        },
        "raw_prob_quantiles": {
            "old_svd_ros": [float(q) for q in np.quantile(p_old, [0.05, 0.50, 0.90, 0.99])],
            "fe3_ros": [float(q) for q in np.quantile(p_ros, [0.05, 0.50, 0.90, 0.99])],
            "fe3_noros": [float(q) for q in np.quantile(p_noros, [0.05, 0.50, 0.90, 0.99])],
        },
        "results": results,
        "elapsed_seconds": float(time.time() - t0),
    }
    (OUT_DIR / "tabpfn_fix_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[TabPFN] Selesai dalam {time.time()-t0:.1f}s -> {OUT_DIR / 'tabpfn_fix_results.json'}", flush=True)


if __name__ == "__main__":
    main()
