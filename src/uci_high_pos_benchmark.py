"""Benchmark cepat & sah (0 leakage) untuk seluruh skenario proporsi kelas positif tinggi yang belum diuji,
khusus pada LightGBM & NGBoost:
A. UCI Diabetes (<30 hari, split pasien tetap terpisah): number_inpatient >= 3, >= 4, >= 5
B. UCI Diabetes (Any Readmission, split pasien tetap terpisah): number_inpatient >= 1
C. Dataset diabetes eksternal di data/external/ (5-fold Stratified CV): ipdd_diabetes.csv, uci_dr_debrecen.zip
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.tree import DecisionTreeRegressor

from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT
from src.uci_feature_experiments import DROPPED_STANDARD, OUTPUT_DIR, SEED, _icd9_group, make_preprocessor
from src.uci_high_risk_cohort_lgbm_ngb import build_cohort_features, run_lgb_5fold, run_ngb_5fold
from src.uci_push_performance import HIGH_CARD_COLS, fit_target_freq_encodings, load_all_splits
from src.week12 import choose_threshold

OUT_CSV = OUTPUT_DIR / "high_pos_benchmark.csv"


def eval_uci_cohort(name: str, tr_all: pd.DataFrame, va_all: pd.DataFrame, te_all: pd.DataFrame,
                    splits: dict, min_inpt: int, any_readm: bool = False) -> list[dict]:
    m_tr = splits["train"]["df"]["number_inpatient"].to_numpy() >= min_inpt
    m_va = splits["validation"]["df"]["number_inpatient"].to_numpy() >= min_inpt
    m_te = splits["test"]["df"]["number_inpatient"].to_numpy() >= min_inpt

    if any_readm:
        cleaned = pd.read_csv(ROOT / "data/processed/diabetes/cleaned.csv", usecols=["encounter_id", "readmitted"], dtype=str).set_index("encounter_id")
        y_tr = cleaned.loc[splits["train"]["ids"]["encounter_id"], "readmitted"].isin(["<30", ">30"]).astype("int8").to_numpy()[m_tr]
        y_va = cleaned.loc[splits["validation"]["ids"]["encounter_id"], "readmitted"].isin(["<30", ">30"]).astype("int8").to_numpy()[m_va]
        y_te = cleaned.loc[splits["test"]["ids"]["encounter_id"], "readmitted"].isin(["<30", ">30"]).astype("int8").to_numpy()[m_te]
    else:
        y_tr = splits["train"]["y"][m_tr]
        y_va = splits["validation"]["y"][m_va]
        y_te = splits["test"]["y"][m_te]

    grp_tr = splits["train"]["groups"][m_tr]
    tr_b = tr_all.loc[m_tr].reset_index(drop=True)
    va_b = va_all.loc[m_va].reset_index(drop=True)
    te_b = te_all.loc[m_te].reset_index(drop=True)

    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_b, y_tr, grp_tr, [va_b, te_b], HIGH_CARD_COLS, smoothing=15.0)
    tr_f = pd.concat([tr_b, tr_te], axis=1)
    va_f = pd.concat([va_b, va_te], axis=1)
    te_f = pd.concat([te_b, te_te], axis=1)

    lgb_cfg = {"lr": 0.02, "num_leaves": 15, "min_child_samples": 30, "colsample": 0.7, "reg_alpha": 1.0, "reg_lambda": 8.0}
    ngb_cfg = {"max_depth": 3, "min_samples_leaf": 25, "n_estimators": 150, "lr": 0.03, "col_sample": 0.80}

    rows = []
    for mlabel, fn, cfg in [("LightGBM", run_lgb_5fold, lgb_cfg), ("NGBoost", run_ngb_5fold, ngb_cfg)]:
        oof, vp, tp, sec = fn(cfg, tr_f, y_tr, grp_tr, va_f, te_f)
        thr, _ = choose_threshold(y_tr, oof)
        mt = binary_metrics(y_te, tp, thr)
        mt05 = binary_metrics(y_te, tp, 0.5)
        rows.append({
            "skenario": name, "model": mlabel, "n_eval": int(len(y_te)), "pos_pct": round(float(y_te.mean() * 100), 2),
            "acc_05": mt05["accuracy"], "acc_f1opt": mt["accuracy"], "precision": mt["precision"],
            "recall": mt["recall"], "f1": mt["f1"], "roc_auc": mt["roc_auc"], "ap": mt["average_precision"],
        })
        print(f"  {name:34s} | {mlabel:8s} | n_test={len(y_te):5,d} (pos {y_te.mean()*100:5.2f}%) | Acc(0.5)={mt05['accuracy']:.4f} | F1={mt['f1']:.4f} (Prec={mt['precision']:.4f}, Rec={mt['recall']:.4f}) | AUC={mt['roc_auc']:.4f}", flush=True)
    return rows


def eval_external_5fold(name: str, X: pd.DataFrame, y: np.ndarray) -> list[dict]:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for mlabel in ("LightGBM", "NGBoost"):
        oof = np.zeros(len(y), dtype=np.float64)
        for fold, (fi, hi) in enumerate(cv.split(X, y), start=1):
            prep = make_preprocessor(X.iloc[fi], scale_numeric=False, min_frequency=5, sparse_output=False)
            xf = np.asarray(prep.fit_transform(X.iloc[fi]), dtype=np.float32)
            xh = np.asarray(prep.transform(X.iloc[hi]), dtype=np.float32)
            if mlabel == "LightGBM":
                m = lgb.LGBMClassifier(
                    objective="binary", n_estimators=400, learning_rate=0.03,
                    num_leaves=15, min_child_samples=15, subsample=0.8, colsample_bytree=0.8,
                    reg_lambda=2.0, random_state=SEED + fold, n_jobs=-1, verbosity=-1,
                ).fit(xf, y[fi])
                oof[hi] = m.predict_proba(xh)[:, 1]
            else:
                m = NGBClassifier(
                    Dist=Bernoulli,
                    Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=SEED + fold),
                    n_estimators=200, learning_rate=0.03, minibatch_frac=0.8,
                    random_state=SEED + fold, verbose=False,
                ).fit(xf, y[fi])
                oof[hi] = positive_probability(m, xh)
        m05 = binary_metrics(y, oof, 0.5)
        thr, _ = choose_threshold(y, oof)
        mf1 = binary_metrics(y, oof, thr)
        rows.append({
            "skenario": name, "model": mlabel, "n_eval": int(len(y)), "pos_pct": round(float(y.mean() * 100), 2),
            "acc_05": m05["accuracy"], "acc_f1opt": mf1["accuracy"], "precision": mf1["precision"],
            "recall": mf1["recall"], "f1": mf1["f1"], "roc_auc": mf1["roc_auc"], "ap": mf1["average_precision"],
        })
        print(f"  {name:34s} | {mlabel:8s} | n_5fold={len(y):4,d} (pos {y.mean()*100:5.2f}%) | Acc(0.5)={m05['accuracy']:.4f} | F1={mf1['f1']:.4f} (Prec={mf1['precision']:.4f}, Rec={mf1['recall']:.4f}) | AUC={mf1['roc_auc']:.4f}", flush=True)
    return rows


def main():
    splits = load_all_splits()
    standard_cols = [c for c in splits["train"]["df"].columns if c not in DROPPED_STANDARD]
    tr_all = build_cohort_features(splits["train"]["df"], splits["train"]["ids"], standard_cols)
    va_all = build_cohort_features(splits["validation"]["df"], splits["validation"]["ids"], standard_cols)
    te_all = build_cohort_features(splits["test"]["df"], splits["test"]["ids"], standard_cols)

    all_rows = []
    print("=== A. UCI DIABETES (<30 hari): Kohort Risiko Sangat Tinggi ===", flush=True)
    for k in (3, 4, 5):
        all_rows += eval_uci_cohort(f"UCI <30 (inpatient >= {k})", tr_all, va_all, te_all, splits, min_inpt=k, any_readm=False)

    print("\n=== B. UCI DIABETES (Any Readmission): inpatient >= 1 ===", flush=True)
    all_rows += eval_uci_cohort("UCI AnyReadm (inpatient >= 1)", tr_all, va_all, te_all, splits, min_inpt=1, any_readm=True)

    print("\n=== C. DATASET DIABETES EKSTERNAL (data/external/, 5-fold CV) ===", flush=True)
    # 1. IPDD Diabetes (biner: Y vs N/P)
    ipdd = pd.read_csv(ROOT / "data/external/ipdd_diabetes.csv")
    y_ipdd = ipdd.iloc[:, -1].astype(str).str.strip().eq("Y").astype("int8").to_numpy()
    X_ipdd = ipdd.drop(columns=[ipdd.columns[0], ipdd.columns[1], ipdd.columns[-1]])  # drop ID, No_Pation, CLASS
    all_rows += eval_external_5fold("IPDD Diabetes (Lab Numerik)", X_ipdd, y_ipdd)

    # 2. UCI Diabetic Retinopathy Debrecen
    with zipfile.ZipFile(ROOT / "data/external/uci_dr_debrecen.zip") as z:
        fn = [f for f in z.namelist() if f.endswith(".arff") or f.endswith(".csv")][0]
        lines = [l.decode("utf-8", errors="ignore").strip() for l in z.open(fn).readlines()]
        data_lines = [l.split(",") for l in lines if l and not l.startswith("@") and not l.startswith("%")]
    dr_df = pd.DataFrame(data_lines)
    y_dr = pd.to_numeric(dr_df.iloc[:, -1]).astype("int8").to_numpy()
    X_dr = dr_df.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
    X_dr.columns = [f"f_{i}" for i in range(X_dr.shape[1])]
    all_rows += eval_external_5fold("UCI Diabetic Retinopathy", X_dr, y_dr)

    pd.DataFrame(all_rows).to_csv(OUT_CSV, index=False)
    print("\nSelesai! Hasil disimpan di:", OUT_CSV, flush=True)


if __name__ == "__main__":
    main()
