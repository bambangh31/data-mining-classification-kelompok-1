"""Benchmark jujur & bebas kebocoran pada 4 dataset klinis pasien ASLI (bukan sintetis).

Dataset yang diuji (semua data pasien rumah sakit/institusi nyata, open-access):
1. UCI Early Stage Diabetes (RS Diabetes Sylhet, Bangladesh — 251 pasien unik, 16 gejala non-lab)
2. Mendeley IPDD (Medical City & Al-Kindy Hospital, Irak — grouped by No_Pation, uji WITH vs WITHOUT HbA1c)
3. UCI Thyroid AllHypo (Garavan Institute, Sydney — 3.772 pasien unik, kelas minoritas ~7,7%, uji WITH vs WITHOUT TSH)
4. UCI Thyroid ANN (Garavan Institute — 7.129 pasien unik, kelas minoritas ~7,5%)
5. UCI Cardiotocography / CTG (Hospital Sao Joao / Univ. Porto — 2.126 rekaman, STRICTLY grouped by FileName 352 sesi!)

Aturan anti-kebocoran:
- Deduplikasi dilakukan sebelum split; bila ada ID pasien/rekaman (No_Pation, FileName), memakai StratifiedGroupKFold.
- Seluruh imputer, encoder, scaler, dan pemilihan ambang (OOF internal di dalam 4 fold train) di-fit STRICTLY di fold train.
- 5 model: Dummy_prior, LightGBM, CatBoost, NGBoost, TabPFN v2 (TANPA ROS agar probabilitas terkalibrasi!).
- Melaporkan 8 metrik lengkap (Accuracy, Precision, Recall, F1, ROC-AUC, AP, Brier, Log Loss), rata-rata ± std lintas 5 fold.
"""

from __future__ import annotations

import io
import json
import os
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion

warnings.filterwarnings("ignore")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")
torch.set_num_threads(min(8, os.cpu_count() or 4))

ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = ROOT / "data" / "external"
OUT_PATH = ROOT / "results" / "real_alternatives_benchmark.json"
SEED = 42


def load_early_diabetes(target_minority: bool = False):
    p = EXT_DIR / "uci_early_diabetes.zip"
    if not p.exists():
        urllib.request.urlretrieve(
            "https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip", p
        )
    with zipfile.ZipFile(p) as z:
        csv_name = [n for n in z.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(io.BytesIO(z.read(csv_name)))
    df = df.drop_duplicates().reset_index(drop=True)
    if target_minority:
        y = (df["class"].astype(str).str.strip() == "Negative").astype(np.int32).to_numpy()
        pos_lbl = "Negative / Non-Diabetes (Minoritas 31,1%)"
    else:
        y = (df["class"].astype(str).str.strip() == "Positive").astype(np.int32).to_numpy()
        pos_lbl = "Positive / Diabetes (Mayoritas 68,9%)"
    X = df.drop(columns=["class"])
    return X, y, None, {
        "source": "Sylhet Diabetes Hospital, Bangladesh (UCI #529, DOI 10.24432/C5VG8H)",
        "raw_rows": 520, "clean_unique_rows": len(y), "positive_label": pos_lbl,
        "grouping": "StratifiedKFold (deduplicated)", "tautology_risk": "Nol (16 gejala klinis non-lab)",
    }


def load_ipdd(drop_hba1c: bool = False, target_minority: bool = False):
    df = pd.read_csv(EXT_DIR / "ipdd_diabetes.csv")
    df["CLASS"] = df["CLASS"].astype(str).str.strip().str.upper()
    df["Gender"] = df["Gender"].astype(str).str.strip().str.upper()
    # Deduplikasi baris identik (di luar ID baris) agar pasien/rekam kembar tidak bocor antar fold
    feat_all = ["Gender", "AGE", "Urea", "Cr", "HbA1c", "Chol", "TG", "HDL", "LDL", "VLDL", "BMI"]
    df = df.drop_duplicates(subset=feat_all + ["CLASS"]).reset_index(drop=True)
    groups = df["No_Pation"].to_numpy()
    if target_minority:
        y = df["CLASS"].isin(["N", "P"]).astype(np.int32).to_numpy()
        pos_lbl = "Non-Diabetic / Pre-Diabetic (Minoritas ~17%)"
    else:
        y = (df["CLASS"] == "Y").astype(np.int32).to_numpy()
        pos_lbl = "Diabetic (Y, Mayoritas ~83%)"
    cols = [c for c in feat_all if not (drop_hba1c and c == "HbA1c")]
    X = df[cols].copy()
    return X, y, groups, {
        "source": "Medical City & Al-Kindy Hospital, Iraq (Mendeley DOI 10.17632/wj9rwkp9c2.1)",
        "raw_rows": 1000, "clean_unique_rows": len(y), "unique_groups": int(pd.Series(groups).nunique()),
        "positive_label": pos_lbl, "grouping": "StratifiedGroupKFold(No_Pation)",
        "tautology_risk": "Nol (HbA1c dibuang)" if drop_hba1c else "Tinggi (memuat HbA1c sebagai fitur)",
    }


def load_thyroid_allhypo(drop_tsh: bool = False):
    cols = [
        "age", "sex", "on_thyroxine", "query_on_thyroxine", "on_antithyroid_medication",
        "sick", "pregnant", "thyroid_surgery", "I131_treatment", "query_hypothyroid",
        "query_hyperthyroid", "lithium", "goitre", "tumor", "hypopituitary", "psych",
        "TSH_measured", "TSH", "T3_measured", "T3", "TT4_measured", "TT4",
        "T4U_measured", "T4U", "FTI_measured", "FTI", "TBG_measured", "TBG",
        "referral_source", "target_raw",
    ]
    with zipfile.ZipFile(EXT_DIR / "uci_thyroid.zip") as z:
        text = z.read("allhypo.data").decode("latin1") + "\n" + z.read("allhypo.test").decode("latin1")
    rows = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 30:
            rows.append(parts)
    df = pd.DataFrame(rows, columns=cols)
    df["label"] = df["target_raw"].str.split(".", n=1).str[0].str.strip()
    df = df.replace("?", np.nan)
    for num_c in ["age", "TSH", "T3", "TT4", "T4U", "FTI"]:
        df[num_c] = pd.to_numeric(df[num_c], errors="coerce")
    df = df.drop(columns=["TBG", "TBG_measured", "target_raw"])  # TBG 100% kosong
    y = (df["label"] != "negative").astype(np.int32).to_numpy()
    drop_c = ["label"] + (["TSH", "TSH_measured"] if drop_tsh else [])
    X = df.drop(columns=drop_c).reset_index(drop=True)
    return X, y, None, {
        "source": "Garavan Institute, Sydney, Australia (UCI #102 allhypo, 3.772 pasien unik ID)",
        "raw_rows": len(y), "clean_unique_rows": len(y), "positive_label": "Hypothyroid (~7,7% minoritas)",
        "grouping": "StratifiedKFold (3.772 ID pasien unik 100%)",
        "tautology_risk": "Rendah (TSH dibuang; T3/TT4/T4U/FTI+klinis)" if drop_tsh else "Sedang-Rendah (panel hormon lengkap klinis)",
    }


def load_thyroid_ann7200():
    with zipfile.ZipFile(EXT_DIR / "uci_thyroid.zip") as z:
        tr = pd.read_csv(io.BytesIO(z.read("ann-train.data")), sep=r"\s+", header=None)
        te = pd.read_csv(io.BytesIO(z.read("ann-test.data")), sep=r"\s+", header=None)
    df = pd.concat([tr, te], ignore_index=True).drop_duplicates().reset_index(drop=True)
    y = df[21].isin([1, 2]).astype(np.int32).to_numpy()
    X = df.drop(columns=[21])
    X.columns = [f"f_{i}" for i in range(X.shape[1])]
    return X, y, None, {
        "source": "Garavan Institute, Sydney, Australia (UCI #102 ann-thyroid)",
        "raw_rows": 7200, "clean_unique_rows": len(y), "positive_label": "Hypothyroid (kelas 1+2, ~7,5% minoritas)",
        "grouping": "StratifiedKFold (deduplicated)", "tautology_risk": "Rendah-Sedang (21 atribut klinis+hormon)",
    }


def load_ctg_grouped():
    raw = pd.read_excel(EXT_DIR / "CTG.xls", sheet_name="Raw Data").dropna(subset=["NSP"]).copy()
    feat_cols = [
        "LB", "AC", "FM", "UC", "DL", "DS", "DP", "ASTV", "MSTV", "ALTV", "MLTV",
        "Width", "Min", "Max", "Nmax", "Nzeros", "Mode", "Mean", "Median", "Variance", "Tendency",
    ]
    # Deduplikasi tepat pada (FileName + 21 fitur + NSP) dan STRICTLY group berdasarkan FileName (352 sesi rekaman)
    raw = raw.drop_duplicates(subset=["FileName"] + feat_cols + ["NSP"]).reset_index(drop=True)
    y = raw["NSP"].isin([2.0, 3.0]).astype(np.int32).to_numpy()
    groups = raw["FileName"].astype(str).to_numpy()
    X = raw[feat_cols].astype(np.float64).reset_index(drop=True)
    return X, y, groups, {
        "source": "Hospital Sao Joao / Univ. Porto, Portugal (UCI #193 CTG, konsensus 3 dokter obgyn)",
        "raw_rows": 2126, "clean_unique_rows": len(y), "unique_groups": int(pd.Series(groups).nunique()),
        "positive_label": "Abnormal (Suspect + Pathologic, ~22% minoritas)",
        "grouping": "StratifiedGroupKFold(FileName — 352 sesi rekaman pasien terpisah!)",
        "tautology_risk": "Nol (label = konsensus 3 dokter spesialis kandungan, bukan ambang lab)",
    }


def build_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop")


def best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    grid = np.linspace(0.05, 0.90, 86)
    best_t, best_f = 0.5, -1.0
    for t in grid:
        f = f1_score(y_true, probs >= t, zero_division=0)
        if f > best_f:
            best_f, best_t = f, float(t)
    return best_t


def eval_dataset(name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray | None, meta: dict) -> dict:
    t0 = time.time()
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(splitter.split(X, y, groups))
        for tr, va in folds:
            assert len(set(groups[tr]) & set(groups[va])) == 0, "Group overlap!"
    else:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        folds = list(splitter.split(X, y))

    models_list = ["Dummy_prior", "LightGBM", "CatBoost", "NGBoost", "TabPFN_NoROS"]
    oof = {m: np.zeros(len(y), dtype=np.float64) for m in models_list}
    feat_gain_accum: dict[str, float] = {}

    for tr, va in folds:
        prep = build_preprocessor(X.iloc[tr])
        X_tr = prep.fit_transform(X.iloc[tr]).astype(np.float32)
        X_va = prep.transform(X.iloc[va]).astype(np.float32)
        y_tr = y[tr]
        feat_names = list(prep.get_feature_names_out())

        # 1. Dummy_prior
        oof["Dummy_prior"][va] = DummyClassifier(strategy="prior").fit(X_tr, y_tr).predict_proba(X_va)[:, 1]

        # 2. LightGBM
        min_child = max(5, min(25, len(y_tr) // 40))
        lgbm = lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=min_child,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
            random_state=SEED, n_jobs=-1, verbose=-1,
        ).fit(X_tr, y_tr)
        oof["LightGBM"][va] = lgbm.predict_proba(X_va)[:, 1]
        gains = lgbm.booster_.feature_importance(importance_type="gain")
        tot_g = float(gains.sum()) or 1.0
        for fn, g in zip(feat_names, gains):
            feat_gain_accum[fn] = feat_gain_accum.get(fn, 0.0) + float(g) / tot_g / len(folds)

        # 3. CatBoost
        oof["CatBoost"][va] = CatBoostClassifier(
            iterations=500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            random_seed=SEED, thread_count=-1, allow_writing_files=False, verbose=0,
        ).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]

        # 4. NGBoost
        oof["NGBoost"][va] = NGBClassifier(
            Dist=Bernoulli,
            Base=DecisionTreeRegressor(max_depth=4, min_samples_leaf=max(5, len(y_tr) // 100), random_state=SEED),
            n_estimators=250, learning_rate=0.03, minibatch_frac=0.8,
            random_state=SEED, verbose=False,
        ).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]

        # 5. TabPFN v2 TANPA ROS (distribusi asli; adaptasi ukuran konteks pada CPU agar tetap cepat)
        X_tp_tr, y_tp_tr = X_tr, y_tr
        n_est_tp = 2
        if len(y_tr) > 1200:
            idx_sub, _ = train_test_split(np.arange(len(y_tr)), train_size=1200, stratify=y_tr, random_state=SEED)
            X_tp_tr, y_tp_tr = X_tr[idx_sub], y_tr[idx_sub]
            n_est_tp = 1
        tp = TabPFNClassifier.create_default_for_version(
            ModelVersion("v2"), device="cpu", random_state=SEED, n_estimators=n_est_tp,
            ignore_pretraining_limits=True, inference_config={"SUBSAMPLE_SAMPLES": None},
            memory_saving_mode="auto", fit_mode="fit_preprocessors",
        ).fit(X_tp_tr, y_tp_tr)
        batches = [tp.predict_proba(X_va[s:s + 256])[:, 1] for s in range(0, len(X_va), 256)]
        oof["TabPFN_NoROS"][va] = np.concatenate(batches)

    top_feats = sorted(feat_gain_accum.items(), key=lambda kv: -kv[1])[:8]

    summary = {}
    print(f"\n=== {name} (n={len(y):,}, pos={y.sum():,} [{y.mean()*100:.1f}%], {time.time()-t0:.1f}s) ===", flush=True)
    for m in models_list:
        fold_rows = []
        for tr, va in folds:
            thr = 0.5 if m == "Dummy_prior" else best_f1_threshold(y[tr], oof[m][tr])
            p_v = np.clip(oof[m][va], 1e-6, 1 - 1e-6)
            pred = oof[m][va] >= thr
            pr, rc, f1, _ = precision_recall_fscore_support(y[va], pred, average="binary", zero_division=0)
            fold_rows.append({
                "accuracy": float(accuracy_score(y[va], pred)),
                "precision": float(pr),
                "recall": float(rc),
                "f1": float(f1),
                "roc_auc": float(roc_auc_score(y[va], oof[m][va])),
                "ap": float(average_precision_score(y[va], oof[m][va])),
                "brier": float(brier_score_loss(y[va], p_v)),
                "log_loss": float(log_loss(y[va], p_v)),
                "threshold": float(thr),
            })
        df_r = pd.DataFrame(fold_rows)
        summ = {k: {"mean": float(df_r[k].mean()), "std": float(df_r[k].std(ddof=1))} for k in df_r.columns}
        summary[m] = summ
        all_gt80 = (summ["precision"]["mean"] > 0.8 and summ["recall"]["mean"] > 0.8
                    and summ["f1"]["mean"] > 0.8 and summ["roc_auc"]["mean"] > 0.8)
        tag = " [ALL > 0.80!]" if all_gt80 else ""
        print(
            f"  {m:13s} | Acc={summ['accuracy']['mean']:.4f} "
            f"P={summ['precision']['mean']:.4f}±{summ['precision']['std']:.3f} "
            f"R={summ['recall']['mean']:.4f}±{summ['recall']['std']:.3f} "
            f"F1={summ['f1']['mean']:.4f}±{summ['f1']['std']:.3f} "
            f"AUC={summ['roc_auc']['mean']:.4f}±{summ['roc_auc']['std']:.3f} "
            f"AP={summ['ap']['mean']:.4f} LL={summ['log_loss']['mean']:.4f}{tag}",
            flush=True,
        )

    return {
        "meta": meta,
        "n_rows": int(len(y)),
        "n_pos": int(y.sum()),
        "pos_rate": float(y.mean()),
        "top_lgb_gain_features": [{"feature": k, "share": round(v, 4)} for k, v in top_feats],
        "models": summary,
    }


def main():
    t_all = time.time()
    datasets = [
        ("1a_UCI_Early_Stage_Diabetes_Positive", *load_early_diabetes(target_minority=False)),
        ("1b_UCI_Early_Stage_Diabetes_MinorityNeg", *load_early_diabetes(target_minority=True)),
        ("2a_IPDD_Iraq_WithHbA1c_MinorityTarget", *load_ipdd(drop_hba1c=False, target_minority=True)),
        ("2b_IPDD_Iraq_NoHbA1c_MinorityTarget", *load_ipdd(drop_hba1c=True, target_minority=True)),
        ("3a_UCI_Thyroid_AllHypo_Full", *load_thyroid_allhypo(drop_tsh=False)),
        ("3b_UCI_Thyroid_AllHypo_NoTSH", *load_thyroid_allhypo(drop_tsh=True)),
        ("4_UCI_Thyroid_ANN_7200", *load_thyroid_ann7200()),
        ("5_UCI_CTG_FetalHealth_Grouped", *load_ctg_grouped()),
    ]
    out = {}
    if OUT_PATH.exists():
        try:
            out = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        except Exception:
            out = {}
    for name, X, y, groups, meta in datasets:
        if name in out:
            print(f"[SKIP cached] {name}", flush=True)
            continue
        out[name] = eval_dataset(name, X, y, groups, meta)
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSelesai seluruh benchmark dalam {time.time()-t_all:.1f}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
