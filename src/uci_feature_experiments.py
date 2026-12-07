"""Eksperimen sistematis seleksi fitur (korelasi, forward selection, pruning) dan feature engineering klinis
berdasarkan hasil audit 47 fitur UCI Diabetes pada model LightGBM, CatBoost, NGBoost, dan Logistic Regression
(tanpa TabPFN).

Semua evaluasi menggunakan split validasi berbasis pasien yang terpisah dari data latih
(70.071 latih, 15.065 validasi, 0 overlap pasien). Set uji akhir tidak disentuh.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from scipy import sparse
from scipy.stats import chi2_contingency, spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.discharge_features import MEDICATIONS
from src.mining import binary_metrics, make_feature_adapter, positive_probability
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, make_target, write_json
from src.uci_lightgbm_search import PARAMETERS as LGB_PARAMS
from src.week12 import choose_threshold

SEED = 42
DATA_DIR = ROOT / "data/processed/diabetes"
OUTPUT_DIR = ROOT / "results/uci-feature-experiments"

# Urutan fitur dari PDF audit-47-fitur-uci-diabetes-lightgbm.pdf
TOP4_FEATURES = [
    "number_inpatient",
    "discharge_disposition_id",
    "diag_3",
    "diag_2",
]

# Kandidat penambahan bertahap (peringkat 5-17 + fitur klinis non-konstan yang relevan)
CANDIDATE_QUEUE = [
    "diag_1",               # #5 (F1 21.02%)
    "time_in_hospital",     # #6 (F1 20.56%)
    "number_diagnoses",     # #7 (F1 20.49%)
    "num_medications",      # #8 (F1 20.45%)
    "medical_specialty",    # #9 (F1 20.39%)
    "payer_code",           # #10 (F1 19.97%)
    "diabetesMed",          # #11 (F1 19.94%)
    "race",                 # #12 (F1 19.93%)
    "num_procedures",       # #13 (F1 19.91%)
    "admission_source_id",  # #14 (F1 19.89%)
    "metformin",            # #15 (F1 19.85%)
    "number_outpatient",    # #16 (F1 19.85%)
    "num_lab_procedures",   # #17 (F1 19.84%)
    "number_emergency",     # #33 (numerik kunjungan IGD)
    "admission_type_id",    # #19 (tipe masuk RS)
    "change",               # #20 (perubahan obat)
    "A1Cresult",            # #45 (hasil HbA1c)
    "max_glu_serum",        # #28 (hasil glukosa serum)
    "insulin",              # #46 (penggunaan/titrasi insulin)
    "age",                  # #47 (kelompok usia)
    "gender",               # #23 (jenis kelamin)
]

# Fitur standar (43 fitur, sama dengan preprocessing standar)
DROPPED_STANDARD = {"weight", "examide", "citoglipton", "acetohexamide"}


def load_data():
    cleaned = DATA_DIR / "cleaned.csv"
    cols = pd.read_csv(cleaned, nrows=0).columns
    # Baca dengan keep_default_na=False agar "None" pada A1Cresult/max_glu_serum tetap utuh
    df = pd.read_csv(cleaned, dtype=str, keep_default_na=False)
    df = df.replace({"": np.nan})
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index(IDS[0], verify_integrity=True)

    splits = {}
    for split in ("train", "validation"):
        ids = pd.read_csv(DATA_DIR / f"ids_{split}.csv", dtype=str)
        part = df.loc[ids["encounter_id"]].reset_index(drop=True)
        y = pd.read_csv(DATA_DIR / f"y_{split}.csv")["target"].to_numpy()
        assert part["patient_nbr"].equals(ids["patient_nbr"]), f"Patient mismatch in {split}"
        assert np.array_equal(make_target(part, "binary"), y), f"Target mismatch in {split}"
        splits[split] = {
            "df": part.drop(columns=["patient_nbr", TARGET]),
            "y": y,
            "groups": ids["patient_nbr"].to_numpy(),
            "patients": set(ids["patient_nbr"]),
        }
    assert not (splits["train"]["patients"] & splits["validation"]["patients"]), "Patient overlap!"
    standard_cols = [c for c in splits["train"]["df"].columns if c not in DROPPED_STANDARD]
    return splits, standard_cols


def cramers_v_corrected(x: pd.Series, y: pd.Series) -> float:
    """Bias-corrected Cramér's V untuk pasangan variabel kategorikal/diskret."""
    ct = pd.crosstab(x.astype(object).fillna("MISSING").astype(str), y.astype(object).fillna("MISSING").astype(str))
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(ct)[0]
    n = ct.sum().sum()
    phi2 = chi2 / n
    r, k = ct.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(1, n - 1))
    rcorr = r - ((r - 1) ** 2) / max(1, n - 1)
    kcorr = k - ((k - 1) ** 2) / max(1, n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else 0.0


def run_correlation_analysis(train_df: pd.DataFrame, y_train: np.ndarray) -> dict:
    """Analisis korelasi/asosiasi untuk Top-4 dan Top-11 fitur pada data latih."""
    top11 = TOP4_FEATURES + CANDIDATE_QUEUE[:7]
    target_s = pd.Series(y_train, name="readmitted_lt30")

    # 1. Asosiasi masing-masing fitur dengan target
    target_assoc = []
    for col in top11:
        is_num = col in NUMERIC
        if is_num:
            sp_r, _ = spearmanr(train_df[col].fillna(train_df[col].median()), y_train)
            # Diskretisasi ringan untuk Cramér's V agar seragam
            binned = pd.qcut(train_df[col], q=5, duplicates="drop") if train_df[col].nunique() > 10 else train_df[col]
            cv = cramers_v_corrected(binned, target_s)
        else:
            sp_r = np.nan
            cv = cramers_v_corrected(train_df[col], target_s)
        target_assoc.append({
            "feature": col,
            "type": "numeric" if is_num else "categorical",
            "nunique_train": int(train_df[col].nunique(dropna=True)),
            "missing_pct_train": round(float(train_df[col].isna().mean() * 100), 2),
            "cramers_v_with_target": round(cv, 4),
            "spearman_with_target": round(float(sp_r), 4) if pd.notna(sp_r) else None,
        })

    # 2. Matriks asosiasi (Cramér's V) antar Top-4 fitur
    top4_matrix = pd.DataFrame(index=TOP4_FEATURES, columns=TOP4_FEATURES, dtype=float)
    for c1 in TOP4_FEATURES:
        for c2 in TOP4_FEATURES:
            if c1 == c2:
                top4_matrix.loc[c1, c2] = 1.0
            else:
                s1 = pd.qcut(train_df[c1], q=5, duplicates="drop") if (c1 in NUMERIC and train_df[c1].nunique() > 10) else train_df[c1]
                s2 = pd.qcut(train_df[c2], q=5, duplicates="drop") if (c2 in NUMERIC and train_df[c2].nunique() > 10) else train_df[c2]
                top4_matrix.loc[c1, c2] = round(cramers_v_corrected(s1, s2), 4)

    # 3. Matriks korelasi Spearman antar fitur numerik di Top-11
    num_top = [c for c in top11 if c in NUMERIC]
    num_corr = train_df[num_top].corr(method="spearman").round(4)

    return {
        "target_assoc": pd.DataFrame(target_assoc),
        "top4_cramers_v": top4_matrix,
        "numeric_spearman": num_corr,
    }


def _icd9_group(series: pd.Series) -> pd.Series:
    """Kelompokkan kode ICD-9 asli ke kategori penyakit klinis standar."""
    s = series.fillna("missing").astype(str).str.strip()
    out = pd.Series("other", index=s.index, dtype="object")
    out[s == "missing"] = "missing"
    out[s.str.startswith("250")] = "diabetes"
    out[s.str.startswith(("E", "V"))] = "external_v"
    num = pd.to_numeric(s.str.split(".", n=1).str[0], errors="coerce")
    out[(num >= 390) & (num <= 459) | (num == 785)] = "circulatory"
    out[(num >= 460) & (num <= 519) | (num == 786)] = "respiratory"
    out[(num >= 520) & (num <= 579) | (num == 787)] = "digestive"
    out[(num >= 580) & (num <= 629) | (num == 788)] = "renal_gu"
    out[(num >= 140) & (num <= 239)] = "neoplasm"
    out[(num >= 800) & (num <= 999)] = "injury"
    out[(num >= 710) & (num <= 739)] = "musculoskeletal"
    return out


def _discharge_group(series: pd.Series) -> pd.Series:
    """Kelompokkan discharge_disposition_id berdasarkan IDS_mapping.csv resmi."""
    s = series.fillna("missing").astype(str).str.strip()
    # Normalisasi jika ada '.0'
    s = s.str.replace(r"\.0$", "", regex=True)
    mapping = {
        "1": "home",
        "6": "home_health",
        "8": "home_health",
        "2": "facility_transfer",
        "3": "snf_transfer",
        "4": "facility_transfer",
        "5": "facility_transfer",
        "15": "facility_transfer",
        "22": "rehab_transfer",
        "23": "ltc_transfer",
        "24": "facility_transfer",
        "27": "facility_transfer",
        "28": "facility_transfer",
        "29": "facility_transfer",
        "30": "facility_transfer",
        "7": "left_ama",
        "9": "admitted_inpatient",
        "12": "expected_return",
        "16": "expected_return",
        "17": "expected_return",
        "13": "hospice",
        "14": "hospice",
        "missing": "missing",
    }
    return s.map(lambda v: mapping.get(v, "other"))


def build_engineered_feature_groups(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Bangun 5 grup fitur baru yang 100% berasal dari kolom asli dataset UCI Diabetes."""
    groups: dict[str, pd.DataFrame] = {}

    # FE-1: Status Pulang Klinis (dari discharge_disposition_id & IDS_mapping.csv)
    d_code = df["discharge_disposition_id"].fillna("missing").astype(str).str.replace(r"\.0$", "", regex=True)
    d_grp = _discharge_group(df["discharge_disposition_id"])
    groups["FE1_discharge_clinical"] = pd.DataFrame({
        "fe_discharge_group": d_grp,
        "fe_is_home_discharge": d_code.eq("1").astype(np.float32),
        "fe_is_facility_or_rehab": d_code.isin(["2", "3", "4", "5", "15", "22", "23", "24", "28"]).astype(np.float32),
        "fe_is_ama_or_return": d_code.isin(["7", "9", "12", "16", "17"]).astype(np.float32),
        "fe_is_hospice": d_code.isin(["13", "14"]).astype(np.float32),
    }, index=df.index)

    # FE-2: Pengelompokan Penyakit ICD-9 & Komorbiditas Risiko Tinggi (dari diag_1/2/3)
    d1_str = df["diag_1"].fillna("").astype(str)
    d2_str = df["diag_2"].fillna("").astype(str)
    d3_str = df["diag_3"].fillna("").astype(str)
    has_dm_comp = (
        d1_str.str.match(r"^250\.[1-9]")
        | d2_str.str.match(r"^250\.[1-9]")
        | d3_str.str.match(r"^250\.[1-9]")
    )
    has_hf = d1_str.str.startswith("428") | d2_str.str.startswith("428") | d3_str.str.startswith("428")
    has_renal = (
        d1_str.str.startswith(("584", "585", "403", "404"))
        | d2_str.str.startswith(("584", "585", "403", "404"))
        | d3_str.str.startswith(("584", "585", "403", "404"))
    )
    groups["FE2_icd9_comorbidity"] = pd.DataFrame({
        "fe_diag1_group": _icd9_group(df["diag_1"]),
        "fe_diag2_group": _icd9_group(df["diag_2"]),
        "fe_diag3_group": _icd9_group(df["diag_3"]),
        "fe_is_diabetes_primary": d1_str.str.startswith("250").astype(np.float32),
        "fe_has_diabetes_complication": has_dm_comp.astype(np.float32),
        "fe_has_heart_failure": has_hf.astype(np.float32),
        "fe_has_renal_disease": has_renal.astype(np.float32),
    }, index=df.index)

    # FE-3: Pola Obat Diabetes & Titrasi Dosis (dari 23 kolom obat + change + diabetesMed)
    drugs = df[MEDICATIONS]
    meds_up = drugs.eq("Up").sum(axis=1).astype(np.float32)
    meds_down = drugs.eq("Down").sum(axis=1).astype(np.float32)
    meds_active = drugs.isin(["Steady", "Up", "Down"]).sum(axis=1).astype(np.float32)
    insulin_titrated = df["insulin"].isin(["Up", "Down"]).astype(np.float32)
    poly_change = ((df["num_medications"] >= 15) & (df["change"] == "Ch")).astype(np.float32)
    groups["FE3_medication_regimen"] = pd.DataFrame({
        "fe_meds_active_count": meds_active,
        "fe_meds_up_count": meds_up,
        "fe_meds_down_count": meds_down,
        "fe_meds_changed_count": meds_up + meds_down,
        "fe_insulin_titrated": insulin_titrated,
        "fe_polypharmacy_with_change": poly_change,
    }, index=df.index)

    # FE-4: Kontrol Glikemik & Penyesuaian Terapi (dari A1Cresult, max_glu_serum, change, insulin)
    a1c = df["A1Cresult"].fillna("None").astype(str)
    glu = df["max_glu_serum"].fillna("None").astype(str)
    uncontrolled = (a1c.isin([">7", ">8"]) | glu.isin([">200", ">300"])).astype(np.float32)
    severe_uncontrolled = (a1c.eq(">8") | glu.eq(">300")).astype(np.float32)
    uncontrolled_no_change = ((severe_uncontrolled == 1) & (df["change"] == "No")).astype(np.float32)
    groups["FE4_glycemic_control"] = pd.DataFrame({
        "fe_glycemic_uncontrolled": uncontrolled,
        "fe_severe_uncontrolled": severe_uncontrolled,
        "fe_uncontrolled_no_med_change": uncontrolled_no_change,
        "fe_a1c_tested": a1c.ne("None").astype(np.float32),
    }, index=df.index)

    # FE-5: Beban Utilisasi, Rasio Intensitas & Interaksi Top Fitur (LACE-proxy)
    inpt = df["number_inpatient"].fillna(0)
    emerg = df["number_emergency"].fillna(0)
    outpt = df["number_outpatient"].fillna(0)
    days = df["time_in_hospital"].clip(lower=1)
    prior_total = inpt + emerg + outpt
    prior_acute = inpt + emerg
    inpt_bin = pd.cut(inpt, bins=[-1, 0, 1, np.inf], labels=["0", "1", "2plus"]).astype(str)
    is_emerg_adm = df["admission_type_id"].fillna("").astype(str).str.replace(r"\.0$", "", regex=True).eq("1").astype(np.float32)
    lace_proxy = (
        np.minimum(days, 14) * 0.5
        + is_emerg_adm * 3.0
        + np.minimum(df["number_diagnoses"].fillna(0), 9) * 0.5
        + np.minimum(emerg, 4) * 1.0
        + np.minimum(inpt, 4) * 2.0
    ).astype(np.float32)
    groups["FE5_utilization_lace_interaction"] = pd.DataFrame({
        "fe_prior_total_visits": prior_total.astype(np.float32),
        "fe_prior_acute_visits": prior_acute.astype(np.float32),
        "fe_inpatient_ratio": (inpt / (prior_total + 1.0)).astype(np.float32),
        "fe_meds_per_day": (df["num_medications"] / days).astype(np.float32),
        "fe_labs_per_day": (df["num_lab_procedures"] / days).astype(np.float32),
        "fe_diag_x_meds": (df["number_diagnoses"] * df["num_medications"]).astype(np.float32),
        "fe_lace_proxy_score": lace_proxy,
        "fe_inpatient_x_discharge": inpt_bin + "__" + d_grp,
    }, index=df.index)

    return groups


def make_preprocessor(df: pd.DataFrame, *, scale_numeric: bool = False, min_frequency: int = 10, sparse_output: bool = True):
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in num_cols]
    transformers = []
    if num_cols:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), num_cols))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency,
                                         sparse_output=sparse_output, dtype=np.float32)),
            ]),
            cat_cols,
        ))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3 if sparse_output else 0.0)


def eval_lightgbm_oof(train_x_df: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray,
                      val_x_df: pd.DataFrame, y_val: np.ndarray) -> dict:
    """Protokol identik dengan PDF audit: pilih threshold F1 pada 3-fold OOF pasien di train, evaluasi di validation."""
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=3)
    oof = np.zeros(len(y_train), dtype=np.float64)
    for fit_idx, hold_idx in cv.split(train_x_df, y_train, groups_train):
        prep = make_preprocessor(train_x_df, scale_numeric=False, min_frequency=10, sparse_output=True)
        x_fit = prep.fit_transform(train_x_df.iloc[fit_idx])
        x_hold = prep.transform(train_x_df.iloc[hold_idx])
        model = LGBMClassifier(**LGB_PARAMS)
        model.fit(x_fit, y_train[fit_idx])
        oof[hold_idx] = model.booster_.predict(x_hold, num_threads=LGB_PARAMS["n_jobs"])

    oof_thr, _ = choose_threshold(y_train, oof)

    prep_full = make_preprocessor(train_x_df, scale_numeric=False, min_frequency=10, sparse_output=True)
    x_tr = prep_full.fit_transform(train_x_df)
    x_va = prep_full.transform(val_x_df)
    model_full = LGBMClassifier(**LGB_PARAMS)
    model_full.fit(x_tr, y_train)
    val_prob = model_full.booster_.predict(x_va, num_threads=LGB_PARAMS["n_jobs"])

    m_oof = binary_metrics(y_val, val_prob, oof_thr)
    m_05 = binary_metrics(y_val, val_prob, 0.5)
    elapsed = time.perf_counter() - t0
    return {
        "n_raw_features": train_x_df.shape[1],
        "n_encoded_cols": int(x_tr.shape[1]),
        "threshold_oof": float(oof_thr),
        "accuracy_05": float(m_05["accuracy"]),
        "f1_05": float(m_05["f1"]),
        **{k: float(m_oof[k]) if isinstance(m_oof[k], (float, np.floating)) else int(m_oof[k])
           for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier_score", "tn", "fp", "fn", "tp")},
        "seconds": round(elapsed, 2),
    }


def eval_catboost_oof(train_x_df: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray,
                      val_x_df: pd.DataFrame, y_val: np.ndarray) -> dict:
    """CatBoost dengan native categorical handling + 3-fold OOF threshold di train."""
    t0 = time.perf_counter()
    tr = train_x_df.copy()
    va = val_x_df.copy()
    cat_cols = [c for c in tr.columns if not pd.api.types.is_numeric_dtype(tr[c])]
    num_cols = [c for c in tr.columns if c not in cat_cols]
    for c in cat_cols:
        tr[c] = tr[c].fillna("missing").astype(str)
        va[c] = va[c].fillna("missing").astype(str)
    for c in num_cols:
        med = tr[c].median()
        tr[c] = tr[c].fillna(med).astype(np.float32)
        va[c] = va[c].fillna(med).astype(np.float32)

    cb_params = dict(
        iterations=500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
        loss_function="Logloss", random_seed=SEED, thread_count=4, verbose=False,
    )
    cv = StratifiedGroupKFold(n_splits=3)
    oof = np.zeros(len(y_train), dtype=np.float64)
    for fit_idx, hold_idx in cv.split(tr, y_train, groups_train):
        m = CatBoostClassifier(**cb_params)
        m.fit(tr.iloc[fit_idx], y_train[fit_idx], cat_features=cat_cols)
        oof[hold_idx] = m.predict_proba(tr.iloc[hold_idx])[:, 1]
    oof_thr, _ = choose_threshold(y_train, oof)

    m_full = CatBoostClassifier(**cb_params)
    m_full.fit(tr, y_train, cat_features=cat_cols)
    val_prob = m_full.predict_proba(va)[:, 1]

    m_oof = binary_metrics(y_val, val_prob, oof_thr)
    m_05 = binary_metrics(y_val, val_prob, 0.5)
    elapsed = time.perf_counter() - t0
    return {
        "n_raw_features": train_x_df.shape[1],
        "n_encoded_cols": train_x_df.shape[1],
        "threshold_oof": float(oof_thr),
        "accuracy_05": float(m_05["accuracy"]),
        "f1_05": float(m_05["f1"]),
        **{k: float(m_oof[k]) if isinstance(m_oof[k], (float, np.floating)) else int(m_oof[k])
           for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier_score", "tn", "fp", "fn", "tp")},
        "seconds": round(elapsed, 2),
    }


def eval_logreg_oof(train_x_df: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray,
                    val_x_df: pd.DataFrame, y_val: np.ndarray) -> dict:
    """Logistic Regression (L2) dengan 3-fold OOF threshold di train."""
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=3)
    oof = np.zeros(len(y_train), dtype=np.float64)
    for fit_idx, hold_idx in cv.split(train_x_df, y_train, groups_train):
        prep = make_preprocessor(train_x_df, scale_numeric=True, min_frequency=10, sparse_output=True)
        x_fit = prep.fit_transform(train_x_df.iloc[fit_idx])
        x_hold = prep.transform(train_x_df.iloc[hold_idx])
        m = LogisticRegression(C=0.5, max_iter=500, random_state=SEED)
        m.fit(x_fit, y_train[fit_idx])
        oof[hold_idx] = m.predict_proba(x_hold)[:, 1]
    oof_thr, _ = choose_threshold(y_train, oof)

    prep_full = make_preprocessor(train_x_df, scale_numeric=True, min_frequency=10, sparse_output=True)
    x_tr = prep_full.fit_transform(train_x_df)
    x_va = prep_full.transform(val_x_df)
    m_full = LogisticRegression(C=0.5, max_iter=500, random_state=SEED)
    m_full.fit(x_tr, y_train)
    val_prob = m_full.predict_proba(x_va)[:, 1]

    m_oof = binary_metrics(y_val, val_prob, oof_thr)
    m_05 = binary_metrics(y_val, val_prob, 0.5)
    elapsed = time.perf_counter() - t0
    return {
        "n_raw_features": train_x_df.shape[1],
        "n_encoded_cols": int(x_tr.shape[1]),
        "threshold_oof": float(oof_thr),
        "accuracy_05": float(m_05["accuracy"]),
        "f1_05": float(m_05["f1"]),
        **{k: float(m_oof[k]) if isinstance(m_oof[k], (float, np.floating)) else int(m_oof[k])
           for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier_score", "tn", "fp", "fn", "tp")},
        "seconds": round(elapsed, 2),
    }


def eval_ngboost_inner(train_x_df: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray,
                       val_x_df: pd.DataFrame, y_val: np.ndarray, *, use_svd: bool = False) -> dict:
    """NGBoost: pilih threshold pada 1 split pasien internal (80/20 di train) agar cepat & bebas leakage,
    lalu latih penuh pada train dan evaluasi pada validation."""
    t0 = time.perf_counter()
    # Untuk NGBoost direct tanpa SVD, batasi kategori sangat jarang (min_frequency=100) agar matriks padat tetap efisien
    tr_copy = train_x_df.copy()
    va_copy = val_x_df.copy()
    if not use_svd:
        # Ganti diag_1/2/3 mentah (700+ kode) dengan grup ICD-9 jika ada agar tidak meledak dimensinya pada NGBoost dense
        for dcol in ("diag_1", "diag_2", "diag_3"):
            if dcol in tr_copy.columns:
                tr_copy[dcol] = _icd9_group(tr_copy[dcol])
                va_copy[dcol] = _icd9_group(va_copy[dcol])

    def _fit_transform(fit_df, eval_df):
        if use_svd:
            prep = make_preprocessor(fit_df, scale_numeric=False, min_frequency=10, sparse_output=True)
            x_f_sp = prep.fit_transform(fit_df)
            x_e_sp = prep.transform(eval_df)
            adapter = make_feature_adapter(x_f_sp, seed=SEED, components=32)
            return adapter.transform(x_f_sp).astype(np.float32), adapter.transform(x_e_sp).astype(np.float32)
        prep = make_preprocessor(fit_df, scale_numeric=False, min_frequency=100, sparse_output=False)
        x_f = np.asarray(prep.fit_transform(fit_df), dtype=np.float32)
        x_e = np.asarray(prep.transform(eval_df), dtype=np.float32)
        return x_f, x_e

    def _make_ngb():
        return NGBClassifier(
            Dist=Bernoulli,
            Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=SEED),
            n_estimators=150, learning_rate=0.03, minibatch_frac=0.75,
            random_state=SEED, verbose=False,
        )

    cv = StratifiedGroupKFold(n_splits=5)
    fit_idx, hold_idx = next(cv.split(tr_copy, y_train, groups_train))
    x_fit, x_hold = _fit_transform(tr_copy.iloc[fit_idx], tr_copy.iloc[hold_idx])
    m_in = _make_ngb().fit(x_fit, y_train[fit_idx])
    hold_prob = positive_probability(m_in, x_hold)
    inner_thr, _ = choose_threshold(y_train[hold_idx], hold_prob)

    x_tr, x_va = _fit_transform(tr_copy, va_copy)
    m_full = _make_ngb().fit(x_tr, y_train)
    val_prob = positive_probability(m_full, x_va)

    m_oof = binary_metrics(y_val, val_prob, inner_thr)
    m_05 = binary_metrics(y_val, val_prob, 0.5)
    elapsed = time.perf_counter() - t0
    return {
        "n_raw_features": train_x_df.shape[1],
        "n_encoded_cols": int(x_tr.shape[1]),
        "threshold_oof": float(inner_thr),
        "accuracy_05": float(m_05["accuracy"]),
        "f1_05": float(m_05["f1"]),
        **{k: float(m_oof[k]) if isinstance(m_oof[k], (float, np.floating)) else int(m_oof[k])
           for k in ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "brier_score", "tn", "fp", "fn", "tp")},
        "seconds": round(elapsed, 2),
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    splits, standard_cols = load_data()
    tr_df, y_tr, grp_tr = splits["train"]["df"], splits["train"]["y"], splits["train"]["groups"]
    va_df, y_va = splits["validation"]["df"], splits["validation"]["y"]

    print("=== TAHAP 1: Analisis Korelasi & Asosiasi Fitur Teratas ===", flush=True)
    corr = run_correlation_analysis(tr_df, y_tr)
    corr["target_assoc"].to_csv(OUTPUT_DIR / "tahap1_korelasi_target.csv", index=False)
    corr["top4_cramers_v"].to_csv(OUTPUT_DIR / "tahap1_top4_cramers_v.csv")
    corr["numeric_spearman"].to_csv(OUTPUT_DIR / "tahap1_numeric_spearman.csv")
    print(corr["top4_cramers_v"].to_string(), flush=True)

    print("\n=== TAHAP 2: Forward Selection & Pruning Bertahap (LightGBM) ===", flush=True)
    forward_rows = []

    # Baseline 43 fitur standar
    base_res = eval_lightgbm_oof(tr_df[standard_cols], y_tr, grp_tr, va_df[standard_cols], y_va)
    forward_rows.append({
        "step": "S0_Baseline_43fitur",
        "kegiatan": "Baseline seluruh 43 fitur standar (sama seperti PDF audit)",
        "added_feature": "-",
        "decision": "BASELINE",
        **base_res,
    })
    print(f"Baseline 43 fitur: Acc={base_res['accuracy']:.4f}, F1={base_res['f1']:.4f}, AUC={base_res['roc_auc']:.4f}, AP={base_res['average_precision']:.4f}", flush=True)

    # Top-4 Inti
    active_cols = list(TOP4_FEATURES)
    cur_res = eval_lightgbm_oof(tr_df[active_cols], y_tr, grp_tr, va_df[active_cols], y_va)
    forward_rows.append({
        "step": "S1_Top4_Inti",
        "kegiatan": "Gabungan Top-4 fitur F1 tertinggi di PDF (number_inpatient, discharge_disposition_id, diag_3, diag_2)",
        "added_feature": "+".join(TOP4_FEATURES),
        "decision": "INTI",
        **cur_res,
    })
    best_auc = cur_res["roc_auc"]
    best_f1 = cur_res["f1"]
    print(f"Top-4 Inti:        Acc={cur_res['accuracy']:.4f}, F1={cur_res['f1']:.4f}, AUC={cur_res['roc_auc']:.4f}, AP={cur_res['average_precision']:.4f}", flush=True)

    # Penambahan bertahap 1 per 1 dari CANDIDATE_QUEUE
    kept_features = list(TOP4_FEATURES)
    dropped_features = []
    for idx, feat in enumerate(CANDIDATE_QUEUE, start=2):
        trial_cols = kept_features + [feat]
        res = eval_lightgbm_oof(tr_df[trial_cols], y_tr, grp_tr, va_df[trial_cols], y_va)
        delta_auc = res["roc_auc"] - best_auc
        delta_f1 = res["f1"] - best_f1
        # Pertahankan jika ROC-AUC naik (>= +0.0005) atau F1 naik signifikan (>= +0.0010 tanpa menjatuhkan AUC > 0.001)
        if delta_auc >= 0.0005 or (delta_f1 >= 0.0010 and delta_auc >= -0.0010):
            decision = "DIPERTAHANKAN"
            kept_features.append(feat)
            best_auc = max(best_auc, res["roc_auc"])
            best_f1 = max(best_f1, res["f1"])
        else:
            decision = "DIHAPUS (PRUNED)"
            dropped_features.append(feat)
        forward_rows.append({
            "step": f"S{idx:02d}_Add_{feat}",
            "kegiatan": f"Tambah fitur '{feat}' ke subset aktif ({len(kept_features) if decision == 'DIPERTAHANKAN' else len(trial_cols)} fitur)",
            "added_feature": feat,
            "decision": decision,
            **res,
        })
        print(f"  +{feat:22s} -> Acc={res['accuracy']:.4f}, F1={res['f1']:.4f} ({delta_f1:+.4f}), AUC={res['roc_auc']:.4f} ({delta_auc:+.4f}) [{decision}]", flush=True)

    forward_df = pd.DataFrame(forward_rows)
    forward_df.to_csv(OUTPUT_DIR / "tahap2_forward_selection_lgbm.csv", index=False)
    print(f"\nFitur terpilih Tahap 2 ({len(kept_features)} fitur): {kept_features}", flush=True)
    print(f"Fitur dihapus Tahap 2 ({len(dropped_features)} fitur): {dropped_features}", flush=True)

    print("\n=== TAHAP 3: Feature Engineering Klinis (Ablation & Kombinasi di LightGBM) ===", flush=True)
    fe_tr = build_engineered_feature_groups(tr_df)
    fe_va = build_engineered_feature_groups(va_df)

    fe_rows = []
    # Baseline Tahap 3 = subset terbaik Tahap 2
    t2_res = eval_lightgbm_oof(tr_df[kept_features], y_tr, grp_tr, va_df[kept_features], y_va)
    fe_rows.append({
        "experiment": "FE0_Best_Forward_Selected",
        "kegiatan": f"Subset fitur terbaik hasil Tahap 2 ({len(kept_features)} fitur asli)",
        "fe_group": "-",
        **t2_res,
    })
    print(f"FE0 (Best Tahap 2): Acc={t2_res['accuracy']:.4f}, F1={t2_res['f1']:.4f}, AUC={t2_res['roc_auc']:.4f}, AP={t2_res['average_precision']:.4f}", flush=True)

    helpful_groups = []
    for gname in fe_tr:
        tr_aug = pd.concat([tr_df[kept_features], fe_tr[gname]], axis=1)
        va_aug = pd.concat([va_df[kept_features], fe_va[gname]], axis=1)
        res = eval_lightgbm_oof(tr_aug, y_tr, grp_tr, va_aug, y_va)
        d_auc = res["roc_auc"] - t2_res["roc_auc"]
        d_f1 = res["f1"] - t2_res["f1"]
        if d_auc > 0.0002 or d_f1 > 0.001:
            helpful_groups.append(gname)
        fe_rows.append({
            "experiment": f"FE_Single_{gname}",
            "kegiatan": f"Tambah grup fitur baru {gname} ({list(fe_tr[gname].columns)})",
            "fe_group": gname,
            **res,
        })
        print(f"  +{gname:34s} -> Acc={res['accuracy']:.4f}, F1={res['f1']:.4f} ({d_f1:+.4f}), AUC={res['roc_auc']:.4f} ({d_auc:+.4f}), AP={res['average_precision']:.4f}", flush=True)

    # Gabungan semua grup FE yang membantu
    if helpful_groups:
        tr_help = pd.concat([tr_df[kept_features], *(fe_tr[g] for g in helpful_groups)], axis=1)
        va_help = pd.concat([va_df[kept_features], *(fe_va[g] for g in helpful_groups)], axis=1)
        res_help = eval_lightgbm_oof(tr_help, y_tr, grp_tr, va_help, y_va)
        fe_rows.append({
            "experiment": "FE_Combined_Helpful",
            "kegiatan": f"Gabungan fitur Tahap 2 + grup FE yang menaikkan skor ({', '.join(helpful_groups)})",
            "fe_group": "+".join(helpful_groups),
            **res_help,
        })
        print(f"  Combined Helpful FE -> Acc={res_help['accuracy']:.4f}, F1={res_help['f1']:.4f}, AUC={res_help['roc_auc']:.4f}, AP={res_help['average_precision']:.4f}", flush=True)

    # Gabungan seluruh 5 grup FE di atas fitur Tahap 2
    all_fe_names = list(fe_tr.keys())
    tr_all_fe = pd.concat([tr_df[kept_features], *(fe_tr[g] for g in all_fe_names)], axis=1)
    va_all_fe = pd.concat([va_df[kept_features], *(fe_va[g] for g in all_fe_names)], axis=1)
    res_all_fe = eval_lightgbm_oof(tr_all_fe, y_tr, grp_tr, va_all_fe, y_va)
    fe_rows.append({
        "experiment": "FE_Combined_All5",
        "kegiatan": "Gabungan fitur Tahap 2 + seluruh 5 grup fitur klinis baru",
        "fe_group": "ALL_5_GROUPS",
        **res_all_fe,
    })
    print(f"  Combined All 5 FE   -> Acc={res_all_fe['accuracy']:.4f}, F1={res_all_fe['f1']:.4f}, AUC={res_all_fe['roc_auc']:.4f}, AP={res_all_fe['average_precision']:.4f}", flush=True)

    fe_df = pd.DataFrame(fe_rows)
    fe_df.to_csv(OUTPUT_DIR / "tahap3_feature_engineering_lgbm.csv", index=False)

    # Tentukan konfigurasi FE terbaik (antara helpful_groups vs all_fe_names)
    best_fe_groups = helpful_groups if (helpful_groups and res_help["roc_auc"] >= res_all_fe["roc_auc"]) else all_fe_names
    tr_best_fe = pd.concat([tr_df[kept_features], *(fe_tr[g] for g in best_fe_groups)], axis=1)
    va_best_fe = pd.concat([va_df[kept_features], *(fe_va[g] for g in best_fe_groups)], axis=1)

    print("\n=== TAHAP 4: Perbandingan Lintas Model (LightGBM, CatBoost, NGBoost, Logistic Regression; Tanpa TabPFN) ===", flush=True)
    # 5 konfigurasi milestone
    configs = [
        ("C1_Baseline_43fitur", "Seluruh 43 fitur standar (baseline proyek)", tr_df[standard_cols], va_df[standard_cols]),
        ("C2_Top4_PDF", "Gabungan Top-4 fitur tertinggi di PDF", tr_df[TOP4_FEATURES], va_df[TOP4_FEATURES]),
        ("C3_Top8_PDF", "Gabungan Top-8 fitur tertinggi di PDF", tr_df[TOP4_FEATURES + CANDIDATE_QUEUE[:4]], va_df[TOP4_FEATURES + CANDIDATE_QUEUE[:4]]),
        ("C4_Forward_Selected", f"Hasil seleksi bertahap & pruning ({len(kept_features)} fitur)", tr_df[kept_features], va_df[kept_features]),
        ("C5_Selected_Plus_FE", f"Hasil seleksi ({len(kept_features)} fitur) + FE klinis terbaik ({', '.join(best_fe_groups)})", tr_best_fe, va_best_fe),
    ]

    multi_rows = []
    for cname, desc, xtr, xva in configs:
        print(f"\n--- Konfigurasi: {cname} ({xtr.shape[1]} fitur) ---", flush=True)

        # LightGBM
        r_lgb = eval_lightgbm_oof(xtr, y_tr, grp_tr, xva, y_va)
        multi_rows.append({"model": "LightGBM", "config": cname, "kegiatan": desc, **r_lgb})
        print(f"  LightGBM  : Acc={r_lgb['accuracy']:.4f}, F1={r_lgb['f1']:.4f}, Prec={r_lgb['precision']:.4f}, Rec={r_lgb['recall']:.4f}, AUC={r_lgb['roc_auc']:.4f}, AP={r_lgb['average_precision']:.4f} ({r_lgb['seconds']}s)", flush=True)

        # CatBoost
        r_cb = eval_catboost_oof(xtr, y_tr, grp_tr, xva, y_va)
        multi_rows.append({"model": "CatBoost", "config": cname, "kegiatan": desc, **r_cb})
        print(f"  CatBoost  : Acc={r_cb['accuracy']:.4f}, F1={r_cb['f1']:.4f}, Prec={r_cb['precision']:.4f}, Rec={r_cb['recall']:.4f}, AUC={r_cb['roc_auc']:.4f}, AP={r_cb['average_precision']:.4f} ({r_cb['seconds']}s)", flush=True)

        # Logistic Regression
        r_lr = eval_logreg_oof(xtr, y_tr, grp_tr, xva, y_va)
        multi_rows.append({"model": "LogisticRegression", "config": cname, "kegiatan": desc, **r_lr})
        print(f"  LogReg    : Acc={r_lr['accuracy']:.4f}, F1={r_lr['f1']:.4f}, Prec={r_lr['precision']:.4f}, Rec={r_lr['recall']:.4f}, AUC={r_lr['roc_auc']:.4f}, AP={r_lr['average_precision']:.4f} ({r_lr['seconds']}s)", flush=True)

        # NGBoost (baseline pakai SVD32 seperti pipeline awal, konfigurasi ringkas pakai direct tanpa SVD)
        use_svd = (cname == "C1_Baseline_43fitur")
        r_ngb = eval_ngboost_inner(xtr, y_tr, grp_tr, xva, y_va, use_svd=use_svd)
        ngb_label = "NGBoost (SVD32)" if use_svd else "NGBoost (Direct)"
        multi_rows.append({"model": ngb_label, "config": cname, "kegiatan": desc, **r_ngb})
        print(f"  {ngb_label:16s}: Acc={r_ngb['accuracy']:.4f}, F1={r_ngb['f1']:.4f}, Prec={r_ngb['precision']:.4f}, Rec={r_ngb['recall']:.4f}, AUC={r_ngb['roc_auc']:.4f}, AP={r_ngb['average_precision']:.4f} ({r_ngb['seconds']}s)", flush=True)

    multi_df = pd.DataFrame(multi_rows)
    multi_df.to_csv(OUTPUT_DIR / "tahap4_lintas_model.csv", index=False)

    summary = {
        "seed": SEED,
        "train_rows": int(len(y_tr)),
        "validation_rows": int(len(y_va)),
        "validation_positives": int(y_va.sum()),
        "kept_features_stage2": kept_features,
        "dropped_features_stage2": dropped_features,
        "helpful_fe_groups": helpful_groups,
        "best_fe_groups": best_fe_groups,
    }
    write_json(OUTPUT_DIR / "summary.json", summary)
    print("\nSelesai! Semua hasil disimpan ke:", OUTPUT_DIR, flush=True)


if __name__ == "__main__":
    main()
