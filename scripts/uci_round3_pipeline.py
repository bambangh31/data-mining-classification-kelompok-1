"""Putaran 3: Leak-Free Clinical Readmission Pipeline (UCI Diabetes 130-US Hospitals).

Fitur utama:
1. Nol kebocoran data:
   - Semua imputer, OneHotEncoder, Out-of-Fold Group Target Encoder, Feature Selector,
     Optuna tuning, Stacking Meta-Learner, Calibrator, dan Threshold dipilih STRICTLY
     di dalam StratifiedGroupKFold berbasis patient_nbr pada set dev (train+val = 85.136).
   - Fitur longitudinal kausal hanya melihat encounter_id lebih kecil milik patient_nbr
     yang sama (tanpa kolom readmitted dan nol irisan pasien antar-split/antar-fold).
   - Set uji (14.978 kunjungan) tidak pernah diakses saat --stage cv; hanya dievaluasi
     satu kali pada --stage test dengan seluruh parameter & ambang terkunci dari CV.
2. Perbaikan berurutan (ablation) dibanding Baseline Putaran 2:
   - FE3: pengelompokan farmakologi 23 obat, perubahan dosis, jumlah obat & kelas aktif,
     komorbiditas ICD-9 spesifik, interaksi diagnosis x lama rawat, LACE-proxy,
     frekuensi & akselerasi kunjungan kausal per pasien.
   - Feature Selection berbasis gain importance (+ audit permutation importance inner-fold)
     untuk memangkas noise dari ~1.222 kolom one-hot.
   - Hyperparameter Tuning dengan Optuna (TPE) untuk LightGBM & CatBoost berbasis pasien.
   - Stacking Meta-Learner (LogisticRegression pada log-odds) menggabungkan 5 base learner beragam.
   - Kalibrasi Probabilitas (Platt Scaling & Isotonic Regression) + audit Brier/LogLoss/ECE.
   - Pemilihan Ambang Klinis: Max F1, Max F2, Recall >= 0.60/0.70, Top-10%/15%/20% triage.

Cara menjalankan:
    python scripts/uci_round3_pipeline.py --stage cv
    python scripts/uci_round3_pipeline.py --stage test
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import scipy.sparse as sp
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "diabetes"
OUT_DIR = ROOT / "results" / "round3"
SEED = 42

RAW_NUMERIC = [
    "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
]

ALL_23_MEDS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]

# Pengelompokan 23 kolom obat ke kelas farmakologi klinis
DRUG_CLASSES = {
    "biguanide": ["metformin", "glyburide-metformin", "glipizide-metformin",
                  "metformin-rosiglitazone", "metformin-pioglitazone"],
    "sulfonylurea": ["chlorpropamide", "glimepiride", "acetohexamide", "glipizide",
                     "glyburide", "tolbutamide", "tolazamide",
                     "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone"],
    "tzd": ["pioglitazone", "rosiglitazone", "troglitazone",
            "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"],
    "meglitinide": ["repaglinide", "nateglinide"],
    "agi": ["acarbose", "miglitol"],
    "combo_oral": ["glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
                   "metformin-rosiglitazone", "metformin-pioglitazone"],
    "insulin": ["insulin"],
}

RAW_CAT_OHE = [
    "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "payer_code", "medical_specialty",
    "diag_1", "diag_2", "diag_3", "max_glu_serum", "A1Cresult",
    "change", "diabetesMed",
] + [m for m in ALL_23_MEDS if m not in ("examide", "citoglipton")]

FE2_TE_COLS = [
    "discharge_disposition_id", "admission_source_id", "admission_type_id",
    "medical_specialty", "payer_code", "diag_1", "diag_2", "diag_3",
    "diag_1_grp", "diag_2_grp", "diag_3_grp",
    "int_dc_diag1", "int_dc_inp", "int_diag1_age", "int_spec_diag1", "int_src_type",
]

FE3_EXTRA_TE_COLS = [
    "int_diag1_los", "int_dc_los", "int_dc_diag1_inp", "int_diag1_medclass",
]

CATBOOST_NATIVE_CATS = [
    "race", "gender", "age", "discharge_disposition_id", "admission_source_id",
    "admission_type_id", "medical_specialty", "payer_code",
    "diag_1_grp", "diag_2_grp", "diag_3_grp", "los_bin",
]


def icd9_group(val: object) -> str:
    if pd.isna(val):
        return "missing"
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return "missing"
    if s.startswith(("V", "E")):
        return "external_supp"
    try:
        v = float(s)
    except ValueError:
        return "other"
    if 250 <= v < 251:
        return "diabetes"
    if (390 <= v <= 459) or v == 785:
        return "circulatory"
    if (460 <= v <= 519) or v == 786:
        return "respiratory"
    if (520 <= v <= 579) or v == 787:
        return "digestive"
    if (580 <= v <= 629) or v == 788:
        return "genitourinary"
    if 140 <= v <= 239:
        return "neoplasms"
    if 710 <= v <= 739:
        return "musculoskeletal"
    if 800 <= v <= 999:
        return "injury"
    if 1 <= v <= 139:
        return "infectious"
    if 290 <= v <= 319:
        return "mental"
    if 240 <= v <= 279:
        return "endocrine_other"
    return "other"


def _icd9_float_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


def load_cleaned_splits(data_dir: Path = DATA_DIR):
    """Muat data cleaned dan partisi resmi train/val/test dengan audit nol irisan pasien."""
    cleaned = pd.read_csv(
        data_dir / "cleaned.csv",
        dtype=str,
        keep_default_na=False,
        na_values=[""],
    )
    cleaned["encounter_id"] = cleaned["encounter_id"].astype(np.int64)
    cleaned["patient_nbr"] = cleaned["patient_nbr"].astype(np.int64)
    for col in RAW_NUMERIC:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype(np.float64)
    cleaned["y"] = (cleaned["readmitted"] == "<30").astype(np.int8)

    tr_ids = pd.read_csv(data_dir / "ids_train.csv")["encounter_id"].astype(np.int64).to_numpy()
    va_ids = pd.read_csv(data_dir / "ids_validation.csv")["encounter_id"].astype(np.int64).to_numpy()
    te_ids = pd.read_csv(data_dir / "ids_test.csv")["encounter_id"].astype(np.int64).to_numpy()

    idx_df = cleaned.set_index("encounter_id", verify_integrity=True)
    dev_ids = np.concatenate([tr_ids, va_ids])
    dev_df = idx_df.loc[dev_ids].reset_index()
    test_df = idx_df.loc[te_ids].reset_index()

    p_tr = set(idx_df.loc[tr_ids, "patient_nbr"])
    p_va = set(idx_df.loc[va_ids, "patient_nbr"])
    p_te = set(test_df["patient_nbr"])
    assert len(p_tr & p_va) == 0, "Pasien bocor train/val!"
    assert len(p_tr & p_te) == 0 and len(p_va & p_te) == 0, "Pasien bocor ke test!"

    return dev_df, test_df, tr_ids, va_ids, te_ids


class ClinicalFeatureBuilder(BaseEstimator, TransformerMixin):
    """Membangun fitur klinis FE2 (Putaran 2) atau FE3 (Putaran 3).

    Aman dari kebocoran data:
    - Seluruh transformasi baris-per-baris deterministik.
    - Fitur longitudinal beroperasi STRICTLY per patient_nbr dan hanya melihat
      encounter_id yang lebih kecil (masa lalu), tanpa kolom target readmitted.
      Karena patient_nbr terpisah total antar-fold & antar-split, transformasi ini
      tidak pernah mencampur informasi lintas pasien atau lintas fold.
    """

    def __init__(self, feature_set: str = "fe3"):
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.reset_index(drop=True)
        fe = pd.DataFrame(index=df.index)

        # Simpan metadata ID untuk grouping & alignment (tidak dipakai sebagai fitur model)
        fe["encounter_id"] = df["encounter_id"].to_numpy()
        fe["patient_nbr"] = df["patient_nbr"].to_numpy()

        # --- 1. Fitur dasar & Putaran 2 (FE2) ---
        for col in RAW_NUMERIC:
            fe[col] = df[col].astype(np.float64)

        age_map = {f"[{i}-{i+10})": float(i + 5) for i in range(0, 100, 10)}
        fe["age_num"] = df["age"].map(age_map).fillna(65.0)
        fe["total_visits"] = fe["number_inpatient"] + fe["number_emergency"] + fe["number_outpatient"]
        fe["inpatient_ratio"] = fe["number_inpatient"] / (fe["total_visits"] + 1.0)
        fe["er_ratio"] = fe["number_emergency"] / (fe["total_visits"] + 1.0)
        fe["has_prior_inpatient"] = (fe["number_inpatient"] > 0).astype(np.float64)
        fe["has_prior_er"] = (fe["number_emergency"] > 0).astype(np.float64)
        fe["meds_per_day"] = fe["num_medications"] / (fe["time_in_hospital"] + 0.5)
        fe["labs_per_day"] = fe["num_lab_procedures"] / (fe["time_in_hospital"] + 0.5)
        fe["procs_per_diag"] = fe["num_procedures"] / (fe["number_diagnoses"] + 1.0)
        fe["log_inpatient"] = np.log1p(fe["number_inpatient"])
        fe["log_total_visits"] = np.log1p(fe["total_visits"])
        fe["severity_proxy"] = fe["time_in_hospital"] * fe["number_diagnoses"] + fe["num_medications"]

        med_df = df[ALL_23_MEDS].fillna("No")
        fe["n_meds_active"] = (med_df != "No").sum(axis=1).astype(np.float64)
        fe["n_meds_up"] = (med_df == "Up").sum(axis=1).astype(np.float64)
        fe["n_meds_down"] = (med_df == "Down").sum(axis=1).astype(np.float64)
        fe["n_meds_changed"] = fe["n_meds_up"] + fe["n_meds_down"]
        fe["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(np.float64)
        fe["insulin_active"] = (df["insulin"].fillna("No") != "No").astype(np.float64)
        fe["med_change_flag"] = (df["change"] == "Ch").astype(np.float64)
        fe["diabetes_med_flag"] = (df["diabetesMed"] == "Yes").astype(np.float64)

        fe["a1c_measured"] = (df["A1Cresult"].notna() & (df["A1Cresult"] != "None")).astype(np.float64)
        fe["a1c_high"] = df["A1Cresult"].isin([">7", ">8"]).astype(np.float64)
        fe["a1c_very_high"] = (df["A1Cresult"] == ">8").astype(np.float64)
        fe["glu_measured"] = (df["max_glu_serum"].notna() & (df["max_glu_serum"] != "None")).astype(np.float64)
        fe["glu_high"] = df["max_glu_serum"].isin([">200", ">300"]).astype(np.float64)
        fe["a1c_high_no_change"] = fe["a1c_high"] * (1.0 - fe["med_change_flag"])

        for k in (1, 2, 3):
            fe[f"diag_{k}_grp"] = df[f"diag_{k}"].map(icd9_group)

        fe["any_circulatory"] = (
            (fe["diag_1_grp"] == "circulatory")
            | (fe["diag_2_grp"] == "circulatory")
            | (fe["diag_3_grp"] == "circulatory")
        ).astype(np.float64)
        fe["any_respiratory"] = (
            (fe["diag_1_grp"] == "respiratory")
            | (fe["diag_2_grp"] == "respiratory")
            | (fe["diag_3_grp"] == "respiratory")
        ).astype(np.float64)
        fe["any_genitourinary"] = (
            (fe["diag_1_grp"] == "genitourinary")
            | (fe["diag_2_grp"] == "genitourinary")
            | (fe["diag_3_grp"] == "genitourinary")
        ).astype(np.float64)
        fe["any_neoplasm"] = (
            (fe["diag_1_grp"] == "neoplasms")
            | (fe["diag_2_grp"] == "neoplasms")
            | (fe["diag_3_grp"] == "neoplasms")
        ).astype(np.float64)
        fe["n_diabetes_diags"] = (
            (fe["diag_1_grp"] == "diabetes").astype(int)
            + (fe["diag_2_grp"] == "diabetes").astype(int)
            + (fe["diag_3_grp"] == "diabetes").astype(int)
        ).astype(np.float64)

        dc_str = df["discharge_disposition_id"].fillna("MISSING").astype(str)
        fe["dc_home"] = (dc_str == "1").astype(np.float64)
        fe["dc_snf_rehab"] = dc_str.isin(["3", "4", "5", "22", "23", "24"]).astype(np.float64)
        fe["dc_home_health"] = (dc_str == "6").astype(np.float64)
        fe["inp_x_dc_nonhome"] = fe["number_inpatient"] * (1.0 - fe["dc_home"])

        # Fitur longitudinal kausal dasar (Putaran 2)
        df_ord = df[["encounter_id", "patient_nbr", "time_in_hospital", "number_inpatient",
                     "number_emergency", "number_outpatient", "num_medications",
                     "num_lab_procedures"]].copy()
        df_ord["diag_1_grp"] = fe["diag_1_grp"].to_numpy()
        df_ord["dc_nonhome"] = (1.0 - fe["dc_home"]).to_numpy()
        df_ord["n_meds_active"] = fe["n_meds_active"].to_numpy()
        df_ord["n_meds_changed"] = fe["n_meds_changed"].to_numpy()
        df_ord["insulin_active"] = fe["insulin_active"].to_numpy()
        df_ord = df_ord.sort_values(["patient_nbr", "encounter_id"])

        gp = df_ord.groupby("patient_nbr", sort=False)
        hist = pd.DataFrame(index=df_ord.index)
        hist["prior_enc_count"] = gp.cumcount().astype(np.float64)
        enc_gap = df_ord["encounter_id"] - gp["encounter_id"].shift(1)
        enc_gap_prev2 = gp["encounter_id"].shift(1) - gp["encounter_id"].shift(2)
        hist["log_enc_id_gap"] = np.log1p(enc_gap.clip(lower=0))
        hist["log_enc_id_gap_prev2"] = np.log1p(enc_gap_prev2.clip(lower=0))
        hist["enc_id_gap_ratio"] = enc_gap / (enc_gap_prev2 + 1.0)
        hist["prev_los"] = gp["time_in_hospital"].shift(1)
        hist["prev_inpatient"] = gp["number_inpatient"].shift(1)
        hist["prev_emergency"] = gp["number_emergency"].shift(1)
        hist["prev_meds"] = gp["num_medications"].shift(1)
        hist["prev_labs"] = gp["num_lab_procedures"].shift(1)
        hist["prev_dc_nonhome"] = gp["dc_nonhome"].shift(1)
        hist["same_diag1_as_prev"] = (df_ord["diag_1_grp"] == gp["diag_1_grp"].shift(1)).astype(np.float64)
        hist["cum_los_prior"] = (gp["time_in_hospital"].cumsum() - df_ord["time_in_hospital"]).astype(np.float64)
        hist["mean_los_prior"] = hist["cum_los_prior"] / np.maximum(hist["prior_enc_count"], 1.0)
        hist["cum_inp_prior"] = (gp["number_inpatient"].cumsum() - df_ord["number_inpatient"]).astype(np.float64)
        hist["cum_er_prior"] = (gp["number_emergency"].cumsum() - df_ord["number_emergency"]).astype(np.float64)
        hist["cum_meds_prior"] = (gp["num_medications"].cumsum() - df_ord["num_medications"]).astype(np.float64)
        hist["delta_los"] = df_ord["time_in_hospital"] - hist["prev_los"]
        hist["delta_meds"] = df_ord["num_medications"] - hist["prev_meds"]
        hist["delta_inp"] = df_ord["number_inpatient"] - hist["prev_inpatient"]
        hist["total_inp_incl_hist"] = df_ord["number_inpatient"] + hist["prior_enc_count"]

        # --- 2. Fitur Tambahan Putaran 3 (FE3) ---
        if self.feature_set == "fe3":
            # 2a. Pengelompokan farmakologi 23 kolom obat + perubahan dosis
            for cls_name, cols in DRUG_CLASSES.items():
                fe[f"med_cls_{cls_name}_active"] = (med_df[cols] != "No").any(axis=1).astype(np.float64)
                fe[f"med_cls_{cls_name}_changed"] = med_df[cols].isin(["Up", "Down"]).any(axis=1).astype(np.float64)

            oral_classes = ["biguanide", "sulfonylurea", "tzd", "meglitinide", "agi"]
            fe["n_oral_classes_active"] = sum(fe[f"med_cls_{c}_active"] for c in oral_classes)
            fe["n_drug_classes_active"] = fe["n_oral_classes_active"] + fe["med_cls_insulin_active"]
            fe["oral_only_flag"] = ((fe["n_oral_classes_active"] > 0) & (fe["med_cls_insulin_active"] == 0)).astype(np.float64)
            fe["insulin_only_flag"] = ((fe["n_oral_classes_active"] == 0) & (fe["med_cls_insulin_active"] == 1)).astype(np.float64)
            fe["dual_insulin_oral_flag"] = ((fe["n_oral_classes_active"] > 0) & (fe["med_cls_insulin_active"] == 1)).astype(np.float64)
            fe["no_diab_med_flag"] = (fe["n_drug_classes_active"] == 0).astype(np.float64)

            fe["insulin_up"] = (df["insulin"] == "Up").astype(np.float64)
            fe["insulin_down"] = (df["insulin"] == "Down").astype(np.float64)
            fe["med_up_ratio"] = fe["n_meds_up"] / (fe["n_meds_active"] + 1.0)
            fe["med_down_ratio"] = fe["n_meds_down"] / (fe["n_meds_active"] + 1.0)
            fe["med_change_ratio"] = fe["n_meds_changed"] / (fe["n_meds_active"] + 1.0)
            fe["med_net_direction"] = fe["n_meds_up"] - fe["n_meds_down"]
            fe["polypharmacy_per_diag"] = fe["num_medications"] / (fe["number_diagnoses"] + 1.0)

            # Trajektori obat kausal antar-kunjungan pasien yang sama (vectorized O(N))
            prev_n_meds = gp["n_meds_active"].shift(1)
            prev_ins = gp["insulin_active"].shift(1)
            hist["delta_n_meds_active"] = df_ord["n_meds_active"] - prev_n_meds
            hist["insulin_started_now"] = ((df_ord["insulin_active"] == 1) & (prev_ins == 0)).astype(np.float64)
            hist["insulin_stopped_now"] = ((df_ord["insulin_active"] == 0) & (prev_ins == 1)).astype(np.float64)
            hist["cum_med_changes_prior"] = (gp["n_meds_changed"].cumsum() - df_ord["n_meds_changed"]).astype(np.float64)

            # 2b. Komorbiditas spesifik ICD-9 (proxy Charlson/Elixhauser) & interaksi diagnosis x lama rawat
            d1 = _icd9_float_array(df["diag_1"])
            d2 = _icd9_float_array(df["diag_2"])
            d3 = _icd9_float_array(df["diag_3"])
            d_all = np.vstack([d1, d2, d3])

            def _has_range(lo: float, hi: float) -> np.ndarray:
                return np.any((d_all >= lo) & (d_all <= hi), axis=0).astype(np.float64)

            def _has_int_codes(codes: tuple[int, ...]) -> np.ndarray:
                fl = np.floor(np.nan_to_num(d_all, nan=-1.0))
                return np.any(np.isin(fl, codes), axis=0).astype(np.float64)

            fe["comorb_hf"] = _has_int_codes((428,))
            fe["comorb_ckd"] = np.maximum(
                _has_int_codes((585, 586, 403, 404)),
                _has_range(250.4, 250.49),
            )
            fe["comorb_copd"] = _has_int_codes((491, 492, 493, 496))
            fe["comorb_ihd"] = _has_int_codes((410, 411, 412, 413, 414))
            fe["comorb_dka_hhs"] = _has_range(250.1, 250.39)
            fe["comorb_diab_comp"] = _has_range(250.4, 250.99)
            fe["comorb_sepsis_pna"] = np.maximum(
                _has_int_codes((38, 480, 481, 482, 483, 484, 485, 486)),
                _has_range(995.9, 995.99),
            )
            fe["comorb_psych"] = _has_range(290.0, 319.99)
            fe["comorb_malig"] = _has_range(140.0, 209.99)
            fe["comorb_anemia"] = _has_range(280.0, 285.99)

            comorb_cols = [
                "comorb_hf", "comorb_ckd", "comorb_copd", "comorb_ihd", "comorb_dka_hhs",
                "comorb_diab_comp", "comorb_sepsis_pna", "comorb_psych", "comorb_malig", "comorb_anemia",
            ]
            fe["comorb_count"] = fe[comorb_cols].sum(axis=1)
            d1g, d2g, d3g = fe["diag_1_grp"], fe["diag_2_grp"], fe["diag_3_grp"]
            fe["n_unique_diag_groups"] = (
                1 + (d2g != d1g).astype(int) + ((d3g != d1g) & (d3g != d2g)).astype(int)
            ).astype(np.float64)

            # Interaksi diagnosis x lama rawat
            los = fe["time_in_hospital"]
            fe["los_x_comorb"] = los * (fe["comorb_count"] + 1.0)
            fe["los_x_hf"] = los * fe["comorb_hf"]
            fe["los_x_ckd"] = los * fe["comorb_ckd"]
            fe["los_x_circulatory"] = los * fe["any_circulatory"]
            fe["diag1_circ_x_los"] = (fe["diag_1_grp"] == "circulatory").astype(np.float64) * los
            fe["diag1_diab_x_los"] = (fe["diag_1_grp"] == "diabetes").astype(np.float64) * los
            fe["diag1_resp_x_los"] = (fe["diag_1_grp"] == "respiratory").astype(np.float64) * los

            # LACE-proxy clinical score (van Walraven et al., 2010)
            l_pts = np.select(
                [los <= 1, los == 2, los == 3, los <= 6, los <= 13],
                [1.0, 2.0, 3.0, 4.0, 5.0],
                default=7.0,
            )
            a_pts = df["admission_type_id"].isin(["1", "2"]).astype(np.float64).to_numpy() * 3.0
            c_pts = np.clip(fe["comorb_count"].to_numpy() + (fe["number_diagnoses"].to_numpy() >= 7), 0.0, 5.0)
            e_pts = np.clip(fe["number_emergency"].to_numpy(), 0.0, 4.0)
            fe["lace_proxy"] = l_pts + a_pts + c_pts + e_pts

            # 2c. Frekuensi & akselerasi kunjungan per pasien (strictly causal)
            first_enc = gp["encounter_id"].transform("first")
            prior_span = (df_ord["encounter_id"] - first_enc).clip(lower=0)
            hist["prior_enc_span_log"] = np.log1p(prior_span)
            hist["visit_freq_proxy"] = np.where(
                hist["prior_enc_count"] > 0,
                (hist["prior_enc_count"] + 1.0) / (hist["prior_enc_span_log"] + 1.0),
                0.0,
            )
            hist["rapid_prior_return"] = ((hist["log_enc_id_gap"] > 0) & (hist["log_enc_id_gap"] < 15.5)).astype(np.float64)
            hist["cum_outp_prior"] = (gp["number_outpatient"].cumsum() - df_ord["number_outpatient"]).astype(np.float64)
            hist["prior_total_util_cum"] = hist["cum_inp_prior"] + hist["cum_er_prior"] + hist["cum_outp_prior"]
            hist["mean_inp_prior"] = hist["cum_inp_prior"] / np.maximum(hist["prior_enc_count"], 1.0)
            hist["mean_er_prior"] = hist["cum_er_prior"] / np.maximum(hist["prior_enc_count"], 1.0)
            hist["inp_accel"] = df_ord["number_inpatient"] - hist["mean_inp_prior"]
            hist["er_accel"] = df_ord["number_emergency"] - hist["mean_er_prior"]
            df_ord["_cummax_los"] = gp["time_in_hospital"].cummax()
            hist["max_los_prior"] = df_ord.groupby("patient_nbr", sort=False)["_cummax_los"].shift(1).fillna(0.0).astype(np.float64)
            hist["is_longest_stay_yet"] = (df_ord["time_in_hospital"] > hist["max_los_prior"]).astype(np.float64)
            fe["high_utilizer_flag"] = ((fe["number_inpatient"] >= 2) | (fe["total_visits"] >= 4)).astype(np.float64)

        fe = pd.concat([fe, hist.loc[df.index]], axis=1)

        # Kolom kategorikal mentah & interaksi
        for col in RAW_CAT_OHE:
            fe[col] = df[col].fillna("__MISSING__").astype(str)

        fe["los_bin"] = pd.cut(
            fe["time_in_hospital"], bins=[0, 2, 4, 7, 15], labels=["1-2", "3-4", "5-7", "8-14"]
        ).astype(str)
        fe["int_dc_diag1"] = fe["discharge_disposition_id"] + "_" + fe["diag_1_grp"]
        fe["int_dc_inp"] = fe["discharge_disposition_id"] + "_" + fe["has_prior_inpatient"].astype(int).astype(str)
        fe["int_diag1_age"] = fe["diag_1_grp"] + "_" + fe["age"]
        fe["int_spec_diag1"] = fe["medical_specialty"] + "_" + fe["diag_1_grp"]
        fe["int_src_type"] = fe["admission_source_id"] + "_" + fe["admission_type_id"]

        if self.feature_set == "fe3":
            fe["int_diag1_los"] = fe["diag_1_grp"] + "_" + fe["los_bin"]
            fe["int_dc_los"] = fe["discharge_disposition_id"] + "_" + fe["los_bin"]
            fe["int_dc_diag1_inp"] = (
                fe["discharge_disposition_id"] + "_" + fe["diag_1_grp"] + "_"
                + fe["has_prior_inpatient"].astype(int).astype(str)
            )
            med_regime = np.where(
                fe["dual_insulin_oral_flag"] == 1, "dual",
                np.where(fe["insulin_only_flag"] == 1, "ins_only",
                         np.where(fe["oral_only_flag"] == 1, "oral_only", "none")),
            )
            fe["int_diag1_medclass"] = fe["diag_1_grp"] + "_" + pd.Series(med_regime, index=fe.index)

        return fe


class GroupOOFTargetEncoder(BaseEstimator, TransformerMixin):
    """Smoothed Out-of-Fold Target Encoder berbasis StratifiedGroupKFold(patient_nbr).

    - Saat fit_transform(X_train, y_train): menghitung encoding OOF (5-fold pasien internal)
      sehingga baris train tidak pernah melihat target dirinya sendiri maupun pasien yang sama.
    - Saat transform(X_val/test): memakai statistik smoothed yang di-fit pada seluruh X_train.
    """

    def __init__(self, cols: list[str], group_col: str = "patient_nbr",
                 smooth: float = 30.0, n_splits: int = 5, random_state: int = SEED):
        self.cols = cols
        self.group_col = group_col
        self.smooth = smooth
        self.n_splits = n_splits
        self.random_state = random_state

    def _encode_col(self, s_fit: pd.Series, y_fit: np.ndarray, s_apply: pd.Series, gm: float) -> np.ndarray:
        stats = pd.DataFrame({"k": s_fit.to_numpy(), "y": y_fit}).groupby("k", sort=False)["y"].agg(["count", "mean"])
        enc = (stats["count"] * stats["mean"] + self.smooth * gm) / (stats["count"] + self.smooth)
        return s_apply.map(enc).fillna(gm).to_numpy(dtype=np.float64)

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        y = np.asarray(y, dtype=np.float64)
        self.global_mean_ = float(y.mean())
        self.mappings_ = {}
        for col in self.cols:
            stats = pd.DataFrame({"k": X[col].to_numpy(), "y": y}).groupby("k", sort=False)["y"].agg(["count", "mean"])
            self.mappings_[col] = (stats["count"] * stats["mean"] + self.smooth * self.global_mean_) / (
                stats["count"] + self.smooth
            )
        return self

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        self.fit(X, y)
        groups = X[self.group_col].to_numpy()
        sgkf = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        folds = list(sgkf.split(X, y.astype(int), groups))

        out = np.empty((len(X), len(self.cols)), dtype=np.float64)
        for j, col in enumerate(self.cols):
            oof = np.full(len(X), self.global_mean_, dtype=np.float64)
            s = X[col]
            for tr_i, va_i in folds:
                gm_in = float(y[tr_i].mean())
                oof[va_i] = self._encode_col(s.iloc[tr_i], y[tr_i], s.iloc[va_i], gm_in)
            out[:, j] = oof
        return out

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(X), len(self.cols)), dtype=np.float64)
        for j, col in enumerate(self.cols):
            out[:, j] = X[col].map(self.mappings_[col]).fillna(self.global_mean_).to_numpy(dtype=np.float64)
        return out


class HybridClinicalPreprocessor(BaseEstimator, TransformerMixin):
    """Preprocessor sklearn-compatible: numeric median imputer + OOF Group TE + OHE sparse.

    Semua statistik (median, target encoding, kategori jarang min_frequency=10)
    dipelajari STRICTLY dari data train fold.
    """

    def __init__(self, feature_set: str = "fe3", use_ohe: bool = True,
                 ohe_min_freq: int = 10, te_smooth: float = 30.0,
                 output_mode: str = "sparse", random_state: int = SEED):
        self.feature_set = feature_set
        self.use_ohe = use_ohe
        self.ohe_min_freq = ohe_min_freq
        self.te_smooth = te_smooth
        self.output_mode = output_mode  # 'sparse', 'dense', or 'catboost'
        self.random_state = random_state

    def _split_columns(self, fe: pd.DataFrame):
        te_cols = list(FE2_TE_COLS) + (list(FE3_EXTRA_TE_COLS) if self.feature_set == "fe3" else [])
        non_numeric = set(
            ["encounter_id", "patient_nbr", "los_bin", "diag_1_grp", "diag_2_grp", "diag_3_grp"]
            + RAW_CAT_OHE + te_cols
        )
        num_cols = [c for c in fe.columns if c not in non_numeric]
        return num_cols, te_cols

    def fit(self, X: pd.DataFrame, y: np.ndarray):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray):
        self.builder_ = ClinicalFeatureBuilder(feature_set=self.feature_set)
        fe = self.builder_.fit_transform(X, y)
        self.num_cols_, self.te_cols_ = self._split_columns(fe)

        num_arr = fe[self.num_cols_].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
        self.num_imputer_ = SimpleImputer(strategy="median")
        num_imp = self.num_imputer_.fit_transform(num_arr)

        self.te_encoder_ = GroupOOFTargetEncoder(
            cols=self.te_cols_, smooth=self.te_smooth, n_splits=5, random_state=self.random_state
        )
        te_arr = self.te_encoder_.fit_transform(fe, y)

        dense = np.hstack([num_imp, te_arr]).astype(np.float32)
        self.dense_names_ = self.num_cols_ + [f"te_{c}" for c in self.te_cols_]
        self.n_dense_ = dense.shape[1]

        if self.output_mode == "catboost":
            cat_cols = [c for c in CATBOOST_NATIVE_CATS if c in fe.columns]
            self.cb_cat_cols_ = cat_cols
            out_df = pd.DataFrame(dense, columns=self.dense_names_, index=fe.index)
            for c in cat_cols:
                out_df[c] = fe[c].fillna("__MISSING__").astype(str)
            self.feature_names_ = list(out_df.columns)
            return out_df

        if self.use_ohe and self.output_mode == "sparse":
            self.ohe_ = OneHotEncoder(
                handle_unknown="infrequent_if_exist",
                min_frequency=self.ohe_min_freq,
                sparse_output=True,
                dtype=np.float32,
            )
            ohe_mat = self.ohe_.fit_transform(fe[RAW_CAT_OHE])
            self.ohe_names_ = self.ohe_.get_feature_names_out(RAW_CAT_OHE).tolist()
            self.feature_names_ = self.dense_names_ + self.ohe_names_
            return sp.hstack([sp.csr_matrix(dense), ohe_mat], format="csr")

        self.feature_names_ = self.dense_names_
        return dense

    def transform(self, X: pd.DataFrame):
        fe = self.builder_.transform(X)
        num_arr = fe[self.num_cols_].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
        num_imp = self.num_imputer_.transform(num_arr)
        te_arr = self.te_encoder_.transform(fe)
        dense = np.hstack([num_imp, te_arr]).astype(np.float32)

        if self.output_mode == "catboost":
            out_df = pd.DataFrame(dense, columns=self.dense_names_, index=fe.index)
            for c in self.cb_cat_cols_:
                out_df[c] = fe[c].fillna("__MISSING__").astype(str)
            return out_df

        if self.use_ohe and self.output_mode == "sparse":
            ohe_mat = self.ohe_.transform(fe[RAW_CAT_OHE])
            return sp.hstack([sp.csr_matrix(dense), ohe_mat], format="csr")

        return dense


class GainFeatureSelector(BaseEstimator, TransformerMixin):
    """Memangkas fitur noise dari matriks one-hot (~1.222 kolom) secara leak-free di dalam fold train.

    Mempertahankan seluruh fitur dense rekayasa/TE (n_dense pertama) + top-K fitur sparse OHE
    berdasarkan gain importance LightGBM terregularisasi yang di-fit hanya pada fold train.
    """

    def __init__(self, n_dense: int = 0, top_k_ohe: int = 150, random_state: int = SEED):
        self.n_dense = n_dense
        self.top_k_ohe = top_k_ohe
        self.random_state = random_state

    def fit(self, X, y):
        n_total = X.shape[1]
        if self.top_k_ohe <= 0 or n_total <= self.n_dense:
            self.selected_idx_ = np.arange(n_total)
            return self

        probe = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=60,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=1.0,
            reg_lambda=10.0,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        probe.fit(X, y)
        gains = probe.booster_.feature_importance(importance_type="gain")
        self.gains_ = gains

        dense_idx = np.arange(self.n_dense)
        ohe_gains = gains[self.n_dense:]
        pos_ohe = np.flatnonzero(ohe_gains > 0)
        if len(pos_ohe) > self.top_k_ohe:
            order = pos_ohe[np.argsort(ohe_gains[pos_ohe])[::-1][:self.top_k_ohe]]
        else:
            order = pos_ohe
        ohe_selected = np.sort(order) + self.n_dense
        self.selected_idx_ = np.concatenate([dense_idx, ohe_selected])
        self.n_total_features_ = int(n_total)
        self.n_selected_features_ = int(len(self.selected_idx_))
        self.n_ohe_total_ = int(n_total - self.n_dense)
        self.n_ohe_kept_ = int(len(ohe_selected))
        return self

    def transform(self, X):
        return X[:, self.selected_idx_]


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def select_best_fbeta_threshold(y_true: np.ndarray, probs: np.ndarray, beta: float = 1.0) -> float:
    grid = np.linspace(0.05, 0.55, 101)
    best_t, best_s = 0.16, -1.0
    for t in grid:
        score = fbeta_score(y_true, probs >= t, beta=beta, zero_division=0)
        if score > best_s:
            best_s = score
            best_t = float(t)
    return best_t


def compute_all_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    probs_clip = np.clip(probs, 1e-6, 1.0 - 1e-6)
    pred = probs >= threshold
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "ap": float(average_precision_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs_clip)),
        "log_loss": float(log_loss(y_true, probs_clip)),
        "ece": expected_calibration_error(y_true, probs_clip),
        "threshold": float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def summarize_fold_metrics(fold_rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    df_r = pd.DataFrame(fold_rows)
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "ap", "brier", "log_loss", "ece", "threshold"]
    return {k: {"mean": float(df_r[k].mean()), "std": float(df_r[k].std(ddof=1))} for k in keys}


def evaluate_oof_with_nested_threshold(
    y: np.ndarray, oof_probs: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]], beta: float = 1.0
) -> tuple[list[dict], dict]:
    """Hitung metrik per fold dengan threshold dipilih HANYA dari 4 fold lainnya (tanpa menyentuh fold eval)."""
    rows = []
    for tr_i, va_i in folds:
        thr = select_best_fbeta_threshold(y[tr_i], oof_probs[tr_i], beta=beta)
        rows.append(compute_all_metrics(y[va_i], oof_probs[va_i], thr))
    return rows, summarize_fold_metrics(rows)


def clinical_threshold_profiles(y_true: np.ndarray, probs: np.ndarray,
                                fit_y: np.ndarray | None = None,
                                fit_probs: np.ndarray | None = None) -> list[dict]:
    """Evaluasi beragam kebijakan ambang klinis (dipilih di fit_y/fit_probs, diukur di y_true/probs)."""
    fy = y_true if fit_y is None else fit_y
    fp = probs if fit_probs is None else fit_probs
    base_rate = float(y_true.mean())

    policies = []

    # 1. Max F1
    t_f1 = select_best_fbeta_threshold(fy, fp, beta=1.0)
    policies.append(("Max F1 (seimbang)", t_f1))

    # 2. Max F2 (Recall berbobot 4x dibanding Precision)
    t_f2 = select_best_fbeta_threshold(fy, fp, beta=2.0)
    policies.append(("Max F2 (prioritas Recall)", t_f2))

    # 3. Recall minimum >= 0.60 dan >= 0.70
    for target_rec in (0.60, 0.70):
        grid = np.linspace(0.03, 0.50, 236)
        chosen = 0.05
        for t in grid[::-1]:  # cari ambang tertinggi yang masih mencapai target recall
            rec = float(((fp >= t) & (fy == 1)).sum() / max(int(fy.sum()), 1))
            if rec >= target_rec:
                chosen = float(t)
                break
        policies.append((f"Recall >= {target_rec:.2f}", chosen))

    # 4. Capacity-constrained Triage (Precision@Top-K%)
    for top_pct in (10, 15, 20):
        t_top = float(np.quantile(fp, 1.0 - top_pct / 100.0))
        policies.append((f"Triase Top-{top_pct}% risiko", t_top))

    rows = []
    for name, thr in policies:
        m = compute_all_metrics(y_true, probs, thr)
        flagged_rate = float((probs >= thr).mean())
        lift = m["precision"] / base_rate if base_rate > 0 else 0.0
        rows.append({
            "policy": name,
            "threshold": thr,
            "flagged_pct": flagged_rate * 100.0,
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "f2": float(fbeta_score(y_true, probs >= thr, beta=2.0, zero_division=0)),
            "accuracy": m["accuracy"],
            "lift_vs_base": float(lift),
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
        })
    return rows


def run_optuna_lgb(folds_data_3: list, n_trials: int = 20) -> tuple[dict, float]:
    """Optuna TPE tuning untuk LightGBM dengan 3-fold StratifiedGroupKFold (optimasi Log Loss)."""
    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "n_estimators": 1500,
            "learning_rate": trial.suggest_float("learning_rate", 0.012, 0.05, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 40, 200),
            "subsample": trial.suggest_float("subsample", 0.65, 0.95),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.35, 0.85),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.1, 15.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 40.0, log=True),
            "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.2),
            "random_state": SEED,
            "n_jobs": -1,
            "verbose": -1,
        }
        losses = []
        best_iters = []
        for X_tr, y_tr, X_va, y_va in folds_data_3:
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_tr, y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            p = model.predict_proba(X_va)[:, 1]
            losses.append(log_loss(y_va, np.clip(p, 1e-6, 1 - 1e-6)))
            best_iters.append(model.best_iteration_)
        trial.set_user_attr("mean_best_iter", int(np.round(np.mean(best_iters))))
        return float(np.mean(losses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_p = dict(study.best_params)
    best_p.update({
        "objective": "binary",
        "n_estimators": max(300, int(study.best_trial.user_attrs["mean_best_iter"] * 1.1)),
        "subsample_freq": 1,
        "random_state": SEED,
        "n_jobs": -1,
        "verbose": -1,
    })
    return best_p, float(study.best_value)


def run_optuna_catboost(folds_cb_3: list, cat_cols: list[str], n_trials: int = 10) -> tuple[dict, float]:
    """Optuna TPE tuning untuk CatBoost dengan 3-fold StratifiedGroupKFold (optimasi Log Loss)."""
    def objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": 1500,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.07, log=True),
            "depth": trial.suggest_int("depth", 4, 7),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 3.0, 30.0, log=True),
            "random_strength": trial.suggest_float("random_strength", 0.5, 3.0),
            "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.5),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 120),
            "max_ctr_complexity": 2,
            "eval_metric": "Logloss",
            "random_seed": SEED,
            "thread_count": -1,
            "allow_writing_files": False,
            "verbose": 0,
        }
        losses = []
        best_iters = []
        for X_tr, y_tr, X_va, y_va in folds_cb_3:
            model = CatBoostClassifier(**params)
            model.fit(
                X_tr, y_tr,
                cat_features=cat_cols,
                eval_set=(X_va, y_va),
                early_stopping_rounds=50,
                verbose=False,
            )
            p = model.predict_proba(X_va)[:, 1]
            losses.append(log_loss(y_va, np.clip(p, 1e-6, 1 - 1e-6)))
            best_iters.append(model.get_best_iteration())
        trial.set_user_attr("mean_best_iter", int(np.round(np.mean(best_iters))))
        return float(np.mean(losses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    best_p = dict(study.best_params)
    best_p.update({
        "iterations": max(400, int(study.best_trial.user_attrs["mean_best_iter"] * 1.1)),
        "max_ctr_complexity": 2,
        "eval_metric": "Logloss",
        "random_seed": SEED,
        "thread_count": -1,
        "allow_writing_files": False,
        "verbose": 0,
    })
    return best_p, float(study.best_value)


def run_cv_stage(n_trials_lgb: int = 20, n_trials_cb: int = 10, top_k_ohe: int = 150):
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, _, _, _, _ = load_cleaned_splits()
    y_dev = dev_df["y"].to_numpy(dtype=np.int32)
    g_dev = dev_df["patient_nbr"].to_numpy()
    X_dev = dev_df.drop(columns=["readmitted", "y"])

    sgkf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds5 = list(sgkf5.split(X_dev, y_dev, g_dev))
    for i, (tr_i, va_i) in enumerate(folds5, 1):
        assert len(set(g_dev[tr_i]) & set(g_dev[va_i])) == 0, f"Patient overlap fold {i}!"

    print(f"[CV] Dev set: {len(y_dev):,} kunjungan, {dev_df['patient_nbr'].nunique():,} pasien unik, "
          f"positif {y_dev.sum():,} ({y_dev.mean()*100:.2f}%). Test TIDAK disentuh.", flush=True)

    # Precompute fold representations strictly inside each fold
    print("\n[1/7] Membangun matriks fitur leak-free FE2 vs FE3 + Feature Selection di tiap fold...", flush=True)
    fold_cache_fe2_sp, fold_cache_fe2_cb = [], []
    fold_cache_fe3_sp, fold_cache_fe3_fs, fold_cache_fe3_cb, fold_cache_fe3_dense = [], [], [], []
    fs_stats = []
    perm_audit = []

    for f_idx, (tr_i, va_i) in enumerate(folds5, 1):
        tf = time.time()
        X_tr_raw, X_va_raw = X_dev.iloc[tr_i], X_dev.iloc[va_i]
        y_tr, y_va = y_dev[tr_i], y_dev[va_i]

        # FE2 (Baseline Putaran 2)
        prep_fe2_sp = HybridClinicalPreprocessor(feature_set="fe2", use_ohe=True, output_mode="sparse", random_state=SEED)
        X2_tr_sp = prep_fe2_sp.fit_transform(X_tr_raw, y_tr)
        X2_va_sp = prep_fe2_sp.transform(X_va_raw)
        fold_cache_fe2_sp.append((X2_tr_sp, X2_va_sp))

        prep_fe2_cb = HybridClinicalPreprocessor(feature_set="fe2", use_ohe=False, output_mode="catboost", random_state=SEED)
        X2_tr_cb = prep_fe2_cb.fit_transform(X_tr_raw, y_tr)
        X2_va_cb = prep_fe2_cb.transform(X_va_raw)
        fold_cache_fe2_cb.append((X2_tr_cb, X2_va_cb, prep_fe2_cb.cb_cat_cols_))

        # FE3 (Putaran 3)
        prep_fe3_sp = HybridClinicalPreprocessor(feature_set="fe3", use_ohe=True, output_mode="sparse", random_state=SEED)
        X3_tr_sp = prep_fe3_sp.fit_transform(X_tr_raw, y_tr)
        X3_va_sp = prep_fe3_sp.transform(X_va_raw)
        fold_cache_fe3_sp.append((X3_tr_sp, X3_va_sp))

        # Feature selection STRICTLY on fold train
        selector = GainFeatureSelector(n_dense=prep_fe3_sp.n_dense_, top_k_ohe=top_k_ohe, random_state=SEED)
        X3_tr_fs = selector.fit_transform(X3_tr_sp, y_tr)
        X3_va_fs = selector.transform(X3_va_sp)
        fold_cache_fe3_fs.append((X3_tr_fs, X3_va_fs))
        fs_stats.append({
            "fold": f_idx,
            "total_features": selector.n_total_features_,
            "dense_features": prep_fe3_sp.n_dense_,
            "ohe_total": selector.n_ohe_total_,
            "ohe_kept": selector.n_ohe_kept_,
            "selected_total": selector.n_selected_features_,
        })

        # Dense FE3 (untuk HistGB)
        X3_tr_d = X3_tr_sp[:, :prep_fe3_sp.n_dense_].toarray()
        X3_va_d = X3_va_sp[:, :prep_fe3_sp.n_dense_].toarray()
        fold_cache_fe3_dense.append((X3_tr_d, X3_va_d))

        # CatBoost FE3 native cats
        prep_fe3_cb = HybridClinicalPreprocessor(feature_set="fe3", use_ohe=False, output_mode="catboost", random_state=SEED)
        X3_tr_cb = prep_fe3_cb.fit_transform(X_tr_raw, y_tr)
        X3_va_cb = prep_fe3_cb.transform(X_va_raw)
        fold_cache_fe3_cb.append((X3_tr_cb, X3_va_cb, prep_fe3_cb.cb_cat_cols_))

        # Permutation importance audit pada fold 1 (inner split pasien di dalam train fold 1 -> zero leakage)
        if f_idx == 1:
            inner_sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
            itr, iva = next(inner_sgkf.split(X3_tr_d, y_tr, g_dev[tr_i]))
            m_perm = lgb.LGBMClassifier(
                n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=60,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=10.0,
                random_state=SEED, n_jobs=-1, verbose=-1,
            ).fit(X3_tr_d[itr], y_tr[itr])
            pi = permutation_importance(
                m_perm, X3_tr_d[iva], y_tr[iva], scoring="roc_auc", n_repeats=3, random_state=SEED, n_jobs=4
            )
            order = np.argsort(pi.importances_mean)[::-1][:20]
            for idx in order:
                perm_audit.append({
                    "feature": prep_fe3_sp.dense_names_[idx],
                    "perm_auc_mean": float(pi.importances_mean[idx]),
                    "perm_auc_std": float(pi.importances_std[idx]),
                })

        print(f"  Fold {f_idx}/5 siap ({time.time()-tf:.1f}s) | FE3 total={selector.n_total_features_} -> "
              f"selected={selector.n_selected_features_} (OHE {selector.n_ohe_total_} -> {selector.n_ohe_kept_})",
              flush=True)

    # --- 2. Baseline Putaran 2 (FE2+TE2) pada 5-fold CV ---
    print("\n[2/7] Evaluasi Baseline Putaran 2 (FE2+TE2) pada 5-fold StratifiedGroupKFold...", flush=True)
    oof = {}
    oof["Base_LGB_FE2"] = np.zeros(len(y_dev))
    oof["Base_CB_FE2"] = np.zeros(len(y_dev))
    for f_idx, (tr_i, va_i) in enumerate(folds5):
        y_tr = y_dev[tr_i]
        m_lgb_base = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.02, num_leaves=31, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=10.0,
            random_state=SEED, n_jobs=-1, verbose=-1,
        ).fit(fold_cache_fe2_sp[f_idx][0], y_tr)
        oof["Base_LGB_FE2"][va_i] = m_lgb_base.predict_proba(fold_cache_fe2_sp[f_idx][1])[:, 1]

        X2_tr_cb, X2_va_cb, cats2 = fold_cache_fe2_cb[f_idx]
        m_cb_base = CatBoostClassifier(
            iterations=1000, learning_rate=0.025, depth=6, l2_leaf_reg=12, max_ctr_complexity=2,
            cat_features=cats2, random_seed=SEED, thread_count=-1, allow_writing_files=False, verbose=0,
        ).fit(X2_tr_cb, y_tr)
        oof["Base_CB_FE2"][va_i] = m_cb_base.predict_proba(X2_va_cb)[:, 1]
    oof["Base_Blend_FE2"] = 0.5 * oof["Base_LGB_FE2"] + 0.5 * oof["Base_CB_FE2"]

    # --- 3. Ablation FE3 & Feature Selection (parameter default Putaran 2) ---
    print("\n[3/7] Ablation FE3 (Full OHE) vs FE3 + Feature Selection...", flush=True)
    oof["LGB_FE3_FullOHE"] = np.zeros(len(y_dev))
    oof["LGB_FE3_FS"] = np.zeros(len(y_dev))
    oof["CB_FE3_Default"] = np.zeros(len(y_dev))
    for f_idx, (tr_i, va_i) in enumerate(folds5):
        y_tr = y_dev[tr_i]
        lgb_def = dict(
            n_estimators=800, learning_rate=0.02, num_leaves=31, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=10.0,
            random_state=SEED, n_jobs=-1, verbose=-1,
        )
        oof["LGB_FE3_FullOHE"][va_i] = lgb.LGBMClassifier(**lgb_def).fit(
            fold_cache_fe3_sp[f_idx][0], y_tr
        ).predict_proba(fold_cache_fe3_sp[f_idx][1])[:, 1]

        oof["LGB_FE3_FS"][va_i] = lgb.LGBMClassifier(**lgb_def).fit(
            fold_cache_fe3_fs[f_idx][0], y_tr
        ).predict_proba(fold_cache_fe3_fs[f_idx][1])[:, 1]

        X3_tr_cb, X3_va_cb, cats3 = fold_cache_fe3_cb[f_idx]
        oof["CB_FE3_Default"][va_i] = CatBoostClassifier(
            iterations=1000, learning_rate=0.025, depth=6, l2_leaf_reg=12, max_ctr_complexity=2,
            cat_features=cats3, random_seed=SEED, thread_count=-1, allow_writing_files=False, verbose=0,
        ).fit(X3_tr_cb, y_tr).predict_proba(X3_va_cb)[:, 1]

    # --- 4. Optuna Hyperparameter Tuning (3-fold StratifiedGroupKFold di dalam dev) ---
    print(f"\n[4/7] Optuna TPE Tuning (LightGBM {n_trials_lgb} trials, CatBoost {n_trials_cb} trials)...", flush=True)
    sgkf3 = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED + 1)
    folds3_lgb, folds3_cb = [], []
    cb_cats_3 = None
    for tr3, va3 in sgkf3.split(X_dev, y_dev, g_dev):
        assert len(set(g_dev[tr3]) & set(g_dev[va3])) == 0
        p_sp = HybridClinicalPreprocessor(feature_set="fe3", use_ohe=True, output_mode="sparse", random_state=SEED)
        Xtr_s = p_sp.fit_transform(X_dev.iloc[tr3], y_dev[tr3])
        Xva_s = p_sp.transform(X_dev.iloc[va3])
        sel3 = GainFeatureSelector(n_dense=p_sp.n_dense_, top_k_ohe=top_k_ohe, random_state=SEED)
        folds3_lgb.append((sel3.fit_transform(Xtr_s, y_dev[tr3]), y_dev[tr3], sel3.transform(Xva_s), y_dev[va3]))

        p_cb = HybridClinicalPreprocessor(feature_set="fe3", use_ohe=False, output_mode="catboost", random_state=SEED)
        Xtr_c = p_cb.fit_transform(X_dev.iloc[tr3], y_dev[tr3])
        Xva_c = p_cb.transform(X_dev.iloc[va3])
        cb_cats_3 = p_cb.cb_cat_cols_
        folds3_cb.append((Xtr_c, y_dev[tr3], Xva_c, y_dev[va3]))

    t_opt = time.time()
    best_lgb_params, best_lgb_ll = run_optuna_lgb(folds3_lgb, n_trials=n_trials_lgb)
    print(f"  Optuna LightGBM selesai ({time.time()-t_opt:.1f}s) | 3-fold LogLoss={best_lgb_ll:.5f} | params={best_lgb_params}", flush=True)

    t_opt = time.time()
    best_cb_params, best_cb_ll = run_optuna_catboost(folds3_cb, cb_cats_3, n_trials=n_trials_cb)
    print(f"  Optuna CatBoost selesai ({time.time()-t_opt:.1f}s) | 3-fold LogLoss={best_cb_ll:.5f} | params={best_cb_params}", flush=True)

    # --- 5. Evaluasi 5-Fold CV untuk Semua Base Learners Tuned + Beragam ---
    print("\n[5/7] Melatih 5 base learners beragam pada 5-fold StratifiedGroupKFold...", flush=True)
    base_names = ["LGB_Tuned_FE3_FS", "LGB_ET_FE3_FS", "CB_Tuned_FE3", "HistGB_FE3", "LogReg_FE3_FS"]
    for bn in base_names:
        oof[bn] = np.zeros(len(y_dev))

    lgb_et_params = dict(
        objective="binary", n_estimators=1000, learning_rate=0.02, num_leaves=15,
        min_child_samples=100, extra_trees=True, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.5, reg_alpha=3.0, reg_lambda=20.0, random_state=SEED + 7, n_jobs=-1, verbose=-1,
    )
    hgb_params = dict(
        max_iter=450, learning_rate=0.025, max_leaf_nodes=25,
        min_samples_leaf=80, l2_regularization=15.0, random_state=SEED,
    )

    for f_idx, (tr_i, va_i) in enumerate(folds5):
        y_tr = y_dev[tr_i]
        Xtr_fs, Xva_fs = fold_cache_fe3_fs[f_idx]
        Xtr_cb, Xva_cb, cats3 = fold_cache_fe3_cb[f_idx]
        Xtr_d, Xva_d = fold_cache_fe3_dense[f_idx]

        oof["LGB_Tuned_FE3_FS"][va_i] = lgb.LGBMClassifier(**best_lgb_params).fit(Xtr_fs, y_tr).predict_proba(Xva_fs)[:, 1]
        oof["LGB_ET_FE3_FS"][va_i] = lgb.LGBMClassifier(**lgb_et_params).fit(Xtr_fs, y_tr).predict_proba(Xva_fs)[:, 1]
        oof["CB_Tuned_FE3"][va_i] = CatBoostClassifier(cat_features=cats3, **best_cb_params).fit(Xtr_cb, y_tr).predict_proba(Xva_cb)[:, 1]
        oof["HistGB_FE3"][va_i] = HistGradientBoostingClassifier(**hgb_params).fit(Xtr_d, y_tr).predict_proba(Xva_d)[:, 1]

        lr_pipe = Pipeline([
            ("scaler", StandardScaler(with_mean=False)),
            ("clf", LogisticRegression(C=0.05, max_iter=500, solver="lbfgs", random_state=SEED)),
        ])
        oof["LogReg_FE3_FS"][va_i] = lr_pipe.fit(Xtr_fs, y_tr).predict_proba(Xva_fs)[:, 1]
        print(f"  Base learners Fold {f_idx+1}/5 selesai.", flush=True)

    # --- 6. Stacking Meta-Learner (LogisticRegression pada Log-Odds) + Kalibrasi ---
    print("\n[6/7] Stacking Meta-Learner (LogisticRegression) & Kalibrasi (Platt vs Isotonic)...", flush=True)
    oof["SimpleAvg_FE3"] = np.mean([oof[bn] for bn in base_names], axis=0)
    oof["Stack_LogReg_FE3"] = np.zeros(len(y_dev))
    oof["Stack_Platt_FE3"] = np.zeros(len(y_dev))
    oof["Stack_Isotonic_FE3"] = np.zeros(len(y_dev))
    oof["LGB_Tuned_Platt"] = np.zeros(len(y_dev))
    oof["LGB_Tuned_Isotonic"] = np.zeros(len(y_dev))

    meta_matrix = np.column_stack([logit(np.clip(oof[bn], 1e-6, 1 - 1e-6)) for bn in base_names])
    meta_coefs = []
    for tr_i, va_i in folds5:
        inner_cv = list(
            StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(
                meta_matrix[tr_i], y_dev[tr_i], g_dev[tr_i]
            )
        )
        meta = LogisticRegressionCV(
            Cs=np.logspace(-3, 1, 15), cv=inner_cv, scoring="neg_log_loss",
            max_iter=1000, random_state=SEED,
        )
        meta.fit(meta_matrix[tr_i], y_dev[tr_i])
        meta_coefs.append(meta.coef_[0].tolist())
        p_stack_va = meta.predict_proba(meta_matrix[va_i])[:, 1]
        oof["Stack_LogReg_FE3"][va_i] = p_stack_va

        # Inner OOF dari meta-learner agar calibrator (Platt/Isotonic) tidak fit pada prediksi in-sample
        p_stack_inner_oof = np.zeros(len(tr_i))
        best_c = float(meta.C_[0])
        for itr, iva in inner_cv:
            m_in = LogisticRegression(C=best_c, max_iter=1000, random_state=SEED)
            m_in.fit(meta_matrix[tr_i][itr], y_dev[tr_i][itr])
            p_stack_inner_oof[iva] = m_in.predict_proba(meta_matrix[tr_i][iva])[:, 1]

        platt = LogisticRegression(C=1e4, max_iter=500)
        platt.fit(logit(np.clip(p_stack_inner_oof, 1e-6, 1 - 1e-6)).reshape(-1, 1), y_dev[tr_i])
        oof["Stack_Platt_FE3"][va_i] = platt.predict_proba(
            logit(np.clip(p_stack_va, 1e-6, 1 - 1e-6)).reshape(-1, 1)
        )[:, 1]

        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(p_stack_inner_oof, y_dev[tr_i])
        oof["Stack_Isotonic_FE3"][va_i] = iso.predict(p_stack_va)

        # Kalibrasi langsung pada single model LightGBM Tuned (untuk audit dampak kalibrasi murni)
        lgb_tr_p = oof["LGB_Tuned_FE3_FS"][tr_i]
        lgb_va_p = oof["LGB_Tuned_FE3_FS"][va_i]
        pl_l = LogisticRegression(C=1e4, max_iter=500).fit(
            logit(np.clip(lgb_tr_p, 1e-6, 1 - 1e-6)).reshape(-1, 1), y_dev[tr_i]
        )
        oof["LGB_Tuned_Platt"][va_i] = pl_l.predict_proba(
            logit(np.clip(lgb_va_p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
        )[:, 1]
        iso_l = IsotonicRegression(out_of_bounds="clip").fit(lgb_tr_p, y_dev[tr_i])
        oof["LGB_Tuned_Isotonic"][va_i] = iso_l.predict(lgb_va_p)

    # --- 7. Ringkasan Metrik 5-Fold CV & Kebijakan Ambang Klinis ---
    print("\n[7/7] Menyusun ringkasan 5-fold CV (mean ± std) & kebijakan ambang klinis...", flush=True)
    model_order = [
        "Base_LGB_FE2", "Base_CB_FE2", "Base_Blend_FE2",
        "LGB_FE3_FullOHE", "LGB_FE3_FS", "CB_FE3_Default",
        "LGB_Tuned_FE3_FS", "LGB_Tuned_Platt", "LGB_Tuned_Isotonic",
        "LGB_ET_FE3_FS", "CB_Tuned_FE3", "HistGB_FE3", "LogReg_FE3_FS",
        "SimpleAvg_FE3", "Stack_LogReg_FE3", "Stack_Platt_FE3", "Stack_Isotonic_FE3",
    ]

    cv_summary = {}
    cv_folds_detail = {}
    print("\n=== 5-FOLD STRATIFIED GROUP CV (mean ± std, n=85,136) ===", flush=True)
    hdr = f"{'Model':20s} | {'Acc':13s} | {'Prec':13s} | {'Rec':13s} | {'F1':13s} | {'ROC-AUC':13s} | {'AP':13s} | {'Brier':13s} | {'LogLoss':13s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name in model_order:
        rows, summ = evaluate_oof_with_nested_threshold(y_dev, oof[name], folds5, beta=1.0)
        cv_summary[name] = summ
        cv_folds_detail[name] = rows
        print(
            f"{name:20s} | "
            f"{summ['accuracy']['mean']:.4f}±{summ['accuracy']['std']:.4f} | "
            f"{summ['precision']['mean']:.4f}±{summ['precision']['std']:.4f} | "
            f"{summ['recall']['mean']:.4f}±{summ['recall']['std']:.4f} | "
            f"{summ['f1']['mean']:.4f}±{summ['f1']['std']:.4f} | "
            f"{summ['roc_auc']['mean']:.4f}±{summ['roc_auc']['std']:.4f} | "
            f"{summ['ap']['mean']:.4f}±{summ['ap']['std']:.4f} | "
            f"{summ['brier']['mean']:.4f}±{summ['brier']['std']:.4f} | "
            f"{summ['log_loss']['mean']:.4f}±{summ['log_loss']['std']:.4f}",
            flush=True,
        )

    # Pilih kalibrator terbaik (Log Loss + Brier terendah antara Stack_LogReg, Stack_Platt, Stack_Isotonic)
    cal_candidates = ["Stack_LogReg_FE3", "Stack_Platt_FE3", "Stack_Isotonic_FE3"]
    best_cal_name = min(cal_candidates, key=lambda n: cv_summary[n]["log_loss"]["mean"])
    print(f"\nModel akhir terpilih dari CV (Log Loss terendah): {best_cal_name}", flush=True)

    # Kebijakan ambang klinis pada OOF model terbaik (cross-fitted per fold agar bebas overfitting)
    oof_best = oof[best_cal_name]
    triage_oof = clinical_threshold_profiles(y_dev, oof_best)
    print("\n=== PROFIL AMBANG KLINIS (OOF CV, n=85,136) ===", flush=True)
    for row in triage_oof:
        print(
            f"{row['policy']:26s} thr={row['threshold']:.3f} flag={row['flagged_pct']:5.1f}% | "
            f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} F2={row['f2']:.4f} "
            f"Lift={row['lift_vs_base']:.2f}x",
            flush=True,
        )

    # Simpan OOF & artefak pilihan CV untuk dipakai --stage test
    np.savez_compressed(OUT_DIR / "oof_predictions.npz", y_dev=y_dev, **{k: v for k, v in oof.items()})
    payload = {
        "n_dev_rows": int(len(y_dev)),
        "n_dev_patients": int(dev_df["patient_nbr"].nunique()),
        "n_dev_positives": int(y_dev.sum()),
        "positive_rate": float(y_dev.mean()),
        "n_folds": 5,
        "test_evaluated": False,
        "top_k_ohe": top_k_ohe,
        "feature_selection_stats": fs_stats,
        "top20_permutation_importance_fold1_inner": perm_audit,
        "optuna_lgb_params": best_lgb_params,
        "optuna_lgb_3fold_logloss": best_lgb_ll,
        "optuna_cb_params": best_cb_params,
        "optuna_cb_3fold_logloss": best_cb_ll,
        "lgb_et_params": lgb_et_params,
        "hgb_params": hgb_params,
        "base_learners": base_names,
        "meta_learner_mean_coefs": {
            bn: float(np.mean([c[i] for c in meta_coefs])) for i, bn in enumerate(base_names)
        },
        "selected_final_model": best_cal_name,
        "cv_summary": cv_summary,
        "cv_folds_detail": cv_folds_detail,
        "clinical_triage_oof": triage_oof,
        "locked_thresholds_from_oof": {
            row["policy"]: row["threshold"] for row in triage_oof
        },
        "locked_max_f1_thresholds": {
            name: float(select_best_fbeta_threshold(y_dev, oof[name], beta=1.0))
            for name in model_order
        },
        "elapsed_seconds": float(time.time() - t0),
    }
    (OUT_DIR / "cv_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[CV] Selesai dalam {time.time()-t0:.1f}s. Hasil tersimpan di {OUT_DIR / 'cv_results.json'}", flush=True)


def run_locked_test_stage(*, predict_isotonic_only: bool = False):
    """Evaluasi SATU KALI pada set uji (14.978 kunjungan) memakai konfigurasi & ambang terkunci dari CV."""
    t0 = time.time()
    cv_path = OUT_DIR / "cv_results.json"
    oof_path = OUT_DIR / "oof_predictions.npz"
    if not cv_path.exists() or not oof_path.exists():
        raise FileNotFoundError("Jalankan --stage cv terlebih dahulu sebelum --stage test.")

    cv_cfg = json.loads(cv_path.read_text(encoding="utf-8"))
    oof_npz = np.load(oof_path)
    y_dev_oof = oof_npz["y_dev"]

    dev_df, test_df, _, _, _ = load_cleaned_splits()
    y_dev = dev_df["y"].to_numpy(dtype=np.int32)
    y_test = test_df["y"].to_numpy(dtype=np.int32)
    assert np.array_equal(y_dev, y_dev_oof), "Mismatch alignment dev_df vs oof_predictions!"

    X_dev = dev_df.drop(columns=["readmitted", "y"])
    X_test = test_df.drop(columns=["readmitted", "y"])

    print(f"[TEST] Evaluasi terkunci SATU KALI pada test set ({len(y_test):,} kunjungan, "
          f"{test_df['patient_nbr'].nunique():,} pasien unik, positif={y_test.sum():,}).", flush=True)
    print("  [CATATAN METODOLOGIS] Set uji ini pernah dievaluasi pada Week 12 & Putaran 2; "
          "laporkan risiko bias adaptif secara transparan.", flush=True)

    # 1. Fit preprocessor FE3 + feature selector pada seluruh dev (85,136)
    prep_sp = HybridClinicalPreprocessor(feature_set="fe3", use_ohe=True, output_mode="sparse", random_state=SEED)
    X_dev_sp = prep_sp.fit_transform(X_dev, y_dev)
    X_test_sp = prep_sp.transform(X_test)

    selector = GainFeatureSelector(n_dense=prep_sp.n_dense_, top_k_ohe=cv_cfg["top_k_ohe"], random_state=SEED)
    X_dev_fs = selector.fit_transform(X_dev_sp, y_dev)
    X_test_fs = selector.transform(X_test_sp)

    X_dev_d = X_dev_sp[:, :prep_sp.n_dense_].toarray()
    X_test_d = X_test_sp[:, :prep_sp.n_dense_].toarray()

    prep_cb = HybridClinicalPreprocessor(feature_set="fe3", use_ohe=False, output_mode="catboost", random_state=SEED)
    X_dev_cb = prep_cb.fit_transform(X_dev, y_dev)
    X_test_cb = prep_cb.transform(X_test)

    test_probs = {}
    if not predict_isotonic_only:
        # Fit the FE2 comparators only for the full Round 3 report.
        prep_fe2_sp = HybridClinicalPreprocessor(feature_set="fe2", use_ohe=True, output_mode="sparse", random_state=SEED)
        X2_dev_sp = prep_fe2_sp.fit_transform(X_dev, y_dev)
        X2_test_sp = prep_fe2_sp.transform(X_test)

        prep_fe2_cb = HybridClinicalPreprocessor(feature_set="fe2", use_ohe=False, output_mode="catboost", random_state=SEED)
        X2_dev_cb = prep_fe2_cb.fit_transform(X_dev, y_dev)
        X2_test_cb = prep_fe2_cb.transform(X_test)

        test_probs["Base_LGB_FE2"] = lgb.LGBMClassifier(
            n_estimators=800, learning_rate=0.02, num_leaves=31, min_child_samples=60,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=10.0,
            random_state=SEED, n_jobs=-1, verbose=-1,
        ).fit(X2_dev_sp, y_dev).predict_proba(X2_test_sp)[:, 1]
        test_probs["Base_CB_FE2"] = CatBoostClassifier(
            iterations=1000, learning_rate=0.025, depth=6, l2_leaf_reg=12, max_ctr_complexity=2,
            cat_features=prep_fe2_cb.cb_cat_cols_, random_seed=SEED, thread_count=-1,
            allow_writing_files=False, verbose=0,
        ).fit(X2_dev_cb, y_dev).predict_proba(X2_test_cb)[:, 1]
        test_probs["Base_Blend_FE2"] = 0.5 * test_probs["Base_LGB_FE2"] + 0.5 * test_probs["Base_CB_FE2"]

    # 3. Fit 5 base learners Putaran 3 pada dev
    test_probs["LGB_Tuned_FE3_FS"] = lgb.LGBMClassifier(**cv_cfg["optuna_lgb_params"]).fit(
        X_dev_fs, y_dev
    ).predict_proba(X_test_fs)[:, 1]

    test_probs["LGB_ET_FE3_FS"] = lgb.LGBMClassifier(**cv_cfg["lgb_et_params"]).fit(
        X_dev_fs, y_dev
    ).predict_proba(X_test_fs)[:, 1]
    if predict_isotonic_only:
        print("  FE3 LightGBM learners finished. Fitting CatBoost.", flush=True)

    test_probs["CB_Tuned_FE3"] = CatBoostClassifier(
        cat_features=prep_cb.cb_cat_cols_, **cv_cfg["optuna_cb_params"]
    ).fit(X_dev_cb, y_dev).predict_proba(X_test_cb)[:, 1]
    if predict_isotonic_only:
        print("  FE3 CatBoost finished. Fitting the final base learners.", flush=True)

    test_probs["HistGB_FE3"] = HistGradientBoostingClassifier(**cv_cfg["hgb_params"]).fit(
        X_dev_d, y_dev
    ).predict_proba(X_test_d)[:, 1]

    lr_pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(C=0.05, max_iter=500, solver="lbfgs", random_state=SEED)),
    ]).fit(X_dev_fs, y_dev)
    test_probs["LogReg_FE3_FS"] = lr_pipe.predict_proba(X_test_fs)[:, 1]

    base_names = cv_cfg["base_learners"]
    test_probs["SimpleAvg_FE3"] = np.mean([test_probs[bn] for bn in base_names], axis=0)

    # 4. Fit Meta-Learner LogisticRegression pada OOF dev (zero peeking test) -> prediksi test
    oof_meta_X = np.column_stack([logit(np.clip(oof_npz[bn], 1e-6, 1 - 1e-6)) for bn in base_names])
    test_meta_X = np.column_stack([logit(np.clip(test_probs[bn], 1e-6, 1 - 1e-6)) for bn in base_names])

    g_dev = dev_df["patient_nbr"].to_numpy()
    meta_cv = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(oof_meta_X, y_dev, g_dev))
    meta = LogisticRegressionCV(
        Cs=np.logspace(-3, 1, 15), cv=meta_cv, scoring="neg_log_loss",
        max_iter=1000, random_state=SEED,
    ).fit(oof_meta_X, y_dev)
    test_probs["Stack_LogReg_FE3"] = meta.predict_proba(test_meta_X)[:, 1]

    # 5. Fit Calibrators (Platt & Isotonic) strictly pada OOF Stack_LogReg_FE3 -> apply ke test
    oof_stack = oof_npz["Stack_LogReg_FE3"]
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof_stack, y_dev)
    test_probs["Stack_Isotonic_FE3"] = iso.predict(test_probs["Stack_LogReg_FE3"])
    if predict_isotonic_only:
        return test_df["encounter_id"].to_numpy(), test_probs["Stack_Isotonic_FE3"]

    platt = LogisticRegression(C=1e4, max_iter=500).fit(
        logit(np.clip(oof_stack, 1e-6, 1 - 1e-6)).reshape(-1, 1), y_dev
    )
    test_probs["Stack_Platt_FE3"] = platt.predict_proba(
        logit(np.clip(test_probs["Stack_LogReg_FE3"], 1e-6, 1 - 1e-6)).reshape(-1, 1)
    )[:, 1]

    # Evaluasi dengan threshold TERKUNCI dari OOF CV
    locked_thrs = cv_cfg["locked_max_f1_thresholds"]
    test_metrics = {}
    print("\n=== LOCKED SINGLE-SHOT TEST RESULTS (n=14,978, ambang terkunci dari OOF CV) ===", flush=True)
    for name, probs in test_probs.items():
        thr = locked_thrs[name]
        m = compute_all_metrics(y_test, probs, thr)
        test_metrics[name] = m
        print(
            f"{name:20s} thr={thr:.3f} | Acc={m['accuracy']:.4f} P={m['precision']:.4f} "
            f"R={m['recall']:.4f} F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} AP={m['ap']:.4f} "
            f"Brier={m['brier']:.4f} LL={m['log_loss']:.4f} ECE={m['ece']:.4f}",
            flush=True,
        )

    best_name = cv_cfg["selected_final_model"]
    triage_test = clinical_threshold_profiles(
        y_test, test_probs[best_name],
        fit_y=y_dev, fit_probs=oof_npz[best_name],
    )
    print(f"\n=== PROFIL AMBANG KLINIS TERKUNCI PADA TEST ({best_name}, n=14,978) ===", flush=True)
    for row in triage_test:
        print(
            f"{row['policy']:26s} thr={row['threshold']:.3f} flag={row['flagged_pct']:5.1f}% | "
            f"P={row['precision']:.4f} R={row['recall']:.4f} F1={row['f1']:.4f} F2={row['f2']:.4f} "
            f"Lift={row['lift_vs_base']:.2f}x | TP={row['tp']} FP={row['fp']} FN={row['fn']}",
            flush=True,
        )

    out_payload = {
        "n_test_rows": int(len(y_test)),
        "n_test_patients": int(test_df["patient_nbr"].nunique()),
        "n_test_positives": int(y_test.sum()),
        "selected_final_model": best_name,
        "meta_coefs_full_dev": {bn: float(c) for bn, c in zip(base_names, meta.coef_[0])},
        "meta_intercept_full_dev": float(meta.intercept_[0]),
        "adaptive_bias_note": (
            "Test partition (14,978 visits) was previously evaluated in Week 12 and Round 2. "
            "All Round 3 model selections, hyperparameters, meta-weights, calibrators, and "
            "thresholds were locked strictly from 5-fold StratifiedGroupKFold CV on train+val (85,136)."
        ),
        "test_metrics": test_metrics,
        "clinical_triage_test": triage_test,
        "elapsed_seconds": float(time.time() - t0),
    }
    (OUT_DIR / "test_results.json").write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[TEST] Selesai dalam {time.time()-t0:.1f}s. Hasil tersimpan di {OUT_DIR / 'test_results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["cv", "test"], default="cv")
    parser.add_argument("--lgb-trials", type=int, default=20)
    parser.add_argument("--cb-trials", type=int, default=10)
    parser.add_argument("--top-k-ohe", type=int, default=150)
    args = parser.parse_args()
    if args.stage == "cv":
        run_cv_stage(n_trials_lgb=args.lgb_trials, n_trials_cb=args.cb_trials, top_k_ohe=args.top_k_ohe)
    else:
        run_locked_test_stage()


if __name__ == "__main__":
    main()
