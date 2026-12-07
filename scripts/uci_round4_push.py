"""Putaran 4: Maksimalisasi Sinyal Jujur & Bebas Kebocoran (UCI Diabetes 130-US Hospitals).

Peningkatan di atas Putaran 3 (tanpa mengubah target, tanpa membuang data, nol leakage):
1. FE4 — Sinyal Klinis & Longitudinal Kausal Lebih Dalam:
   - Granularitas discharge_disposition_id (memisahkan rehab 22 [27,6%], psych/swing 15/28 [38-49%],
     inpatient inst 5 [21,3%], SNF 3 [14,4%] dari LTCH/hospice 13/14/23 [~7%]).
   - Position-Invariant ICD-9 Risk Encoder (pooling 3-digit stem & kode eksak lintas diag_1/2/3
     secara OOF berbasis pasien -> max/mean/sum/std risiko diagnosis, selisih risiko sekunder vs primer).
   - 12 komorbiditas ICD-9 berisiko tinggi baru (ulcer 707, AKI 584, stroke 434/342, PVD 440,
     gastroparesis 536, fluid/electrolyte 276, V58 aftercare, hip fx 820, pankreatitis 577,
     malnutrisi 263, diabetes 250.8/250.7) + memori penyakit kronis kausal (ever_*_prior).
   - Trajektori rapid-return kausal (cum_short_gap_15/155/16, short_gap_ratio, min/mean gap,
     transisi prev_dc_id -> curr_dc_id, prev_diag1_stem, rasio utilisasi per kunjungan).
   - Multi-smooth OOF Group Target Encoding (m=15 & m=80) + Frequency Encoding + unordered diag12 pair.
   - TF-IDF Bag-of-Clinical-Codes Out-of-Fold log-odds & TruncatedSVD(12) strictly di dalam fold train.
   - Audit matematis kausalitas otomatis (menjamin fitur kunjungan t tidak pernah bergantung pada t+1).
2. Keragaman 8 Model Lintas 5 Keluarga Arsitektur:
   - LightGBM Leaf-Wise (multi-seed, FE4 + Selected OHE)
   - LightGBM Native Categorical Splits (Fisher-optimal pada kategori kardinalitas tinggi)
   - LightGBM Extra-Trees (regularisasi kuat)
   - XGBoost Hist Depth-Wise (multi-seed, FE4 + Selected OHE)
   - CatBoost Symmetric Trees (depth=7, native cats termasuk diag stems & transisi prev_dc)
   - CatBoost Lossguide Leaf-Wise (topologi pohon berbeda + ordered target stats)
   - PyTorch Tabular ResNet + Entity Embeddings (RankGauss QuantileTransformer + 12 Entity Embeddings)
   - Multi-View TF-IDF + RankGauss Regularized Logistic Regression
3. Stacking Level-1 Lintas-Fold (strictly nested OOF berbasis patient_nbr):
   - Unconstrained L2 LogisticRegression pada Log-Odds
   - Non-Negative Constrained Log-Odds Optimizer (SLSQP meminimalkan Log Loss, w >= 0)
   - Context-Aware Gated Log-Odds Stacking (interaksi status returning_patient x logit model)
   - Blend Rank + Log-Odds

Cara menjalankan:
    python scripts/uci_round4_push.py --stage cv
    python scripts/uci_round4_push.py --stage test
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

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, StandardScaler

try:
    import torch
    import torch.nn as nn
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = nn = None

from scripts.uci_round3_pipeline import (
    ALL_23_MEDS,
    DRUG_CLASSES,
    RAW_CAT_OHE,
    RAW_NUMERIC,
    SEED,
    GainFeatureSelector,
    clinical_threshold_profiles,
    compute_all_metrics,
    evaluate_oof_with_nested_threshold,
    icd9_group,
    load_cleaned_splits,
    select_best_fbeta_threshold,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "round4"

FE4_TE_COLS = [
    "discharge_disposition_id", "admission_source_id", "admission_type_id",
    "medical_specialty", "payer_code", "diag_1", "diag_2", "diag_3",
    "diag_1_stem", "diag_2_stem", "diag_3_stem",
    "diag_1_grp", "diag_2_grp", "diag_3_grp",
    "prev_dc_id", "prev_diag1_stem",
    "int_dc_diag1", "int_dc_inp", "int_diag1_age", "int_spec_diag1", "int_src_type",
    "int_diag1_los", "int_dc_los", "int_dc_diag1_inp", "int_diag1_medclass",
    "int_diag12_pair", "int_dc_age", "int_dc_payer", "int_dc_spec", "int_dc_src",
    "int_dc_inp_bin", "int_prev_curr_dc",
]

FE4_FREQ_COLS = [
    "diag_1", "diag_2", "diag_3", "diag_1_stem", "medical_specialty",
    "discharge_disposition_id", "payer_code", "int_dc_diag1", "int_diag12_pair",
]

FE4_NATIVE_CATS = [
    "race", "gender", "age", "discharge_disposition_id", "prev_dc_id",
    "admission_source_id", "admission_type_id", "medical_specialty", "payer_code",
    "diag_1_stem", "diag_2_stem", "diag_3_stem",
    "diag_1_grp", "diag_2_grp", "diag_3_grp", "los_bin",
    "int_dc_diag1", "int_prev_curr_dc",
]

# Subset kategori ringkas untuk CatBoost agar CTR 2-arah cepat (<30s/fold) tanpa kehilangan sinyal OOF TE
CB_COMPACT_CATS = [
    "race", "gender", "age", "discharge_disposition_id", "prev_dc_id",
    "admission_source_id", "medical_specialty", "diag_1_grp", "diag_2_grp", "los_bin",
]

TORCH_EMB_CATS = [
    "diag_1_stem", "diag_2_stem", "diag_3_stem", "discharge_disposition_id",
    "prev_dc_id", "admission_source_id", "admission_type_id", "medical_specialty",
    "payer_code", "age", "race", "los_bin",
]


def _icd9_stem(series: pd.Series) -> pd.Series:
    return series.fillna("__MISSING__").astype(str).str.split(".", n=1, regex=False).str[0]


def _icd9_float_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)


class ClinicalFeatureBuilderFE4(BaseEstimator, TransformerMixin):
    """Pembangun fitur klinis FE4 + longitudinal strictly kausal (O(N) terkompilasi)."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.reset_index(drop=True)
        fe = pd.DataFrame(index=df.index)
        fe["encounter_id"] = df["encounter_id"].to_numpy()
        fe["patient_nbr"] = df["patient_nbr"].to_numpy()

        for col in RAW_NUMERIC:
            fe[col] = df[col].astype(np.float64)

        age_map = {f"[{i}-{i+10})": float(i + 5) for i in range(0, 100, 10)}
        fe["age_num"] = df["age"].map(age_map).fillna(65.0)
        fe["total_visits"] = fe["number_inpatient"] + fe["number_emergency"] + fe["number_outpatient"]
        fe["inpatient_ratio"] = fe["number_inpatient"] / (fe["total_visits"] + 1.0)
        fe["er_ratio"] = fe["number_emergency"] / (fe["total_visits"] + 1.0)
        fe["outp_ratio"] = fe["number_outpatient"] / (fe["total_visits"] + 1.0)
        fe["acute_visits"] = fe["number_inpatient"] + fe["number_emergency"]
        fe["acute_ratio"] = fe["acute_visits"] / (fe["total_visits"] + 1.0)
        fe["has_prior_inpatient"] = (fe["number_inpatient"] > 0).astype(np.float64)
        fe["has_prior_er"] = (fe["number_emergency"] > 0).astype(np.float64)
        fe["meds_per_day"] = fe["num_medications"] / (fe["time_in_hospital"] + 0.5)
        fe["labs_per_day"] = fe["num_lab_procedures"] / (fe["time_in_hospital"] + 0.5)
        fe["procs_per_day"] = fe["num_procedures"] / (fe["time_in_hospital"] + 0.5)
        fe["labs_per_diag"] = fe["num_lab_procedures"] / (fe["number_diagnoses"] + 1.0)
        fe["procs_per_diag"] = fe["num_procedures"] / (fe["number_diagnoses"] + 1.0)
        fe["polypharmacy_per_diag"] = fe["num_medications"] / (fe["number_diagnoses"] + 1.0)
        fe["log_inpatient"] = np.log1p(fe["number_inpatient"])
        fe["log_emergency"] = np.log1p(fe["number_emergency"])
        fe["log_total_visits"] = np.log1p(fe["total_visits"])
        fe["severity_proxy"] = fe["time_in_hospital"] * fe["number_diagnoses"] + fe["num_medications"]
        fe["high_utilizer_flag"] = ((fe["number_inpatient"] >= 2) | (fe["total_visits"] >= 4)).astype(np.float64)

        # --- Pengelompokan 23 kolom obat + perubahan dosis ---
        med_df = df[ALL_23_MEDS].fillna("No")
        fe["n_meds_active"] = (med_df != "No").sum(axis=1).astype(np.float64)
        fe["n_meds_up"] = (med_df == "Up").sum(axis=1).astype(np.float64)
        fe["n_meds_down"] = (med_df == "Down").sum(axis=1).astype(np.float64)
        fe["n_meds_changed"] = fe["n_meds_up"] + fe["n_meds_down"]
        fe["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(np.float64)
        fe["insulin_active"] = (df["insulin"].fillna("No") != "No").astype(np.float64)
        fe["insulin_up"] = (df["insulin"] == "Up").astype(np.float64)
        fe["insulin_down"] = (df["insulin"] == "Down").astype(np.float64)
        fe["med_change_flag"] = (df["change"] == "Ch").astype(np.float64)
        fe["diabetes_med_flag"] = (df["diabetesMed"] == "Yes").astype(np.float64)

        for cls_name, cols in DRUG_CLASSES.items():
            fe[f"med_cls_{cls_name}_active"] = (med_df[cols] != "No").any(axis=1).astype(np.float64)
            fe[f"med_cls_{cls_name}_changed"] = med_df[cols].isin(["Up", "Down"]).any(axis=1).astype(np.float64)
        oral_classes = ["biguanide", "sulfonylurea", "tzd", "meglitinide", "agi"]
        fe["n_oral_classes_active"] = sum(fe[f"med_cls_{c}_active"] for c in oral_classes)
        fe["n_drug_classes_active"] = fe["n_oral_classes_active"] + fe["med_cls_insulin_active"]
        fe["oral_only_flag"] = ((fe["n_oral_classes_active"] > 0) & (fe["med_cls_insulin_active"] == 0)).astype(np.float64)
        fe["insulin_only_flag"] = ((fe["n_oral_classes_active"] == 0) & (fe["med_cls_insulin_active"] == 1)).astype(np.float64)
        fe["dual_insulin_oral_flag"] = ((fe["n_oral_classes_active"] > 0) & (fe["med_cls_insulin_active"] == 1)).astype(np.float64)
        fe["med_up_ratio"] = fe["n_meds_up"] / (fe["n_meds_active"] + 1.0)
        fe["med_down_ratio"] = fe["n_meds_down"] / (fe["n_meds_active"] + 1.0)
        fe["med_change_ratio"] = fe["n_meds_changed"] / (fe["n_meds_active"] + 1.0)
        fe["med_net_direction"] = fe["n_meds_up"] - fe["n_meds_down"]

        fe["a1c_measured"] = (df["A1Cresult"].notna() & (df["A1Cresult"] != "None")).astype(np.float64)
        fe["a1c_high"] = df["A1Cresult"].isin([">7", ">8"]).astype(np.float64)
        fe["a1c_very_high"] = (df["A1Cresult"] == ">8").astype(np.float64)
        fe["glu_measured"] = (df["max_glu_serum"].notna() & (df["max_glu_serum"] != "None")).astype(np.float64)
        fe["glu_high"] = df["max_glu_serum"].isin([">200", ">300"]).astype(np.float64)
        fe["a1c_high_no_change"] = fe["a1c_high"] * (1.0 - fe["med_change_flag"])

        # --- Granularitas discharge_disposition_id (memperbaiki penggabungan kasar FE2/FE3) ---
        dc_str = df["discharge_disposition_id"].fillna("__MISSING__").astype(str)
        fe["dc_home"] = (dc_str == "1").astype(np.float64)
        fe["dc_short_hosp_2"] = (dc_str == "2").astype(np.float64)
        fe["dc_snf_3"] = (dc_str == "3").astype(np.float64)
        fe["dc_inpt_inst_5"] = (dc_str == "5").astype(np.float64)
        fe["dc_home_health_6"] = (dc_str == "6").astype(np.float64)
        fe["dc_ama_7"] = (dc_str == "7").astype(np.float64)
        fe["dc_rehab_22"] = (dc_str == "22").astype(np.float64)
        fe["dc_psych_swing_15_28"] = dc_str.isin(["15", "28"]).astype(np.float64)
        fe["dc_ltch_hospice_13_14_23"] = dc_str.isin(["13", "14", "23"]).astype(np.float64)
        fe["dc_high_risk_facility"] = dc_str.isin(["15", "28", "22", "5"]).astype(np.float64)
        fe["inp_x_dc_nonhome"] = fe["number_inpatient"] * (1.0 - fe["dc_home"])
        fe["total_util_x_dc_nonhome"] = fe["total_visits"] * (1.0 - fe["dc_home"])
        fe["age_x_dc_nonhome"] = fe["age_num"] * (1.0 - fe["dc_home"])

        # --- Diagnosis ICD-9 & 22 komorbiditas spesifik berisiko tinggi ---
        for k in (1, 2, 3):
            fe[f"diag_{k}_grp"] = df[f"diag_{k}"].map(icd9_group)
            fe[f"diag_{k}_stem"] = _icd9_stem(df[f"diag_{k}"])

        fe["any_circulatory"] = (
            (fe["diag_1_grp"] == "circulatory") | (fe["diag_2_grp"] == "circulatory") | (fe["diag_3_grp"] == "circulatory")
        ).astype(np.float64)
        fe["any_respiratory"] = (
            (fe["diag_1_grp"] == "respiratory") | (fe["diag_2_grp"] == "respiratory") | (fe["diag_3_grp"] == "respiratory")
        ).astype(np.float64)
        fe["any_genitourinary"] = (
            (fe["diag_1_grp"] == "genitourinary") | (fe["diag_2_grp"] == "genitourinary") | (fe["diag_3_grp"] == "genitourinary")
        ).astype(np.float64)
        fe["any_neoplasm"] = (
            (fe["diag_1_grp"] == "neoplasms") | (fe["diag_2_grp"] == "neoplasms") | (fe["diag_3_grp"] == "neoplasms")
        ).astype(np.float64)
        fe["n_diabetes_diags"] = (
            (fe["diag_1_grp"] == "diabetes").astype(int)
            + (fe["diag_2_grp"] == "diabetes").astype(int)
            + (fe["diag_3_grp"] == "diabetes").astype(int)
        ).astype(np.float64)
        d1g, d2g, d3g = fe["diag_1_grp"], fe["diag_2_grp"], fe["diag_3_grp"]
        fe["n_unique_diag_groups"] = (
            1 + (d2g != d1g).astype(int) + ((d3g != d1g) & (d3g != d2g)).astype(int)
        ).astype(np.float64)

        d_all = np.vstack([_icd9_float_array(df["diag_1"]), _icd9_float_array(df["diag_2"]), _icd9_float_array(df["diag_3"])])
        fl = np.floor(np.nan_to_num(d_all, nan=-1.0))

        def _has_range(lo: float, hi: float) -> np.ndarray:
            return np.any((d_all >= lo) & (d_all <= hi), axis=0).astype(np.float64)

        def _has_int(codes: tuple[int, ...]) -> np.ndarray:
            return np.any(np.isin(fl, codes), axis=0).astype(np.float64)

        fe["comorb_hf"] = _has_int((428,))
        fe["comorb_ckd"] = np.maximum(_has_int((585, 586, 403, 404)), _has_range(250.4, 250.49))
        fe["comorb_aki"] = _has_int((584,))
        fe["comorb_copd"] = _has_int((491, 492, 493, 496))
        fe["comorb_ihd"] = _has_int((410, 411, 412, 413, 414))
        fe["comorb_dka_hhs"] = _has_range(250.1, 250.39)
        fe["comorb_diab_comp"] = _has_range(250.4, 250.99)
        fe["comorb_diab_pvd"] = _has_range(250.7, 250.79)
        fe["comorb_diab_other"] = _has_range(250.8, 250.89)
        fe["comorb_sepsis_pna"] = np.maximum(_has_int((38, 480, 481, 482, 483, 484, 485, 486)), _has_range(995.9, 995.99))
        fe["comorb_psych"] = _has_range(290.0, 319.99)
        fe["comorb_malig"] = _has_range(140.0, 209.99)
        fe["comorb_anemia"] = _has_range(280.0, 285.99)
        fe["comorb_ulcer"] = _has_int((707,))
        fe["comorb_stroke"] = _has_int((434, 342, 438))
        fe["comorb_pvd"] = _has_int((440, 443))
        fe["comorb_gastroparesis"] = _has_int((536,))
        fe["comorb_fluid"] = _has_int((276,))
        fe["comorb_hip_fx"] = _has_int((820,))
        fe["comorb_pancreatitis"] = _has_int((577,))
        fe["comorb_malnutrition"] = _has_int((263,))
        fe["comorb_aftercare_v58"] = (
            (fe["diag_1_stem"] == "V58") | (fe["diag_2_stem"] == "V58") | (fe["diag_3_stem"] == "V58")
        ).astype(np.float64)

        comorb_list = [
            "comorb_hf", "comorb_ckd", "comorb_aki", "comorb_copd", "comorb_ihd",
            "comorb_dka_hhs", "comorb_diab_comp", "comorb_sepsis_pna", "comorb_psych",
            "comorb_malig", "comorb_anemia", "comorb_ulcer", "comorb_stroke",
            "comorb_pvd", "comorb_gastroparesis", "comorb_fluid", "comorb_hip_fx",
            "comorb_pancreatitis", "comorb_malnutrition", "comorb_aftercare_v58",
        ]
        fe["comorb_count"] = fe[comorb_list].sum(axis=1)

        los = fe["time_in_hospital"]
        fe["los_x_comorb"] = los * (fe["comorb_count"] + 1.0)
        fe["los_x_hf"] = los * fe["comorb_hf"]
        fe["los_x_ckd"] = los * fe["comorb_ckd"]
        fe["los_x_circulatory"] = los * fe["any_circulatory"]
        fe["age_x_comorb"] = fe["age_num"] * (fe["comorb_count"] + 1.0)
        fe["meds_x_comorb"] = fe["num_medications"] * (fe["comorb_count"] + 1.0)

        l_pts = np.select([los <= 1, los == 2, los == 3, los <= 6, los <= 13], [1.0, 2.0, 3.0, 4.0, 5.0], default=7.0)
        a_pts = df["admission_type_id"].isin(["1", "2"]).astype(np.float64).to_numpy() * 3.0
        c_pts = np.clip(fe["comorb_count"].to_numpy() + (fe["number_diagnoses"].to_numpy() >= 7), 0.0, 5.0)
        e_pts = np.clip(fe["number_emergency"].to_numpy(), 0.0, 4.0)
        fe["lace_proxy"] = l_pts + a_pts + c_pts + e_pts

        # --- Fitur Longitudinal Strictly Kausal per patient_nbr (encounter_id <= t, ZERO readmitted!) ---
        ord_df = pd.DataFrame({
            "encounter_id": df["encounter_id"].to_numpy(),
            "patient_nbr": df["patient_nbr"].to_numpy(),
            "time_in_hospital": fe["time_in_hospital"].to_numpy(),
            "number_inpatient": fe["number_inpatient"].to_numpy(),
            "number_emergency": fe["number_emergency"].to_numpy(),
            "number_outpatient": fe["number_outpatient"].to_numpy(),
            "num_medications": fe["num_medications"].to_numpy(),
            "num_lab_procedures": fe["num_lab_procedures"].to_numpy(),
            "severity_proxy": fe["severity_proxy"].to_numpy(),
            "dc_id": dc_str.to_numpy(),
            "dc_nonhome": (1.0 - fe["dc_home"]).to_numpy(),
            "dc_high_risk": fe["dc_high_risk_facility"].to_numpy(),
            "dc_snf": fe["dc_snf_3"].to_numpy(),
            "diag_1_grp": fe["diag_1_grp"].to_numpy(),
            "diag_1_stem": fe["diag_1_stem"].to_numpy(),
            "diag_1_exact": df["diag_1"].fillna("__MISSING__").astype(str).to_numpy(),
            "n_meds_active": fe["n_meds_active"].to_numpy(),
            "n_meds_changed": fe["n_meds_changed"].to_numpy(),
            "insulin_active": fe["insulin_active"].to_numpy(),
            "a1c_high": fe["a1c_high"].to_numpy(),
            "comorb_hf": fe["comorb_hf"].to_numpy(),
            "comorb_ckd": fe["comorb_ckd"].to_numpy(),
            "comorb_ulcer": fe["comorb_ulcer"].to_numpy(),
            "comorb_malig": fe["comorb_malig"].to_numpy(),
            "comorb_copd": fe["comorb_copd"].to_numpy(),
            "comorb_psych": fe["comorb_psych"].to_numpy(),
            "comorb_count": fe["comorb_count"].to_numpy(),
        }, index=df.index).sort_values(["patient_nbr", "encounter_id"])

        gp = ord_df.groupby("patient_nbr", sort=False)
        hist = pd.DataFrame(index=ord_df.index)
        hist["prior_enc_count"] = gp.cumcount().astype(np.float64)
        hist["is_returning_patient"] = (hist["prior_enc_count"] > 0).astype(np.float64)

        enc_gap = (ord_df["encounter_id"] - gp["encounter_id"].shift(1)).clip(lower=0)
        enc_gap_prev2 = (gp["encounter_id"].shift(1) - gp["encounter_id"].shift(2)).clip(lower=0)
        log_gap = np.log1p(enc_gap)
        hist["log_enc_id_gap"] = log_gap
        hist["log_enc_id_gap_prev2"] = np.log1p(enc_gap_prev2)
        hist["enc_id_gap_ratio"] = enc_gap / (enc_gap_prev2 + 1.0)

        # Riwayat rapid-return kausal (hanya memakai selisih encounter_id <= t; 0% info masa depan)
        ord_df["_log_gap"] = log_gap.to_numpy()
        ord_df["_log_gap_z"] = log_gap.fillna(0.0).to_numpy()
        ord_df["_sg15"] = ((log_gap > 0) & (log_gap < 15.0)).astype(np.float64).to_numpy()
        ord_df["_sg155"] = ((log_gap > 0) & (log_gap < 15.5)).astype(np.float64).to_numpy()
        ord_df["_sg16"] = ((log_gap > 0) & (log_gap < 16.0)).astype(np.float64).to_numpy()
        gp2 = ord_df.groupby("patient_nbr", sort=False)

        hist["cum_short_gap_15_incl"] = gp2["_sg15"].cumsum().astype(np.float64)
        hist["cum_short_gap_155_incl"] = gp2["_sg155"].cumsum().astype(np.float64)
        hist["cum_short_gap_16_incl"] = gp2["_sg16"].cumsum().astype(np.float64)
        hist["cum_short_gap_15_prior"] = hist["cum_short_gap_15_incl"] - ord_df["_sg15"]
        hist["short_gap_ratio_15"] = hist["cum_short_gap_15_incl"] / np.maximum(hist["prior_enc_count"], 1.0)
        hist["short_gap_ratio_155"] = hist["cum_short_gap_155_incl"] / np.maximum(hist["prior_enc_count"], 1.0)
        hist["min_log_gap_to_date"] = gp2["_log_gap"].cummin()
        gap_sum_to_date = gp2["_log_gap_z"].cumsum()
        hist["mean_log_gap_to_date"] = np.where(hist["prior_enc_count"] > 0, gap_sum_to_date / hist["prior_enc_count"], np.nan)
        hist["gap_vs_mean_to_date"] = log_gap - hist["mean_log_gap_to_date"]
        hist["gap_vs_min_to_date"] = log_gap - hist["min_log_gap_to_date"]

        first_enc = gp["encounter_id"].transform("first")
        hist["prior_enc_span_log"] = np.log1p((ord_df["encounter_id"] - first_enc).clip(lower=0))
        hist["visit_freq_proxy"] = np.where(
            hist["prior_enc_count"] > 0,
            (hist["prior_enc_count"] + 1.0) / (hist["prior_enc_span_log"] + 1.0),
            0.0,
        )
        hist["log_gap_x_prior_enc"] = log_gap.fillna(0.0) * hist["prior_enc_count"]
        hist["cum_sg15_x_inp"] = hist["cum_short_gap_15_incl"] * (ord_df["number_inpatient"] + 1.0)

        # Shift / kumulatif kunjungan masa lalu (strictly < t)
        hist["prev_los"] = gp["time_in_hospital"].shift(1)
        hist["prev_inpatient"] = gp["number_inpatient"].shift(1)
        hist["prev_emergency"] = gp["number_emergency"].shift(1)
        hist["prev_meds"] = gp["num_medications"].shift(1)
        hist["prev_labs"] = gp["num_lab_procedures"].shift(1)
        hist["prev_dc_nonhome"] = gp["dc_nonhome"].shift(1)
        hist["prev_severity"] = gp["severity_proxy"].shift(1)
        hist["prev_dc_id"] = gp["dc_id"].shift(1).fillna("FIRST_VISIT").astype(str)
        hist["prev_diag1_stem"] = gp["diag_1_stem"].shift(1).fillna("FIRST_VISIT").astype(str)
        hist["same_diag1_grp_as_prev"] = (ord_df["diag_1_grp"] == gp["diag_1_grp"].shift(1)).astype(np.float64)
        hist["same_diag1_stem_as_prev"] = (ord_df["diag_1_stem"] == gp["diag_1_stem"].shift(1)).astype(np.float64)
        hist["same_diag1_exact_as_prev"] = (ord_df["diag_1_exact"] == gp["diag_1_exact"].shift(1)).astype(np.float64)
        hist["same_dc_as_prev"] = (ord_df["dc_id"] == gp["dc_id"].shift(1)).astype(np.float64)

        hist["cum_los_prior"] = (gp["time_in_hospital"].cumsum() - ord_df["time_in_hospital"]).astype(np.float64)
        hist["mean_los_prior"] = hist["cum_los_prior"] / np.maximum(hist["prior_enc_count"], 1.0)
        hist["cum_inp_prior"] = (gp["number_inpatient"].cumsum() - ord_df["number_inpatient"]).astype(np.float64)
        hist["mean_inp_prior"] = hist["cum_inp_prior"] / np.maximum(hist["prior_enc_count"], 1.0)
        hist["cum_er_prior"] = (gp["number_emergency"].cumsum() - ord_df["number_emergency"]).astype(np.float64)
        hist["mean_er_prior"] = hist["cum_er_prior"] / np.maximum(hist["prior_enc_count"], 1.0)
        hist["cum_outp_prior"] = (gp["number_outpatient"].cumsum() - ord_df["number_outpatient"]).astype(np.float64)
        hist["cum_meds_prior"] = (gp["num_medications"].cumsum() - ord_df["num_medications"]).astype(np.float64)
        hist["cum_med_changes_prior"] = (gp["n_meds_changed"].cumsum() - ord_df["n_meds_changed"]).astype(np.float64)
        hist["prior_total_util_cum"] = hist["cum_inp_prior"] + hist["cum_er_prior"] + hist["cum_outp_prior"]

        hist["delta_los"] = ord_df["time_in_hospital"] - hist["prev_los"]
        hist["delta_meds"] = ord_df["num_medications"] - hist["prev_meds"]
        hist["delta_inp"] = ord_df["number_inpatient"] - hist["prev_inpatient"]
        hist["delta_severity"] = ord_df["severity_proxy"] - hist["prev_severity"]
        hist["delta_n_meds_active"] = ord_df["n_meds_active"] - gp["n_meds_active"].shift(1)
        hist["inp_accel"] = ord_df["number_inpatient"] - hist["mean_inp_prior"]
        hist["er_accel"] = ord_df["number_emergency"] - hist["mean_er_prior"]
        hist["total_inp_incl_hist"] = ord_df["number_inpatient"] + hist["prior_enc_count"]
        hist["inp_per_prior_enc"] = ord_df["number_inpatient"] / (hist["prior_enc_count"] + 1.0)

        ord_df["_cm_los"] = gp["time_in_hospital"].cummax()
        ord_df["_cm_inp"] = gp["number_inpatient"].cummax()
        gp3 = ord_df.groupby("patient_nbr", sort=False)
        hist["max_los_prior"] = gp3["_cm_los"].shift(1).fillna(0.0).astype(np.float64)
        hist["max_inp_prior"] = gp3["_cm_inp"].shift(1).fillna(0.0).astype(np.float64)
        hist["is_longest_stay_yet"] = (ord_df["time_in_hospital"] > hist["max_los_prior"]).astype(np.float64)

        # Memori penyakit kronis & pola pulang kausal dari kunjungan sebelumnya (strictly < t)
        for col_c, name_c in [
            ("comorb_hf", "ever_hf_prior"), ("comorb_ckd", "ever_ckd_prior"),
            ("comorb_ulcer", "ever_ulcer_prior"), ("comorb_malig", "ever_malig_prior"),
            ("comorb_copd", "ever_copd_prior"), ("comorb_psych", "ever_psych_prior"),
            ("insulin_active", "ever_insulin_prior"), ("a1c_high", "ever_a1c_high_prior"),
            ("dc_high_risk", "ever_high_risk_dc_prior"), ("dc_snf", "ever_snf_prior"),
        ]:
            prior_sum = gp[col_c].cumsum() - ord_df[col_c]
            hist[name_c] = (prior_sum > 0).astype(np.float64)
        hist["cum_high_risk_dc_prior"] = (gp["dc_high_risk"].cumsum() - ord_df["dc_high_risk"]).astype(np.float64)
        hist["cum_comorb_prior"] = (gp["comorb_count"].cumsum() - ord_df["comorb_count"]).astype(np.float64)
        prev_ins = gp["insulin_active"].shift(1)
        hist["insulin_started_now"] = ((ord_df["insulin_active"] == 1) & (prev_ins == 0)).astype(np.float64)
        hist["insulin_stopped_now"] = ((ord_df["insulin_active"] == 0) & (prev_ins == 1)).astype(np.float64)

        fe = pd.concat([fe, hist.loc[df.index]], axis=1)

        # --- Kolom kategorikal & interaksi kaya ---
        for col in RAW_CAT_OHE:
            fe[col] = df[col].fillna("__MISSING__").astype(str)

        fe["los_bin"] = pd.cut(fe["time_in_hospital"], bins=[0, 2, 4, 7, 15], labels=["1-2", "3-4", "5-7", "8-14"]).astype(str)
        inp_bin = fe["number_inpatient"].clip(upper=5).astype(int).astype(str)
        fe["int_dc_diag1"] = fe["discharge_disposition_id"] + "_" + fe["diag_1_grp"]
        fe["int_dc_inp"] = fe["discharge_disposition_id"] + "_" + fe["has_prior_inpatient"].astype(int).astype(str)
        fe["int_dc_inp_bin"] = fe["discharge_disposition_id"] + "_" + inp_bin
        fe["int_diag1_age"] = fe["diag_1_grp"] + "_" + fe["age"]
        fe["int_spec_diag1"] = fe["medical_specialty"] + "_" + fe["diag_1_grp"]
        fe["int_src_type"] = fe["admission_source_id"] + "_" + fe["admission_type_id"]
        fe["int_diag1_los"] = fe["diag_1_grp"] + "_" + fe["los_bin"]
        fe["int_dc_los"] = fe["discharge_disposition_id"] + "_" + fe["los_bin"]
        fe["int_dc_diag1_inp"] = fe["int_dc_diag1"] + "_" + fe["has_prior_inpatient"].astype(int).astype(str)
        fe["int_dc_age"] = fe["discharge_disposition_id"] + "_" + fe["age"]
        fe["int_dc_payer"] = fe["discharge_disposition_id"] + "_" + fe["payer_code"]
        fe["int_dc_spec"] = fe["discharge_disposition_id"] + "_" + fe["medical_specialty"]
        fe["int_dc_src"] = fe["discharge_disposition_id"] + "_" + fe["admission_source_id"]
        fe["int_prev_curr_dc"] = fe["prev_dc_id"] + "__to__" + fe["discharge_disposition_id"]

        # Unordered pair of 3-digit primary & secondary diagnoses
        s1 = fe["diag_1_stem"].to_numpy(dtype=str)
        s2 = fe["diag_2_stem"].to_numpy(dtype=str)
        lo_s = np.where(s1 <= s2, s1, s2)
        hi_s = np.where(s1 <= s2, s2, s1)
        fe["int_diag12_pair"] = pd.Series(lo_s, index=fe.index) + "__" + pd.Series(hi_s, index=fe.index)

        med_regime = np.where(
            fe["dual_insulin_oral_flag"] == 1, "dual",
            np.where(fe["insulin_only_flag"] == 1, "ins_only",
                     np.where(fe["oral_only_flag"] == 1, "oral_only", "none")),
        )
        fe["int_diag1_medclass"] = fe["diag_1_grp"] + "_" + pd.Series(med_regime, index=fe.index)
        return fe


def verify_causality_unit_test(dev_df: pd.DataFrame) -> None:
    """Bukti matematis: menghapus kunjungan terakhir pasien tidak mengubah fitur kunjungan sebelumnya."""
    counts = dev_df.groupby("patient_nbr")["encounter_id"].transform("count")
    sample_p = dev_df.loc[counts >= 3, "patient_nbr"].unique()[:200]
    sub = dev_df.loc[dev_df["patient_nbr"].isin(sample_p)].drop(columns=["readmitted", "y"]).copy()
    sub_sorted = sub.sort_values(["patient_nbr", "encounter_id"])
    last_enc = sub_sorted.groupby("patient_nbr")["encounter_id"].transform("max")
    sub_trunc = sub.loc[sub["encounter_id"] < last_enc.loc[sub.index]].copy()

    fb = ClinicalFeatureBuilderFE4()
    f_full = fb.transform(sub).set_index("encounter_id")
    f_trunc = fb.transform(sub_trunc).set_index("encounter_id")

    f_full_aligned = f_full.loc[f_trunc.index]
    for col in f_trunc.columns:
        a, b = f_full_aligned[col], f_trunc[col]
        if np.issubdtype(a.dtype, np.number):
            ok = np.allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)
        else:
            ok = a.astype(str).equals(b.astype(str))
        if not ok:
            raise AssertionError(f"Kebocoran masa depan terdeteksi pada kolom: {col}!")
    print("[AUDIT KAUSALITAS] LULUS 100%: menghapus kunjungan masa depan tidak mengubah 1 bit pun fitur masa lalu.", flush=True)


class PositionInvariantDiagRiskEncoder(BaseEstimator, TransformerMixin):
    """Pooling smoothed OOF target encoding lintas diag_1/2/3 (stem 3-digit & exact code)."""

    def __init__(self, smooth_stem: float = 40.0, smooth_exact: float = 30.0, n_splits: int = 5):
        self.smooth_stem = smooth_stem
        self.smooth_exact = smooth_exact
        self.n_splits = n_splits

    @staticmethod
    def _fit_pooled_map(fe_sub: pd.DataFrame, y_sub: np.ndarray, cols: list[str], smooth: float, gm: float) -> pd.Series:
        stacked_k = np.concatenate([fe_sub[c].to_numpy() for c in cols])
        stacked_y = np.tile(y_sub, len(cols))
        mask = stacked_k != "__MISSING__"
        st = pd.DataFrame({"k": stacked_k[mask], "y": stacked_y[mask]}).groupby("k", sort=False)["y"].agg(["count", "mean"])
        return (st["count"] * st["mean"] + smooth * gm) / (st["count"] + smooth)

    @staticmethod
    def _apply_maps(fe_sub: pd.DataFrame, stem_map: pd.Series, exact_map: pd.Series, gm: float) -> np.ndarray:
        s_mat = np.column_stack([
            fe_sub[f"diag_{k}_stem"].map(stem_map).fillna(gm).to_numpy(dtype=np.float64) for k in (1, 2, 3)
        ])
        e_mat = np.column_stack([
            fe_sub[f"diag_{k}"].map(exact_map).fillna(gm).to_numpy(dtype=np.float64) for k in (1, 2, 3)
        ])
        s_max = s_mat.max(axis=1)
        s_min = s_mat.min(axis=1)
        s_mean = s_mat.mean(axis=1)
        s_sum = s_mat.sum(axis=1)
        s_std = s_mat.std(axis=1)
        e_max = e_mat.max(axis=1)
        e_mean = e_mat.mean(axis=1)
        e_sum = e_mat.sum(axis=1)
        gap_sec_prim = s_max - s_mat[:, 0]
        return np.column_stack([s_max, s_min, s_mean, s_sum, s_std, e_max, e_mean, e_sum, gap_sec_prim]).astype(np.float32)

    def fit_transform(self, fe: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        self.gm_ = float(y.mean())
        stem_cols = ["diag_1_stem", "diag_2_stem", "diag_3_stem"]
        exact_cols = ["diag_1", "diag_2", "diag_3"]
        self.stem_map_ = self._fit_pooled_map(fe, y, stem_cols, self.smooth_stem, self.gm_)
        self.exact_map_ = self._fit_pooled_map(fe, y, exact_cols, self.smooth_exact, self.gm_)

        folds = list(StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=SEED).split(
            fe, y.astype(int), fe["patient_nbr"].to_numpy()
        ))
        out = np.zeros((len(fe), 9), dtype=np.float32)
        for tr, va in folds:
            gm_in = float(y[tr].mean())
            sm = self._fit_pooled_map(fe.iloc[tr], y[tr], stem_cols, self.smooth_stem, gm_in)
            em = self._fit_pooled_map(fe.iloc[tr], y[tr], exact_cols, self.smooth_exact, gm_in)
            out[va] = self._apply_maps(fe.iloc[va], sm, em, gm_in)
        self.feature_names_ = [
            "diag_stem_risk_max", "diag_stem_risk_min", "diag_stem_risk_mean",
            "diag_stem_risk_sum", "diag_stem_risk_std",
            "diag_exact_risk_max", "diag_exact_risk_mean", "diag_exact_risk_sum",
            "diag_risk_gap_sec_vs_prim",
        ]
        return out

    def transform(self, fe: pd.DataFrame) -> np.ndarray:
        return self._apply_maps(fe, self.stem_map_, self.exact_map_, self.gm_)


def _make_clinical_docs(fe: pd.DataFrame) -> list[str]:
    """Konversi profil klinis & kode ICD-9/obat tiap kunjungan menjadi dokumen token untuk TF-IDF."""
    parts = [
        "d1_" + fe["diag_1"].astype(str),
        "d2_" + fe["diag_2"].astype(str),
        "d3_" + fe["diag_3"].astype(str),
        "st_" + fe["diag_1_stem"].astype(str),
        "st_" + fe["diag_2_stem"].astype(str),
        "st_" + fe["diag_3_stem"].astype(str),
        "pr_" + fe["int_diag12_pair"].astype(str),
        "dc_" + fe["discharge_disposition_id"].astype(str),
        "pdc_" + fe["prev_dc_id"].astype(str),
        "sp_" + fe["medical_specialty"].astype(str),
        "as_" + fe["admission_source_id"].astype(str),
        "at_" + fe["admission_type_id"].astype(str),
        "py_" + fe["payer_code"].astype(str),
        "ag_" + fe["age"].astype(str),
        "ins_" + fe["insulin"].astype(str),
        "met_" + fe["metformin"].astype(str),
        "a1c_" + fe["A1Cresult"].astype(str),
        "glu_" + fe["max_glu_serum"].astype(str),
        "chg_" + fe["change"].astype(str),
        "los_" + fe["los_bin"].astype(str),
    ]
    joined = parts[0]
    for p in parts[1:]:
        joined = joined + " " + p
    return joined.tolist()


class ClinicalTfidfOOFEncoder(BaseEstimator, TransformerMixin):
    """TF-IDF bag-of-clinical-codes -> OOF LogisticRegression log-odds (2 C) + SVD-12 (zero leakage)."""

    def __init__(self, n_svd: int = 12, n_splits: int = 5):
        self.n_svd = n_svd
        self.n_splits = n_splits

    def fit_transform(self, fe: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, sp.csr_matrix]:
        docs = _make_clinical_docs(fe)
        self.vec_ = TfidfVectorizer(min_df=10, token_pattern=r"[^ ]+", sublinear_tf=True, dtype=np.float32)
        X_tf = self.vec_.fit_transform(docs)
        self.svd_ = TruncatedSVD(n_components=self.n_svd, random_state=SEED)
        Z_svd = self.svd_.fit_transform(X_tf).astype(np.float32)

        folds = list(StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=SEED).split(
            X_tf, y, fe["patient_nbr"].to_numpy()
        ))
        oof_c05 = np.zeros(len(y), dtype=np.float32)
        oof_c20 = np.zeros(len(y), dtype=np.float32)
        for tr, va in folds:
            m1 = LogisticRegression(C=0.4, max_iter=300, solver="lbfgs").fit(X_tf[tr], y[tr])
            m2 = LogisticRegression(C=1.5, max_iter=300, solver="lbfgs").fit(X_tf[tr], y[tr])
            oof_c05[va] = logit(np.clip(m1.predict_proba(X_tf[va])[:, 1], 1e-6, 1 - 1e-6))
            oof_c20[va] = logit(np.clip(m2.predict_proba(X_tf[va])[:, 1], 1e-6, 1 - 1e-6))

        self.lr_c05_ = LogisticRegression(C=0.4, max_iter=300, solver="lbfgs").fit(X_tf, y)
        self.lr_c20_ = LogisticRegression(C=1.5, max_iter=300, solver="lbfgs").fit(X_tf, y)
        self.feature_names_ = ["oof_tfidf_lr_c04", "oof_tfidf_lr_c15"] + [f"tfidf_svd_{i}" for i in range(self.n_svd)]
        dense_tf = np.column_stack([oof_c05, oof_c20, Z_svd]).astype(np.float32)
        return dense_tf, X_tf

    def transform(self, fe: pd.DataFrame) -> tuple[np.ndarray, sp.csr_matrix]:
        X_tf = self.vec_.transform(_make_clinical_docs(fe))
        Z_svd = self.svd_.transform(X_tf).astype(np.float32)
        l1 = logit(np.clip(self.lr_c05_.predict_proba(X_tf)[:, 1], 1e-6, 1 - 1e-6))
        l2 = logit(np.clip(self.lr_c20_.predict_proba(X_tf)[:, 1], 1e-6, 1 - 1e-6))
        return np.column_stack([l1, l2, Z_svd]).astype(np.float32), X_tf


class FoldFeatureBundleFE4:
    """Menyiapkan seluruh representasi FE4 (sparse FS, native-cat, CatBoost, PyTorch, TF-IDF) dalam satu fold."""

    def __init__(self, top_k_ohe: int = 180):
        self.top_k_ohe = top_k_ohe

    def _fit_multi_te_and_freq(self, fe_tr: pd.DataFrame, y_tr: np.ndarray, fe_va: pd.DataFrame):
        gm = float(y_tr.mean())
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(
            fe_tr, y_tr, fe_tr["patient_nbr"].to_numpy()
        ))
        tr_cols, va_cols, names = [], [], []
        for smooth in (15.0, 80.0):
            for col in FE4_TE_COLS:
                s_tr, s_va = fe_tr[col], fe_va[col]
                oof = np.full(len(y_tr), gm, dtype=np.float32)
                for itr, iva in folds:
                    gm_in = float(y_tr[itr].mean())
                    st = pd.DataFrame({"k": s_tr.iloc[itr].to_numpy(), "y": y_tr[itr]}).groupby("k", sort=False)["y"].agg(["count", "mean"])
                    enc = (st["count"] * st["mean"] + smooth * gm_in) / (st["count"] + smooth)
                    oof[iva] = s_tr.iloc[iva].map(enc).fillna(gm_in).to_numpy(dtype=np.float32)
                st_f = pd.DataFrame({"k": s_tr.to_numpy(), "y": y_tr}).groupby("k", sort=False)["y"].agg(["count", "mean"])
                enc_f = (st_f["count"] * st_f["mean"] + smooth * gm) / (st_f["count"] + smooth)
                tr_cols.append(oof)
                va_cols.append(s_va.map(enc_f).fillna(gm).to_numpy(dtype=np.float32))
                names.append(f"te{int(smooth)}_{col}")

        # Frequency encoding strictly on train
        for col in FE4_FREQ_COLS:
            vc = fe_tr[col].value_counts()
            tr_cols.append(np.log1p(fe_tr[col].map(vc).fillna(0.0).to_numpy(dtype=np.float32)))
            va_cols.append(np.log1p(fe_va[col].map(vc).fillna(0.0).to_numpy(dtype=np.float32)))
            names.append(f"freq_{col}")

        return np.column_stack(tr_cols).astype(np.float32), np.column_stack(va_cols).astype(np.float32), names

    def fit_transform_pair(self, fe_tr: pd.DataFrame, y_tr: np.ndarray, fe_va: pd.DataFrame, *, sparse_only=False):
        non_num = set(
            ["encounter_id", "patient_nbr", "los_bin", "diag_1_grp", "diag_2_grp", "diag_3_grp",
             "diag_1_stem", "diag_2_stem", "diag_3_stem", "prev_dc_id", "prev_diag1_stem"]
            + RAW_CAT_OHE + FE4_TE_COLS
        )
        num_cols = [c for c in fe_tr.columns if c not in non_num]
        imp = SimpleImputer(strategy="median")
        num_tr = imp.fit_transform(fe_tr[num_cols].replace([np.inf, -np.inf], np.nan)).astype(np.float32)
        num_va = imp.transform(fe_va[num_cols].replace([np.inf, -np.inf], np.nan)).astype(np.float32)

        diag_enc = PositionInvariantDiagRiskEncoder()
        dr_tr = diag_enc.fit_transform(fe_tr, y_tr)
        dr_va = diag_enc.transform(fe_va)

        te_tr, te_va, te_names = self._fit_multi_te_and_freq(fe_tr, y_tr, fe_va)

        tf_enc = ClinicalTfidfOOFEncoder(n_svd=12)
        tf_tr_d, tf_tr_sp = tf_enc.fit_transform(fe_tr, y_tr)
        tf_va_d, tf_va_sp = tf_enc.transform(fe_va)

        dense_tr = np.hstack([num_tr, dr_tr, te_tr, tf_tr_d]).astype(np.float32)
        dense_va = np.hstack([num_va, dr_va, te_va, tf_va_d]).astype(np.float32)
        dense_names = num_cols + diag_enc.feature_names_ + te_names + tf_enc.feature_names_
        n_dense = dense_tr.shape[1]

        # Sparse OHE + Gain Feature Selection strictly on fold train
        ohe = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=True, dtype=np.float32)
        X_tr_full = sp.hstack([sp.csr_matrix(dense_tr), ohe.fit_transform(fe_tr[RAW_CAT_OHE])], format="csr")
        X_va_full = sp.hstack([sp.csr_matrix(dense_va), ohe.transform(fe_va[RAW_CAT_OHE])], format="csr")

        sel = GainFeatureSelector(n_dense=n_dense, top_k_ohe=self.top_k_ohe, random_state=SEED)
        X_tr_fs = sel.fit_transform(X_tr_full, y_tr)
        X_va_fs = sel.transform(X_va_full)
        if sparse_only:
            return {"X_tr_fs": X_tr_fs, "X_va_fs": X_va_fs}

        # DataFrame untuk CatBoost (compact 10 cats) & LightGBM Native Categorical (full 18 cats)
        cb_tr = pd.DataFrame(dense_tr, columns=dense_names)
        cb_va = pd.DataFrame(dense_va, columns=dense_names)
        for c in CB_COMPACT_CATS:
            cb_tr[c] = fe_tr[c].fillna("__MISSING__").astype(str).to_numpy()
            cb_va[c] = fe_va[c].fillna("__MISSING__").astype(str).to_numpy()

        lgb_cat_tr = pd.DataFrame(dense_tr, columns=dense_names)
        lgb_cat_va = pd.DataFrame(dense_va, columns=dense_names)
        for c in FE4_NATIVE_CATS:
            tr_vals = fe_tr[c].fillna("__MISSING__").astype(str).to_numpy()
            va_vals = fe_va[c].fillna("__MISSING__").astype(str).to_numpy()
            cats = pd.Index(pd.unique(tr_vals))
            lgb_cat_tr[c] = pd.Categorical(tr_vals, categories=cats)
            lgb_cat_va[c] = pd.Categorical(va_vals, categories=cats)

        # RankGauss numeric + integer category indices untuk PyTorch Tabular ResNet + Entity Embeddings
        qt = QuantileTransformer(n_quantiles=300, output_distribution="normal", subsample=20000, random_state=SEED)
        rg_tr = np.clip(qt.fit_transform(dense_tr), -5.0, 5.0).astype(np.float32)
        rg_va = np.clip(qt.transform(dense_va), -5.0, 5.0).astype(np.float32)

        emb_tr_list, emb_va_list, emb_cards = [], [], []
        for c in TORCH_EMB_CATS:
            vc = fe_tr[c].fillna("__MISSING__").astype(str).value_counts()
            valid = vc[vc >= 10].index.tolist()
            mapping = {v: i + 1 for i, v in enumerate(valid)}  # 0 = UNK/rare
            emb_tr_list.append(fe_tr[c].fillna("__MISSING__").astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))
            emb_va_list.append(fe_va[c].fillna("__MISSING__").astype(str).map(mapping).fillna(0).to_numpy(dtype=np.int64))
            emb_cards.append(len(valid) + 1)
        emb_tr = np.column_stack(emb_tr_list)
        emb_va = np.column_stack(emb_va_list)

        return {
            "X_tr_fs": X_tr_fs, "X_va_fs": X_va_fs,
            "cb_tr": cb_tr, "cb_va": cb_va, "cb_cats": CB_COMPACT_CATS,
            "lgb_cat_tr": lgb_cat_tr, "lgb_cat_va": lgb_cat_va, "lgb_cats": FE4_NATIVE_CATS,
            "rg_tr": rg_tr, "rg_va": rg_va,
            "emb_tr": emb_tr, "emb_va": emb_va, "emb_cards": emb_cards,
            "tf_tr_sp": tf_tr_sp, "tf_va_sp": tf_va_sp,
            "n_dense": n_dense, "n_selected": X_tr_fs.shape[1],
        }


class TabularResNetEE(nn.Module if nn is not None else object):
    """Residual MLP + Entity Embeddings (arsitektur non-tree sejati untuk keragaman ensemble)."""

    def __init__(self, n_num: int, emb_cards: list[int], hidden: int = 192, dropout: float = 0.25):
        if nn is None:
            raise ModuleNotFoundError("PyTorch is required to train TabularResNetEE")
        super().__init__()
        self.embs = nn.ModuleList([
            nn.Embedding(card, min(24, max(4, int(round(card ** 0.45 * 2))))) for card in emb_cards
        ])
        in_dim = n_num + sum(e.embedding_dim for e in self.embs)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, 1)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        h = self.in_proj(torch.cat([x_num, *e], dim=1))
        h = self.act(h + self.block1(h))
        h = self.act(h + self.block2(h))
        return self.head(h).squeeze(-1)


def fit_predict_torch_resnet(
    rg_tr: np.ndarray, emb_tr: np.ndarray, y_tr: np.ndarray, g_tr: np.ndarray,
    rg_va: np.ndarray, emb_va: np.ndarray, emb_cards: list[int],
    epochs: int = 14, batch_size: int = 512, seed: int = SEED,
) -> np.ndarray:
    """Latih PyTorch Tabular ResNet+EE dengan inner patient-grouped validation checkpoint (nol peeking)."""
    if torch is None:
        raise ModuleNotFoundError("PyTorch is required to train the Round 4 neural model")
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    itr, iva = next(inner.split(rg_tr, y_tr, g_tr))

    model = TabularResNetEE(rg_tr.shape[1], emb_cards, hidden=192, dropout=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    x_num_tr = torch.from_numpy(rg_tr[itr])
    x_cat_tr = torch.from_numpy(emb_tr[itr])
    y_t_tr = torch.from_numpy(y_tr[itr].astype(np.float32))

    x_num_iv = torch.from_numpy(rg_tr[iva])
    x_cat_iv = torch.from_numpy(emb_tr[iva])
    y_iv_np = y_tr[iva]

    best_loss, best_state = 1e9, None
    n_tr = len(itr)
    rng = np.random.default_rng(seed)

    for _ in range(epochs):
        model.train()
        perm = rng.permutation(n_tr)
        for s in range(0, n_tr, batch_size):
            idx = perm[s:s + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(x_num_tr[idx], x_cat_tr[idx])
            loss = loss_fn(logits, y_t_tr[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            iv_p = torch.sigmoid(model(x_num_iv, x_cat_iv)).numpy()
        ll = log_loss(y_iv_np, np.clip(iv_p, 1e-6, 1 - 1e-6))
        if ll < best_loss:
            best_loss = ll
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    preds = []
    with torch.no_grad():
        for s in range(0, len(rg_va), 2048):
            logits = model(torch.from_numpy(rg_va[s:s + 2048]), torch.from_numpy(emb_va[s:s + 2048]))
            preds.append(torch.sigmoid(logits).numpy())
    return np.concatenate(preds).astype(np.float64)


def fit_nonneg_logodds_stack(Z_tr: np.ndarray, y_tr: np.ndarray, Z_va: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Optimasi bobot non-negatif (w >= 0) + bias pada ruang log-odds untuk meminimalkan Log Loss."""
    m = Z_tr.shape[1]

    def obj(params):
        w, b = params[:m], params[m]
        p = expit(Z_tr @ w + b)
        p = np.clip(p, 1e-7, 1 - 1e-7)
        # Sedikit L2 untuk mencegah bobot ekstrem
        return float(-np.mean(y_tr * np.log(p) + (1 - y_tr) * np.log(1 - p)) + 1e-4 * np.sum(w ** 2))

    x0 = np.concatenate([np.full(m, 1.0 / m), [0.0]])
    bounds = [(0.0, 2.0)] * m + [(-2.0, 2.0)]
    res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds)
    w_opt, b_opt = res.x[:m], float(res.x[m])
    return expit(Z_va @ w_opt + b_opt), w_opt, b_opt


def fit_predict_leafwise(X_tr_fs, y_tr: np.ndarray, X_va_fs) -> np.ndarray:
    p_lgb_lw = []
    for sd in (SEED, SEED + 101):
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=700, learning_rate=0.015, num_leaves=45, max_depth=7,
            min_child_samples=130, subsample=0.82, subsample_freq=1, colsample_bytree=0.50,
            reg_alpha=1.0, reg_lambda=8.0, min_split_gain=0.10,
            random_state=sd, n_jobs=-1, verbose=-1,
        ).fit(X_tr_fs, y_tr)
        p_lgb_lw.append(m.predict_proba(X_va_fs)[:, 1])
    return np.mean(p_lgb_lw, axis=0)


def fit_predict_all_base_models(bundle: dict, y_tr: np.ndarray, g_tr: np.ndarray, verbose: bool = False) -> dict[str, np.ndarray]:
    """Latih 8 base model lintas 5 keluarga arsitektur pada 1 fold (nol intipan ke validasi/test)."""
    preds = {}
    X_tr_fs, X_va_fs = bundle["X_tr_fs"], bundle["X_va_fs"]

    def _log(msg: str, t_s: float):
        if verbose:
            print(f"    -> {msg} ({time.time()-t_s:.1f}s)", flush=True)

    # 1. LightGBM Leaf-Wise (2-seed ensemble untuk meredam varians pohon)
    tm = time.time()
    preds["LGB_LeafWise_FE4"] = fit_predict_leafwise(X_tr_fs, y_tr, X_va_fs)
    _log("LGB_LeafWise_FE4", tm)

    # 2. LightGBM Native Categorical Splits (Fisher-optimal pada 18 kategori kardinalitas tinggi)
    tm = time.time()
    p_lgb_cat = []
    for sd in (SEED + 7, SEED + 207):
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=700, learning_rate=0.015, num_leaves=31, max_depth=7,
            min_child_samples=120, cat_smooth=40.0, cat_l2=20.0,
            subsample=0.80, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=1.5, reg_lambda=12.0,
            random_state=sd, n_jobs=-1, verbose=-1,
        ).fit(bundle["lgb_cat_tr"], y_tr, categorical_feature=bundle["lgb_cats"])
        p_lgb_cat.append(m.predict_proba(bundle["lgb_cat_va"])[:, 1])
    preds["LGB_NativeCat_FE4"] = np.mean(p_lgb_cat, axis=0)
    _log("LGB_NativeCat_FE4", tm)

    # 3. LightGBM Extra-Trees (randomized split thresholds)
    tm = time.time()
    p_lgb_et = []
    for sd in (SEED + 13, SEED + 313):
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=1000, learning_rate=0.018, num_leaves=23,
            min_child_samples=110, extra_trees=True, subsample=0.80, subsample_freq=1,
            colsample_bytree=0.45, reg_alpha=2.5, reg_lambda=20.0,
            random_state=sd, n_jobs=-1, verbose=-1,
        ).fit(X_tr_fs, y_tr)
        p_lgb_et.append(m.predict_proba(X_va_fs)[:, 1])
    preds["LGB_ExtraTrees_FE4"] = np.mean(p_lgb_et, axis=0)
    _log("LGB_ExtraTrees_FE4", tm)

    # 4. XGBoost Hist Depth-Wise (2-seed ensemble)
    tm = time.time()
    p_xgb = []
    for sd in (SEED, SEED + 55):
        m = xgb.XGBClassifier(
            n_estimators=750, learning_rate=0.015, max_depth=5, min_child_weight=80,
            subsample=0.80, colsample_bytree=0.45, reg_alpha=2.0, reg_lambda=15.0,
            gamma=0.1, tree_method="hist", eval_metric="logloss",
            random_state=sd, n_jobs=-1,
        ).fit(X_tr_fs, y_tr)
        p_xgb.append(m.predict_proba(X_va_fs)[:, 1])
    preds["XGB_Hist_FE4"] = np.mean(p_xgb, axis=0)
    _log("XGB_Hist_FE4", tm)

    # 5. CatBoost Symmetric Oblivious Trees (depth=6, 10 native cats, max_ctr_complexity=1 karena interaksi pairwise sudah di-TE)
    tm = time.time()
    m_cb_sym = CatBoostClassifier(
        iterations=750, learning_rate=0.035, depth=6, l2_leaf_reg=8.0,
        random_strength=1.6, bagging_temperature=0.8, min_data_in_leaf=30,
        max_ctr_complexity=1, cat_features=bundle["cb_cats"],
        eval_metric="Logloss", random_seed=SEED, thread_count=-1,
        allow_writing_files=False, verbose=0,
    ).fit(bundle["cb_tr"], y_tr)
    preds["CB_Symmetric_FE4"] = m_cb_sym.predict_proba(bundle["cb_va"])[:, 1]
    _log("CB_Symmetric_FE4", tm)

    # 6. CatBoost Symmetric Depth-7 pada fitur dense FE4+TE+TFIDF (cepat & berbeda kedalaman/tanpa CTR noise)
    tm = time.time()
    n_d = bundle["n_dense"]
    m_cb_d7 = CatBoostClassifier(
        iterations=800, learning_rate=0.025, depth=7, l2_leaf_reg=15.0,
        random_strength=2.0, bagging_temperature=1.0,
        eval_metric="Logloss", random_seed=SEED + 19, thread_count=-1,
        allow_writing_files=False, verbose=0,
    ).fit(bundle["cb_tr"].iloc[:, :n_d], y_tr)
    preds["CB_DenseD7_FE4"] = m_cb_d7.predict_proba(bundle["cb_va"].iloc[:, :n_d])[:, 1]
    _log("CB_DenseD7_FE4", tm)

    # 7. PyTorch Tabular ResNet + Entity Embeddings (arsitektur neural non-tree)
    tm = time.time()
    preds["Torch_ResNet_EE_FE4"] = fit_predict_torch_resnet(
        bundle["rg_tr"], bundle["emb_tr"], y_tr, g_tr,
        bundle["rg_va"], bundle["emb_va"], bundle["emb_cards"],
        epochs=12, batch_size=1024, seed=SEED,
    )
    _log("Torch_ResNet_EE_FE4", tm)

    # 8. Multi-View Linear Model (RankGauss dense + TF-IDF klinis)
    tm = time.time()
    X_lin_tr = sp.hstack([sp.csr_matrix(bundle["rg_tr"]), bundle["tf_tr_sp"]], format="csr")
    X_lin_va = sp.hstack([sp.csr_matrix(bundle["rg_va"]), bundle["tf_va_sp"]], format="csr")
    m_lin = LogisticRegression(C=0.05, max_iter=400, solver="lbfgs", random_state=SEED).fit(X_lin_tr, y_tr)
    preds["TFIDF_RankGauss_LR"] = m_lin.predict_proba(X_lin_va)[:, 1]
    _log("TFIDF_RankGauss_LR", tm)

    return preds


def run_cv_stage(top_k_ohe: int = 180):
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_df, _, _, _, _ = load_cleaned_splits()
    verify_causality_unit_test(dev_df)

    y_dev = dev_df["y"].to_numpy(dtype=np.int32)
    g_dev = dev_df["patient_nbr"].to_numpy()
    X_dev = dev_df.drop(columns=["readmitted", "y"])

    # Exact same 5-fold StratifiedGroupKFold split as Round 3 for 100% apples-to-apples paired comparison!
    sgkf5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds5 = list(sgkf5.split(X_dev, y_dev, g_dev))
    for i, (tr_i, va_i) in enumerate(folds5, 1):
        assert len(set(g_dev[tr_i]) & set(g_dev[va_i])) == 0, f"Patient overlap fold {i}!"

    print(f"[R4-CV] Dev set: {len(y_dev):,} kunjungan, {dev_df['patient_nbr'].nunique():,} pasien unik. Test TIDAK disentuh.", flush=True)
    t_fb = time.time()
    fe_all = ClinicalFeatureBuilderFE4().transform(X_dev)
    print(f"[R4-CV] FE4 built in {time.time()-t_fb:.1f}s ({fe_all.shape[1]} raw+engineered cols).", flush=True)

    base_names = [
        "LGB_LeafWise_FE4", "LGB_NativeCat_FE4", "LGB_ExtraTrees_FE4", "XGB_Hist_FE4",
        "CB_Symmetric_FE4", "CB_DenseD7_FE4", "Torch_ResNet_EE_FE4", "TFIDF_RankGauss_LR",
    ]
    oof = {bn: np.zeros(len(y_dev), dtype=np.float64) for bn in base_names}

    for f_idx, (tr_i, va_i) in enumerate(folds5, 1):
        ckpt = OUT_DIR / f"fold_{f_idx}_preds.npz"
        if ckpt.exists():
            saved = np.load(ckpt)
            if all(bn in saved for bn in base_names) and len(saved[base_names[0]]) == len(va_i):
                for bn in base_names:
                    oof[bn][va_i] = saved[bn]
                print(f"  Fold {f_idx}/5 dimuat dari checkpoint ({ckpt.name}).", flush=True)
                continue

        tf = time.time()
        builder = FoldFeatureBundleFE4(top_k_ohe=top_k_ohe)
        bundle = builder.fit_transform_pair(fe_all.iloc[tr_i], y_dev[tr_i], fe_all.iloc[va_i])
        if f_idx == 1:
            print(f"  [Fold 1] Bundle siap ({time.time()-tf:.1f}s) | dense={bundle['n_dense']} sel={bundle['n_selected']}", flush=True)
        fold_preds = fit_predict_all_base_models(bundle, y_dev[tr_i], g_dev[tr_i], verbose=(f_idx == 1))
        np.savez_compressed(ckpt, **fold_preds)
        for bn in base_names:
            oof[bn][va_i] = fold_preds[bn]
        print(
            f"  Fold {f_idx}/5 selesai ({time.time()-tf:.1f}s) | dense={bundle['n_dense']} sel={bundle['n_selected']} | "
            f"LGB={compute_all_metrics(y_dev[va_i], fold_preds['LGB_LeafWise_FE4'], 0.155)['roc_auc']:.4f} "
            f"CB={compute_all_metrics(y_dev[va_i], fold_preds['CB_Symmetric_FE4'], 0.155)['roc_auc']:.4f} "
            f"XGB={compute_all_metrics(y_dev[va_i], fold_preds['XGB_Hist_FE4'], 0.155)['roc_auc']:.4f} "
            f"ResNet={compute_all_metrics(y_dev[va_i], fold_preds['Torch_ResNet_EE_FE4'], 0.155)['roc_auc']:.4f}",
            flush=True,
        )

    # --- Level-1 Meta-Learners (strictly nested OOF berbasis patient_nbr) ---
    Z_all = np.column_stack([logit(np.clip(oof[bn], 1e-6, 1 - 1e-6)) for bn in base_names])
    is_ret = fe_all["is_returning_patient"].to_numpy(dtype=np.float64).reshape(-1, 1)
    Z_gated = np.hstack([Z_all, is_ret, Z_all * is_ret])

    oof["Stack_LogReg_FE4"] = np.zeros(len(y_dev))
    oof["Stack_NonNeg_FE4"] = np.zeros(len(y_dev))
    oof["Stack_Gated_FE4"] = np.zeros(len(y_dev))
    oof["Stack_TopGBDT_NN_NonNeg"] = np.zeros(len(y_dev))

    nn_weights_folds = []
    lr_coefs_folds = []
    for tr_i, va_i in folds5:
        inner_cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Z_all[tr_i], y_dev[tr_i], g_dev[tr_i]))
        m_lr = LogisticRegressionCV(Cs=np.logspace(-3, 1, 15), cv=inner_cv, scoring="neg_log_loss", max_iter=1000).fit(Z_all[tr_i], y_dev[tr_i])
        oof["Stack_LogReg_FE4"][va_i] = m_lr.predict_proba(Z_all[va_i])[:, 1]
        lr_coefs_folds.append(m_lr.coef_[0].tolist())

        p_nn_va, w_nn, _ = fit_nonneg_logodds_stack(Z_all[tr_i], y_dev[tr_i], Z_all[va_i])
        oof["Stack_NonNeg_FE4"][va_i] = p_nn_va
        nn_weights_folds.append(w_nn.tolist())

        m_gt = LogisticRegressionCV(Cs=np.logspace(-3, 0.5, 15), cv=inner_cv, scoring="neg_log_loss", max_iter=1000).fit(Z_gated[tr_i], y_dev[tr_i])
        oof["Stack_Gated_FE4"][va_i] = m_gt.predict_proba(Z_gated[va_i])[:, 1]

        # Non-neg stack hanya pada 7 model non-linear terkuat (6 GBDT + PyTorch ResNet)
        p_sub_va, _, _ = fit_nonneg_logodds_stack(Z_all[tr_i, :7], y_dev[tr_i], Z_all[va_i, :7])
        oof["Stack_TopGBDT_NN_NonNeg"][va_i] = p_sub_va

    # Ringkasan 5-fold CV & pembandingan berpasangan dengan Putaran 3
    all_models = base_names + ["Stack_LogReg_FE4", "Stack_NonNeg_FE4", "Stack_Gated_FE4", "Stack_TopGBDT_NN_NonNeg"]
    cv_summary, cv_folds_detail = {}, {}

    print("\n=== PUTARAN 4 — 5-FOLD STRATIFIED GROUP CV (mean ± std, n=85,136) ===", flush=True)
    hdr = f"{'Model':24s} | {'Acc':13s} | {'Prec':13s} | {'Rec':13s} | {'F1':13s} | {'ROC-AUC':13s} | {'AP':13s} | {'Brier':13s} | {'LogLoss':13s}"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for name in all_models:
        rows, summ = evaluate_oof_with_nested_threshold(y_dev, oof[name], folds5, beta=1.0)
        cv_summary[name] = summ
        cv_folds_detail[name] = rows
        print(
            f"{name:24s} | "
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

    stack_cands = ["Stack_LogReg_FE4", "Stack_NonNeg_FE4", "Stack_Gated_FE4", "Stack_TopGBDT_NN_NonNeg"]
    best_r4 = min(stack_cands, key=lambda n: cv_summary[n]["log_loss"]["mean"])
    print(f"\nModel terbaik Putaran 4 (Log Loss CV terendah): {best_r4}", flush=True)
    print("Bobot Non-Negatif Rata-Rata (Log-Odds):", {bn: round(float(np.mean([w[i] for w in nn_weights_folds])), 4) for i, bn in enumerate(base_names)}, flush=True)

    # Bandingkan secara berpasangan (exact same 5 folds!) dengan pemenang Putaran 3
    r3_path = ROOT / "results" / "round3" / "cv_results.json"
    paired_vs_r3 = {}
    if r3_path.exists():
        r3_folds = json.loads(r3_path.read_text(encoding="utf-8"))["cv_folds_detail"]["Stack_LogReg_FE3"]
        r4_folds = cv_folds_detail[best_r4]
        print(f"\n=== SELISIH BERPASANGAN {best_r4} vs Putaran 3 (Stack_LogReg_FE3) LINTAS 5 FOLD ===", flush=True)
        for m in ("roc_auc", "ap", "f1", "brier", "log_loss"):
            d_arr = np.array([r4_folds[k][m] - r3_folds[k][m] for k in range(5)])
            better = int((d_arr < 0).sum()) if m in ("brier", "log_loss") else int((d_arr > 0).sum())
            paired_vs_r3[m] = {"mean_delta": float(d_arr.mean()), "std_delta": float(d_arr.std(ddof=1)), "folds_better": better}
            print(f"  {m:10s}: {d_arr.mean():+.5f} ± {d_arr.std(ddof=1):.5f} ({better}/5 fold membaik)", flush=True)

    triage_oof = clinical_threshold_profiles(y_dev, oof[best_r4])
    np.savez_compressed(OUT_DIR / "oof_predictions.npz", y_dev=y_dev, **{k: v for k, v in oof.items()})
    payload = {
        "n_dev_rows": int(len(y_dev)),
        "n_dev_patients": int(dev_df["patient_nbr"].nunique()),
        "n_folds": 5,
        "test_evaluated": False,
        "top_k_ohe": top_k_ohe,
        "base_learners": base_names,
        "selected_final_model": best_r4,
        "nonneg_mean_weights": {bn: float(np.mean([w[i] for w in nn_weights_folds])) for i, bn in enumerate(base_names)},
        "logreg_mean_coefs": {bn: float(np.mean([w[i] for w in lr_coefs_folds])) for i, bn in enumerate(base_names)},
        "cv_summary": cv_summary,
        "cv_folds_detail": cv_folds_detail,
        "paired_vs_round3": paired_vs_r3,
        "clinical_triage_oof": triage_oof,
        "locked_max_f1_thresholds": {n: float(select_best_fbeta_threshold(y_dev, oof[n], beta=1.0)) for n in all_models},
        "elapsed_seconds": float(time.time() - t0),
    }
    (OUT_DIR / "cv_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[R4-CV] Selesai dalam {time.time()-t0:.1f}s -> {OUT_DIR / 'cv_results.json'}", flush=True)


def run_locked_test_stage():
    t0 = time.time()
    cv_cfg = json.loads((OUT_DIR / "cv_results.json").read_text(encoding="utf-8"))
    oof_npz = np.load(OUT_DIR / "oof_predictions.npz")
    dev_df, test_df, _, _, _ = load_cleaned_splits()
    y_dev = dev_df["y"].to_numpy(dtype=np.int32)
    g_dev = dev_df["patient_nbr"].to_numpy()
    y_test = test_df["y"].to_numpy(dtype=np.int32)
    assert np.array_equal(y_dev, oof_npz["y_dev"])

    fb = ClinicalFeatureBuilderFE4()
    fe_dev = fb.transform(dev_df.drop(columns=["readmitted", "y"]))
    fe_test = fb.transform(test_df.drop(columns=["readmitted", "y"]))

    builder = FoldFeatureBundleFE4(top_k_ohe=cv_cfg["top_k_ohe"])
    bundle = builder.fit_transform_pair(fe_dev, y_dev, fe_test)
    test_probs = fit_predict_all_base_models(bundle, y_dev, g_dev)

    base_names = cv_cfg["base_learners"]
    Z_oof = np.column_stack([logit(np.clip(oof_npz[bn], 1e-6, 1 - 1e-6)) for bn in base_names])
    Z_test = np.column_stack([logit(np.clip(test_probs[bn], 1e-6, 1 - 1e-6)) for bn in base_names])

    meta_cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Z_oof, y_dev, g_dev))
    m_lr = LogisticRegressionCV(Cs=np.logspace(-3, 1, 15), cv=meta_cv, scoring="neg_log_loss", max_iter=1000).fit(Z_oof, y_dev)
    test_probs["Stack_LogReg_FE4"] = m_lr.predict_proba(Z_test)[:, 1]

    p_nn_te, w_nn, b_nn = fit_nonneg_logodds_stack(Z_oof, y_dev, Z_test)
    test_probs["Stack_NonNeg_FE4"] = p_nn_te

    is_ret_d = fe_dev["is_returning_patient"].to_numpy(dtype=np.float64).reshape(-1, 1)
    is_ret_t = fe_test["is_returning_patient"].to_numpy(dtype=np.float64).reshape(-1, 1)
    m_gt = LogisticRegressionCV(Cs=np.logspace(-3, 0.5, 15), cv=meta_cv, scoring="neg_log_loss", max_iter=1000).fit(
        np.hstack([Z_oof, is_ret_d, Z_oof * is_ret_d]), y_dev
    )
    test_probs["Stack_Gated_FE4"] = m_gt.predict_proba(np.hstack([Z_test, is_ret_t, Z_test * is_ret_t]))[:, 1]

    p_sub_te, _, _ = fit_nonneg_logodds_stack(Z_oof[:, :7], y_dev, Z_test[:, :7])
    test_probs["Stack_TopGBDT_NN_NonNeg"] = p_sub_te

    locked_thrs = cv_cfg["locked_max_f1_thresholds"]
    test_metrics = {}
    print("\n=== PUTARAN 4 — LOCKED TEST EVALUATION (n=14,978, ambang terkunci dari CV) ===", flush=True)
    for name, probs in test_probs.items():
        m = compute_all_metrics(y_test, probs, locked_thrs[name])
        test_metrics[name] = m
        print(
            f"{name:24s} thr={locked_thrs[name]:.3f} | Acc={m['accuracy']:.4f} P={m['precision']:.4f} "
            f"R={m['recall']:.4f} F1={m['f1']:.4f} AUC={m['roc_auc']:.4f} AP={m['ap']:.4f} "
            f"Brier={m['brier']:.4f} LL={m['log_loss']:.4f} ECE={m['ece']:.4f}",
            flush=True,
        )

    best_name = cv_cfg["selected_final_model"]
    triage_test = clinical_threshold_profiles(y_test, test_probs[best_name], fit_y=y_dev, fit_probs=oof_npz[best_name])
    out = {
        "selected_final_model": best_name,
        "nonneg_weights_full_dev": {bn: float(w) for bn, w in zip(base_names, w_nn)},
        "nonneg_bias_full_dev": float(b_nn),
        "adaptive_bias_note": "Set uji telah dievaluasi pada Week 12, Putaran 2, Putaran 3, dan Putaran 4; CV 5-fold adalah acuan utama bebas bias adaptif.",
        "test_metrics": test_metrics,
        "clinical_triage_test": triage_test,
        "elapsed_seconds": float(time.time() - t0),
    }
    (OUT_DIR / "test_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[R4-TEST] Selesai dalam {time.time()-t0:.1f}s -> {OUT_DIR / 'test_results.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["cv", "test"], default="cv")
    parser.add_argument("--top-k-ohe", type=int, default=180)
    args = parser.parse_args()
    if args.stage == "cv":
        run_cv_stage(top_k_ohe=args.top_k_ohe)
    else:
        run_locked_test_stage()


if __name__ == "__main__":
    main()
