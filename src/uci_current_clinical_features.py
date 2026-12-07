"""Test audit-friendly clinical encounter summaries on the current weighted models."""

import argparse

import numpy as np
import pandas as pd

from src.uci_current_feature_interactions import run_feature_groups
from src.uci_feature_experiments import _icd9_group, build_engineered_feature_groups
from src.uci_history_additions import MODELS
from src.uci_push_performance import OUTPUT_DIR

OUTPUT = OUTPUT_DIR / "current_clinical_features"
LACE_OUTPUT = OUTPUT_DIR / "lace_proxy_ablation"
LACE_COLUMN = "fe_lace_proxy_score"
LACE_VARIANTS = {
    "tambah_lace_proxy": (
        "Tambah satu skor gabungan dari lima kolom, sesuai definisi FE5 sebelumnya",
        [LACE_COLUMN],
    ),
}
HYPERTENSION_OUTPUT = OUTPUT_DIR / "hypertension_indicator"
HYPERTENSION_COLUMN = "clinical_hypertension_recorded"
HYPERTENSION_VARIANTS = {
    "tambah_hipertensi": ("Tambah indikator adanya kode hipertensi ICD-9-CM 401–405", [HYPERTENSION_COLUMN]),
}
DIAGNOSES = ["diag_1", "diag_2", "diag_3"]
VARIANTS = {
    "variasi_diagnosis": (
        "Tambah jumlah kode dan kelompok diagnosis berbeda, selisih total diagnosis, dan pengulangan kelompok utama",
        ["clinical_distinct_codes", "clinical_distinct_groups", "clinical_diagnoses_outside_slots",
         "clinical_secondary_matches_primary"],
    ),
    "intensitas_perawatan": (
        "Tambah rasio pemeriksaan, tindakan, dan obat per diagnosis, serta jumlah hasil glikemik tercatat",
        ["clinical_labs_per_diagnosis", "clinical_procedures_per_diagnosis", "clinical_medications_per_diagnosis",
         "clinical_glucose_results_recorded"],
    ),
}


def build_clinical_features(frame, _history):
    codes = frame[DIAGNOSES].replace({"?": np.nan, "": np.nan})
    groups = codes.apply(_icd9_group).where(codes.notna())
    primary = groups[DIAGNOSES[0]]
    secondary = groups[DIAGNOSES[1:]]
    repeats_primary = secondary.eq(primary, axis=0).any(axis=1)
    comparable = primary.notna() & secondary.notna().any(axis=1)

    n_diagnoses = frame["number_diagnoses"]
    denominator = n_diagnoses.where(n_diagnoses.gt(0))
    tests = frame[["A1Cresult", "max_glu_serum"]].replace({"None": np.nan, "?": np.nan, "": np.nan})
    return pd.DataFrame({
        "clinical_distinct_codes": codes.nunique(axis=1),
        "clinical_distinct_groups": groups.nunique(axis=1),
        "clinical_diagnoses_outside_slots": (n_diagnoses - codes.notna().sum(axis=1)).clip(lower=0),
        "clinical_secondary_matches_primary": repeats_primary.astype(float).where(comparable),
        "clinical_labs_per_diagnosis": frame["num_lab_procedures"] / denominator,
        "clinical_procedures_per_diagnosis": frame["num_procedures"] / denominator,
        "clinical_medications_per_diagnosis": frame["num_medications"] / denominator,
        "clinical_glucose_results_recorded": tests.notna().sum(axis=1),
    }, index=frame.index)


def build_lace_proxy(frame, _history):
    return build_engineered_feature_groups(frame)["FE5_utilization_lace_interaction"][[LACE_COLUMN]]


def build_hypertension_indicator(frame, _history):
    matches = frame[DIAGNOSES].apply(
        lambda codes: codes.astype("string").str.strip().str.fullmatch(r"40[1-5](?:\.\d{1,2})?", na=False)
    )
    return matches.any(axis=1).astype(np.int8).to_frame(HYPERTENSION_COLUMN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    feature = parser.add_mutually_exclusive_group()
    feature.add_argument("--lace-only", action="store_true", help="Test only the existing five-input LACE proxy score.")
    feature.add_argument("--hypertension-only", action="store_true", help="Test only the ICD-9-CM hypertension indicator.")
    args = parser.parse_args()
    if args.lace_only:
        run_feature_groups(args.model, args.workers, LACE_OUTPUT, LACE_VARIANTS, build_lace_proxy)
    elif args.hypertension_only:
        run_feature_groups(args.model, args.workers, HYPERTENSION_OUTPUT, HYPERTENSION_VARIANTS, build_hypertension_indicator)
    else:
        run_feature_groups(args.model, args.workers, OUTPUT, VARIANTS, build_clinical_features)


if __name__ == "__main__":
    main()
