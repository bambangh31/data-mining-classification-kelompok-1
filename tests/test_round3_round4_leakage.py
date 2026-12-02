"""Unit tests anti-kebocoran dan audit kausalitas untuk pipeline Putaran 3 & Putaran 4."""

import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts.uci_round3_pipeline import (
    ALL_23_MEDS,
    RAW_NUMERIC,
    ClinicalFeatureBuilder,
    GainFeatureSelector,
    GroupOOFTargetEncoder,
    HybridClinicalPreprocessor,
    load_cleaned_splits,
)
from scripts.uci_round4_push import (
    ClinicalFeatureBuilderFE4,
    PositionInvariantDiagRiskEncoder,
    verify_causality_unit_test,
)


def _synthetic_encounters(n_patients: int = 30, visits_per_patient: int = 4, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    rows = []
    enc_id = 1000
    for p in range(n_patients):
        for v in range(visits_per_patient):
            enc_id += int(rng.integers(50, 5000))
            row = {
                "encounter_id": enc_id,
                "patient_nbr": p + 1,
                "race": rng.choice(["Caucasian", "AfricanAmerican", "Hispanic"]),
                "gender": rng.choice(["Male", "Female"]),
                "age": rng.choice(["[40-50)", "[50-60)", "[60-70)", "[70-80)"]),
                "admission_type_id": rng.choice(["1", "2", "3"]),
                "discharge_disposition_id": rng.choice(["1", "3", "6", "22"]),
                "admission_source_id": rng.choice(["1", "7"]),
                "payer_code": rng.choice(["MC", "HM", "BC"]),
                "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", "Emergency/Trauma"]),
                "diag_1": rng.choice(["250.8", "428", "414", "585", "707"]),
                "diag_2": rng.choice(["401", "428", "276", "250.02"]),
                "diag_3": rng.choice(["250", "403", "584", "V58"]),
                "max_glu_serum": rng.choice(["None", "Norm", ">200", ">300"]),
                "A1Cresult": rng.choice(["None", "Norm", ">7", ">8"]),
                "change": rng.choice(["No", "Ch"]),
                "diabetesMed": rng.choice(["Yes", "No"]),
                "time_in_hospital": float(rng.integers(1, 14)),
                "num_lab_procedures": float(rng.integers(1, 90)),
                "num_procedures": float(rng.integers(0, 6)),
                "num_medications": float(rng.integers(1, 35)),
                "number_outpatient": float(rng.integers(0, 4)),
                "number_emergency": float(rng.integers(0, 4)),
                "number_inpatient": float(v + rng.integers(0, 2)),
                "number_diagnoses": float(rng.integers(3, 10)),
            }
            for m in ALL_23_MEDS:
                row[m] = rng.choice(["No", "Steady", "Up", "Down"], p=[0.85, 0.08, 0.04, 0.03])
            rows.append(row)
    df = pd.DataFrame(rows)
    y = rng.binomial(1, 0.25, size=len(df)).astype(np.int32)
    return df, y


class Round3And4LeakageTests(unittest.TestCase):
    def test_fe3_and_fe4_strictly_causal_under_future_removal(self):
        df, _ = _synthetic_encounters(n_patients=25, visits_per_patient=4, seed=7)
        last_enc = df.groupby("patient_nbr")["encounter_id"].transform("max")
        df_trunc = df.loc[df["encounter_id"] < last_enc].copy()

        for builder in (ClinicalFeatureBuilder(feature_set="fe3"), ClinicalFeatureBuilderFE4()):
            full_fe = builder.transform(df).set_index("encounter_id")
            trunc_fe = builder.transform(df_trunc).set_index("encounter_id")
            aligned = full_fe.loc[trunc_fe.index]
            for col in trunc_fe.columns:
                a, b = aligned[col], trunc_fe[col]
                if np.issubdtype(a.dtype, np.number):
                    np.testing.assert_allclose(a.to_numpy(dtype=float), b.to_numpy(dtype=float), equal_nan=True)
                else:
                    self.assertTrue(a.astype(str).equals(b.astype(str)), f"Future leak in {col}")

    def test_group_oof_target_encoder_blocks_same_patient_leakage(self):
        df, y = _synthetic_encounters(n_patients=25, visits_per_patient=3, seed=11)
        p1_mask = df["patient_nbr"].to_numpy() == 1
        # Beri kategori unik & target 100% positif khusus pasien 1.
        # Jika bebas kebocoran OOF pasien, encoding OOF pasien 1 HARUS sama dengan global mean fold train lain
        # (bukan ditarik mendekati 1,0 oleh label pasien 1 sendiri!).
        df.loc[p1_mask, "diag_1"] = "UNIQUE_ONLY_P1"
        y = y.copy()
        y[p1_mask] = 1
        fe = ClinicalFeatureBuilder(feature_set="fe3").transform(df)
        enc = GroupOOFTargetEncoder(cols=["diag_1", "discharge_disposition_id"], smooth=1.0, n_splits=5, random_state=42)
        out = enc.fit_transform(fe, y)
        # Dengan smooth=1.0 dan 3 baris positif, jika bocor nilainya akan (3*1 + 1*gm)/4 > 0,80;
        # tanpa kebocoran nilainya harus tepat global mean fold train (~0,25 < 0,45) dan identik untuk semua baris p1.
        p1_vals = out[p1_mask, 0]
        self.assertLess(float(p1_vals.max()), 0.45)
        np.testing.assert_allclose(p1_vals, p1_vals[0], atol=1e-12)

    def test_position_invariant_diag_risk_blocks_same_patient_leakage(self):
        df, y = _synthetic_encounters(n_patients=25, visits_per_patient=3, seed=19)
        p1_mask = df["patient_nbr"].to_numpy() == 1
        df.loc[p1_mask, ["diag_1", "diag_2", "diag_3"]] = "99999"
        y = y.copy()
        y[p1_mask] = 1
        fe = ClinicalFeatureBuilderFE4().transform(df)
        enc = PositionInvariantDiagRiskEncoder(smooth_stem=1.0, smooth_exact=1.0, n_splits=5)
        out = enc.fit_transform(fe, y)
        # Kolom 0 adalah diag_stem_risk_max; jika bebas kebocoran OOF pasien, tidak boleh ditarik ke 1,0!
        p1_max_risk = out[p1_mask, 0]
        self.assertLess(float(p1_max_risk.max()), 0.45)
        np.testing.assert_allclose(p1_max_risk, p1_max_risk[0], atol=1e-6)

    def test_hybrid_preprocessor_and_selector_fit_on_train_only(self):
        df, y = _synthetic_encounters(n_patients=30, visits_per_patient=3, seed=23)
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
        tr_i, va_i = next(sgkf.split(df, y, df["patient_nbr"]))
        self.assertFalse(set(df.iloc[tr_i]["patient_nbr"]) & set(df.iloc[va_i]["patient_nbr"]))

        prep = HybridClinicalPreprocessor(feature_set="fe3", use_ohe=True, ohe_min_freq=2, output_mode="sparse")
        X_tr = prep.fit_transform(df.iloc[tr_i], y[tr_i])
        X_va = prep.transform(df.iloc[va_i])
        self.assertEqual(X_tr.shape[1], X_va.shape[1])
        self.assertTrue(np.isfinite(X_tr.data).all())
        self.assertTrue(np.isfinite(X_va.data).all())

        sel = GainFeatureSelector(n_dense=prep.n_dense_, top_k_ohe=10, random_state=42)
        X_tr_s = sel.fit_transform(X_tr, y[tr_i])
        X_va_s = sel.transform(X_va)
        self.assertEqual(X_tr_s.shape[1], X_va_s.shape[1])
        self.assertLessEqual(X_tr_s.shape[1], X_tr.shape[1])

    def test_real_uci_splits_zero_overlap_and_fe4_causality(self):
        dev_df, test_df, _, _, _ = load_cleaned_splits()
        self.assertEqual(len(set(dev_df["patient_nbr"]) & set(test_df["patient_nbr"])), 0)
        verify_causality_unit_test(dev_df)


if __name__ == "__main__":
    unittest.main()
