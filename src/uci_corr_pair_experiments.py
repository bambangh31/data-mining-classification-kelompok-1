"""Eksperimen lanjutan berbasis matriks korelasi 16x16:
uji penghapusan redundansi (diabetesMed <-> insulin, V=0.5802) dan
penggabungan pasangan berkorelasi tertinggi menjadi fitur interaksi klinis.
Evaluasi pada set validasi (3-fold OOF threshold pada train, 0 overlap pasien).
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src.uci_feature_experiments import (
    OUTPUT_DIR,
    _icd9_group,
    build_engineered_feature_groups,
    eval_catboost_oof,
    eval_lightgbm_oof,
    load_data,
)


def build_corr_interactions(df: pd.DataFrame) -> pd.DataFrame:
    d1_grp = _icd9_group(df["diag_1"]).astype(str)
    proc_bin = pd.cut(df["num_procedures"].fillna(0), bins=[-1, 0, 2, np.inf], labels=["0", "1_2", "3plus"]).astype(str)
    los_bin = pd.cut(df["time_in_hospital"].fillna(1), bins=[0, 3, 7, np.inf], labels=["short_1_3", "med_4_7", "long_8plus"]).astype(str)
    inpt_bin = pd.cut(df["number_inpatient"].fillna(0), bins=[-1, 0, 1, np.inf], labels=["0", "1", "2plus"]).astype(str)

    # Gabungan diabetesMed + insulin + metformin (pasangan berkorelasi 0.5802 & 0.2721)
    dm = df["diabetesMed"].fillna("No").astype(str)
    ins = df["insulin"].fillna("No").astype(str)
    met = df["metformin"].fillna("No").astype(str)
    therapy = np.where(
        dm == "No",
        "no_dm_med",
        np.where(
            ins.isin(["Up", "Down"]),
            np.where(met != "No", "insulin_titrated_plus_met", "insulin_titrated_only"),
            np.where(
                ins == "Steady",
                np.where(met != "No", "insulin_steady_plus_met", "insulin_steady_only"),
                np.where(met != "No", "oral_with_metformin", "oral_other_only"),
            ),
        ),
    )

    return pd.DataFrame({
        "fe_therapy_profile": pd.Series(therapy, index=df.index, dtype="object"),
        "fe_diag1_x_proc": d1_grp + "__" + proc_bin,
        "fe_diag1_x_los": d1_grp + "__" + los_bin,
        "fe_inpatient_x_diag1": inpt_bin + "__" + d1_grp,
    }, index=df.index)


def main():
    splits, _ = load_data()
    tr_df, y_tr, grp_tr = splits["train"]["df"], splits["train"]["y"], splits["train"]["groups"]
    va_df, y_va = splits["validation"]["df"], splits["validation"]["y"]

    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    kept = summary["kept_features_stage2"]
    best_fe = summary["best_fe_groups"]

    fe_tr = build_engineered_feature_groups(tr_df)
    fe_va = build_engineered_feature_groups(va_df)
    tr_c5 = pd.concat([tr_df[kept], *(fe_tr[g] for g in best_fe)], axis=1)
    va_c5 = pd.concat([va_df[kept], *(fe_va[g] for g in best_fe)], axis=1)

    int_tr = build_corr_interactions(tr_df)
    int_va = build_corr_interactions(va_df)

    variants = [
        ("V0_C5_Baseline", "C5 (16 fitur + FE1–FE3, 34 fitur)", tr_c5, va_c5),
        ("V1_Drop_diabetesMed", "Hapus diabetesMed (uji redundansi V=0,5802 dgn insulin)", tr_c5.drop(columns=["diabetesMed"]), va_c5.drop(columns=["diabetesMed"])),
        ("V2_Add_therapy_profile", "Tambah fe_therapy_profile (gabung diabetesMed+insulin+metformin)", pd.concat([tr_c5, int_tr[["fe_therapy_profile"]]], axis=1), pd.concat([va_c5, int_va[["fe_therapy_profile"]]], axis=1)),
        ("V3_Replace_dm_with_therapy", "Ganti diabetesMed dengan fe_therapy_profile", pd.concat([tr_c5.drop(columns=["diabetesMed"]), int_tr[["fe_therapy_profile"]]], axis=1), pd.concat([va_c5.drop(columns=["diabetesMed"]), int_va[["fe_therapy_profile"]]], axis=1)),
        ("V4_Add_diag1_x_proc", "Tambah fe_diag1_x_proc (gabung diag_1 x num_procedures, V=0,3148)", pd.concat([tr_c5, int_tr[["fe_diag1_x_proc"]]], axis=1), pd.concat([va_c5, int_va[["fe_diag1_x_proc"]]], axis=1)),
        ("V5_Add_diag1_x_los", "Tambah fe_diag1_x_los (gabung diag_1 x time_in_hospital, V=0,2245)", pd.concat([tr_c5, int_tr[["fe_diag1_x_los"]]], axis=1), pd.concat([va_c5, int_va[["fe_diag1_x_los"]]], axis=1)),
        ("V6_Add_inpatient_x_diag1", "Tambah fe_inpatient_x_diag1 (gabung number_inpatient x diag_1, V=0,1957)", pd.concat([tr_c5, int_tr[["fe_inpatient_x_diag1"]]], axis=1), pd.concat([va_c5, int_va[["fe_inpatient_x_diag1"]]], axis=1)),
        ("V7_Add_All4_CorrPairs", "Tambah seluruh 4 fitur interaksi pasangan berkorelasi", pd.concat([tr_c5, int_tr], axis=1), pd.concat([va_c5, int_va], axis=1)),
    ]

    rows = []
    print("=== Uji Pasangan Berkorelasi & Redundansi (LightGBM, Validasi) ===", flush=True)
    base_auc, base_f1 = None, None
    best_name, best_pair = None, None
    best_score = -1.0

    for name, desc, xtr, xva in variants:
        r = eval_lightgbm_oof(xtr, y_tr, grp_tr, xva, y_va)
        if base_auc is None:
            base_auc, base_f1 = r["roc_auc"], r["f1"]
        rows.append({"model": "LightGBM", "variant": name, "kegiatan": desc, **r})
        print(
            f"  {name:27s} ({xtr.shape[1]:2d} fitur): Acc={r['accuracy']:.4f}, F1={r['f1']:.4f} ({r['f1']-base_f1:+.4f}), "
            f"AUC={r['roc_auc']:.4f} ({r['roc_auc']-base_auc:+.4f}), AP={r['average_precision']:.4f}",
            flush=True,
        )
        if name != "V0_C5_Baseline" and r["roc_auc"] > best_score:
            best_score = r["roc_auc"]
            best_name = name
            best_pair = (desc, xtr, xva)

    # Uji juga varian terbaik vs baseline C5 di CatBoost
    print(f"\n=== Verifikasi di CatBoost: V0_C5_Baseline vs {best_name} ===", flush=True)
    for name, desc, xtr, xva in [("V0_C5_Baseline", "C5 (16 fitur + FE1–FE3, 34 fitur)", tr_c5, va_c5), (best_name, best_pair[0], best_pair[1], best_pair[2])]:
        r = eval_catboost_oof(xtr, y_tr, grp_tr, xva, y_va)
        rows.append({"model": "CatBoost", "variant": name, "kegiatan": desc, **r})
        print(
            f"  CatBoost {name:24s}: Acc={r['accuracy']:.4f}, F1={r['f1']:.4f}, AUC={r['roc_auc']:.4f}, AP={r['average_precision']:.4f}",
            flush=True,
        )

    out_path = OUTPUT_DIR / "tahap3b_correlated_pairs.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("\nDisimpan ke:", out_path, flush=True)


if __name__ == "__main__":
    main()
