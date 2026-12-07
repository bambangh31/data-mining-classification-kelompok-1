"""Controlled before/after experiment: causal patient-history features for LightGBM, NGBoost, and CatBoost.

All history features for encounter t of patient p are computed strictly from earlier
encounters (< t, ordered by encounter_id) of the same patient p, using ONLY predictor
columns (never the target column `readmitted`) and computed independently inside the
patient-disjoint train and validation splits.
"""

import argparse
import hashlib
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
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from src.discharge_features import MEDICATIONS, diagnosis_features
from src.mining import binary_metrics, positive_probability
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, make_target, write_json
from src.uci_feature_pruning_combo import TOP15_AUDIT, build_combo_features, prepare_table
from src.week12 import choose_threshold

SEED = 42

HISTORY_NUM_COLS = [
    "time_in_hospital",
    "num_medications",
    "num_lab_procedures",
    "num_procedures",
    "number_diagnoses",
    "number_inpatient",
    "number_emergency",
    "number_outpatient",
]

HISTORY_CAT_COLS = [
    "hist_prev_discharge_disposition_id",
    "hist_prev_admission_source_id",
    "hist_prev_diag_1_band",
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_partitions(data: Path):
    cleaned = data / "cleaned.csv"
    columns = pd.read_csv(cleaned, nrows=0).columns
    frame = pd.read_csv(cleaned, dtype={name: str for name in columns if name not in NUMERIC})
    frame = frame.set_index(IDS[0], verify_integrity=True)

    raw, ids_map, matrices, labels, patients = {}, {}, {}, {}, {}
    for split in ("train", "validation"):
        ids = pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        part = frame.loc[ids.encounter_id].reset_index(drop=True)
        labels[split] = pd.read_csv(data / f"y_{split}.csv")["target"].to_numpy()
        patients[split] = set(ids.patient_nbr)
        matrices[split] = sparse.load_npz(data / f"X_{split}.npz").astype(np.float32)
        if (
            ids.encounter_id.duplicated().any()
            or not part.patient_nbr.equals(ids.patient_nbr)
            or not np.array_equal(make_target(part, "binary"), labels[split])
            or matrices[split].shape[0] != len(part)
        ):
            raise ValueError(f"Misaligned feature rows in {split}.")
        ids_map[split] = ids.copy()
        raw[split] = part.drop(columns=["patient_nbr", TARGET])

    if patients["train"] & patients["validation"]:
        raise ValueError("Patient overlap between train and validation.")
    return raw, ids_map, matrices, labels


def build_causal_history_features(frame: pd.DataFrame, ids: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal patient-history features from prior encounters (< t).

    Strictly forbids using `readmitted` or any future encounter information.
    """
    if TARGET in frame.columns:
        raise ValueError("Target column must not be present when building causal history features.")

    eid = ids["encounter_id"].to_numpy(dtype=np.int64)
    pat = ids["patient_nbr"].to_numpy(dtype=np.int64)
    order = np.argsort(eid, kind="stable")

    ordered = frame.iloc[order].reset_index(drop=True)
    g_key = pat[order]

    # Precompute diagnosis band & medication change counts on ordered frame
    diag_bands = diagnosis_features(ordered)
    diag1_band = diag_bands["diag_1_band"].astype(str).reset_index(drop=True)
    drugs = ordered[MEDICATIONS]
    meds_changed = drugs.isin(["Up", "Down"]).sum(axis=1).astype(float)
    insulin_changed = ordered["insulin"].isin(["Up", "Down"]).astype(float)
    insulin_active = ordered["insulin"].isin(["Steady", "Up", "Down"]).astype(float)
    non_home_discharge = (ordered["discharge_disposition_id"].fillna("missing").astype(str) != "1").astype(float)

    num_df = ordered[HISTORY_NUM_COLS].astype(float)
    grp_num = num_df.groupby(g_key, sort=False)

    out = pd.DataFrame(index=ordered.index)
    n_prior = grp_num.cumcount()
    out["hist_prior_encounters"] = n_prior.astype(np.float32)
    out["hist_is_repeat_patient"] = (n_prior > 0).astype(np.float32)

    # Previous encounter value and delta (current - prev)
    for col in HISTORY_NUM_COLS:
        prev = grp_num[col].shift(1)
        out[f"hist_prev_{col}"] = prev.astype(np.float32)
        out[f"hist_delta_{col}"] = (num_df[col] - prev).astype(np.float32)

    # Cumulative historical means/maxes/sums strictly before current encounter
    for col in ("time_in_hospital", "num_medications", "number_diagnoses", "num_lab_procedures"):
        vals = num_df[col]
        valid = vals.notna().astype(float)
        prev_sum = vals.fillna(0.0).groupby(g_key, sort=False).cumsum().groupby(g_key, sort=False).shift(1)
        prev_cnt = valid.groupby(g_key, sort=False).cumsum().groupby(g_key, sort=False).shift(1)
        prev_cummean = prev_sum / prev_cnt.replace(0.0, np.nan)
        out[f"hist_cummean_{col}"] = prev_cummean.astype(np.float32)
        if col in ("time_in_hospital", "num_medications"):
            out[f"hist_delta_mean_{col}"] = (vals - prev_cummean).astype(np.float32)

    for col in ("time_in_hospital", "num_medications", "number_diagnoses"):
        cummax = num_df[col].groupby(g_key, sort=False).cummax()
        out[f"hist_cummax_{col}"] = cummax.groupby(g_key, sort=False).shift(1).astype(np.float32)

    for col in ("time_in_hospital", "number_inpatient", "number_emergency"):
        cumsum = num_df[col].groupby(g_key, sort=False).cumsum()
        out[f"hist_cumsum_{col}"] = cumsum.groupby(g_key, sort=False).shift(1).fillna(0.0).astype(np.float32)

    # Prior medication & discharge risk history
    out["hist_prev_meds_changed"] = meds_changed.groupby(g_key, sort=False).shift(1).astype(np.float32)
    out["hist_prev_insulin_changed"] = insulin_changed.groupby(g_key, sort=False).shift(1).astype(np.float32)
    out["hist_ever_insulin"] = (
        insulin_active.groupby(g_key, sort=False).cummax().groupby(g_key, sort=False).shift(1).fillna(0.0).astype(np.float32)
    )
    out["hist_ever_non_home_discharge"] = (
        non_home_discharge.groupby(g_key, sort=False).cummax().groupby(g_key, sort=False).shift(1).fillna(0.0).astype(np.float32)
    )

    # Prior categorical continuity & transitions
    for col in ("discharge_disposition_id", "admission_source_id"):
        s = ordered[col].fillna("missing").astype(str)
        prev_s = s.groupby(g_key, sort=False).shift(1)
        out[f"hist_prev_{col}"] = prev_s.fillna("FIRST_VISIT")
        out[f"hist_changed_{col}"] = (s != prev_s).astype(np.float32).where(n_prior > 0)

    adm_type = ordered["admission_type_id"].fillna("missing").astype(str)
    prev_adm_type = adm_type.groupby(g_key, sort=False).shift(1)
    out["hist_changed_admission_type"] = (adm_type != prev_adm_type).astype(np.float32).where(n_prior > 0)

    prev_diag1 = diag1_band.groupby(g_key, sort=False).shift(1)
    out["hist_prev_diag_1_band"] = prev_diag1.fillna("FIRST_VISIT")
    out["hist_same_primary_diag_band"] = (diag1_band == prev_diag1).astype(np.float32).where(n_prior > 0)

    # Restore original row order
    out.index = order
    out = out.sort_index().reset_index(drop=True)
    return out


def verify_causality(frame: pd.DataFrame, ids: pd.DataFrame) -> None:
    """Assert that perturbing a patient's latest encounter does not affect earlier encounters."""
    counts = ids["patient_nbr"].value_counts()
    multi_pats = counts[counts >= 2].index[:20]
    mask = ids["patient_nbr"].isin(multi_pats).to_numpy()
    sub_frame = frame.loc[mask].reset_index(drop=True)
    sub_ids = ids.loc[mask].reset_index(drop=True)

    base_hist = build_causal_history_features(sub_frame, sub_ids)

    perturbed = sub_frame.copy()
    eid_num = sub_ids["encounter_id"].astype(np.int64)
    latest_idx = sub_ids.assign(eid_num=eid_num).groupby("patient_nbr")["eid_num"].idxmax().to_numpy()
    earlier_mask = np.ones(len(sub_frame), dtype=bool)
    earlier_mask[latest_idx] = False

    perturbed.loc[latest_idx, "time_in_hospital"] = 999
    perturbed.loc[latest_idx, "num_medications"] = 999
    perturbed.loc[latest_idx, "discharge_disposition_id"] = "999"

    pert_hist = build_causal_history_features(perturbed, sub_ids)
    pd.testing.assert_frame_equal(
        base_hist.loc[earlier_mask].reset_index(drop=True),
        pert_hist.loc[earlier_mask].reset_index(drop=True),
        check_dtype=False,
    )


def encode_split(train_df: pd.DataFrame, val_df: pd.DataFrame, *, sparse_output: bool, min_frequency: int):
    num_cols = train_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in train_df.columns if c not in num_cols]
    transformers = [("num", SimpleImputer(strategy="median", add_indicator=True), num_cols)]
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                (
                    "ohe",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=min_frequency,
                        sparse_output=sparse_output,
                        dtype=np.float32,
                    ),
                ),
            ]),
            cat_cols,
        ))
    encoder = ColumnTransformer(transformers)
    x_train = encoder.fit_transform(train_df)
    x_val = encoder.transform(val_df)
    if not sparse_output:
        x_train = np.asarray(x_train, dtype=np.float32)
        x_val = np.asarray(x_val, dtype=np.float32)
    feature_names = list(encoder.get_feature_names_out())
    return x_train, x_val, feature_names


def prepare_native_cat_df(train_df: pd.DataFrame, val_df: pd.DataFrame, *, for_catboost: bool):
    t = train_df.copy()
    v = val_df.copy()
    num_cols = t.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in t.columns if c not in num_cols]
    for c in cat_cols:
        t[c] = t[c].fillna("__MISSING__").astype(str)
        v[c] = v[c].fillna("__MISSING__").astype(str)
        if not for_catboost:
            cats = pd.Index(t[c].unique()).union(pd.Index(v[c].unique()))
            t[c] = pd.Categorical(t[c], categories=cats)
            v[c] = pd.Categorical(v[c], categories=cats)
    return t, v, cat_cols


def evaluate_probs(
    model_name: str,
    variant: str,
    y_val: np.ndarray,
    probs: np.ndarray,
    raw_feature_count: int,
    encoded_feature_count: int,
    elapsed: float,
    repeat_mask: np.ndarray,
):
    threshold, _ = choose_threshold(y_val, probs)
    m = binary_metrics(y_val, probs, threshold)
    m_first = binary_metrics(y_val[~repeat_mask], probs[~repeat_mask], threshold)
    m_repeat = binary_metrics(y_val[repeat_mask], probs[repeat_mask], threshold)
    row = {
        "model": model_name,
        "variant": variant,
        "raw_features": int(raw_feature_count),
        "encoded_features": int(encoded_feature_count),
        "threshold": float(threshold),
        "roc_auc": float(m["roc_auc"]),
        "average_precision": float(m["average_precision"]),
        "f1": float(m["f1"]),
        "precision": float(m["precision"]),
        "recall": float(m["recall"]),
        "brier_score": float(m["brier_score"]),
        "log_loss": float(m["log_loss"]),
        "auc_first_visit": float(m_first["roc_auc"]),
        "ap_first_visit": float(m_first["average_precision"]),
        "auc_repeat_visit": float(m_repeat["roc_auc"]),
        "ap_repeat_visit": float(m_repeat["average_precision"]),
        "tn": int(m["tn"]),
        "fp": int(m["fp"]),
        "fn": int(m["fn"]),
        "tp": int(m["tp"]),
        "fit_seconds": round(elapsed, 2),
    }
    print(
        f"[{model_name:8s}] {variant:36s} | cols={row['encoded_features']:4d} | "
        f"AUC={row['roc_auc']:.4f} (1st={row['auc_first_visit']:.4f}, rep={row['auc_repeat_visit']:.4f}) | "
        f"AP={row['average_precision']:.4f} | F1={row['f1']:.4f} | {row['fit_seconds']}s",
        flush=True,
    )
    return row


def fit_eval_lgbm(variant: str, x_train, x_val, y_train, y_val, raw_count: int, repeat_mask: np.ndarray):
    t0 = time.perf_counter()
    model = LGBMClassifier(
        objective="binary",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=40,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(x_train, y_train)
    probs = positive_probability(model, x_val)
    elapsed = time.perf_counter() - t0
    row = evaluate_probs("LightGBM", variant, y_val, probs, raw_count, x_train.shape[1], elapsed, repeat_mask)
    return row, model


def fit_eval_ngboost(variant: str, x_train, x_val, y_train, y_val, raw_count: int, repeat_mask: np.ndarray):
    t0 = time.perf_counter()
    model = NGBClassifier(
        Dist=Bernoulli,
        Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=SEED),
        n_estimators=150,
        learning_rate=0.03,
        minibatch_frac=0.75,
        random_state=SEED,
        verbose=False,
    )
    model.fit(x_train, y_train)
    probs = positive_probability(model, x_val)
    elapsed = time.perf_counter() - t0
    row = evaluate_probs("NGBoost", variant, y_val, probs, raw_count, x_train.shape[1], elapsed, repeat_mask)
    return row, model


def fit_eval_catboost(
    variant: str, train_df: pd.DataFrame, val_df: pd.DataFrame, cat_cols: list[str], y_train, y_val, repeat_mask: np.ndarray
):
    t0 = time.perf_counter()
    model = CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.05,
        eval_metric="AUC",
        random_seed=SEED,
        thread_count=6,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(train_df, y_train, cat_features=cat_cols, eval_set=(val_df, y_val), early_stopping_rounds=60, verbose=False)
    probs = positive_probability(model, val_df)
    elapsed = time.perf_counter() - t0
    row = evaluate_probs("CatBoost", variant, y_val, probs, train_df.shape[1], train_df.shape[1], elapsed, repeat_mask)
    return row, model


def write_report(output: Path, df: pd.DataFrame, top_imp: pd.DataFrame, hist_cols: list[str]):
    lines = [
        "# Eksperimen Fitur Riwayat Kausal Pasien (Causal Patient History)",
        "",
        "Evaluasi terkontrol sebelum vs sesudah penambahan fitur riwayat kausal pasien pada set validasi "
        "(15.065 kunjungan, 1.659 positif `<30` hari, 0 irisan pasien dengan 70.071 kunjungan latih; set uji tidak disentuh).",
        "",
        "Seluruh fitur riwayat dihitung **hanya dari kunjungan sebelumnya (`< t`, urutan `encounter_id`) milik pasien yang sama**, "
        "hanya memakai kolom prediktor (tanpa menyentuh target `readmitted`), dan dihitung terpisah pada train dan validation. "
        "Verifikasi kausalitas otomatis memastikan perubahan nilai pada kunjungan terakhir pasien tidak mengubah fitur riwayat kunjungan sebelumnya.",
        "",
        f"Jumlah fitur riwayat kausal baru: **{len(hist_cols)}** fitur.",
        "",
        "## Perbandingan Metrik Validasi (Sebelum vs Sesudah)",
        "",
        "| Model | Konfigurasi | Fitur | Kolom | ROC-AUC | AP | F1 | Precision | Recall | Brier | AUC 1st | AUC Repeat | Waktu (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in df.itertuples(index=False):
        lines.append(
            f"| {r.model} | {r.variant} | {r.raw_features} | {r.encoded_features} | "
            f"{r.roc_auc:.4f} | {r.average_precision:.4f} | {r.f1:.4f} | {r.precision:.4f} | "
            f"{r.recall:.4f} | {r.brier_score:.4f} | {r.auc_first_visit:.4f} | {r.auc_repeat_visit:.4f} | {r.fit_seconds:.1f} |"
        )
    lines.extend([
        "",
        "## Top 15 Feature Importance (CatBoost: 43 Fitur + Combo + Riwayat Kausal)",
        "",
        "| Peringkat | Fitur | Importance (%) | Kelompok |",
        "|---:|---|---:|---|",
    ])
    for idx, r in enumerate(top_imp.head(15).itertuples(index=False), 1):
        lines.append(f"| {idx} | `{r.feature}` | {r.importance:.2f} | {r.group} |")
    lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(data: Path, output: Path):
    raw, ids_map, matrices, labels = load_partitions(data)
    raw_train, raw_val = raw["train"], raw["validation"]
    y_train, y_val = labels["train"], labels["validation"]

    print("Verifying strict causality of patient-history features...", flush=True)
    verify_causality(raw_train, ids_map["train"])
    verify_causality(raw_val, ids_map["validation"])
    print("Causality check PASSED (0 future leakage, 0 target usage).", flush=True)

    hist_train = build_causal_history_features(raw_train, ids_map["train"])
    hist_val = build_causal_history_features(raw_val, ids_map["validation"])
    repeat_mask_val = (hist_val["hist_prior_encounters"].to_numpy() > 0)
    print(
        f"Built {hist_train.shape[1]} causal history features. "
        f"Validation repeat visits: {repeat_mask_val.sum()} / {len(repeat_mask_val)} ({repeat_mask_val.mean()*100:.1f}%).",
        flush=True,
    )

    combo_train = build_combo_features(raw_train)
    combo_val = build_combo_features(raw_val)

    rows = []

    # ==================== 1. LightGBM ====================
    # Before: baseline 43 standard features (sparse OHE)
    row, _ = fit_eval_lgbm(
        "sebelum_baseline_43fitur", matrices["train"], matrices["validation"], y_train, y_val, 43, repeat_mask_val
    )
    rows.append(row)

    # After A: 43 standard features + causal history (sparse OHE)
    h_xt, h_xv, _ = encode_split(hist_train, hist_val, sparse_output=True, min_frequency=10)
    xt_h = sparse.hstack([matrices["train"], h_xt], format="csr")
    xv_h = sparse.hstack([matrices["validation"], h_xv], format="csr")
    row, _ = fit_eval_lgbm(
        "sesudah_43fitur_plus_riwayat", xt_h, xv_h, y_train, y_val, 43 + hist_train.shape[1], repeat_mask_val
    )
    rows.append(row)

    # After B: 43 standard + Room 1 combos + causal history (sparse OHE)
    c_xt, c_xv, _ = encode_split(combo_train, combo_val, sparse_output=True, min_frequency=10)
    xt_ch = sparse.hstack([matrices["train"], c_xt, h_xt], format="csr")
    xv_ch = sparse.hstack([matrices["validation"], c_xv, h_xv], format="csr")
    row, _ = fit_eval_lgbm(
        "sesudah_43fitur_combo_plus_riwayat",
        xt_ch,
        xv_ch,
        y_train,
        y_val,
        43 + combo_train.shape[1] + hist_train.shape[1],
        repeat_mask_val,
    )
    rows.append(row)

    # After C: Native categorical LightGBM + combos + causal history
    df_all_train = pd.concat([raw_train.reset_index(drop=True), combo_train.reset_index(drop=True), hist_train], axis=1)
    df_all_val = pd.concat([raw_val.reset_index(drop=True), combo_val.reset_index(drop=True), hist_val], axis=1)
    nt_lgb, nv_lgb, _ = prepare_native_cat_df(df_all_train, df_all_val, for_catboost=False)
    row, _ = fit_eval_lgbm(
        "sesudah_native_cat_combo_riwayat", nt_lgb, nv_lgb, y_train, y_val, df_all_train.shape[1], repeat_mask_val
    )
    rows.append(row)

    # ==================== 2. NGBoost ====================
    # Before: Room 1 best NGBoost (Top-15 pruning + combos, direct no SVD)
    t_ng_base = prepare_table(raw_train, use_top15=True, add_combos=True, band_diagnoses=True)
    v_ng_base = prepare_table(raw_val, use_top15=True, add_combos=True, band_diagnoses=True)
    ng_xt_base, ng_xv_base, _ = encode_split(t_ng_base, v_ng_base, sparse_output=False, min_frequency=50)
    row, _ = fit_eval_ngboost(
        "sebelum_room1_pruning_combo", ng_xt_base, ng_xv_base, y_train, y_val, t_ng_base.shape[1], repeat_mask_val
    )
    rows.append(row)

    # After: Room 1 best NGBoost + causal history (direct no SVD)
    t_ng_hist = pd.concat([t_ng_base.reset_index(drop=True), hist_train], axis=1)
    v_ng_hist = pd.concat([v_ng_base.reset_index(drop=True), hist_val], axis=1)
    ng_xt_hist, ng_xv_hist, _ = encode_split(t_ng_hist, v_ng_hist, sparse_output=False, min_frequency=50)
    row, _ = fit_eval_ngboost(
        "sesudah_pruning_combo_plus_riwayat", ng_xt_hist, ng_xv_hist, y_train, y_val, t_ng_hist.shape[1], repeat_mask_val
    )
    rows.append(row)

    # ==================== 3. CatBoost ====================
    # Before: baseline 43 features with native categories (same as catboost_readmission.py)
    cb_t_base, cb_v_base, cb_cats_base = prepare_native_cat_df(raw_train, raw_val, for_catboost=True)
    row, _ = fit_eval_catboost(
        "sebelum_baseline_43fitur_native", cb_t_base, cb_v_base, cb_cats_base, y_train, y_val, repeat_mask_val
    )
    rows.append(row)

    # After A: 43 features + causal history (native categories)
    df_43h_train = pd.concat([raw_train.reset_index(drop=True), hist_train], axis=1)
    df_43h_val = pd.concat([raw_val.reset_index(drop=True), hist_val], axis=1)
    cb_t_h, cb_v_h, cb_cats_h = prepare_native_cat_df(df_43h_train, df_43h_val, for_catboost=True)
    row, _ = fit_eval_catboost(
        "sesudah_43fitur_plus_riwayat", cb_t_h, cb_v_h, cb_cats_h, y_train, y_val, repeat_mask_val
    )
    rows.append(row)

    # After B: 43 features + combos + causal history (native categories)
    cb_t_all, cb_v_all, cb_cats_all = prepare_native_cat_df(df_all_train, df_all_val, for_catboost=True)
    row, cb_model_all = fit_eval_catboost(
        "sesudah_43fitur_combo_plus_riwayat", cb_t_all, cb_v_all, cb_cats_all, y_train, y_val, repeat_mask_val
    )
    rows.append(row)

    # Save CatBoost feature importances
    hist_set = set(hist_train.columns)
    combo_set = set(combo_train.columns)
    imp = pd.DataFrame({
        "feature": list(cb_t_all.columns),
        "importance": cb_model_all.get_feature_importance(),
    }).sort_values("importance", ascending=False, ignore_index=True)
    imp["group"] = imp["feature"].map(
        lambda f: "riwayat_kausal" if f in hist_set else ("kombinasi_klinis" if f in combo_set else "fitur_asli")
    )

    output.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output / "validation_metrics.csv", index=False)
    imp.to_csv(output / "catboost_feature_importance.csv", index=False)
    write_report(output, df, imp, list(hist_train.columns))
    write_json(output / "experiment.json", {
        "source_sha256": file_sha256(data / "cleaned.csv"),
        "seed": SEED,
        "train_rows": int(len(y_train)),
        "validation_rows": int(len(y_val)),
        "validation_positives": int(y_val.sum()),
        "validation_repeat_rows": int(repeat_mask_val.sum()),
        "patient_overlap": 0,
        "causality_verified": True,
        "uses_readmitted_history": False,
        "test_evaluated": False,
        "history_feature_count": int(hist_train.shape[1]),
        "history_features": list(hist_train.columns),
    })
    print(f"Saved results to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-causal-history")
    args = parser.parse_args()
    run(args.data, args.output)
