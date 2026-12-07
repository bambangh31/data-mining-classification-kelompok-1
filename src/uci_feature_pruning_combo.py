"""Controlled before/after experiment: feature pruning + 2-feature combinations for LightGBM and NGBoost."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from lightgbm import LGBMClassifier
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from sklearn.tree import DecisionTreeRegressor

from src.discharge_features import MEDICATIONS, diagnosis_features
from src.mining import binary_metrics, make_feature_adapter, positive_probability
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, make_target, write_json
from src.week12 import choose_threshold


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SEED = 42

# Top-15 features ranked by validation F1 in results/uci-feature-audit/report.md
TOP15_AUDIT = [
    "number_inpatient",
    "discharge_disposition_id",
    "diag_3",
    "diag_2",
    "diag_1",
    "time_in_hospital",
    "number_diagnoses",
    "num_medications",
    "medical_specialty",
    "payer_code",
    "diabetesMed",
    "race",
    "num_procedures",
    "admission_source_id",
    "metformin",
]


def load_partitions(data: Path):
    cleaned = data / "cleaned.csv"
    columns = pd.read_csv(cleaned, nrows=0).columns
    frame = pd.read_csv(cleaned, dtype={name: str for name in columns if name not in NUMERIC})
    frame = frame.set_index(IDS[0], verify_integrity=True)
    raw, matrices, labels, patients = {}, {}, {}, {}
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
        raw[split] = part.drop(columns=["patient_nbr", TARGET])
    if patients["train"] & patients["validation"]:
        raise ValueError("Patient overlap between train and validation.")
    return raw, matrices, labels


def build_combo_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the 4 targeted clinical combination feature groups."""
    drugs = frame[MEDICATIONS]
    days = frame["time_in_hospital"].clip(lower=1)
    inpatient_bin = pd.cut(
        frame["number_inpatient"],
        bins=[-1, 0, 1, np.inf],
        labels=["0", "1", "2plus"],
    ).astype(str)
    discharge = frame["discharge_disposition_id"].fillna("missing").astype(str)
    meds_up = drugs.eq("Up").sum(axis=1)
    meds_down = drugs.eq("Down").sum(axis=1)
    return pd.DataFrame({
        "acute_visits": frame["number_inpatient"] + frame["number_emergency"],
        "meds_per_day": frame["num_medications"] / days,
        "inpatient_x_discharge": inpatient_bin + "__" + discharge,
        "meds_up": meds_up,
        "meds_down": meds_down,
        "meds_changed": meds_up + meds_down,
        "meds_active": drugs.isin(["Steady", "Up", "Down"]).sum(axis=1),
    })


def prepare_table(frame: pd.DataFrame, *, use_top15: bool, add_combos: bool, band_diagnoses: bool) -> pd.DataFrame:
    base_cols = list(TOP15_AUDIT) if use_top15 else list(frame.columns)
    if add_combos:
        # Replace raw single-drug columns with compact drug-change summary when pruning
        if use_top15 and "metformin" in base_cols:
            base_cols.remove("metformin")
        if "number_emergency" not in base_cols:
            base_cols.append("number_emergency")
    out = frame[base_cols].copy()
    if band_diagnoses:
        bands = diagnosis_features(frame).filter(regex="_band$")
        for col in ("diag_1", "diag_2", "diag_3"):
            if col in out.columns:
                out[col] = bands[f"{col}_band"].astype(str)
    if add_combos:
        combos = build_combo_features(frame)
        out = pd.concat([out, combos], axis=1)
    return out


def encode_split(train_df: pd.DataFrame, val_df: pd.DataFrame, *, sparse_output: bool, min_frequency: int):
    num_cols = train_df.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in train_df.columns if c not in num_cols]
    encoder = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", add_indicator=True), num_cols),
        (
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
        ),
    ])
    x_train = encoder.fit_transform(train_df)
    x_val = encoder.transform(val_df)
    if not sparse_output:
        x_train = np.asarray(x_train, dtype=np.float32)
        x_val = np.asarray(x_val, dtype=np.float32)
    return x_train, x_val


def build_model(model_name: str):
    if model_name == "LightGBM":
        return LGBMClassifier(
            objective="binary", n_estimators=500, learning_rate=0.03,
            num_leaves=31, min_child_samples=40, colsample_bytree=0.9,
            reg_lambda=1.0, random_state=SEED, n_jobs=2, verbosity=-1,
        )
    if model_name == "NGBoost":
        return NGBClassifier(
            Dist=Bernoulli,
            Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=SEED),
            n_estimators=150, learning_rate=0.03, minibatch_frac=0.75,
            random_state=SEED, verbose=False,
        )
    raise ValueError(f"Unknown model: {model_name}")


def evaluate_variant(model_name: str, variant: str, train_x, val_x, y_train, y_val, raw_feature_count: int):
    t0 = time.perf_counter()
    model = build_model(model_name)
    model.fit(train_x, y_train)
    probs = positive_probability(model, val_x)
    elapsed = time.perf_counter() - t0
    threshold, _ = choose_threshold(y_val, probs)
    m_opt = binary_metrics(y_val, probs, threshold)
    row = {
        "model": model_name,
        "variant": variant,
        "raw_features": raw_feature_count,
        "encoded_features": int(train_x.shape[1]),
        "threshold": float(threshold),
        "roc_auc": float(m_opt["roc_auc"]),
        "average_precision": float(m_opt["average_precision"]),
        "f1": float(m_opt["f1"]),
        "precision": float(m_opt["precision"]),
        "recall": float(m_opt["recall"]),
        "accuracy": float(m_opt["accuracy"]),
        "balanced_accuracy": float(m_opt["balanced_accuracy"]),
        "brier_score": float(m_opt["brier_score"]),
        "log_loss": float(m_opt["log_loss"]),
        "tn": int(m_opt["tn"]),
        "fp": int(m_opt["fp"]),
        "fn": int(m_opt["fn"]),
        "tp": int(m_opt["tp"]),
        "fit_seconds": round(elapsed, 2),
    }
    print(
        f"[{model_name:8s}] {variant:32s} | cols={row['encoded_features']:4d} | "
        f"ROC-AUC={row['roc_auc']:.4f} | AP={row['average_precision']:.4f} | "
        f"F1={row['f1']:.4f} (P={row['precision']:.4f}, R={row['recall']:.4f}) | {row['fit_seconds']}s",
        flush=True,
    )
    return row


def write_report(output: Path, df: pd.DataFrame):
    lines = [
        "# Eksperimen Hapus Fitur (Pruning) + Gabung 2 Fitur: LightGBM & NGBoost",
        "",
        "Evaluasi terkontrol pada set validasi (15.065 kunjungan, 1.659 positif `<30` hari, pasien terpisah dari 70.071 kunjungan latih). "
        "Ambang F1 dipilih pada validasi untuk perbandingan deskriptif yang konsisten dengan eksperimen empat model.",
        "",
        "| Model | Konfigurasi | Fitur Asli | Kolom Terkode | ROC-AUC | AP | F1 | Precision | Recall | Brier | Waktu (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in df.itertuples(index=False):
        lines.append(
            f"| {r.model} | {r.variant} | {r.raw_features} | {r.encoded_features} | "
            f"{r.roc_auc:.4f} | {r.average_precision:.4f} | {r.f1:.4f} | {r.precision:.4f} | "
            f"{r.recall:.4f} | {r.brier_score:.4f} | {r.fit_seconds:.1f} |"
        )
    lines.append("")
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run(data: Path, output: Path):
    raw, matrices, labels = load_partitions(data)
    raw_train, raw_val = raw["train"], raw["validation"]
    y_train, y_val = labels["train"], labels["validation"]

    rows = []

    # --- 1. LightGBM ---
    # Before: Baseline 43 standard features (sparse)
    rows.append(
        evaluate_variant(
            "LightGBM", "sebelum_baseline_43fitur",
            matrices["train"], matrices["validation"], y_train, y_val, 43,
        )
    )

    # After A: Pruning only (Top-15 audit features)
    t_prune = prepare_table(raw_train, use_top15=True, add_combos=False, band_diagnoses=False)
    v_prune = prepare_table(raw_val, use_top15=True, add_combos=False, band_diagnoses=False)
    xt, xv = encode_split(t_prune, v_prune, sparse_output=True, min_frequency=10)
    rows.append(
        evaluate_variant("LightGBM", "sesudah_pruning_top15", xt, xv, y_train, y_val, t_prune.shape[1])
    )

    # After B: Pruning + 2-feature clinical combos
    t_pc = prepare_table(raw_train, use_top15=True, add_combos=True, band_diagnoses=False)
    v_pc = prepare_table(raw_val, use_top15=True, add_combos=True, band_diagnoses=False)
    xt, xv = encode_split(t_pc, v_pc, sparse_output=True, min_frequency=10)
    rows.append(
        evaluate_variant("LightGBM", "sesudah_pruning_plus_gabung", xt, xv, y_train, y_val, t_pc.shape[1])
    )

    # After C: Keep all 43 standard + add 2-feature clinical combos
    combo_train = build_combo_features(raw_train)
    combo_val = build_combo_features(raw_val)
    c_xt, c_xv = encode_split(combo_train, combo_val, sparse_output=True, min_frequency=10)
    xt_all = sparse.hstack([matrices["train"], c_xt], format="csr")
    xv_all = sparse.hstack([matrices["validation"], c_xv], format="csr")
    rows.append(
        evaluate_variant("LightGBM", "sesudah_43fitur_plus_gabung", xt_all, xv_all, y_train, y_val, 43 + combo_train.shape[1])
    )

    # --- 2. NGBoost ---
    # Before: Baseline 43 standard features -> SVD 32 + scaling
    adapter = make_feature_adapter(matrices["train"], seed=SEED)
    st = adapter.transform(matrices["train"]).astype(np.float32)
    sv = adapter.transform(matrices["validation"]).astype(np.float32)
    rows.append(
        evaluate_variant("NGBoost", "sebelum_baseline_svd32", st, sv, y_train, y_val, 43)
    )

    # After A: Pruning Top-15 directly (no SVD bottleneck, ICD-9 grouped to bands)
    t_ng_p = prepare_table(raw_train, use_top15=True, add_combos=False, band_diagnoses=True)
    v_ng_p = prepare_table(raw_val, use_top15=True, add_combos=False, band_diagnoses=True)
    xt, xv = encode_split(t_ng_p, v_ng_p, sparse_output=False, min_frequency=50)
    rows.append(
        evaluate_variant("NGBoost", "sesudah_pruning_top15_direct", xt, xv, y_train, y_val, t_ng_p.shape[1])
    )

    # After B: Pruning + 2-feature clinical combos directly (no SVD bottleneck)
    t_ng_pc = prepare_table(raw_train, use_top15=True, add_combos=True, band_diagnoses=True)
    v_ng_pc = prepare_table(raw_val, use_top15=True, add_combos=True, band_diagnoses=True)
    xt, xv = encode_split(t_ng_pc, v_ng_pc, sparse_output=False, min_frequency=50)
    rows.append(
        evaluate_variant("NGBoost", "sesudah_pruning_plus_gabung_direct", xt, xv, y_train, y_val, t_ng_pc.shape[1])
    )

    output.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(output / "validation_metrics.csv", index=False)
    write_report(output, df)
    write_json(output / "experiment.json", {
        "source_sha256": file_sha256(data / "cleaned.csv"),
        "seed": SEED,
        "train_rows": int(len(y_train)),
        "validation_rows": int(len(y_val)),
        "validation_positives": int(y_val.sum()),
        "patient_overlap": 0,
        "test_evaluated": False,
        "top15_audit_features": TOP15_AUDIT,
        "combo_features": [
            "acute_visits = number_inpatient + number_emergency",
            "meds_per_day = num_medications / time_in_hospital",
            "inpatient_x_discharge = number_inpatient_bin x discharge_disposition_id",
            "meds_up, meds_down, meds_changed, meds_active (ringkasan 23 kolom obat)",
        ],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-feature-pruning-combo")
    args = parser.parse_args()
    run(args.data, args.output)
