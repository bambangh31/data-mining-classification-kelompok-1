"""Evaluasi satu kali pada set uji independen (test, 14.978 kunjungan) dengan konfigurasi fitur
dan ambang OOF yang dibekukan dari hasil eksperimen Tahap 1–4 (tanpa TabPFN).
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
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor

from src.mining import binary_metrics, make_feature_adapter, positive_probability
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, make_target, write_json
from src.uci_feature_experiments import (
    DATA_DIR,
    DROPPED_STANDARD,
    OUTPUT_DIR,
    SEED,
    _icd9_group,
    build_engineered_feature_groups,
    make_preprocessor,
)
from src.uci_lightgbm_search import PARAMETERS as LGB_PARAMS

TEST_OUT = OUTPUT_DIR / "test_evaluation"


def load_train_val_test():
    cleaned = DATA_DIR / "cleaned.csv"
    df = pd.read_csv(cleaned, dtype=str, keep_default_na=False)
    df = df.replace({"": np.nan})
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index(IDS[0], verify_integrity=True)

    splits = {}
    for split in ("train", "validation", "test"):
        ids = pd.read_csv(DATA_DIR / f"ids_{split}.csv", dtype=str)
        part = df.loc[ids["encounter_id"]].reset_index(drop=True)
        y = pd.read_csv(DATA_DIR / f"y_{split}.csv")["target"].to_numpy()
        assert part["patient_nbr"].equals(ids["patient_nbr"]), f"Patient mismatch in {split}"
        assert np.array_equal(make_target(part, "binary"), y), f"Target mismatch in {split}"
        splits[split] = {
            "df": part.drop(columns=["patient_nbr", TARGET]),
            "y": y,
            "patients": set(ids["patient_nbr"]),
        }
    assert not (splits["train"]["patients"] & splits["test"]["patients"]), "Overlap train/test!"
    assert not (splits["validation"]["patients"] & splits["test"]["patients"]), "Overlap val/test!"
    standard_cols = [c for c in splits["train"]["df"].columns if c not in DROPPED_STANDARD]
    return splits, standard_cols


def fit_predict_model(model_name: str, x_tr_df: pd.DataFrame, y_tr: np.ndarray,
                      x_te_df: pd.DataFrame, *, use_svd: bool = False) -> tuple[np.ndarray, int, float]:
    t0 = time.perf_counter()
    if model_name == "LightGBM":
        prep = make_preprocessor(x_tr_df, scale_numeric=False, min_frequency=10, sparse_output=True)
        x_tr = prep.fit_transform(x_tr_df)
        x_te = prep.transform(x_te_df)
        model = LGBMClassifier(**LGB_PARAMS).fit(x_tr, y_tr)
        prob = model.booster_.predict(x_te, num_threads=LGB_PARAMS["n_jobs"])
        return prob, int(x_tr.shape[1]), time.perf_counter() - t0

    if model_name == "CatBoost":
        tr, te = x_tr_df.copy(), x_te_df.copy()
        cat_cols = [c for c in tr.columns if not pd.api.types.is_numeric_dtype(tr[c])]
        num_cols = [c for c in tr.columns if c not in cat_cols]
        for c in cat_cols:
            tr[c] = tr[c].fillna("missing").astype(str)
            te[c] = te[c].fillna("missing").astype(str)
        for c in num_cols:
            med = tr[c].median()
            tr[c] = tr[c].fillna(med).astype(np.float32)
            te[c] = te[c].fillna(med).astype(np.float32)
        model = CatBoostClassifier(
            iterations=500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
            loss_function="Logloss", random_seed=SEED, thread_count=4, verbose=False,
        )
        model.fit(tr, y_tr, cat_features=cat_cols)
        prob = model.predict_proba(te)[:, 1]
        return prob, int(tr.shape[1]), time.perf_counter() - t0

    if model_name == "LogisticRegression":
        prep = make_preprocessor(x_tr_df, scale_numeric=True, min_frequency=10, sparse_output=True)
        x_tr = prep.fit_transform(x_tr_df)
        x_te = prep.transform(x_te_df)
        model = LogisticRegression(C=0.5, max_iter=500, random_state=SEED).fit(x_tr, y_tr)
        prob = model.predict_proba(x_te)[:, 1]
        return prob, int(x_tr.shape[1]), time.perf_counter() - t0

    if model_name.startswith("NGBoost"):
        tr_c, te_c = x_tr_df.copy(), x_te_df.copy()
        if not use_svd:
            for dcol in ("diag_1", "diag_2", "diag_3"):
                if dcol in tr_c.columns:
                    tr_c[dcol] = _icd9_group(tr_c[dcol])
                    te_c[dcol] = _icd9_group(te_c[dcol])
            prep = make_preprocessor(tr_c, scale_numeric=False, min_frequency=100, sparse_output=False)
            x_tr = np.asarray(prep.fit_transform(tr_c), dtype=np.float32)
            x_te = np.asarray(prep.transform(te_c), dtype=np.float32)
        else:
            prep = make_preprocessor(tr_c, scale_numeric=False, min_frequency=10, sparse_output=True)
            x_tr_sp = prep.fit_transform(tr_c)
            x_te_sp = prep.transform(te_c)
            adapter = make_feature_adapter(x_tr_sp, seed=SEED, components=32)
            x_tr = adapter.transform(x_tr_sp).astype(np.float32)
            x_te = adapter.transform(x_te_sp).astype(np.float32)
        model = NGBClassifier(
            Dist=Bernoulli,
            Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=SEED),
            n_estimators=150, learning_rate=0.03, minibatch_frac=0.75,
            random_state=SEED, verbose=False,
        ).fit(x_tr, y_tr)
        prob = positive_probability(model, x_te)
        return prob, int(x_tr.shape[1]), time.perf_counter() - t0

    raise ValueError(f"Unknown model: {model_name}")


def main():
    TEST_OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    val_table = pd.read_csv(OUTPUT_DIR / "tahap4_lintas_model.csv")

    kept_features = summary["kept_features_stage2"]
    best_fe_groups = summary["best_fe_groups"]

    splits, standard_cols = load_train_val_test()
    tr_df, y_tr = splits["train"]["df"], splits["train"]["y"]
    te_df, y_te = splits["test"]["df"], splits["test"]["y"]

    fe_tr = build_engineered_feature_groups(tr_df)
    fe_te = build_engineered_feature_groups(te_df)

    tr_c5 = pd.concat([tr_df[kept_features], *(fe_tr[g] for g in best_fe_groups)], axis=1)
    te_c5 = pd.concat([te_df[kept_features], *(fe_te[g] for g in best_fe_groups)], axis=1)

    configs = [
        ("C1_Baseline_43fitur", "Baseline seluruh 43 fitur standar", tr_df[standard_cols], te_df[standard_cols]),
        ("C4_Forward_Selected", f"16 fitur terpilih hasil seleksi & pruning", tr_df[kept_features], te_df[kept_features]),
        ("C5_Selected_Plus_FE", f"16 fitur + FE klinis ({', '.join(best_fe_groups)})", tr_c5, te_c5),
    ]

    # Ambil ambang OOF yang sudah dikunci dari Tahap 4
    locked_thresholds = {}
    for _, row in val_table.iterrows():
        locked_thresholds[(row["model"], row["config"])] = {
            "threshold": float(row["threshold_oof"]),
            "val_accuracy": float(row["accuracy"]),
            "val_f1": float(row["f1"]),
            "val_roc_auc": float(row["roc_auc"]),
            "val_ap": float(row["average_precision"]),
        }

    protocol = {
        "seed": SEED,
        "train_rows": int(len(y_tr)),
        "test_rows": int(len(y_te)),
        "test_positives": int(y_te.sum()),
        "test_prevalence": float(y_te.mean()),
        "train_test_patient_overlap": 0,
        "val_test_patient_overlap": 0,
        "kept_features": kept_features,
        "best_fe_groups": best_fe_groups,
        "configs_evaluated": [c[0] for c in configs],
        "locked_thresholds": {f"{m}__{c}": v for (m, c), v in locked_thresholds.items() if c in {x[0] for x in configs}},
    }
    write_json(TEST_OUT / "frozen_protocol.json", protocol)

    rows = []
    for cname, desc, x_tr, x_te in configs:
        print(f"\n=== TEST SET: {cname} ({x_tr.shape[1]} fitur) ===", flush=True)
        model_list = [
            ("LightGBM", False),
            ("CatBoost", False),
            ("LogisticRegression", False),
            ("NGBoost (SVD32)" if cname == "C1_Baseline_43fitur" else "NGBoost (Direct)", cname == "C1_Baseline_43fitur"),
        ]
        for mname, use_svd in model_list:
            lock = locked_thresholds[(mname, cname)]
            thr = lock["threshold"]
            prob, n_enc, sec = fit_predict_model(mname, x_tr, y_tr, x_te, use_svd=use_svd)
            m_locked = binary_metrics(y_te, prob, thr)
            m_05 = binary_metrics(y_te, prob, 0.5)
            row = {
                "model": mname,
                "config": cname,
                "kegiatan": desc,
                "n_raw_features": x_tr.shape[1],
                "n_encoded_cols": n_enc,
                "locked_threshold": thr,
                "val_accuracy": lock["val_accuracy"],
                "val_f1": lock["val_f1"],
                "val_roc_auc": lock["val_roc_auc"],
                "val_ap": lock["val_ap"],
                "test_accuracy_05": float(m_05["accuracy"]),
                "test_f1_05": float(m_05["f1"]),
                "test_accuracy": float(m_locked["accuracy"]),
                "test_balanced_accuracy": float(m_locked["balanced_accuracy"]),
                "test_precision": float(m_locked["precision"]),
                "test_recall": float(m_locked["recall"]),
                "test_f1": float(m_locked["f1"]),
                "test_roc_auc": float(m_locked["roc_auc"]),
                "test_ap": float(m_locked["average_precision"]),
                "test_brier": float(m_locked["brier_score"]),
                "tn": int(m_locked["tn"]),
                "fp": int(m_locked["fp"]),
                "fn": int(m_locked["fn"]),
                "tp": int(m_locked["tp"]),
                "seconds": round(sec, 2),
            }
            rows.append(row)
            print(
                f"  {mname:18s}: Test Acc={row['test_accuracy']:.4f}, F1={row['test_f1']:.4f} (Val {row['val_f1']:.4f}), "
                f"Prec={row['test_precision']:.4f}, Rec={row['test_recall']:.4f}, "
                f"AUC={row['test_roc_auc']:.4f} (Val {row['val_roc_auc']:.4f}), AP={row['test_ap']:.4f} ({row['seconds']}s)",
                flush=True,
            )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(TEST_OUT / "test_metrics.csv", index=False)
    print("\nEvaluasi set uji selesai! Hasil disimpan di:", TEST_OUT, flush=True)


if __name__ == "__main__":
    main()
