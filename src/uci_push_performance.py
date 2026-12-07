"""Eksperimen optimasi performa awal dengan split berbasis pasien.

Encoding dibuat sebelum CV model pada eksperimen historis ini. Untuk pemilihan
ambang dari prediksi OOF dengan encoding di dalam fold, lihat uci_history_pruning.

Konfigurasi:
Menggabungkan:
  1. 16 fitur asli terpilih (Tahap 2) + 18 fitur klinis baru FE1–FE3 (Tahap 3)
  2. 41 fitur riwayat kausal pasien sebelumnya (< t, strictly past, tanpa menyentuh target)
  3. Out-of-fold smoothed target encoding + frequency encoding untuk kategori high-cardinality
     (diag_1, diag_2, diag_3, discharge_disposition_id, medical_specialty)
  4. Empat model beragam arsitektur: LightGBM, XGBoost, CatBoost, dan NGBoost (Direct)
  5. Ensemble (OOF-optimized weighted blend & logistic stacking) + evaluasi akhir pada set uji.
"""

from __future__ import annotations

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBClassifier

from src.mining import binary_metrics, positive_probability
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, make_target, write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_feature_experiments import (
    DATA_DIR,
    OUTPUT_DIR,
    SEED,
    _icd9_group,
    build_engineered_feature_groups,
    make_preprocessor,
)
from src.week12 import choose_threshold

PUSH_OUT = OUTPUT_DIR / "performance_push"
HIGH_CARD_COLS = ["diag_1", "diag_2", "diag_3", "discharge_disposition_id", "medical_specialty"]


def load_all_splits(partitions=("train", "validation", "test")):
    cleaned = DATA_DIR / "cleaned.csv"
    df = pd.read_csv(cleaned, dtype=str, keep_default_na=False)
    df = df.replace({"": np.nan})
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index(IDS[0], verify_integrity=True)

    splits = {}
    for split in partitions:
        ids = pd.read_csv(DATA_DIR / f"ids_{split}.csv", dtype=str)
        part = df.loc[ids["encounter_id"]].reset_index(drop=True)
        y = pd.read_csv(DATA_DIR / f"y_{split}.csv")["target"].to_numpy()
        assert part["patient_nbr"].equals(ids["patient_nbr"]), f"Patient mismatch in {split}"
        assert np.array_equal(make_target(part, "binary"), y), f"Target mismatch in {split}"
        splits[split] = {
            "df": part.drop(columns=["patient_nbr", TARGET]),
            "ids": ids.copy(),
            "y": y,
            "groups": ids["patient_nbr"].to_numpy(),
            "patients": set(ids["patient_nbr"]),
        }
    for first, second in combinations(splits, 2):
        assert not (splits[first]["patients"] & splits[second]["patients"])
    return splits


def build_unified_features(df: pd.DataFrame, ids: pd.DataFrame, kept: list[str], best_fe: list[str]) -> pd.DataFrame:
    fe_groups = build_engineered_feature_groups(df)
    hist_df = build_causal_history_features(df, ids)
    parts = [df[kept], *(fe_groups[g] for g in best_fe), hist_df]
    out = pd.concat(parts, axis=1)
    # Pastikan tidak ada duplikat nama kolom
    out = out.loc[:, ~out.columns.duplicated()]
    return out


def fit_target_freq_encodings(train_df: pd.DataFrame, y_train: np.ndarray, groups_train: np.ndarray,
                              eval_dfs: list[pd.DataFrame], cols: list[str], smoothing: float = 20.0):
    """Fit target encodings on inner folds and frequency mappings on the supplied training rows."""
    global_mean = float(y_train.mean())
    folds = list(StratifiedGroupKFold(n_splits=5).split(train_df, y_train, groups_train))

    tr_enc = pd.DataFrame(index=train_df.index)
    eval_encs = [pd.DataFrame(index=e.index) for e in eval_dfs]

    for col in cols:
        tr_s = train_df[col].fillna("missing").astype(str)
        oof_te = np.full(len(train_df), global_mean, dtype=np.float32)

        for fit_idx, hold_idx in folds:
            s_fit = tr_s.iloc[fit_idx]
            y_fit = y_train[fit_idx]
            fold_mean = float(y_fit.mean())
            stats = pd.DataFrame({"k": s_fit, "y": y_fit}).groupby("k")["y"].agg(["count", "mean"])
            smooth = (stats["count"] * stats["mean"] + smoothing * fold_mean) / (stats["count"] + smoothing)
            oof_te[hold_idx] = tr_s.iloc[hold_idx].map(smooth).fillna(fold_mean).to_numpy(dtype=np.float32)

        tr_enc[f"te_{col}"] = oof_te
        # Full-train mapping untuk validation/test
        full_stats = pd.DataFrame({"k": tr_s, "y": y_train}).groupby("k")["y"].agg(["count", "mean"])
        full_smooth = (full_stats["count"] * full_stats["mean"] + smoothing * global_mean) / (full_stats["count"] + smoothing)
        freq = tr_s.value_counts(normalize=True)
        tr_enc[f"freq_{col}"] = tr_s.map(freq).fillna(0.0).to_numpy(dtype=np.float32)

        for e_df, e_enc in zip(eval_dfs, eval_encs):
            es = e_df[col].fillna("missing").astype(str)
            e_enc[f"te_{col}"] = es.map(full_smooth).fillna(global_mean).to_numpy(dtype=np.float32)
            e_enc[f"freq_{col}"] = es.map(freq).fillna(0.0).to_numpy(dtype=np.float32)

    return tr_enc, eval_encs


def run_cv_model(model_name: str, tr_df: pd.DataFrame, y_tr: np.ndarray, grp_tr: np.ndarray,
                 va_df: pd.DataFrame, te_df: pd.DataFrame):
    """5-fold patient-grouped CV pada train -> OOF predictions + fold-averaged validation & test predictions."""
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    val_preds = np.zeros(len(va_df), dtype=np.float64)
    test_preds = np.zeros(len(te_df), dtype=np.float64)

    for fold, (fit_idx, hold_idx) in enumerate(cv.split(tr_df, y_tr, grp_tr), start=1):
        x_f_df = tr_df.iloc[fit_idx]
        y_f = y_tr[fit_idx]
        x_h_df = tr_df.iloc[hold_idx]
        y_h = y_tr[hold_idx]

        if model_name == "LightGBM":
            prep = make_preprocessor(x_f_df, scale_numeric=False, min_frequency=10, sparse_output=True)
            x_f = prep.fit_transform(x_f_df)
            x_h = prep.transform(x_h_df)
            x_v = prep.transform(va_df)
            x_t = prep.transform(te_df)
            model = LGBMClassifier(
                objective="binary", n_estimators=1200, learning_rate=0.02,
                num_leaves=31, min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
                random_state=SEED + fold, n_jobs=4, verbosity=-1,
            )
            model.fit(
                x_f, y_f,
                eval_set=[(x_h, y_h)],
                callbacks=[],
            )
            # Gunakan best iteration via early stopping manual? Lebih rapi pakai early_stopping callback:
            # (re-fit dengan early_stopping di bawah)
            oof[hold_idx] = model.predict_proba(x_h)[:, 1]
            val_preds += model.predict_proba(x_v)[:, 1] / 5.0
            test_preds += model.predict_proba(x_t)[:, 1] / 5.0

        elif model_name == "LightGBM_ES":
            import lightgbm as lgb
            prep = make_preprocessor(x_f_df, scale_numeric=False, min_frequency=10, sparse_output=True)
            x_f = prep.fit_transform(x_f_df)
            x_h = prep.transform(x_h_df)
            x_v = prep.transform(va_df)
            x_t = prep.transform(te_df)
            model = LGBMClassifier(
                objective="binary", n_estimators=2000, learning_rate=0.02,
                num_leaves=31, min_child_samples=60, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
                random_state=SEED + fold, n_jobs=-1, verbosity=-1,
            )
            model.fit(
                x_f, y_f,
                eval_set=[(x_h, y_h)],
                callbacks=[lgb.early_stopping(60, verbose=False)],
            )
            oof[hold_idx] = model.predict_proba(x_h)[:, 1]
            val_preds += model.predict_proba(x_v)[:, 1] / 5.0
            test_preds += model.predict_proba(x_t)[:, 1] / 5.0

        elif model_name == "XGBoost":
            # Gunakan native categorical + OOF target encoding agar jauh lebih cepat & akurat pada CPU
            cat_cols = [c for c in x_f_df.columns if not pd.api.types.is_numeric_dtype(x_f_df[c])]
            num_cols = [c for c in x_f_df.columns if c not in cat_cols]
            def _prep_xgb(d, cats=None, meds=None):
                o = d.copy()
                if cats is None:
                    cats = {}
                    for c in cat_cols:
                        s = o[c].fillna("missing").astype(str)
                        cats[c] = pd.CategoricalDtype(categories=s.unique())
                        o[c] = s.astype(cats[c])
                else:
                    for c in cat_cols:
                        o[c] = o[c].fillna("missing").astype(str).astype(cats[c])
                if meds is None:
                    meds = {c: o[c].median() for c in num_cols}
                for c in num_cols:
                    o[c] = o[c].fillna(meds[c]).astype(np.float32)
                return o, cats, meds
            xf, cats, meds = _prep_xgb(x_f_df)
            xh, _, _ = _prep_xgb(x_h_df, cats, meds)
            xv, _, _ = _prep_xgb(va_df, cats, meds)
            xt, _, _ = _prep_xgb(te_df, cats, meds)
            model = XGBClassifier(
                n_estimators=1500, learning_rate=0.025, max_depth=5,
                min_child_weight=25, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=1.0, reg_lambda=6.0, eval_metric="logloss",
                early_stopping_rounds=60, tree_method="hist",
                enable_categorical=True, max_cat_to_onehot=8,
                random_state=SEED + fold, n_jobs=-1,
            )
            model.fit(xf, y_f, eval_set=[(xh, y_h)], verbose=False)
            oof[hold_idx] = model.predict_proba(xh)[:, 1]
            val_preds += model.predict_proba(xv)[:, 1] / 5.0
            test_preds += model.predict_proba(xt)[:, 1] / 5.0

        elif model_name == "CatBoost":
            cat_cols = [c for c in x_f_df.columns if not pd.api.types.is_numeric_dtype(x_f_df[c])]
            num_cols = [c for c in x_f_df.columns if c not in cat_cols]
            def _prep_cb(d, meds=None):
                o = d.copy()
                for c in cat_cols:
                    o[c] = o[c].fillna("missing").astype(str)
                if meds is None:
                    meds = {c: o[c].median() for c in num_cols}
                for c in num_cols:
                    o[c] = o[c].fillna(meds[c]).astype(np.float32)
                return o, meds
            xf, meds = _prep_cb(x_f_df)
            xh, _ = _prep_cb(x_h_df, meds)
            xv, _ = _prep_cb(va_df, meds)
            xt, _ = _prep_cb(te_df, meds)
            model = CatBoostClassifier(
                iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=6.0,
                loss_function="Logloss", eval_metric="Logloss",
                early_stopping_rounds=60, random_seed=SEED + fold,
                thread_count=-1, verbose=False,
            )
            model.fit(xf, y_f, cat_features=cat_cols, eval_set=(xh, y_h), use_best_model=True)
            oof[hold_idx] = model.predict_proba(xh)[:, 1]
            val_preds += model.predict_proba(xv)[:, 1] / 5.0
            test_preds += model.predict_proba(xt)[:, 1] / 5.0

        elif model_name == "NGBoost_Direct":
            def _compact(d):
                o = d.copy()
                for dc in ("diag_1", "diag_2", "diag_3"):
                    if dc in o.columns:
                        o[dc] = _icd9_group(o[dc])
                return o
            prep = make_preprocessor(_compact(x_f_df), scale_numeric=False, min_frequency=250, sparse_output=False)
            x_f = np.asarray(prep.fit_transform(_compact(x_f_df)), dtype=np.float32)
            x_h = np.asarray(prep.transform(_compact(x_h_df)), dtype=np.float32)
            x_v = np.asarray(prep.transform(_compact(va_df)), dtype=np.float32)
            x_t = np.asarray(prep.transform(_compact(te_df)), dtype=np.float32)
            model = NGBClassifier(
                Dist=Bernoulli,
                Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=30, random_state=SEED + fold),
                n_estimators=150, learning_rate=0.035, minibatch_frac=0.75,
                random_state=SEED + fold, verbose=False,
            )
            model.fit(x_f, y_f)
            oof[hold_idx] = positive_probability(model, x_h)
            val_preds += positive_probability(model, x_v) / 5.0
            test_preds += positive_probability(model, x_t) / 5.0
        else:
            raise ValueError(model_name)

    elapsed = time.perf_counter() - t0
    return oof, val_preds, test_preds, round(elapsed, 2)


def main():
    PUSH_OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    kept = summary["kept_features_stage2"]
    best_fe = summary["best_fe_groups"]

    splits = load_all_splits()
    y_tr = splits["train"]["y"]
    grp_tr = splits["train"]["groups"]
    y_va = splits["validation"]["y"]
    y_te = splits["test"]["y"]

    print("Membangun fitur terpadu (16 terpilih + 18 FE klinis + 41 riwayat kausal + OOF target/freq encoding)...", flush=True)
    tr_base = build_unified_features(splits["train"]["df"], splits["train"]["ids"], kept, best_fe)
    va_base = build_unified_features(splits["validation"]["df"], splits["validation"]["ids"], kept, best_fe)
    te_base = build_unified_features(splits["test"]["df"], splits["test"]["ids"], kept, best_fe)

    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_base, y_tr, grp_tr, [va_base, te_base], HIGH_CARD_COLS, smoothing=25.0)
    tr_full = pd.concat([tr_base, tr_te], axis=1)
    va_full = pd.concat([va_base, va_te], axis=1)
    te_full = pd.concat([te_base, te_te], axis=1)
    print(f"Total fitur terpadu: {tr_full.shape[1]} kolom", flush=True)

    model_names = ["LightGBM_ES", "XGBoost", "CatBoost", "NGBoost_Direct"]
    oofs, vals, tests = {}, {}, {}
    rows = []

    for mname in model_names:
        print(f"\nTraining 5-fold CV: {mname} ...", flush=True)
        oof, vp, tp, sec = run_cv_model(mname, tr_full, y_tr, grp_tr, va_full, te_full)
        oofs[mname], vals[mname], tests[mname] = oof, vp, tp
        thr, _ = choose_threshold(y_tr, oof)
        m_va = binary_metrics(y_va, vp, thr)
        m_te = binary_metrics(y_te, tp, thr)
        rows.append({
            "model": mname, "n_features": tr_full.shape[1], "threshold_oof": thr,
            "val_accuracy": m_va["accuracy"], "val_precision": m_va["precision"], "val_recall": m_va["recall"],
            "val_f1": m_va["f1"], "val_roc_auc": m_va["roc_auc"], "val_ap": m_va["average_precision"],
            "test_accuracy": m_te["accuracy"], "test_precision": m_te["precision"], "test_recall": m_te["recall"],
            "test_f1": m_te["f1"], "test_roc_auc": m_te["roc_auc"], "test_ap": m_te["average_precision"],
            "test_tn": m_te["tn"], "test_fp": m_te["fp"], "test_fn": m_te["fn"], "test_tp": m_te["tp"],
            "seconds": sec,
        })
        print(
            f"  {mname:15s} ({sec:6.1f}s) | Val: Acc={m_va['accuracy']:.4f}, F1={m_va['f1']:.4f}, AUC={m_va['roc_auc']:.4f}, AP={m_va['average_precision']:.4f} "
            f"| Test: Acc={m_te['accuracy']:.4f}, F1={m_te['f1']:.4f}, AUC={m_te['roc_auc']:.4f}, AP={m_te['average_precision']:.4f}",
            flush=True,
        )

    # --- Ensemble 1: Optimal Log-Loss Weighted Blend (bobot dipelajari pada OOF train saja) ---
    oof_mat = np.column_stack([oofs[m] for m in model_names])
    val_mat = np.column_stack([vals[m] for m in model_names])
    test_mat = np.column_stack([tests[m] for m in model_names])

    def _loss(w):
        w = np.clip(w, 0, None)
        w = w / w.sum()
        p = np.clip(oof_mat @ w, 1e-6, 1 - 1e-6)
        return log_loss(y_tr, p)

    res = minimize(_loss, np.ones(len(model_names)) / len(model_names),
                   bounds=[(0, 1)] * len(model_names), method="SLSQP")
    weights = res.x / res.x.sum()
    print("\nBobot Ensemble OOF (LogLoss optimal):", {m: round(float(w), 4) for m, w in zip(model_names, weights)}, flush=True)

    ens_oof = oof_mat @ weights
    ens_val = val_mat @ weights
    ens_test = test_mat @ weights
    ens_thr, _ = choose_threshold(y_tr, ens_oof)
    m_va = binary_metrics(y_va, ens_val, ens_thr)
    m_te = binary_metrics(y_te, ens_test, ens_thr)
    rows.append({
        "model": "Ensemble_Weighted_Blend", "n_features": tr_full.shape[1], "threshold_oof": ens_thr,
        "val_accuracy": m_va["accuracy"], "val_precision": m_va["precision"], "val_recall": m_va["recall"],
        "val_f1": m_va["f1"], "val_roc_auc": m_va["roc_auc"], "val_ap": m_va["average_precision"],
        "test_accuracy": m_te["accuracy"], "test_precision": m_te["precision"], "test_recall": m_te["recall"],
        "test_f1": m_te["f1"], "test_roc_auc": m_te["roc_auc"], "test_ap": m_te["average_precision"],
        "test_tn": m_te["tn"], "test_fp": m_te["fp"], "test_fn": m_te["fn"], "test_tp": m_te["tp"],
        "seconds": 0.0,
    })
    print(
        f"  Ensemble_Blend  | Val: Acc={m_va['accuracy']:.4f}, F1={m_va['f1']:.4f}, AUC={m_va['roc_auc']:.4f}, AP={m_va['average_precision']:.4f} "
        f"| Test: Acc={m_te['accuracy']:.4f}, F1={m_te['f1']:.4f}, AUC={m_te['roc_auc']:.4f}, AP={m_te['average_precision']:.4f}",
        flush=True,
    )

    # --- Ensemble 2: Logistic Regression Meta-Stacker (logit space) ---
    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    meta = LogisticRegression(C=0.5, max_iter=500, random_state=SEED)
    meta.fit(_logit(oof_mat), y_tr)
    st_oof = meta.predict_proba(_logit(oof_mat))[:, 1]
    st_val = meta.predict_proba(_logit(val_mat))[:, 1]
    st_test = meta.predict_proba(_logit(test_mat))[:, 1]
    st_thr, _ = choose_threshold(y_tr, st_oof)
    m_va = binary_metrics(y_va, st_val, st_thr)
    m_te = binary_metrics(y_te, st_test, st_thr)
    rows.append({
        "model": "Ensemble_Logit_Stacking", "n_features": tr_full.shape[1], "threshold_oof": st_thr,
        "val_accuracy": m_va["accuracy"], "val_precision": m_va["precision"], "val_recall": m_va["recall"],
        "val_f1": m_va["f1"], "val_roc_auc": m_va["roc_auc"], "val_ap": m_va["average_precision"],
        "test_accuracy": m_te["accuracy"], "test_precision": m_te["precision"], "test_recall": m_te["recall"],
        "test_f1": m_te["f1"], "test_roc_auc": m_te["roc_auc"], "test_ap": m_te["average_precision"],
        "test_tn": m_te["tn"], "test_fp": m_te["fp"], "test_fn": m_te["fn"], "test_tp": m_te["tp"],
        "seconds": 0.0,
    })
    print(
        f"  Ensemble_Stack  | Val: Acc={m_va['accuracy']:.4f}, F1={m_va['f1']:.4f}, AUC={m_va['roc_auc']:.4f}, AP={m_va['average_precision']:.4f} "
        f"| Test: Acc={m_te['accuracy']:.4f}, F1={m_te['f1']:.4f}, AUC={m_te['roc_auc']:.4f}, AP={m_te['average_precision']:.4f}",
        flush=True,
    )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(PUSH_OUT / "push_metrics.csv", index=False)
    write_json(PUSH_OUT / "ensemble_weights.json", {
        "models": model_names,
        "blend_weights": {m: float(w) for m, w in zip(model_names, weights)},
        "stack_coef": {m: float(c) for m, c in zip(model_names, meta.coef_[0])},
        "stack_intercept": float(meta.intercept_[0]),
        "n_features": int(tr_full.shape[1]),
    })
    print("\nSelesai! Hasil disimpan di:", PUSH_OUT, flush=True)


if __name__ == "__main__":
    main()
