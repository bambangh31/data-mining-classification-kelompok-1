"""Compare patient-history feature blocks and frozen OOF thresholds on validation."""

import argparse
import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from src.mining import binary_metrics, positive_probability
from src.preprocess import write_json
from src.uci_feature_experiments import make_preprocessor
from src.uci_feature_pruning_combo import build_model
from src.uci_push_performance import (
    HIGH_CARD_COLS,
    OUTPUT_DIR,
    SEED,
    _icd9_group,
    build_unified_features,
    fit_target_freq_encodings,
    load_all_splits,
)

OUTPUT = OUTPUT_DIR / "history_pruning"
ACCURACY_FLOORS = (0.76, 0.78, 0.80, 0.82)
BASELINE = "semua_riwayat"


def variants(columns):
    base = [column for column in columns if not column.startswith("hist_")]
    history = [column for column in columns if column.startswith("hist_")]
    counts = ["hist_prior_encounters", "hist_is_repeat_patient"]
    deltas = [column for column in history if column.startswith("hist_delta_")]
    aggregates = [column for column in history if column.startswith("hist_cum")]
    clinical = [
        "hist_prev_meds_changed", "hist_prev_insulin_changed", "hist_ever_insulin",
        "hist_ever_non_home_discharge", "hist_prev_discharge_disposition_id",
        "hist_changed_discharge_disposition_id", "hist_prev_admission_source_id",
        "hist_changed_admission_source_id", "hist_changed_admission_type",
        "hist_prev_diag_1_band", "hist_same_primary_diag_band",
    ]
    recent_utilization = counts + [
        "hist_prev_number_inpatient", "hist_prev_number_emergency",
        "hist_prev_number_outpatient", "hist_prev_time_in_hospital",
        "hist_cumsum_number_inpatient", "hist_cumsum_number_emergency",
    ]
    definitions = {
        BASELINE: ("Acuan dengan seluruh riwayat", history),
        "tanpa_riwayat": ("Hapus semua fitur riwayat", []),
        "jumlah_kunjungan": ("Pertahankan jumlah kunjungan terdahulu dan indikator kunjungan berulang", counts),
        "utilisasi_ringkas": ("Pertahankan jumlah kunjungan, utilisasi terakhir, dan total akut", recent_utilization),
        "tanpa_delta": ("Hapus perubahan relatif terhadap kunjungan sebelumnya atau rerata historis",
                        [column for column in history if column not in deltas]),
        "tanpa_agregat": ("Hapus rerata, maksimum, jumlah kumulatif, dan delta terhadap rerata",
                         [column for column in history if column not in aggregates and not column.startswith("hist_delta_mean_")]),
        "tanpa_riwayat_klinis": ("Hapus riwayat terapi, status pulang, admisi, dan diagnosis",
                                [column for column in history if column not in clinical]),
    }
    return {name: (activity, base + names, len(names)) for name, (activity, names) in definitions.items()}


def threshold_policies(y, probability):
    """Evaluate all unique score cutoffs on OOF train predictions."""
    order = np.argsort(-probability, kind="stable")
    scores = probability[order]
    end = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    positives = y.sum()
    tp = np.r_[0, np.cumsum(y[order])[end]]
    flagged = np.r_[0, end + 1]
    accuracy = (len(y) - positives + 2 * tp - flagged) / len(y)
    f1 = 2 * tp / (positives + flagged)
    thresholds = np.r_[np.nextafter(scores[0], np.inf), scores[end]]
    policies = {}
    for floor in (0, *ACCURACY_FLOORS):
        eligible = np.flatnonzero(accuracy >= floor)
        if eligible.size:
            best = eligible[np.argmax(f1[eligible])]
            policies["f1_maks" if floor == 0 else f"acc_oof_{floor:.0%}"] = float(thresholds[best])
    return policies


def fit_tree_predictor(model_name, fit, y, fold, *, positive_weight=1.0, resample=None, positive_class=1):
    """Fit the LightGBM or NGBoost recipe and return a frame-to-probability function."""
    ngboost = model_name == "NGBoost"

    def compact(frame):
        if not ngboost:
            return frame
        return frame.assign(**{
            column: _icd9_group(frame[column]) for column in ("diag_1", "diag_2", "diag_3")
            if column in frame.columns
        })

    fit = compact(fit)
    preprocessor = make_preprocessor(fit, min_frequency=250 if ngboost else 10, sparse_output=not ngboost)
    if resample is None:
        x_fit = preprocessor.fit_transform(fit)
    else:
        preprocessor.fit(fit)
        resampled, y = resample(fit, y, fold)
        x_fit = preprocessor.transform(resampled)
    if ngboost:
        model = build_model("NGBoost")
    else:
        model = LGBMClassifier(
            objective="multiclass" if len(np.unique(y)) > 2 else "binary",
            n_estimators=650, learning_rate=0.02, num_leaves=31,
            min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=5.0, random_state=SEED + fold, n_jobs=8, verbosity=-1,
        )
    weights = None if positive_weight == 1.0 else np.where(y == positive_class, positive_weight, 1.0)
    model.fit(x_fit, y, sample_weight=weights)

    def predict(frame, *, prediction_threads=8):
        encoded = preprocessor.transform(compact(frame))
        if ngboost:
            return positive_probability(model, encoded)
        probability = model.booster_.predict(encoded, num_threads=prediction_threads)
        if probability.ndim == 1:
            return probability
        return probability[:, np.flatnonzero(model.classes_ == positive_class).item()]

    return predict


def fold_predictions(model_name, fit, hold, validation, y, fold):
    if model_name in ("CatBoost", "XGBoost"):
        categories = fit.select_dtypes(exclude="number").columns
        frames = [frame.copy() for frame in (fit, hold, validation)]
        for column in categories:
            values = [frame[column].fillna("missing").astype(str) for frame in frames]
            if model_name == "XGBoost":
                dtype = pd.CategoricalDtype(categories=values[0].unique())
                values = [value.astype(dtype) for value in values]
            for frame, value in zip(frames, values):
                frame[column] = value
        x_fit, x_hold, x_val = frames
        if model_name == "CatBoost":
            model = CatBoostClassifier(
                iterations=350, learning_rate=0.04, depth=6, l2_leaf_reg=6.0,
                cat_features=list(categories), thread_count=8, random_seed=SEED + fold,
                allow_writing_files=False, verbose=False,
            )
        else:
            model = XGBClassifier(
                n_estimators=450, learning_rate=0.025, max_depth=5, min_child_weight=25,
                subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=6.0,
                tree_method="hist", enable_categorical=True, max_cat_to_onehot=8,
                random_state=SEED + fold, n_jobs=8,
            )
        model.fit(x_fit, y)
        return positive_probability(model, x_hold), positive_probability(model, x_val)

    predict = fit_tree_predictor(model_name, fit, y, fold)
    return predict(hold), predict(validation)


def evaluate(model, name, definition, folds, y_train, y_val):
    start = time.perf_counter()
    activity, features, n_history = definition
    selected = features + [f"{prefix}_{column}" for column in HIGH_CARD_COLS for prefix in ("te", "freq")]
    oof = np.empty(len(y_train), dtype=float)
    val = np.zeros(len(y_val))
    for fold, (fit_idx, hold_idx, fit, hold, validation) in enumerate(folds, 1):
        oof[hold_idx], val_probability = fold_predictions(
            model, fit[selected], hold[selected], validation[selected], y_train[fit_idx], fold,
        )
        val += val_probability / len(folds)
        print(f"{model} / {name}: fold {fold}/{len(folds)}", flush=True)
    rows = []
    for policy, threshold in threshold_policies(y_train, oof).items():
        oof_metrics = binary_metrics(y_train, oof, threshold)
        metrics = binary_metrics(y_val, val, threshold)
        rows.append({
            "model": model, "variant": name, "activity": activity, "features": len(selected),
            "history_features": n_history, "policy": policy, "threshold": threshold,
            "oof_accuracy": oof_metrics["accuracy"], "oof_f1": oof_metrics["f1"],
            **metrics, "seconds": round(time.perf_counter() - start, 2),
        })
    print(f"{model} / {name}: val F1={rows[0]['f1']:.4f}, accuracy={rows[0]['accuracy']:.4f}", flush=True)
    return rows


def save_metrics(path, rows, baseline_name=BASELINE):
    results = pd.DataFrame(rows)
    metrics = ["accuracy", "f1", "precision", "recall", "roc_auc", "average_precision"]
    baseline = results[results.variant == baseline_name].set_index(["model", "policy"])
    offsets = results.join(baseline[metrics], on=["model", "policy"], rsuffix="_baseline")
    for metric in metrics:
        results[f"delta_{metric}"] = offsets[metric] - offsets[f"{metric}_baseline"]
    results.to_csv(path, index=False)


def prepare_folds(train_frame, validation_frame, y, groups):
    folds = []
    for fit_idx, hold_idx in StratifiedGroupKFold(n_splits=5).split(train_frame, y, groups):
        fit, hold = train_frame.iloc[fit_idx], train_frame.iloc[hold_idx]
        if set(groups[fit_idx]) & set(groups[hold_idx]):
            raise ValueError("Patient overlap within a fold")
        fit_enc, (hold_enc, val_enc) = fit_target_freq_encodings(
            fit, y[fit_idx], groups[fit_idx], [hold, validation_frame], HIGH_CARD_COLS, smoothing=25.0,
        )
        folds.append((fit_idx, hold_idx, pd.concat([fit, fit_enc], axis=1),
                      pd.concat([hold, hold_enc], axis=1), pd.concat([validation_frame, val_enc], axis=1)))
    return folds


def save_feature_sets(output, definitions, finalist):
    write_json(output / "feature_sets.json", {
        "split": "patient-disjoint train and validation",
        "folds": 5,
        "test_evaluated": False,
        "finalist_rule": "highest LightGBM validation F1 with maximum-F1 OOF threshold among pruned variants",
        "finalist": finalist,
        "encoding_columns": HIGH_CARD_COLS,
        "variants": {name: {"activity": activity, "columns_before_encoding": columns, "history": count}
                     for name, (activity, columns, count) in definitions.items()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["LightGBM", "XGBoost", "CatBoost", "NGBoost"])
    args = parser.parse_args()
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    parts = load_all_splits(("train", "validation"))
    tr, va = parts["train"], parts["validation"]
    tr_frame, va_frame = [
        build_unified_features(part["df"], part["ids"], summary["kept_features_stage2"], summary["best_fe_groups"])
        for part in (tr, va)
    ]
    definitions = variants(tr_frame.columns)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    model = args.model or "LightGBM"
    if model == "LightGBM":
        names = list(definitions)
    else:
        finalist = json.loads((OUTPUT / "feature_sets.json").read_text(encoding="utf-8"))["finalist"]
        names = [BASELINE, finalist]

    folds = prepare_folds(tr_frame, va_frame, tr["y"], tr["groups"])
    rows = []
    for name in names:
        rows.extend(evaluate(model, name, definitions[name], folds, tr["y"], va["y"]))
    if model == "LightGBM":
        finalist = max(
            (row for row in rows if row["variant"] != BASELINE and row["policy"] == "f1_maks"),
            key=lambda row: (row["f1"], -row["features"]),
        )["variant"]
        save_metrics(OUTPUT / "validation_metrics.csv", rows)
        save_feature_sets(OUTPUT, definitions, finalist)
    else:
        save_metrics(OUTPUT / f"{model}_validation.csv", rows)


if __name__ == "__main__":
    main()
