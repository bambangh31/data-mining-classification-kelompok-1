"""Compare a moderate train-only SMOTENC intervention with the current UCI models."""

import argparse
import json

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import StandardScaler

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_history_additions import MODELS
from src.uci_history_class_weights import OUTPUT as WEIGHT_OUTPUT
from src.uci_history_pruning import prepare_folds, save_metrics, threshold_policies
from src.uci_history_stepwise import cross_predict
from src.uci_push_performance import OUTPUT_DIR, SEED, load_all_splits

OUTPUT = OUTPUT_DIR / "history_smotenc"
RATIO = 0.30
POLICY = "f1_maks"


def resample_training(fit, y, fold):
    inputs = fit.copy()
    numeric = inputs.select_dtypes(include="number").columns
    categorical = inputs.columns.difference(numeric, sort=False)
    binary_flags = [column for column in numeric if set(inputs[column].dropna().unique()).issubset({0, 1})]
    numeric = numeric.drop(binary_flags)
    indicators = inputs[numeric].isna().add_suffix("__imputed")
    indicators = indicators.loc[:, indicators.any()]
    numeric_values = inputs[numeric].fillna(inputs[numeric].median()).fillna(0)
    scaler = StandardScaler()
    inputs[numeric] = scaler.fit_transform(numeric_values)
    inputs[categorical] = inputs[categorical].fillna("missing").astype(str)
    inputs[binary_flags] = inputs[binary_flags].fillna(-1).astype(str)
    for indicator in indicators:
        inputs[indicator] = indicators[indicator].astype(str)

    sampler = SMOTENC(
        categorical_features=[*categorical, *binary_flags, *indicators], sampling_strategy=RATIO,
        random_state=SEED + fold, k_neighbors=5,
    )
    result, target = sampler.fit_resample(inputs, y)
    if not np.array_equal(target[:len(y)], y):
        raise ValueError("SMOTENC did not preserve the original training-row order")
    synthetic = result.iloc[len(fit):].copy()
    synthetic[numeric] = scaler.inverse_transform(synthetic[numeric])
    for column in numeric:
        values = fit[column].dropna()
        if values.mod(1).eq(0).all():
            synthetic[column] = synthetic[column].round()
    for column in binary_flags:
        synthetic[column] = pd.to_numeric(synthetic[column]).replace(-1, np.nan)
    for indicator in indicators:
        column = indicator.removesuffix("__imputed")
        synthetic[column] = synthetic[column].mask(synthetic[indicator].eq("True"))
    return pd.concat([fit, synthetic[fit.columns]], ignore_index=True), target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    model = args.model
    spec = json.loads((WEIGHT_OUTPUT / f"{model}_locked.json").read_text(encoding="utf-8"))
    prior = pd.read_csv(WEIGHT_OUTPUT / f"{model}_validation.csv", float_precision="round_trip")
    names = ["bobot_1", spec["selected_variant"]]
    prior = prior[prior.policy.eq(POLICY) & prior.variant.isin(names)]
    if len(prior) != len(names):
        raise ValueError("Expected the unweighted and selected class-weight comparators")
    prior = prior.drop(columns=prior.filter(regex="^delta_").columns)
    columns = spec["columns"]
    history = [column for column in columns if column.startswith("hist_")]
    original = [column for column in columns if not column.startswith(("hist_", "te_", "freq_"))]
    parts = load_all_splits(("train", "validation"))
    frames = [pd.concat([part["df"][original], build_causal_history_features(part["df"], part["ids"])[history]],
                        axis=1, verify_integrity=True) for part in parts.values()]
    y = parts["train"]["y"]
    folds = prepare_folds(*frames, y, parts["train"]["groups"])
    oof, validation, _ = cross_predict(
        model, folds, y, columns, "SMOTENC", workers=args.workers, resample=resample_training,
    )
    cutoff = threshold_policies(y, oof)[POLICY]
    oof_metrics = binary_metrics(y, oof, cutoff)
    candidate = {
        "model": model, "variant": "smotenc_030", "features": len(columns), "history_features": len(history),
        "activity": "Terapkan SMOTENC dengan rasio positif:negatif 0,30 pada setiap fold latih",
        "positive_weight": 1.0, "policy": POLICY, "threshold": cutoff,
        "oof_accuracy": oof_metrics["accuracy"], "oof_f1": oof_metrics["f1"],
    }
    selected = max([*prior.to_dict("records"), candidate], key=lambda row: row["oof_f1"])["variant"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / f"{model}_protocol.json", {
        "model": model, "ratio_positive_to_negative": RATIO, "folds": 5, "test_evaluated": False,
        "model_columns": columns, "selection_policy": POLICY, "selected_variant": selected,
        "smotenc_threshold_from_training": cutoff,
    })
    candidate.update(binary_metrics(parts["validation"]["y"], validation, cutoff))
    rows = prior.to_dict("records") + [candidate]
    for row in rows:
        row["selected_oof"] = row["variant"] == selected
    save_metrics(OUTPUT / f"{model}_validation.csv", rows, baseline_name="bobot_1")
    print(f"{model}: SMOTENC validation F1 {candidate['f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
