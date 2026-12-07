"""Benchmark diabetes status classification on the public Kaggle dataset."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.uci_feature_experiments import make_preprocessor
from src.uci_feature_pruning_combo import build_model
from src.week12 import choose_threshold

SOURCE = "https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset"
OUTPUT = ROOT / "results/kaggle-diabetes-prediction"
SEED = 42
TARGET = "diabetes"
COLUMNS = ["gender", "age", "hypertension", "heart_disease", "smoking_history",
           "bmi", "HbA1c_level", "blood_glucose_level"]
LABS = ["HbA1c_level", "blood_glucose_level"]
FEATURE_SETS = {
    "semua_8_fitur": COLUMNS,
    "dua_fitur_lab": LABS,
    "enam_fitur_tanpa_lab": [name for name in COLUMNS if name not in LABS],
}


def split_data(data):
    """Keep identical eight-feature profiles together, including conflicting labels."""
    hashes = pd.util.hash_pandas_object(data[COLUMNS], index=False).to_numpy()
    y = data[TARGET].to_numpy()
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(data[COLUMNS], y, hashes))
    test = folds[0][1]
    validation = folds[1][1]
    train = np.setdiff1d(np.arange(len(data)), np.r_[test, validation])
    splits = {"train": train, "validation": validation, "test": test}
    groups = [set(hashes[indices]) for indices in splits.values()]
    if len(set.union(*groups)) != sum(map(len, groups)):
        raise ValueError("Predictor profile overlap between splits")
    if any(set(y[indices]) != {0, 1} for indices in splits.values()):
        raise ValueError("A split is missing either diabetes outcome")
    return splits


def train_trial(model, variant, frames, targets):
    columns = FEATURE_SETS[variant]
    preprocessing = make_preprocessor(frames["train"][columns], min_frequency=5, sparse_output=False)
    model_fit = build_model(model)
    model_fit.fit(preprocessing.fit_transform(frames["train"][columns]), targets["train"])
    probability = positive_probability(model_fit, preprocessing.transform(frames["validation"][columns]))
    threshold, _ = choose_threshold(targets["validation"], probability)
    validation = binary_metrics(targets["validation"], probability, threshold)
    print(f"{model} / {variant}: validation F1 {validation['f1']:.4f}", flush=True)
    return preprocessing, model_fit, threshold, validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    table = pd.read_csv(args.data)
    if set(table.columns) != {*COLUMNS, TARGET} or set(table[TARGET]) != {0, 1}:
        raise ValueError("Unexpected dataset schema or target")
    data = table.drop_duplicates().reset_index(drop=True)
    splits = split_data(data)
    development = ("train", "validation")
    frames = {name: data.iloc[splits[name]][COLUMNS] for name in development}
    targets = {name: data.iloc[splits[name]][TARGET].to_numpy() for name in development}
    models = ("LightGBM", "NGBoost")
    recipes = [(model, variant) for model in models for variant in FEATURE_SETS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {key: pool.submit(train_trial, *key, frames, targets) for key in recipes}
        trials = {key: future.result() for key, future in futures.items()}

    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "protocol.json", {
        "source": SOURCE, "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "target": TARGET, "target_positive": 1,
        "original_rows": len(table), "exact_duplicate_rows_removed": len(table) - len(data),
        "split_seed": SEED, "split": "60/20/20 with stratified groups of identical eight-predictor profiles",
        "splits": {name: {"rows": len(indices), "positive": int(data.iloc[indices][TARGET].sum())}
                   for name, indices in splits.items()},
        "patient_id_available": False, "threshold_rule": "maximize positive-class F1 on validation",
        "specifications": [{"model": model, "variant": variant, "columns": FEATURE_SETS[variant],
                            "threshold": trial[2]} for (model, variant), trial in trials.items()],
    })

    test = data.iloc[splits["test"]]
    rows = []
    for (model, variant), (preprocessing, model_fit, threshold, validation) in trials.items():
        probability = positive_probability(model_fit, preprocessing.transform(test[FEATURE_SETS[variant]]))
        metrics = binary_metrics(test[TARGET].to_numpy(), probability, threshold)
        rows.append({
            "model": model, "variant": variant, "n_features": len(FEATURE_SETS[variant]),
            "threshold_from_validation": threshold, "validation_f1": validation["f1"],
            **{f"test_{key}": value for key, value in metrics.items()},
        })
    pd.DataFrame(rows).to_csv(args.output / "test_metrics.csv", index=False)
    print(f"Completed {len(rows)} experiments on {len(test):,} held-out records.", flush=True)


if __name__ == "__main__":
    main()
