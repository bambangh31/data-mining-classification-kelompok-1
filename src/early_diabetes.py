"""Screen the UCI early-stage diabetes dataset with five-fold validation."""

import argparse
from io import BytesIO
from importlib.metadata import version
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from src.comparison import MODELS, make_models, prepare_tabpfn
from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.week12 import sha


SEED = 42
URL = "https://archive.ics.uci.edu/static/public/529/early+stage+diabetes+risk+prediction+dataset.zip"
FILENAME = "diabetes_data_upload.csv"


def load_data(path):
    if not path.is_file():
        with urlopen(URL, timeout=30) as response, ZipFile(BytesIO(response.read())) as archive:
            contents = archive.read(FILENAME)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)

    frame = pd.read_csv(path, na_values=["?"])
    profiles = frame.columns.drop("class").tolist()
    if frame.isna().any().any() or frame.groupby(profiles)["class"].nunique().gt(1).any():
        raise ValueError("Dataset berisi nilai kosong atau profil dengan label bertentangan.")
    unique = frame.drop_duplicates().reset_index(drop=True)
    categorical = unique[profiles].drop(columns="Age")
    encoded = categorical.apply(lambda column: column.map({"Yes": 1, "No": 0, "Male": 1, "Female": 0}))
    if encoded.isna().any().any():
        raise ValueError("Nilai kategorikal di luar format Yes/No atau Male/Female.")
    features = encoded.assign(Age=unique.Age)[profiles]
    if set(unique["class"]) != {"Positive", "Negative"}:
        raise ValueError("Label dataset berbeda dari protokol biner UCI.")
    return features.astype(np.float32), unique["class"].eq("Positive").to_numpy(dtype=int), len(frame)


def run(source, output, model_path=None):
    x, y, raw_rows = load_data(source)
    torch.set_num_threads(2)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(splitter.split(x, y))
    for train_idx, val_idx in folds:
        if set(map(tuple, x.iloc[train_idx].to_numpy())) & set(map(tuple, x.iloc[val_idx].to_numpy())):
            raise ValueError("Profil fitur identik muncul antara train dan validation.")

    rows, fold_rows = [], []
    for name in MODELS:
        probability = np.full(len(y), np.nan)
        model_folds = []
        try:
            for fold, (train_idx, val_idx) in enumerate(folds, start=1):
                model = make_models(seed=SEED, device="cpu", model_path=model_path)[name]
                x_train, y_train = x.iloc[train_idx], y[train_idx]
                if name == "TabPFN":
                    x_train, y_train, _, _ = prepare_tabpfn(x_train.to_numpy(), y_train, seed=SEED)
                model.fit(x_train, y_train)
                x_val = x.iloc[val_idx].to_numpy() if name == "TabPFN" else x.iloc[val_idx]
                probability[val_idx] = positive_probability(model, x_val)
                model_folds.append({"model": name, "fold": fold, "training_rows": len(y_train),
                                    "validation_rows": len(val_idx),
                                    **binary_metrics(y[val_idx], probability[val_idx], .5)})
                print(f"{name}: fold {fold}/{len(folds)}", flush=True)
        except (RuntimeError, OSError, ValueError) as error:
            if name != "TabPFN":
                raise
            rows.append({"model": name, "status": "failed", "error_type": type(error).__name__})
            print(f"{name} gagal: {type(error).__name__}", flush=True)
            continue
        rows.append({"model": name, "status": "completed", "threshold": .5,
                     **binary_metrics(y, probability, .5),
                     "mean_fold_roc_auc": float(np.mean([row["roc_auc"] for row in model_folds]))})
        fold_rows.extend(model_folds)

    output.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(output / "oof_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "fold_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "dataset": "UCI Early Stage Diabetes Risk Prediction", "source_url": URL,
        "license": "CC BY 4.0", "doi": "10.24432/C5VG8H", "csv_sha256": sha(source),
        "raw_rows": raw_rows, "unique_rows_used": len(y), "features": x.columns.tolist(),
        "positive_rows": int(y.sum()), "negative_rows": int((y == 0).sum()),
        "outer_folds": len(folds), "seed": SEED, "threshold_fixed_before_evaluation": .5,
        "tabpfn_checkpoint": "v2", "tabpfn_estimators": 4, "tabpfn_ros": "fold train only",
        "versions": {name: version(name) for name in ("scikit-learn", "lightgbm", "ngboost", "tabpfn", "torch")},
    })
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "tmp/early-diabetes" / FILENAME)
    parser.add_argument("--output", type=Path, default=ROOT / "results/early-diabetes")
    parser.add_argument("--tabpfn-model-path", type=Path)
    args = parser.parse_args()
    table = run(args.source, args.output, args.tabpfn_model_path)
    print(table[["model", "status", "precision", "recall", "f1", "mean_fold_roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
