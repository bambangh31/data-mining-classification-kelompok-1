"""Evaluate native-category CatBoost on the project's UCI validation split."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier, __version__ as catboost_version
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.week12 import choose_threshold


def run(data, output):
    schema = json.loads((data / "feature_schema.json").read_text(encoding="utf-8"))
    categories = schema["categorical_features"]
    features, labels, patients = {}, {}, {}
    for split in ("train", "validation"):
        features[split] = pd.read_csv(
            data / f"X_{split}.csv", dtype={column: "string" for column in categories},
            keep_default_na=False, na_values=[""],
        )
        features[split][categories] = features[split][categories].fillna("__MISSING__")
        labels[split] = pd.read_csv(data / f"y_{split}.csv").target.to_numpy()
        ids = pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        if len(features[split]) != len(labels[split]) or len(ids) != len(labels[split]) or ids.patient_nbr.isna().any():
            raise ValueError(f"Invalid row alignment or patient IDs in {split}.")
        patients[split] = set(ids.patient_nbr)
    if patients["train"] & patients["validation"]:
        raise ValueError("Patient overlap between train and validation.")

    y_train, y_val = labels["train"], labels["validation"]
    common = dict(iterations=600, depth=6, learning_rate=0.05, eval_metric="AUC",
                  random_seed=42, thread_count=6, allow_writing_files=False)
    records = []
    for variant, options in (("native_categories", {}),
                             ("native_categories_weighted", {"auto_class_weights": "SqrtBalanced"})):
        print(f"Training CatBoost {variant}", flush=True)
        model = CatBoostClassifier(**common, **options)
        model.fit(features["train"], y_train, cat_features=categories,
                  eval_set=(features["validation"], y_val), early_stopping_rounds=60, verbose=100)
        probability = positive_probability(model, features["validation"])
        threshold, _ = choose_threshold(y_val, probability)
        precision, recall, cutoffs = precision_recall_curve(y_val, probability)
        precision, recall = precision[:len(cutoffs)], recall[:len(cutoffs)]
        row = {"variant": variant, "trees": model.tree_count_, "threshold": threshold,
               **binary_metrics(y_val, probability, threshold),
               "max_precision_at_recall_08": float(precision[recall >= .8].max()),
               "thresholds_with_precision_and_recall_over_08": int(np.count_nonzero((precision > .8) & (recall > .8)))}
        records.append(row)
        print(f"{variant}: F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}, "
              f"precision at recall >= .8: {row['max_precision_at_recall_08']:.4f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "catboost_version": catboost_version,
        "configuration": common,
        "weighted_variant": {"auto_class_weights": "SqrtBalanced"},
        "training_rows": len(y_train),
        "validation_rows": len(y_val),
        "categorical_columns": categories,
        "patient_overlap": 0,
        "selection": "Early stopping on validation ROC-AUC; threshold maximizing validation F1.",
        "test_evaluated": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/catboost-readmission")
    args = parser.parse_args()
    run(args.data, args.output)
