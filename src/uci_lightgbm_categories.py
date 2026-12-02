"""Compare native LightGBM categories with the archived UCI one-hot run."""

import argparse
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from src.discharge_features import MEDICATIONS, diagnosis_features, medication_features, visit_features
from src.preprocess import IDS, ROOT, TARGET, make_target, write_json
from src.readmission_class_weights import MODELS, metrics
from src.week12 import sha


def run(data: Path, archive_path: Path, output: Path):
    schema = json.loads((data / "feature_schema.json").read_text(encoding="utf-8"))
    categorical = schema["categorical_features"]
    features = schema["numeric_features"] + categorical
    string_columns = set(IDS + categorical + MEDICATIONS)
    frame = pd.read_csv(data / "cleaned.csv", usecols=set(IDS + [TARGET] + features + MEDICATIONS),
                        dtype={name: str for name in string_columns})
    frame = frame.set_index("encounter_id", verify_integrity=True)
    partitions, labels, patients = {}, {}, {}
    for split in ("train", "validation"):
        ids = pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        part = frame.loc[ids.encounter_id].reset_index(drop=True)
        patients[split] = set(ids.patient_nbr)
        labels[split] = pd.read_csv(data / f"y_{split}.csv")["target"].to_numpy()
        if (ids.encounter_id.duplicated().any() or not part.patient_nbr.equals(ids.patient_nbr)
                or not np.array_equal(make_target(part, "binary"), labels[split])):
            raise ValueError(f"Feature and target rows differ in {split}.")
        partitions[split] = part.drop(columns=["patient_nbr", TARGET])
    if patients["train"] & patients["validation"]:
        raise ValueError("Patient overlap between train and validation.")

    rows = []
    validation_y = labels["validation"]
    with ZipFile(archive_path) as archive:
        for name in MODELS:
            scores = pd.read_csv(BytesIO(archive.read(f"models/validation_predictions_{name}.csv")),
                                 float_precision="round_trip")
            if not np.array_equal(scores["y_true"], validation_y):
                raise ValueError(f"Archived validation labels differ for {name}.")
            rows.append(metrics(name, "colab_reference", validation_y, scores["probability"].to_numpy()))

    configurations = (
        ("native_same_tree_settings", False, {}),
        ("native_grouped_diagnoses", True, {}),
        ("native_grouped_regularized", True,
         {"num_leaves": 15, "min_child_samples": 100, "cat_smooth": 25.0}),
    )
    base_parameters = dict(objective="binary", n_estimators=500, learning_rate=.03,
                           num_leaves=31, min_child_samples=40, colsample_bytree=.9,
                           reg_lambda=1., random_state=42, n_jobs=2, verbosity=-1)
    for name, engineered, overrides in configurations:
        train, validation = (partitions[split] for split in ("train", "validation"))
        if engineered:
            train, validation = (
                pd.concat([part[features], diagnosis_features(part), medication_features(part), visit_features(part)],
                          axis=1)
                for part in (train, validation)
            )
        else:
            train, validation = train[features].copy(), validation[features].copy()
        for column in train.select_dtypes(include=["object", "string"]).columns:
            train[column] = train[column].astype("category")
            validation[column] = validation[column].astype(train[column].dtype)
        model = LGBMClassifier(**(base_parameters | overrides)).fit(train, labels["train"])
        scores = model.booster_.predict(validation)
        result = metrics("LightGBM", name, validation_y, scores)
        rows.append(result)
        print(f"{name}: ROC-AUC={result['roc_auc']:.4f}, F1={result['f1']:.4f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "input_sha256": sha(data / "cleaned.csv"), "reference_sha256": sha(archive_path),
        "train_rows": len(labels["train"]), "validation_rows": len(validation_y),
        "patient_overlap": 0, "seed": 42, "test_evaluated": False,
        "threshold_selection": "Descriptive maximum F1 on validation for each configuration.",
        "base_lightgbm_parameters": base_parameters,
        "configurations": {name: {"engineered_features": engineered, "overrides": overrides}
                           for name, engineered, overrides in configurations},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-categories")
    args = parser.parse_args()
    run(args.data, args.archive, args.output)
