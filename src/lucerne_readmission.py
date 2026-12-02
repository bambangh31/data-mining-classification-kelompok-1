"""Evaluate readmission models on the public Lucerne general-inpatient cohort."""

import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.comparison import make_models, predict_tabpfn, prepare_tabpfn
from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.week12 import choose_threshold, sha


SEED = 42
TARGET = "Outcome_Readmission_within_30days"
CATEGORIES = (
    "Residence_before_admission", "Admission_type", "Referring_party", "Treatment_type",
    "Insurance", "Discharge_decision", "Residence_after_discharge",
)
EXCLUDED = {
    "EPIC": "published risk score",
    "SQLAPE": "published risk score",
    "LACEp_Prob_REG": "published risk score",
    "Future_Scheduled_Appointments": "availability at discharge not verified in the public extract",
    "Care_after_discharge": "availability at discharge not verified in the public extract",
    "Case_Mix_Effective": "billing measure with unverified availability at discharge",
}


def run(source, output):
    data = pd.read_excel(source, sheet_name="Minimal_dataset")
    labels = data[TARGET]
    if set(labels.unique()) != {0, 1}:
        raise ValueError("Expected a complete binary 30-day readmission label.")
    features = data.drop(columns=[TARGET, *EXCLUDED])
    for column in ("Age", "Current_LOS_Groups"):
        bounds = features[column].str.extract(r"^(\d+)-(\d+)$").astype(float)
        features[column] = bounds.mean(axis=1)
    train, held = train_test_split(
        np.arange(len(labels)), test_size=.30, stratify=labels, random_state=SEED,
    )
    validation, test = train_test_split(
        held, test_size=.50, stratify=labels.iloc[held], random_state=SEED,
    )
    splits = {"train": train, "validation": validation, "test": test}
    continuous = features.columns.difference(CATEGORIES, sort=False).tolist()
    encoder = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), continuous),
        ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORIES)),
    ])
    encoder.set_output(transform="pandas")
    x = {
        "train": encoder.fit_transform(features.iloc[train]).astype(np.float32),
        "validation": encoder.transform(features.iloc[validation]).astype(np.float32),
        "test": encoder.transform(features.iloc[test]).astype(np.float32),
    }
    y = {split: labels.iloc[index].to_numpy(dtype=int) for split, index in splits.items()}

    torch.set_num_threads(2)
    models = make_models(seed=SEED, device="cpu", tabpfn_estimators=1)
    rows = []
    for name in ("NGBoost", "LightGBM", "TabPFN"):
        model = models[name]
        tabpfn = name == "TabPFN"
        display_name = "TabPFN v2 + ROS" if tabpfn else name
        x_train, y_train = x["train"], y["train"]
        original_rows = len(y_train)
        if tabpfn:
            x_train, y_train, subset, _ = prepare_tabpfn(
                x_train.to_numpy(), y_train, seed=SEED, train_limit=500,
            )
            original_rows = len(subset)
        print(f"{display_name}: fit on {len(y_train)} rows", flush=True)
        model.fit(x_train, y_train)
        validation_scores = (predict_tabpfn(model, x["validation"].to_numpy(), batch_size=128)
                             if tabpfn else positive_probability(model, x["validation"]))
        threshold, _ = choose_threshold(y["validation"], validation_scores)
        test_scores = (predict_tabpfn(model, x["test"].to_numpy(), batch_size=128)
                       if tabpfn else positive_probability(model, x["test"]))
        for split, scores in (("validation", validation_scores), ("test", test_scores)):
            rows.append({
                "model": display_name, "split": split, "threshold": threshold,
                "train_rows_before_ros": original_rows, "train_rows_used": len(y_train),
                **binary_metrics(y[split], scores, threshold),
            })
        print(f"{display_name}: complete", flush=True)

    metrics = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "dataset": "Lucerne Cantonal Hospital public minimal dataset",
        "source": "https://doi.org/10.5061/dryad.70rxwdbxw",
        "source_sha256": sha(source),
        "target": TARGET,
        "cohort": "General inpatients; no diabetes indicator or patient ID in public file.",
        "split": "Stratified by outcome, 70/15/15. Publication describes first stay per patient; "
                 "independent ID-based verification is not possible with the public file.",
        "seed": SEED,
        "records": len(labels),
        "positive": int(labels.sum()),
        "splits": {split: {"rows": len(values), "positive": int(values.sum())}
                   for split, values in y.items()},
        "source_features": features.columns.tolist(),
        "encoded_feature_count": x["train"].shape[1],
        "excluded_columns": EXCLUDED,
        "preprocessing": "Age and stay interval midpoints, median imputation and one-hot encoding fit on train.",
        "threshold_rule": "Maximum positive-class F1 on validation, higher threshold breaks ties; applied unchanged to test.",
        "tabpfn": "v2, one estimator on CPU, stratified train-only subset of 500 before ROS.",
        "versions": {name: version(name) for name in
                     ("openpyxl", "scikit-learn", "ngboost", "lightgbm", "tabpfn", "torch")},
    })
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "results/lucerne-readmission-pilot")
    args = parser.parse_args()
    metrics = run(args.source, args.output)
    print(metrics.loc[metrics.split == "test", [
        "model", "threshold", "precision", "recall", "f1", "roc_auc",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
