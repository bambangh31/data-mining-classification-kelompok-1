"""Patient-grouped pilot on the public Oslo emergency department cohort."""

import argparse
from pathlib import Path
from string import ascii_uppercase

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from src.comparison import make_models, prepare_tabpfn
from src.mining import binary_metrics, positive_probability
from src.preprocess import write_json
from src.week12 import choose_threshold, sha


SEED = 42
TABPFN_TRAIN_LIMIT = 600
NUMERIC = [
    "Age", "SNA", "SGLU", "Glucose corrected sodium", "SK", "SCA", "SALB",
    "Albumin corrected calcium", "SPO", "SMG", "Free calcium",
]
CATEGORICAL = ["Gender", "Department", "primary_icd"]


def run(source: Path, output: Path):
    data = pd.read_excel(source, sheet_name="Data",
                         dtype={"Main condition": str, "Other conditions": str})
    diagnosis = data["Main condition"].fillna("") + " " + data["Other conditions"].fillna("")
    diabetes = diagnosis.str.contains(r"\bE1[0-4](?:[0-9.]|\b)", case=False)
    cohort = data.loc[diabetes]
    days = pd.to_numeric(cohort["Readmission nr days"], errors="raise")
    y = days.between(1, 29).to_numpy(dtype=int)
    groups = cohort["ID-number"].to_numpy()
    if pd.isna(groups).any() or not days.dropna().between(1, 30).all():
        raise ValueError("Unexpected patient ID or outcome in the public file.")

    x = cohort[NUMERIC + ["Gender", "Department"]].copy()
    x[NUMERIC] = x[NUMERIC].apply(pd.to_numeric, errors="coerce")
    x["primary_icd"] = cohort["Main condition"].str.upper().str.extract(r"([A-Z][0-9]{2})")[0].fillna("")
    other = cohort["Other conditions"].fillna("")
    chapters = []
    for letter in ascii_uppercase:
        column = f"secondary_chapter_{letter}"
        x[column] = other.str.contains(rf"\b{letter}[0-9]{{2}}", case=False).astype(int)
        chapters.append(column)

    splitter = StratifiedGroupKFold(n_splits=5, random_state=SEED, shuffle=True)
    folds = [holdout for _, holdout in splitter.split(x, y, groups)]
    splits = {"train": np.concatenate(folds[2:]), "validation": folds[1], "test": folds[0]}
    group_sets = [set(groups[index]) for index in splits.values()]
    if sum(map(len, group_sets)) != len(set.union(*group_sets)):
        raise ValueError("Patients occur in more than one split.")
    split_counts = {
        name: {"visits": len(index), "patients": len(set(groups[index])),
               "positives": int(y[index].sum())}
        for name, index in splits.items()
    }
    print(split_counts, flush=True)
    train, validation, test = splits.values()
    encoder = ColumnTransformer([
        ("labs", SimpleImputer(strategy="median", add_indicator=True), NUMERIC),
        ("secondary", "passthrough", chapters),
        ("categorical", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                      sparse_output=False), CATEGORICAL),
    ]).set_output(transform="pandas").fit(x.iloc[train])
    columns = [f"feature_{i}" for i in range(len(encoder.get_feature_names_out()))]
    matrices = {
        name: encoder.transform(x.iloc[index]).set_axis(columns, axis=1).astype(np.float32)
        for name, index in splits.items()
    }
    torch.set_num_threads(2)
    models = make_models(seed=SEED, device="cpu", tabpfn_estimators=1)
    results = []
    output.mkdir(parents=True, exist_ok=True)
    for name in ("NGBoost", "LightGBM", "TabPFN"):
        print(f"Evaluating {name}", flush=True)
        model = models[name]
        fit_x, fit_y = matrices["train"], y[train]
        vx, tx = matrices["validation"], matrices["test"]
        original_fit_rows = len(fit_y)
        if name == "TabPFN":
            fit_x, fit_y, selected, _ = prepare_tabpfn(
                fit_x.to_numpy(), fit_y, seed=SEED, train_limit=TABPFN_TRAIN_LIMIT,
            )
            original_fit_rows = len(selected)
            vx, tx = vx.to_numpy(), tx.to_numpy()
        model.fit(fit_x, fit_y)
        validation_scores = positive_probability(model, vx)
        threshold, _ = choose_threshold(y[validation], validation_scores)
        test_scores = positive_probability(model, tx)
        precision, recall, _ = precision_recall_curve(y[test], test_scores)
        results.append({
            "model": name, "train_rows_before_ros": original_fit_rows,
            "fit_rows": len(fit_y), "threshold": threshold,
            **binary_metrics(y[test], test_scores, threshold),
            "any_test_threshold_reaches_080": bool(
                ((precision[:-1] >= .8) & (recall[:-1] >= .8)).any()
            ),
        })
        pd.DataFrame(results).to_csv(output / "test_metrics.csv", index=False)
        print(results[-1], flush=True)
    write_json(output / "experiment.json", {
        "source_doi": "10.5061/dryad.f3h26j3", "sha256": sha(source), "seed": SEED,
        "cohort": "ED visits with ICD-10 E10-E14 at discharge",
        "target": "Recorded readmission on days 1–29; blank and day 30 treated as negative",
        "limitations": ["Inpatient status and chronological split cannot be verified from the public workbook.",
                        "Follow-up completeness and readmissions elsewhere cannot be verified."],
        "splits": split_counts, "patient_overlap": 0,
        "threshold": "Validation F1 maximization", "tabpfn": "v2 CPU, one estimator, train-only ROS",
        "tabpfn_train_limit_before_ros": TABPFN_TRAIN_LIMIT,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
