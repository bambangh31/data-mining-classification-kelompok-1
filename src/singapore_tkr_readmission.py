"""Exploratory prediction of related readmission after elective knee surgery."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder

from src.comparison import make_models, prepare_tabpfn
from src.mining import binary_metrics, positive_probability
from src.preprocess import write_json
from src.week12 import choose_threshold, sha


SEED = 42
NUMERIC = ["BMI", "Age", "Hb", "Length of Stay in Days", "Operation Duration (mins)",
           "Periop Blood units"]
CATEGORICAL = ["Race", "Gender", "ASA Status", "Type of Anaesthesia", "Smoking",
               "OSA", "H/O CHF (CCF, rales, CXR congestion)", "H/O CVA (TIA or CVA)",
               "DM on insulin"]


def run(source: Path, output: Path):
    admissions = pd.read_excel(source, sheet_name="Dataset")
    events = pd.read_excel(source, sheet_name="Readmission", header=1)
    days = -pd.to_numeric(events["Day difference between readmit date and first discharge date"])
    positive_ids = set(events.loc[
        days.between(1, 29) & events["Related or unrelated"].eq("Related"), "Index Number"
    ])
    unilateral = admissions.loc[admissions["Procedure Description"].eq("Unilateral")]
    cohort = unilateral.loc[unilateral["DM"].eq("Yes")]
    groups = cohort["Index"].to_numpy()
    y = cohort["Index"].isin(positive_ids).to_numpy(dtype=int)
    if pd.isna(groups).any() or len(set(groups[y == 1])) != int(y.sum()):
        raise ValueError("A positive event cannot be linked to exactly one cohort record.")
    x = cohort[NUMERIC + CATEGORICAL].copy()
    x[NUMERIC] = x[NUMERIC].apply(pd.to_numeric, errors="coerce")
    x[CATEGORICAL] = x[CATEGORICAL].fillna("Unknown").astype(str)

    # Assign equal numbers of event patients to each fold. Negative-only groups
    # retain all their repeated records in one fold.
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    patient_labels = cohort.assign(target=y).groupby("Index")["target"].max()
    folds = [
        np.flatnonzero(cohort["Index"].isin(patient_labels.index[holdout]))
        for _, holdout in splitter.split(patient_labels, patient_labels)
    ]
    fold_counts = [int(y[fold].sum()) for fold in folds]
    if min(fold_counts) == 0:
        raise ValueError("Each validation and test fold needs at least one positive case.")

    torch.set_num_threads(2)
    model_names = ("NGBoost", "LightGBM", "TabPFN")
    fold_results = []
    decisions = {name: np.zeros(len(y), dtype=int) for name in model_names}
    for i, test in enumerate(folds):
        validation = folds[(i + 1) % len(folds)]
        train = np.concatenate([folds[(i + offset) % len(folds)] for offset in (2, 3)])
        encoder = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ]).set_output(transform="pandas").fit(x.iloc[train])
        columns = [f"feature_{j}" for j in range(len(encoder.get_feature_names_out()))]
        train_x, validation_x, test_x = [
            encoder.transform(x.iloc[index]).set_axis(columns, axis=1).astype(np.float32)
            for index in (train, validation, test)
        ]
        models = make_models(seed=SEED, device="cpu", tabpfn_estimators=1)
        models["NGBoost"].set_params(minibatch_frac=1.0)
        for name in model_names:
            fit_x, fit_y = train_x, y[train]
            vx, tx = validation_x, test_x
            if name == "TabPFN":
                fit_x, fit_y, _, _ = prepare_tabpfn(train_x.to_numpy(), fit_y, seed=SEED)
                vx, tx = validation_x.to_numpy(), test_x.to_numpy()
            model = models[name].fit(fit_x, fit_y)
            threshold, _ = choose_threshold(y[validation], positive_probability(model, vx))
            scores = positive_probability(model, tx)
            decisions[name][test] = scores >= threshold
            fold_results.append({
                "model": name, "fold": i + 1, "threshold": threshold, "fit_rows": len(fit_y),
                "test_positives": fold_counts[i], **binary_metrics(y[test], scores, threshold),
            })
        print(f"Fold {i + 1} complete", flush=True)

    fold_table = pd.DataFrame(fold_results)
    summary = []
    for name, predicted in decisions.items():
        model_folds = fold_table.loc[fold_table.model.eq(name)]
        summary.append({
            "model": name,
            "precision": precision_score(y, predicted, zero_division=0),
            "recall": recall_score(y, predicted),
            "f1": f1_score(y, predicted),
            "mean_fold_roc_auc": model_folds["roc_auc"].mean(),
            **{key: int(model_folds[key].sum()) for key in ("tn", "fp", "fn", "tp")},
        })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(output / "oof_metrics.csv", index=False)
    fold_table.to_csv(output / "fold_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "source_doi": "10.5061/dryad.73250", "sha256": sha(source), "seed": SEED,
        "cohort": "Unilateral elective knee arthroplasty admissions with documented diabetes",
        "outcome": "Surgery-related readmission on days 1–29 after discharge",
        "source_unilateral_positives": int(unilateral["Index"].isin(positive_ids).sum()),
        "visits": len(y), "patients": len(set(groups)), "positives": int(y.sum()),
        "fold_positives": fold_counts, "threshold": "Validation F1 maximization in each fold",
        "ngboost_minibatch_frac": 1.0,
        "tabpfn": "v2 CPU, one estimator, train-only ROS",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.output)
