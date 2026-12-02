"""Approximate the LightGBM experiment in arXiv:2406.19980 on UCI Diabetes."""

import argparse
from pathlib import Path

from lightgbm import LGBMClassifier
import pandas as pd
from scipy import sparse
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler

from src.mining import binary_metrics, positive_probability
from src.preprocess import IDS, ROOT, TARGET, build_transformer, clean_data, load_data, make_target, write_json
from src.week12 import choose_threshold


def split(frame, indices, seed, size, by_patient):
    if by_patient:
        splitter = GroupShuffleSplit(n_splits=1, test_size=size, random_state=seed)
        train, rest = next(splitter.split(indices, groups=frame.patient_nbr.iloc[indices]))
        return indices[train], indices[rest]
    return train_test_split(indices, test_size=size, random_state=seed)


def predict(frame, target, train, evaluate, include_ids):
    features = frame.drop(columns=IDS + [TARGET])
    transformer, _ = build_transformer(features.iloc[train], min_frequency=1)
    x_train = transformer.fit_transform(features.iloc[train])
    x_evaluate = transformer.transform(features.iloc[evaluate])
    if include_ids:
        ids = frame[IDS].astype(float)
        scaler = StandardScaler().fit(ids.iloc[train])
        x_train = sparse.hstack([x_train, scaler.transform(ids.iloc[train])], format="csr")
        x_evaluate = sparse.hstack([x_evaluate, scaler.transform(ids.iloc[evaluate])], format="csr")
    model = LGBMClassifier(random_state=42, n_jobs=4, verbosity=-1)
    model.fit(x_train, target.iloc[train])
    return positive_probability(model, x_evaluate)


def evaluate_cohort(frame, cohort, target, group_kfold=False):
    indices = frame.index.to_numpy()
    if group_kfold:
        folds = GroupKFold(n_splits=5, shuffle=True, random_state=42)
        partitions = ((True, train, test) for train, test in folds.split(frame, groups=frame.patient_nbr))
    else:
        partitions = ((by_patient, *split(frame, indices, 42, 0.30, by_patient))
                      for by_patient in (True, False))
    rows = []
    for fold, (by_patient, train, test) in enumerate(partitions, start=1):
        development, validation = split(frame, train, 42, 0.20, by_patient)
        overlap = len(set(frame.patient_nbr.iloc[train]) & set(frame.patient_nbr.iloc[test]))
        if by_patient and overlap:
            raise ValueError("Grouped partitions must have no common patients.")
        for include_ids in (False, True):
            val_scores = predict(frame, target, development, validation, include_ids)
            threshold, _ = choose_threshold(target.iloc[validation], val_scores)
            scores = predict(frame, target, train, test, include_ids)
            for threshold_mode, cutoff in (("fixed", 0.5), ("validation_f1", threshold)):
                rows.append({
                    "cohort": cohort,
                    "split": "patient" if by_patient else "encounter",
                    "identifiers_as_features": include_ids,
                    "patient_overlap": overlap,
                    "train_rows": len(train),
                    "test_rows": len(test),
                    "test_positive": int(target.iloc[test].sum()),
                    "threshold_mode": threshold_mode,
                    "threshold": cutoff,
                    **binary_metrics(target.iloc[test], scores, cutoff),
                })
                if group_kfold:
                    rows[-1]["fold"] = fold
            print(f"{cohort}, split={rows[-1]['split']}, fold={fold}, IDs={include_ids}, "
                  f"F1 test={rows[-1]['f1']:.4f}, ROC-AUC={rows[-1]['roc_auc']:.4f}", flush=True)
    return rows


def run(source, output, any_readmission=False, group_kfold=False):
    raw, digest = load_data(source, ROOT / "data/raw")
    complete = raw.replace({"?": pd.NA, "": pd.NA}).dropna()
    frame, _ = clean_data(raw)
    complete_frame = frame.loc[frame.encounter_id.isin(complete.encounter_id)].reset_index(drop=True)
    cohorts = {"project_eligible": frame, "raw_complete_case": complete_frame}
    rows = []
    for cohort, visits in cohorts.items():
        target = (visits[TARGET].ne("NO").astype("int8").rename("target")
                  if any_readmission else make_target(visits, "binary"))
        rows.extend(evaluate_cohort(visits, cohort, target, group_kfold))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "test_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "reference": "https://arxiv.org/abs/2406.19980",
        "raw_csv_sha256": digest,
        "raw_rows": len(raw),
        "raw_complete_cases": len(complete),
        "raw_complete_case_labels": complete[TARGET].value_counts().to_dict(),
        "cohorts": {
            "project_eligible": len(frame),
            "raw_complete_case": len(complete_frame),
            "raw_complete_case_rule": "Require all original fields before normalizing administrative codes.",
        },
        "preprocessing": "Existing eligibility rules, train-only imputation and scaling, one-hot categories.",
        "target": "<30 or >30 vs NO" if any_readmission else "<30 vs NO or >30",
        "seed": 42,
        "outer_split": "Five GroupKFold folds by patient" if group_kfold else "70/30 by patient or encounter",
        "validation_f1": "Threshold chosen from 20% of outer train; final model refit on outer train.",
        "model": "LightGBM default hyperparameters apart from seed, threads, and verbosity.",
        "test_scope": "Exploratory reproduction; these partitions can overlap historical project data.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/diabetic_data.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--any-readmission", action="store_true",
                        help="Diagnose the effect of combining both readmission labels.")
    parser.add_argument("--group-kfold", action="store_true", help="Evaluate five patient-disjoint folds.")
    args = parser.parse_args()
    default_dir = "paper-lightgbm-any-readmission" if args.any_readmission else "paper-lightgbm"
    if args.group_kfold:
        default_dir += "-group-kfold"
    run(args.source, args.output or ROOT / "results" / default_dir, args.any_readmission, args.group_kfold)
