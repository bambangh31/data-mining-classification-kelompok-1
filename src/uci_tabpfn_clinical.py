"""Compare SVD and direct clinical features for TabPFN on the same CPU subset."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OrdinalEncoder

from src.comparison import make_models, prepare_tabpfn
from src.mining import make_feature_adapter, positive_probability
from src.preprocess import ROOT, write_json
from src.readmission_class_weights import metrics
from src.uci_ngboost_clinical import load_clinical_partitions
from src.week12 import choose_threshold, sha


SEED = 42
TRAIN_LIMIT = 500


def validation_subset(yv, patients):
    subset = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    _, evaluation = next(subset.split(yv, yv, patients))
    evaluation_labels = yv[evaluation]
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    evaluation_folds = list(inner.split(evaluation, evaluation_labels, patients[evaluation]))
    if any(set(patients[evaluation[fit]]) & set(patients[evaluation[holdout]])
           for fit, holdout in evaluation_folds):
        raise ValueError("Patient overlap in threshold evaluation.")
    return evaluation, evaluation_folds


def run(data: Path, output: Path):
    raw, sparse, labels = load_clinical_partitions(data)
    train, validation = raw.values()
    yt, yv = labels.values()
    patients = pd.read_csv(data / "ids_validation.csv", dtype=str)["patient_nbr"].to_numpy()
    evaluation, evaluation_folds = validation_subset(yv, patients)
    evaluation_labels = yv[evaluation]
    adapter = make_feature_adapter(sparse["train"], seed=SEED)
    svd_train = adapter.transform(sparse["train"]).astype(np.float32)
    svd_validation = adapter.transform(sparse["validation"][evaluation]).astype(np.float32)
    balanced_train, balanced_labels, selected, sampler = prepare_tabpfn(
        svd_train, yt, seed=SEED, train_limit=TRAIN_LIMIT,
    )
    fit_rows = selected[sampler.sample_indices_]
    numeric = train.select_dtypes(include="number").columns.tolist()
    categorical = train.columns.difference(numeric).tolist()
    encoder = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
         categorical),
    ]).fit(train)
    clinical_train = encoder.transform(train.iloc[fit_rows]).astype(np.float32)
    clinical_validation = encoder.transform(validation.iloc[evaluation]).astype(np.float32)
    variants = {
        "reference_svd": (balanced_train, svd_validation, []),
        "direct_clinical": (clinical_train, clinical_validation,
                            list(range(len(numeric), clinical_train.shape[1]))),
    }

    torch.set_num_threads(2)
    results = []
    for name, (xt, xv, categorical_indices) in variants.items():
        print(f"Evaluating {name} on {len(xv)} validation rows", flush=True)
        model = make_models(seed=SEED, device="cpu", tabpfn_estimators=1)["TabPFN"]
        model.set_params(categorical_features_indices=categorical_indices)
        model.fit(xt, balanced_labels)
        score = positive_probability(model, xv)
        decisions = np.zeros(len(score), dtype=bool)
        for fit, holdout in evaluation_folds:
            cutoff, _ = choose_threshold(evaluation_labels[fit], score[fit])
            decisions[holdout] = score[holdout] >= cutoff
        result = metrics("TabPFN", name, evaluation_labels, score)
        results.append({
            **result, "features": xt.shape[1],
            "crossfit_precision": precision_score(evaluation_labels, decisions, zero_division=0),
            "crossfit_recall": recall_score(evaluation_labels, decisions),
            "crossfit_f1": f1_score(evaluation_labels, decisions),
        })
        print(f"{name}: cross-fit F1={results[-1]['crossfit_f1']:.4f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "source_sha256": sha(data / "cleaned.csv"), "seed": SEED,
        "train_rows_before_ros": len(selected), "train_rows_after_ros": len(fit_rows),
        "validation_rows": len(evaluation), "validation_positives": int(evaluation_labels.sum()),
        "validation_patients": len(set(patients[evaluation])), "test_evaluated": False,
        "validation_subset": "First holdout of 10 stratified patient-grouped folds.",
        "threshold": "Crossfit metrics use F1 cutoffs from complementary patient-grouped folds.",
        "tabpfn": "v2 CPU, one estimator; both variants use identical ROS rows.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-tabpfn-clinical")
    args = parser.parse_args()
    run(args.data, args.output)
