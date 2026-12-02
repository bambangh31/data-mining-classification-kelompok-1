"""Combine TabPFN scores from patient-disjoint, oversampled UCI training subsets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from src.comparison import make_models, prepare_tabpfn
from src.mining import make_feature_adapter, positive_probability
from src.preprocess import ROOT, write_json
from src.readmission_class_weights import metrics
from src.uci_ngboost_clinical import load_clinical_partitions
from src.uci_tabpfn_clinical import SEED, TRAIN_LIMIT, validation_subset
from src.week12 import choose_threshold, sha


BAGS = 5


def run(data: Path, output: Path):
    _, matrices, labels = load_clinical_partitions(data)
    yt, yv = labels.values()
    patient_ids = {
        split: pd.read_csv(data / f"ids_{split}.csv", dtype=str)["patient_nbr"].to_numpy()
        for split in ("train", "validation")
    }
    evaluation, evaluation_folds = validation_subset(yv, patient_ids["validation"])
    yv = yv[evaluation]
    adapter = make_feature_adapter(matrices["train"], seed=SEED)
    train = adapter.transform(matrices["train"]).astype(np.float32)
    validation = adapter.transform(matrices["validation"][evaluation]).astype(np.float32)

    torch.set_num_threads(2)
    remaining = np.arange(len(yt))
    bag_scores, bag_details = [], []
    for bag in range(1, BAGS + 1):
        xt, yb, positions, _ = prepare_tabpfn(
            train[remaining], yt[remaining], seed=SEED + bag - 1, train_limit=TRAIN_LIMIT,
        )
        original_rows = remaining[positions]
        selected_patients = np.unique(patient_ids["train"][original_rows])
        remaining = remaining[~np.isin(patient_ids["train"][remaining], selected_patients)]
        model = make_models(seed=SEED, device="cpu", tabpfn_estimators=1)["TabPFN"]
        model.set_params(categorical_features_indices=[])
        model.fit(xt, yb)
        bag_scores.append(positive_probability(model, validation))
        bag_details.append({
            "bag": bag, "patients": len(selected_patients), "rows_before_ros": len(original_rows),
            "positive_rows_before_ros": int(yt[original_rows].sum()), "rows_after_ros": len(yb),
        })
        print(f"Completed TabPFN subset {bag}/{BAGS}", flush=True)

    variants = {f"bag_{number}": scores for number, scores in enumerate(bag_scores, start=1)}
    variants["mean_all_bags"] = np.mean(bag_scores, axis=0)
    rows = []
    for name, scores in variants.items():
        prediction = np.zeros(len(yv), dtype=bool)
        for fit, holdout in evaluation_folds:
            cutoff, _ = choose_threshold(yv[fit], scores[fit])
            prediction[holdout] = scores[holdout] >= cutoff
        tn, fp, fn, tp = confusion_matrix(yv, prediction, labels=[0, 1]).ravel()
        cutoff_audit = metrics("TabPFN", name, yv, scores)
        rows.append({
            "configuration": name, "precision": precision_score(yv, prediction, zero_division=0),
            "recall": recall_score(yv, prediction), "f1": f1_score(yv, prediction),
            **{key: cutoff_audit[key] for key in ("roc_auc", "average_precision",
                                                  "max_precision_at_recall_08",
                                                  "thresholds_with_precision_and_recall_over_08")},
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "source_sha256": sha(data / "cleaned.csv"), "seed": SEED, "bags": bag_details,
        "validation_rows": len(yv), "validation_positives": int(yv.sum()),
        "validation_patients": len(set(patient_ids["validation"][evaluation])), "test_evaluated": False,
        "ensemble": "Arithmetic mean of five TabPFN v2 CPU estimators fit on disjoint patient subsets.",
        "threshold": "Maximum F1 on complementary patient-grouped validation folds.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-tabpfn-bagging")
    args = parser.parse_args()
    run(args.data, args.output)
