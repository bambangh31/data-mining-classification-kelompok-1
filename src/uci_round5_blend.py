"""Screen fixed blends of Rounds 3 and 4 on their archived grouped predictions."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.uci_annual_utilization import paired_f1_interval
from src.uci_f1_routing import classification_metrics
from src.uci_push_performance import DATA_DIR, SEED

RESULTS = ROOT / "results"
OUTPUT = RESULTS / "round5"
MAIN = "Stack_Isotonic_FE3"
SINGLE = "LGB_LeafWise_FE4"
WEIGHTS = (0.25, 0.50, 0.75)
GRID = np.linspace(0.05, 0.55, 101)


def historical_cutoff(y, score):
    """Maximize F1 over the same ascending cutoff grid as Rounds 3 and 4."""
    order = np.argsort(score, kind="stable")
    starts = np.searchsorted(score[order], GRID, side="left")
    true_positive = y.sum() - np.r_[0, np.cumsum(y[order])][starts]
    positive_predictions = len(y) - starts
    f1 = 2 * true_positive / (y.sum() + positive_predictions)
    return float(GRID[np.argmax(f1)])


def load_dev():
    ids, targets = [], []
    for split in ("train", "validation"):
        part = pd.read_csv(DATA_DIR / f"ids_{split}.csv", dtype=np.int64)
        target = pd.read_csv(DATA_DIR / f"y_{split}.csv")["target"].to_numpy(dtype=np.int32)
        if len(part) != len(target):
            raise ValueError(f"Misaligned IDs and targets for {split}")
        ids.append(part)
        targets.append(target)
    if set(ids[0].patient_nbr) & set(ids[1].patient_nbr):
        raise ValueError("Patient overlap between original development partitions")
    dev = pd.concat(ids, ignore_index=True)
    if dev.encounter_id.duplicated().any():
        raise ValueError("Duplicate encounter IDs on the development set")
    return dev, np.concatenate(targets)


def evaluate(y, score, folds, name):
    rows = []
    classified = np.zeros(len(y), dtype=bool)
    for fold, (fit, held) in enumerate(folds, start=1):
        threshold = historical_cutoff(y[fit], score[fit])
        classified[held] = score[held] >= threshold
        rows.append({"model": name, "fold": fold, "rows": len(held), "threshold": threshold,
                     **binary_metrics(y[held], score[held], threshold)})
    return rows, classified


def check_historical_folds(round_number, name, rows):
    path = RESULTS / f"round{round_number}" / "cv_results.json"
    archived = json.loads(path.read_text(encoding="utf-8"))["cv_folds_detail"][name]
    for current, previous in zip(rows, archived, strict=True):
        for metric in ("threshold", "tn", "fp", "fn", "tp", "f1"):
            if not np.isclose(current[metric], previous[metric], rtol=0, atol=1e-12):
                raise ValueError(f"Round {round_number} historical fold does not reproduce: {metric}")


def main():
    dev, y = load_dev()
    patients = dev.patient_nbr.to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(dev, y, patients))
    if any(set(patients[fit]) & set(patients[held]) for fit, held in folds):
        raise ValueError("Patient overlap in a reproduced fold")
    sources = {MAIN: 3, SINGLE: 4}
    probabilities = {}
    for name, round_number in sources.items():
        path = RESULTS / f"round{round_number}" / "oof_predictions.npz"
        with np.load(path, allow_pickle=False) as archive:
            if not np.array_equal(archive["y_dev"], y):
                raise ValueError(f"Round {round_number} labels do not align with current development inputs")
            probabilities[name] = archive[name]
    for i, (_, held) in enumerate(folds, 1):
        with np.load(RESULTS / "round4" / f"fold_{i}_preds.npz", allow_pickle=False) as checkpoint:
            if not np.array_equal(checkpoint[SINGLE], probabilities[SINGLE][held]):
                raise ValueError(f"Round 4 archive does not match its fold {i} checkpoint")

    candidates = {f"blend_{weight:.0%}_FE4": weight for weight in WEIGHTS}
    for name, weight in candidates.items():
        probabilities[name] = (1 - weight) * probabilities[MAIN] + weight * probabilities[SINGLE]
    results, predictions = {}, {}
    for name, score in probabilities.items():
        results[name], predictions[name] = evaluate(y, score, folds, name)
        if name in sources:
            check_historical_folds(sources[name], name, results[name])

    baseline_mean = np.mean([row["f1"] for row in results[MAIN]])
    pooled_baseline = classification_metrics(y, predictions[MAIN])["f1"]
    summary = []
    for name, rows in results.items():
        mean_f1 = np.mean([row["f1"] for row in rows])
        metrics = classification_metrics(y, predictions[name])
        record = {
            "model": name, "lightgbm_weight": candidates.get(name),
            "mean_fold_f1": mean_f1, "std_fold_f1": np.std([row["f1"] for row in rows], ddof=1),
            "delta_mean_fold_f1": mean_f1 - baseline_mean, "delta_pooled_f1": metrics["f1"] - pooled_baseline,
            "mean_fold_roc_auc": np.mean([row["roc_auc"] for row in rows]),
            "mean_fold_ap": np.mean([row["average_precision"] for row in rows]),
            **{f"pooled_{key}": value for key, value in metrics.items()},
        }
        if name in candidates:
            low, high = paired_f1_interval(y, predictions[MAIN], predictions[name], patients)
            record.update(delta_pooled_f1_ci95_low=low, delta_pooled_f1_ci95_high=high)
        summary.append(record)

    best = max([record for record in summary if record["model"] != SINGLE], key=lambda row: row["mean_fold_f1"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(OUTPUT / "summary.csv", index=False)
    pd.DataFrame([row for rows in results.values() for row in rows]).to_csv(OUTPUT / "fold_metrics.csv", index=False)
    write_json(OUTPUT / "protocol.json", {
        "scope": "retrospective comparison using archived development predictions",
        "test_evaluated": False, "rows": len(dev), "patients": int(dev.patient_nbr.nunique()), "folds": len(folds),
        "labels": "readmitted <30 days", "baseline": MAIN, "single_model_reference": SINGLE,
        "threshold_rule": "maximize F1 over the previous 0.05–0.55 grid, using other folds' archived OOF scores",
        "candidate_weights": candidates, "selected_for_further_confirmation": best["model"],
        "historical_baselines_reproduced": True,
        "archive_sha256": {name: hashlib.sha256((RESULTS / f"round{n}" / "oof_predictions.npz").read_bytes()).hexdigest()
                           for name, n in sources.items()},
        "limitation": "Archived OOF scores are reused for screening, not generated by a fully nested meta-pipeline.",
    })
    print(pd.DataFrame(summary)[["model", "mean_fold_f1", "pooled_f1", "delta_mean_fold_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
