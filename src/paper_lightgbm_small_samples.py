"""Measure LightGBM variability on repeated 300-encounter UCI samples."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.mining import binary_metrics
from src.paper_lightgbm import predict
from src.preprocess import ROOT, clean_data, load_data, make_target, write_json


def run(source, output, trials):
    if trials < 1:
        raise ValueError("At least one trial is required.")
    raw, digest = load_data(source, ROOT / "data/raw")
    frame, _ = clean_data(raw)
    target = make_target(frame, "binary")
    positives = np.flatnonzero(target.to_numpy() == 1)
    negatives = np.flatnonzero(target.to_numpy() == 0)
    rows = []
    for seed in range(trials):
        rng = np.random.default_rng(seed)
        sample = np.concatenate([rng.choice(positives, 123, replace=False),
                                 rng.choice(negatives, 177, replace=False)])
        train, test = train_test_split(sample, test_size=0.30, random_state=seed, stratify=target.iloc[sample])
        overlap = len(set(frame.patient_nbr.iloc[train]) & set(frame.patient_nbr.iloc[test]))
        for include_ids in (False, True):
            scores = predict(frame, target, train, test, include_ids)
            rows.append({"seed": seed, "test_rows": len(test), "test_positive": int(target.iloc[test].sum()),
                         "patient_overlap": overlap, "identifiers_as_features": include_ids,
                         **binary_metrics(target.iloc[test], scores, threshold=0.5)})
        if (seed + 1) % 25 == 0:
            print(f"Completed {seed + 1}/{trials} samples", flush=True)
    table = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    table.to_csv(output / "trial_metrics.csv", index=False)
    summary = []
    for include_ids, results in table.groupby("identifiers_as_features"):
        for name in ("precision", "recall", "f1", "roc_auc"):
            scores = results[name]
            summary.append({"identifiers_as_features": include_ids, "metric": name,
                            "median": scores.median(), "p025": scores.quantile(0.025),
                            "p975": scores.quantile(0.975), "max": scores.max(),
                            "count_at_least_080": int(scores.ge(0.80).sum()),
                            "count_at_least_091": int(scores.ge(0.91).sum())})
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    write_json(output / "experiment.json", {
        "raw_csv_sha256": digest,
        "trials": trials,
        "target": "<30 vs NO or >30",
        "sample": "123 positive and 177 negative eligible encounters without replacement within each trial.",
        "split": "Stratified 70/30 encounter split within each sample; no guarantee of patient disjointness.",
        "threshold": 0.5,
        "model": "LightGBM using the preprocessing and defaults from src.paper_lightgbm.",
        "scope": "Simulation with intentionally changed prevalence; repeated samples can overlap.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/diabetic_data.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/paper-lightgbm-small-samples")
    parser.add_argument("--trials", type=int, default=200)
    args = parser.parse_args()
    run(args.source, args.output, args.trials)
