"""Select LightGBM settings on patient folds inside the existing UCI training set."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, build_transformer, make_target, write_json
from src.readmission_class_weights import metrics
from src.week12 import sha


SEED = 42
PARAMETERS = dict(objective="binary", n_estimators=500, learning_rate=.03,
                  num_leaves=31, min_child_samples=40, colsample_bytree=.9,
                  reg_lambda=1., random_state=SEED, n_jobs=2, verbosity=-1)
VARIANTS = {
    "reference": {},
    "smaller_trees": {"num_leaves": 15, "min_child_samples": 100},
    "stronger_regularization": {"num_leaves": 15, "min_child_samples": 150, "reg_lambda": 12.0},
    "larger_leaves": {"num_leaves": 7, "min_child_samples": 250, "n_estimators": 750},
    "row_and_feature_sampling": {"num_leaves": 15, "min_child_samples": 100,
                                 "subsample": .75, "subsample_freq": 1, "colsample_bytree": .7},
    "positive_weight_2": {"num_leaves": 15, "min_child_samples": 100, "scale_pos_weight": 2.0},
}


def high_recall_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    eligible = np.flatnonzero(recall[:-1] >= .8)
    best = eligible[np.argmax(precision[eligible])]
    return float(thresholds[best]), float(precision[best]), float(recall[best])


def load_uci_partitions(data: Path):
    schema = json.loads((data / "feature_schema.json").read_text(encoding="utf-8"))
    cleaned = data / "cleaned.csv"
    columns = pd.read_csv(cleaned, nrows=0).columns
    frame = pd.read_csv(cleaned, dtype={column: str for column in columns if column not in NUMERIC})
    frame = frame.set_index("encounter_id", verify_integrity=True)
    inputs, labels, groups = {}, {}, {}
    for name in ("train", "validation"):
        ids = pd.read_csv(data / f"ids_{name}.csv", dtype=str)
        cohort = frame.loc[ids.encounter_id].reset_index(drop=True)
        labels[name] = pd.read_csv(data / f"y_{name}.csv")["target"].to_numpy()
        groups[name] = ids.patient_nbr
        if (ids.encounter_id.duplicated().any() or not cohort.patient_nbr.equals(groups[name])
                or not np.array_equal(make_target(cohort, "binary"), labels[name])):
            raise ValueError(f"Misaligned UCI data in {name}.")
        inputs[name] = cohort.drop(columns=[column for column in (*IDS, TARGET) if column in cohort])
    if set(groups["train"]) & set(groups["validation"]):
        raise ValueError("Patient overlap between train and validation.")
    return inputs, labels, groups, schema["rare_category_min_frequency"]


def run(data: Path, output: Path):
    inputs, labels, groups, frequency = load_uci_partitions(data)
    cleaned = data / "cleaned.csv"
    train, validation = inputs.values()
    yt, yv = labels.values()
    scores = {name: np.full(len(yt), np.nan) for name in VARIANTS}
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (fit, holdout) in enumerate(splitter.split(train, yt, groups["train"]), start=1):
        transform, _ = build_transformer(train.iloc[fit], frequency)
        xt = transform.fit_transform(train.iloc[fit])
        xh = transform.transform(train.iloc[holdout])
        for name, overrides in VARIANTS.items():
            model = LGBMClassifier(**(PARAMETERS | overrides)).fit(xt, yt[fit])
            scores[name][holdout] = model.booster_.predict(xh)
        print(f"Internal training fold {fold} complete", flush=True)

    candidates = []
    for name, prediction in scores.items():
        threshold, precision, recall = high_recall_threshold(yt, prediction)
        candidates.append({"configuration": name, "threshold": threshold, "precision": precision,
                           "recall": recall, "average_precision": average_precision_score(yt, prediction)})
    internal = pd.DataFrame(candidates).sort_values(["precision", "average_precision"], ascending=False)
    best = internal.iloc[0]
    selected = best["configuration"]
    print(f"Locked configuration: {selected}", flush=True)

    transform, _ = build_transformer(train, frequency)
    xt = transform.fit_transform(train)
    xv = transform.transform(validation)
    results = []
    for name in dict.fromkeys(("reference", selected)):
        model = LGBMClassifier(**(PARAMETERS | VARIANTS[name])).fit(xt, yt)
        probability = model.booster_.predict(xv)
        cutoff = float(internal.loc[internal.configuration.eq(name), "threshold"].iloc[0])
        row = metrics("LightGBM", name, yv, probability)
        results.append({**row, "locked_threshold": cutoff,
                        **{f"locked_{key}": value
                           for key, value in binary_metrics(yv, probability, cutoff).items()}})
    output.mkdir(parents=True, exist_ok=True)
    internal.to_csv(output / "training_search.csv", index=False)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "source_sha256": sha(cleaned), "seed": SEED, "inner_folds": splitter.n_splits,
        "train_rows": len(yt), "validation_rows": len(yv), "test_evaluated": False,
        "selection": "Maximum pooled out-of-fold precision at recall >= 0.80 within training.",
        "selected": selected, "parameters": PARAMETERS, "candidate_overrides": VARIANTS,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-search")
    args = parser.parse_args()
    run(args.data, args.output)
