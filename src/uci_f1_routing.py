"""Test whether blending and pooled-F1 subgroup thresholds improve 30-day readmission F1."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_history_additions import MODELS
from src.uci_history_class_weights import OUTPUT as WEIGHT_OUTPUT
from src.uci_history_pruning import prepare_folds, threshold_policies
from src.uci_history_stepwise import cross_predict
from src.uci_push_performance import OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "f1_routing"


def grouped_thresholds(y, probability, groups):
    """Find the group cutoffs that jointly maximize pooled F1 on supplied predictions."""
    candidates = {}
    for group in np.unique(groups):
        subset = np.flatnonzero(groups == group)
        order = subset[np.argsort(-probability[subset], kind="stable")]
        scores = probability[order]
        end = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
        candidates[int(group)] = (
            np.r_[np.nextafter(scores[0], np.inf), scores[end]],
            np.r_[0, np.cumsum(y[order])[end]],
            np.r_[0, end + 1],
        )

    target_count = y.sum()
    score = 0.0
    while True:
        cutoffs = {}
        hits = flagged = 0
        for group, (threshold, tp, positives) in candidates.items():
            best = np.argmax(2 * tp - score * positives)
            cutoffs[group] = float(threshold[best])
            hits += tp[best]
            flagged += positives[best]
        new_score = 2 * hits / (target_count + flagged)
        if new_score <= score + 1e-12:
            return cutoffs
        score = new_score


def classify(probability, groups, cutoffs):
    return probability >= np.asarray([cutoffs[int(group)] for group in groups])


def classification_metrics(y, prediction):
    return {
        "accuracy": accuracy_score(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "f1": f1_score(y, prediction, zero_division=0),
    }


def main():
    specs = {
        model: json.loads((WEIGHT_OUTPUT / f"{model}_locked.json").read_text(encoding="utf-8"))
        for model in MODELS
    }
    originals = sorted({
        column for spec in specs.values() for column in spec["columns"]
        if not column.startswith(("te_", "freq_", "hist_"))
    })
    parts = load_all_splits(("train", "validation"))
    partitions = []
    for part in parts.values():
        data = part["df"]
        history = build_causal_history_features(data, part["ids"])
        frame = pd.concat([data[originals], history], axis=1, verify_integrity=True)
        inpatient = data["number_inpatient"].gt(0).to_numpy(dtype=int)
        observed = history["hist_prior_encounters"].gt(0).to_numpy(dtype=int)
        partitions.append((frame, {"global": np.zeros(len(data), dtype=int),
                                   "riwayat_rawat_inap": inpatient, "kunjungan_terdahulu": observed}))
    (train, train_groups), (validation, val_groups) = partitions
    y, y_val = parts["train"]["y"], parts["validation"]["y"]
    folds = prepare_folds(train, validation, y, parts["train"]["groups"])
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def fit(model, workers):
        spec = specs[model]
        weight = spec["variants"][spec["selected_variant"]]["positive_weight"]
        return cross_predict(model, folds, y, spec["columns"], "audit_F1", workers=workers,
                             positive_weight=weight)[:2]

    with ThreadPoolExecutor(max_workers=2) as recipes:
        lgb = recipes.submit(fit, "LightGBM", 1)
        ngb = recipes.submit(fit, "NGBoost", 5)
        predictions = {"LightGBM": lgb.result(), "NGBoost": ngb.result()}
    for ratio in (.25, .50, .75):
        predictions[f"gabungan_LightGBM_{ratio:.0%}"] = tuple(
            ratio * lgb_score + (1 - ratio) * ngb_score
            for lgb_score, ngb_score in zip(predictions["LightGBM"], predictions["NGBoost"])
        )

    candidates, oof_rows = {}, []
    for model, (oof, _) in predictions.items():
        for grouping, labels in train_groups.items():
            cutoffs = grouped_thresholds(y, oof, labels)
            score = classification_metrics(y, classify(oof, labels, cutoffs))
            candidates[(model, grouping)] = (cutoffs, score)
    winner = max(candidates, key=lambda key: (candidates[key][1]["f1"], key[1] == "global"))
    write_json(OUTPUT / "locked.json", {
        "test_evaluated": False, "selection_policy": "maximize pooled positive-class F1 on grouped training OOF",
        "selected_score": winner[0], "selected_grouping": winner[1],
        "experiments": [{"score": model, "grouping": grouping, "cutoffs": cutoffs, "oof_f1": score["f1"]}
                        for (model, grouping), (cutoffs, score) in candidates.items()],
    })
    for (model, grouping), (cutoffs, score) in candidates.items():
        _, val = predictions[model]
        metrics = classification_metrics(y_val, classify(val, val_groups[grouping], cutoffs))
        oof_rows.append({"score": model, "grouping": grouping, "selected_oof": (model, grouping) == winner,
                         "oof_f1": score["f1"], **metrics})
    pd.DataFrame(oof_rows).to_csv(OUTPUT / "validation_metrics.csv", index=False)

    ceiling = []
    for model in dict.fromkeys(["LightGBM", "NGBoost", winner[0]]):
        _, val = predictions[model]
        cutoff = threshold_policies(y_val, val)["f1_maks"]
        ceiling.append({"score": model, "cutoff_fit_on": "validation (diagnostic only)",
                        "threshold": cutoff, **binary_metrics(y_val, val, cutoff)})
    pd.DataFrame(ceiling).to_csv(OUTPUT / "threshold_diagnostic.csv", index=False)
    print(f"Selected from training: {winner[0]} / {winner[1]}", flush=True)


if __name__ == "__main__":
    main()
