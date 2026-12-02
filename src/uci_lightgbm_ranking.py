"""Compare binary LightGBM and LambdaRank for early readmission on UCI."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from scipy.special import expit
from sklearn.model_selection import GroupShuffleSplit

from src.mining import binary_metrics
from src.preprocess import ROOT, build_transformer, write_json
from src.readmission_class_weights import metrics
from src.uci_lightgbm_search import PARAMETERS, high_recall_threshold, load_uci_partitions
from src.week12 import choose_threshold, sha


SEED = 42
GROUP_SIZE = 512
RANK_TRUNCATION = 400


def run(data: Path, output: Path):
    inputs, labels, patients, frequency = load_uci_partitions(data)
    train, validation = inputs.values()
    yt, yv = labels.values()
    splitter = GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED)
    fit, calibration = next(splitter.split(train, yt, patients["train"]))
    transform, _ = build_transformer(train.iloc[fit], frequency)
    xf = transform.fit_transform(train.iloc[fit])
    xc = transform.transform(train.iloc[calibration])
    xv = transform.transform(validation)

    binary = LGBMClassifier(**PARAMETERS).fit(xf, yt[fit])
    shuffle = np.random.default_rng(SEED).permutation(len(fit))
    # Random training batches approximate comparisons across the whole cohort.
    # Validation and all other splitting remain grouped by patient.
    batches = np.array_split(shuffle, int(np.ceil(len(fit) / GROUP_SIZE)))
    ranking = LGBMRanker(**(PARAMETERS | {"objective": "lambdarank", "label_gain": [0, 1],
                                       "lambdarank_truncation_level": RANK_TRUNCATION}))
    ranking.fit(xf[shuffle], yt[fit][shuffle], group=[len(batch) for batch in batches])
    predictions = {
        "binary": (binary.booster_.predict(xc), binary.booster_.predict(xv)),
        "lambdarank": (expit(ranking.booster_.predict(xc)), expit(ranking.booster_.predict(xv))),
    }

    results = []
    for name, (calibration_scores, scores) in predictions.items():
        descriptive = metrics("LightGBM", name, yv, scores)
        f1_cutoff, _ = choose_threshold(yt[calibration], calibration_scores)
        recall_cutoff, _, _ = high_recall_threshold(yt[calibration], calibration_scores)
        for criterion, cutoff in (("max_f1", f1_cutoff), ("recall_at_least_08", recall_cutoff)):
            result = binary_metrics(yv, scores, cutoff)
            if name == "lambdarank":
                # Sigmoid only rescales ranking scores for the shared metric function.
                # It does not turn them into estimated probabilities.
                result.pop("brier_score")
                result.pop("log_loss")
            results.append({
                "configuration": name, "threshold_rule": criterion, "threshold": cutoff, **result,
                "max_precision_at_recall_08": descriptive["max_precision_at_recall_08"],
                "thresholds_with_both_over_08": descriptive["thresholds_with_precision_and_recall_over_08"],
            })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "data_sha256": sha(data / "cleaned.csv"), "seed": SEED, "model_parameters": PARAMETERS,
        "fit_rows": len(fit), "calibration_rows": len(calibration), "validation_rows": len(yv),
        "evaluation": "Original validation with cutoffs locked on a patient-held-out part of training.",
        "test_evaluated": False, "max_training_ranking_group_size": GROUP_SIZE,
        "lambdarank_truncation_level": RANK_TRUNCATION, "ranking_scores_calibrated": False,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-lightgbm-ranking")
    args = parser.parse_args()
    run(args.data, args.output)
