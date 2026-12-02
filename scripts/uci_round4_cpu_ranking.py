"""Compare the ranking of CPU LightGBM objectives on the archived UCI Round 4 folds."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from scripts.uci_round4_push import ClinicalFeatureBuilderFE4, FoldFeatureBundleFE4
from src.preprocess import ROOT, write_json
from src.uci_lightgbm_ranking import GROUP_SIZE, RANK_TRUNCATION
from src.uci_lightgbm_search import SEED


REFERENCE = "LGB_LeafWise_FE4"
OBJECTIVES = ("lambdarank", "rank_xendcg")
ARCHIVED_MODELS = (REFERENCE, "LGB_ExtraTrees_FE4", "Stack_LogReg_FE4")
PARAMS = {
    "device_type": "cpu", "n_estimators": 700, "learning_rate": 0.015,
    "num_leaves": 45, "max_depth": 7, "min_child_samples": 130,
    "subsample": 0.82, "subsample_freq": 1, "colsample_bytree": 0.5,
    "reg_alpha": 1.0, "reg_lambda": 8.0, "min_split_gain": 0.10,
    "n_jobs": 6, "verbosity": -1,
}
OBJECTIVE_PARAMS = {
    "lambdarank": {"lambdarank_truncation_level": RANK_TRUNCATION},
    "rank_xendcg": {"reg_alpha": 0.0, "reg_lambda": 1.0, "min_split_gain": 0.0},
}


def load_development_data(data):
    cleaned = pd.read_csv(data / "cleaned.csv", dtype=str, keep_default_na=False, na_values=[""])
    cleaned = cleaned.set_index("encounter_id", verify_integrity=True)
    ids = pd.concat([
        pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        for split in ("train", "validation")
    ], ignore_index=True)
    frame = cleaned.loc[ids["encounter_id"]].reset_index()
    if ids["encounter_id"].duplicated().any() or not frame["patient_nbr"].equals(ids["patient_nbr"]):
        raise ValueError("Development encounter IDs or patient IDs are misaligned.")
    y = frame.pop("readmitted").eq("<30").to_numpy(dtype=np.int32)
    for name in ("encounter_id", "patient_nbr"):
        frame[name] = frame[name].astype(np.int64)
    return frame, y


def fit_rankers(bundle, y):
    train, evaluate = bundle["X_tr_fs"], bundle["X_va_fs"]
    predictions = {name: [] for name in OBJECTIVES}
    for seed in (SEED, SEED + 101):
        order = np.random.default_rng(seed).permutation(len(y))
        sizes = [len(batch) for batch in np.array_split(order, int(np.ceil(len(y) / GROUP_SIZE)))]
        permuted_train, permuted_y = train[order], y[order]
        for objective in OBJECTIVES:
            params = PARAMS | OBJECTIVE_PARAMS[objective]
            model = lgb.LGBMRanker(**params, objective=objective, random_state=seed, label_gain=[0, 1])
            model.fit(permuted_train, permuted_y, group=sizes)
            scores = model.predict(evaluate)
            if not np.isfinite(scores).all() or np.ptp(scores) == 0:
                raise ValueError(f"{objective} with seed {seed} did not produce usable ranking scores.")
            predictions[objective].append(rankdata(scores) / scores.size)
            print(f"  {objective}, seed {seed}: scored {scores.size:,} encounters", flush=True)
    return {name: np.mean(values, axis=0) for name, values in predictions.items()}


def measure(y, score):
    precision, recall, _ = precision_recall_curve(y, score)
    precision, recall = precision[:-1], recall[:-1]
    result = {"average_precision": average_precision_score(y, score)}
    for target in (30, 40):
        eligible = np.flatnonzero(recall >= target / 100)
        closest = eligible[-1]
        result[f"precision_at_recall_{target}"] = precision[closest]
        result[f"observed_recall_{target}"] = recall[closest]
    return result


def run(data, reference, output):
    frame, y = load_development_data(data)
    patients = frame["patient_nbr"].to_numpy()
    focus = frame["number_inpatient"].eq("0").to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(frame, y, patients))
    with np.load(reference / "oof_predictions.npz") as archive:
        if not np.array_equal(y, archive["y_dev"]):
            raise ValueError("Current development labels do not match the Round 4 archive.")
        baseline = {model: archive[model] for model in ARCHIVED_MODELS}
    for fold, (train, evaluate) in enumerate(folds, 1):
        if np.intersect1d(patients[train], patients[evaluate]).size:
            raise ValueError(f"Patient overlap in fold {fold}.")
        with np.load(reference / f"fold_{fold}_preds.npz") as archived_fold:
            if not np.array_equal(archived_fold[REFERENCE], baseline[REFERENCE][evaluate]):
                raise ValueError(f"Fold {fold} does not match archived Round 4 assignments.")

    features = ClinicalFeatureBuilderFE4().transform(frame)
    rows = []
    for fold, (train, evaluate) in enumerate(folds, 1):
        print(f"Fold {fold}/5: preparing FE4", flush=True)
        bundle = FoldFeatureBundleFE4().fit_transform_pair(
            features.iloc[train], y[train], features.iloc[evaluate]
        )
        predictions = {name: scores[evaluate] for name, scores in baseline.items()}
        predictions.update(fit_rankers(bundle, y[train]))
        baseline_rank = rankdata(predictions[REFERENCE]) / len(evaluate)
        for objective in OBJECTIVES:
            predictions[f"{objective}_blend"] = (baseline_rank + predictions[objective]) / 2

        masks = {"all": np.ones(len(evaluate), dtype=bool), "no_inpatient": focus[evaluate]}
        for group, mask in masks.items():
            for name, scores in predictions.items():
                selected = evaluate[mask]
                rows.append({
                    "fold": fold, "group": group, "model": name,
                    "n": len(selected), "positives": int(y[selected].sum()),
                    **measure(y[selected], scores[mask]),
                })
        print(f"Fold {fold}/5: evaluated", flush=True)

    result = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    result.to_csv(output / "fold_metrics.csv", index=False)
    keys = ["average_precision", "precision_at_recall_30", "precision_at_recall_40"]
    summary = result.groupby(["group", "model"], sort=False)[keys].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary.columns]
    summary.to_csv(output / "summary.csv")
    write_json(output / "experiment.json", {
        "rows": len(y), "patients": int(np.unique(patients).size), "folds": len(folds),
        "test_evaluated": False, "parameters": PARAMS, "objective_parameters": OBJECTIVE_PARAMS,
        "lightgbm_version": lgb.__version__,
        "matching": "Round 4 labels and validation assignments verified against archived predictions.",
        "random_training_batch_seeds": [SEED, SEED + 101],
        "training_batch_max_size": GROUP_SIZE,
        "score_aggregation": "Mean percentile ranks across seeds, then equal-weight rank blend with archived LeafWise.",
        "precision_at_recall": "First point reaching target recall as score cutoff decreases. Descriptive only.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/round4")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-round4-cpu-ranking")
    args = parser.parse_args()
    run(args.data, args.reference, args.output)
