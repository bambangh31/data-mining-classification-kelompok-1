"""Reproduce synthetic diabetes readmission experiments."""

import argparse
from importlib.metadata import version
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve

from src.comparison import make_models, prepare_tabpfn
from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json


MODELS = ("NGBoost", "LightGBM", "TabPFN")
METRICS = ("precision", "recall", "f1")
TARGET_MINIMUM = 0.80
RECALL_TARGET = 0.83
FEATURES = (
    "age", "prior_admissions", "prior_emergency_visits", "hba1c", "creatinine",
    "comorbidities", "length_of_stay", "discharge_medication_count", "regimen_change",
)
SCENARIOS = {
    "sinyal-kuat": {
        "seeds": tuple(range(43, 48)), "noise_strength": 0.08,
        "split_sizes": (550, 500, 1000), "tabpfn_ros": 1.0,
        "torch_threads": 4, "tabpfn_fit_mode": "fit_preprocessors",
        "tabpfn_batch_size": None, "lightgbm_params": {},
        "compare_recall_threshold": False,
    },
    "sinyal-lebih-lemah": {
        "seeds": tuple(range(116, 126)), "noise_strength": 0.34,
        "split_sizes": (1500, 3000, 5000), "tabpfn_ros": 0.50,
        "torch_threads": 6, "tabpfn_fit_mode": "fit_with_cache",
        "tabpfn_batch_size": 600, "lightgbm_params": {
            "max_depth": 3, "num_leaves": 7, "min_child_samples": 50,
            "n_estimators": 400, "reg_lambda": 5.0,
        },
        "compare_recall_threshold": True,
    },
}
DEFAULT_SCENARIOS = tuple(SCENARIOS)
SCENARIOS["sinyal-lebih-lemah-tabpfn-4"] = {
    **SCENARIOS["sinyal-lebih-lemah"],
    "seeds": tuple(range(126, 136)),
    "tabpfn_estimators": 4,
    "compare_recall_threshold": False,
}
SCENARIOS["konfirmasi-sinyal-sama"] = {
    **SCENARIOS["sinyal-lebih-lemah-tabpfn-4"],
    "seeds": tuple(range(136, 146)),
    "split_sizes": (2000, 4500, 5000),
}
SCENARIOS["konfirmasi-sinyal-kuat"] = {
    **SCENARIOS["sinyal-kuat"],
    "seeds": tuple(range(146, 156)),
    "split_sizes": (900, 1500, 2500),
    "tabpfn_fit_mode": "fit_with_cache",
    "tabpfn_batch_size": 250,
}


def generate_patients(rng, count):
    severity = rng.normal(size=count)
    prior_admissions = rng.poisson(np.exp(-.25 + .50 * severity))
    emergency_visits = rng.poisson(np.exp(.10 + .35 * severity))
    age = np.clip(rng.normal(62, 13, count), 18, 95)
    hba1c = np.clip(rng.normal(7.7 + .55 * severity, 1.15), 4, 15)
    creatinine = np.clip(rng.lognormal(.05 + .17 * severity, .30), .4, 6)
    comorbidities = rng.poisson(np.exp(.65 + .28 * severity + .012 * (age - 62)))
    length_of_stay = 1 + rng.poisson(np.exp(1.20 + .20 * severity))
    medications = 1 + rng.poisson(np.exp(1.65 + .10 * comorbidities))
    regimen_change = rng.binomial(1, np.clip(.20 + .07 * (hba1c - 7), .02, .85))
    features = np.column_stack([
        age, prior_admissions, emergency_visits, hba1c, creatinine,
        comorbidities, length_of_stay, medications, regimen_change,
    ]).astype(np.float32)
    signal = (
        .82 * prior_admissions + .33 * (hba1c - 7.7) + .25 * (comorbidities - 2)
        + .23 * np.maximum(creatinine - 1, 0) + .12 * emergency_visits
    )
    # The target uses the latent noise, which is never provided to the models.
    return features, signal, rng.normal(size=count)


def select_thresholds(target, scores, compare_recall):
    precision, recall, thresholds = precision_recall_curve(target, scores)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros_like(precision), where=(precision + recall) > 0,
    )
    best = np.lexsort((thresholds, f1, np.minimum(precision, recall)))[-1]
    balanced = thresholds[best]
    selections = [("seimbang", balanced, False)]
    if compare_recall:
        candidates = np.flatnonzero((recall >= RECALL_TARGET) & (precision > TARGET_MINIMUM))
        if candidates.size:
            order = np.lexsort((recall[candidates], f1[candidates], precision[candidates]))
            selections.append(("target_recall_083", thresholds[candidates[order[-1]]], False))
        else:
            selections.append(("target_recall_083", balanced, True))
    return selections


def score(model, features, batch_size):
    if batch_size is None:
        return positive_probability(model, features)
    return np.concatenate([
        positive_probability(model, features[start:start + batch_size])
        for start in range(0, len(features), batch_size)
    ])


def run_seed(seed, config, reference):
    noise_strength = config["noise_strength"]
    center, scale, cutoff = reference
    split_seeds = np.random.SeedSequence(seed).spawn(3)
    partitions = []
    for split_seed, size in zip(split_seeds, config["split_sizes"], strict=True):
        features, signal, noise = generate_patients(np.random.default_rng(split_seed), size)
        target = ((signal - center) / scale + noise_strength * noise > cutoff).astype(int)
        partitions.append((features, target))
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = partitions
    models = make_models(
        seed=seed, device="cpu", tabpfn_version="v2",
        tabpfn_estimators=config.get("tabpfn_estimators", 1),
    )
    treatments = []
    for name in MODELS:
        model = models[name]
        fit_x, fit_y = train_x, train_y
        validation_x, evaluation_x = val_x, test_x
        batch_size = None
        if name == "LightGBM":
            model.set_params(**config["lightgbm_params"])
            fit_x, validation_x, evaluation_x = map(pd.DataFrame, (fit_x, validation_x, evaluation_x))
        elif name == "TabPFN":
            model.set_params(fit_mode=config["tabpfn_fit_mode"])
            fit_x, fit_y, _, _ = prepare_tabpfn(
                fit_x, fit_y, seed=seed, sampling_strategy=config["tabpfn_ros"],
            )
            batch_size = config["tabpfn_batch_size"]
        model.fit(fit_x, fit_y)
        validation_scores = score(model, validation_x, batch_size)
        test_scores = score(model, evaluation_x, batch_size)
        thresholds = select_thresholds(val_y, validation_scores, config["compare_recall_threshold"])
        for rule, threshold, used_balanced_fallback in thresholds:
            metrics = binary_metrics(test_y, test_scores, threshold)
            treatments.append({
                "model": name,
                "threshold_rule": rule,
                "used_balanced_fallback": used_balanced_fallback,
                "fit_rows": len(fit_y),
                "threshold": float(threshold),
                **{key: float(metrics[key]) for key in (*METRICS, "roc_auc", "average_precision")},
                **{key: metrics[key] for key in ("tn", "fp", "fn", "tp")},
                "passed": all(metrics[key] > TARGET_MINIMUM for key in METRICS),
            })
    return {
        "seed": seed,
        "positive_counts": {
            name: int(labels.sum())
            for name, (_, labels) in zip(("train", "validation", "test"), partitions, strict=True)
        },
        "results": treatments,
    }


def run(scenario, output):
    config = SCENARIOS[scenario]
    torch.set_num_threads(config["torch_threads"])
    reference_seed = np.random.SeedSequence(42).spawn(4)[0]
    _, signal, noise = generate_patients(np.random.default_rng(reference_seed), 100_000)
    center, scale = signal.mean(), signal.std()
    cutoff = np.quantile((signal - center) / scale + config["noise_strength"] * noise, .80)
    runs = []
    for seed in config["seeds"]:
        runs.append(run_seed(seed, config, (center, scale, cutoff)))
        print(f"{scenario}: selesai seed {seed} ({len(runs)}/{len(config['seeds'])})", flush=True)
    frame = pd.DataFrame([
        {"seed": run["seed"], **row} for run in runs for row in run["results"]
    ])
    summaries = {}
    for rule, group in frame.groupby("threshold_rule"):
        grouped_models = group.groupby("model")
        summaries[rule] = {
            "joint_passes": int(group.groupby("seed").passed.all().sum()),
            "passes_by_model": grouped_models.passed.sum().to_dict(),
            "mean_by_model": grouped_models[list(METRICS)].mean().to_dict(orient="index"),
            "minimum_by_model": grouped_models[list(METRICS)].min().to_dict(orient="index"),
        }
    filename = output / (scenario + ".json")
    output.mkdir(parents=True, exist_ok=True)
    write_json(filename, {
        "scenario": scenario,
        "synthetic": True,
        "target": "Simulated inpatient readmission less than 30 days after discharge",
        "success_rule": {"operator": ">", "minimum": TARGET_MINIMUM, "required": METRICS},
        "features": FEATURES,
        "config": config,
        "split_order": ("train", "validation", "test"),
        "tabpfn_version": "v2",
        "tabpfn_estimators": config.get("tabpfn_estimators", 1),
        "threshold_split": "validation",
        "recall_target": RECALL_TARGET if config["compare_recall_threshold"] else None,
        "versions": {
            package: version(package)
            for package in ("numpy", "pandas", "scikit-learn", "torch", "lightgbm",
                            "ngboost", "tabpfn", "imbalanced-learn")
        },
        "summary": summaries,
        "runs": runs,
    })
    print(f"Metrik tersimpan di {filename}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--output", type=Path, default=ROOT / "results/synthetic-readmission")
    args = parser.parse_args()
    selected_scenarios = (args.scenario,) if args.scenario else DEFAULT_SCENARIOS
    # TabPFN reads this setting when it is first imported by make_models.
    if any(SCENARIOS[name]["tabpfn_batch_size"] is not None for name in selected_scenarios):
        os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1"
    for selected in selected_scenarios:
        run(selected, args.output)
