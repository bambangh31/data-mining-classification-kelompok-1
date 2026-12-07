"""Evaluate the frozen 50:50 Round 5 blend on the historical UCI test split."""

import hashlib
import json
from importlib.metadata import version

import numpy as np
import pandas as pd

from scripts.uci_round3_pipeline import load_cleaned_splits, run_locked_test_stage
from scripts.uci_round4_push import ClinicalFeatureBuilderFE4, FoldFeatureBundleFE4, fit_predict_leafwise
from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_annual_utilization import paired_f1_interval
from src.uci_round5_blend import DATA_DIR, MAIN, OUTPUT, RESULTS, SINGLE, historical_cutoff, load_dev

CANDIDATE = "blend_50%_FE4"
WEIGHT = 0.5
EXPECTED_THRESHOLD = 0.155
SOURCES = {MAIN: 3, SINGLE: 4}


def freeze_protocol():
    """Record recipes and thresholds before accessing the test partition."""
    screening = json.loads((OUTPUT / "protocol.json").read_text(encoding="utf-8"))
    if screening["selected_for_further_confirmation"] != CANDIDATE:
        raise ValueError("The Round 5 screen did not nominate the expected candidate")
    _, y = load_dev()
    scores, configs, hashes = {}, {}, {}
    for model, round_number in SOURCES.items():
        folder = RESULTS / f"round{round_number}"
        path = folder / "oof_predictions.npz"
        config_path = folder / "cv_results.json"
        hashes[model] = {
            "development_predictions": hashlib.sha256(path.read_bytes()).hexdigest(),
            "model_config": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        }
        if hashes[model]["development_predictions"] != screening["archive_sha256"][model]:
            raise ValueError("Development predictions changed since screening")
        configs[model] = json.loads(config_path.read_text(encoding="utf-8"))
        with np.load(path, allow_pickle=False) as archive:
            if not np.array_equal(archive["y_dev"], y):
                raise ValueError("Development labels do not match the source archive")
            scores[model] = archive[model]
    combined = (1 - WEIGHT) * scores[MAIN] + WEIGHT * scores[SINGLE]
    threshold = historical_cutoff(y, combined)
    if not np.isclose(threshold, EXPECTED_THRESHOLD, rtol=0, atol=1e-14):
        raise ValueError("The development-only cutoff did not reproduce 0.155")
    protocol = {
        "models": {MAIN: 1 - WEIGHT, SINGLE: WEIGHT}, "threshold": threshold,
        "endpoint": "readmitted <30 days", "development_rows": len(y),
        "component_thresholds": {model: configs[model]["locked_max_f1_thresholds"][model] for model in SOURCES},
        "threshold_fitted_on": "historical development OOF, before test predictions",
        "source_hashes": hashes, "environment": {name: version(name) for name in ("lightgbm", "catboost", "scikit-learn", "numpy", "pandas")},
        "test_history": "Previously evaluated historical test partition",
    }
    write_json(OUTPUT / "test_protocol.json", protocol)
    return protocol, configs


def predict_fe4(config):
    dev, test, _, _, _ = load_cleaned_splits()
    y = dev["y"].to_numpy(dtype=np.int32)
    features = ClinicalFeatureBuilderFE4()
    print("Preparing FE4 features for the two LightGBM seeds.", flush=True)
    train_features = features.transform(dev.drop(columns=["readmitted", "y"]))
    test_features = features.transform(test.drop(columns=["readmitted", "y"]))
    bundle = FoldFeatureBundleFE4(top_k_ohe=config["top_k_ohe"]).fit_transform_pair(
        train_features, y, test_features, sparse_only=True,
    )
    print("Fitting the two FE4 LightGBM learners.", flush=True)
    score = fit_predict_leafwise(bundle["X_tr_fs"], y, bundle["X_va_fs"])
    return test["encounter_id"].to_numpy(), score


def verified_scores(model, expected_ids, signature, fit):
    path = OUTPUT / f"test_scores_{model}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            if archive["signature"].item() == signature:
                score = archive["score"]
                if score.shape == expected_ids.shape and np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all():
                    print(f"Reusing verified {model} test scores.", flush=True)
                    return score
    actual_ids, score = fit()
    if not np.array_equal(actual_ids, expected_ids) or not np.isfinite(score).all():
        raise ValueError(f"{model} test scores do not match the locked encounter order")
    np.savez_compressed(path, score=score, signature=signature)
    print(f"Saved {model} test scores.", flush=True)
    return score


def main():
    protocol, configs = freeze_protocol()
    ids = pd.read_csv(DATA_DIR / "ids_test.csv", dtype=np.int64)
    y = pd.read_csv(DATA_DIR / "y_test.csv")["target"].to_numpy()
    if len(ids) != len(y) or len(y) != 14978 or y.sum() != 1731:
        raise ValueError("Historical test cohort size or positive count changed")
    digest = hashlib.sha256((DATA_DIR / "cleaned.csv").read_bytes())
    digest.update(ids.to_numpy().tobytes())
    digest.update(y.tobytes())
    digest.update(json.dumps(protocol, sort_keys=True).encode("utf-8"))
    signature = digest.hexdigest()
    encounter_ids = ids["encounter_id"].to_numpy()
    scores = {
        MAIN: verified_scores(MAIN, encounter_ids, signature,
                              lambda: run_locked_test_stage(predict_isotonic_only=True)),
        SINGLE: verified_scores(SINGLE, encounter_ids, signature, lambda: predict_fe4(configs[SINGLE])),
    }
    scores[CANDIDATE] = (1 - WEIGHT) * scores[MAIN] + WEIGHT * scores[SINGLE]
    cutoffs = {**protocol["component_thresholds"], CANDIDATE: protocol["threshold"]}
    metrics = {model: binary_metrics(y, score, cutoffs[model]) for model, score in scores.items()}
    rows = [{"model": model, "threshold": cutoffs[model], **row} for model, row in metrics.items()]

    reproduced = {}
    for model, round_number in SOURCES.items():
        path = RESULTS / f"round{round_number}" / "test_results.json"
        previous = json.loads(path.read_text(encoding="utf-8"))["test_metrics"][model]
        counts_equal = all(metrics[model][key] == previous[key] for key in ("tn", "fp", "fn", "tp"))
        reproduced[model] = {"historical_f1": previous["f1"], "current_f1": metrics[model]["f1"],
                             "confusion_matrix_reproduced": counts_equal}
    low, high = paired_f1_interval(
        y, scores[MAIN] >= cutoffs[MAIN], scores[CANDIDATE] >= cutoffs[CANDIDATE], ids["patient_nbr"].to_numpy(),
    )
    delta = metrics[CANDIDATE]["f1"] - metrics[MAIN]["f1"]
    pd.DataFrame(rows).to_csv(OUTPUT / "test_metrics.csv", index=False)
    write_json(OUTPUT / "test_comparison.json", {
        "test_rows": len(y), "test_patients": int(ids.patient_nbr.nunique()), "test_positives": int(y.sum()),
        "reproduced_components": reproduced, "delta_f1": delta, "paired_patient_bootstrap_ci95": [low, high],
        "winner_on_historical_test": CANDIDATE if delta > 0 else MAIN,
    })
    print(pd.DataFrame(rows)[["model", "threshold", "accuracy", "f1"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
