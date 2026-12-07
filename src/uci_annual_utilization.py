"""Test additional features from the dataset's documented prior-year visit counts."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_history_additions import MODELS
from src.uci_history_class_weights import OUTPUT as WEIGHT_OUTPUT
from src.uci_history_pruning import prepare_folds, save_metrics, threshold_policies
from src.uci_history_stepwise import cross_predict
from src.uci_push_performance import OUTPUT_DIR, SEED, load_all_splits

OUTPUT = OUTPUT_DIR / "annual_utilization"
BASELINE = "acuan"
ADDITIONS = "tambah_utilisasi_setahun"
POLICY = "f1_maks"
BOOTSTRAP_REPLICATES = 5000


def annual_features(frame):
    visits = frame[["number_outpatient", "number_emergency", "number_inpatient"]]
    total = visits.sum(axis=1, min_count=3)
    acute = visits["number_emergency"] + visits["number_inpatient"]
    return pd.DataFrame({
        "annual_outpatient_visits": visits["number_outpatient"],
        "annual_total_visits": total,
        "annual_acute_visits": acute,
        "annual_share_acute": acute / total.where(total.gt(0)),
        "annual_service_types": visits.gt(0).sum(axis=1).where(total.notna()),
    }, index=frame.index)


def paired_f1_interval(y, first, second, patients):
    """Resample patients as clusters, using the same draw for each model variant."""
    _, ids = np.unique(patients, return_inverse=True)
    counts = np.column_stack([
        np.bincount(ids, weights=values)
        for prediction in (first, second)
        for values in (prediction & (y == 1), prediction, y)
    ])
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(0, BOOTSTRAP_REPLICATES, 100):
        indices = rng.integers(0, len(counts), size=(100, len(counts)))
        totals = counts[indices].sum(axis=1)
        before = 2 * totals[:, 0] / (totals[:, 1] + totals[:, 2])
        after = 2 * totals[:, 3] / (totals[:, 4] + totals[:, 5])
        differences.extend(after - before)
    return np.quantile(differences, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    model = args.model
    spec = json.loads((WEIGHT_OUTPUT / f"{model}_locked.json").read_text(encoding="utf-8"))
    columns = spec["columns"]
    chosen = spec["variants"][spec["selected_variant"]]
    weight = chosen["positive_weight"]
    originals = [column for column in columns if not column.startswith(("te_", "freq_", "hist_"))]
    parts = load_all_splits(("train", "validation"))
    frames = []
    for part in parts.values():
        data, ids = part["df"], part["ids"]
        derived = annual_features(data)
        frames.append(pd.concat([data[originals], build_causal_history_features(data, ids), derived],
                                axis=1, verify_integrity=True))
    variants = {BASELINE: columns, ADDITIONS: columns + derived.columns.tolist()}
    y, y_val = parts["train"]["y"], parts["validation"]["y"]
    folds = prepare_folds(*frames, y, parts["train"]["groups"])
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def fit(item):
        name, features = item
        oof, val, _ = cross_predict(model, folds, y, features, name, fold_executor=fold_executor, positive_weight=weight)
        threshold = threshold_policies(y, oof)[POLICY]
        return name, (oof, val, threshold)

    with ThreadPoolExecutor(max_workers=args.workers) as fold_executor, ThreadPoolExecutor(max_workers=2) as tasks:
        results = dict(tasks.map(fit, variants.items()))

    thresholds = {name: trial[2] for name, trial in results.items()}
    if not np.isclose(thresholds[BASELINE], chosen["thresholds"][POLICY], rtol=0, atol=1e-14):
        raise ValueError("Baseline threshold does not reproduce the previous result")
    write_json(OUTPUT / f"{model}_locked.json", {
        "model": model, "test_evaluated": False, "positive_weight": weight, "thresholds": thresholds,
        "source_columns": ["number_outpatient", "number_emergency", "number_inpatient"],
        "source_window": "year before index hospitalization per UCI data dictionary",
        "variant_columns": variants,
    })
    description = {BASELINE: "Acuan berbobot yang direproduksi",
                   ADDITIONS: "Tambah 5 ringkasan utilisasi pada tahun sebelum kunjungan indeks"}
    rows, labels = [], {}
    for name, (oof, val, threshold) in results.items():
        oof_metrics = binary_metrics(y, oof, threshold)
        labels[name] = val >= threshold
        rows.append({
            "model": model, "variant": name, "policy": POLICY, "activity": description[name],
            "features": len(variants[name]), "threshold": threshold, "oof_f1": oof_metrics["f1"],
            **binary_metrics(y_val, val, threshold),
        })
    low, high = paired_f1_interval(y_val, labels[BASELINE], labels[ADDITIONS], parts["validation"]["groups"])
    rows[1].update(delta_f1_ci95_low=low, delta_f1_ci95_high=high)
    save_metrics(OUTPUT / f"{model}_validation.csv", rows, baseline_name=BASELINE)
    print(f"{model}: baseline F1 {rows[0]['f1']:.4f}, annual features F1 {rows[1]['f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
