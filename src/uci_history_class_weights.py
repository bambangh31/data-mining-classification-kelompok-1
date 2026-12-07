"""Compare positive-class weights using maximum-F1 OOF threshold selection."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_history_additions import MODELS
from src.uci_history_expand import OUTPUT as EXPANSION_OUTPUT, REFERENCE
from src.uci_history_pruning import prepare_folds, save_metrics
from src.uci_history_stepwise import cross_predict, evaluate_locked, summarize_trial
from src.uci_push_performance import OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "history_class_weights"
BASELINE = "bobot_1"
POLICY = "f1_maks"
WEIGHTS = (1.5, 2.0, 3.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    model = args.model
    source = model if model == "LightGBM" else "NGBoost_extended"
    reference = REFERENCE if model == "LightGBM" else "riwayat_16"
    spec = json.loads((EXPANSION_OUTPUT / f"{source}_feature_sets.json").read_text(encoding="utf-8"))
    previous = pd.read_csv(EXPANSION_OUTPUT / f"{source}_validation.csv", float_precision="round_trip")
    baseline = previous[previous.variant.eq(reference)].drop(columns=previous.filter(regex="^delta_").columns)
    baseline = baseline.assign(variant=BASELINE, activity="Acuan tanpa bobot kelas tambahan", positive_weight=1.0)
    if len(baseline) != 5 or baseline.features.unique().tolist() != ([34] if model == "LightGBM" else [42]):
        raise ValueError("Missing the expected unweighted comparator")

    history = spec["variants"][reference]["history_columns"]
    common = spec["common_inputs"]
    original = [column for column in common if not column.startswith(("te_", "freq_"))]
    encoded = [column for column in common if column not in original]
    columns = original + history + encoded
    parts = load_all_splits(("train", "validation"))
    frames = [
        pd.concat([part["df"][original], build_causal_history_features(part["df"], part["ids"])[history]],
                  axis=1, verify_integrity=True)
        for part in parts.values()
    ]
    y = parts["train"]["y"]
    folds = prepare_folds(*frames, y, parts["train"]["groups"])
    weights = {f"bobot_{weight:g}": weight for weight in WEIGHTS}
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def fit(item):
        name, weight = item
        oof, val, _ = cross_predict(model, folds, y, columns, name, fold_executor=fold_executor, positive_weight=weight)
        return name, summarize_trial(y, oof, val, history, policy=POLICY)

    with ThreadPoolExecutor(max_workers=args.workers) as fold_executor, ThreadPoolExecutor(max_workers=len(weights)) as recipes:
        trials = dict(recipes.map(fit, weights.items()))

    scores = {BASELINE: baseline.loc[baseline.policy.eq(POLICY), "oof_f1"].item()}
    scores.update({name: row["oof_f1"] for name, row in trials.items()})
    all_weights = {BASELINE: 1.0, **weights}
    winner = max(scores, key=lambda name: (scores[name], -all_weights[name]))
    write_json(OUTPUT / f"{model}_locked.json", {
        "model": model, "folds": 5, "test_evaluated": False, "selected_variant": winner,
        "selection_policy": POLICY, "columns": columns, "reference": reference,
        "variants": {name: {"positive_weight": weight, "oof_f1": scores[name],
                            "thresholds": trials[name]["thresholds"] if name in trials else spec["variants"][reference]["thresholds"]}
                     for name, weight in all_weights.items()},
    })
    activities = {name: f"Beri bobot {weight:g} pada kasus positif saat melatih model" for name, weight in weights.items()}
    rows = baseline.to_dict("records") + evaluate_locked(
        model, weights, trials, y, parts["validation"]["y"], len(common), activities,
    )
    for row in rows:
        row["positive_weight"] = all_weights[row["variant"]]
        row["selected_oof"] = row["variant"] == winner
    save_metrics(OUTPUT / f"{model}_validation.csv", rows, baseline_name=BASELINE)
    print(f"{model}: final OOF choice: {winner}", flush=True)


if __name__ == "__main__":
    main()
