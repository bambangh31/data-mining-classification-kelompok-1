"""Extend the winning eight-history-feature strategy under the same grouped protocol."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_feature_strategy_comparison import OUTPUT as STRATEGY_OUTPUT
from src.uci_history_additions import MODELS
from src.uci_history_pruning import prepare_folds, save_metrics
from src.uci_history_stepwise import OUTPUT as STEPWISE_OUTPUT, POLICY, cross_predict, evaluate_locked, summarize_trial
from src.uci_push_performance import OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "history_expand"
REFERENCE = "seleksi_pruning_lanjut_2"
SIZES = (10, 12, 16)
EXTENDED_SIZES = (20, 24)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--extend", action="store_true", help="Continue an existing expansion beyond 16 history features.")
    args = parser.parse_args()
    model = args.model

    source = OUTPUT if args.extend else STRATEGY_OUTPUT
    sizes = EXTENDED_SIZES if args.extend else SIZES
    suffix = "_extended" if args.extend else ""
    history_key = "history_columns" if args.extend else "added_columns"
    previous_path = source / f"{model}_validation.csv"
    spec = json.loads((source / f"{model}_feature_sets.json").read_text(encoding="utf-8"))
    previous = pd.read_csv(previous_path, float_precision="round_trip")
    prior_names = [REFERENCE, spec["selected_variant"]]
    previous = previous[previous.variant.isin(prior_names)].drop(columns=previous.filter(regex="^delta_").columns)
    if len(previous) != 5 * len(prior_names) or previous.loc[previous.variant.eq(REFERENCE), "features"].unique().tolist() != [34]:
        raise ValueError("Missing comparable prior results")

    reference = spec["variants"][REFERENCE][history_key]
    ranking = pd.read_csv(STEPWISE_OUTPUT / f"{model}_ranking.csv")["feature"].tolist()
    if len(reference) != 8 or not set(reference).issubset(ranking) or len(set(ranking)) < max(sizes):
        raise ValueError("The reference history subset or ranking is incomplete")
    ordered = reference + [column for column in ranking if column not in reference]
    definitions = {f"riwayat_{size}": ordered[:size] for size in sizes}

    common = spec["common_inputs"]
    original = [column for column in common if not column.startswith(("te_", "freq_"))]
    encoded = [column for column in common if column not in original]
    parts = load_all_splits(("train", "validation"))
    frames = [
        pd.concat([part["df"][original], build_causal_history_features(part["df"], part["ids"])], axis=1, verify_integrity=True)
        for part in parts.values()
    ]
    y = parts["train"]["y"]
    folds = prepare_folds(*frames, y, parts["train"]["groups"])
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def fit(item):
        name, history = item
        oof, val, _ = cross_predict(
            model, folds, y, original + history + encoded, name, fold_executor=fold_executor,
        )
        return name, summarize_trial(y, oof, val, history)

    with ThreadPoolExecutor(max_workers=args.workers) as fold_executor, ThreadPoolExecutor(max_workers=len(sizes)) as recipes:
        trials = dict(recipes.map(fit, definitions.items()))

    prior_oof = previous[previous.policy.eq(POLICY)].set_index("variant")["oof_f1"]
    scores = {**prior_oof.to_dict(), **{name: trial["oof_f1"] for name, trial in trials.items()}}
    feature_sets = {name: spec["variants"][name][history_key] for name in prior_names} | definitions
    winner = max(scores, key=lambda name: (scores[name], -len(feature_sets[name])))
    write_json(OUTPUT / f"{model}{suffix}_feature_sets.json", {
        "model": model, "folds": 5, "selection_policy": POLICY, "test_evaluated": False,
        "selected_variant": winner, "prior_results": str(previous_path.relative_to(OUTPUT_DIR)),
        "ranking_source": f"history_stepwise/{model}_ranking.csv", "common_inputs": common,
        "variants": {name: {"history_columns": columns, "oof_f1": scores[name],
                            "thresholds": trials[name]["thresholds"] if name in trials else spec["variants"][name]["thresholds"]}
                     for name, columns in feature_sets.items()},
    })
    activities = {name: f"Perluas 8 fitur riwayat menjadi {len(columns)} berdasarkan peringkat awal"
                  for name, columns in definitions.items()}
    rows = previous.to_dict("records") + evaluate_locked(
        model, definitions, trials, y, parts["validation"]["y"], len(common), activities,
    )
    for row in rows:
        row["selected_oof"] = row["variant"] == winner
    save_metrics(OUTPUT / f"{model}{suffix}_validation.csv", rows, baseline_name=REFERENCE)
    print(f"{model}: final OOF choice: {winner}", flush=True)


if __name__ == "__main__":
    main()
