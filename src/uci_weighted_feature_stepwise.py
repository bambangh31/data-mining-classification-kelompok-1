"""Run forward and backward feature steps on the current class-weighted UCI models."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_history_additions import MODELS
from src.uci_history_class_weights import OUTPUT as WEIGHT_OUTPUT
from src.uci_history_pruning import prepare_folds, save_metrics
from src.uci_history_stepwise import (
    OUTPUT as RANKING_OUTPUT,
    cross_predict,
    evaluate_locked,
    search_path,
    summarize_trial,
)
from src.uci_push_performance import OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "weighted_feature_stepwise"
BASELINE = "acuan"
POLICY = "f1_maks"
STEPS = 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    model = args.model
    spec = json.loads((WEIGHT_OUTPUT / f"{model}_locked.json").read_text(encoding="utf-8"))
    previous = pd.read_csv(WEIGHT_OUTPUT / f"{model}_validation.csv", float_precision="round_trip")
    reference = previous[previous.variant.eq(spec["selected_variant"])]
    reference = reference.drop(columns=reference.filter(regex=r"^delta_").columns)
    reference = reference.assign(variant=BASELINE, activity="Acuan dengan bobot kelas yang sudah dipilih")
    if len(reference) != 5:
        raise ValueError("Expected five threshold policies from the weighted baseline")
    chosen = spec["variants"][spec["selected_variant"]]
    weight = chosen["positive_weight"]
    columns = spec["columns"]
    history = [column for column in columns if column.startswith("hist_")]
    original = [column for column in columns if not column.startswith(("hist_", "te_", "freq_"))]
    ranking = pd.read_csv(RANKING_OUTPUT / f"{model}_ranking.csv")["feature"].tolist()
    add = [column for column in ranking if column not in history][:STEPS]
    drop = [column for column in reversed(ranking) if column in history][:STEPS]
    if len(add) != STEPS or len(drop) != STEPS:
        raise ValueError("Feature ranking does not provide enough candidates for both paths")
    parts = load_all_splits(("train", "validation"))
    frames = [pd.concat([part["df"][original], build_causal_history_features(part["df"], part["ids"])[history + add]],
                        axis=1, verify_integrity=True) for part in parts.values()]
    y = parts["train"]["y"]
    folds = prepare_folds(*frames, y, parts["train"]["groups"])
    initial = {"history": history, "oof_f1": reference.loc[reference.policy.eq(POLICY), "oof_f1"].item()}

    def fit(subset, name):
        selected = [column for column in columns if column not in history or column in subset]
        selected += [column for column in add if column in subset]
        oof, val, _ = cross_predict(model, folds, y, selected, name, fold_executor=fold_executor,
                                    positive_weight=weight)
        return summarize_trial(y, oof, val, [c for c in selected if c.startswith("hist_")], policy=POLICY)

    with ThreadPoolExecutor(max_workers=args.workers) as fold_executor, ThreadPoolExecutor(max_workers=2) as paths:
        forward = paths.submit(search_path, fit, "forward", add, BASELINE, initial)
        pruning = paths.submit(search_path, fit, "pruning", drop, BASELINE, initial)
        additions, forward_log, forward_best = forward.result()
        removals, pruning_log, pruning_best = pruning.result()
    trials = {**additions, **removals}
    scores = {BASELINE: initial["oof_f1"], **{name: trial["oof_f1"] for name, trial in trials.items()}}
    best_history = {BASELINE: history, **{name: trial["history"] for name, trial in trials.items()}}
    winner = max((BASELINE, forward_best, pruning_best), key=lambda name: (scores[name], -len(best_history[name])))
    log = forward_log + pruning_log
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / f"{model}_protocol.json", {
        "model": model, "test_evaluated": False, "selection_policy": POLICY, "positive_weight": weight,
        "selected_variant": winner, "ranking_source": f"history_stepwise/{model}_ranking.csv",
        "baseline_columns": columns, "history_columns": best_history,
    })
    decisions = pd.DataFrame([{**step, "features": len(columns) - len(history) + len(best_history[step["variant"]]),
                               "oof_f1": scores[step["variant"]]} for step in log])
    decisions.to_csv(OUTPUT / f"{model}_decisions.csv", index=False)
    activities = {step["variant"]: f"{'Tambah' if step['method'] == 'forward' else 'Hapus'} {step['feature']}"
                  for step in log}
    rows = reference.to_dict("records") + evaluate_locked(
        model, trials, trials, y, parts["validation"]["y"], len(columns) - len(history), activities,
    )
    for row in rows:
        row["selected_oof"] = row["variant"] == winner
    save_metrics(OUTPUT / f"{model}_validation.csv", rows, baseline_name=BASELINE)
    print(f"{model}: selected on training: {winner}", flush=True)


if __name__ == "__main__":
    main()
