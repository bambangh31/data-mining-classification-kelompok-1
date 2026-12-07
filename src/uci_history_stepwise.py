"""Screen all retained history columns and retrain selected additions and removals."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_history_additions import BASELINE, MODELS, lab_therapy_features
from src.uci_history_pruning import (
    OUTPUT as PRUNING_OUTPUT,
    fit_tree_predictor,
    prepare_folds,
    save_metrics,
    threshold_policies,
)
from src.uci_push_performance import HIGH_CARD_COLS, OUTPUT_DIR, SEED, build_unified_features, load_all_splits

OUTPUT = OUTPUT_DIR / "history_stepwise"
POLICY = "acc_oof_80%"
N_STEPS = 3
COMPACT_SIZE = 8


def cross_predict(model, folds, y, columns, name, *, permute=(), workers=1, fold_executor=None,
                  positive_weight=1.0, resample=None, positive_class=1):
    """Use the same grouped folds for ranking, subset selection, and threshold fitting."""
    def run_fold(task):
        fold, (fit_idx, hold_idx, fit, hold, validation) = task
        predict = fit_tree_predictor(
            model, fit[columns], y[fit_idx], fold, positive_weight=positive_weight,
            resample=resample, positive_class=positive_class,
        )
        hold_frame = hold[columns]
        hold_pred = predict(hold_frame)
        val_pred = predict(validation[columns])
        deltas = {}
        if permute:
            plain_loss = log_loss(y[hold_idx], hold_pred)
            permutation = np.random.default_rng(SEED + fold).permutation(len(hold_idx))
            for column in permute:
                shuffled = hold_frame.assign(**{column: hold_frame[column].to_numpy()[permutation]})
                deltas[column] = log_loss(y[hold_idx], predict(shuffled, prediction_threads=2)) - plain_loss
        print(f"{model} / {name}: fold {fold}/{len(folds)}", flush=True)
        return hold_idx, hold_pred, val_pred, deltas

    oof = np.empty(len(y), dtype=float)
    val = np.zeros(len(folds[0][-1]))
    losses = []
    pool = nullcontext(fold_executor) if fold_executor else ThreadPoolExecutor(max_workers=workers)
    with pool as executor:
        for hold_idx, hold_pred, val_pred, deltas in executor.map(run_fold, enumerate(folds, 1)):
            oof[hold_idx] = hold_pred
            val += val_pred / len(folds)
            losses.append(deltas)
    ranking = pd.DataFrame(losses)
    return oof, val, ranking


def summarize_trial(y, prediction, val_prediction, history, *, policy=POLICY):
    thresholds = threshold_policies(y, prediction)
    metrics = binary_metrics(y, prediction, thresholds[policy])
    return {
        "history": list(history), "oof_accuracy": metrics["accuracy"], "oof_f1": metrics["f1"],
        "thresholds": thresholds, "oof_pred": prediction, "val_pred": val_prediction,
    }


def fit_trial(model, folds, y, full_columns, all_history, subset, name, fold_executor):
    # Preserve column order so paths converge to the same representation for identical subsets.
    history = [column for column in all_history if column in subset]
    excluded = set(all_history) - set(history)
    columns = [column for column in full_columns if column not in excluded]
    oof, val, _ = cross_predict(model, folds, y, columns, name, fold_executor=fold_executor)
    return summarize_trial(y, oof, val, history)


def search_path(fit, method, candidates, initial_name, initial_trial):
    trial = initial_trial
    winner = initial_name
    results, log = {}, []
    for step, column in enumerate(candidates, 1):
        name = f"{method}_{step}"
        history = set(trial["history"])
        if method == "forward":
            history.add(column)
        else:
            history.remove(column)
        candidate = fit(history, name)
        delta = candidate["oof_f1"] - trial["oof_f1"]
        accepted = delta > 0 if method == "forward" else delta >= 0
        log.append({
            "variant": name, "method": method, "step": step, "feature": column,
            "compared_with": winner, "accepted": accepted, "delta_oof_f1": delta,
        })
        results[name] = candidate
        if accepted:
            trial, winner = candidate, name
    return results, log, winner


def evaluate_locked(model, names, trials, y_train, y_validation, base_count, activities):
    rows = []
    for name in names:
        trial = trials[name]
        for policy, threshold in trial["thresholds"].items():
            oof = binary_metrics(y_train, trial["oof_pred"], threshold)
            metrics = binary_metrics(y_validation, trial["val_pred"], threshold)
            rows.append({
                "model": model, "variant": name, "activity": activities.get(name, name),
                "features": base_count + len(trial["history"]), "history_features": len(trial["history"]),
                "policy": policy, "threshold": threshold, "oof_accuracy": oof["accuracy"], "oof_f1": oof["f1"],
                **metrics,
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--reuse-ranking", action="store_true", help="Reuse the saved ranking from an interrupted run.")
    args = parser.parse_args()
    model = args.model

    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    specs = json.loads((PRUNING_OUTPUT / "feature_sets.json").read_text(encoding="utf-8"))
    current = specs["variants"][BASELINE]["columns_before_encoding"]
    history = [column for column in current if column.startswith("hist_")]
    parts = load_all_splits(("train", "validation"))
    frames = []
    for part in parts.values():
        original = build_unified_features(part["df"], part["ids"], summary["kept_features_stage2"], summary["best_fe_groups"])
        if model == "LightGBM":
            labs = lab_therapy_features(part["df"])
            original = pd.concat([original, labs], axis=1, verify_integrity=True)
        frames.append(original)
    if model == "LightGBM":
        current.extend(labs.columns)
    current.extend(f"{prefix}_{column}" for column in HIGH_CARD_COLS for prefix in ("te", "freq"))
    base = [column for column in current if column not in history]
    if len(history) != 29 or len(base) + len(history) != (76 if model == "LightGBM" else 73):
        raise ValueError("Unexpected baseline feature count")

    y = parts["train"]["y"]
    folds = prepare_folds(*frames, y, parts["train"]["groups"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ranking_path = OUTPUT / f"{model}_ranking.csv"
    if args.reuse_ranking:
        ranking = pd.read_csv(ranking_path, index_col="feature")
        if len(ranking) != len(history) or set(ranking.index) != set(history):
            raise ValueError("Saved ranking does not cover the current history features")
    print(f"{model}: {'reusing the saved ranking' if args.reuse_ranking else f'screening {len(history)} history features'}", flush=True)
    oof, val, fold_deltas = cross_predict(
        model, folds, y, current, "acuan_penuh", permute=() if args.reuse_ranking else history, workers=args.workers,
    )
    if not args.reuse_ranking:
        ranking = fold_deltas.T.rename(columns=lambda i: f"delta_log_loss_fold_{i + 1}")
        ranking["mean_delta_log_loss"] = ranking.mean(axis=1)
        ranking = ranking.sort_values("mean_delta_log_loss", ascending=False, kind="stable")
        ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
        ranking.rename_axis("feature").to_csv(ranking_path)
    ranked = ranking.index.tolist()
    trials = {"acuan_penuh": summarize_trial(y, oof, val, history)}

    def fit(subset, name):
        return fit_trial(model, folds, y, current, history, subset, name, fold_executor)

    def forward():
        no_history = fit([], "tanpa_riwayat")
        results, log, winner = search_path(fit, "forward", ranked[:N_STEPS], "tanpa_riwayat", no_history)
        return {"tanpa_riwayat": no_history, **results}, log, winner

    with ThreadPoolExecutor(max_workers=args.workers) as fold_executor, ThreadPoolExecutor(max_workers=3) as executor:
        forward_run = executor.submit(forward)
        pruning_run = executor.submit(
            search_path, fit, "pruning", ranked[-N_STEPS:][::-1], "acuan_penuh", trials["acuan_penuh"],
        )
        compact_run = executor.submit(fit, ranked[:COMPACT_SIZE], "top_8")
        forward_trials, forward_log, forward_winner = forward_run.result()
        pruning_trials, pruning_log, pruning_winner = pruning_run.result()
        trials.update(forward_trials)
        trials.update(pruning_trials)
        trials["top_8"] = compact_run.result()

    activities = {"acuan_penuh": "Acuan dengan 29 fitur riwayat", "tanpa_riwayat": "Acuan tanpa riwayat",
                  "top_8": "Pertahankan 8 fitur riwayat peringkat tertinggi"}
    for row in forward_log + pruning_log:
        verb = "Tambah" if row["method"] == "forward" else "Hapus"
        activities[row["variant"]] = f"{verb} {row['feature']}"
    log_rows = {row["variant"]: row for row in forward_log + pruning_log}
    pd.DataFrame([{
        "variant": name, "activity": activities[name],
        **{key: value for key, value in log_rows.get(name, {}).items() if key != "variant"},
        "features": len(base) + len(trial["history"]), "history_features": len(trial["history"]),
        "oof_accuracy": trial["oof_accuracy"], "oof_f1": trial["oof_f1"], "threshold": trial["thresholds"][POLICY],
    } for name, trial in trials.items()]).to_csv(OUTPUT / f"{model}_selection.csv", index=False)

    finalists = list(dict.fromkeys(["acuan_penuh", "tanpa_riwayat", forward_winner, pruning_winner, "top_8"]))
    winner = max(finalists, key=lambda name: (trials[name]["oof_f1"], -len(trials[name]["history"])))
    write_json(OUTPUT / f"{model}_locked.json", {
        "model": model, "folds": 5, "test_evaluated": False, "selection_policy": POLICY,
        "screening": "mean increase in held-fold log loss after one permutation per feature and fold",
        "reused_ranking": args.reuse_ranking,
        "forward_winner": forward_winner, "pruning_winner": pruning_winner, "oof_winner": winner,
        "validated_variants": finalists, "non_history_columns": base,
        "trials": {name: {"history_columns": trial["history"], "thresholds": trial["thresholds"]}
                   for name, trial in trials.items()},
    })
    rows = evaluate_locked(model, finalists, trials, y, parts["validation"]["y"], len(base), activities)
    save_metrics(OUTPUT / f"{model}_validation.csv", rows, baseline_name="acuan_penuh")
    print(f"{model}: OOF winner: {winner}.", flush=True)


if __name__ == "__main__":
    main()
