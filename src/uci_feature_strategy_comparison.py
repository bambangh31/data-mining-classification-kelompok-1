"""Compare three feature strategies against the same feature baseline."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_corr_pair_experiments import build_corr_interactions
from src.uci_feature_experiments import _icd9_group, build_engineered_feature_groups
from src.uci_history_additions import MODELS, diagnosis_features, lab_therapy_features
from src.uci_history_pruning import prepare_folds, save_metrics
from src.uci_history_stepwise import (
    OUTPUT as STEPWISE_OUTPUT,
    POLICY,
    cross_predict,
    evaluate_locked,
    summarize_trial,
)
from src.uci_push_performance import HIGH_CARD_COLS, OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "strategy_comparison"
BASELINE = "acuan"
STRATEGIES = ("interaksi_korelasi", "seleksi_pruning", "rekayasa_klinis")


def build_frames(parts, summary):
    frames = []
    for split in ("train", "validation"):
        part = parts[split]
        frame = part["df"]
        clinical = build_engineered_feature_groups(frame)
        diagnoses = pd.cut(frame["number_diagnoses"], bins=[-1, 4, 8, float("inf")], labels=["0_4", "5_8", "9plus"])
        crosses = pd.DataFrame({
            f"strat_{column}_x_dx_count": _icd9_group(frame[column]) + "__" + diagnoses.astype(str)
            for column in ("diag_3", "diag_2")
        }, index=frame.index)
        groups = {
            "interaksi": build_corr_interactions(frame),
            "interaksi_lanjutan": crosses,
            "riwayat": build_causal_history_features(frame, part["ids"]),
            "klinis": pd.concat([clinical[name] for name in summary["best_fe_groups"]], axis=1),
            "lab": lab_therapy_features(frame),
            "diagnosis": diagnosis_features(frame, part["ids"]),
        }
        frames.append(pd.concat([frame[summary["kept_features_stage2"]], *groups.values()], axis=1, verify_integrity=True))
    return frames, {name: list(features.columns) for name, features in groups.items()}


def definitions(model, groups):
    locked = json.loads((STEPWISE_OUTPUT / f"{model}_locked.json").read_text(encoding="utf-8"))
    history = locked["trials"][locked["forward_winner"]]["history_columns"]
    rank = pd.read_csv(STEPWISE_OUTPUT / f"{model}_ranking.csv")["feature"].tolist()
    if len(history) != 3 or not set(history).issubset(rank):
        raise ValueError("Expected three history features locked by the previous forward selection")
    next_history = [feature for feature in rank if feature not in history]
    primary = {
        BASELINE: ("Acuan 16 fitur asli dengan encoding yang sama", []),
        STRATEGIES[0]: ("Tambah empat interaksi kandidat dari analisis asosiasi", groups["interaksi"]),
        STRATEGIES[1]: ("Tambah tiga fitur riwayat hasil seleksi maju dan pemangkasan dari putaran sebelumnya", history),
        STRATEGIES[2]: ("Tambah fitur status pulang, kelompok diagnosis, dan regimen obat", groups["klinis"]),
    }
    extensions = {
        STRATEGIES[0]: [
            ("Tambah interaksi diagnosis ketiga dan jumlah diagnosis", groups["interaksi_lanjutan"][:1]),
            ("Tambah pula interaksi diagnosis kedua dan jumlah diagnosis", groups["interaksi_lanjutan"]),
        ],
        STRATEGIES[1]: [
            ("Tambah satu fitur riwayat berikutnya menurut peringkat data latih", next_history[:1]),
            ("Perluas subset menjadi delapan fitur riwayat", next_history[:5]),
        ],
        STRATEGIES[2]: [
            ("Tambah profil laboratorium dan terapi", groups["lab"]),
            ("Tambah pula kesinambungan diagnosis antarkunjungan", groups["lab"] + groups["diagnosis"]),
        ],
    }
    return primary, extensions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    model = args.model

    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    parts = load_all_splits(("train", "validation"))
    frames, groups = build_frames(parts, summary)
    y, y_val = parts["train"]["y"], parts["validation"]["y"]
    folds = prepare_folds(*frames, y, parts["train"]["groups"])
    original_columns = summary["kept_features_stage2"]
    encoded_columns = [
        f"{prefix}_{column}" for column in HIGH_CARD_COLS for prefix in ("te", "freq")
    ]
    inputs = original_columns + encoded_columns
    primary, extensions = definitions(model, groups)
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def fit(item):
        name, (_, added) = item
        columns = original_columns + added + encoded_columns
        oof, val, _ = cross_predict(model, folds, y, columns, name, fold_executor=fold_executor)
        history = [column for column in added if column.startswith("hist_")]
        return name, summarize_trial(y, oof, val, history)

    def select(candidates, trials, specs):
        return max(candidates, key=lambda name: (trials[name]["oof_f1"], -len(specs[name][1])))

    with ThreadPoolExecutor(max_workers=args.workers) as fold_executor, ThreadPoolExecutor(max_workers=4) as recipes:
        trials = dict(recipes.map(fit, primary.items()))
        best_strategy = select(STRATEGIES, trials, primary)
        accepted = trials[best_strategy]["oof_f1"] > trials[BASELINE]["oof_f1"]
        followup = {
            f"{best_strategy}_lanjut_{i}": (activity, primary[best_strategy][1] + extra)
            for i, (activity, extra) in enumerate(extensions[best_strategy], 1)
        } if accepted else {}
        print(f"{model}: best strategy on training: {best_strategy}; above baseline: {accepted}", flush=True)
        write_json(OUTPUT / f"{model}_strategy_lock.json", {
            "selection_policy": POLICY, "winning_strategy": best_strategy, "beats_baseline_oof": accepted,
            "initial_trials": {name: {"activity": activity, "added_columns": added, "oof_f1": trials[name]["oof_f1"]}
                               for name, (activity, added) in primary.items()},
            "followup_locked_before_validation": followup,
        })
        trials.update(recipes.map(fit, followup.items()))

    specs = {**primary, **followup}
    winner = select([BASELINE, best_strategy, *followup], trials, specs)
    write_json(OUTPUT / f"{model}_feature_sets.json", {
        "model": model, "folds": 5, "test_evaluated": False, "selection_policy": POLICY,
        "winning_strategy": best_strategy, "selected_variant": winner, "common_inputs": inputs,
        "variants": {name: {"activity": activity, "added_columns": columns, "thresholds": trials[name]["thresholds"]}
                     for name, (activity, columns) in specs.items()},
    })
    rows = evaluate_locked(model, list(specs), trials, y, y_val, len(inputs), {
        name: activity for name, (activity, _) in specs.items()
    })
    for row in rows:
        row["features"] = len(inputs) + len(specs[row["variant"]][1])
        row["selected_oof"] = row["variant"] == winner
    save_metrics(OUTPUT / f"{model}_validation.csv", rows, baseline_name=BASELINE)
    print(f"{model}: final OOF choice: {winner}", flush=True)


if __name__ == "__main__":
    main()
