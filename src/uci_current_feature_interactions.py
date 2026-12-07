"""Measure train-set feature associations and test explicit interaction groups."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_corr_pair_experiments import build_corr_interactions
from src.uci_feature_experiments import _icd9_group, cramers_v_corrected
from src.uci_history_additions import MODELS
from src.uci_history_class_weights import OUTPUT as WEIGHT_OUTPUT
from src.uci_history_pruning import prepare_folds, save_metrics
from src.uci_history_stepwise import cross_predict, evaluate_locked, summarize_trial
from src.uci_push_performance import OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "current_feature_interactions"
BASELINE = "acuan"
POLICY = "f1_maks"
VARIANTS = {
    "interaksi_klinis": ("Gabungkan diabetesMed, insulin dan metformin, serta diagnosis utama dan jumlah tindakan",
                         ["fe_therapy_profile", "fe_diag1_x_proc"]),
    "interaksi_riwayat": ("Gabungkan intensitas rawat inap dan IGD antara dua kunjungan yang tercatat",
                          ["pair_inpatient", "pair_emergency"]),
}


def utilization_bucket(series):
    return pd.cut(series, [-1, 0, 1, np.inf], labels=["0", "1", "2plus"]).astype("string").fillna("tidak_tercatat")


def build_pairs(raw, history):
    clinical = build_corr_interactions(raw)[VARIANTS["interaksi_klinis"][1]]
    historical = pd.DataFrame({
        f"pair_{service}": (
            utilization_bucket(raw[f"number_{service}"]) + "__" +
            utilization_bucket(history[f"hist_prev_number_{service}"])
        ).astype(object)
        for service in ("inpatient", "emergency")
    }, index=raw.index)
    return pd.concat([clinical, historical], axis=1, verify_integrity=True)


def association_rows(raw, history):
    pairs = [
        ("diabetesMed", raw["diabetesMed"], "insulin", raw["insulin"]),
        ("diabetesMed", raw["diabetesMed"], "metformin", raw["metformin"]),
        ("insulin", raw["insulin"], "metformin", raw["metformin"]),
        ("diag_1_group", _icd9_group(raw["diag_1"]), "num_procedures_binned",
         pd.cut(raw["num_procedures"], [-1, 0, 2, np.inf])),
    ]
    rows = [{"feature_a": left, "feature_b": right, "method": "Cramer's V (corrected)",
             "value": cramers_v_corrected(x, y), "rows": len(raw)} for left, x, right, y in pairs]
    for service in ("inpatient", "emergency"):
        left, right = f"number_{service}", f"hist_prev_number_{service}"
        paired = pd.concat([raw[left], history[right]], axis=1).dropna()
        rows.append({"feature_a": left, "feature_b": right, "method": "Spearman",
                     "value": paired[left].corr(paired[right], method="spearman"), "rows": len(paired)})
    return rows


def run_feature_groups(model, workers, output, variants, build_features, *, train_audit=None):
    spec = json.loads((WEIGHT_OUTPUT / f"{model}_locked.json").read_text(encoding="utf-8"))
    source = pd.read_csv(WEIGHT_OUTPUT / f"{model}_validation.csv", float_precision="round_trip")
    reference = source.loc[source.variant.eq(spec["selected_variant"])].drop(columns=source.filter(regex=r"^delta_").columns)
    reference = reference.assign(variant=BASELINE, activity="Acuan dengan bobot kelas yang sudah dipilih")
    if len(reference) != 5:
        raise ValueError("Missing comparable baseline results")
    weight = spec["variants"][spec["selected_variant"]]["positive_weight"]
    columns = spec["columns"]
    original = [column for column in columns if not column.startswith(("te_", "freq_", "hist_"))]
    history_columns = [column for column in columns if column.startswith("hist_")]
    parts = load_all_splits(("train", "validation"))
    frames = []
    output.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation"):
        part = parts[split]
        raw = part["df"]
        history = build_causal_history_features(raw, part["ids"])
        frames.append(pd.concat([raw[original], history[history_columns], build_features(raw, history)],
                                axis=1, verify_integrity=True))
        if split == "train" and train_audit is not None:
            pd.DataFrame(train_audit(raw, history)).to_csv(output / f"{model}_train_associations.csv", index=False)
    y = parts["train"]["y"]
    folds = prepare_folds(*frames, y, parts["train"]["groups"])

    def fit(item):
        name, (_, additions) = item
        oof, val, _ = cross_predict(model, folds, y, columns + additions, name, fold_executor=fold_executor,
                                    positive_weight=weight)
        return name, summarize_trial(y, oof, val, history_columns, policy=POLICY)

    with ThreadPoolExecutor(max_workers=workers) as fold_executor, ThreadPoolExecutor(max_workers=len(variants)) as recipes:
        trials = dict(recipes.map(fit, variants.items()))
    baseline_score = reference.loc[reference.policy.eq(POLICY), "oof_f1"].item()
    scores = {BASELINE: baseline_score, **{name: trial["oof_f1"] for name, trial in trials.items()}}
    winner = max(scores, key=lambda name: (scores[name], name == BASELINE))
    write_json(output / f"{model}_protocol.json", {
        "model": model, "positive_weight": weight, "test_evaluated": False, "selection_policy": POLICY,
        "baseline_columns": columns, "selected_variant": winner,
        "added_columns": {name: additions for name, (_, additions) in variants.items()},
        "oof_f1": scores,
    })
    rows = reference.to_dict("records") + evaluate_locked(
        model, variants, trials, y, parts["validation"]["y"], len(columns) - len(history_columns),
        {name: activity for name, (activity, _) in variants.items()},
    )
    for row in rows:
        if row["variant"] in variants:
            row["features"] += len(variants[row["variant"]][1])
        row["selected_oof"] = row["variant"] == winner
    save_metrics(output / f"{model}_validation.csv", rows, baseline_name=BASELINE)
    print(f"{model}: selected on training: {winner}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    run_feature_groups(args.model, args.workers, OUTPUT, VARIANTS, build_pairs, train_audit=association_rows)


if __name__ == "__main__":
    main()
