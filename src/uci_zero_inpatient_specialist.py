"""Evaluate a LightGBM specialist for encounters with zero prior-year inpatient visits."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.preprocess import write_json
from src.uci_annual_utilization import paired_f1_interval
from src.uci_causal_history import build_causal_history_features
from src.uci_f1_routing import classification_metrics, classify, grouped_thresholds
from src.uci_history_additions import lab_therapy_features
from src.uci_history_class_weights import OUTPUT as WEIGHT_OUTPUT
from src.uci_history_pruning import fit_tree_predictor, prepare_folds, threshold_policies
from src.uci_push_performance import OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "zero_inpatient_specialist"
BASELINE = ("acuan", "global")
GROUP_POLICY = "ambang_per_kelompok"
EXTRA_RAW = ["age", "admission_type_id", "num_lab_procedures", "number_outpatient"]
RATIOS = (0.25, 0.50, 0.75, 1.0)


def train_scores(folds, y, columns, specialist_columns, train_zero, val_zero, weight):
    def fit_fold(item):
        fold, (fit_idx, hold_idx, fit, hold, validation) = item
        main = fit_tree_predictor("LightGBM", fit[columns], y[fit_idx], fold, positive_weight=weight)
        group_fit = train_zero[fit_idx]
        group_hold = train_zero[hold_idx]
        specialist = fit_tree_predictor(
            "LightGBM", fit.loc[group_fit, specialist_columns], y[fit_idx][group_fit], fold, positive_weight=weight,
        )
        base_oof = main(hold[columns])
        base_val = main(validation[columns])
        specialist_oof, specialist_val = base_oof.copy(), base_val.copy()
        specialist_oof[group_hold] = specialist(hold.loc[group_hold, specialist_columns])
        specialist_val[val_zero] = specialist(validation.loc[val_zero, specialist_columns])
        print(f"Completed patient fold {fold}/5.", flush=True)
        return hold_idx, base_oof, base_val, specialist_oof, specialist_val

    base_oof, spec_oof = np.empty(len(y)), np.empty(len(y))
    base_val, spec_val = np.zeros(len(val_zero)), np.zeros(len(val_zero))
    with ThreadPoolExecutor(max_workers=2) as executor:
        for held, fit_oof, fit_val, group_oof, group_val in executor.map(fit_fold, enumerate(folds, 1)):
            base_oof[held], spec_oof[held] = fit_oof, group_oof
            base_val += fit_val / len(folds)
            spec_val += group_val / len(folds)
    return (base_oof, base_val), (spec_oof, spec_val)


def main():
    spec = json.loads((WEIGHT_OUTPUT / "LightGBM_locked.json").read_text(encoding="utf-8"))
    columns = spec["columns"]
    selected = spec["variants"][spec["selected_variant"]]
    required = [c for c in columns if not c.startswith(("te_", "freq_", "hist_"))] + EXTRA_RAW
    parts = load_all_splits(("train", "validation"))
    frames, groups = [], []
    for part in parts.values():
        raw = part["df"]
        lab = lab_therapy_features(raw)
        frames.append(pd.concat([raw[required], build_causal_history_features(raw, part["ids"]), lab],
                                axis=1, verify_integrity=True))
        groups.append(raw["number_inpatient"].eq(0).to_numpy())
    train_zero, val_zero = groups
    specialist_columns = columns + EXTRA_RAW + lab.columns.tolist()
    train, validation = parts["train"], parts["validation"]
    y, y_val = train["y"], validation["y"]
    folds = prepare_folds(*frames, y, train["groups"])
    baseline, specialist = train_scores(
        folds, y, columns, specialist_columns, train_zero, val_zero, selected["positive_weight"],
    )
    if not np.isclose(threshold_policies(y, baseline[0])["f1_maks"], selected["thresholds"]["f1_maks"], atol=1e-14, rtol=0):
        raise ValueError("The previously evaluated baseline was not reproduced")
    scores = {"acuan": baseline}
    for ratio in RATIOS:
        scores[f"spesialis_{ratio:.0%}"] = tuple(before + ratio * (after - before)
                                               for before, after in zip(baseline, specialist))
    train_groups = {"global": np.zeros(len(y), dtype=int), GROUP_POLICY: train_zero}
    validation_groups = {"global": np.zeros(len(y_val), dtype=int), GROUP_POLICY: val_zero}
    configs = {}
    for name, (oof, _) in scores.items():
        for policy, group in train_groups.items():
            cutoffs = grouped_thresholds(y, oof, group)
            f1 = classification_metrics(y, classify(oof, group, cutoffs))["f1"]
            configs[name, policy] = (cutoffs, f1)
    choice = max(configs, key=lambda key: (configs[key][1], key == BASELINE))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "protocol.json", {
        "test_evaluated": False, "selection": "maximum pooled F1 from patient-grouped training predictions",
        "focus_group": "number_inpatient == 0", "selected": list(choice), "general_features": columns,
        "specialist_features": specialist_columns,
        "candidates": [{"score": name, "threshold_policy": policy, "thresholds": cutoffs, "oof_f1": f1}
                       for (name, policy), (cutoffs, f1) in configs.items()],
    })
    predictions = {key: classify(scores[key[0]][1], validation_groups[key[1]], cutoffs)
                   for key, (cutoffs, _) in configs.items()}
    metrics, audit = [], []
    for (name, policy), prediction in predictions.items():
        key = (name, policy)
        row = {"score": name, "threshold_policy": policy, "selected_oof": key == choice,
               "oof_f1": configs[key][1], **classification_metrics(y_val, prediction)}
        if key == choice:
            low, high = paired_f1_interval(y_val, predictions[BASELINE], prediction, validation["groups"])
            row.update(delta_f1_ci95_low=low, delta_f1_ci95_high=high)
        metrics.append(row)
        for zero in (True, False):
            mask = val_zero == zero
            pred, truth = prediction[mask], y_val[mask]
            audit.append({"score": name, "threshold_policy": policy, "zero_inpatient": zero, "rows": int(mask.sum()),
                          "false_negatives": int(((truth == 1) & ~pred).sum()),
                          "false_positives": int(((truth == 0) & pred).sum()),
                          "average_precision": average_precision_score(truth, scores[name][1][mask]),
                          **classification_metrics(truth, pred)})
    pd.DataFrame(metrics).to_csv(OUTPUT / "validation_metrics.csv", index=False)
    pd.DataFrame(audit).to_csv(OUTPUT / "subgroup_audit.csv", index=False)
    print(f"Selected on training: {choice}", flush=True)


if __name__ == "__main__":
    main()
