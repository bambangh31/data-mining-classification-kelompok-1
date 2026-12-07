"""Audit missed early readmissions using archived development predictions."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_round5_blend import DATA_DIR, RESULTS, SEED, SINGLE, load_dev

SOURCE = RESULTS / "round4"
OUTPUT = RESULTS / "round7"
NEAR_MARGIN = 0.02


def load_data():
    ids, y = load_dev()
    archive_path = SOURCE / "oof_predictions.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        if not np.array_equal(archive["y_dev"], y):
            raise ValueError("Development labels do not match the OOF archive")
        score = archive[SINGLE]
    if score.shape != y.shape or not np.isfinite(score).all() or not ((0 <= score) & (score <= 1)).all():
        raise ValueError("Invalid OOF scores")
    groups = ids.patient_nbr.to_numpy()
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(ids, y, groups)
    for fold, (fit, held) in enumerate(folds, 1):
        if np.intersect1d(groups[fit], groups[held]).size:
            raise ValueError("Overlap between fitting and scoring patients")
        with np.load(SOURCE / f"fold_{fold}_preds.npz", allow_pickle=False) as checkpoint:
            if not np.array_equal(checkpoint[SINGLE], score[held]):
                raise ValueError(f"OOF checkpoint mismatch in fold {fold}")

    # Select development encounters before using clinical features or labels.
    raw = pd.read_csv(DATA_DIR / "cleaned.csv", usecols=[
        "encounter_id", "patient_nbr", "readmitted", "number_inpatient",
        "number_emergency", "discharge_disposition_id",
    ]).set_index("encounter_id", verify_integrity=True)
    clinical = raw.loc[ids.encounter_id].reset_index(drop=True)
    if not np.array_equal(clinical.patient_nbr, groups) or not np.array_equal(clinical.readmitted == "<30", y):
        raise ValueError("Clinical rows do not align with development IDs and labels")
    config = json.loads((SOURCE / "cv_results.json").read_text(encoding="utf-8"))
    threshold = config["locked_max_f1_thresholds"][SINGLE]
    return clinical, y, score, threshold, hashlib.sha256(archive_path.read_bytes()).hexdigest()


def count_groups(frame, dimension, group, total_misses):
    grouped = frame.groupby(group.fillna("missing"), sort=False).agg(
        encounters=("positive", "size"), patients=("patient_nbr", "nunique"),
        positives=("positive", "sum"), tp=("tp", "sum"), fp=("fp", "sum"),
        fn=("fn", "sum"), near_fn=("near_fn", "sum"),
    ).rename_axis("group").reset_index()
    grouped.insert(0, "dimension", dimension)
    grouped["recall"] = grouped.tp / grouped.positives
    grouped["share_of_all_misses"] = grouped.fn / total_misses
    grouped["share_of_group_misses_near_threshold"] = grouped.near_fn / grouped.fn
    return grouped


def main():
    clinical, y, score, threshold, source_hash = load_data()
    positive = y == 1
    predicted = score >= threshold
    fn = positive & ~predicted
    near = (score >= threshold - NEAR_MARGIN) & ~predicted
    frame = clinical.assign(positive=positive, tp=positive & predicted, fp=~positive & predicted,
                            fn=fn, near_fn=fn & near)
    inpatient = clinical.number_inpatient.clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
    emergency = clinical.number_emergency.clip(upper=2).map({0: "0", 1: "1", 2: "2+"})
    discharge = clinical.discharge_disposition_id.map({
        1: "Home", 6: "Home health", 3: "SNF", 22: "Rehabilitation", 5: "Inpatient facility",
    }).fillna("Other or missing")
    combined = inpatient.fillna("missing") + " / " + discharge
    dimensions = {"prior_inpatient": inpatient, "prior_emergency": emergency,
                  "discharge": discharge, "prior_inpatient_and_discharge": combined}
    subgroup = pd.concat(
        [count_groups(frame, name, groups, int(fn.sum())) for name, groups in dimensions.items()],
        ignore_index=True,
    )
    for _, rows in subgroup.groupby("dimension"):
        if rows.encounters.sum() != len(y) or rows.fn.sum() != fn.sum() or rows.near_fn.sum() != (fn & near).sum():
            raise ValueError("Subgroups do not account for all development encounters")

    baseline = binary_metrics(y, score, threshold)
    rows = []
    for offset in (0.0, 0.01, 0.02, 0.04, 0.06):
        cutoff = threshold - offset
        metrics = binary_metrics(y, score, cutoff)
        extra_tp = metrics["tp"] - baseline["tp"]
        extra_fp = metrics["fp"] - baseline["fp"]
        rows.append({"threshold": cutoff, "reduction": offset, "extra_tp": extra_tp, "extra_fp": extra_fp,
                     "incremental_precision": extra_tp / (extra_tp + extra_fp) if offset else None,
                     "delta_f1": metrics["f1"] - baseline["f1"], **metrics})
    precision, recall, cutoffs = precision_recall_curve(y, score)
    combined_pr = precision[:-1] + recall[:-1]
    exact_f1 = np.divide(2 * precision[:-1] * recall[:-1], combined_pr,
                         out=np.zeros_like(cutoffs), where=combined_pr > 0)
    best = np.argmax(exact_f1)
    optimum = binary_metrics(y, score, float(cutoffs[best]))
    if rows[2]["extra_tp"] != (fn & near).sum() or not np.isclose(optimum["f1"], exact_f1[best]):
        raise ValueError("Threshold diagnostics do not reproduce the expected counts and F1")

    # Explore the largest missed subgroup while holding predictions elsewhere fixed.
    focus_name = subgroup.loc[subgroup.dimension == "prior_inpatient_and_discharge"].nlargest(1, "fn").iloc[0].group
    focus = combined.to_numpy() == focus_name
    order = np.argsort(-score[focus], kind="stable")
    focus_scores = score[focus][order]
    ends = np.flatnonzero(np.r_[focus_scores[1:] != focus_scores[:-1], True])
    outside_tp = (positive & predicted & ~focus).sum()
    outside_alerts = (predicted & ~focus).sum()
    focus_f1 = 2 * (outside_tp + np.cumsum(y[focus][order])[ends]) / (positive.sum() + outside_alerts + ends + 1)
    focus_best = np.argmax(focus_f1)
    focus_gain = max(0.0, float(focus_f1[focus_best] - baseline["f1"]))
    focus_threshold = float(focus_scores[ends[focus_best]]) if focus_gain else threshold

    OUTPUT.mkdir(parents=True, exist_ok=True)
    subgroup.to_csv(OUTPUT / "subgroup_errors.csv", index=False)
    pd.DataFrame(rows).to_csv(OUTPUT / "threshold_diagnostic.csv", index=False)
    write_json(OUTPUT / "audit.json", {
        "model": SINGLE, "target": "readmitted <30 days",
        "source": "Round 4 archived five-fold patient-grouped development predictions",
        "source_sha256": source_hash, "test_evaluated": False,
        "encounters": len(y), "patients": int(frame.patient_nbr.nunique()), "positives": int(positive.sum()),
        "baseline_threshold": threshold, "baseline_metrics": baseline,
        "near_margin_probability_points": NEAR_MARGIN,
        "near_misses": int((fn & near).sum()), "far_misses": int((fn & ~near).sum()),
        "median_missed_score": float(np.median(score[fn])),
        "same_oof_best_single_threshold": float(cutoffs[best]),
        "same_oof_best_single_threshold_f1": optimum["f1"],
        "same_oof_max_f1_gain": optimum["f1"] - baseline["f1"],
        "same_oof_largest_missed_intersection": {
            "group": focus_name, "threshold": focus_threshold, "max_pooled_f1_gain": focus_gain,
        },
        "limitation": "Threshold and subgroup results describe the archived OOF scores. "
                      "The maximum F1 uses the same development labels to select and describe its threshold.",
    })
    print(subgroup.sort_values("fn", ascending=False).head(8).to_string(index=False))
    print(pd.DataFrame(rows)[["threshold", "extra_tp", "extra_fp", "recall", "f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
