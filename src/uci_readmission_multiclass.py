"""Use three original outcomes for training, retaining early-readmission F1 as the endpoint."""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from src.mining import binary_metrics
from src.preprocess import TARGET, make_target, write_json
from src.uci_annual_utilization import paired_f1_interval
from src.uci_causal_history import build_causal_history_features
from src.uci_history_class_weights import OUTPUT as WEIGHT_OUTPUT
from src.uci_history_pruning import prepare_folds, save_metrics, threshold_policies
from src.uci_history_stepwise import cross_predict
from src.uci_push_performance import DATA_DIR, OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "readmission_multiclass"
MODEL = "LightGBM"
BASELINE = "biner"
CANDIDATE = "tiga_kelas"
POLICY = "f1_maks"


def main():
    spec = json.loads((WEIGHT_OUTPUT / f"{MODEL}_locked.json").read_text(encoding="utf-8"))
    columns = spec["columns"]
    chosen = spec["variants"][spec["selected_variant"]]
    originals = [c for c in columns if not c.startswith(("te_", "freq_", "hist_"))]
    parts = load_all_splits(("train", "validation"))
    frames = [
        pd.concat([part["df"][originals], build_causal_history_features(part["df"], part["ids"])],
                  axis=1, verify_integrity=True)
        for part in parts.values()
    ]
    tr, va = parts["train"], parts["validation"]
    y, y_val = tr["y"], va["y"]
    labels = pd.read_csv(DATA_DIR / "cleaned.csv", dtype=str, usecols=["encounter_id", TARGET])
    labels = labels.set_index("encounter_id", verify_integrity=True).loc[tr["ids"]["encounter_id"]]
    three = make_target(labels, "multiclass").to_numpy()
    if not np.array_equal(y, three == 2):
        raise ValueError("Original labels are misaligned with the binary early-readmission outcome")
    folds = prepare_folds(*frames, y, tr["groups"])
    variants = {BASELINE: (y, 1), CANDIDATE: (three, 2)}

    def fit(item):
        name, (target, positive) = item
        oof, val, _ = cross_predict(
            MODEL, folds, target, columns, name, fold_executor=fold_executor,
            positive_weight=chosen["positive_weight"], positive_class=positive,
        )
        cutoff = threshold_policies(y, oof)[POLICY]
        return name, (oof, val, cutoff)

    with ThreadPoolExecutor(max_workers=2) as fold_executor, ThreadPoolExecutor(max_workers=2) as trials:
        results = dict(trials.map(fit, variants.items()))
    if not np.isclose(results[BASELINE][2], chosen["thresholds"][POLICY], rtol=0, atol=1e-14):
        raise ValueError("The binary baseline does not reproduce the previously chosen threshold")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    thresholds = {name: trial[2] for name, trial in results.items()}
    write_json(OUTPUT / "protocol.json", {
        "model": MODEL, "training_weights_for_early_readmission": chosen["positive_weight"],
        "multiclass_labels": {"NO": 0, ">30": 1, "<30": 2}, "evaluation_positive": "<30",
        "threshold_fit": "binary <30 F1 on patient-grouped training OOF",
        "features": columns, "thresholds": thresholds, "test_evaluated": False,
    })
    activities = {BASELINE: "Latih dengan kelas biner <30",
                  CANDIDATE: "Latih dengan tiga label asli, evaluasi probabilitas kelas <30"}
    rows = [{
        "model": MODEL, "variant": name, "policy": POLICY, "activity": activities[name],
        "features": len(columns), "threshold": cutoff, "oof_f1": binary_metrics(y, oof, cutoff)["f1"],
        **binary_metrics(y_val, val, cutoff),
    } for name, (oof, val, cutoff) in results.items()]
    predictions = [val >= cutoff for _, val, cutoff in results.values()]
    low, high = paired_f1_interval(y_val, *predictions, va["groups"])
    rows[1].update(delta_f1_ci95_low=low, delta_f1_ci95_high=high)
    save_metrics(OUTPUT / "validation_metrics.csv", rows, baseline_name=BASELINE)

    subgroups = va["df"]["number_inpatient"].gt(0).to_numpy()
    audit = []
    for name, (_, val, cutoff) in results.items():
        for prior in (False, True):
            mask = subgroups == prior
            metrics = binary_metrics(y_val[mask], val[mask], cutoff)
            audit.append({"variant": name, "prior_inpatient": prior, "rows": int(mask.sum()),
                          **{key: metrics[key] for key in ("precision", "recall", "f1", "tn", "fp", "fn", "tp")}})
    pd.DataFrame(audit).to_csv(OUTPUT / "subgroup_error_audit.csv", index=False)
    print(f"Validation F1 binary {rows[0]['f1']:.4f}, multiclass {rows[1]['f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
