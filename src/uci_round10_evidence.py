"""Audit clinical enrichment sources and quantify uncertainty in archived UCI scores."""

import hashlib
import json

import numpy as np
import pandas as pd

from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.uci_annual_utilization import BOOTSTRAP_REPLICATES
from src.uci_round5_blend import DATA_DIR, MAIN, SEED, SINGLE

OUTPUT = ROOT / "results" / "round10"
ROUND5 = ROOT / "results" / "round5"
SOURCES = {
    "uci": "https://doi.org/10.24432/C5230J",
    "original_paper": "https://pmc.ncbi.nlm.nih.gov/articles/PMC3996476/",
    "kaggle_diabetes_prediction": "https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset",
}


def lab_audit():
    data = pd.read_csv(ROOT / "data" / "raw" / "diabetic_data.csv", dtype=str, keep_default_na=False)
    labs = {}
    for column in ("A1Cresult", "max_glu_serum"):
        counts = data[column].value_counts()
        measured = int(len(data) - counts.get("None", 0))
        labs[column] = {"categories": counts.to_dict(), "measured_encounters": measured,
                        "measured_fraction": measured / len(data)}
    ipdd = pd.read_csv(ROOT / "data" / "external" / "ipdd_diabetes.csv", usecols=["HbA1c", "Cr"])
    kaggle = json.loads((ROOT / "results" / "kaggle-diabetes-prediction" / "protocol.json").read_text(encoding="utf-8"))
    synthetic = pd.read_csv(
        ROOT / "data" / "synthea100k" / "100k_synthea_covid19_csv" / "observations.csv", nrows=0,
    )
    return {
        "source_links": SOURCES,
        "uci_encounters": len(data), "uci_lab_categories": labs,
        "uci_creatinine_column_present": bool({"cr", "creatinine"} & set(data.columns.str.lower())),
        "local_ipdd": {
            "rows": len(ipdd), "numeric_result_counts": {
                column: int(pd.to_numeric(ipdd[column], errors="coerce").notna().sum()) for column in ipdd
            },
            "linkage_status": "No documented mapping between this file's IDs and UCI encounter IDs",
        },
        "kaggle_diabetes_prediction": {
            "rows": kaggle["original_rows"], "target": kaggle["target"],
            "patient_id_available": kaggle["patient_id_available"],
        },
        "synthea": {
            "observation_columns": synthetic.columns.tolist(),
            "linkage_status": "Synthetic observations belong to Synthea patients and encounters",
        },
        "verified_encounter_linkage_available": False,
        "decision": "No clinical-feature join or model refit",
    }


def cluster_intervals(y, predictions, patients):
    _, group = np.unique(patients, return_inverse=True)
    counts = np.column_stack([
        np.bincount(group, weights=values)
        for labels in predictions.values()
        for values in (labels & (y == 1), labels, y)
    ])
    rng = np.random.default_rng(SEED)
    samples = []
    for start in range(0, BOOTSTRAP_REPLICATES, 100):
        size = min(100, BOOTSTRAP_REPLICATES - start)
        indices = rng.integers(len(counts), size=(size, len(counts)))
        totals = counts[indices].sum(axis=1)
        samples.append(2 * totals[:, ::3] / (totals[:, 1::3] + totals[:, 2::3]))
    intervals = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0).T
    return dict(zip(predictions, intervals.tolist(), strict=True))


def evaluate_archive():
    protocol = json.loads((ROUND5 / "test_protocol.json").read_text(encoding="utf-8"))
    test_ids = pd.read_csv(DATA_DIR / "ids_test.csv", dtype=np.int64)
    y = pd.read_csv(DATA_DIR / "y_test.csv")["target"].to_numpy()
    splits = [pd.read_csv(DATA_DIR / f"ids_{split}.csv", dtype=np.int64) for split in ("train", "validation")]
    groups = [set(frame.patient_nbr) for frame in (*splits, test_ids)]
    if len(y) != len(test_ids) or any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Historical labels and IDs must align with patient-disjoint partitions")

    cleaned_bytes = (DATA_DIR / "cleaned.csv").read_bytes()
    cleaned = pd.read_csv(DATA_DIR / "cleaned.csv", usecols=["encounter_id", "patient_nbr", "readmitted"])
    aligned = cleaned.set_index("encounter_id", verify_integrity=True).loc[test_ids.encounter_id]
    if not np.array_equal(aligned.patient_nbr, test_ids.patient_nbr) or not np.array_equal(aligned.readmitted == "<30", y):
        raise ValueError("Historical outcomes do not match encounter IDs")
    digest = hashlib.sha256(cleaned_bytes)
    digest.update(test_ids.to_numpy().tobytes())
    digest.update(y.tobytes())
    digest.update(json.dumps(protocol, sort_keys=True).encode("utf-8"))
    signature = digest.hexdigest()
    previous = pd.read_csv(ROUND5 / "test_metrics.csv").set_index("model")
    metrics, predictions = {}, {}
    for model in (MAIN, SINGLE):
        with np.load(ROUND5 / f"test_scores_{model}.npz", allow_pickle=False) as archive:
            if archive["signature"].item() != signature:
                raise ValueError(f"Historical test inputs for {model} do not match the score archive")
            score = archive["score"]
        threshold = protocol["component_thresholds"][model]
        row = binary_metrics(y, score, threshold)
        if not all(np.isclose(row[key], previous.loc[model, key]) for key in ("f1", "tn", "fp", "fn", "tp")):
            raise ValueError(f"Historical confusion matrix could not be reproduced for {model}")
        metrics[model] = {"threshold": threshold, **row}
        predictions[model] = score >= threshold
    intervals = cluster_intervals(y, predictions, test_ids.patient_nbr.to_numpy())
    return {
        "encounters": len(y), "patients": len(groups[-1]), "positives": int(y.sum()),
        "patient_overlap_across_partitions": 0,
        "test_history": protocol["test_history"],
        "source": "Archived Round 5 refits scored with frozen development thresholds",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "interval_scope": "Patient sampling uncertainty conditional on archived predictions and thresholds",
        "models": {model: {**metrics[model], "f1_patient_bootstrap_ci95": intervals[model]}
                   for model in metrics},
        "new_training_or_model_selection": False,
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    audit = lab_audit()
    write_json(OUTPUT / "clinical_source_audit.json", audit)
    print(json.dumps(audit["uci_lab_categories"], indent=2), flush=True)
    evaluation = evaluate_archive()
    write_json(OUTPUT / "historical_test_evidence.json", evaluation)
    for model, result in evaluation["models"].items():
        print(f"{model}: F1 {result['f1']:.6f}, patient CI {result['f1_patient_bootstrap_ci95']}", flush=True)


if __name__ == "__main__":
    main()
