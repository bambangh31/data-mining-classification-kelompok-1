"""Evaluate additional discharge-time features on the four-model run's split."""

import argparse
import json
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import OneHotEncoder

from src.mining import binary_metrics
from src.preprocess import IDS, ROOT, TARGET, make_target, write_json
from src.week12 import choose_threshold, sha


DIAGNOSES = ["diag_1", "diag_2", "diag_3"]
VISITS = ["number_outpatient", "number_emergency", "number_inpatient"]
MEDICATIONS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone",
    "metformin-pioglitazone",
]


def visit_features(frame):
    visits = frame[VISITS]
    total = visits.sum(axis=1, min_count=len(VISITS))
    acute = visits.number_emergency + visits.number_inpatient
    return pd.DataFrame({
        "prior_total": total,
        "prior_acute": acute,
        "prior_acute_share": acute / total.clip(lower=1),
        "prior_types_used": visits.gt(0).sum(axis=1),
    })


def diagnosis_features(frame):
    groups = {}
    for column in DIAGNOSES:
        code = frame[column].str.split(".", n=1, regex=False).str[0].fillna("missing")
        number = pd.to_numeric(code, errors="coerce")
        band = (number // 100 * 100).astype("Int64").astype("string")
        prefix = code.str.extract(r"^([EV])", expand=False)
        groups[f"{column}_stem"] = code
        groups[f"{column}_band"] = band.fillna(prefix).fillna("missing")
    return pd.DataFrame(groups)


def medication_features(frame):
    drugs = frame[MEDICATIONS]
    days = frame.time_in_hospital
    return pd.DataFrame({
        "diabetes_meds_used": drugs.isin(["Steady", "Up", "Down"]).sum(axis=1),
        "diabetes_meds_up": drugs.eq("Up").sum(axis=1),
        "diabetes_meds_down": drugs.eq("Down").sum(axis=1),
        "medications_per_day": frame.num_medications / days,
        "lab_procedures_per_day": frame.num_lab_procedures / days,
    })


def run(data, reference, output):
    experiment = json.loads(reference.read_text(encoding="utf-8"))
    metadata = json.loads((data / "metadata.json").read_text(encoding="utf-8"))
    if experiment["preprocessing"] != metadata or metadata["target_mode"] != "binary":
        raise ValueError("Preprocessing berbeda dari eksperimen Colab biner.")
    params = experiment["experiments"]["LightGBM"]["parameters"]
    columns = IDS + [TARGET] + DIAGNOSES + VISITS + MEDICATIONS + [
        "time_in_hospital", "num_medications", "num_lab_procedures",
    ]
    frame = pd.read_csv(data / "cleaned.csv", usecols=columns,
                        dtype={name: str for name in IDS + DIAGNOSES})
    frame = frame.set_index("encounter_id", verify_integrity=True)
    matrices, targets, patients, additional = {}, {}, {}, {}
    encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=10, dtype=np.float32)
    for split in ("train", "validation"):
        ids = pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        subset = frame.loc[ids.encounter_id].reset_index(drop=True)
        x = sparse.load_npz(data / f"X_{split}.npz").astype(np.float32)
        y = pd.read_csv(data / f"y_{split}.csv").target.to_numpy()
        if (x.shape[0] != len(ids) or ids.encounter_id.duplicated().any()
                or not subset.patient_nbr.equals(ids.patient_nbr)
                or not np.array_equal(make_target(subset, "binary"), y)):
            raise ValueError(f"Baris fitur, pasien dan target {split} tidak selaras.")
        patients[split] = set(ids.patient_nbr)
        features = subset.drop(columns=["patient_nbr", TARGET])
        diagnosis = diagnosis_features(features)
        encoded = encoder.fit_transform(diagnosis) if split == "train" else encoder.transform(diagnosis)
        matrices[split], targets[split] = x, y
        additional[split] = {
            "prior_visits": sparse.csr_matrix(visit_features(features).to_numpy(dtype=np.float32)),
            "diagnoses": encoded,
            "medications_and_care": sparse.csr_matrix(medication_features(features).to_numpy(dtype=np.float32)),
        }
    if patients["train"] & patients["validation"]:
        raise ValueError("Pasien muncul pada train dan validation.")

    groups = tuple(additional["train"])
    variants = {"original": (), **{group: (group,) for group in groups}, "all": groups}
    rows = []
    y_val = targets["validation"]
    for name, included in variants.items():
        x_train, x_val = (
            sparse.hstack([matrices[split], *(additional[split][g] for g in included)], format="csr")
            for split in ("train", "validation")
        )
        model = lightgbm.LGBMClassifier(**params).fit(x_train, targets["train"])
        probability = model.booster_.predict(x_val)
        threshold, _ = choose_threshold(y_val, probability)
        precision, recall, _ = precision_recall_curve(y_val, probability)
        rows.append({"variant": name, "features": x_train.shape[1], "threshold": threshold,
                     **binary_metrics(y_val, probability, threshold),
                     "max_precision_at_recall_08": float(precision[recall >= .8].max())})
    output.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "reference_sha256": sha(reference), "raw_csv_sha256": metadata["raw_csv_sha256"],
        "evaluation_set": "validation", "test_evaluated": False,
        "threshold_selection": "maximum F1 on the same validation set",
        "rows": {split: len(y) for split, y in targets.items()},
        "positive_validation_rows": int(y_val.sum()), "model_parameters": params,
        "lightgbm_version": lightgbm.__version__, "feature_groups": variants,
    })
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/four-models-colab-subset/experiment.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/discharge-features")
    args = parser.parse_args()
    metrics = run(args.data, args.reference, args.output)
    print(metrics[["variant", "roc_auc", "average_precision", "f1", "max_precision_at_recall_08"]].to_string(index=False))


if __name__ == "__main__":
    main()
