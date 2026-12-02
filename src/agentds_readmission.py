"""Compare three models on the synthetic AgentDS diabetes readmission cohort."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupShuffleSplit

from src.comparison import make_models, prepare_tabpfn
from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.week12 import choose_threshold


SOURCE = "https://huggingface.co/datasets/lainmn/AgentDS-Healthcare"
REVISION = "6572edf244c4836040449d571c36d910b283702c"


def read_csv(filename):
    with urlopen(f"{SOURCE}/resolve/{REVISION}/Healthcare/{filename}", timeout=30) as response:
        payload = response.read()
    return pd.read_csv(BytesIO(payload)), sha256(payload).hexdigest()


def run(output):
    admissions, admissions_hash = read_csv("admissions_train.csv")
    patients, patient_hash = read_csv("patients.csv")
    cohort = admissions.loc[admissions.primary_dx.eq("DiabetesComp")].merge(
        patients, on="patient_id", validate="many_to_one"
    )
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train, remaining = next(splitter.split(cohort, groups=cohort.patient_id))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val, test = next(splitter.split(cohort.iloc[remaining], groups=cohort.patient_id.iloc[remaining]))
    splits = {"train": train, "validation": remaining[val], "test": remaining[test]}
    val, test = splits["validation"], splits["test"]
    patient_groups = [set(cohort.patient_id.iloc[rows]) for rows in splits.values()]
    if sum(map(len, patient_groups)) != len(set.union(*patient_groups)):
        raise ValueError("Patient overlap between partitions.")

    y = cohort.readmit_30d.to_numpy()
    features = cohort.drop(columns=["admission_id", "patient_id", "readmit_30d"])
    for column in features.select_dtypes(include=["object", "string"]):
        features[column] = pd.Categorical(features[column], categories=features[column].iloc[train].unique())
    encoded = pd.get_dummies(features, dtype="float32").to_numpy(dtype="float32")
    x_ros, y_ros, selected, _ = prepare_tabpfn(encoded[train], y[train], train_limit=500)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model_catalog = make_models(device="cpu", tabpfn_estimators=1)
    # Retain the default native-category LightGBM from the feasibility check.
    lightgbm = LGBMClassifier(n_jobs=2, verbosity=-1, random_state=42)
    data = {
        "NGBoost": (model_catalog["NGBoost"], encoded[train], y[train], encoded[val], encoded[test]),
        "LightGBM": (lightgbm, features.iloc[train], y[train], features.iloc[val], features.iloc[test]),
        "TabPFN": (model_catalog["TabPFN"], x_ros, y_ros, encoded[val], encoded[test]),
    }
    rows = []
    for name, (model, x_train, y_train, x_val, x_test) in data.items():
        print(f"{name}: fit {len(y_train)} rows", flush=True)
        model.fit(x_train, y_train)
        threshold, _ = choose_threshold(y[val], positive_probability(model, x_val))
        scores = binary_metrics(y[test], positive_probability(model, x_test), threshold)
        rows.append({"model": name, "training_rows": len(y_train), "threshold": threshold, **scores})
        print(f"{name}: F1={scores['f1']:.4f}, ROC-AUC={scores['roc_auc']:.4f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output / "test_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "source": SOURCE,
        "revision": REVISION,
        "file_sha256": {"admissions_train.csv": admissions_hash, "patients.csv": patient_hash},
        "synthetic": True,
        "source_labeled_admissions": len(admissions),
        "cohort": "Primary diagnosis DiabetesComp",
        "target": "readmit_30d as published; exact elapsed days unavailable in the feature table",
        "splits": {name: {"rows": len(rows), "patients": len(groups), "positive": int(y[rows].sum())}
                   for (name, rows), groups in zip(splits.items(), patient_groups, strict=True)},
        "split_seed": 42,
        "threshold_selection": "Maximum F1 in validation",
        "tabpfn": {"version": "v2", "estimators": 1, "device": "cpu",
                   "rows_before_ros": len(selected), "rows_after_ros": len(y_ros)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/agentds-readmission")
    run(parser.parse_args().output)
