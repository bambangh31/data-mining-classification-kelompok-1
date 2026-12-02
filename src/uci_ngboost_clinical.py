"""Compare direct clinical features with SVD inputs for NGBoost on UCI."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from src.comparison import make_models
from src.discharge_features import diagnosis_features, medication_features, visit_features
from src.mining import make_feature_adapter, positive_probability
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, make_target, write_json
from src.readmission_class_weights import metrics
from src.week12 import sha


SEED = 42


def clinical_features(frame):
    diagnoses = diagnosis_features(frame).filter(regex="_band$")
    features = pd.concat([
        frame[NUMERIC + ["age", "admission_type_id", "discharge_disposition_id",
                         "admission_source_id", "A1Cresult", "max_glu_serum", "insulin",
                         "change", "diabetesMed"]],
        visit_features(frame),
        medication_features(frame),
        diagnoses,
    ], axis=1)
    return features


def load_clinical_partitions(data: Path):
    cleaned = data / "cleaned.csv"
    columns = pd.read_csv(cleaned, nrows=0).columns
    frame = pd.read_csv(cleaned, dtype={name: str for name in columns if name not in NUMERIC})
    frame = frame.set_index(IDS[0], verify_integrity=True)
    raw_clinical, matrices, labels, patients = {}, {}, {}, {}
    for split in ("train", "validation"):
        ids = pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        part = frame.loc[ids.encounter_id].reset_index(drop=True)
        labels[split] = pd.read_csv(data / f"y_{split}.csv")["target"].to_numpy()
        patients[split] = set(ids.patient_nbr)
        matrices[split] = sparse.load_npz(data / f"X_{split}.npz").astype(np.float32)
        if (ids.encounter_id.duplicated().any() or not part.patient_nbr.equals(ids.patient_nbr)
                or not np.array_equal(make_target(part, "binary"), labels[split])
                or matrices[split].shape[0] != len(part)):
            raise ValueError(f"Misaligned feature rows in {split}.")
        raw_clinical[split] = clinical_features(part.drop(columns=["patient_nbr", TARGET]))
    if patients["train"] & patients["validation"]:
        raise ValueError("Patient overlap between train and validation.")
    return raw_clinical, matrices, labels


def fit_clinical_encoder(clinical_train):
    numeric = clinical_train.select_dtypes(include="number").columns.tolist()
    nominal = clinical_train.columns.difference(numeric).tolist()
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("nominal", OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), nominal),
    ]).fit(clinical_train)


def run(data: Path, output: Path):
    raw_clinical, matrices, labels = load_clinical_partitions(data)
    clinical_train, clinical_validation = raw_clinical.values()
    encoder = fit_clinical_encoder(clinical_train)
    ct, cv = (encoder.transform(x).astype(np.float32) for x in (clinical_train, clinical_validation))
    adapter = make_feature_adapter(matrices["train"], seed=SEED)
    st, sv = (adapter.transform(x).astype(np.float32) for x in matrices.values())
    yt, yv = labels.values()
    variants = {
        "reference_svd": (st, sv),
        "direct_clinical": (ct, cv),
        "svd_and_direct_clinical": (np.column_stack((st, ct)), np.column_stack((sv, cv))),
    }
    results = []
    for name, (train_x, validation_x) in variants.items():
        print(f"Training {name} with {train_x.shape[1]} features", flush=True)
        model = make_models(seed=SEED)["NGBoost"]
        model.fit(train_x, yt)
        score = positive_probability(model, validation_x)
        result = metrics("NGBoost", name, yv, score)
        results.append({**result, "feature_count": train_x.shape[1]})
        print(f"{name}: F1={result['f1']:.4f}, ROC-AUC={result['roc_auc']:.4f}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "source_sha256": sha(data / "cleaned.csv"), "train_rows": len(yt), "validation_rows": len(yv),
        "seed": SEED, "patient_overlap": 0, "test_evaluated": False,
        "direct_feature_columns": clinical_train.columns.tolist(),
        "threshold_selection": "Descriptive maximum F1 on validation for each configuration.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-ngboost-clinical")
    args = parser.parse_args()
    run(args.data, args.output)
