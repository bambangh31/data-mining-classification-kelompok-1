"""Evaluate AHRQ CCS clinical diagnosis groups on the existing UCI patient split."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.sparse import hstack
from sklearn.preprocessing import MultiLabelBinarizer

from src.discharge_features import DIAGNOSES
from src.preprocess import IDS, NUMERIC, ROOT, TARGET, build_transformer, make_target, write_json
from src.readmission_class_weights import metrics
from src.uci_lightgbm_search import PARAMETERS
from src.week12 import sha


MAP_URL = "https://hcup-us.ahrq.gov/toolssoftware/ccs/%24DXREF%202008_Archive.csv"
CODE = re.compile(r"([EV]?)([0-9]+)(?:\.([0-9]+))?")


def read_mapping(path: Path):
    exact, stems = {}, defaultdict(set)
    with path.open(encoding="latin1", newline="") as handle:
        next(handle)
        rows = csv.reader(handle, quotechar="'")
        if next(rows)[:2] != ["ICD-9-CM CODE", "CCS CATEGORY"]:
            raise ValueError("Unexpected AHRQ archival diagnosis mapping header.")
        for row in rows:
            if len(row) < 2:
                continue
            code, category = (value.strip() for value in row[:2])
            if code and category.isdecimal():
                if exact.setdefault(code, category) != category:
                    raise ValueError(f"Conflicting AHRQ category for {code}.")
                width = 4 if code.startswith("E") else 3
                stems[code[:width]].add(category)
    if not exact:
        raise ValueError("AHRQ diagnosis mapping is empty.")
    return exact, {code: next(iter(groups)) for code, groups in stems.items() if len(groups) == 1}


def diagnosis_group(value, exact, stems):
    if pd.isna(value):
        return None
    match = CODE.fullmatch(value.strip().upper())
    if match is None:
        return None
    prefix, number, decimal = match.groups()
    stem = prefix + number.zfill(2 if prefix == "V" else 3)
    if decimal is None:
        return stems.get(stem) or exact.get(stem)
    return exact.get(stem + decimal)


def run(path: Path, data: Path, output: Path):
    exact, stems = read_mapping(path)
    source = data / "cleaned.csv"
    columns = pd.read_csv(source, nrows=0).columns
    frame = pd.read_csv(source, dtype={name: str for name in columns if name not in NUMERIC})
    frame = frame.set_index(IDS[0], verify_integrity=True)
    inputs, labels, patients, diagnosis_sets, match_counts = {}, {}, {}, {}, {}
    ccs_columns = [f"{column}_ccs" for column in DIAGNOSES]
    for split in ("train", "validation"):
        ids = pd.read_csv(data / f"ids_{split}.csv", dtype=str)
        part = frame.loc[ids.encounter_id].reset_index(drop=True)
        labels[split] = pd.read_csv(data / f"y_{split}.csv")["target"].to_numpy()
        if (ids.encounter_id.duplicated().any() or not part.patient_nbr.equals(ids.patient_nbr)
                or not np.array_equal(make_target(part, "binary"), labels[split])):
            raise ValueError(f"Misaligned feature rows in {split}.")
        patients[split] = set(ids.patient_nbr)
        inputs[split] = part.drop(columns=["patient_nbr", TARGET])
        mapped = part[DIAGNOSES].apply(lambda codes: codes.map(lambda value: diagnosis_group(value, exact, stems)))
        match_counts[split] = {"mapped_diagnoses": int(mapped.notna().sum().sum()),
                               "nonmissing_diagnoses": int(part[DIAGNOSES].notna().sum().sum()),
                               "rows_with_mapped_diagnosis": int(mapped.notna().any(axis=1).sum())}
        diagnosis_sets[split] = [tuple(value for value in row if value is not None)
                                 for row in mapped.itertuples(index=False, name=None)]
        inputs[split][ccs_columns] = mapped.set_axis(ccs_columns, axis=1)
    if patients["train"] & patients["validation"]:
        raise ValueError("Patient overlap between train and validation.")
    train, validation = inputs.values()
    yt, yv = labels.values()
    presence = MultiLabelBinarizer(sparse_output=True).fit(diagnosis_sets["train"])
    presence_train = presence.transform(diagnosis_sets["train"])
    observed = set(presence.classes_)
    presence_validation = presence.transform([
        [group for group in codes if group in observed] for codes in diagnosis_sets["validation"]
    ])
    variants = {
        "reference_original_codes": (ccs_columns, False),
        "original_plus_ccs": ([], True),
        "ccs_replaces_original_codes": (DIAGNOSES, True),
    }
    results = []
    for name, (dropped, add_presence) in variants.items():
        train_features = train.drop(columns=dropped)
        transform, _ = build_transformer(train_features)
        xt = transform.fit_transform(train_features)
        xv = transform.transform(validation.drop(columns=dropped))
        if add_presence:
            xt = hstack((xt, presence_train), format="csr")
            xv = hstack((xv, presence_validation), format="csr")
        model = LGBMClassifier(**PARAMETERS).fit(xt, yt)
        row = metrics("LightGBM", name, yv, model.booster_.predict(xv))
        results.append({**row, "features": xt.shape[1]})
        print(f"{name}: F1={row['f1']:.4f}, ROC-AUC={row['roc_auc']:.4f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(output / "validation_metrics.csv", index=False)
    write_json(output / "experiment.json", {
        "mapping_url": MAP_URL, "mapping_sha256": sha(path), "source_sha256": sha(source),
        "train_rows": len(yt), "validation_rows": len(yv), "patient_overlap": 0,
        "match_counts": match_counts, "test_evaluated": False,
        "threshold": "Descriptive maximum F1 on validation for each configuration.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-hcup-diagnoses")
    args = parser.parse_args()
    run(args.mapping, args.data, args.output)
