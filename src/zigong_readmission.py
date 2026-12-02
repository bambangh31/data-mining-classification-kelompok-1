"""Run a local diabetes-subgroup pilot on an authorized Zigong v1.3 ZIP."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder

from src.comparison import make_models, prepare_tabpfn
from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.week12 import choose_threshold


SOURCE = "https://physionet.org/content/heart-failure-zigong/1.3/"
PATIENT = "inpatient.number"
READMISSION_TIME = "re.admission.time..days.from.admission."
DEATH_TIME = "time.of.death..days.from.admission."
READMISSION_FLAGS = ["re.admission.within.28.days", "re.admission.within.3.months",
                     "re.admission.within.6.months"]
CATEGORICAL = ["gender", "ageCat", "admission.ward", "admission.way", "DestinationDischarge"]
NUMERIC = ["visit.times", "dischargeDay", "body.temperature", "pulse", "respiration",
           "systolic.blood.pressure", "diastolic.blood.pressure", "BMI", "CCI.score",
           "Chronic.obstructive.pulmonary.disease", "moderate.to.severe.chronic.kidney.disease",
           "LVEF", "creatinine.enzymatic.method", "glucose.blood.gas", "hemoglobin",
           "brain.natriuretic.peptide"]
SEED = 42


def read_archive(path):
    with ZipFile(path) as archive:
        files = {Path(entry.filename).name: entry for entry in archive.infolist() if not entry.is_dir()}
        for entry in archive.read(files["SHA256SUMS.txt"]).decode("utf-8").splitlines():
            digest, name = entry.split(maxsplit=1)
            data = archive.read(files[Path(name.lstrip("*")).name])
            if sha256(data).hexdigest() != digest:
                raise ValueError("Checksum arsip Zigong tidak cocok.")
        return pd.read_csv(BytesIO(archive.read(files["dat.csv"])))


def select_cohort(frame):
    if frame[PATIENT].isna().any() or frame[PATIENT].duplicated().any():
        raise ValueError("Rilis ini diharapkan memiliki tepat satu baris per pengenal pasien.")
    diabetes = frame.diabetes.eq(1)
    alive = frame["outcome.during.hospitalization"].isin(["Alive", "DischargeAgainstOrder"])
    cohort = frame.loc[diabetes & alive & frame.DestinationDischarge.ne("Died")].copy()
    days = pd.to_numeric(cohort[READMISSION_TIME], errors="coerce") - cohort.dischargeDay
    death_days = pd.to_numeric(cohort[DEATH_TIME], errors="coerce") - cohort.dischargeDay
    at_28, at_90, at_180 = (cohort[name] for name in READMISSION_FLAGS)
    ordered_flags = (cohort[READMISSION_FLAGS].isin([0, 1]).all(axis=1)
                     & at_28.le(at_90) & at_90.le(at_180))
    conflicting_28 = days.gt(0) & days.le(28) & at_28.eq(0)
    positive = days.ge(1) & days.lt(30) & at_180.eq(1) & ~conflicting_28
    negative = at_28.eq(0) & (days.ge(30) | (cohort[READMISSION_TIME].isna() & at_180.eq(0)))
    early_death = cohort["death.within.28.days"].eq(1) | death_days.between(0, 29)
    before_death = death_days.notna() & days.lt(death_days)
    included = ordered_flags & ((positive & (~early_death | before_death)) | (negative & ~early_death))
    # A recorded death before the recorded readmission contradicts the event timing.
    included &= ~(days.notna() & death_days.notna() & days.ge(death_days))
    selected = cohort.loc[included].copy()
    selected["target"] = positive.loc[included].astype(int)
    return selected, {
        "source": SOURCE, "raw_rows": len(frame), "diabetes_rows": int(diabetes.sum()),
        "diabetes_discharged_alive": len(cohort), "nonpositive_readmission_intervals": int(days.le(0).sum()),
        "early_intervals_disagreeing_with_28_day_flag": int(conflicting_28.sum()),
        "inconsistent_follow_up_flags": int((~ordered_flags).sum()),
        "cohort_rows": len(selected), "positive_rows": int(selected.target.sum()),
        "negative_rows": int(selected.target.eq(0).sum()), "seed": SEED,
        "label": "confirmed observed readmission 1-29 days after discharge among patients with heart failure and diabetes",
        "validation": "five patient-grouped outer folds, with an inner threshold-selection fold",
    }


def run(source, output):
    frame, audit = select_cohort(read_archive(source))
    features = frame[NUMERIC + CATEGORICAL].copy()
    features[NUMERIC] = features[NUMERIC].apply(pd.to_numeric, errors="coerce")
    y, groups = frame.target.to_numpy(), frame[PATIENT].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    rows = []
    for fold, (outer_train, evaluate) in enumerate(splitter.split(features, y, groups), 1):
        fit, tune = next(inner.split(features.iloc[outer_train], y[outer_train], groups[outer_train]))
        train, tune = outer_train[fit], outer_train[tune]
        parts = (train, tune, evaluate)
        group_sets = [set(groups[idx]) for idx in parts]
        if (any(a & b for i, a in enumerate(group_sets) for b in group_sets[i+1:])
                or any(np.unique(y[idx]).size != 2 for idx in parts)):
            raise ValueError("Lipatan harus berisi dua kelas tanpa pengenal pasien yang tumpang tindih.")
        preprocessor = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ])
        x_train = preprocessor.fit_transform(features.iloc[train])
        x_tune = preprocessor.transform(features.iloc[tune])
        x_evaluate = preprocessor.transform(features.iloc[evaluate])
        for name, model in make_models(seed=SEED, device="cpu", tabpfn_estimators=1).items():
            fit_x, fit_y = x_train, y[train]
            if name == "TabPFN":
                fit_x, fit_y, _, _ = prepare_tabpfn(fit_x, fit_y, seed=SEED)
            model.fit(fit_x, fit_y)
            p_tune = model.predict_proba(x_tune)[:, 1]
            threshold = .5 if name == "Dummy_prior" else choose_threshold(y[tune], p_tune)[0]
            predicted = model.predict_proba(x_evaluate)[:, 1]
            rows.append({"model": name, "fold": fold, "threshold": threshold,
                         "training_rows": len(fit_y), "evaluation_rows": len(evaluate),
                         **binary_metrics(y[evaluate], predicted, threshold)})
        print(f"Lipatan {fold}/5 selesai.", flush=True)

    fold_metrics = pd.DataFrame(rows)
    pooled = fold_metrics.groupby("model", sort=False)[["tp", "tn", "fp", "fn"]].sum()
    tp, fp, fn = (pooled[column] for column in ("tp", "fp", "fn"))
    pooled["precision"] = tp.div(tp + fp).fillna(0)
    pooled["recall"] = tp.div(tp + fn)
    pooled["f1"] = 2 * tp.div(2 * tp + fp + fn)
    pooled["mean_fold_roc_auc"] = fold_metrics.groupby("model").roc_auc.mean()
    output.mkdir(parents=True, exist_ok=True)
    audit.update({"features": NUMERIC + CATEGORICAL, "tabpfn_estimators": 1,
                  "tabpfn_resampling": "train only; RandomOverSampler"})
    write_json(output / "cohort.json", audit)
    fold_metrics.to_csv(output / "fold_metrics.csv", index=False)
    pooled.to_csv(output / "oof_metrics.csv")
    return audit, pooled


def main():
    import torch

    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/zigong-readmission-pilot")
    args = parser.parse_args()
    audit, scores = run(args.source, args.output)
    print({key: audit[key] for key in ("cohort_rows", "positive_rows", "negative_rows")})
    print(scores.to_string())


if __name__ == "__main__":
    main()
