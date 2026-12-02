"""Audit and pilot <30-day readmission using the public HDHI admissions CSV."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from src.comparison import make_models, prepare_tabpfn
from src.mining import binary_metrics
from src.preprocess import ROOT, write_json
from src.week12 import choose_threshold


SOURCE = "https://www.kaggle.com/datasets/ashishsahani/hospital-admissions-data"
DOWNLOAD = "https://www.kaggle.com/api/v1/datasets/download/ashishsahani/hospital-admissions-data"
FILENAME = "HDHI Admission data.csv"
PATIENT = "MRD No."
SEED = 42
START, END = pd.Timestamp("2017-04-01"), pd.Timestamp("2019-03-31")
DATE_FORMATS = ("%m/%d/%Y", "%d/%m/%Y")
CATEGORICAL = ["GENDER", "RURAL", "TYPE OF ADMISSION-EMERGENCY/OPD", "OUTCOME"]


def add_visit_history(history):
    """Use only admissions that ended before the current admission."""
    grouped = history.groupby(PATIENT, sort=False)
    history["prior_total_stay_days"] = (
        grouped["DURATION OF STAY"].cumsum() - history["DURATION OF STAY"]
    )
    last = grouped[[
        "DURATION OF STAY", "duration of intensive unit stay", "HB", "CREATININE",
    ]].shift()
    history[["prior_last_stay_days", "prior_last_icu_days", "prior_last_hb", "prior_last_creatinine"]] = last
    emergency = history["TYPE OF ADMISSION-EMERGENCY/OPD"].eq("E").astype(int)
    early_return = history["days_since_prior_discharge"].between(1, 29).astype(int)
    for name, flag in (("prior_emergency_admissions", emergency), ("prior_early_returns", early_return)):
        history[name] = flag.groupby(history[PATIENT], sort=False).cumsum() - flag
    for days in (30, 90, 365):
        counts = pd.Series(0, index=history.index, dtype=int)
        for _, visits in grouped:
            discharge = visits.discharge.to_numpy(dtype="datetime64[ns]")
            cutoff = visits.admit.to_numpy(dtype="datetime64[ns]") - np.timedelta64(days, "D")
            counts.loc[visits.index] = np.arange(len(visits)) - discharge.searchsorted(cutoff)
        history[f"prior_discharges_last_{days}d"] = counts
    return history


def cohort(data, *, richer_history=False):
    frame = pd.read_csv(BytesIO(data), dtype={PATIENT: "string"})
    if frame[PATIENT].isna().any():
        raise ValueError("CSV berisi nomor MRD yang kosong.")
    original_rows = len(frame)
    frame = frame.drop_duplicates(subset=frame.columns.drop("SNO")).copy()
    month = pd.to_datetime(frame["month year"], format="%b-%y", errors="coerce").dt.to_period("M")
    admissions, discharges = [], []
    for fmt in DATE_FORMATS:
        date = pd.to_datetime(frame["D.O.A"], format=fmt, errors="coerce")
        admissions.append(date.where(date.dt.to_period("M").eq(month) & date.between(START, END)))
        discharges.append(pd.to_datetime(frame["D.O.D"], format=fmt, errors="coerce"))
    conflict = admissions[0].notna() & admissions[1].notna() & admissions[0].ne(admissions[1])
    frame["admit"] = admissions[0].combine_first(admissions[1]).mask(conflict)
    # The file's stay duration includes both calendar dates for the great majority of rows.
    inclusive_days = frame["DURATION OF STAY"] - 1
    discharge = [date.where((date - frame.admit).dt.days.eq(inclusive_days)) for date in discharges]
    frame["discharge"] = discharge[0].combine_first(discharge[1])

    patients = frame.groupby(PATIENT)
    ages = patients.AGE.agg(["min", "max"])
    conflicting_ids = set(patients.GENDER.nunique().loc[lambda s: s > 1].index)
    conflicting_ids.update(ages.index[ages["max"] - ages["min"] > 3])
    invalid_dates = frame.admit.isna() | frame.discharge.isna()
    invalid_date_ids = set(frame.loc[invalid_dates, PATIENT])
    compatible = frame.loc[~frame[PATIENT].isin(conflicting_ids | invalid_date_ids)].copy()
    compatible = compatible.sort_values([PATIENT, "admit", "discharge"])
    grouped = compatible.groupby(PATIENT)
    previous_discharge = grouped.discharge.shift()
    previous_outcome = grouped.OUTCOME.shift()
    overlaps = compatible.admit.le(previous_discharge)
    after_death = previous_outcome.eq("EXPIRY")
    overlap_ids = set(compatible.loc[overlaps | after_death, PATIENT])
    history = compatible.loc[~compatible[PATIENT].isin(overlap_ids)].copy()

    grouped = history.groupby(PATIENT)
    history["prior_admissions_observed"] = grouped.cumcount()
    history["days_since_prior_discharge"] = (history.admit - grouped.discharge.shift()).dt.days
    if richer_history:
        history = add_visit_history(history)
    days_to_next = (grouped.admit.shift(-1) - history.discharge).dt.days
    history["target"] = days_to_next.between(1, 29).astype(int)
    eligible = history.DM.eq(1) & history.OUTCOME.isin(["DISCHARGE", "DAMA"])
    observable = history.discharge.le(END - pd.Timedelta(days=30))
    selected = history.loc[eligible & observable].copy()
    settings = {
        "source": SOURCE, "source_csv_sha256": sha256(data).hexdigest(),
        "raw_rows": original_rows, "deduplicated_rows": len(frame),
        "raw_diabetes_after_deduplication": int(frame.DM.eq(1).sum()),
        "mrd_demographic_conflict_count": len(conflicting_ids),
        "mrd_invalid_date_count": len(invalid_date_ids),
        "mrd_overlap_or_after_death_count": len(overlap_ids),
        "start": str(START.date()), "end": str(END.date()),
        "label": "1 to 29 calendar days from discharge to next observed admission in the cardiac unit",
        "patient_key_status": "provisional: MRD No. can repeat but ownership is not independently verified",
        "cohort_discharges": len(selected), "cohort_mrd_groups": int(selected[PATIENT].nunique()),
        "positive_discharges": int(selected.target.sum()),
    }
    if richer_history:
        settings["enhanced_history"] = {
            "available_prior_visit": int(selected.prior_admissions_observed.gt(0).sum()),
            "positive_with_prior_visit": int(selected.loc[selected.prior_admissions_observed.gt(0), "target"].sum()),
            "cutoff": "Only earlier admissions discharged before the index admission.",
        }
    return selected, settings


def make_model(name, columns):
    categorical = [column for column in CATEGORICAL if column in columns]
    numeric = [column for column in columns if column not in categorical]
    engineering = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])
    if name == "LightGBM":
        model = LGBMClassifier(n_estimators=300, learning_rate=.03, num_leaves=15,
                               min_child_samples=30, reg_lambda=1, n_jobs=2,
                               verbosity=-1, random_state=SEED)
    elif name == "NGBoost":
        model = NGBClassifier(Dist=Bernoulli, n_estimators=150, learning_rate=.03,
                              Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=SEED),
                              minibatch_frac=.75, random_state=SEED, verbose=False)
    elif name == "TabPFN v2 + ROS":
        model = make_models(seed=SEED, device="cpu", tabpfn_estimators=1)["TabPFN"]
    else:
        model = DummyClassifier(strategy="prior")
    return engineering, model


def run(source, output, *, richer_history=False, observed_history_only=False):
    if source:
        data = source.read_bytes()
    else:
        with urlopen(DOWNLOAD, timeout=20) as response, ZipFile(BytesIO(response.read())) as archive:
            data = archive.read(FILENAME)
    frame, settings = cohort(data, richer_history=richer_history)
    if observed_history_only:
        frame = frame.loc[frame.prior_admissions_observed.gt(0)]
    settings.update({"seed": SEED, "outer_folds": 5, "inner_folds": 4,
                     "tabpfn_train_limit_before_ros": 500, "tabpfn_estimators": 1,
                     "richer_history": richer_history,
                     "observed_history_only": observed_history_only,
                     "analysis_discharges": len(frame),
                     "analysis_mrd_groups": int(frame[PATIENT].nunique()),
                     "analysis_positive_discharges": int(frame.target.sum())})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "cohort.json", settings)

    excluded = ["SNO", PATIENT, "D.O.A", "D.O.D", "month year", "admit", "discharge", "target", "DM"]
    x = frame.drop(columns=excluded).reset_index(drop=True)
    for column in x.columns.drop(CATEGORICAL):
        x[column] = pd.to_numeric(x[column], errors="coerce")
    y = frame.target.to_numpy()
    groups = frame[PATIENT].to_numpy()
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED)
    folds = []
    for outer_train, test in outer.split(x, y, groups):
        fit, tune = next(inner.split(x.iloc[outer_train], y[outer_train], groups[outer_train]))
        train, tune = outer_train[fit], outer_train[tune]
        group_sets = [set(groups[indices]) for indices in (train, tune, test)]
        if (any(a & b for i, a in enumerate(group_sets) for b in group_sets[i+1:])
                or any(np.unique(y[indices]).size != 2 for indices in (train, tune, test))):
            raise ValueError("Lipatan evaluasi harus bebas tumpang tindih dan berisi kedua kelas.")
        folds.append((train, tune, test))

    rows, fold_rows = [], []
    for name in ("Baseline prior", "NGBoost", "LightGBM", "TabPFN v2 + ROS"):
        probability, prediction = np.full(len(y), np.nan), np.full(len(y), -1)
        for fold, (train, tune, test) in enumerate(folds, 1):
            engineering, model = make_model(name, x.columns)
            features, target = engineering.fit_transform(x.iloc[train]), y[train]
            if name == "TabPFN v2 + ROS":
                features, target, _, _ = prepare_tabpfn(features, target, seed=SEED, train_limit=500)
            model.fit(features, target)
            p_tune = model.predict_proba(engineering.transform(x.iloc[tune]))[:, 1]
            threshold = .5 if name == "Baseline prior" else choose_threshold(y[tune], p_tune)[0]
            p = model.predict_proba(engineering.transform(x.iloc[test]))[:, 1]
            probability[test], prediction[test] = p, p >= threshold
            fold_rows.append({"model": name, "fold": fold, "threshold": threshold,
                              "training_rows": len(target), "test_rows": len(test),
                              **binary_metrics(y[test], p, threshold)})
            print(f"{name}: fold {fold}/{len(folds)}", flush=True)
        if np.isnan(probability).any() or (prediction == -1).any():
            raise ValueError("Sebagian baris belum memiliki prediksi out-of-fold.")
        # Pool thresholded decisions; score ranking is averaged within test folds.
        decisions = binary_metrics(y, prediction, .5)
        p, r, _ = precision_recall_curve(y, probability)
        rows.append({"model": name, **{key: decisions[key] for key in ("precision", "recall", "f1", "tp", "fp", "tn", "fn")},
                     "mean_fold_roc_auc": np.mean([row["roc_auc"] for row in fold_rows if row["model"] == name]),
                     "max_precision_at_recall_08_exploratory": float(p[r >= .8].max())})

    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "oof_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output / "fold_metrics.csv", index=False)
    return settings, metrics


def main():
    import torch

    torch.set_num_threads(2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local CSV from Kaggle; otherwise download the public ZIP.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--richer-history", action="store_true",
                        help="Add features from previous completed stays to the existing protocol.")
    parser.add_argument("--observed-history-only", action="store_true",
                        help="Restrict the analysis to discharges with a prior recorded stay.")
    args = parser.parse_args()
    dirname = "hdhi-readmission-pilot" + ("-richer-history" if args.richer_history else "")
    if args.observed_history_only:
        dirname += "-observed-history-only"
    settings, metrics = run(args.source, args.output or ROOT / "results" / dirname,
                            richer_history=args.richer_history,
                            observed_history_only=args.observed_history_only)
    print(settings)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
