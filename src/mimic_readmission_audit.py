"""Count observed diabetes readmissions in a MIMIC-IV hospital extract."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocess import ROOT, write_json
from src.week12 import sha


def audit(hosp):
    admissions_path = hosp / "admissions.csv.gz"
    diagnoses_path = hosp / "diagnoses_icd.csv.gz"
    admissions = pd.read_csv(admissions_path, usecols=[
        "subject_id", "hadm_id", "admittime", "dischtime", "hospital_expire_flag",
    ], parse_dates=["admittime", "dischtime"])
    diagnoses = pd.read_csv(diagnoses_path, usecols=[
        "subject_id", "hadm_id", "icd_code", "icd_version",
    ], dtype={"icd_code": "string"})
    if admissions.hadm_id.duplicated().any() or admissions[["hadm_id", "subject_id"]].isna().any().any():
        raise ValueError("Pengenal pasien/admission hilang atau admission ID berulang.")

    code = diagnoses.icd_code.str.strip().str.upper()
    diabetes = (diagnoses.icd_version.eq(9) & code.str.startswith("250", na=False)) | (
        diagnoses.icd_version.eq(10) & code.str.match(r"^E(?:08|09|10|11|13)", na=False)
    )
    diabetic_stays = diagnoses.loc[diabetes, ["subject_id", "hadm_id"]].drop_duplicates()
    candidates = admissions.merge(diabetic_stays, on=["subject_id", "hadm_id"], validate="one_to_one")
    alive = candidates.loc[candidates.hospital_expire_flag.eq(0) & candidates.dischtime.gt(candidates.admittime)].copy()
    next_admission = pd.Series(pd.NaT, index=alive.index, dtype="datetime64[ns]")
    starts_by_patient = admissions.dropna(subset=["admittime"]).groupby("subject_id").admittime
    for patient, rows in alive.groupby("subject_id"):
        starts = np.sort(starts_by_patient.get_group(patient).to_numpy(dtype="datetime64[ns]"))
        offsets = starts.searchsorted(rows.dischtime.to_numpy(dtype="datetime64[ns]"))
        found = offsets < starts.size
        next_admission.loc[rows.index[found]] = starts[offsets[found]]
    days = next_admission - alive.dischtime
    observed = days.lt(pd.Timedelta(days=30)) & days.ge(pd.Timedelta(0))
    stay_days = (alive.dischtime.dt.normalize() - alive.admittime.dt.normalize()).dt.days
    comparable_los = stay_days.between(1, 14)

    return {
        "source_tables_sha256": {path.name: sha(path) for path in (admissions_path, diagnoses_path)},
        "patients": int(admissions.subject_id.nunique()),
        "hospitalizations": len(admissions),
        "hospitalizations_with_diabetes_code": len(candidates),
        "eligible_discharges_alive_with_positive_duration": len(alive),
        "eligible_patients": int(alive.subject_id.nunique()),
        "observed_readmissions_lt_30_days": int(observed.sum()),
        "patients_with_observed_readmission_lt_30_days": int(alive.loc[observed, "subject_id"].nunique()),
        "eligible_discharges_1_to_14_calendar_days": int(comparable_los.sum()),
        "observed_readmissions_lt_30_days_in_1_to_14_day_stays": int((comparable_los & observed).sum()),
        "scope": "Observed inpatient admission in the same data source, including zero-day gaps",
        "negative_labels_materialized": False,
        "model_evaluated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hosp", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "tmp/mimic-readmission-audit.json")
    args = parser.parse_args()
    write_json(args.output, audit(args.hosp))
    print(args.output)


if __name__ == "__main__":
    main()
