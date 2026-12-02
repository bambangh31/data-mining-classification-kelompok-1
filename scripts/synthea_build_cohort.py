"""Build the Synthea COVID-19 100K diabetic inpatient 30-day readmission cohort.

Only information available at discharge is used as features. The label is a new
inpatient admission within 30 days after discharge.
"""
import numpy as np, pandas as pd
from pathlib import Path

D = Path("data/synthea100k/100k_synthea_covid19_csv")
OUT = Path("data/processed/synthea100k_cohort.csv")

pat = pd.read_csv(D / "patients.csv", usecols=["Id", "BIRTHDATE", "DEATHDATE", "GENDER", "RACE", "ETHNICITY", "MARITAL", "HEALTHCARE_EXPENSES", "HEALTHCARE_COVERAGE"])
pat["BIRTHDATE"] = pd.to_datetime(pat.BIRTHDATE)
pat["DEATHDATE"] = pd.to_datetime(pat.DEATHDATE)

enc = pd.read_csv(D / "encounters.csv", usecols=["Id", "START", "STOP", "PATIENT", "ENCOUNTERCLASS", "DESCRIPTION", "REASONDESCRIPTION", "PAYER"])
enc["START"] = pd.to_datetime(enc.START, utc=True).dt.tz_localize(None)
enc["STOP"] = pd.to_datetime(enc.STOP, utc=True).dt.tz_localize(None)
latest = enc.START.max()
print("encounters", len(enc), "latest", latest)

# diabetes onset per patient
cond = pd.read_csv(D / "conditions.csv", usecols=["START", "STOP", "PATIENT", "DESCRIPTION"])
cond["START"] = pd.to_datetime(cond.START)
cond["STOP"] = pd.to_datetime(cond.STOP)
dm = cond[cond.DESCRIPTION.str.lower().str.contains("diabetes") & ~cond.DESCRIPTION.str.lower().str.contains("prediabetes|gestational")]
dm_onset = dm.groupby("PATIENT").START.min()
print("diabetes patients", len(dm_onset))

# inpatient stays, merged when gap <= 24h
inp = enc[(enc.ENCOUNTERCLASS == "inpatient") & enc.PATIENT.isin(dm_onset.index)].sort_values(["PATIENT", "START"]).reset_index(drop=True)
rows = []
for p, g in inp.groupby("PATIENT", sort=False):
    cur = None
    for r in g.itertuples():
        if cur and r.START <= cur["STOP"] + pd.Timedelta(hours=24):
            cur["STOP"] = max(cur["STOP"], r.STOP); cur["n_enc"] += 1; cur["ids"].append(r.Id)
            if "ntensive" in str(r.DESCRIPTION): cur["icu"] = 1
        else:
            if cur: rows.append(cur)
            cur = dict(PATIENT=p, START=r.START, STOP=r.STOP, n_enc=1, ids=[r.Id], reason=r.REASONDESCRIPTION,
                       desc=r.DESCRIPTION, icu=int("ntensive" in str(r.DESCRIPTION)), payer=r.PAYER)
    if cur: rows.append(cur)
ep = pd.DataFrame(rows)
print("episodes", len(ep))

ep = ep.merge(pat, left_on="PATIENT", right_on="Id", how="left").drop(columns="Id")
ep["onset"] = ep.PATIENT.map(dm_onset)
ep = ep.sort_values(["PATIENT", "START"]).reset_index(drop=True)
ep["next_start"] = ep.groupby("PATIENT").START.shift(-1)
ep["prev_stop"] = ep.groupby("PATIENT").STOP.shift(1)
ep["prev_los"] = ((ep.STOP - ep.START).dt.total_seconds() / 86400).groupby(ep.PATIENT).shift(1)
ep["los_days"] = (ep.STOP - ep.START).dt.total_seconds() / 86400
ep["gap_next_days"] = (ep.next_start - ep.STOP).dt.total_seconds() / 86400
ep["label"] = (ep.gap_next_days <= 30).astype(int)

# exclusions
died_by_dc = ep.DEATHDATE.notna() & (ep.DEATHDATE <= ep.STOP.dt.normalize() + pd.Timedelta(days=1))
died_30 = ep.DEATHDATE.notna() & (ep.DEATHDATE <= ep.STOP + pd.Timedelta(days=30)) & (ep.label == 0)
cutoff = ep.STOP > latest - pd.Timedelta(days=30)
before_dm = ep.onset > ep.START.dt.normalize() + pd.Timedelta(days=1)
print("excl death_by_dc", died_by_dc.sum(), "death_30", died_30.sum(), "cutoff", cutoff.sum(), "before_dm", before_dm.sum())
ep = ep[~(died_by_dc | died_30 | cutoff | before_dm)].copy()

# features at discharge
ep["age"] = (ep.START - ep.BIRTHDATE).dt.days / 365.25
ep["prior_admissions"] = ep.groupby("PATIENT").cumcount()
ep["days_since_prev_dc"] = (ep.START - ep.prev_stop).dt.total_seconds() / 86400
ep["prev_gap_le30"] = (ep.days_since_prev_dc <= 30).astype(float)
ep["days_since_dm"] = (ep.START - ep.onset).dt.days
ep["expenses_log"] = np.log1p(ep.HEALTHCARE_EXPENSES)
ep["coverage_log"] = np.log1p(ep.HEALTHCARE_COVERAGE)
ep["start_dow"] = ep.START.dt.dayofweek
ep["start_month"] = ep.START.dt.month
ep["admit_hour"] = ep.START.dt.hour
ep["adm_in_90d"] = 0
for p, idx in ep.groupby("PATIENT").groups.items():
    s = ep.loc[idx, "START"].values
    ep.loc[idx, "adm_in_90d"] = [((s[:i] >= s[i] - np.timedelta64(90, "D")).sum()) for i in range(len(s))]

# active conditions at discharge
keys = ep[["PATIENT", "START", "STOP"]].reset_index().rename(columns={"index": "ep_id", "START": "E_START", "STOP": "E_STOP"})
c = cond.merge(keys, on="PATIENT")
c = c[(c.START <= c.E_STOP.dt.normalize()) & (c.STOP.isna() | (c.STOP >= c.E_START.dt.normalize()))]
ep["n_active_cond"] = c.groupby("ep_id").size().reindex(ep.index).fillna(0)
top = c.DESCRIPTION.value_counts().head(60).index
for t in top:
    s = set(c.loc[c.DESCRIPTION == t, "ep_id"])
    ep["cond_" + "".join(ch if ch.isalnum() else "_" for ch in t)[:40]] = ep.index.isin(s).astype(int)

# medications active at discharge
med = pd.read_csv(D / "medications.csv", usecols=["START", "STOP", "PATIENT", "DESCRIPTION"])
med = med[med.PATIENT.isin(ep.PATIENT.unique())]
med["START"] = pd.to_datetime(med.START); med["STOP"] = pd.to_datetime(med.STOP)
m = med.merge(keys, on="PATIENT")
m = m[(m.START <= m.E_STOP) & (m.STOP.isna() | (m.STOP >= m.E_START.dt.normalize()))]
ep["n_active_med"] = m.groupby("ep_id").size().reindex(ep.index).fillna(0)
for t in m.DESCRIPTION.value_counts().head(25).index:
    s = set(m.loc[m.DESCRIPTION == t, "ep_id"])
    ep["med_" + "".join(ch if ch.isalnum() else "_" for ch in t)[:30]] = ep.index.isin(s).astype(int)

# procedures during the stay
pr = pd.read_csv(D / "procedures.csv", usecols=["PATIENT", "ENCOUNTER", "DESCRIPTION"])
pr = pr[pr.PATIENT.isin(ep.PATIENT.unique())]
id2ep = {i: k for k, ids in ep.ids.items() for i in ids}
pr["ep_id"] = pr.ENCOUNTER.map(id2ep)
pr = pr.dropna(subset=["ep_id"])
ep["n_proc_stay"] = pr.groupby("ep_id").size().reindex(ep.index).fillna(0)
for t in pr.DESCRIPTION.value_counts().head(25).index:
    s = set(pr.loc[pr.DESCRIPTION == t, "ep_id"])
    ep["proc_" + "".join(ch if ch.isalnum() else "_" for ch in t)[:30]] = ep.index.isin(s).astype(int)

ep = ep.drop(columns=["ids", "BIRTHDATE", "DEATHDATE", "next_start", "prev_stop", "onset", "HEALTHCARE_EXPENSES", "HEALTHCARE_COVERAGE", "gap_next_days", "payer"])
ep = ep.loc[:, ~ep.columns.duplicated()]
OUT.parent.mkdir(parents=True, exist_ok=True)
ep.to_csv(OUT, index=False)
print("rows", len(ep), "patients", ep.PATIENT.nunique(), "pos", ep.label.sum(), "pos_patients", ep[ep.label == 1].PATIENT.nunique(), "cols", ep.shape[1])

