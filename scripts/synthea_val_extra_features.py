"""Extract strictly leak-free pre-discharge features from careplans, non-inpatient encounters,
and observations (chunked), then evaluate ONLY on validation (test is untouched)."""
import time, json
from pathlib import Path
import numpy as np, pandas as pd
from synthea_explore2 import *  # df, XA, y, tr, va, te, cat, P, prf, best_thr, roc_auc_score, lgb

t0 = time.time()
D = Path("data/synthea100k/100k_synthea_covid19_csv")
pats_set = set(df.PATIENT.unique())
ep_keys = df[["PATIENT", "START", "STOP"]].copy()
ep_keys["ep_id"] = df.index
ep_keys["E_START"] = pd.to_datetime(ep_keys["START"])
ep_keys["E_STOP"] = pd.to_datetime(ep_keys["STOP"])
ep_keys["E_START_D"] = ep_keys["E_START"].dt.normalize()
ep_keys["E_STOP_D"] = ep_keys["E_STOP"].dt.normalize()

extra = pd.DataFrame(index=df.index)

# 1. CAREPLANS (strictly observable at E_STOP_D)
print("1. Loading careplans...", flush=True)
cp = pd.read_csv(D / "careplans.csv", usecols=["START", "STOP", "PATIENT", "DESCRIPTION", "REASONDESCRIPTION"])
cp = cp[cp.PATIENT.isin(pats_set)].copy()
cp["START"] = pd.to_datetime(cp["START"])
cp["STOP"] = pd.to_datetime(cp["STOP"])
m = cp.merge(ep_keys[["PATIENT", "ep_id", "E_START_D", "E_STOP_D"]], on="PATIENT")
m = m[m.START <= m.E_STOP_D]
active = m[m.STOP.isna() | (m.STOP > m.E_STOP_D)]
ended_on_dc = m[m.STOP == m.E_STOP_D]
ended_before = m[m.STOP < m.E_STOP_D]

extra["n_cp_active"] = active.groupby("ep_id").size().reindex(df.index).fillna(0)
extra["n_cp_ended_dc"] = ended_on_dc.groupby("ep_id").size().reindex(df.index).fillna(0)
extra["n_cp_ended_prior"] = ended_before.groupby("ep_id").size().reindex(df.index).fillna(0)
extra["days_since_cp_start_min"] = ((active.E_STOP_D - active.START).dt.days).groupby(active.ep_id).min().reindex(df.index)
extra["days_since_cp_start_max"] = ((active.E_STOP_D - active.START).dt.days).groupby(active.ep_id).max().reindex(df.index)

for desc in active.DESCRIPTION.value_counts().head(20).index:
    s = set(active.loc[active.DESCRIPTION == desc, "ep_id"])
    col = "cp_act_" + "".join(ch if ch.isalnum() else "_" for ch in str(desc))[:30]
    extra[col] = df.index.isin(s).astype(int)
for desc in ended_on_dc.DESCRIPTION.value_counts().head(10).index:
    s = set(ended_on_dc.loc[ended_on_dc.DESCRIPTION == desc, "ep_id"])
    col = "cp_end_" + "".join(ch if ch.isalnum() else "_" for ch in str(desc))[:30]
    extra[col] = df.index.isin(s).astype(int)
print(f"   careplans done ({time.time()-t0:.1f}s), cols={extra.shape[1]}", flush=True)

# 2. NON-INPATIENT ENCOUNTERS (strictly before E_STOP)
print("2. Loading non-inpatient encounters...", flush=True)
enc = pd.read_csv(D / "encounters.csv", usecols=["START", "STOP", "PATIENT", "ENCOUNTERCLASS", "TOTAL_CLAIM_COST"])
enc = enc[enc.PATIENT.isin(pats_set)].copy()
enc["START"] = pd.to_datetime(enc["START"], utc=True).dt.tz_localize(None)
non_inp = enc[enc.ENCOUNTERCLASS != "inpatient"].sort_values(["PATIENT", "START"])

enc_by_pat = {p: g for p, g in non_inp.groupby("PATIENT", sort=False)}
cls_list = ["outpatient", "ambulatory", "emergency", "wellness", "urgentcare"]
res_enc = {f"{c}_{w}d": np.zeros(len(df), dtype=np.float32) for c in cls_list for w in (30, 90, 365)}
res_enc["days_since_last_non_inp"] = np.full(len(df), np.nan, dtype=np.float32)
res_enc["days_since_last_er"] = np.full(len(df), np.nan, dtype=np.float32)
res_enc["prior_claim_cost_90d"] = np.zeros(len(df), dtype=np.float32)

for p, grp in ep_keys.groupby("PATIENT", sort=False):
    eg = enc_by_pat.get(p)
    if eg is None:
        continue
    es = eg.START.values
    ec = eg.ENCOUNTERCLASS.values
    ecost = eg.TOTAL_CLAIM_COST.fillna(0).values
    for r in grp.itertuples():
        i = r.ep_id
        t_stop = np.datetime64(r.E_STOP)
        # strictly before or at E_STOP
        mask = es <= t_stop
        if not mask.any():
            continue
        dt_days = (t_stop - es[mask]).astype("timedelta64[s]").astype(np.float64) / 86400.0
        cc = ec[mask]
        co = ecost[mask]
        res_enc["days_since_last_non_inp"][i] = dt_days.min()
        er_m = cc == "emergency"
        if er_m.any():
            res_enc["days_since_last_er"][i] = dt_days[er_m].min()
        res_enc["prior_claim_cost_90d"][i] = co[dt_days <= 90].sum()
        for c in cls_list:
            cm = cc == c
            if cm.any():
                d_c = dt_days[cm]
                res_enc[f"{c}_30d"][i] = (d_c <= 30).sum()
                res_enc[f"{c}_90d"][i] = (d_c <= 90).sum()
                res_enc[f"{c}_365d"][i] = (d_c <= 365).sum()

for k, v in res_enc.items():
    extra[k] = v
print(f"   encounters done ({time.time()-t0:.1f}s), cols={extra.shape[1]}", flush=True)

# 3. OBSERVATIONS (2.4GB, chunked, filtered to cohort patients & numeric)
print("3. Loading observations (chunked)...", flush=True)
chunks = []
for ch in pd.read_csv(D / "observations.csv", usecols=["DATE", "PATIENT", "DESCRIPTION", "VALUE", "TYPE"], chunksize=500_000):
    ch = ch[ch.PATIENT.isin(pats_set)]
    if len(ch):
        chunks.append(ch)
obs = pd.concat(chunks, ignore_index=True)
obs["DATE"] = pd.to_datetime(obs["DATE"])
obs["VAL_NUM"] = pd.to_numeric(obs["VALUE"], errors="coerce")
print(f"   filtered obs rows={len(obs)} ({time.time()-t0:.1f}s)", flush=True)

# Count observations during stay [E_START_D, E_STOP_D]
obs_by_pat = {p: g.sort_values("DATE") for p, g in obs.groupby("PATIENT", sort=False)}
top_obs = obs.loc[obs.VAL_NUM.notna(), "DESCRIPTION"].value_counts().head(30).index.tolist()
top_obs_map = {d: idx for idx, d in enumerate(top_obs)}

n_obs_stay = np.zeros(len(df), dtype=np.float32)
n_obs_30d = np.zeros(len(df), dtype=np.float32)
last_vals = np.full((len(df), len(top_obs)), np.nan, dtype=np.float32)

for p, grp in ep_keys.groupby("PATIENT", sort=False):
    og = obs_by_pat.get(p)
    if og is None:
        continue
    od = og.DATE.values
    odesc = og.DESCRIPTION.values
    oval = og.VAL_NUM.values
    for r in grp.itertuples():
        i = r.ep_id
        t_start = np.datetime64(r.E_START_D)
        t_stop = np.datetime64(r.E_STOP_D)
        m_stay = (od >= t_start) & (od <= t_stop)
        n_obs_stay[i] = m_stay.sum()
        m_30 = (od >= t_stop - np.timedelta64(30, "D")) & (od <= t_stop)
        n_obs_30d[i] = m_30.sum()
        m_90 = (od >= t_stop - np.timedelta64(90, "D")) & (od <= t_stop)
        if m_90.any():
            # iterate in chronological order so last value wins
            for desc_v, num_v in zip(odesc[m_90], oval[m_90]):
                j = top_obs_map.get(desc_v)
                if j is not None and not np.isnan(num_v):
                    last_vals[i, j] = num_v

extra["n_obs_stay"] = n_obs_stay
extra["n_obs_30d"] = n_obs_30d
for j, desc_v in enumerate(top_obs):
    col = "obs_" + "".join(ch if ch.isalnum() else "_" for ch in str(desc_v))[:32]
    extra[col] = last_vals[:, j]

extra = extra.loc[:, ~extra.columns.duplicated()]
print(f"   observations done ({time.time()-t0:.1f}s), extra cols={extra.shape[1]}", flush=True)

# Evaluate ONLY on validation!
def eval_val(name, Xm, params):
    m = lgb.LGBMClassifier(verbose=-1, **params).fit(Xm.iloc[tr], y[tr])
    pv = m.predict_proba(Xm.iloc[va])[:, 1]
    t = best_thr(pv, y[va])
    r = prf(y[va], pv, t)
    auc = roc_auc_score(y[va], pv)
    bmin = max(min(prf(y[va], pv, th)["precision"], prf(y[va], pv, th)["recall"]) for th in np.linspace(0.05, 0.95, 181))
    print(f"{name:22s} auc={auc:.4f} thr={t:.3f} P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} min(P,R)={bmin:.4f}", flush=True)
    return m, pv, r, auc

cp_cols = [c for c in extra.columns if c.startswith(("n_cp_", "days_since_cp_", "cp_"))]
enc_cols = [c for c in extra.columns if c not in cp_cols and not c.startswith(("n_obs_", "obs_"))]
obs_cols = [c for c in extra.columns if c.startswith(("n_obs_", "obs_"))]

print("\n=== VALIDATION ONLY (test untouched) ===", flush=True)
eval_val("baseline (XA)", XA, P)
eval_val("XA + careplans", pd.concat([XA, extra[cp_cols]], axis=1), P)
eval_val("XA + non-inp enc", pd.concat([XA, extra[enc_cols]], axis=1), P)
eval_val("XA + observations", pd.concat([XA, extra[obs_cols]], axis=1), P)
Xall = pd.concat([XA, extra], axis=1)
m_all, pv_all, r_all, auc_all = eval_val("XA + ALL extra", Xall, P)
eval_val("XA + ALL (leaves=15)", Xall, dict(n_estimators=600, learning_rate=0.02, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5))
eval_val("XA + ALL (leaves=31)", Xall, dict(n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5))

imp = pd.Series(m_all.booster_.feature_importance("gain"), Xall.columns).sort_values(ascending=False).head(15)
print("\nTop 15 gain:\n", imp, flush=True)
