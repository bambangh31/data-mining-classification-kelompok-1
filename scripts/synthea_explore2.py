from synthea_common import *

d = df.copy()
d["START"] = pd.to_datetime(d.START); d["STOP"] = pd.to_datetime(d.STOP)
d = d.sort_values(["PATIENT", "START"])
gp = d.groupby("PATIENT")
d["gap_prev"] = d.days_since_prev_dc
d["gap_prev2"] = gp.gap_prev.shift(1)
d["gap_prev3"] = gp.gap_prev.shift(2)
d["gap_mean_hist"] = gp.gap_prev.transform(lambda s: s.shift(1).expanding().mean())
d["gap_std_hist"] = gp.gap_prev.transform(lambda s: s.shift(1).expanding().std())
d["gap_ratio"] = d.gap_prev / d.gap_prev2
d["streak_short"] = gp.prev_gap_le30.transform(lambda s: s.groupby((s != 1).cumsum()).cumsum())
chemo = [c for c in d.columns if "hemo" in c and c.startswith("proc_")]
d["chemo_now"] = d[chemo].max(axis=1)
d["chemo_prior_n"] = gp.chemo_now.transform(lambda s: s.shift(1).cumsum()).fillna(0)
d["chemo_prev"] = gp.chemo_now.shift(1)
d["los_prev2"] = gp.prev_los.shift(1)
d["total_prior_days"] = gp.los_days.transform(lambda s: s.shift(1).cumsum()).fillna(0)
d["tenure_days"] = (d.START - gp.START.transform("min")).dt.days
d = d.loc[df.index]
newf = ["gap_prev2", "gap_prev3", "gap_mean_hist", "gap_std_hist", "gap_ratio", "streak_short", "chemo_now", "chemo_prior_n", "chemo_prev", "los_prev2", "total_prior_days", "tenure_days"]
XA = X.copy()
for c in newf:
    XA[c] = d[c].replace([np.inf, -np.inf], np.nan).values


def run(name, Xm, params):
    m = lgb.LGBMClassifier(verbose=-1, **params).fit(Xm.iloc[tr], y[tr])
    p = m.predict_proba(Xm.iloc[va])[:, 1]
    t = best_thr(p, y[va])
    r = prf(y[va], p, t)
    print(name, "auc %.4f" % roc_auc_score(y[va], p), "thr %.2f" % t, {k: round(v, 4) for k, v in r.items()}, flush=True)
    return m

P = dict(n_estimators=400, learning_rate=0.03, num_leaves=7, min_child_samples=50, colsample_bytree=0.5, reg_lambda=10)
run("old feats", X, P)
m = run("new feats", XA, P)
print(pd.Series(m.booster_.feature_importance("gain"), XA.columns).sort_values(ascending=False).head(12))
