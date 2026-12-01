"""Second-level LightGBM: Round 4 stack score + new causal patient-history features. Same patient folds as Round 4 OOF."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from src.mining import binary_metrics
from src.preprocess import ROOT
from src.week12 import choose_threshold
from src.uci_ngboost_clinical import load_clinical_partitions

data = ROOT / "data/processed/diabetes"
raw, _, labels = load_clinical_partitions(data)
frame = pd.concat(raw.values(), ignore_index=True)
y = np.concatenate(list(labels.values()))
ids_df = pd.concat([pd.read_csv(data / f"ids_{s}.csv", dtype=str) for s in raw], ignore_index=True)
pat = ids_df["patient_nbr"].to_numpy(dtype=np.int64); eid = ids_df["encounter_id"].to_numpy(dtype=np.int64)
oof = np.load(ROOT / "results/round4/oof_predictions.npz"); assert np.array_equal(oof["y_dev"], y)
stack = oof["Stack_NonNeg_FE4"]; lgbm = oof["LGB_LeafWise_FE4"]
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

# ---- new causal history features (only earlier encounters of the same patient, ordered by encounter_id) ----
cols = ["time_in_hospital", "num_medications", "num_lab_procedures", "number_diagnoses", "number_emergency", "number_outpatient", "number_inpatient"]
order = np.argsort(eid, kind="stable")
h = frame.iloc[order][cols].astype(float).reset_index(drop=True); g = pd.Series(pat[order])
new = pd.DataFrame(index=h.index)
grp = h.groupby(g.values, sort=False)
new["n_prior"] = grp.cumcount()
for c in cols:
    prev = grp[c].shift()
    new[f"prev_{c}"] = prev
    new[f"delta_{c}"] = h[c] - prev
    new[f"cummax_{c}"] = grp[c].cummax().groupby(g.values).shift()
for c in ("time_in_hospital", "num_medications", "number_diagnoses"):
    new[f"cummean_{c}"] = grp[c].expanding().mean().reset_index(level=0, drop=True).groupby(g.values).shift()
for c in ("discharge_disposition_id", "admission_type_id", "admission_source_id"):
    s = frame.iloc[order][c].astype(str).reset_index(drop=True)
    new[f"prev_{c}"] = pd.to_numeric(s.groupby(g.values).shift(), errors="coerce")
    new[f"changed_{c}"] = (s != s.groupby(g.values).shift()).astype(float).where(new["n_prior"] > 0)
new["prior_ids_gap"] = pd.Series(eid[order]).groupby(g.values).diff().to_numpy()   # numeric ID gap (an ordering proxy, not days)
new.index = order; new = new.sort_index()
X_new = new.to_numpy(dtype=np.float32)
X = np.column_stack([logit(stack), logit(lgbm), X_new])
print("new feature count", X_new.shape[1])

params = dict(objective="binary", n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=200,
              colsample_bytree=0.8, subsample=0.8, subsample_freq=1, reg_lambda=10.0, random_state=42, n_jobs=6, verbosity=-1)
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, pat))
def p_at_r(yt, s, r0=0.4):
    p, r, _ = precision_recall_fit = precision_recall_curve(yt, s); return p[np.flatnonzero(r >= r0)[-1]]
rows = []
for k, (f, hld) in enumerate(folds, 1):
    inner = list(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(f, y[f], pat[f]))
    for name, cols_idx in (("stack_only_LGB2", [0, 1]), ("stack + new history features", list(range(X.shape[1])))):
        Xi = X[:, cols_idx]
        cal = np.zeros(len(f))
        for a, b in inner:
            cal[b] = lgb.LGBMClassifier(**params).fit(Xi[f[a]], y[f[a]]).predict_proba(Xi[f[b]])[:, 1]
        cut = choose_threshold(y[f], cal)[0]
        s = lgb.LGBMClassifier(**params).fit(Xi[f], y[f]).predict_proba(Xi[hld])[:, 1]
        m = binary_metrics(y[hld], s, cut)
        rows.append(dict(method=name, fold=k, precision=m["precision"], recall=m["recall"], f1=m["f1"],
                         auc=roc_auc_score(y[hld], s), ap=average_precision_score(y[hld], s), p_at_r40=p_at_r(y[hld], s)))
    rows.append(dict(method="Stack_NonNeg_FE4 raw", fold=k, auc=roc_auc_score(y[hld], stack[hld]),
                     ap=average_precision_score(y[hld], stack[hld]), p_at_r40=p_at_r(y[hld], stack[hld])))
    print("fold", k, flush=True)
r = pd.DataFrame(rows); r.to_csv(ROOT / "results/uci-history-features-stack2.csv", index=False)
print(r.groupby("method", sort=False)[["precision", "recall", "f1", "auc", "ap", "p_at_r40"]].mean().round(4).to_string())
d = r.pivot_table(index="fold", columns="method", values="ap")
print("AP gain per fold:", (d["stack + new history features"] - d["Stack_NonNeg_FE4 raw"]).round(4).tolist())
