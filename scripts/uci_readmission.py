import json, numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_fscore_support
import lightgbm as lgb
from ngboost import NGBClassifier

df = pd.read_csv("data/uci/diabetic_data.csv", na_values="?")
df = df[~df.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21])]
y = (df.readmitted == "<30").astype(int).values
g = df.patient_nbr.values
X = df.drop(columns=["encounter_id", "patient_nbr", "readmitted", "weight", "payer_code", "medical_specialty"])
for c in X.columns:
    if X[c].dtype == object or c.endswith("_id"):
        X[c] = X[c].astype("category")
Xn = pd.get_dummies(X, dtype=float).fillna(0)

def best_thr(p, yt):
    return max(np.linspace(0.02, 0.9, 120), key=lambda t: precision_recall_fscore_support(yt, p >= t, average="binary", zero_division=0)[2])

res = {"LightGBM": [], "NGBoost": []}
for seed in range(5):
    tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(X, y, g))
    tr2, va = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(tr, y[tr], g[tr]))
    tr2, va = tr[tr2], tr[va]
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=31, verbose=-1).fit(X.iloc[tr2], y[tr2])
    t = best_thr(m.predict_proba(X.iloc[va])[:, 1], y[va])
    p = m.predict_proba(X.iloc[te])[:, 1] >= t
    res["LightGBM"].append(precision_recall_fscore_support(y[te], p, average="binary", zero_division=0)[:3])
    n = NGBClassifier(n_estimators=200, verbose=False).fit(Xn.iloc[tr2].values, y[tr2])
    t = best_thr(n.predict_proba(Xn.iloc[va].values)[:, 1], y[va])
    p = n.predict_proba(Xn.iloc[te].values)[:, 1] >= t
    res["NGBoost"].append(precision_recall_fscore_support(y[te], p, average="binary", zero_division=0)[:3])
out = {k: dict(zip(["precision", "recall", "f1"], np.mean(v, 0).round(4).tolist())) for k, v in res.items()}
out["n"] = len(y); out["positive_rate"] = float(y.mean())
print(out)
json.dump(out, open("results/uci_readmission.json", "w"), indent=1)
