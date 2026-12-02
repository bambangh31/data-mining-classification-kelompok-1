import json, sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
import lightgbm as lgb

df = pd.read_csv("data/processed/synthea100k_cohort.csv")
y = df.label.values
g = df.PATIENT.values
cat = ["reason", "desc", "GENDER", "RACE", "ETHNICITY", "MARITAL"]
X = df.drop(columns=["label", "PATIENT", "START", "STOP"])
for c in cat:
    X[c] = X[c].fillna("NA").astype("category")

# fixed patient-level split 60/20/20
pats = np.unique(g)
rng = np.random.RandomState(2026)
rng.shuffle(pats)
n = len(pats)
split = {p: "train" for p in pats[: int(.6 * n)]}
split.update({p: "val" for p in pats[int(.6 * n): int(.8 * n)]})
split.update({p: "test" for p in pats[int(.8 * n):]})
s = df.PATIENT.map(split).values
tr, va, te = [np.where(s == k)[0] for k in ("train", "val", "test")]
print({k: (len(i), int(y[i].sum())) for k, i in zip(("train", "val", "test"), (tr, va, te))})


def prf(yt, p, t):
    pr, rc, f, _ = precision_recall_fscore_support(yt, p >= t, average="binary", zero_division=0)
    return dict(precision=pr, recall=rc, f1=f)


def best_thr(p, yt):
    return max(np.linspace(0.05, 0.95, 181), key=lambda t: prf(yt, p, t)["f1"])
