"""Diagnostic: how invalid practices inflate UCI readmission metrics. NOT a valid result."""
import numpy as np, pandas as pd, lightgbm as lgb
from scipy import sparse
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_auc_score, precision_recall_curve
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from src.preprocess import ROOT, build_transformer
from src.uci_lightgbm_search import load_uci_partitions
from src.uci_lightgbm_no_inpatient import PARAMS

data = ROOT / "data/processed/diabetes"
inputs, labels, groups, freq = load_uci_partitions(data)
frame = pd.concat(inputs.values(), ignore_index=True)
y = np.concatenate(list(labels.values()))
pat = np.concatenate([v.to_numpy(dtype=np.int64) for v in groups.values()])
ids = np.concatenate([pd.read_csv(data / f"ids_{s}.csv")["encounter_id"].to_numpy() for s in inputs])
X = build_transformer(frame, freq)[0].fit_transform(frame)
X = sparse.csr_matrix(X)
later = pd.Series(ids).groupby(pat).transform("max").to_numpy() > ids
count = pd.Series(ids).groupby(pat).transform("count").to_numpy()
print("rows", len(y), "pos rate", y.mean().round(4), "has_later vs label corr", np.corrcoef(later, y)[0, 1].round(3))
Xl = sparse.hstack([X, sparse.csr_matrix(np.c_[later, count].astype(np.float32))], format="csr")

def report(name, ytrue, p):
    prec, rec, th = precision_recall_curve(ytrue, p)
    f = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    i = f[:-1].argmax()
    hard = (p >= th[i]).astype(int)
    print(f"{name:55s} AUC={roc_auc_score(ytrue,p):.3f} P={prec[i]:.3f} R={rec[i]:.3f} F1={f[i]:.3f} "
          f"acc@0.5={accuracy_score(ytrue,p>=0.5):.3f} accuracy@bestF1={accuracy_score(ytrue,hard):.3f} weightedF1@bestF1={f1_score(ytrue,hard,average='weighted'):.3f}")

def fit(Xtr, ytr, Xte):
    return lgb.LGBMClassifier(**PARAMS).fit(Xtr, ytr).predict_proba(Xte)[:, 1]

tr, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, pat))
report("A. valid: patient split", y[te], fit(X[tr], y[tr], X[te]))
tr2, te2 = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
report("B. invalid: random encounter split (patient overlap)", y[te2], fit(X[tr2], y[tr2], X[te2]))
# C: oversample positives to 50/50 BEFORE random split
rng = np.random.default_rng(42)
pos = np.flatnonzero(y == 1); neg = np.flatnonzero(y == 0)
idx = np.r_[neg, rng.choice(pos, len(neg), replace=True)]
trc, tec = train_test_split(idx, test_size=0.2, random_state=42, stratify=y[idx])
print("C duplicates shared train/test:", np.intersect1d(trc, tec).size, "of", tec.size, "test rows")
report("C. invalid: oversample before random split", y[tec], fit(X[trc], y[trc], X[tec]))
report("D. invalid: + 'has later encounter' leak, patient split", y[te], fit(Xl[tr], y[tr], Xl[te]))
report("E. invalid: oversample+random split+leak (all combined)", y[tec], fit(Xl[trc], y[trc], Xl[tec]))
