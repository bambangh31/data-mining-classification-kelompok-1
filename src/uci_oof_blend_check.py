"""Cheap check: can rank-blending existing Round 4 OOF scores beat Stack_NonNeg_FE4? Weights/threshold chosen on other folds."""
import numpy as np, pandas as pd
from scipy.optimize import nnls
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold
from src.mining import binary_metrics
from src.preprocess import ROOT
from src.week12 import choose_threshold
from src.uci_ngboost_clinical import load_clinical_partitions

data = ROOT / "data/processed/diabetes"
raw, _, labels = load_clinical_partitions(data)
y = np.concatenate(list(labels.values()))
pat = np.concatenate([pd.read_csv(data / f"ids_{s}.csv", dtype=str)["patient_nbr"].to_numpy(dtype=np.int64) for s in raw])
oof = np.load(ROOT / "results/round4/oof_predictions.npz")
assert np.array_equal(oof["y_dev"], y)
names = [k for k in oof.files if k != "y_dev"]
base = [k for k in names if not k.startswith("Stack_")]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(y, y, pat))
pct = lambda ref, v: np.searchsorted(np.sort(ref), v, side="right") / len(ref)
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

def p_at_r(yt, s, r0=0.4):
    p, r, _ = precision_recall_curve(yt, s); return p[np.flatnonzero(r >= r0)[-1]]

methods = {"Stack_NonNeg_FE4 (reference)": lambda f, h: (oof["Stack_NonNeg_FE4"][f], oof["Stack_NonNeg_FE4"][h]),
           "mean percentile, 8 base models": lambda f, h: (np.mean([pct(oof[k][f], oof[k][f]) for k in base], 0), np.mean([pct(oof[k][f], oof[k][h]) for k in base], 0)),
           "mean percentile, 4 stackers": lambda f, h: (np.mean([pct(oof[k][f], oof[k][f]) for k in names if k.startswith("Stack_")], 0), np.mean([pct(oof[k][f], oof[k][h]) for k in names if k.startswith("Stack_")], 0))}
def nn(f, h):
    X = np.column_stack([logit(oof[k][f]) for k in base]); w, _ = nnls(np.c_[X, np.ones(len(f))], logit_y := y[f].astype(float))
    Xh = np.column_stack([logit(oof[k][h]) for k in base]); sig = lambda z: 1 / (1 + np.exp(-z)); return sig(np.c_[X, np.ones(len(f))] @ w), sig(np.c_[Xh, np.ones(len(h))] @ w)
methods["NNLS on logits, 8 base models"] = nn
rows = []
for name, fn in methods.items():
    for k, (f, h) in enumerate(folds, 1):
        sf, sh = fn(f, h)
        cut = choose_threshold(y[f], sf)[0]; m = binary_metrics(y[h], sh, cut)
        rows.append(dict(method=name, fold=k, precision=m["precision"], recall=m["recall"], f1=m["f1"],
                         auc=roc_auc_score(y[h], sh), ap=average_precision_score(y[h], sh), p_at_r40=p_at_r(y[h], sh)))
r = pd.DataFrame(rows); r.to_csv(ROOT / "results/uci-oof-blend-check.csv", index=False)
print(r.groupby("method", sort=False)[["precision", "recall", "f1", "auc", "ap", "p_at_r40"]].mean().round(4).to_string())

