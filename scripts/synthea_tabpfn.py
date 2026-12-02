import json, os
from synthea_explore2 import *
from sklearn.impute import SimpleImputer
from tabpfn import TabPFNClassifier

Xn = pd.get_dummies(XA, columns=cat, dtype=float)
Xn.columns = [str(c) for c in Xn.columns]
imp = SimpleImputer(strategy="median").fit(Xn.iloc[tr])
Xi = imp.transform(Xn)

r = np.random.RandomState(0)
pos, neg = np.where(y[tr] == 1)[0], np.where(y[tr] == 0)[0]
idx = np.concatenate([np.arange(len(tr)), r.choice(pos, len(neg) - len(pos), replace=True)])
Xr, yr = Xi[tr][idx], y[tr][idx]
print("TabPFN train rows after ROS", len(yr), flush=True)
tp = TabPFNClassifier(random_state=0).fit(Xr, yr)
pv = tp.predict_proba(Xi[va])[:, 1]
pt = tp.predict_proba(Xi[te])[:, 1]
t = best_thr(pv, y[va])
res = dict(threshold=float(t), val=prf(y[va], pv, t), test=prf(y[te], pt, t), test_auc=roc_auc_score(y[te], pt), train_rows_after_ros=int(len(yr)))
print("TabPFN thr %.2f" % t, "VAL", {a: round(b, 4) for a, b in res["val"].items()}, "TEST", {a: round(b, 4) for a, b in res["test"].items()}, "auc %.4f" % res["test_auc"])
f = "results/synthea-readmission/synthea100k-history-features-test.json"
o = json.load(open(f)); o["models"]["TabPFN + ROS"] = res
json.dump(o, open(f, "w"), indent=1, default=float)
