import json, time
from synthea_explore2 import *   # XA = features, tr/va/te split (test untouched so far)
from ngboost import NGBClassifier
from sklearn.impute import SimpleImputer

print("=== FINAL (test evaluated once) ===", flush=True)
Xn = pd.get_dummies(XA, columns=cat, dtype=float)
Xn.columns = [str(c) for c in Xn.columns]
imp = SimpleImputer(strategy="median").fit(Xn.iloc[tr])
Xi = pd.DataFrame(imp.transform(Xn), columns=Xn.columns)

def ros(Xa, ya, seed=0):
    r = np.random.RandomState(seed)
    pos, neg = np.where(ya == 1)[0], np.where(ya == 0)[0]
    extra = r.choice(pos, len(neg) - len(pos), replace=True)
    idx = np.concatenate([np.arange(len(ya)), extra])
    return Xa[idx], ya[idx]

probs = {}
m = lgb.LGBMClassifier(verbose=-1, **P).fit(XA.iloc[tr], y[tr])
probs["LightGBM"] = (m.predict_proba(XA.iloc[va])[:, 1], m.predict_proba(XA.iloc[te])[:, 1])

t0 = time.time()
ng = NGBClassifier(n_estimators=300, learning_rate=0.03, verbose=False, random_state=0).fit(Xi.iloc[tr].values, y[tr])
probs["NGBoost"] = (ng.predict_proba(Xi.iloc[va].values)[:, 1], ng.predict_proba(Xi.iloc[te].values)[:, 1])
print("ngboost done", round(time.time() - t0), "s", flush=True)

try:
    from tabpfn import TabPFNClassifier
    Xr, yr = ros(Xi.iloc[tr].values, y[tr])
    tp = TabPFNClassifier(random_state=0).fit(Xr, yr)
    probs["TabPFN v2 + ROS"] = (tp.predict_proba(Xi.iloc[va].values)[:, 1], tp.predict_proba(Xi.iloc[te].values)[:, 1])
except Exception as e:
    print("TabPFN failed:", repr(e)[:300])

out = {"split": {"train": [len(tr), int(y[tr].sum())], "val": [len(va), int(y[va].sum())], "test": [len(te), int(y[te].sum())]}, "models": {}}
for k, (pv, pt) in probs.items():
    t = best_thr(pv, y[va])
    out["models"][k] = dict(threshold=float(t), val=prf(y[va], pv, t), test=prf(y[te], pt, t), test_auc=roc_auc_score(y[te], pt))
    print(k, "thr %.2f" % t, "VAL", {a: round(b, 4) for a, b in out["models"][k]["val"].items()}, "TEST", {a: round(b, 4) for a, b in out["models"][k]["test"].items()}, "auc %.4f" % out["models"][k]["test_auc"], flush=True)
json.dump(out, open("results/synthea-readmission/synthea100k-history-features-test.json", "w"), indent=1, default=float)
