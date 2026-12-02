import json
from synthea_explore2 import *
from ngboost import NGBClassifier
from sklearn.impute import SimpleImputer

Xn = pd.get_dummies(XA, columns=cat, dtype=float)
Xn.columns = [str(c) for c in Xn.columns]
Xi = SimpleImputer(strategy="median").fit(Xn.iloc[tr]).transform(Xn)

r = np.random.RandomState(0)
pos, neg = np.where(y[tr] == 1)[0], np.where(y[tr] == 0)[0]
idx = np.concatenate([np.arange(len(tr)), r.choice(pos, len(neg) - len(pos), replace=True)])
tr_ros = tr[idx]
print("=== ROS variants; rows after ROS", len(tr_ros), flush=True)

probs = {}
m = lgb.LGBMClassifier(verbose=-1, **P).fit(XA.iloc[tr_ros], y[tr_ros])
probs["LightGBM + ROS"] = (m.predict_proba(XA.iloc[va])[:, 1], m.predict_proba(XA.iloc[te])[:, 1])
ng = NGBClassifier(n_estimators=300, learning_rate=0.03, verbose=False, random_state=0).fit(Xi[tr_ros], y[tr_ros])
probs["NGBoost + ROS"] = (ng.predict_proba(Xi[va])[:, 1], ng.predict_proba(Xi[te])[:, 1])

f = "results/synthea-readmission/synthea100k-history-features-test.json"
o = json.load(open(f))
for k, (pv, pt) in probs.items():
    t = best_thr(pv, y[va])
    res = dict(threshold=float(t), val=prf(y[va], pv, t), test=prf(y[te], pt, t), test_auc=roc_auc_score(y[te], pt), train_rows_after_ros=int(len(tr_ros)))
    o["models"][k] = res
    print(k, "thr %.3f" % t, "VAL", {a: round(b, 4) for a, b in res["val"].items()}, "TEST", {a: round(b, 4) for a, b in res["test"].items()}, "auc %.4f" % res["test_auc"], flush=True)
json.dump(o, open(f, "w"), indent=1, default=float)
