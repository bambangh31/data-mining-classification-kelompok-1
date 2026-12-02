from synthea_common import *
import time

def run(name, params):
    m = lgb.LGBMClassifier(verbose=-1, **params).fit(X.iloc[tr], y[tr])
    p = m.predict_proba(X.iloc[va])[:, 1]
    t = best_thr(p, y[va])
    r = prf(y[va], p, t)
    print(name, "auc %.4f" % roc_auc_score(y[va], p), "thr %.2f" % t, {k: round(v, 4) for k, v in r.items()}, flush=True)

run("base", dict(n_estimators=300, learning_rate=0.05))
run("reg", dict(n_estimators=600, learning_rate=0.02, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5))
run("deep", dict(n_estimators=800, learning_rate=0.02, num_leaves=63, min_child_samples=10, colsample_bytree=0.5))
run("small", dict(n_estimators=400, learning_rate=0.03, num_leaves=7, min_child_samples=50, colsample_bytree=0.5, reg_lambda=10))
imp = lgb.LGBMClassifier(verbose=-1, n_estimators=300, learning_rate=0.05).fit(X.iloc[tr], y[tr])
print(pd.Series(imp.booster_.feature_importance("gain"), X.columns).sort_values(ascending=False).head(15))
