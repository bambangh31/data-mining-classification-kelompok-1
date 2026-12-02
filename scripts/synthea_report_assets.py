import json
from pathlib import Path
from synthea_explore2 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, confusion_matrix

FIG = Path("results/synthea-readmission/figures"); FIG.mkdir(parents=True, exist_ok=True)
A = {}

# --- cohort description ---
d0 = df.copy()
A["cohort"] = dict(
    episodes=len(d0), patients=int(d0.PATIENT.nunique()), positives=int(d0.label.sum()),
    positive_rate=float(d0.label.mean()), positive_patients=int(d0[d0.label == 1].PATIENT.nunique()),
    episodes_per_patient=d0.groupby("PATIENT").size().describe().round(2).to_dict(),
    age=d0.age.describe().round(2).to_dict(), los_days=d0.los_days.describe().round(2).to_dict(),
    prior_admissions=d0.prior_admissions.describe().round(2).to_dict(),
    gender=d0.GENDER.value_counts().to_dict(), n_features_raw=int(X.shape[1]), n_features_final=int(XA.shape[1]),
)
chemo_col = XA.chemo_now.values
A["rate_by_chemo"] = {str(int(k)): dict(n=int((chemo_col == k).sum()), positive_rate=float(y[chemo_col == k].mean())) for k in (0, 1)}
buckets = pd.cut(d0.prior_admissions, [-1, 0, 1, 3, 7, 1000], labels=["0", "1", "2-3", "4-7", ">=8"])
A["rate_by_prior"] = {str(k): dict(n=int((buckets == k).sum()), positive_rate=float(y[(buckets == k).values].mean())) for k in buckets.cat.categories}
A["top_reasons"] = d0.reason.fillna("NA").value_counts().head(8).to_dict()

# --- LightGBM (no ROS), fixed settings from earlier run ---
m = lgb.LGBMClassifier(verbose=-1, **P).fit(XA.iloc[tr], y[tr])
pv = m.predict_proba(XA.iloc[va])[:, 1]; pt = m.predict_proba(XA.iloc[te])[:, 1]
t = best_thr(pv, y[va])
A["lgbm"] = dict(threshold=float(t), val=prf(y[va], pv, t), test=prf(y[te], pt, t), val_auc=roc_auc_score(y[va], pv), test_auc=roc_auc_score(y[te], pt))
tn, fp, fn, tp = confusion_matrix(y[te], pt >= t).ravel()
A["lgbm"]["test_confusion"] = dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

# threshold trade-off on VALIDATION
rows = []
for th in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    r = prf(y[va], pv, th); rows.append(dict(threshold=th, **{k: float(v) for k, v in r.items()}))
A["val_threshold_table"] = rows
# best achievable: max over thresholds of min(precision, recall) on validation
best_min = max(min(prf(y[va], pv, th)["precision"], prf(y[va], pv, th)["recall"]) for th in np.linspace(0.05, 0.95, 181))
A["val_best_min_precision_recall"] = float(best_min)
pr80 = [prf(y[va], pv, th) for th in np.linspace(0.05, 0.95, 181) if prf(y[va], pv, th)["precision"] >= 0.8]
A["val_recall_when_precision_ge_0.8"] = float(max([r["recall"] for r in pr80])) if pr80 else None

# subgroups on test at the validation threshold
sub = {}
for name, mask in {"kemoterapi saat rawat": chemo_col[te] == 1, "tanpa kemoterapi": chemo_col[te] == 0,
                   "rawat inap pertama": (df.prior_admissions.values[te] == 0), "rawat inap ke-2 dst": (df.prior_admissions.values[te] > 0)}.items():
    yy, pp = y[te][mask], pt[mask]
    r = prf(yy, pp, t) if yy.sum() > 0 else dict(precision=float("nan"), recall=float("nan"), f1=float("nan"))
    sub[name] = dict(n=int(mask.sum()), positives=int(yy.sum()), **{k: float(v) for k, v in r.items()},
                     auc=float(roc_auc_score(yy, pp)) if 0 < yy.sum() < len(yy) else None)
A["subgroups_test"] = sub

# figures
fig, ax = plt.subplots(figsize=(5, 4))
for nm, yy, pp in (("Validasi", y[va], pv), ("Uji", y[te], pt)):
    fpr, tpr, _ = roc_curve(yy, pp); ax.plot(fpr, tpr, label=f"{nm} (AUC {roc_auc_score(yy, pp):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=.6); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "roc.png", dpi=170); plt.close(fig)

ths = np.linspace(0.05, 0.95, 181)
P_, R_, F_ = zip(*[(prf(y[va], pv, th)["precision"], prf(y[va], pv, th)["recall"], prf(y[va], pv, th)["f1"]) for th in ths])
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ths, P_, label="Precision"); ax.plot(ths, R_, label="Recall"); ax.plot(ths, F_, label="F1")
ax.axhline(0.8, color="red", ls="--", lw=.8, label="Target 0,80"); ax.axvline(t, color="gray", ls=":", lw=.8)
ax.set_xlabel("Ambang"); ax.set_ylabel("Nilai (validasi)"); ax.legend(); fig.tight_layout(); fig.savefig(FIG / "threshold_curves.png", dpi=170); plt.close(fig)

imp = pd.Series(m.booster_.feature_importance("gain"), XA.columns).sort_values(ascending=False).head(12)
A["top_features_gain"] = {k: float(v) for k, v in imp.items()}
fig, ax = plt.subplots(figsize=(6.5, 4)); imp[::-1].plot.barh(ax=ax); ax.set_xlabel("Gain (LightGBM)"); fig.tight_layout(); fig.savefig(FIG / "importance.png", dpi=170); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(7, 3.2))
d0.groupby("PATIENT").size().clip(upper=15).plot.hist(bins=15, ax=ax[0]); ax[0].set_title("Episode per pasien"); ax[0].set_xlabel("Jumlah episode (maks 15)")
d0.los_days.clip(upper=30).plot.hist(bins=30, ax=ax[1]); ax[1].set_title("Lama rawat (hari)"); ax[1].set_xlabel("Hari (maks 30)")
fig.tight_layout(); fig.savefig(FIG / "cohort.png", dpi=170); plt.close(fig)

json.dump(A, open("results/synthea-readmission/report_assets.json", "w"), indent=1, default=float)
print(json.dumps({k: A[k] for k in ("val_best_min_precision_recall", "val_recall_when_precision_ge_0.8", "subgroups_test", "rate_by_chemo", "rate_by_prior", "lgbm")}, indent=1, default=float))
