"""5-fold StratifiedGroupKFold Cross-Validation + class_weight / SMOTE comparison on UCI Diabetes.
Runs on train+val (85,136 visits, patient-grouped) so test set is NOT touched.
All target encodings, SMOTE, and thresholds are fit strictly inside each training fold.
"""
import time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score, accuracy_score
import lightgbm as lgb
from catboost import CatBoostClassifier

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False

t0 = time.time()
df = pd.read_csv("data/processed/diabetes/cleaned.csv")
tr_ids = set(pd.read_csv("data/processed/diabetes/ids_train.csv")["encounter_id"])
va_ids = set(pd.read_csv("data/processed/diabetes/ids_validation.csv")["encounter_id"])
df = df[df.encounter_id.isin(tr_ids | va_ids)].copy().reset_index(drop=True)
df["y"] = (df.readmitted == "<30").astype(int)

def icd9_group(val):
    if pd.isna(val): return "missing"
    s = str(val).strip()
    if s.startswith(("V", "E")): return "external_supp"
    try: v = float(s)
    except ValueError: return "other"
    if 250 <= v < 251: return "diabetes"
    if (390 <= v <= 459) or v == 785: return "circulatory"
    if (460 <= v <= 519) or v == 786: return "respiratory"
    if (520 <= v <= 579) or v == 787: return "digestive"
    if (580 <= v <= 629) or v == 788: return "genitourinary"
    if 140 <= v <= 239: return "neoplasms"
    if 710 <= v <= 739: return "musculoskeletal"
    if 800 <= v <= 999: return "injury"
    if 1 <= v <= 139: return "infectious"
    if 290 <= v <= 319: return "mental"
    if 240 <= v <= 279: return "endocrine_other"
    return "other"

fe = pd.DataFrame(index=df.index)
for c in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
          "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]:
    fe[c] = df[c].astype(float)
age_map = {f"[{i}-{i+10})": i + 5 for i in range(0, 100, 10)}
fe["age_num"] = df["age"].map(age_map).fillna(65.0)
fe["total_visits"] = fe["number_inpatient"] + fe["number_emergency"] + fe["number_outpatient"]
fe["inpatient_ratio"] = fe["number_inpatient"] / (fe["total_visits"] + 1.0)
fe["er_ratio"] = fe["number_emergency"] / (fe["total_visits"] + 1.0)
fe["has_prior_inpatient"] = (fe["number_inpatient"] > 0).astype(float)
fe["has_prior_er"] = (fe["number_emergency"] > 0).astype(float)
fe["meds_per_day"] = fe["num_medications"] / (fe["time_in_hospital"] + 0.5)
fe["labs_per_day"] = fe["num_lab_procedures"] / (fe["time_in_hospital"] + 0.5)
fe["procs_per_diag"] = fe["num_procedures"] / (fe["number_diagnoses"] + 1.0)
fe["log_inpatient"] = np.log1p(fe["number_inpatient"])
fe["log_total_visits"] = np.log1p(fe["total_visits"])

med_cols = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone",
            "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin",
            "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
            "metformin-rosiglitazone", "metformin-pioglitazone"]
med_df = df[med_cols]
fe["n_meds_active"] = (med_df != "No").sum(axis=1).astype(float)
fe["n_meds_changed"] = ((med_df == "Up") | (med_df == "Down")).sum(axis=1).astype(float)
fe["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(float)
fe["med_change_flag"] = (df["change"] == "Ch").astype(float)
fe["a1c_high"] = df["A1Cresult"].isin([">7", ">8"]).astype(float)
fe["glu_high"] = df["max_glu_serum"].isin([">200", ">300"]).astype(float)

for k in (1, 2, 3):
    fe[f"diag_{k}_grp"] = df[f"diag_{k}"].map(icd9_group)
dc = df["discharge_disposition_id"].fillna(-1)
fe["dc_home"] = (dc == 1).astype(float)
fe["dc_snf_rehab"] = dc.isin([3, 4, 5, 22, 23, 24]).astype(float)
fe["inp_x_dc_nonhome"] = fe["number_inpatient"] * (1.0 - fe["dc_home"])

# Strictly causal longitudinal features within patient_nbr
df_ord = df.sort_values(["patient_nbr", "encounter_id"]).copy()
df_ord["dc_nonhome"] = 1.0 - fe.loc[df_ord.index, "dc_home"]
gp = df_ord.groupby("patient_nbr")
hist = pd.DataFrame(index=df_ord.index)
hist["prior_enc_count"] = gp.cumcount().astype(float)
hist["log_enc_id_gap"] = np.log1p((df_ord["encounter_id"] - gp["encounter_id"].shift(1)).clip(lower=0))
hist["prev_los"] = gp["time_in_hospital"].shift(1)
hist["prev_inpatient"] = gp["number_inpatient"].shift(1)
hist["prev_meds"] = gp["num_medications"].shift(1)
hist["prev_dc_nonhome"] = gp["dc_nonhome"].shift(1)
hist["cum_los_prior"] = gp["time_in_hospital"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
hist["delta_los"] = df_ord["time_in_hospital"] - hist["prev_los"]
hist["delta_meds"] = df_ord["num_medications"] - hist["prev_meds"]
fe = pd.concat([fe, hist.loc[df.index]], axis=1)

te_cols = ["discharge_disposition_id", "admission_source_id", "admission_type_id",
           "medical_specialty", "payer_code", "diag_1", "diag_2", "diag_3",
           "diag_1_grp", "diag_2_grp", "diag_3_grp"]
cats_df = pd.DataFrame({c: (fe[c] if c in fe.columns else df[c]).fillna("MISSING").astype(str) for c in te_cols})
num_cols = [c for c in fe.columns if c not in te_cols]
X_base = fe[num_cols].replace([np.inf, -np.inf], np.nan).fillna(-1.0)

y = df["y"].values
groups = df["patient_nbr"].values
sgkf = StratifiedGroupKFold(n_splits=5)

variants = ["LightGBM", "LightGBM + class_weight", "CatBoost", "CatBoost + class_weight"]
if HAS_SMOTE:
    variants.insert(2, "LightGBM + SMOTE")

fold_res = {v: [] for v in variants}
print(f"Running 5-fold StratifiedGroupKFold on {len(y)} rows (SMOTE={HAS_SMOTE})...", flush=True)

for fold, (tr_i, va_i) in enumerate(sgkf.split(X_base, y, groups), 1):
    y_tr, y_va = y[tr_i], y[va_i]
    # Fit smoothed target encoding strictly on tr_i
    gm = y_tr.mean()
    te_tr_l, te_va_l = [], []
    for c in te_cols:
        s_tr, s_va = cats_df[c].iloc[tr_i], cats_df[c].iloc[va_i]
        st = pd.DataFrame({"k": s_tr.values, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
        enc = (st["count"] * st["mean"] + 30.0 * gm) / (st["count"] + 30.0)
        te_tr_l.append(s_tr.map(enc).fillna(gm).values)
        te_va_l.append(s_va.map(enc).fillna(gm).values)
    X_tr = np.hstack([X_base.iloc[tr_i].values, np.column_stack(te_tr_l)])
    X_va = np.hstack([X_base.iloc[va_i].values, np.column_stack(te_va_l)])

    # Inner split on tr_i (last 15% of patients) for threshold selection (zero peeking at va_i!)
    inner_split = next(StratifiedGroupKFold(n_splits=6).split(X_tr, y_tr, groups[tr_i]))
    itr, iva = inner_split

    def run_var(name, fit_fn):
        m = fit_fn(X_tr[itr], y_tr[itr])
        p_in = m.predict_proba(X_tr[iva])[:, 1]
        thr = max(np.linspace(0.05, 0.85, 81),
                  key=lambda t: precision_recall_fscore_support(y_tr[iva], p_in >= t, average="binary", zero_division=0)[2])
        m_full = fit_fn(X_tr, y_tr)
        pv = m_full.predict_proba(X_va)[:, 1]
        pred = pv >= thr
        pr, rc, f1, _ = precision_recall_fscore_support(y_va, pred, average="binary", zero_division=0)
        fold_res[name].append(dict(
            accuracy=float(accuracy_score(y_va, pred)), precision=float(pr), recall=float(rc),
            f1=float(f1), roc_auc=float(roc_auc_score(y_va, pv)), ap=float(average_precision_score(y_va, pv))
        ))

    lgb_kw = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=60,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0, random_state=42, verbose=-1)
    run_var("LightGBM", lambda xa, ya: lgb.LGBMClassifier(**lgb_kw).fit(xa, ya))
    run_var("LightGBM + class_weight", lambda xa, ya: lgb.LGBMClassifier(class_weight="balanced", **lgb_kw).fit(xa, ya))
    if HAS_SMOTE:
        def fit_smote(xa, ya):
            xs, ys = SMOTE(random_state=42).fit_resample(xa, ya)
            return lgb.LGBMClassifier(**lgb_kw).fit(xs, ys)
        run_var("LightGBM + SMOTE", fit_smote)
    cb_kw = dict(iterations=500, learning_rate=0.04, depth=6, l2_leaf_reg=10, random_seed=42, verbose=0)
    run_var("CatBoost", lambda xa, ya: CatBoostClassifier(**cb_kw).fit(xa, ya))
    run_var("CatBoost + class_weight", lambda xa, ya: CatBoostClassifier(auto_class_weights="Balanced", **cb_kw).fit(xa, ya))
    print(f"  Fold {fold}/5 done ({time.time()-t0:.1f}s)", flush=True)

summary = {}
print("\n=== 5-FOLD STRATIFIED GROUP CV SUMMARY (mean ± std) ===", flush=True)
for v, rows in fold_res.items():
    df_r = pd.DataFrame(rows)
    summary[v] = {m: {"mean": float(df_r[m].mean()), "std": float(df_r[m].std())} for m in df_r.columns}
    s = summary[v]
    print(f"{v:24s} Acc={s['accuracy']['mean']:.4f}±{s['accuracy']['std']:.4f} "
          f"P={s['precision']['mean']:.4f}±{s['precision']['std']:.4f} "
          f"R={s['recall']['mean']:.4f}±{s['recall']['std']:.4f} "
          f"F1={s['f1']['mean']:.4f}±{s['f1']['std']:.4f} "
          f"AUC={s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} "
          f"AP={s['ap']['mean']:.4f}±{s['ap']['std']:.4f}", flush=True)

json.dump({"n_rows": len(y), "n_folds": 5, "summary": summary, "folds": fold_res}, open("results/uci_cv_imbalance.json", "w"), indent=1)
print(f"Total time: {time.time()-t0:.1f}s", flush=True)
