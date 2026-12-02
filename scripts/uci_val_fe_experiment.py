"""Validation-only feature engineering experiment on UCI Diabetes 130-US Hospitals.
Uses the exact saved train/validation split (ids_train.csv, ids_validation.csv).
Test set is NEVER accessed. TabPFN is skipped (CPU-only laptop).
"""
import time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score, accuracy_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from ngboost import NGBClassifier
from sklearn.tree import DecisionTreeRegressor

t0 = time.time()
df = pd.read_csv("data/processed/diabetes/cleaned.csv")
tr_ids = set(pd.read_csv("data/processed/diabetes/ids_train.csv")["encounter_id"])
va_ids = set(pd.read_csv("data/processed/diabetes/ids_validation.csv")["encounter_id"])

df = df[df.encounter_id.isin(tr_ids | va_ids)].copy()
df["is_val"] = df.encounter_id.isin(va_ids)
df["y"] = (df.readmitted == "<30").astype(int)

print(f"Loaded train={(~df.is_val).sum()} (pos={df.loc[~df.is_val,'y'].sum()}), "
      f"val={df.is_val.sum()} (pos={df.loc[df.is_val,'y'].sum()})", flush=True)

# --- 1. Clinical Feature Engineering (strictly per-visit, zero leakage) ---
def icd9_group(val):
    if pd.isna(val): return "missing"
    s = str(val).strip()
    if s.startswith(("V", "E")): return "external_supp"
    try:
        v = float(s)
    except ValueError:
        return "other"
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
# numeric raw
num_raw = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
           "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]
for c in num_raw:
    fe[c] = df[c].astype(float)

# age midpoint
age_map = {f"[{i}-{i+10})": i + 5 for i in range(0, 100, 10)}
fe["age_num"] = df["age"].map(age_map).fillna(65.0)

# clinical utilization aggregates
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

# medication activity counts
med_cols = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
            "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone",
            "acarbose", "miglitol", "troglitazone", "tolazamide", "insulin",
            "glyburide-metformin", "glipizide-metformin", "glimepiride-pioglitazone",
            "metformin-rosiglitazone", "metformin-pioglitazone"]
med_df = df[med_cols]
fe["n_meds_active"] = (med_df != "No").sum(axis=1).astype(float)
fe["n_meds_up"] = (med_df == "Up").sum(axis=1).astype(float)
fe["n_meds_down"] = (med_df == "Down").sum(axis=1).astype(float)
fe["n_meds_changed"] = fe["n_meds_up"] + fe["n_meds_down"]
fe["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(float)
fe["insulin_active"] = (df["insulin"] != "No").astype(float)
fe["med_change_flag"] = (df["change"] == "Ch").astype(float)
fe["diabetes_med_flag"] = (df["diabetesMed"] == "Yes").astype(float)

# A1C / glucose flags
fe["a1c_measured"] = (df["A1Cresult"].notna() & (df["A1Cresult"] != "None")).astype(float)
fe["a1c_high"] = df["A1Cresult"].isin([">7", ">8"]).astype(float)
fe["glu_measured"] = (df["max_glu_serum"].notna() & (df["max_glu_serum"] != "None")).astype(float)
fe["glu_high"] = df["max_glu_serum"].isin([">200", ">300"]).astype(float)
fe["a1c_high_no_change"] = fe["a1c_high"] * (1.0 - fe["med_change_flag"])

# ICD-9 clinical groups
for k in (1, 2, 3):
    fe[f"diag_{k}_grp"] = df[f"diag_{k}"].map(icd9_group)
fe["any_circulatory"] = ((fe.diag_1_grp == "circulatory") | (fe.diag_2_grp == "circulatory") | (fe.diag_3_grp == "circulatory")).astype(float)
fe["any_respiratory"] = ((fe.diag_1_grp == "respiratory") | (fe.diag_2_grp == "respiratory") | (fe.diag_3_grp == "respiratory")).astype(float)
fe["any_genitourinary"] = ((fe.diag_1_grp == "genitourinary") | (fe.diag_2_grp == "genitourinary") | (fe.diag_3_grp == "genitourinary")).astype(float)
fe["any_neoplasm"] = ((fe.diag_1_grp == "neoplasms") | (fe.diag_2_grp == "neoplasms") | (fe.diag_3_grp == "neoplasms")).astype(float)
fe["n_diabetes_diags"] = ((fe.diag_1_grp == "diabetes").astype(int) + (fe.diag_2_grp == "diabetes").astype(int) + (fe.diag_3_grp == "diabetes").astype(int)).astype(float)

# Discharge disposition clinical flags (from IDS_mapping: 1=home, 3/6=SNF/home health, 22=rehab, 5=inpatient care)
dc = df["discharge_disposition_id"].fillna(-1)
fe["dc_home"] = (dc == 1).astype(float)
fe["dc_snf_rehab"] = dc.isin([3, 4, 5, 22, 23, 24]).astype(float)
fe["dc_home_health"] = (dc == 6).astype(float)
fe["inp_x_dc_nonhome"] = fe["number_inpatient"] * (1.0 - fe["dc_home"])

# Categorical raw columns for LightGBM + OOF target encoding for NGBoost
cat_cols = ["race", "gender", "admission_type_id", "discharge_disposition_id", "admission_source_id",
            "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3",
            "diag_1_grp", "diag_2_grp", "diag_3_grp", "max_glu_serum", "A1Cresult", "insulin"]
for c in cat_cols:
    if c not in fe.columns:
        fe[c] = df[c].fillna("MISSING").astype(str)
    else:
        fe[c] = fe[c].fillna("MISSING").astype(str)

# Also create strictly causal patient-order features (using only smaller encounter_id within patient)
df_ord = df.sort_values(["patient_nbr", "encounter_id"])
gp = df_ord.groupby("patient_nbr")
hist = pd.DataFrame(index=df_ord.index)
hist["prior_enc_count"] = gp.cumcount().astype(float)
hist["prev_los"] = gp["time_in_hospital"].shift(1)
hist["prev_inpatient"] = gp["number_inpatient"].shift(1)
hist["prev_meds"] = gp["num_medications"].shift(1)
hist["cum_los_prior"] = gp["time_in_hospital"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
hist = hist.loc[df.index]

tr_mask = (~df.is_val).values
va_mask = df.is_val.values
y_tr = df.loc[tr_mask, "y"].values
y_va = df.loc[va_mask, "y"].values
g_tr = df.loc[tr_mask, "patient_nbr"].values

# Out-of-fold smoothed target encoding (strictly fit on train with GroupKFold by patient_nbr)
te_cols = ["discharge_disposition_id", "admission_source_id", "admission_type_id",
           "medical_specialty", "payer_code", "diag_1", "diag_2", "diag_3",
           "diag_1_grp", "diag_2_grp", "diag_3_grp"]
global_mean = y_tr.mean()
smooth = 30.0
te_tr = pd.DataFrame(index=df.index[tr_mask])
te_va = pd.DataFrame(index=df.index[va_mask])
gkf = GroupKFold(n_splits=5)

for c in te_cols:
    s_tr = fe.loc[tr_mask, c]
    s_va = fe.loc[va_mask, c]
    oof = np.full(len(y_tr), global_mean, dtype=float)
    for itr, iva in gkf.split(s_tr, y_tr, g_tr):
        stats = pd.DataFrame({"k": s_tr.iloc[itr].values, "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "mean"])
        enc = (stats["count"] * stats["mean"] + smooth * global_mean) / (stats["count"] + smooth)
        oof[iva] = s_tr.iloc[iva].map(enc).fillna(global_mean).values
    stats_full = pd.DataFrame({"k": s_tr.values, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
    enc_full = (stats_full["count"] * stats_full["mean"] + smooth * global_mean) / (stats_full["count"] + smooth)
    te_tr[f"te_{c}"] = oof
    te_va[f"te_{c}"] = s_va.map(enc_full).fillna(global_mean).values

def eval_probs(name, pv):
    auc = roc_auc_score(y_va, pv)
    ap = average_precision_score(y_va, pv)
    best = max(np.linspace(0.05, 0.50, 91),
               key=lambda t: precision_recall_fscore_support(y_va, pv >= t, average="binary", zero_division=0)[2])
    pr, rc, f1, _ = precision_recall_fscore_support(y_va, pv >= best, average="binary", zero_division=0)
    acc = accuracy_score(y_va, pv >= best)
    print(f"{name:32s} thr={best:.3f} Acc={acc:.4f} P={pr:.4f} R={rc:.4f} F1={f1:.4f} AUC={auc:.4f} AP={ap:.4f}", flush=True)
    return dict(threshold=float(best), accuracy=float(acc), precision=float(pr), recall=float(rc), f1=float(f1), roc_auc=float(auc), ap=float(ap))

# Prepare LightGBM matrices
X_lgb = fe.copy()
for c in cat_cols:
    X_lgb[c] = X_lgb[c].astype("category")
X_lgb_te = pd.concat([X_lgb.iloc[np.where(tr_mask)[0]].reset_index(drop=True), te_tr.reset_index(drop=True)], axis=1)
X_lgb_va_te = pd.concat([X_lgb.iloc[np.where(va_mask)[0]].reset_index(drop=True), te_va.reset_index(drop=True)], axis=1)

X_lgb_hist_tr = pd.concat([X_lgb_te, hist.iloc[np.where(tr_mask)[0]].reset_index(drop=True)], axis=1)
X_lgb_hist_va = pd.concat([X_lgb_va_te, hist.iloc[np.where(va_mask)[0]].reset_index(drop=True)], axis=1)

print("\n=== UCI VALIDATION ONLY (test untouched, TabPFN skipped) ===", flush=True)
res = {}

# 1. LightGBM + clinical FE
m1 = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.025, num_leaves=31, min_child_samples=50,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                        random_state=42, verbose=-1).fit(X_lgb.iloc[tr_mask], y_tr)
p_lgb1 = m1.predict_proba(X_lgb.iloc[va_mask])[:, 1]
res["LightGBM_FE"] = eval_probs("LightGBM + clinical FE", p_lgb1)

# 2. LightGBM + clinical FE + OOF TE
m2 = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.025, num_leaves=31, min_child_samples=50,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                        random_state=42, verbose=-1).fit(X_lgb_te, y_tr)
p_lgb2 = m2.predict_proba(X_lgb_va_te)[:, 1]
res["LightGBM_FE_TE"] = eval_probs("LightGBM + FE + OOF TE", p_lgb2)

# 3. LightGBM + FE + TE + causal patient history
m3 = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.025, num_leaves=31, min_child_samples=50,
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0,
                        random_state=42, verbose=-1).fit(X_lgb_hist_tr, y_tr)
p_lgb3 = m3.predict_proba(X_lgb_hist_va)[:, 1]
res["LightGBM_FE_TE_Hist"] = eval_probs("LightGBM + FE + TE + Hist", p_lgb3)

# 4. NGBoost WITHOUT SVD(32) — numeric FE + OOF TE directly!
num_fe_cols = [c for c in fe.columns if c not in cat_cols]
X_ng_tr = pd.concat([fe.loc[tr_mask, num_fe_cols].reset_index(drop=True), te_tr.reset_index(drop=True)], axis=1).fillna(-1).values
X_ng_va = pd.concat([fe.loc[va_mask, num_fe_cols].reset_index(drop=True), te_va.reset_index(drop=True)], axis=1).fillna(-1).values
t_ng = time.time()
ng = NGBClassifier(Base=DecisionTreeRegressor(max_depth=4, min_samples_leaf=30, random_state=42),
                   n_estimators=200, learning_rate=0.03, minibatch_frac=0.5, verbose=False, random_state=42).fit(X_ng_tr, y_tr)
p_ng = ng.predict_proba(X_ng_va)[:, 1]
res["NGBoost_NoSVD_FE_TE"] = eval_probs(f"NGBoost (no SVD, {time.time()-t_ng:.0f}s)", p_ng)

# 5. Blend LightGBM + NGBoost (no history) and (with history)
res["Blend_LGB_NGB"] = eval_probs("Blend (LGB FE+TE + NGB noSVD)", 0.65 * p_lgb2 + 0.35 * p_ng)
res["Blend_LGBHist_NGB"] = eval_probs("Blend (LGB Hist + NGB noSVD)", 0.70 * p_lgb3 + 0.30 * p_ng)

imp = pd.Series(m3.booster_.feature_importance("gain"), X_lgb_hist_tr.columns).sort_values(ascending=False).head(12)
print("\nTop 12 gain (LightGBM + FE + TE + Hist):\n", imp, flush=True)
json.dump(res, open("results/uci_val_fe_experiment.json", "w"), indent=1)
print(f"\nTotal time: {time.time()-t0:.1f}s", flush=True)
