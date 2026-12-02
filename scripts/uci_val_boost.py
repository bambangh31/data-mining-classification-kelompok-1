"""Validation-only optimization on UCI Diabetes 130-US Hospitals.
Compares LightGBM, NGBoost (no SVD), CatBoost, and Blends using Clinical FE +
OOF smoothed Target Encoding + strictly causal prior-visit covariates (no prev_readmitted).
Test set is NOT touched.
"""
import time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score, accuracy_score
from sklearn.model_selection import GroupKFold
import lightgbm as lgb
from ngboost import NGBClassifier
from sklearn.tree import DecisionTreeRegressor
from catboost import CatBoostClassifier

t0 = time.time()
df = pd.read_csv("data/processed/diabetes/cleaned.csv")
tr_ids = set(pd.read_csv("data/processed/diabetes/ids_train.csv")["encounter_id"])
va_ids = set(pd.read_csv("data/processed/diabetes/ids_validation.csv")["encounter_id"])
df = df[df.encounter_id.isin(tr_ids | va_ids)].copy()
df["is_val"] = df.encounter_id.isin(va_ids)
df["y"] = (df.readmitted == "<30").astype(int)

# Preserve exact row order of X_train.npz / X_validation.npz by aligning with ids_train / ids_validation
tr_ord = pd.read_csv("data/processed/diabetes/ids_train.csv")["encounter_id"].values
va_ord = pd.read_csv("data/processed/diabetes/ids_validation.csv")["encounter_id"].values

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
fe["n_meds_up"] = (med_df == "Up").sum(axis=1).astype(float)
fe["n_meds_down"] = (med_df == "Down").sum(axis=1).astype(float)
fe["n_meds_changed"] = fe["n_meds_up"] + fe["n_meds_down"]
fe["insulin_changed"] = df["insulin"].isin(["Up", "Down"]).astype(float)
fe["insulin_active"] = (df["insulin"] != "No").astype(float)
fe["med_change_flag"] = (df["change"] == "Ch").astype(float)
fe["diabetes_med_flag"] = (df["diabetesMed"] == "Yes").astype(float)
fe["a1c_measured"] = (df["A1Cresult"].notna() & (df["A1Cresult"] != "None")).astype(float)
fe["a1c_high"] = df["A1Cresult"].isin([">7", ">8"]).astype(float)
fe["glu_measured"] = (df["max_glu_serum"].notna() & (df["max_glu_serum"] != "None")).astype(float)
fe["glu_high"] = df["max_glu_serum"].isin([">200", ">300"]).astype(float)
fe["a1c_high_no_change"] = fe["a1c_high"] * (1.0 - fe["med_change_flag"])

for k in (1, 2, 3):
    fe[f"diag_{k}_grp"] = df[f"diag_{k}"].map(icd9_group)
fe["any_circulatory"] = ((fe.diag_1_grp == "circulatory") | (fe.diag_2_grp == "circulatory") | (fe.diag_3_grp == "circulatory")).astype(float)
fe["any_respiratory"] = ((fe.diag_1_grp == "respiratory") | (fe.diag_2_grp == "respiratory") | (fe.diag_3_grp == "respiratory")).astype(float)
fe["any_genitourinary"] = ((fe.diag_1_grp == "genitourinary") | (fe.diag_2_grp == "genitourinary") | (fe.diag_3_grp == "genitourinary")).astype(float)
fe["any_neoplasm"] = ((fe.diag_1_grp == "neoplasms") | (fe.diag_2_grp == "neoplasms") | (fe.diag_3_grp == "neoplasms")).astype(float)
fe["n_diabetes_diags"] = ((fe.diag_1_grp == "diabetes").astype(int) + (fe.diag_2_grp == "diabetes").astype(int) + (fe.diag_3_grp == "diabetes").astype(int)).astype(float)

dc = df["discharge_disposition_id"].fillna(-1)
fe["dc_home"] = (dc == 1).astype(float)
fe["dc_snf_rehab"] = dc.isin([3, 4, 5, 22, 23, 24]).astype(float)
fe["dc_home_health"] = (dc == 6).astype(float)
fe["inp_x_dc_nonhome"] = fe["number_inpatient"] * (1.0 - fe["dc_home"])

# Strictly causal prior-visit covariates (using only smaller encounter_id within patient_nbr; NO prev_readmitted)
df_ord = df.sort_values(["patient_nbr", "encounter_id"])
gp = df_ord.groupby("patient_nbr")
hist = pd.DataFrame(index=df_ord.index)
hist["prior_enc_count"] = gp.cumcount().astype(float)
hist["prev_los"] = gp["time_in_hospital"].shift(1)
hist["prev_inpatient"] = gp["number_inpatient"].shift(1)
hist["prev_emergency"] = gp["number_emergency"].shift(1)
hist["prev_meds"] = gp["num_medications"].shift(1)
hist["cum_los_prior"] = gp["time_in_hospital"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
hist["delta_los"] = df_ord["time_in_hospital"] - hist["prev_los"]
hist["delta_meds"] = df_ord["num_medications"] - hist["prev_meds"]
hist["delta_inp"] = df_ord["number_inpatient"] - hist["prev_inpatient"]
fe = pd.concat([fe, hist.loc[df.index]], axis=1)

# Align strictly to ids_train.csv and ids_validation.csv row order
fe["encounter_id"] = df["encounter_id"].values
fe["patient_nbr"] = df["patient_nbr"].values
fe["y"] = df["y"].values
for c in ["race", "gender", "admission_type_id", "discharge_disposition_id", "admission_source_id",
          "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"]:
    fe[c] = df[c].fillna("MISSING").astype(str).values

fe_tr = fe.set_index("encounter_id").loc[tr_ord].reset_index()
fe_va = fe.set_index("encounter_id").loc[va_ord].reset_index()
y_tr = fe_tr["y"].values
y_va = fe_va["y"].values
g_tr = fe_tr["patient_nbr"].values

# OOF smoothed target encoding (GroupKFold on train only)
te_cols = ["discharge_disposition_id", "admission_source_id", "admission_type_id",
           "medical_specialty", "payer_code", "diag_1", "diag_2", "diag_3",
           "diag_1_grp", "diag_2_grp", "diag_3_grp"]
global_mean = y_tr.mean()
smooth = 30.0
te_tr = pd.DataFrame(index=fe_tr.index)
te_va = pd.DataFrame(index=fe_va.index)
gkf = GroupKFold(n_splits=5)
for c in te_cols:
    s_tr, s_va = fe_tr[c], fe_va[c]
    oof = np.full(len(y_tr), global_mean, dtype=float)
    for itr, iva in gkf.split(s_tr, y_tr, g_tr):
        st = pd.DataFrame({"k": s_tr.iloc[itr].values, "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "mean"])
        enc = (st["count"] * st["mean"] + smooth * global_mean) / (st["count"] + smooth)
        oof[iva] = s_tr.iloc[iva].map(enc).fillna(global_mean).values
    st_f = pd.DataFrame({"k": s_tr.values, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
    enc_f = (st_f["count"] * st_f["mean"] + smooth * global_mean) / (st_f["count"] + smooth)
    te_tr[f"te_{c}"] = oof
    te_va[f"te_{c}"] = s_va.map(enc_f).fillna(global_mean).values

drop_raw = set(["encounter_id", "patient_nbr", "y", "race", "gender", "admission_type_id", "discharge_disposition_id",
                "admission_source_id", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3",
                "diag_1_grp", "diag_2_grp", "diag_3_grp"])
num_cols = [c for c in fe_tr.columns if c not in drop_raw]

X_num_tr = pd.concat([fe_tr[num_cols], te_tr], axis=1).fillna(-1.0)
X_num_va = pd.concat([fe_va[num_cols], te_va], axis=1).fillna(-1.0)

Xsp_tr = sp.hstack([sp.load_npz("data/processed/diabetes/X_train.npz"), sp.csr_matrix(X_num_tr.values)]).tocsr()
Xsp_va = sp.hstack([sp.load_npz("data/processed/diabetes/X_validation.npz"), sp.csr_matrix(X_num_va.values)]).tocsr()

def eval_probs(name, pv):
    auc = roc_auc_score(y_va, pv)
    ap = average_precision_score(y_va, pv)
    best = max(np.linspace(0.05, 0.50, 91),
               key=lambda t: precision_recall_fscore_support(y_va, pv >= t, average="binary", zero_division=0)[2])
    pr, rc, f1, _ = precision_recall_fscore_support(y_va, pv >= best, average="binary", zero_division=0)
    acc = accuracy_score(y_va, pv >= best)
    print(f"{name:34s} thr={best:.3f} Acc={acc:.4f} P={pr:.4f} R={rc:.4f} F1={f1:.4f} AUC={auc:.4f} AP={ap:.4f}", flush=True)
    return dict(threshold=float(best), accuracy=float(acc), precision=float(pr), recall=float(rc), f1=float(f1), roc_auc=float(auc), ap=float(ap))

print(f"Prepared features ({X_num_tr.shape[1]} dense + 1222 sparse) in {time.time()-t0:.1f}s\n", flush=True)
res = {}

# 1. LightGBM (Sparse + FE + OOF TE + causal history)
m_lgb = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.02, num_leaves=31, min_child_samples=60,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=10.0,
                           random_state=42, verbose=-1).fit(Xsp_tr, y_tr)
p_lgb = m_lgb.predict_proba(Xsp_va)[:, 1]
res["LightGBM_FE_Hist"] = eval_probs("LightGBM (Sparse+FE+TE+Hist)", p_lgb)

# 2. NGBoost (no SVD, FE + OOF TE + causal history)
t_ng = time.time()
m_ng = NGBClassifier(Base=DecisionTreeRegressor(max_depth=4, min_samples_leaf=30, random_state=42),
                     n_estimators=220, learning_rate=0.03, minibatch_frac=0.5, verbose=False, random_state=42).fit(X_num_tr.values, y_tr)
p_ng = m_ng.predict_proba(X_num_va.values)[:, 1]
res["NGBoost_NoSVD_FE_Hist"] = eval_probs(f"NGBoost (noSVD+FE+TE+Hist, {time.time()-t_ng:.0f}s)", p_ng)

# 3. CatBoost (FE + OOF TE + causal history + low-card cats)
t_cb = time.time()
cb_cats = ["race", "gender", "diag_1_grp", "diag_2_grp", "diag_3_grp"]
X_cb_tr = pd.concat([X_num_tr, fe_tr[cb_cats]], axis=1)
X_cb_va = pd.concat([X_num_va, fe_va[cb_cats]], axis=1)
m_cb = CatBoostClassifier(iterations=800, learning_rate=0.03, depth=6, l2_leaf_reg=10,
                          cat_features=cb_cats, random_seed=42, verbose=0).fit(X_cb_tr, y_tr)
p_cb = m_cb.predict_proba(X_cb_va)[:, 1]
res["CatBoost_FE_Hist"] = eval_probs(f"CatBoost (FE+TE+Hist, {time.time()-t_cb:.0f}s)", p_cb)

# 4. Blends
res["Blend_LGB_NGB"] = eval_probs("Blend (0.55 LGB + 0.45 NGB)", 0.55 * p_lgb + 0.45 * p_ng)
res["Blend_LGB_NGB_CB"] = eval_probs("Blend (0.40 LGB + 0.25 NGB + 0.35 CB)", 0.40 * p_lgb + 0.25 * p_ng + 0.35 * p_cb)

json.dump(res, open("results/uci_val_boost.json", "w"), indent=1)
print(f"\nTotal time: {time.time()-t0:.1f}s", flush=True)
