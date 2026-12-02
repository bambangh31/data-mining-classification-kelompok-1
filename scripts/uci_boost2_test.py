"""Locked single evaluation of Round 2 UCI models on the UCI test set (14,978 visits).
- All feature transforms and target encodings are fit strictly on train only.
- Causal longitudinal features operate strictly within each patient_nbr (zero patient overlap across splits).
- Decision thresholds are selected strictly on validation (max F1) and applied unchanged to test.
- TabPFN is skipped (CPU-only laptop).
"""
import time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, average_precision_score, accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
import lightgbm as lgb
from ngboost import NGBClassifier
from sklearn.tree import DecisionTreeRegressor
from catboost import CatBoostClassifier

t0 = time.time()
df = pd.read_csv("data/processed/diabetes/cleaned.csv")
tr_ord = pd.read_csv("data/processed/diabetes/ids_train.csv")["encounter_id"].values
va_ord = pd.read_csv("data/processed/diabetes/ids_validation.csv")["encounter_id"].values
te_ord = pd.read_csv("data/processed/diabetes/ids_test.csv")["encounter_id"].values

# Audit zero patient overlap
p_tr = set(df.loc[df.encounter_id.isin(tr_ord), "patient_nbr"])
p_va = set(df.loc[df.encounter_id.isin(va_ord), "patient_nbr"])
p_te = set(df.loc[df.encounter_id.isin(te_ord), "patient_nbr"])
assert len(p_tr & p_va) == 0 and len(p_tr & p_te) == 0 and len(p_va & p_te) == 0, "Patient overlap!"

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
fe["severity_proxy"] = fe["time_in_hospital"] * fe["number_diagnoses"] + fe["num_medications"]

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

# Strictly causal longitudinal features within each patient_nbr (NO readmitted!)
df_ord = df.sort_values(["patient_nbr", "encounter_id"]).copy()
df_ord["diag_1_grp"] = fe.loc[df_ord.index, "diag_1_grp"]
df_ord["dc_nonhome"] = 1.0 - fe.loc[df_ord.index, "dc_home"]
gp = df_ord.groupby("patient_nbr")
hist = pd.DataFrame(index=df_ord.index)
hist["prior_enc_count"] = gp.cumcount().astype(float)
hist["enc_id_gap"] = df_ord["encounter_id"] - gp["encounter_id"].shift(1)
hist["log_enc_id_gap"] = np.log1p(hist["enc_id_gap"].clip(lower=0))
hist["enc_id_gap_prev2"] = gp["encounter_id"].shift(1) - gp["encounter_id"].shift(2)
hist["log_enc_id_gap_prev2"] = np.log1p(hist["enc_id_gap_prev2"].clip(lower=0))
hist["enc_id_gap_ratio"] = hist["enc_id_gap"] / (hist["enc_id_gap_prev2"] + 1.0)
hist["prev_los"] = gp["time_in_hospital"].shift(1)
hist["prev_inpatient"] = gp["number_inpatient"].shift(1)
hist["prev_emergency"] = gp["number_emergency"].shift(1)
hist["prev_meds"] = gp["num_medications"].shift(1)
hist["prev_labs"] = gp["num_lab_procedures"].shift(1)
hist["prev_dc_nonhome"] = gp["dc_nonhome"].shift(1)
hist["same_diag1_as_prev"] = (df_ord["diag_1_grp"] == gp["diag_1_grp"].shift(1)).astype(float)
hist["cum_los_prior"] = gp["time_in_hospital"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
hist["mean_los_prior"] = hist["cum_los_prior"] / np.maximum(hist["prior_enc_count"], 1.0)
hist["cum_inp_prior"] = gp["number_inpatient"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
hist["cum_er_prior"] = gp["number_emergency"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
hist["cum_meds_prior"] = gp["num_medications"].transform(lambda s: s.shift(1).cumsum()).fillna(0.0)
hist["delta_los"] = df_ord["time_in_hospital"] - hist["prev_los"]
hist["delta_meds"] = df_ord["num_medications"] - hist["prev_meds"]
hist["delta_inp"] = df_ord["number_inpatient"] - hist["prev_inpatient"]
hist["total_inp_incl_hist"] = df_ord["number_inpatient"] + hist["prior_enc_count"]
hist = hist.drop(columns=["enc_id_gap", "enc_id_gap_prev2"])
fe = pd.concat([fe, hist.loc[df.index]], axis=1)

fe["encounter_id"] = df["encounter_id"].values
fe["patient_nbr"] = df["patient_nbr"].values
fe["y"] = df["y"].values
for c in ["race", "gender", "age", "admission_type_id", "discharge_disposition_id", "admission_source_id",
          "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"]:
    fe[c] = df[c].fillna("MISSING").astype(str).values

fe["int_dc_diag1"] = fe["discharge_disposition_id"] + "_" + fe["diag_1_grp"]
fe["int_dc_inp"] = fe["discharge_disposition_id"] + "_" + fe["has_prior_inpatient"].astype(int).astype(str)
fe["int_diag1_age"] = fe["diag_1_grp"] + "_" + fe["age"]
fe["int_spec_diag1"] = fe["medical_specialty"] + "_" + fe["diag_1_grp"]
fe["int_src_type"] = fe["admission_source_id"] + "_" + fe["admission_type_id"]

fe_idx = fe.set_index("encounter_id")
fe_tr = fe_idx.loc[tr_ord].reset_index()
fe_va = fe_idx.loc[va_ord].reset_index()
fe_te = fe_idx.loc[te_ord].reset_index()
y_tr, y_va, y_te = fe_tr["y"].values, fe_va["y"].values, fe_te["y"].values
g_tr = fe_tr["patient_nbr"].values

# OOF smoothed target encoding fit strictly on train
te_cols = ["discharge_disposition_id", "admission_source_id", "admission_type_id",
           "medical_specialty", "payer_code", "diag_1", "diag_2", "diag_3",
           "diag_1_grp", "diag_2_grp", "diag_3_grp",
           "int_dc_diag1", "int_dc_inp", "int_diag1_age", "int_spec_diag1", "int_src_type"]
global_mean = y_tr.mean()
smooth = 30.0
te_tr, te_va, te_te = pd.DataFrame(index=fe_tr.index), pd.DataFrame(index=fe_va.index), pd.DataFrame(index=fe_te.index)
gkf = GroupKFold(n_splits=5)
for c in te_cols:
    s_tr, s_va, s_te = fe_tr[c], fe_va[c], fe_te[c]
    oof = np.full(len(y_tr), global_mean, dtype=float)
    for itr, iva in gkf.split(s_tr, y_tr, g_tr):
        st = pd.DataFrame({"k": s_tr.iloc[itr].values, "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "mean"])
        enc = (st["count"] * st["mean"] + smooth * global_mean) / (st["count"] + smooth)
        oof[iva] = s_tr.iloc[iva].map(enc).fillna(global_mean).values
    st_f = pd.DataFrame({"k": s_tr.values, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
    enc_f = (st_f["count"] * st_f["mean"] + smooth * global_mean) / (st_f["count"] + smooth)
    te_tr[f"te_{c}"] = oof
    te_va[f"te_{c}"] = s_va.map(enc_f).fillna(global_mean).values
    te_te[f"te_{c}"] = s_te.map(enc_f).fillna(global_mean).values

drop_raw = set(["encounter_id", "patient_nbr", "y", "race", "gender", "age", "admission_type_id",
                "discharge_disposition_id", "admission_source_id", "payer_code", "medical_specialty",
                "diag_1", "diag_2", "diag_3", "diag_1_grp", "diag_2_grp", "diag_3_grp",
                "int_dc_diag1", "int_dc_inp", "int_diag1_age", "int_spec_diag1", "int_src_type"])
num_cols = [c for c in fe_tr.columns if c not in drop_raw]

X_num_tr = pd.concat([fe_tr[num_cols], te_tr], axis=1).replace([np.inf, -np.inf], np.nan).fillna(-1.0)
X_num_va = pd.concat([fe_va[num_cols], te_va], axis=1).replace([np.inf, -np.inf], np.nan).fillna(-1.0)
X_num_te = pd.concat([fe_te[num_cols], te_te], axis=1).replace([np.inf, -np.inf], np.nan).fillna(-1.0)

Xsp_tr = sp.hstack([sp.load_npz("data/processed/diabetes/X_train.npz"), sp.csr_matrix(X_num_tr.values)]).tocsr()
Xsp_va = sp.hstack([sp.load_npz("data/processed/diabetes/X_validation.npz"), sp.csr_matrix(X_num_va.values)]).tocsr()
Xsp_te = sp.hstack([sp.load_npz("data/processed/diabetes/X_test.npz"), sp.csr_matrix(X_num_te.values)]).tocsr()

# Fit locked Round 2 models
m_lgb1 = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.02, num_leaves=31, min_child_samples=60,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_alpha=1.0, reg_lambda=10.0,
                            random_state=42, verbose=-1).fit(Xsp_tr, y_tr)
m_lgb2 = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.02, num_leaves=15, min_child_samples=80,
                            extra_trees=True, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                            reg_alpha=2.0, reg_lambda=15.0, random_state=101, verbose=-1).fit(Xsp_tr, y_tr)
m_ng = NGBClassifier(Base=DecisionTreeRegressor(max_depth=4, min_samples_leaf=30, random_state=42),
                     n_estimators=220, learning_rate=0.03, minibatch_frac=0.5, verbose=False, random_state=42).fit(X_num_tr.values, y_tr)
cb_cats = ["race", "gender", "discharge_disposition_id", "admission_source_id", "medical_specialty",
           "diag_1_grp", "diag_2_grp", "diag_3_grp"]
m_cb = CatBoostClassifier(iterations=1000, learning_rate=0.025, depth=6, l2_leaf_reg=12,
                          cat_features=cb_cats, random_seed=42, verbose=0).fit(pd.concat([X_num_tr, fe_tr[cb_cats]], axis=1), y_tr)
m_hgb = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.03, max_leaf_nodes=31,
                                       min_samples_leaf=60, l2_regularization=10.0, random_state=42).fit(X_num_tr.values, y_tr)

pv_lgb1, pt_lgb1 = m_lgb1.predict_proba(Xsp_va)[:, 1], m_lgb1.predict_proba(Xsp_te)[:, 1]
pv_lgb2, pt_lgb2 = m_lgb2.predict_proba(Xsp_va)[:, 1], m_lgb2.predict_proba(Xsp_te)[:, 1]
pv_ng, pt_ng = m_ng.predict_proba(X_num_va.values)[:, 1], m_ng.predict_proba(X_num_te.values)[:, 1]
pv_cb = m_cb.predict_proba(pd.concat([X_num_va, fe_va[cb_cats]], axis=1))[:, 1]
pt_cb = m_cb.predict_proba(pd.concat([X_num_te, fe_te[cb_cats]], axis=1))[:, 1]
pv_hgb, pt_hgb = m_hgb.predict_proba(X_num_va.values)[:, 1], m_hgb.predict_proba(X_num_te.values)[:, 1]

models_probs = {
    "LightGBM (FE2+TE2)": (pv_lgb1, pt_lgb1),
    "NGBoost (noSVD+FE2+TE2)": (pv_ng, pt_ng),
    "CatBoost (FE2+TE2+cats)": (pv_cb, pt_cb),
    "Blend (LGB+NGB)": (0.35 * pv_lgb1 + 0.30 * pv_lgb2 + 0.35 * pv_ng, 0.35 * pt_lgb1 + 0.30 * pt_lgb2 + 0.35 * pt_ng),
    "Ensemble (LGB+CB+NGB+HGB)": (0.25 * pv_lgb1 + 0.20 * pv_lgb2 + 0.30 * pv_cb + 0.15 * pv_ng + 0.10 * pv_hgb,
                                  0.25 * pt_lgb1 + 0.20 * pt_lgb2 + 0.30 * pt_cb + 0.15 * pt_ng + 0.10 * pt_hgb),
}

def calc(yt, p, thr):
    pred = p >= thr
    pr, rc, f1, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yt, pred).ravel()
    return dict(accuracy=float(accuracy_score(yt, pred)), precision=float(pr), recall=float(rc), f1=float(f1),
                roc_auc=float(roc_auc_score(yt, p)), ap=float(average_precision_score(yt, p)),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

out = {"splits": {"train": [len(y_tr), int(y_tr.sum())], "val": [len(y_va), int(y_va.sum())], "test": [len(y_te), int(y_te.sum())]}, "models": {}}
print("=== LOCKED UCI TEST EVALUATION (thresholds from validation only) ===", flush=True)
for name, (pv, pt) in models_probs.items():
    thr = float(max(np.linspace(0.05, 0.50, 91),
                    key=lambda t: precision_recall_fscore_support(y_va, pv >= t, average="binary", zero_division=0)[2]))
    rv, rt = calc(y_va, pv, thr), calc(y_te, pt, thr)
    out["models"][name] = dict(threshold=thr, val=rv, test=rt)
    print(f"{name:26s} thr={thr:.3f} | VAL F1={rv['f1']:.4f} AUC={rv['roc_auc']:.4f} | "
          f"TEST Acc={rt['accuracy']:.4f} P={rt['precision']:.4f} R={rt['recall']:.4f} F1={rt['f1']:.4f} AUC={rt['roc_auc']:.4f} AP={rt['ap']:.4f}", flush=True)

json.dump(out, open("results/uci_boost2_test.json", "w"), indent=1)
print(f"Done in {time.time()-t0:.1f}s", flush=True)
