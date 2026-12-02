"""Validation-only comparison on UCI Diabetes with alternative binary target:
y = 1 if readmitted in ('<30', '>30') else 0 ('NO').
Uses the exact same patient-grouped train/validation split (zero patient overlap; test untouched).
All target encodings and thresholds are fit strictly on train/val without leakage.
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
tr_ord = pd.read_csv("data/processed/diabetes/ids_train.csv")["encounter_id"].values
va_ord = pd.read_csv("data/processed/diabetes/ids_validation.csv")["encounter_id"].values
df = df[df.encounter_id.isin(set(tr_ord) | set(va_ord))].copy()
df["y"] = (df.readmitted != "NO").astype(int)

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
fe["diabetes_med_flag"] = (df["diabetesMed"] == "Yes").astype(float)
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

fe["encounter_id"] = df["encounter_id"].values
fe["patient_nbr"] = df["patient_nbr"].values
fe["y"] = df["y"].values
for c in ["race", "gender", "admission_type_id", "discharge_disposition_id", "admission_source_id",
          "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"]:
    fe[c] = df[c].fillna("MISSING").astype(str).values

fe_idx = fe.set_index("encounter_id")
fe_tr = fe_idx.loc[tr_ord].reset_index()
fe_va = fe_idx.loc[va_ord].reset_index()
y_tr, y_va = fe_tr["y"].values, fe_va["y"].values
g_tr = fe_tr["patient_nbr"].values

print(f"Any-readmission target: train pos={y_tr.mean():.4f} ({y_tr.sum()}/{len(y_tr)}), val pos={y_va.mean():.4f} ({y_va.sum()}/{len(y_va)})", flush=True)

te_cols = ["discharge_disposition_id", "admission_source_id", "admission_type_id",
           "medical_specialty", "payer_code", "diag_1", "diag_2", "diag_3",
           "diag_1_grp", "diag_2_grp", "diag_3_grp"]
gm = y_tr.mean()
te_tr, te_va = pd.DataFrame(index=fe_tr.index), pd.DataFrame(index=fe_va.index)
gkf = GroupKFold(n_splits=5)
for c in te_cols:
    s_tr, s_va = fe_tr[c], fe_va[c]
    oof = np.full(len(y_tr), gm, dtype=float)
    for itr, iva in gkf.split(s_tr, y_tr, g_tr):
        st = pd.DataFrame({"k": s_tr.iloc[itr].values, "y": y_tr[itr]}).groupby("k")["y"].agg(["count", "mean"])
        enc = (st["count"] * st["mean"] + 30.0 * gm) / (st["count"] + 30.0)
        oof[iva] = s_tr.iloc[iva].map(enc).fillna(gm).values
    st_f = pd.DataFrame({"k": s_tr.values, "y": y_tr}).groupby("k")["y"].agg(["count", "mean"])
    enc_f = (st_f["count"] * st_f["mean"] + 30.0 * gm) / (st_f["count"] + 30.0)
    te_tr[f"te_{c}"] = oof
    te_va[f"te_{c}"] = s_va.map(enc_f).fillna(gm).values

drop_raw = set(["encounter_id", "patient_nbr", "y", "race", "gender"] + te_cols)
num_cols = [c for c in fe_tr.columns if c not in drop_raw]
X_num_tr = pd.concat([fe_tr[num_cols], te_tr], axis=1).replace([np.inf, -np.inf], np.nan).fillna(-1.0)
X_num_va = pd.concat([fe_va[num_cols], te_va], axis=1).replace([np.inf, -np.inf], np.nan).fillna(-1.0)

Xsp_tr = sp.hstack([sp.load_npz("data/processed/diabetes/X_train.npz"), sp.csr_matrix(X_num_tr.values)]).tocsr()
Xsp_va = sp.hstack([sp.load_npz("data/processed/diabetes/X_validation.npz"), sp.csr_matrix(X_num_va.values)]).tocsr()

def eval_p(name, pv):
    auc = roc_auc_score(y_va, pv)
    ap = average_precision_score(y_va, pv)
    # Report both thr=0.5 and F1-optimal thr
    p5, r5, f5, _ = precision_recall_fscore_support(y_va, pv >= 0.5, average="binary", zero_division=0)
    a5 = accuracy_score(y_va, pv >= 0.5)
    best = max(np.linspace(0.20, 0.70, 101),
               key=lambda t: precision_recall_fscore_support(y_va, pv >= t, average="binary", zero_division=0)[2])
    pr, rc, f1, _ = precision_recall_fscore_support(y_va, pv >= best, average="binary", zero_division=0)
    acc = accuracy_score(y_va, pv >= best)
    print(f"{name:22s} | @0.50: Acc={a5:.4f} P={p5:.4f} R={r5:.4f} F1={f5:.4f} | @opt({best:.2f}): Acc={acc:.4f} P={pr:.4f} R={rc:.4f} F1={f1:.4f} | AUC={auc:.4f}", flush=True)
    return dict(at_050=dict(accuracy=float(a5), precision=float(p5), recall=float(r5), f1=float(f5)),
                at_opt=dict(threshold=float(best), accuracy=float(acc), precision=float(pr), recall=float(rc), f1=float(f1)),
                roc_auc=float(auc), ap=float(ap))

res = {}
m_lgb = lgb.LGBMClassifier(n_estimators=700, learning_rate=0.02, num_leaves=31, min_child_samples=60,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0, random_state=42, verbose=-1).fit(Xsp_tr, y_tr)
p_lgb = m_lgb.predict_proba(Xsp_va)[:, 1]
res["LightGBM"] = eval_p("LightGBM", p_lgb)

m_ng = NGBClassifier(Base=DecisionTreeRegressor(max_depth=4, min_samples_leaf=30, random_state=42),
                     n_estimators=200, learning_rate=0.03, minibatch_frac=0.5, verbose=False, random_state=42).fit(X_num_tr.values, y_tr)
p_ng = m_ng.predict_proba(X_num_va.values)[:, 1]
res["NGBoost"] = eval_p("NGBoost (noSVD)", p_ng)

cb_cats = ["race", "gender", "discharge_disposition_id", "admission_source_id", "medical_specialty", "diag_1_grp", "diag_2_grp", "diag_3_grp"]
m_cb = CatBoostClassifier(iterations=800, learning_rate=0.03, depth=6, l2_leaf_reg=10,
                          cat_features=cb_cats, random_seed=42, verbose=0).fit(pd.concat([X_num_tr, fe_tr[cb_cats]], axis=1), y_tr)
p_cb = m_cb.predict_proba(pd.concat([X_num_va, fe_va[cb_cats]], axis=1))[:, 1]
res["CatBoost"] = eval_p("CatBoost", p_cb)

res["Blend"] = eval_p("Blend (LGB+CB+NGB)", 0.40 * p_lgb + 0.40 * p_cb + 0.20 * p_ng)
json.dump(res, open("results/uci_any_readmission_val.json", "w"), indent=1)
print(f"Done in {time.time()-t0:.1f}s", flush=True)
