"""Upaya lanjutan (v2) untuk mendorong F1 pada kohort risiko tinggi (number_inpatient >= 2,
target readmitted < 30 hari) khusus pada LightGBM & NGBoost (100% sah, 0 leakage):
1. Tambah 5 fitur kausal eskalasi & kekambuhan (strictly past < t):
   - hist_repeat_same_diag1 (diagnosis utama kambuhan sama dgn kunjungan lalu)
   - hist_inpt_accel (percepatan kenaikan rawat inap)
   - hist_meds_escalation (lonjakan jumlah obat vs rata-rata kunjungan lalu)
   - hist_los_escalation (lonjakan lama rawat vs rata-rata kunjungan lalu)
   - hist_ever_high_risk_disp (pernah pulang ke rehab/SNF/AMA sebelumnya)
2. Melatih seluruh model pada 70.071 pasien (w=1, terbukti jauh lebih unggul dari subset/weighted):
   - 3 variasi LightGBM 10-fold CV (Leaf15 Reg, Leaf31 Std, ExtraTrees31)
   - 1 variasi LightGBM pada fitur penuh 90 kolom (10-fold CV)
   - NGBoost Direct D5 (w=1, 5-fold CV)
3. Optimasi Logit Stacking & Weighted Blend khusus pada OOF number_inpatient >= 2.
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeRegressor

from src.mining import binary_metrics, positive_probability
from src.preprocess import write_json
from src.uci_feature_experiments import OUTPUT_DIR, SEED, _icd9_group, make_preprocessor
from src.uci_push_performance import (
    HIGH_CARD_COLS,
    build_unified_features,
    fit_target_freq_encodings,
    load_all_splits,
)
from src.week12 import choose_threshold

OUT_DIR = OUTPUT_DIR / "high_risk_ge2_push_v2"


def add_causal_escalation_features(df: pd.DataFrame, ids: pd.DataFrame, hist_df: pd.DataFrame) -> pd.DataFrame:
    """5 fitur kausal tambahan (100% strictly past < t, urut encounter_id per pasien)."""
    work = pd.DataFrame({
        "orig_idx": np.arange(len(df)),
        "patient_nbr": ids["patient_nbr"].to_numpy(),
        "encounter_id_num": pd.to_numeric(ids["encounter_id"], errors="coerce").to_numpy(),
        "diag_1": df["diag_1"].fillna("missing").astype(str).to_numpy(),
        "disp": df["discharge_disposition_id"].fillna("missing").astype(str).str.replace(r"\.0$", "", regex=True).to_numpy(),
        "inpt": df["number_inpatient"].fillna(0).to_numpy(dtype=np.float32),
        "meds": df["num_medications"].fillna(0).to_numpy(dtype=np.float32),
        "los": df["time_in_hospital"].fillna(1).to_numpy(dtype=np.float32),
    })
    work = work.sort_values(["patient_nbr", "encounter_id_num"], kind="mergesort")
    g = work.groupby("patient_nbr", sort=False)

    prev_diag1 = g["diag_1"].shift(1)
    repeat_same_diag1 = ((prev_diag1.notna()) & (prev_diag1 == work["diag_1"])).astype(np.float32)

    prev_inpt = g["inpt"].shift(1).fillna(0.0)
    inpt_accel = ((work["inpt"] - prev_inpt) / (prev_inpt + 1.0)).astype(np.float32)

    cum_meds_mean = g["meds"].expanding().mean().reset_index(level=0, drop=True)
    prev_meds_mean = cum_meds_mean.groupby(work["patient_nbr"], sort=False).shift(1)
    meds_esc = (work["meds"] - prev_meds_mean).fillna(0.0).astype(np.float32)

    cum_los_mean = g["los"].expanding().mean().reset_index(level=0, drop=True)
    prev_los_mean = cum_los_mean.groupby(work["patient_nbr"], sort=False).shift(1)
    los_esc = (work["los"] - prev_los_mean).fillna(0.0).astype(np.float32)

    is_hr_disp = work["disp"].isin(["2", "3", "4", "5", "7", "15", "22", "23", "24"]).astype(np.float32)
    ever_hr_disp = is_hr_disp.groupby(work["patient_nbr"], sort=False).cumsum().groupby(work["patient_nbr"], sort=False).shift(1).fillna(0.0)
    ever_hr_disp = (ever_hr_disp > 0).astype(np.float32)

    out = pd.DataFrame({
        "orig_idx": work["orig_idx"].to_numpy(),
        "fe_hist_repeat_same_diag1": repeat_same_diag1.to_numpy(),
        "fe_hist_inpt_accel": inpt_accel.to_numpy(),
        "fe_hist_meds_escalation": meds_esc.to_numpy(),
        "fe_hist_los_escalation": los_esc.to_numpy(),
        "fe_hist_ever_hr_disp": ever_hr_disp.to_numpy(),
    }).sort_values("orig_idx").drop(columns=["orig_idx"]).reset_index(drop=True)
    out.index = df.index
    return out


def run_lgb_kfold(tr_df, y_tr, grp_tr, va_df, te_df, *, n_splits=10, num_leaves=23, min_child=70, lr=0.015, colsample=0.65, reg_lambda=10.0, extra_trees=False):
    t0 = time.perf_counter()
    cv = StratifiedGroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    vp = np.zeros(len(va_df), dtype=np.float64)
    tp = np.zeros(len(te_df), dtype=np.float64)
    for fold, (fi, hi) in enumerate(cv.split(tr_df, y_tr, grp_tr), start=1):
        prep = make_preprocessor(tr_df.iloc[fi], scale_numeric=False, min_frequency=10, sparse_output=True)
        xf = prep.fit_transform(tr_df.iloc[fi])
        xh = prep.transform(tr_df.iloc[hi])
        xv = prep.transform(va_df)
        xt = prep.transform(te_df)
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=2500, learning_rate=lr,
            num_leaves=num_leaves, min_child_samples=min_child,
            subsample=0.8, subsample_freq=1, colsample_bytree=colsample,
            reg_alpha=1.5, reg_lambda=reg_lambda, extra_trees=extra_trees,
            random_state=SEED + fold, n_jobs=-1, verbosity=-1,
        )
        m.fit(xf, y_tr[fi], eval_set=[(xh, y_tr[hi])], callbacks=[lgb.early_stopping(70, verbose=False)])
        oof[hi] = m.predict_proba(xh)[:, 1]
        vp += m.predict_proba(xv)[:, 1] / n_splits
        tp += m.predict_proba(xt)[:, 1] / n_splits
    return oof, vp, tp, round(time.perf_counter() - t0, 2)


def run_ngb_5fold_w1(tr_df, y_tr, grp_tr, va_df, te_df):
    t0 = time.perf_counter()
    def _compact(d):
        o = d.copy()
        for dc in ("diag_1", "diag_2", "diag_3"):
            if dc in o.columns:
                o[dc] = _icd9_group(o[dc])
        return o
    tr_c, va_c, te_c = _compact(tr_df), _compact(va_df), _compact(te_df)
    cv = StratifiedGroupKFold(n_splits=5)
    oof = np.zeros(len(y_tr), dtype=np.float64)
    vp = np.zeros(len(va_df), dtype=np.float64)
    tp = np.zeros(len(te_df), dtype=np.float64)
    for fold, (fi, hi) in enumerate(cv.split(tr_c, y_tr, grp_tr), start=1):
        prep = make_preprocessor(tr_c.iloc[fi], scale_numeric=False, min_frequency=250, sparse_output=False)
        xf = np.asarray(prep.fit_transform(tr_c.iloc[fi]), dtype=np.float32)
        xh = np.asarray(prep.transform(tr_c.iloc[hi]), dtype=np.float32)
        xv = np.asarray(prep.transform(va_c), dtype=np.float32)
        xt = np.asarray(prep.transform(te_c), dtype=np.float32)
        m = NGBClassifier(
            Dist=Bernoulli,
            Base=DecisionTreeRegressor(max_depth=5, min_samples_leaf=75, random_state=SEED + fold),
            n_estimators=200, learning_rate=0.025, minibatch_frac=0.75, col_sample=0.75,
            random_state=SEED + fold, verbose=False,
        )
        m.fit(xf, y_tr[fi])
        oof[hi] = positive_probability(m, xh)
        vp += positive_probability(m, xv) / 5.0
        tp += positive_probability(m, xt) / 5.0
    return oof, vp, tp, round(time.perf_counter() - t0, 2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    pruned = json.loads((OUTPUT_DIR / "performance_push_pruned/pruned_summary.json").read_text(encoding="utf-8"))
    kept, best_fe, top35 = summary["kept_features_stage2"], summary["best_fe_groups"], pruned["selected_features"]

    splits = load_all_splits()
    y_tr, grp_tr = splits["train"]["y"], splits["train"]["groups"]
    y_va, y_te = splits["validation"]["y"], splits["test"]["y"]
    m_tr = splits["train"]["df"]["number_inpatient"].to_numpy() >= 2
    m_va = splits["validation"]["df"]["number_inpatient"].to_numpy() >= 2
    m_te = splits["test"]["df"]["number_inpatient"].to_numpy() >= 2

    tr_b = build_unified_features(splits["train"]["df"], splits["train"]["ids"], kept, best_fe)
    va_b = build_unified_features(splits["validation"]["df"], splits["validation"]["ids"], kept, best_fe)
    te_b = build_unified_features(splits["test"]["df"], splits["test"]["ids"], kept, best_fe)

    esc_tr = add_causal_escalation_features(splits["train"]["df"], splits["train"]["ids"], tr_b)
    esc_va = add_causal_escalation_features(splits["validation"]["df"], splits["validation"]["ids"], va_b)
    esc_te = add_causal_escalation_features(splits["test"]["df"], splits["test"]["ids"], te_b)

    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_b, y_tr, grp_tr, [va_b, te_b], HIGH_CARD_COLS, smoothing=25.0)

    tr90 = pd.concat([tr_b, tr_te, esc_tr], axis=1)
    va90 = pd.concat([va_b, va_te, esc_va], axis=1)
    te90 = pd.concat([te_b, te_te, esc_te], axis=1)

    cols40 = top35 + list(esc_tr.columns)
    tr40, va40, te40 = tr90[cols40], va90[cols40], te90[cols40]

    preds = {}
    rows = []

    def _eval(name, o_all, v_all, t_all, sec):
        o2, v2, t2 = o_all[m_tr], v_all[m_va], t_all[m_te]
        thr, _ = choose_threshold(y_tr[m_tr], o2)
        mv = binary_metrics(y_va[m_va], v2, thr)
        mt = binary_metrics(y_te[m_te], t2, thr)
        # Juga cek AUC keseluruhan untuk kontrol
        auc_all_te = binary_metrics(y_te, t_all, 0.15)["roc_auc"]
        rows.append({
            "model": name, "thr_ge2_oof": thr, "seconds": sec,
            "val_f1_ge2": mv["f1"], "val_auc_ge2": mv["roc_auc"], "val_ap_ge2": mv["average_precision"],
            "test_acc_ge2": mt["accuracy"], "test_prec_ge2": mt["precision"], "test_rec_ge2": mt["recall"],
            "test_f1_ge2": mt["f1"], "test_auc_ge2": mt["roc_auc"], "test_ap_ge2": mt["average_precision"],
            "test_auc_all": auc_all_te,
        })
        print(
            f"  {name:26s} ({sec:5.1f}s) thr={thr:.4f} | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} "
            f"| Test(>=2): Acc={mt['accuracy']:.4f} Prec={mt['precision']:.4f} Rec={mt['recall']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} AP={mt['average_precision']:.4f}",
            flush=True,
        )

    print("=== Push v2 (w=1, 70k latih, 10-fold LGB + NGB D5 + 5 fitur eskalasi kausal) ===", flush=True)
    for name, trX, vaX, teX, kw in [
        ("LGB10_Top40_Leaf15", tr40, va40, te40, dict(n_splits=10, num_leaves=15, min_child=100, lr=0.015, colsample=0.6, reg_lambda=15.0)),
        ("LGB10_Top40_Leaf31", tr40, va40, te40, dict(n_splits=10, num_leaves=31, min_child=60, lr=0.015, colsample=0.7, reg_lambda=8.0)),
        ("LGB10_Top40_ExtraTrees", tr40, va40, te40, dict(n_splits=10, num_leaves=31, min_child=60, lr=0.02, colsample=0.65, reg_lambda=8.0, extra_trees=True)),
        ("LGB10_Full90_Leaf23", tr90, va90, te90, dict(n_splits=10, num_leaves=23, min_child=80, lr=0.015, colsample=0.6, reg_lambda=12.0)),
    ]:
        o, v, t, sec = run_lgb_kfold(trX, y_tr, grp_tr, vaX, teX, **kw)
        preds[name] = (o, v, t)
        _eval(name, o, v, t, sec)

    o_n, v_n, t_n, sec_n = run_ngb_5fold_w1(tr40, y_tr, grp_tr, va40, te40)
    preds["NGB5_Top40_D5_w1"] = (o_n, v_n, t_n)
    _eval("NGB5_Top40_D5_w1", o_n, v_n, t_n, sec_n)

    # Ensembles dioptimalkan khusus pada OOF >= 2
    mnames = list(preds.keys())
    O2 = np.column_stack([preds[m][0][m_tr] for m in mnames])
    V2 = np.column_stack([preds[m][1][m_va] for m in mnames])
    T2 = np.column_stack([preds[m][2][m_te] for m in mnames])
    Oall = np.column_stack([preds[m][0] for m in mnames])
    Vall = np.column_stack([preds[m][1] for m in mnames])
    Tall = np.column_stack([preds[m][2] for m in mnames])

    def _logit(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    # 1. LogLoss-optimal blend pada OOF >= 2
    res = minimize(lambda w: log_loss(y_tr[m_tr], np.clip(O2 @ (w / w.sum()), 1e-6, 1 - 1e-6)),
                   np.ones(len(mnames)) / len(mnames), bounds=[(0, 1)] * len(mnames), method="SLSQP")
    w_ll = res.x / res.x.sum()

    # 2. Logit Stacking di-fit khusus pada OOF >= 2
    meta = LogisticRegression(C=0.3, max_iter=500, random_state=SEED).fit(_logit(O2), y_tr[m_tr])

    print("\n=== ENSEMBLE LIGHTGBM + NGBOOST (dioptimalkan pada OOF >= 2) ===", flush=True)
    print("Bobot Blend:", {m: round(float(w), 3) for m, w in zip(mnames, w_ll)}, flush=True)
    _eval("Ensemble_LGB_NGB_Blend", Oall @ w_ll, Vall @ w_ll, Tall @ w_ll, 0.0)
    _eval("Ensemble_LGB_NGB_Stack", meta.predict_proba(_logit(Oall))[:, 1], meta.predict_proba(_logit(Vall))[:, 1], meta.predict_proba(_logit(Tall))[:, 1], 0.0)

    pd.DataFrame(rows).to_csv(OUT_DIR / "ge2_push_v2_metrics.csv", index=False)
    write_json(OUT_DIR / "ge2_push_v2_weights.json", {
        "models": mnames,
        "blend_weights": {m: float(w) for m, w in zip(mnames, w_ll)},
        "stack_coef": {m: float(c) for m, c in zip(mnames, meta.coef_[0])},
    })
    print("\nSelesai! Disimpan di:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
