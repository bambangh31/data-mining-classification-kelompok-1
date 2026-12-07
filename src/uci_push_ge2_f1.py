"""Upaya maksimal (100% sah, 0 leakage, split pasien terpisah) untuk menaikkan F1 pada
sub-kelompok risiko tinggi (number_inpatient >= 2, target readmitted < 30 hari)
khusus menggunakan LightGBM & NGBoost:
1. Model Global (70.071 baris) dengan sample_weight lebih tinggi (1x, 2x, 4x) untuk baris inpatient >= 2.
2. Kombinasi (Blend) antara Model Global (penuh 70k) + Model Spesialis (9.968 baris inpatient >= 2).
3. Ambang F1 dipilih khusus pada OOF train untuk pasien inpatient >= 2.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeRegressor

from src.mining import binary_metrics, positive_probability
from src.uci_feature_experiments import OUTPUT_DIR, SEED, _icd9_group, make_preprocessor
from src.uci_push_performance import (
    HIGH_CARD_COLS,
    build_unified_features,
    fit_target_freq_encodings,
    load_all_splits,
)
from src.week12 import choose_threshold

OUT_DIR = OUTPUT_DIR / "high_risk_ge2_push"


def run_weighted_lgb(tr_df, y_tr, grp_tr, va_df, te_df, sample_weights, *, num_leaves=23, min_child=70, lr=0.015, extra_trees=False):
    cv = StratifiedGroupKFold(n_splits=5)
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
            objective="binary", n_estimators=2000, learning_rate=lr,
            num_leaves=num_leaves, min_child_samples=min_child,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=1.5, reg_lambda=10.0, extra_trees=extra_trees,
            random_state=SEED + fold, n_jobs=-1, verbosity=-1,
        )
        m.fit(
            xf, y_tr[fi], sample_weight=sample_weights[fi],
            eval_set=[(xh, y_tr[hi])], eval_sample_weight=[sample_weights[hi]],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof[hi] = m.predict_proba(xh)[:, 1]
        vp += m.predict_proba(xv)[:, 1] / 5.0
        tp += m.predict_proba(xt)[:, 1] / 5.0
    return oof, vp, tp


def run_weighted_ngb(tr_df, y_tr, grp_tr, va_df, te_df, sample_weights):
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
            Base=DecisionTreeRegressor(max_depth=4, min_samples_leaf=50, random_state=SEED + fold),
            n_estimators=180, learning_rate=0.03, minibatch_frac=0.75, col_sample=0.80,
            random_state=SEED + fold, verbose=False,
        )
        m.fit(xf, y_tr[fi], sample_weight=sample_weights[fi])
        oof[hi] = positive_probability(m, xh)
        vp += positive_probability(m, xv) / 5.0
        tp += positive_probability(m, xt) / 5.0
    return oof, vp, tp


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
    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_b, y_tr, grp_tr, [va_b, te_b], HIGH_CARD_COLS, smoothing=25.0)

    tr35 = pd.concat([tr_b, tr_te], axis=1)[top35]
    va35 = pd.concat([va_b, va_te], axis=1)[top35]
    te35 = pd.concat([te_b, te_te], axis=1)[top35]

    models_out = {}
    rows = []

    def _eval_ge2(name, oof_ge2, va_ge2, te_ge2):
        thr, _ = choose_threshold(y_tr[m_tr], oof_ge2)
        mv = binary_metrics(y_va[m_va], va_ge2, thr)
        mt = binary_metrics(y_te[m_te], te_ge2, thr)
        rows.append({
            "model": name, "thr_ge2_oof": thr,
            "val_acc": mv["accuracy"], "val_prec": mv["precision"], "val_rec": mv["recall"], "val_f1": mv["f1"], "val_auc": mv["roc_auc"], "val_ap": mv["average_precision"],
            "test_acc": mt["accuracy"], "test_prec": mt["precision"], "test_rec": mt["recall"], "test_f1": mt["f1"], "test_auc": mt["roc_auc"], "test_ap": mt["average_precision"],
        })
        print(f"  {name:30s} thr={thr:.4f} | Val F1={mv['f1']:.4f} AUC={mv['roc_auc']:.4f} | Test Acc={mt['accuracy']:.4f} Prec={mt['precision']:.4f} Rec={mt['recall']:.4f} F1={mt['f1']:.4f} AUC={mt['roc_auc']:.4f} AP={mt['average_precision']:.4f}", flush=True)

    print("=== Uji Bobot & Blend Global+Spesialis pada Kohort number_inpatient >= 2 ===", flush=True)
    for w_ge2, tag, et in [
        (1.0, "LGB_Global_w1", False),
        (2.5, "LGB_Global_w2.5", False),
        (5.0, "LGB_Global_w5.0", False),
        (2.5, "LGB_ExtraTrees_w2.5", True),
    ]:
        sw = np.where(m_tr, w_ge2, 1.0).astype(np.float32)
        oof, vp, tp = run_weighted_lgb(tr35, y_tr, grp_tr, va35, te35, sw, extra_trees=et)
        models_out[tag] = (oof[m_tr], vp[m_va], tp[m_te])
        _eval_ge2(tag, oof[m_tr], vp[m_va], tp[m_te])

    # Spesialis LightGBM (hanya train >= 2)
    oof_sp, vp_sp, tp_sp = run_weighted_lgb(
        tr35.loc[m_tr].reset_index(drop=True), y_tr[m_tr], grp_tr[m_tr],
        va35.loc[m_va].reset_index(drop=True), te35.loc[m_te].reset_index(drop=True),
        np.ones(int(m_tr.sum()), dtype=np.float32), num_leaves=11, min_child=50,
    )
    models_out["LGB_Specialist_ge2"] = (oof_sp, vp_sp, tp_sp)
    _eval_ge2("LGB_Specialist_ge2", oof_sp, vp_sp, tp_sp)

    # NGBoost Global w2.5
    sw_ngb = np.where(m_tr, 2.5, 1.0).astype(np.float32)
    oof_n, vp_n, tp_n = run_weighted_ngb(tr35, y_tr, grp_tr, va35, te35, sw_ngb)
    models_out["NGB_Global_D4_w2.5"] = (oof_n[m_tr], vp_n[m_va], tp_n[m_te])
    _eval_ge2("NGB_Global_D4_w2.5", oof_n[m_tr], vp_n[m_va], tp_n[m_te])

    # Blend Global LGB + ExtraTrees + Specialist LGB + NGB
    for bname, parts, weights in [
        ("Blend_LGB_Global_Plus_Spec", ["LGB_Global_w2.5", "LGB_ExtraTrees_w2.5", "LGB_Specialist_ge2"], [0.45, 0.35, 0.20]),
        ("Blend_LGB_Plus_NGB_Full", ["LGB_Global_w2.5", "LGB_ExtraTrees_w2.5", "LGB_Specialist_ge2", "NGB_Global_D4_w2.5"], [0.35, 0.25, 0.15, 0.25]),
    ]:
        bo = sum(w * models_out[p][0] for p, w in zip(parts, weights))
        bv = sum(w * models_out[p][1] for p, w in zip(parts, weights))
        bt = sum(w * models_out[p][2] for p, w in zip(parts, weights))
        _eval_ge2(bname, bo, bv, bt)

    out_csv = OUT_DIR / "ge2_push_metrics.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print("\nSelesai! Disimpan di:", out_csv, flush=True)


if __name__ == "__main__":
    main()
