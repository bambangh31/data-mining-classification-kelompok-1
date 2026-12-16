"""Benchmark algoritma klasifikasi klasik pada split patient-disjoint UCI Diabetes (Top-35 fitur kausal):
- Decision Tree (CART / Gini)
- Decision Tree (ID3 / Entropy)
- Decision Tree (C4.5 / Gain Ratio)
- Credal Decision Tree (IDM s=1, Imprecise Information Gain)
- Credal C4.5 (IDM s=1, Imprecise Gain Ratio)
- Adaptive Credal C4.5 (Adaptive local IDM s in [1,2], Imprecise Gain Ratio)
- Naive Bayes (GaussianNB)
- K-Nearest Neighbor (kNN)
- Linear Discriminant Analysis (LDA)
- Logistic Regression (LogR)

Seluruh model dilatih pada train (70.071), tuning/seleksi ambang pada validation (15.065),
dan dievaluasi sekali pada set uji terkunci (14.978; kohort >= 2: 2.206) tanpa kebocoran data pasien.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.mining import binary_metrics
from src.uci_feature_experiments import OUTPUT_DIR, SEED, _icd9_group, make_preprocessor
from src.uci_push_performance import (
    HIGH_CARD_COLS,
    build_unified_features,
    fit_target_freq_encodings,
    load_all_splits,
)
from src.week12 import choose_threshold

OUT_DIR = OUTPUT_DIR / "classical_classifiers_benchmark"


def _binary_entropy(p: np.ndarray) -> np.ndarray:
    p_c = np.clip(p, 1e-12, 1.0 - 1e-12)
    return -(p_c * np.log2(p_c) + (1.0 - p_c) * np.log2(1.0 - p_c))


def _idm_max_entropy(n: np.ndarray, n1: np.ndarray, s: float) -> np.ndarray:
    """Exact binary maximum Shannon entropy inside the Imprecise Dirichlet Model credal set."""
    if s <= 0.0:
        p_star = n1 / np.maximum(n, 1.0)
    else:
        denom = n + s
        p_star = np.clip(0.5, n1 / denom, (n1 + s) / denom)
    return _binary_entropy(p_star)


@dataclass
class _Node:
    prob: float
    feature: int = -1
    threshold: float = 0.0
    left: "_Node | None" = None
    right: "_Node | None" = None


class CustomInformationTree:
    """Vectorized binary decision tree supporting C4.5, Credal DT, Credal C4.5, and Adaptive Credal C4.5."""

    def __init__(
        self,
        mode: str = "c45",
        max_depth: int = 7,
        min_samples_leaf: int = 80,
        s_param: float = 1.0,
        n_quantiles: int = 16,
    ):
        self.mode = mode
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.s_param = s_param
        self.n_quantiles = n_quantiles
        self.root_: _Node | None = None
        self.thresholds_: list[np.ndarray] = []

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        self.thresholds_ = []
        qs = np.linspace(0.05, 0.95, self.n_quantiles)
        for j in range(X.shape[1]):
            col = X[:, j]
            uniq = np.unique(col)
            if len(uniq) <= 1:
                self.thresholds_.append(np.array([], dtype=np.float32))
            elif len(uniq) <= self.n_quantiles + 1:
                mids = 0.5 * (uniq[:-1] + uniq[1:])
                self.thresholds_.append(mids.astype(np.float32))
            else:
                cuts = np.unique(np.quantile(col, qs)).astype(np.float32)
                self.thresholds_.append(cuts)
        idx = np.arange(len(y), dtype=np.int32)
        self.root_ = self._build(X, y, idx, depth=0)
        return self

    def _effective_s(self, n: int, n1: float) -> float:
        if self.mode == "c45":
            return 0.0
        if self.mode in ("credal_dt", "credal_c45"):
            return self.s_param
        if self.mode == "adaptive_credal_c45":
            # Adaptive s in [1.0, 2.0]: higher caution on smaller/noisier nodes
            return 1.0 + 1.0 / (1.0 + (n / 500.0))
        raise ValueError(f"Unknown mode: {self.mode}")

    def _build(self, X: np.ndarray, y: np.ndarray, idx: np.ndarray, depth: int) -> _Node:
        n = len(idx)
        n1 = float(y[idx].sum())
        prob = (n1 + 1.0) / (n + 2.0)

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or n1 == 0.0 or n1 == n:
            return _Node(prob=prob)

        s = self._effective_s(n, n1)
        parent_h = float(_idm_max_entropy(np.array([float(n)]), np.array([n1]), s)[0])
        use_ratio = self.mode in ("c45", "credal_c45", "adaptive_credal_c45")

        best_score = 0.0
        best_feat = -1
        best_thr = 0.0

        X_sub = X[idx]
        y_sub = y[idx]

        for j, cuts in enumerate(self.thresholds_):
            if len(cuts) == 0:
                continue
            col = X_sub[:, j]
            # Vectorized evaluation across candidate thresholds
            # left_mask: (n_sub, n_cuts)
            left_mask = col[:, None] <= cuts[None, :]
            n_l = left_mask.sum(axis=0).astype(np.float64)
            n_r = float(n) - n_l
            valid = (n_l >= self.min_samples_leaf) & (n_r >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            cuts_v = cuts[valid]
            n_l_v = n_l[valid]
            n_r_v = n_r[valid]
            n1_l_v = (left_mask[:, valid].T @ y_sub).astype(np.float64)
            n1_r_v = n1 - n1_l_v

            w_l = n_l_v / float(n)
            w_r = n_r_v / float(n)
            h_l = _idm_max_entropy(n_l_v, n1_l_v, s)
            h_r = _idm_max_entropy(n_r_v, n1_r_v, s)
            gain = parent_h - (w_l * h_l + w_r * h_r)

            if use_ratio:
                split_info = _binary_entropy(w_l)
                scores = np.where(gain > 1e-9, gain / np.maximum(split_info, 1e-6), -1.0)
            else:
                scores = gain

            best_local = int(np.argmax(scores))
            if scores[best_local] > best_score:
                best_score = float(scores[best_local])
                best_feat = j
                best_thr = float(cuts_v[best_local])

        if best_feat == -1 or best_score <= 1e-9:
            return _Node(prob=prob)

        left_sel = X_sub[:, best_feat] <= best_thr
        left_node = self._build(X, y, idx[left_sel], depth + 1)
        right_node = self._build(X, y, idx[~left_sel], depth + 1)
        return _Node(prob=prob, feature=best_feat, threshold=best_thr, left=left_node, right=right_node)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        out = np.empty(len(X), dtype=np.float64)

        def _fill(node: _Node, mask_idx: np.ndarray):
            if len(mask_idx) == 0:
                return
            if node.feature == -1 or node.left is None or node.right is None:
                out[mask_idx] = node.prob
                return
            go_left = X[mask_idx, node.feature] <= node.threshold
            _fill(node.left, mask_idx[go_left])
            _fill(node.right, mask_idx[~go_left])

        _fill(self.root_, np.arange(len(X), dtype=np.int32))
        return np.column_stack([1.0 - out, out])


def weighted_f1_at_threshold(y_true: np.ndarray, probs: np.ndarray, thr: float) -> tuple[float, float, float]:
    preds = (probs >= thr).astype(int)
    acc = float((preds == y_true).mean())
    wf1 = float(f1_score(y_true, preds, average="weighted", zero_division=0))
    f1_pos = float(f1_score(y_true, preds, average="binary", zero_division=0))
    return acc, wf1, f1_pos


def choose_best_wf1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    best_thr, best_wf1 = 0.5, -1.0
    for thr in np.linspace(0.05, 0.50, 91):
        _, wf1, _ = weighted_f1_at_threshold(y_val, p_val, float(thr))
        if wf1 > best_wf1:
            best_wf1, best_thr = wf1, float(thr)
    return best_thr


def evaluate_model(name: str, vp: np.ndarray, tp: np.ndarray, y_va: np.ndarray, y_te: np.ndarray,
                   ge2_va: np.ndarray, ge2_te: np.ndarray, sec: float) -> dict:
    thr_f1, _ = choose_threshold(y_va, vp)
    thr_wf1 = choose_best_wf1_threshold(y_va, vp)
    thr_ge2, _ = choose_threshold(y_va[ge2_va], vp[ge2_va])

    mt_f1 = binary_metrics(y_te, tp, thr_f1)
    acc_w, wf1_w, _ = weighted_f1_at_threshold(y_te, tp, thr_wf1)
    ge2_f1 = float(f1_score(y_te[ge2_te], (tp[ge2_te] >= thr_ge2).astype(int), zero_division=0))
    ge2_auc = float(roc_auc_score(y_te[ge2_te], tp[ge2_te]))

    return {
        "model": name,
        "seconds": round(sec, 2),
        "val_auc": round(float(roc_auc_score(y_va, vp)), 4),
        "test_acc_wf1": round(acc_w, 4),
        "test_w_f1": round(wf1_w, 4),
        "test_f1_pos": round(float(mt_f1["f1"]), 4),
        "test_prec_pos": round(float(mt_f1["precision"]), 4),
        "test_rec_pos": round(float(mt_f1["recall"]), 4),
        "test_auc": round(float(mt_f1["roc_auc"]), 4),
        "test_ap": round(float(average_precision_score(y_te, tp)), 4),
        "ge2_test_f1": round(ge2_f1, 4),
        "ge2_test_auc": round(ge2_auc, 4),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    pruned = json.loads((OUTPUT_DIR / "performance_push_pruned/pruned_summary.json").read_text(encoding="utf-8"))
    kept, best_fe, top35 = summary["kept_features_stage2"], summary["best_fe_groups"], pruned["selected_features"]

    splits = load_all_splits()
    y_tr, grp_tr = splits["train"]["y"], splits["train"]["groups"]
    y_va, y_te = splits["validation"]["y"], splits["test"]["y"]

    tr_b = build_unified_features(splits["train"]["df"], splits["train"]["ids"], kept, best_fe)
    va_b = build_unified_features(splits["validation"]["df"], splits["validation"]["ids"], kept, best_fe)
    te_b = build_unified_features(splits["test"]["df"], splits["test"]["ids"], kept, best_fe)
    tr_te, (va_te, te_te) = fit_target_freq_encodings(tr_b, y_tr, grp_tr, [va_b, te_b], HIGH_CARD_COLS, smoothing=25.0)

    tr35 = pd.concat([tr_b, tr_te], axis=1)[top35]
    va35 = pd.concat([va_b, va_te], axis=1)[top35]
    te35 = pd.concat([te_b, te_te], axis=1)[top35]

    ge2_va = (splits["validation"]["df"]["number_inpatient"].to_numpy() >= 2)
    ge2_te = (splits["test"]["df"]["number_inpatient"].to_numpy() >= 2)

    def _compact(d: pd.DataFrame) -> pd.DataFrame:
        o = d.copy()
        for dc in ("diag_1", "diag_2", "diag_3"):
            if dc in o.columns:
                o[dc] = _icd9_group(o[dc])
        return o

    tr_c, va_c, te_c = _compact(tr35), _compact(va35), _compact(te35)

    # Dense scaled matrix (for NB, kNN, LDA, LogR) and unscaled matrix (for Trees)
    prep_scaled = make_preprocessor(tr_c, scale_numeric=True, min_frequency=250, sparse_output=False)
    X_tr_s = np.asarray(prep_scaled.fit_transform(tr_c), dtype=np.float32)
    X_va_s = np.asarray(prep_scaled.transform(va_c), dtype=np.float32)
    X_te_s = np.asarray(prep_scaled.transform(te_c), dtype=np.float32)

    prep_raw = make_preprocessor(tr_c, scale_numeric=False, min_frequency=250, sparse_output=False)
    X_tr_r = np.asarray(prep_raw.fit_transform(tr_c), dtype=np.float32)
    X_va_r = np.asarray(prep_raw.transform(va_c), dtype=np.float32)
    X_te_r = np.asarray(prep_raw.transform(te_c), dtype=np.float32)

    print(f"Matrix shapes: train={X_tr_r.shape}, val={X_va_r.shape}, test={X_te_r.shape}", flush=True)

    rows = []

    # 1. Decision Tree (CART - Gini)
    t0 = time.perf_counter()
    best_cart = None
    for md in (5, 7, 9):
        m = DecisionTreeClassifier(criterion="gini", max_depth=md, min_samples_leaf=80, random_state=SEED)
        m.fit(X_tr_r, y_tr)
        vp = m.predict_proba(X_va_r)[:, 1]
        auc = roc_auc_score(y_va, vp)
        if best_cart is None or auc > best_cart[0]:
            best_cart = (auc, md, vp, m.predict_proba(X_te_r)[:, 1])
    rows.append(evaluate_model(f"DecisionTree_CART (d={best_cart[1]})", best_cart[2], best_cart[3], y_va, y_te, ge2_va, ge2_te, time.perf_counter() - t0))
    print("Done CART:", rows[-1], flush=True)

    # 2. Decision Tree (ID3 - Entropy)
    t0 = time.perf_counter()
    best_id3 = None
    for md in (5, 7, 9):
        m = DecisionTreeClassifier(criterion="entropy", max_depth=md, min_samples_leaf=80, random_state=SEED)
        m.fit(X_tr_r, y_tr)
        vp = m.predict_proba(X_va_r)[:, 1]
        auc = roc_auc_score(y_va, vp)
        if best_id3 is None or auc > best_id3[0]:
            best_id3 = (auc, md, vp, m.predict_proba(X_te_r)[:, 1])
    rows.append(evaluate_model(f"DecisionTree_ID3 (d={best_id3[1]})", best_id3[2], best_id3[3], y_va, y_te, ge2_va, ge2_te, time.perf_counter() - t0))
    print("Done ID3:", rows[-1], flush=True)

    # 3-6. C4.5, Credal DT, Credal C4.5, Adaptive Credal C4.5
    for label, mode in (
        ("DecisionTree_C4.5", "c45"),
        ("Credal_DT (s=1)", "credal_dt"),
        ("Credal_C4.5 (s=1)", "credal_c45"),
        ("Adaptive_Credal_C4.5", "adaptive_credal_c45"),
    ):
        t0 = time.perf_counter()
        best_custom = None
        for md in (6, 8):
            m = CustomInformationTree(mode=mode, max_depth=md, min_samples_leaf=80, s_param=1.0, n_quantiles=16)
            m.fit(X_tr_r, y_tr)
            vp = m.predict_proba(X_va_r)[:, 1]
            auc = roc_auc_score(y_va, vp)
            if best_custom is None or auc > best_custom[0]:
                best_custom = (auc, md, vp, m.predict_proba(X_te_r)[:, 1])
        rows.append(evaluate_model(f"{label} (d={best_custom[1]})", best_custom[2], best_custom[3], y_va, y_te, ge2_va, ge2_te, time.perf_counter() - t0))
        print(f"Done {label}:", rows[-1], flush=True)

    # 7. Naive Bayes (GaussianNB)
    t0 = time.perf_counter()
    best_nb = None
    for vs in (1e-9, 1e-4, 1e-2, 1e-1):
        m = GaussianNB(var_smoothing=vs)
        m.fit(X_tr_s, y_tr)
        vp = m.predict_proba(X_va_s)[:, 1]
        auc = roc_auc_score(y_va, vp)
        if best_nb is None or auc > best_nb[0]:
            best_nb = (auc, vs, vp, m.predict_proba(X_te_s)[:, 1])
    rows.append(evaluate_model(f"NaiveBayes_Gaussian (vs={best_nb[1]})", best_nb[2], best_nb[3], y_va, y_te, ge2_va, ge2_te, time.perf_counter() - t0))
    print("Done NB:", rows[-1], flush=True)

    # 8. K-Nearest Neighbor (kNN)
    t0 = time.perf_counter()
    best_knn = None
    for k in (25, 55, 101):
        m = KNeighborsClassifier(n_neighbors=k, weights="distance", n_jobs=-1)
        m.fit(X_tr_s, y_tr)
        vp = m.predict_proba(X_va_s)[:, 1]
        auc = roc_auc_score(y_va, vp)
        if best_knn is None or auc > best_knn[0]:
            best_knn = (auc, k, vp, m.predict_proba(X_te_s)[:, 1])
    rows.append(evaluate_model(f"kNN (k={best_knn[1]})", best_knn[2], best_knn[3], y_va, y_te, ge2_va, ge2_te, time.perf_counter() - t0))
    print("Done kNN:", rows[-1], flush=True)

    # 9. Linear Discriminant Analysis (LDA)
    t0 = time.perf_counter()
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    lda.fit(X_tr_s, y_tr)
    vp = lda.predict_proba(X_va_s)[:, 1]
    tp = lda.predict_proba(X_te_s)[:, 1]
    rows.append(evaluate_model("LDA (shrinkage=auto)", vp, tp, y_va, y_te, ge2_va, ge2_te, time.perf_counter() - t0))
    print("Done LDA:", rows[-1], flush=True)

    # 10. Logistic Regression (LogR)
    t0 = time.perf_counter()
    lr = LogisticRegression(C=0.2, max_iter=1000, random_state=SEED)
    lr.fit(X_tr_s, y_tr)
    vp = lr.predict_proba(X_va_s)[:, 1]
    tp = lr.predict_proba(X_te_s)[:, 1]
    rows.append(evaluate_model("LogisticRegression (C=0.2)", vp, tp, y_va, y_te, ge2_va, ge2_te, time.perf_counter() - t0))
    print("Done LogR:", rows[-1], flush=True)

    df_res = pd.DataFrame(rows)
    out_csv = OUT_DIR / "metrics.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df_res)} classical models to {out_csv}")
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
