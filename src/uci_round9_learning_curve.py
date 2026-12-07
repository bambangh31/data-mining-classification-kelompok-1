"""Measure the development learning curve for LightGBM FE4 by patient count."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts import uci_round3_pipeline, uci_round4_push
from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_annual_utilization import paired_f1_interval
from src.uci_round5_blend import RESULTS, SEED, SINGLE, historical_cutoff
from src.uci_round8_diagnosis_emergency import load_development

OUTPUT = RESULTS / "round9"
FRACTIONS = (25, 50, 75, 100)


def training_orders(pool, y, patients, seed):
    """Shuffle patients separately by whether they have a positive encounter."""
    ids, inverse = np.unique(patients[pool], return_inverse=True)
    positive = np.bincount(inverse, weights=y[pool]) > 0
    rng = np.random.default_rng(seed)
    return tuple(rng.permutation(ids[positive == target]) for target in (False, True))


def fit_and_score(fe, y, fit, calibration, held, top_k):
    evaluation = np.r_[calibration, held]
    bundle = uci_round4_push.FoldFeatureBundleFE4(top_k_ohe=top_k).fit_transform_pair(
        fe.iloc[fit], y[fit], fe.iloc[evaluation], sparse_only=True,
    )
    scores = uci_round4_push.fit_predict_leafwise(bundle["X_tr_fs"], y[fit], bundle["X_va_fs"])
    if scores.shape != evaluation.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid LightGBM scores")
    return scores[:len(calibration)], scores[len(calibration):]


def main():
    frame, y = load_development()
    patients = frame.patient_nbr.to_numpy()
    fe = uci_round4_push.ClinicalFeatureBuilderFE4().transform(frame)
    top_k = json.loads((RESULTS / "round4" / "cv_results.json").read_text(encoding="utf-8"))["top_k_ohe"]
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    protocol = {
        "model": SINGLE, "target": "readmitted <30 days", "top_k_ohe": top_k,
        "lightgbm_version": version("lightgbm"), "scikit_learn_version": version("scikit-learn"),
        "encounters": len(y), "patients": int(np.unique(patients).size),
        "outer_folds": outer.n_splits, "outer_seed": SEED, "fractions_pct": FRACTIONS,
        "calibration": "First fold of a patient-grouped five-way split of the outer training patients, fixed across fractions",
        "fit_pool": "All remaining outer training patients after calibration is reserved",
        "sampling": "Nested by patient, stratified on any positive encounter, seeded by outer fold",
        "threshold": "Maximize F1 on inner calibration scores over the historical 0.05–0.55 grid",
        "primary_comparison": "Pooled held-out F1 at 100% minus 75% of the eligible fit pool",
        "test_evaluated": False,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "protocol.json", protocol)
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    digest.update(y.tobytes())
    digest.update(json.dumps(protocol, sort_keys=True).encode())
    for source in (__file__, uci_round3_pipeline.__file__, uci_round4_push.__file__):
        digest.update(Path(source).read_bytes())
    signature = digest.hexdigest()

    scores = {pct: np.full(len(y), np.nan) for pct in FRACTIONS}
    labels = {pct: np.zeros(len(y), dtype=bool) for pct in FRACTIONS}
    fold_metrics = []
    for fold, (outer_fit, held) in enumerate(outer.split(fe, y, patients), 1):
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + fold)
        pool_idx, calibration_idx = next(inner.split(fe.iloc[outer_fit], y[outer_fit], patients[outer_fit]))
        pool, calibration = outer_fit[pool_idx], outer_fit[calibration_idx]
        if (np.intersect1d(patients[pool], patients[calibration]).size
                or np.intersect1d(patients[outer_fit], patients[held]).size):
            raise ValueError(f"Patient overlap in fold {fold}")
        orders = training_orders(pool, y, patients, SEED + fold)
        previous = np.empty(0, dtype=np.int64)
        for pct in FRACTIONS:
            selected = np.concatenate([order[:round(len(order) * pct / 100)] for order in orders])
            fit = pool[np.isin(patients[pool], selected)]
            if np.setdiff1d(previous, fit).size or (pct == 100 and not np.array_equal(fit, pool)):
                raise ValueError(f"Non-nested training set in fold {fold} at {pct}%")
            previous = fit
            path = OUTPUT / f"fold_{fold}_{pct}_scores.npz"
            cached = None
            if path.exists():
                with np.load(path, allow_pickle=False) as result:
                    if result["signature"].item() == signature and np.array_equal(result["held"], held):
                        cached = result["calibration_score"], result["held_score"]
            if cached is None:
                print(f"Fold {fold}/5, training fraction {pct}% ({len(selected)} patients)", flush=True)
                cal_score, held_score = fit_and_score(fe, y, fit, calibration, held, top_k)
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp, signature=signature, held=held,
                                    calibration_score=cal_score, held_score=held_score)
                temp.replace(path)
            else:
                cal_score, held_score = cached
            threshold = historical_cutoff(y[calibration], cal_score)
            scores[pct][held] = held_score
            labels[pct][held] = held_score >= threshold
            fold_metrics.append({
                "fold": fold, "fraction_pct": pct, "fit_patients": len(selected), "fit_encounters": len(fit),
                "fit_positives": int(y[fit].sum()), "calibration_patients": int(np.unique(patients[calibration]).size),
                "threshold": threshold, "held_patients": int(np.unique(patients[held]).size),
                **binary_metrics(y[held], held_score, threshold),
            })
            print(f"Finished fold {fold}/5 at {pct}%: F1 {fold_metrics[-1]['f1']:.5f}", flush=True)

    rows = pd.DataFrame(fold_metrics)
    rows.to_csv(OUTPUT / "fold_metrics.csv", index=False)
    summary = []
    for pct in FRACTIONS:
        if not np.isfinite(scores[pct]).all():
            raise ValueError(f"Missing validation scores at {pct}%")
        subset = rows.loc[rows.fraction_pct == pct]
        f1 = binary_metrics(y, labels[pct].astype(float), 0.5)["f1"]
        summary.append({
            "fraction_pct": pct, "mean_fit_patients": subset.fit_patients.mean(),
            "mean_fit_encounters": subset.fit_encounters.mean(), "pooled_f1": f1,
            "mean_fold_f1": subset.f1.mean(), "std_fold_f1": subset.f1.std(),
            "mean_fold_average_precision": subset.average_precision.mean(),
            "mean_fold_recall": subset.recall.mean(), "mean_fold_precision": subset.precision.mean(),
        })
    curve = pd.DataFrame(summary)
    curve.to_csv(OUTPUT / "summary.csv", index=False)
    by_pct = curve.set_index("fraction_pct")
    comparisons = {}
    for before in (25, 75):
        delta = by_pct.loc[100, "pooled_f1"] - by_pct.loc[before, "pooled_f1"]
        comparisons[f"{before}_to_100_pct"] = {
            "delta_pooled_f1": float(delta),
            "paired_patient_bootstrap_ci95": paired_f1_interval(y, labels[before], labels[100], patients),
        }
    write_json(OUTPUT / "comparison.json", comparisons)
    print(curve.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
