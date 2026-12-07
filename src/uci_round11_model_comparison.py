"""Compare LightGBM and NGBoost on identical UCI features and patient folds."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from scripts import uci_round3_pipeline, uci_round4_push
from src import uci_ngboost_cv
from src.mining import binary_metrics, positive_probability
from src.preprocess import write_json
from src.uci_annual_utilization import paired_f1_interval
from src.uci_round5_blend import RESULTS, SEED, historical_cutoff
from src.uci_round8_diagnosis_emergency import load_development

OUTPUT = RESULTS / "round11"
LGB = "LightGBM"
NGB = "NGBoost"
MODELS = (LGB, NGB)


def fit_models(features, y, fit, evaluate, top_k):
    bundle = uci_round4_push.FoldFeatureBundleFE4(top_k_ohe=top_k).fit_transform_pair(
        features.iloc[fit], y[fit], features.iloc[evaluate], sparse_only=True,
    )
    x_fit, x_eval = bundle["X_tr_fs"], bundle["X_va_fs"]
    lgb_scores = uci_round4_push.fit_predict_leafwise(x_fit, y[fit], x_eval)
    print("  LightGBM finished. Fitting NGBoost.", flush=True)
    # Dense float32 avoids sparse tree overhead. Both learners see the same matrix values.
    ngb = uci_ngboost_cv.make_ngboost(SEED).fit(x_fit.toarray(), y[fit])
    ngb_scores = positive_probability(ngb, x_eval.toarray())
    return {LGB: lgb_scores, NGB: ngb_scores}


def main():
    frame, y = load_development()
    patients = frame.patient_nbr.to_numpy()
    features = uci_round4_push.ClinicalFeatureBuilderFE4().transform(frame)
    top_k = json.loads((RESULTS / "round4" / "cv_results.json").read_text(encoding="utf-8"))["top_k_ohe"]
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    protocol = {
        "dataset": "UCI Diabetes 130-US Hospitals 1999–2008",
        "target": "readmitted <30 days", "models": MODELS,
        "config": {LGB: "Historical FE4 leaf-wise two-seed configuration", NGB: "Historical NGBoost CV configuration"},
        "shared_features": "FE4 fold-specific sparse feature bundle with identical matrix values for both models",
        "top_k_ohe": top_k, "encounters": len(y), "patients": int(np.unique(patients).size),
        "versions": {name: version(name) for name in ("lightgbm", "ngboost", "scikit-learn", "numpy", "pandas")},
        "outer_folds": outer.n_splits, "outer_seed": SEED,
        "calibration": "First fold of a patient-grouped five-way split of each outer training partition",
        "threshold": "Maximize positive-class F1 on inner calibration scores over the same 0.05–0.55 grid",
        "selection_metric": "Pooled held-out positive-class F1",
        "test_evaluated": False,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "protocol.json", protocol)
    digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    digest.update(y.tobytes())
    digest.update(json.dumps(protocol, sort_keys=True).encode())
    for source in (__file__, uci_round3_pipeline.__file__, uci_round4_push.__file__, uci_ngboost_cv.__file__):
        digest.update(Path(source).read_bytes())
    signature = digest.hexdigest()

    labels = {model: np.zeros(len(y), dtype=bool) for model in MODELS}
    observed = np.zeros(len(y), dtype=bool)
    rows = []
    for fold, (outer_fit, held) in enumerate(outer.split(features, y, patients), 1):
        inner = StratifiedGroupKFold(5, shuffle=True, random_state=SEED + fold)
        fit_local, cal_local = next(inner.split(features.iloc[outer_fit], y[outer_fit], patients[outer_fit]))
        fit, calibration = outer_fit[fit_local], outer_fit[cal_local]
        if (np.intersect1d(patients[fit], patients[calibration]).size
                or np.intersect1d(patients[outer_fit], patients[held]).size or observed[held].any()):
            raise ValueError(f"Patient overlap or repeated validation encounters in fold {fold}")
        evaluate = np.r_[calibration, held]
        checkpoint = OUTPUT / f"fold_{fold}_scores.npz"
        predictions = None
        if checkpoint.exists():
            with np.load(checkpoint, allow_pickle=False) as saved:
                if saved["signature"].item() == signature and np.array_equal(saved["evaluate"], evaluate):
                    predictions = {name: saved[name] for name in MODELS}
        if predictions is None:
            print(f"Fold {fold}/5: fitting shared features and model recipes.", flush=True)
            predictions = fit_models(features, y, fit, evaluate, top_k)
            temp = checkpoint.with_suffix(".tmp.npz")
            np.savez_compressed(temp, signature=signature, evaluate=evaluate, **predictions)
            temp.replace(checkpoint)
        for name, score in predictions.items():
            if score.shape != evaluate.shape or not np.isfinite(score).all() or not ((0 <= score) & (score <= 1)).all():
                raise ValueError(f"Invalid score for {name} in fold {fold}")
            threshold = historical_cutoff(y[calibration], score[:len(calibration)])
            held_score = score[len(calibration):]
            labels[name][held] = held_score >= threshold
            row = binary_metrics(y[held], held_score, threshold)
            rows.append({"fold": fold, "model": name, "threshold": threshold, "held_encounters": len(held), **row})
            print(f"Fold {fold}/5 {name}: threshold {threshold:.3f}, F1 {row['f1']:.6f}", flush=True)
        observed[held] = True
    if not observed.all():
        raise ValueError("Some development encounters have no validation prediction")

    fold_metrics = pd.DataFrame(rows)
    fold_metrics.to_csv(OUTPUT / "fold_metrics.csv", index=False)
    results = []
    for model in MODELS:
        binary = binary_metrics(y, labels[model].astype(float), 0.5)
        subset = fold_metrics.loc[fold_metrics.model == model]
        results.append({
            "model": model, "encounters": len(y),
            **{key: binary[key] for key in ("f1", "precision", "recall", "accuracy", "tp", "fp", "fn", "tn")},
            "mean_fold_f1": subset.f1.mean(), "std_fold_f1": subset.f1.std(),
            "mean_fold_average_precision": subset.average_precision.mean(),
            "mean_fold_roc_auc": subset.roc_auc.mean(),
        })
    summary = pd.DataFrame(results)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    delta = summary.set_index("model").loc[LGB, "f1"] - summary.set_index("model").loc[NGB, "f1"]
    interval = paired_f1_interval(y, labels[NGB], labels[LGB], patients)
    write_json(OUTPUT / "comparison.json", {
        "winner_by_pooled_f1": summary.sort_values("f1", ascending=False).iloc[0].model,
        "delta_lightgbm_minus_ngboost_f1": float(delta), "paired_patient_bootstrap_ci95": interval,
        "lightgbm_higher_f1_folds": int((fold_metrics.pivot(index="fold", columns="model", values="f1")
                                         .eval("LightGBM > NGBoost")).sum()),
        "test_evaluated": False,
    })
    print(summary.to_string(index=False), flush=True)
    print(f"LightGBM minus NGBoost F1: {delta:.6f}, paired 95% CI {interval}", flush=True)


if __name__ == "__main__":
    main()
