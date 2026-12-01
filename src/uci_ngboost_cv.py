"""NGBoost with patient-grouped 5-fold CV on the UCI development cohort (same folds as the LightGBM experiments)."""
import argparse, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from ngboost import NGBClassifier
from ngboost.distns import Bernoulli
from sklearn.tree import DecisionTreeRegressor
from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.uci_ngboost_clinical import SEED, fit_clinical_encoder, load_clinical_partitions
from src.week12 import choose_threshold


def make_ngboost(seed=SEED):
    # Same settings as src.comparison.make_models()["NGBoost"], without importing TabPFN.
    return NGBClassifier(Dist=Bernoulli, Base=DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=seed),
                         n_estimators=150, learning_rate=.03, minibatch_frac=.75, random_state=seed, verbose=False)


def run(data, output):
    raw, _, labels = load_clinical_partitions(data)
    frame = pd.concat(raw.values(), ignore_index=True)
    y = np.concatenate(list(labels.values()))
    patients = np.concatenate([pd.read_csv(data / f"ids_{s}.csv", dtype=str)["patient_nbr"].to_numpy(dtype=np.int64)
                               for s in raw])
    oof = np.load(ROOT / "results/round4/oof_predictions.npz")
    if not np.array_equal(oof["y_dev"], y):
        raise ValueError("Rows are not aligned with Round 4 OOF predictions.")
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(frame, y, patients))
    rows = []
    for k, (train, held) in enumerate(folds, start=1):
        t0 = time.time()
        inner_fit, inner_cal = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(train, y[train], patients[train]))
        fit_idx, cal_idx = train[inner_fit], train[inner_cal]
        encoder = fit_clinical_encoder(frame.iloc[fit_idx])
        enc = lambda idx: encoder.transform(frame.iloc[idx]).astype(np.float32)
        model = make_ngboost().fit(enc(fit_idx), y[fit_idx])
        cutoff, _ = choose_threshold(y[cal_idx], positive_probability(model, enc(cal_idx)))
        score = positive_probability(model, enc(held))
        m = binary_metrics(y[held], score, cutoff)
        p, r, _ = precision_recall_curve(y[held], score)
        rows.append({"fold": k, "model": "NGBoost_direct_clinical", "threshold": cutoff,
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                     "roc_auc": roc_auc_score(y[held], score), "ap": average_precision_score(y[held], score),
                     "precision_at_recall_0.4": p[np.flatnonzero(r >= 0.4)[-1]]})
        for name in ("LGB_LeafWise_FE4", "Stack_NonNeg_FE4"):
            s = oof[name][held]
            p, r, _ = precision_recall_curve(y[held], s)
            rows.append({"fold": k, "model": name, "roc_auc": roc_auc_score(y[held], s),
                         "ap": average_precision_score(y[held], s),
                         "precision_at_recall_0.4": p[np.flatnonzero(r >= 0.4)[-1]]})
        print(f"Fold {k}/5 done in {time.time()-t0:.0f}s: NGB F1={rows[-len(('a','b','c'))]['f1']:.4f}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(output / "fold_metrics.csv", index=False)
    summ = res.groupby("model", sort=False).agg(["mean", "std"]).drop(columns="fold")
    summ.columns = ["_".join(c) for c in summ.columns]
    summ.to_csv(output / "summary.csv")
    print(summ.round(4).T.to_string())
    write_json(output / "experiment.json", {"model": "NGBoost default make_models", "features": "direct clinical",
        "folds": 5, "seed": SEED, "threshold": "max F1 on 20% patient-grouped inner holdout of each training fold; same model scores held-out fold",
        "test_evaluated": False})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data/processed/diabetes")
    ap.add_argument("--output", type=Path, default=ROOT / "results/uci-ngboost-cv")
    a = ap.parse_args()
    run(a.data, a.output)

