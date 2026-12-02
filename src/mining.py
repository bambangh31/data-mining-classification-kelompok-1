"""Utilitas evaluasi bersama dan API empat model aktif."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
                             brier_score_loss, log_loss)


def binary_metrics(y_true, probability, threshold=0.5):
    y_true = np.asarray(y_true)
    probability = np.asarray(probability)
    if len(y_true) != len(probability) or probability.ndim != 1:
        raise ValueError("Target dan probabilitas harus berupa vektor sejajar.")
    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError("Evaluasi awal mensyaratkan dua kelas 0 dan 1.")
    if not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Probabilitas harus finite dalam rentang 0-1.")
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, prediction, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, prediction),
            "balanced_accuracy": balanced_accuracy_score(y_true, prediction),
            "precision": precision_score(y_true, prediction, zero_division=0),
            "recall": recall_score(y_true, prediction, zero_division=0),
            "f1": f1_score(y_true, prediction, zero_division=0),
            "roc_auc": roc_auc_score(y_true, probability),
            "average_precision": average_precision_score(y_true, probability),
            "brier_score": brier_score_loss(y_true, probability),
            "log_loss": log_loss(y_true, probability, labels=[0, 1]),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}



def make_feature_adapter(x_train, seed=42, components=32):
    """Representasi kontinu bersama, di-fit hanya pada train; menerima sparse."""
    count = min(components, x_train.shape[0] - 1, x_train.shape[1] - 1)
    if count < 1:
        raise ValueError("Data terlalu kecil untuk adapter SVD.")
    adapter = make_pipeline(TruncatedSVD(n_components=count, n_iter=5, random_state=seed), StandardScaler())
    adapter.fit(x_train)
    return adapter



def calibration_bins(y_true, probability, bins=10):
    """Bin sama lebar; bin kosong tidak ditampilkan."""
    groups = np.minimum((np.asarray(probability) * bins).astype(int), bins - 1)
    return [{"bin": int(i), "count": int((groups == i).sum()),
             "mean_probability": float(np.asarray(probability)[groups == i].mean()),
             "positive_fraction": float(np.asarray(y_true)[groups == i].mean())}
            for i in range(bins) if (groups == i).any()]



def positive_probability(model, x):
    probability = model.predict_proba(x)
    if hasattr(model, "classes_"):
        index = list(model.classes_).index(1)
    elif model.__class__.__module__.startswith("ngboost"):
        # NGBClassifier Bernoulli mensyaratkan label 0/1, tetapi tidak punya classes_.
        index = 1
    else:
        raise ValueError("Urutan kelas estimator tidak diketahui.")
    return probability[:, index]



def make_models(seed=42, device="auto", model_path=None, **kwargs):
    """Baseline prior, NGBoost, LightGBM dan TabPFN; factory historis terpisah."""
    from src.comparison import make_models as factory
    return factory(seed, device, model_path, **kwargs)


def run(data_dir, output, seed=42, **kwargs):
    from src.comparison import run as compare
    return compare(data_dir, output, seed=seed, **kwargs)


def main():
    from src.comparison import main as compare_main
    compare_main()


if __name__ == "__main__":
    main()
