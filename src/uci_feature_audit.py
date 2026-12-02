"""Evaluate each original UCI predictor on the project's patient-disjoint split."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import (
    IDS, NUMERIC, ROOT, TARGET, build_transformer, clean_data, load_data, make_target,
    split_patients, write_json,
)
from src.uci_lightgbm_search import PARAMETERS, SEED
from src.week12 import choose_threshold


METRICS = ("accuracy", "precision", "recall", "f1")
COUNTS = ("tn", "fp", "fn", "tp")


def score(fit, y_fit, evaluate, frequency, single_feature):
    transformer, schema = build_transformer(fit, frequency)
    if single_feature and not schema["retained_features"]:
        # The audit also measures raw columns excluded by the default preprocessing.
        kind = "numeric" if single_feature in NUMERIC else "categorical"
        transformer.transformers = [
            (name, pipeline, [single_feature] if name == kind else columns)
            for name, pipeline, columns in transformer.transformers
        ]
    model = LGBMClassifier(**PARAMETERS).fit(transformer.fit_transform(fit), y_fit)
    return model.booster_.predict(transformer.transform(evaluate), num_threads=PARAMETERS["n_jobs"])


def result(feature, mode, status, y, scores, threshold):
    measured = binary_metrics(y, scores, threshold)
    return {"feature": feature, "mode": mode, "status": status, "threshold": threshold,
            **{key: measured[key] for key in (*METRICS, *COUNTS)}}


def plot_matrices(rows, path):
    fig, axes = plt.subplots(10, 5, figsize=(15, 21), layout="constrained")
    vmax = max(row[key] for row in rows for key in COUNTS)
    for ax, row in zip(axes.flat, rows):
        counts = np.array([row[key] for key in COUNTS]).reshape(2, 2)
        ax.imshow(counts, cmap="Blues", vmin=0, vmax=vmax)
        for (actual, pred), value in np.ndenumerate(counts):
            ax.text(pred, actual, f"{value:,}", ha="center", va="center",
                    color="white" if value > vmax / 2 else "#102739")
        ax.set(xticks=[0, 1], yticks=[0, 1], title=row["feature"])
        ax.tick_params(length=0)
    for ax in list(axes.flat)[len(rows):]:
        ax.set_axis_off()
    fig.suptitle("Confusion matrix validasi UCI Diabetes\nBaris aktual · kolom prediksi · 1 = readmisi <30 hari")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_report(path, rows, info):
    features = [row for row in rows if row["mode"] == "single_feature"]
    top = features[0]
    most_precise = max(features, key=lambda row: row["precision"])
    lines = [
        "# Evaluasi per fitur UCI Diabetes", "",
        "Kelas positif 1 berarti rawat inap ulang dalam kurang dari 30 hari. "
        f"LightGBM dilatih terpisah untuk setiap kolom asli ({len(features)} fitur). "
        "Semua kategori hasil one-hot dari satu kolom tetap menjadi bagian dari fitur yang sama. "
        "ID pasien, ID kunjungan, target, dan fitur turunan berada di luar cakupan evaluasi ini.", "",
        f"Model memakai {info['train_rows']:,} kunjungan latih dan dinilai pada "
        f"{info['validation_rows']:,} kunjungan validasi, dengan "
        f"{info['validation_positives']:,} kasus positif. Pasien dipisahkan antara kedua set. "
        "Ambang tiap model dipilih dengan memaksimalkan F1 dari prediksi out-of-fold pada "
        "tiga fold latih berbasis pasien. Setelah itu model dilatih ulang pada seluruh data latih "
        "dan dinilai dengan ambang tersebut pada validasi. Set uji akhir tidak digunakan.", "",
        "Baseline selalu memprediksi kelas 0. Baris **Semua fitur standar** memakai "
        f"{info['standard_features']} fitur yang lolos preprocessing standar. "
        "Kolom bertanda † biasanya dikeluarkan oleh preprocessing, tetapi diuji secara individual di sini.", "",
        f"F1 tertinggi untuk satu fitur adalah **{top['f1']:.2%}** pada `{top['feature']}`. "
        f"Precision tertinggi adalah **{most_precise['precision']:.2%}** pada "
        f"`{most_precise['feature']}` dengan recall **{most_precise['recall']:.2%}**. "
        "Hasil menunjukkan kemampuan prediksi kolom ketika dipakai sendiri. "
        "Ambang F1 dapat memilih semua kunjungan sebagai positif pada fitur dengan sinyal lemah.", "",
        "Precision, recall, dan F1 dihitung untuk kelas positif. Confusion matrix disusun "
        "sebagai `[[TN, FP], [FN, TP]]` dengan baris aktual dan kolom prediksi.", "",
        "| Fitur | Ambang | Accuracy | Precision | Recall | F1 | Confusion matrix |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        marker = " †" if row["status"] != "standard" else ""
        metrics = " | ".join(f"{row[key]:.2%}" for key in METRICS)
        tn, fp, fn, tp = (row[key] for key in COUNTS)
        lines.append(f"| {row['feature']}{marker} | {row['threshold']:.5f} | {metrics} | "
                     f"`[[{tn}, {fp}], [{fn}, {tp}]]` |")
    lines += ["", "[Gambar semua confusion matrix](confusion_matrices.png) · [Data hasil dan parameter](metrics.json)", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def run(source, output):
    raw, digest = load_data(source, ROOT / "data/raw")
    frame, _ = clean_data(raw)
    partitions = split_patients(frame, seed=SEED)
    train_idx, validation_idx = (partitions[name] for name in ("train", "validation"))
    inputs = frame.drop(columns=[*IDS, TARGET])
    y = make_target(frame, "binary").to_numpy()
    train, validation = inputs.iloc[train_idx], inputs.iloc[validation_idx]
    yt, yv = y[train_idx], y[validation_idx]
    groups = frame.iloc[train_idx]["patient_nbr"]
    _, schema = build_transformer(train)
    frequency = schema["rare_category_min_frequency"]
    statuses = dict.fromkeys(train.columns, "standard")
    for key, status in (
        ("dropped_over_50_percent_missing_train", "over_50_percent_missing"),
        ("dropped_constant_train", "constant"),
    ):
        statuses.update(dict.fromkeys(schema[key], status))

    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = list(splitter.split(train, yt, groups))
    rows = [result("Baseline selalu 0", "baseline", "standard", yv,
                   np.full(len(yv), yt.mean()), 0.5)]
    for feature in (None, *train.columns):
        columns = [feature] if feature else train.columns
        x_train, x_val = train[columns], validation[columns]
        oof = np.full(len(train), np.nan)
        for fit, held in folds:
            oof[held] = score(x_train.iloc[fit], yt[fit], x_train.iloc[held], frequency, feature)
        threshold, _ = choose_threshold(yt, oof)
        probability = score(x_train, yt, x_val, frequency, feature)
        row = result(feature or "Semua fitur standar", "single_feature" if feature else "all_standard",
                     statuses.get(feature, "standard"), yv, probability, threshold)
        rows.append(row)
        print(f"{len(rows) - 1}/{len(train.columns) + 1} {row['feature']}: F1={row['f1']:.4f}", flush=True)
    rows[2:] = sorted(rows[2:], key=lambda row: (-row["f1"], row["feature"]))

    info = {
        "source_sha256": digest, "seed": SEED, "inner_folds": splitter.n_splits,
        "train_rows": len(yt), "validation_rows": len(yv), "validation_positives": int(yv.sum()),
        "train_validation_patient_overlap": 0, "test_evaluated": False,
        "standard_features": len(schema["retained_features"]), "model_parameters": PARAMETERS,
        "rare_category_min_frequency": frequency, "positive_class": "readmitted <30",
        "threshold_selection": "Maximize F1 on pooled out-of-fold predictions within training.",
        "confusion_matrix": [["tn", "fp"], ["fn", "tp"]],
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "metrics.json", {**info, "results": rows})
    plot_matrices(rows, output / "confusion_matrices.png")
    write_report(output / "report.md", rows, info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/diabetic_data.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results/uci-feature-audit")
    args = parser.parse_args()
    run(args.source, args.output)
