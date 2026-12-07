"""Add groups of derived features to the 73-feature patient-history baseline."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from src.preprocess import write_json
from src.uci_history_pruning import (
    OUTPUT as PRUNING_OUTPUT,
    evaluate,
    prepare_folds,
    save_metrics,
)
from src.uci_push_performance import HIGH_CARD_COLS, OUTPUT_DIR, build_unified_features, load_all_splits

OUTPUT = OUTPUT_DIR / "history_additions"
BASELINE = "tanpa_agregat"
MODELS = ("LightGBM", "NGBoost")
DIAGNOSES = ["diag_1", "diag_2", "diag_3"]


def diagnosis_features(frame, ids):
    """Compare diagnosis codes from the current and immediately preceding encounter."""
    order = np.argsort(ids["encounter_id"].to_numpy(dtype=np.int64), kind="stable")
    current = frame.iloc[order][DIAGNOSES].replace({"?": np.nan, "": np.nan})
    previous = current.groupby(ids["patient_nbr"].to_numpy()[order], sort=False).shift(1)
    comparable = current.notna().any(axis=1) & previous.notna().any(axis=1)
    repeats = pd.DataFrame(
        {column: previous.eq(current[column], axis=0).any(axis=1) for column in DIAGNOSES},
        index=current.index,
    )
    current_diabetes = current.apply(lambda codes: codes.str.startswith("250", na=False)).any(axis=1)
    previous_diabetes = previous.apply(lambda codes: codes.str.startswith("250", na=False)).any(axis=1)
    result = pd.DataFrame({
        "add_primary_exact_repeat": current["diag_1"].eq(previous["diag_1"]).where(
            current["diag_1"].notna() & previous["diag_1"].notna()
        ),
        "add_primary_seen_last": repeats["diag_1"].where(current["diag_1"].notna() & comparable),
        "add_diagnosis_slots_seen_last": repeats.sum(axis=1).where(comparable),
        "add_diabetes_code_new_vs_last": (current_diabetes & ~previous_diabetes).where(comparable),
    }, index=current.index)
    return result.astype(np.float32).reindex(frame.index)


def lab_therapy_features(frame):
    """Combine recorded lab categories and drug changes for the current encounter."""
    a1c = frame["A1Cresult"].replace({"?": np.nan, "": np.nan}).fillna("None")
    glucose = frame["max_glu_serum"].replace({"?": np.nan, "": np.nan}).fillna("None")
    insulin = frame["insulin"].fillna("missing")
    change = frame["change"].fillna("missing")
    return pd.DataFrame({
        "add_lab_profile": a1c + "__" + glucose,
        "add_a1c_insulin_profile": a1c + "__" + insulin,
        "add_glucose_change_profile": glucose + "__" + change,
    }, index=frame.index)


def experiment_frames(parts, summary):
    frames = []
    for split in ("train", "validation"):
        part = parts[split]
        frame, ids = part["df"], part["ids"]
        original = build_unified_features(frame, ids, summary["kept_features_stage2"], summary["best_fe_groups"])
        groups = {
            "diagnosis_lintas_kunjungan": diagnosis_features(frame, ids),
            "profil_lab_terapi": lab_therapy_features(frame),
        }
        frames.append(pd.concat([original, *groups.values()], axis=1, verify_integrity=True))
    return frames, {name: list(group.columns) for name, group in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()

    baseline = json.loads((PRUNING_OUTPUT / "feature_sets.json").read_text(encoding="utf-8"))["variants"][BASELINE]
    baseline_columns, n_history = baseline["columns_before_encoding"], baseline["history"]
    source = "validation_metrics.csv" if args.model == "LightGBM" else "NGBoost_validation.csv"
    previous = pd.read_csv(PRUNING_OUTPUT / source, float_precision="round_trip")
    reference = previous[previous.variant == BASELINE].drop(columns=previous.filter(regex="^delta_").columns)
    expected_total = len(baseline_columns) + 2 * len(HIGH_CARD_COLS)
    if len(reference) != 5 or expected_total != 73 or not reference.features.eq(expected_total).all():
        raise ValueError("Expected five threshold policies from the 73-feature baseline")
    reference = reference.assign(activity="Acuan 73 fitur dari eksperimen pruning sebelumnya")

    summary = json.loads((OUTPUT_DIR / "summary.json").read_text(encoding="utf-8"))
    parts = load_all_splits(("train", "validation"))
    (train, validation), groups = experiment_frames(parts, summary)
    diagnoses, lab = groups.values()
    variants = {
        "diagnosis_lintas_kunjungan": ("Bandingkan kode diagnosis saat ini dengan kunjungan terdahulu", diagnoses),
        "profil_lab_terapi": ("Gabungkan kategori HbA1c dan glukosa dengan status insulin atau perubahan obat", lab),
        "gabungan_diagnosis_lab": ("Tambahkan kedua kelompok fitur sekaligus", diagnoses + lab),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / f"{args.model}_validation.csv"
    write_json(OUTPUT / f"{args.model}_feature_sets.json", {
        "baseline_metrics": str((PRUNING_OUTPUT / source).relative_to(OUTPUT_DIR)),
        "baseline_variant": BASELINE,
        "baseline_columns_before_encoding": baseline_columns,
        "encoding_columns": HIGH_CARD_COLS,
        "folds": 5,
        "test_evaluated": False,
        "history_order": "ascending encounter_id within patient",
        "variants": {name: {"activity": activity, "added_columns": columns}
                     for name, (activity, columns) in variants.items()},
    })
    y_train, y_val = parts["train"]["y"], parts["validation"]["y"]
    folds = prepare_folds(train, validation, y_train, parts["train"]["groups"])

    completed = {BASELINE: reference.to_dict("records")}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                evaluate, args.model, name, (activity, baseline_columns + columns, n_history), folds, y_train, y_val,
            ): name
            for name, (activity, columns) in variants.items()
        }
        for future in as_completed(futures):
            completed[futures[future]] = future.result()
            rows = [row for name in (BASELINE, *variants) for row in completed.get(name, ())]
            save_metrics(path, rows, baseline_name=BASELINE)


if __name__ == "__main__":
    main()
