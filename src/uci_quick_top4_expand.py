"""Expand compact UCI input sets with clinical blocks or fold-local encodings."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_history_additions import lab_therapy_features
from src.uci_history_pruning import prepare_folds, save_metrics, threshold_policies
from src.uci_history_stepwise import OUTPUT as RANKING_OUTPUT, cross_predict
from src.uci_push_performance import HIGH_CARD_COLS, OUTPUT_DIR, load_all_splits
from src.uci_quick_top4 import OUTPUT as PREVIOUS, POLICY, load_reference

OUTPUT = OUTPUT_DIR / "quick_top4_expand"
ENCODING_OUTPUT = OUTPUT_DIR / "quick_top4_encoding"
PRUNING_OUTPUT = OUTPUT_DIR / "quick_top4_pruning"
CONTEXT = ["medical_specialty", "payer_code", "admission_source_id", "diabetesMed"]


def prior_compact(model, phase):
    source = {"expand": PREVIOUS, "encoding": OUTPUT, "prune": ENCODING_OUTPUT}[phase]
    count = {"expand": 13, "encoding": 23, "prune": 23 if model == "LightGBM" else 33}[phase]
    protocol = json.loads((source / f"{model}_protocol.json").read_text(encoding="utf-8"))
    variant = protocol["selected_compact_variant"]
    if phase == "expand":
        columns = protocol["variants"][variant]["columns"]
    elif variant in protocol["new_variants"]:
        columns = protocol["new_variants"][variant]["features"]
    else:
        columns = protocol["base_features"]
    scores = pd.read_csv(source / f"{model}_validation.csv", float_precision="round_trip")
    row = scores.loc[scores.variant.eq(variant)].iloc[0].to_dict()
    row = {key: value for key, value in row.items() if not key.startswith("delta_")}
    row.update(variant=f"acuan_{count}", activity=f"Acuan ringkas {count} input dari putaran sebelumnya")
    if len(columns) != count or protocol["positive_weight"] <= 0:
        raise ValueError(f"Expected the locked {count}-input configuration from the preceding experiment")
    return columns, protocol["positive_weight"], row


def make_variants(columns, phase):
    if phase == "encoding":
        target = [f"te_{column}" for column in HIGH_CARD_COLS]
        all_encodings = [f"{prefix}_{column}" for column in HIGH_CARD_COLS for prefix in ("te", "freq")]
        return {
            "encoding_target": ("Tambah lima encoding target", columns + target),
            "encoding_diagnosis": ("Tambah encoding target dan frekuensi untuk tiga kode diagnosis", columns + all_encodings[:6]),
            "encoding_lengkap": ("Tambah encoding target dan frekuensi untuk kelima kolom", columns + all_encodings),
        }
    ranking = pd.read_csv(RANKING_OUTPUT / "LightGBM_ranking.csv")["feature"].tolist()
    if phase == "prune":
        labs = {column for column in columns if column.startswith("add_")}
        history = set([column for column in reversed(ranking) if column in columns][:2])
        if len(labs) != 3 or len(history) != 2:
            raise ValueError("Expected three lab–therapy features and two lower-ranked history candidates")
        return {
            "hapus_profil_lab": ("Hapus tiga profil lab dan terapi", [c for c in columns if c not in labs]),
            "hapus_riwayat_terbawah": ("Hapus dua fitur riwayat dengan peringkat terendah dari acuan",
                                       [c for c in columns if c not in history]),
            "hapus_keduanya": ("Hapus kedua kelompok", [c for c in columns if c not in labs | history]),
        }
    if set(CONTEXT) & set(columns):
        raise ValueError("The context block must contain new columns")
    history = [name for name in ranking if name not in columns][:6]
    return {
        "tambah_konteks": ("Tambah 4 fitur konteks admisi dan terapi", columns + CONTEXT),
        "tambah_riwayat": ("Tambah 6 fitur riwayat berikutnya menurut peringkat data latih", columns + history),
        "tambah_keduanya": ("Tambah kedua kelompok fitur", columns + CONTEXT + history),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phase_arg = parser.add_mutually_exclusive_group()
    phase_arg.add_argument("--encoding", action="store_true", help="Add fold-local encoding to the locked 23-input subset.")
    phase_arg.add_argument("--prune", action="store_true", help="Prune blocks from the preceding compact candidates.")
    args = parser.parse_args()
    phase = "prune" if args.prune else "encoding" if args.encoding else "expand"
    output = {"expand": OUTPUT, "encoding": ENCODING_OUTPUT, "prune": PRUNING_OUTPUT}[phase]
    compact = {model: prior_compact(model, phase) for model in ("LightGBM", "NGBoost")}
    if not args.prune and compact["NGBoost"][0] != compact["LightGBM"][0]:
        raise ValueError("The models must share the compact reference columns")
    variants = {model: make_variants(reference[0], phase) for model, reference in compact.items()}
    available = list(dict.fromkeys(column for model_variants in variants.values()
                                   for _, inputs in model_variants.values() for column in inputs))
    original = [name for name in available if not name.startswith(("hist_", "add_", "te_", "freq_"))]
    historical_columns = [name for name in available if name.startswith("hist_")]
    parts = load_all_splits(("train", "validation"))
    frames = [
        pd.concat([
            part["df"][original], build_causal_history_features(part["df"], part["ids"])[historical_columns],
            lab_therapy_features(part["df"]),
        ], axis=1, verify_integrity=True) for part in parts.values()
    ]
    tr, va = parts["train"], parts["validation"]
    labels, groups = tr["y"], tr["groups"]
    train, validation = frames
    if args.encoding or args.prune:
        folds = prepare_folds(train, validation, labels, groups)
    else:
        folds = []
        for fit, hold in StratifiedGroupKFold(n_splits=5).split(train, labels, groups):
            if set(groups[fit]) & set(groups[hold]):
                raise ValueError("Patient overlap within a fold")
            folds.append((fit, hold, train.iloc[fit], train.iloc[hold], validation))
    output.mkdir(parents=True, exist_ok=True)

    def fit(model, name, executor):
        activity, inputs = variants[model][name]
        weight = compact[model][1]
        oof, val, _ = cross_predict(
            model, folds, labels, inputs, name, fold_executor=executor, positive_weight=weight,
        )
        threshold = threshold_policies(labels, oof)[POLICY]
        return name, ({
            "model": model, "variant": name, "activity": activity, "features": len(inputs),
            "policy": POLICY, "threshold": threshold,
            "oof_f1": binary_metrics(labels, oof, threshold)["f1"],
        }, val)

    def save(model, candidates):
        inputs, weight, base = compact[model]
        best = max([base, *(row for row, _ in candidates.values())],
                   key=lambda row: (row["oof_f1"], -row["features"]))["variant"]
        write_json(output / f"{model}_protocol.json", {
            "model": model, "folds": 5, "test_evaluated": False, "positive_weight": weight,
            "base_features": inputs, "selection_policy": "max F1 on grouped train OOF",
            "selected_compact_variant": best,
            "new_variants": {name: {"features": variants[model][name][1], "threshold": row["threshold"], "oof_f1": row["oof_f1"]}
                             for name, (row, _) in candidates.items()},
        })
        _, full_reference = load_reference(model)
        rows = [base, *[
            {**row, **binary_metrics(va["y"], val, row["threshold"])}
            for row, val in candidates.values()
        ], full_reference]
        for row in rows:
            row["selected_oof"] = row["variant"] == best
        save_metrics(output / f"{model}_validation.csv", rows, baseline_name=base["variant"])
        print(f"{model}: selected compact configuration: {best}", flush=True)

    with ThreadPoolExecutor(max_workers=2) as fold_executor, ThreadPoolExecutor(max_workers=3) as recipes:
        futures = [recipes.submit(fit, "LightGBM", name, fold_executor) for name in variants["LightGBM"]]
        light = dict(task.result() for task in futures)
    best_candidate = max(light, key=lambda name: (light[name][0]["oof_f1"], -light[name][0]["features"]))
    save("LightGBM", light)
    with ThreadPoolExecutor(max_workers=5) as fold_executor:
        name, trial = fit("NGBoost", best_candidate, fold_executor)
    save("NGBoost", {name: trial})


if __name__ == "__main__":
    main()
