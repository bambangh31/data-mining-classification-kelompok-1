"""Screen small candidate groups starting from the four audit-ranked UCI features."""

import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.mining import binary_metrics
from src.preprocess import write_json
from src.uci_causal_history import build_causal_history_features
from src.uci_feature_experiments import CANDIDATE_QUEUE, TOP4_FEATURES
from src.uci_history_additions import lab_therapy_features
from src.uci_history_class_weights import OUTPUT as WEIGHT_OUTPUT
from src.uci_history_pruning import save_metrics, threshold_policies
from src.uci_history_stepwise import cross_predict
from src.uci_push_performance import OUTPUT_DIR, load_all_splits

OUTPUT = OUTPUT_DIR / "quick_top4"
BASE = "top4"
CLINICAL = "tambah_profil_lab_terapi"
POLICY = "f1_maks"
HISTORY = ["hist_prev_number_inpatient", "hist_delta_number_inpatient"]


def frames_for_experiment(parts):
    frames = []
    for name in ("train", "validation"):
        part = parts[name]
        raw = part["df"]
        history = build_causal_history_features(raw, part["ids"])[HISTORY]
        labs = lab_therapy_features(raw)
        frames.append(pd.concat([raw[TOP4_FEATURES + CANDIDATE_QUEUE[:4]], history, labs],
                                axis=1, verify_integrity=True))
    return frames, labs.columns.tolist()


def load_reference(model):
    lock = json.loads((WEIGHT_OUTPUT / f"{model}_locked.json").read_text(encoding="utf-8"))
    scores = pd.read_csv(WEIGHT_OUTPUT / f"{model}_validation.csv", float_precision="round_trip")
    row = scores.loc[scores.selected_oof & scores.policy.eq(POLICY)].iloc[0].to_dict()
    row = {key: value for key, value in row.items() if not key.startswith("delta_")}
    row.update(variant="referensi_sebelumnya", activity="Konfigurasi berbobot sebelumnya untuk pembanding",
               selected_oof=False)
    weight = lock["variants"][lock["selected_variant"]]["positive_weight"]
    return weight, row


def main():
    parts = load_all_splits(("train", "validation"))
    (train_frame, val_frame), labs = frames_for_experiment(parts)
    y, y_val = parts["train"]["y"], parts["validation"]["y"]
    groups = parts["train"]["groups"]
    folds = []
    for fit, hold in StratifiedGroupKFold(n_splits=5).split(train_frame, y, groups):
        if set(groups[fit]) & set(groups[hold]):
            raise ValueError("Patient overlap within a fold")
        folds.append((fit, hold, train_frame.iloc[fit], train_frame.iloc[hold], val_frame))

    top8 = TOP4_FEATURES + CANDIDATE_QUEUE[:4]
    variants = {
        BASE: ("Gabungkan empat fitur teratas dari audit awal", TOP4_FEATURES),
        "top8": ("Tambah empat fitur audit berikutnya ke Top-4", top8),
        "top4_riwayat": ("Tambah dua fitur riwayat rawat inap ke Top-4", TOP4_FEATURES + HISTORY),
        "top8_riwayat": ("Gabungkan Top-8 audit dan dua fitur riwayat rawat inap", top8 + HISTORY),
    }
    references = {model: load_reference(model) for model in ("LightGBM", "NGBoost")}
    OUTPUT.mkdir(parents=True, exist_ok=True)

    def fit(model, name, columns, executor):
        weight, _ = references[model]
        oof, val, _ = cross_predict(
            model, folds, y, columns, name, fold_executor=executor, positive_weight=weight,
        )
        cutoff = threshold_policies(y, oof)[POLICY]
        return val, cutoff, binary_metrics(y, oof, cutoff)["f1"]

    def choose(trials):
        return max(trials, key=lambda name: (trials[name][2], -len(variants[name][1])))

    def save(model, trials, selected, screened_base=None):
        weight, reference = references[model]
        write_json(OUTPUT / f"{model}_protocol.json", {
            "model": model, "positive_weight": weight, "folds": 5, "test_evaluated": False,
            "selection_policy": "highest positive-class F1 on patient-grouped training OOF",
            "screened_base": screened_base, "selected_compact_variant": selected,
            "candidate_source": "LightGBM screening" if model == "NGBoost" else "audit ranking and grouped candidates",
            "variants": {name: {"columns": variants[name][1], "threshold": results[1], "oof_f1": results[2]}
                         for name, results in trials.items()},
        })
        rows = []
        for name, (val, threshold, oof_f1) in trials.items():
            activity, columns = variants[name]
            rows.append({
                "model": model, "variant": name, "activity": activity, "policy": POLICY,
                "features": len(columns), "threshold": threshold, "oof_f1": oof_f1,
                "selected_oof": name == selected,
                **binary_metrics(y_val, val, threshold),
            })
        save_metrics(OUTPUT / f"{model}_validation.csv", [*rows, reference], baseline_name=BASE)
        print(f"{model}: saved {len(rows)} compact experiments.", flush=True)

    with (
        ThreadPoolExecutor(max_workers=2) as lgb_folds,
        ThreadPoolExecutor(max_workers=5) as ng_folds,
        ThreadPoolExecutor(max_workers=5) as recipes,
    ):
        ng_base = recipes.submit(fit, "NGBoost", BASE, TOP4_FEATURES, ng_folds)
        jobs = {name: recipes.submit(fit, "LightGBM", name, columns, lgb_folds)
                for name, (_, columns) in variants.items()}
        trials = {name: task.result() for name, task in jobs.items()}
        base_winner = choose(trials)
        variants[CLINICAL] = ("Tambah tiga profil HbA1c, glukosa dan terapi pada kandidat ringkas terpilih",
                              variants[base_winner][1] + labs)
        trials[CLINICAL] = fit("LightGBM", CLINICAL, variants[CLINICAL][1], lgb_folds)
        winner = choose(trials)
        save("LightGBM", trials, winner, base_winner)
        ng_trials = {BASE: ng_base.result()}
        if winner != BASE:
            ng_trials[winner] = fit("NGBoost", winner, variants[winner][1], ng_folds)
        save("NGBoost", ng_trials, choose(ng_trials))


if __name__ == "__main__":
    main()
