"""Pilot for early same-center readmission in patients with cirrhosis and diabetes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder

from src.comparison import make_models, prepare_tabpfn
from src.mining import binary_metrics, positive_probability
from src.preprocess import ROOT, write_json
from src.week12 import choose_threshold, sha


SEED = 42
TARGET = "READMISSION_30day Yes=1 0=No"
SITE = "Site coded"
NUMERIC = (
    "Age(Decade)atadmission", "MELD_within1day", "CHARLSON_CI", "wbc",
    "inr_within1day", "bili_within1day", "creat_within1day", "albumin_within1day",
    "na_within1day", "los", "Dischargemednumber", "INFECTION_ON_ADMISSION",
    "NACSELD_ACLF_D1  Yes=1 0=No", "UGIB_primary_liver_dx", "Diabeteswithchroniccomplications",
    "hcc",
)
CATEGORICAL = (
    "Sex", "Admissionroute", "Admitlevelofcare", "Liverrelateddiagnosis1",
    "Dischargedispo_CAT", "Ascites", "he",
)
ADDITIONAL_NUMERIC = (
    "cps", "Mean arterial pressure", "Diabetes", "Renaldisease", "mi", "chf", "pvd",
    "Chronicpulmonorydisease", "Bleedingvarices", "sbp", "rrt", "Alcohol", "hcv", "hbv",
    "nafld", "DX_AKI", "DX_Ascites", "DX_SBP", "DX_OTHER_FLUID_OVERLOAD", "DX_JAUNDICE",
    "DX_HE", "DX_UGIB", "DX_HEPATOHYDROTHORAX", "DX_LIVER_MALIGNANCY", "DX_ALC_HEP",
)
ADDITIONAL_CATEGORICAL = ("Ptlocationpriortoadm",)


def threshold_ceiling(y, scores, sites):
    """Audit pooled counts with independently adjustable cutoffs for the held-out sites."""
    max_tp_by_fp = {0: 0}
    for site in np.unique(sites):
        mask = sites == site
        positives = int(y[mask].sum())
        negatives = int(mask.sum()) - positives
        fpr, tpr, _ = roc_curve(y[mask], scores[mask], drop_intermediate=False)
        fp = np.rint(fpr * negatives).astype(int)
        tp = np.rint(tpr * positives).astype(int)
        combined = {}
        for previous_fp, previous_tp in max_tp_by_fp.items():
            for site_fp, site_tp in zip(fp, tp):
                total_fp = previous_fp + int(site_fp)
                total_tp = previous_tp + int(site_tp)
                combined[total_fp] = max(combined.get(total_fp, 0), total_tp)
        max_tp_by_fp = combined

    positives = int(y.sum())
    points = [
        (tp / (tp + fp), tp / positives, 2 * tp / (positives + tp + fp), tp, fp)
        for fp, tp in max_tp_by_fp.items()
        if tp + fp > 0
    ]
    best_f1 = max(points, key=lambda point: (point[2], point[0]))
    return {
        "max_precision_at_recall_ge_080": max((p for p, r, *_ in points if r >= .8), default=None),
        "max_recall_at_precision_ge_080": max((r for p, r, *_ in points if p >= .8), default=None),
        "max_f1": best_f1[2],
        "max_f1_tp": best_f1[3],
        "max_f1_fp": best_f1[4],
        "precision_and_recall_ge_080_possible": any(p >= .8 and r >= .8 for p, r, *_ in points),
    }


def validation_percentile(reference, scores):
    """Map fold scores to the validation distribution, using midranks for ties."""
    ordered = np.sort(reference)
    return (ordered.searchsorted(scores) + ordered.searchsorted(scores, side="right")) / (2 * len(ordered))


def balanced_threshold(y, scores):
    """Maximize the lower of validation precision and recall."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=p + r > 0)
    order = np.lexsort((thresholds, f1, np.minimum(p, r)))
    return float(thresholds[order[-1]])


def run(source, output, *, use_published_label=False, augment_training=False, tabpfn_ros=True,
        tabpfn_estimators=1, audit_thresholds=False, combine_scores=False, richer_clinical=False,
        ros_ratio=None, nested_sites=False, balance_threshold=False, within_sites=False):
    if ros_ratio is not None and (not tabpfn_ros or not 0 < ros_ratio <= 1):
        raise ValueError("A ROS ratio requires oversampling and a value in (0, 1].")
    if nested_sites and within_sites:
        raise ValueError("Hospital-held-out and within-hospital validation are different protocols.")
    data = pd.read_csv(source, encoding="latin1", na_values=["NOT AVAILABLE"]).dropna(how="all")
    diabetes = data["Diabetes"].eq(1) | data["Diabeteswithchroniccomplications"].eq(1)
    alive = data[data["Mortality_InHospital"].eq(0)]
    if not augment_training:
        alive = alive.loc[diabetes]
    diabetes_alive = diabetes.reindex(alive.index)
    source_positive = alive[TARGET].eq(1)
    first_interval = pd.to_numeric(alive["READMISSION_INTERVAL"], errors="coerce")
    second_interval = pd.to_numeric(alive["readmissioninterrval"], errors="coerce")
    followup = pd.to_numeric(alive["PATIENT_TIME_of total follow up"], errors="coerce")
    confirmed_positive = source_positive & first_interval.between(1, 29) & second_interval.between(1, 29)
    observed_negative = (
        alive[TARGET].eq(0) & followup.ge(30)
        & ~first_interval.between(0, 29) & ~second_interval.between(0, 29)
    )
    selected_positive = source_positive if use_published_label else confirmed_positive
    cohort = alive[selected_positive | observed_negative]
    numeric = [*NUMERIC, *ADDITIONAL_NUMERIC] if richer_clinical else list(NUMERIC)
    categorical = [*CATEGORICAL, *ADDITIONAL_CATEGORICAL] if richer_clinical else list(CATEGORICAL)
    x = cohort[[*numeric, *categorical]].copy()
    x[numeric] = x[numeric].apply(pd.to_numeric, errors="coerce")
    y = cohort[TARGET].to_numpy(dtype=int)
    sites = cohort[SITE].to_numpy()
    evaluation = np.flatnonzero(diabetes.loc[cohort.index].to_numpy())
    additional = np.flatnonzero(~diabetes.loc[cohort.index].to_numpy())
    model_names = ("NGBoost", "LightGBM", "TabPFN")
    ensemble_name = "Equal-weight rank ensemble"
    evaluation_names = (*model_names, ensemble_name) if combine_scores else model_names
    predictions = {name: np.full(len(y), np.nan) for name in evaluation_names}
    decisions = {name: np.full(len(y), np.nan) for name in evaluation_names}
    folds = []
    torch.set_num_threads(2)

    def fit_and_score(train, *score_splits):
        encoder = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric),
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ]).set_output(transform="pandas")
        encoder.fit(x.iloc[train])
        encoded_columns = [f"feature_{i}" for i in range(len(encoder.get_feature_names_out()))]
        tx, *prediction_frames = (
            encoder.transform(x.iloc[index]).set_axis(encoded_columns, axis=1).astype(np.float32)
            for index in (train, *score_splits)
        )
        models = make_models(seed=SEED, device="cpu", tabpfn_estimators=tabpfn_estimators)
        scores = [{} for _ in score_splits]
        fit_sizes = {}
        for name in model_names:
            model = models[name]
            fit_x, fit_y = tx, y[train]
            matrices = prediction_frames
            if name == "TabPFN":
                fit_x = tx.to_numpy()
                matrices = [frame.to_numpy() for frame in prediction_frames]
                if tabpfn_ros:
                    fit_x, fit_y, _, _ = prepare_tabpfn(
                        fit_x, fit_y, seed=SEED,
                        sampling_strategy="minority" if ros_ratio is None else ros_ratio,
                    )
            model.fit(fit_x, fit_y)
            for result, matrix in zip(scores, matrices):
                result[name] = positive_probability(model, matrix)
            fit_sizes[name] = len(fit_y)
        return scores, fit_sizes

    if within_sites:
        strata = np.array([f"{site}:{label}" for site, label in zip(sites, y)])
        outer = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
        outer_splits = outer.split(evaluation, strata[evaluation])
        supplemental_splits = (
            [additional[fit] for fit, _ in outer.split(additional, strata[additional])]
            if len(additional) else [additional] * outer.n_splits
        )
    else:
        outer_splits = LeaveOneGroupOut().split(evaluation, groups=sites[evaluation])

    for fold_id, (dev_idx, test_idx) in enumerate(outer_splits, start=1):
        development, test = evaluation[dev_idx], evaluation[test_idx]
        additional_train = (
            supplemental_splits[fold_id - 1] if within_sites
            else additional[sites[additional] != sites[test][0]]
        )
        if nested_sites:
            validation = development
            validation_scores = {name: np.full(len(validation), np.nan) for name in model_names}
            for inner_train, inner_validation in LeaveOneGroupOut().split(
                development, groups=sites[development],
            ):
                validation_site = sites[development[inner_validation][0]]
                inner_additional = additional_train[sites[additional_train] != validation_site]
                inner_fit = np.concatenate((development[inner_train], inner_additional))
                (inner_scores,), _ = fit_and_score(inner_fit, development[inner_validation])
                for name in model_names:
                    validation_scores[name][inner_validation] = inner_scores[name]
                print(f"Test hospital {sites[test][0]}: inner validation at {validation_site} complete", flush=True)
            train = np.concatenate((development, additional_train))
            (test_scores,), fit_sizes = fit_and_score(train, test)
        else:
            train, validation = train_test_split(
                development, test_size=.25, random_state=SEED,
                stratify=strata[development] if within_sites else y[development],
            )
            train = np.concatenate((train, additional_train))
            (validation_scores, test_scores), fit_sizes = fit_and_score(train, validation, test)
        if combine_scores:
            validation_scores[ensemble_name] = np.mean([
                validation_percentile(validation_scores[name], validation_scores[name])
                for name in model_names
            ], axis=0)
            test_scores[ensemble_name] = np.mean([
                validation_percentile(validation_scores[name], test_scores[name])
                for name in model_names
            ], axis=0)
            fit_sizes[ensemble_name] = len(train)
        for name in evaluation_names:
            val_y, val_scores = y[validation], validation_scores[name]
            threshold = (
                balanced_threshold(val_y, val_scores) if balance_threshold
                else choose_threshold(val_y, val_scores)[0]
            )
            scores = test_scores[name]
            predictions[name][test] = scores
            decisions[name][test] = scores >= threshold
            fold_info = (
                {"test_fold": fold_id, "test_site_count": int(np.unique(sites[test]).size)}
                if within_sites else {"test_site": int(sites[test][0])}
            )
            folds.append({
                "model": name, **fold_info, "threshold": threshold,
                "train_rows": len(train), "fit_rows": fit_sizes[name], "validation_rows": len(validation),
                "additional_training_rows": len(additional_train),
                "train_positive_rows": int(y[train].sum()),
                "validation_precision": float(val_y[val_scores >= threshold].mean()),
                "validation_recall": float(val_y[val_scores >= threshold].sum() / val_y.sum()),
                "test_rows": len(test), **binary_metrics(y[test], scores, threshold),
            })
        print(f"Within-hospital fold {fold_id} complete" if within_sites
              else f"Held-out hospital {sites[test][0]} complete", flush=True)
    metrics = []
    for name in evaluation_names:
        at_threshold = binary_metrics(y[evaluation], decisions[name][evaluation], .5)
        ranking = binary_metrics(y[evaluation], predictions[name][evaluation], .5)
        metrics.append({
            "model": name, **{key: at_threshold[key] for key in
                             ("precision", "recall", "f1", "tn", "fp", "fn", "tp")},
            "pooled_roc_auc": ranking["roc_auc"],
            "average_precision": ranking["average_precision"],
            ("mean_fold_roc_auc" if within_sites else "mean_site_roc_auc"):
                np.mean([row["roc_auc"] for row in folds if row["model"] == name]),
        })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(folds).to_csv(output / "site_metrics.csv", index=False)
    table = pd.DataFrame(metrics)
    table.to_csv(output / "metrics.csv", index=False)
    if audit_thresholds:
        audit = [
            {"model": name, **threshold_ceiling(y[evaluation], predictions[name][evaluation], sites[evaluation])}
            for name in evaluation_names
        ]
        pd.DataFrame(audit).to_csv(output / "exploratory_threshold_audit.csv", index=False)
    write_json(output / "experiment.json", {
        "source": "https://doi.org/10.5061/dryad.6gt88dv",
        "source_sha256": sha(source), "source_rows": len(data), "diabetes_rows": int(diabetes.sum()),
        "alive_discharge_rows": int(diabetes_alive.sum()),
        "source_positive_alive": int((source_positive & diabetes_alive).sum()),
        "positive_excluded_no_agreement_on_days_1_29": int(
            (source_positive & ~selected_positive & diabetes_alive).sum()),
        "negative_excluded_insufficient_followup_or_conflict": int(
            (alive[TARGET].eq(0) & ~observed_negative & diabetes_alive).sum()),
        "evaluated_rows": len(evaluation), "positive": int(y[evaluation].sum()),
        "eligible_additional_training_rows": len(additional),
        "outcome": (
            "Published same-center 30-day readmission flag for positives. "
            "The filtered control cohort is identical to the strict 1–29 day analysis."
            if use_published_label else
            "Same-center readmission days 1–29; both interval fields must place positives in-window. "
            "Negatives require at least 30 recorded days of follow-up."
        ),
        "split": (
            "Four outer folds and inner validation split stratified by site and outcome. "
            "Assessment is internal to known centers."
            if within_sites else
            "Nested leave-one-hospital-out. Select the threshold on pooled inner held-out scores, "
            "refit on all three development centers, and apply to the untouched outer hospital."
            if nested_sites else
            "One held-out center per fold. Stratified validation from the other centers locks the threshold."
        ),
        "threshold_rule": (
            "Maximize min(precision, recall) in validation; break ties by F1 then higher cutoff."
            if balance_threshold else "Maximize positive-class F1 in validation."
        ),
        "nested_sites": nested_sites,
        "within_sites": within_sites,
        "training_augmentation": (
            "Add eligible non-diabetic cases from development centers to training only. "
            "Validation and test use only diabetic cases."
            if augment_training else "Diabetes cohort only."
        ),
        "patient_id": "Not released. Study documents one initial admission per patient.",
        "tabpfn": (
            f"v2, {tabpfn_estimators} estimator(s) on CPU, "
            + ("ROS inside each training split." if tabpfn_ros else "no oversampling.")
        ),
        "tabpfn_estimators": tabpfn_estimators,
        "tabpfn_ros_target_minority_to_majority_ratio": (
            (1.0 if ros_ratio is None else ros_ratio) if tabpfn_ros else None
        ),
        "ensemble": (
            "Average of three equally weighted scores mapped to empirical validation percentiles. "
            "F1 threshold selected in validation; held-out hospitals are never used to set it."
            if combine_scores else None
        ),
        "threshold_audit": (
            "Exploratory only. Uses held-out labels to bound achievable pooled precision and recall "
            "with independently chosen site thresholds. Audit does not change the locked validation thresholds."
            if audit_thresholds else None
        ),
        "features": list(x.columns), "seed": SEED,
        "richer_clinical": richer_clinical,
    })
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--published-label", action="store_true",
                        help="Use the source's 30-day positive flag with the same filtered controls.")
    parser.add_argument("--augment-training", action="store_true",
                        help="Add eligible non-diabetic cirrhosis cases to training only.")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--no-tabpfn-ros", action="store_true",
                          help="Fit TabPFN on the original training split without oversampling.")
    sampling.add_argument("--tabpfn-ros-ratio", type=float,
                          help="Set the minority-to-majority ratio after TabPFN oversampling.")
    parser.add_argument("--tabpfn-estimators", type=int, default=1)
    parser.add_argument("--audit-thresholds", action="store_true",
                        help="Report an exploratory ceiling from all held-out score cutoffs.")
    parser.add_argument("--combine-scores", action="store_true",
                        help="Average the three validation-referenced score ranks.")
    parser.add_argument("--richer-clinical", action="store_true",
                        help="Include clinical measurements, diagnoses and comorbidities known by discharge.")
    evaluation_protocol = parser.add_mutually_exclusive_group()
    evaluation_protocol.add_argument("--nested-sites", action="store_true",
                                     help="Select the threshold with inner leave-one-hospital-out validation.")
    evaluation_protocol.add_argument("--within-sites", action="store_true",
                                     help="Use patient folds stratified by hospital and outcome.")
    parser.add_argument("--balance-threshold", action="store_true",
                        help="Maximize the weaker of validation precision and recall.")
    args = parser.parse_args()
    default_name = "cirrhosis-diabetes-readmission-pilot"
    if args.published_label:
        default_name += "-published-label"
    if args.augment_training:
        default_name += "-expanded-training"
    if args.no_tabpfn_ros:
        default_name += "-no-ros"
    if args.tabpfn_ros_ratio is not None:
        default_name += f"-ros-{args.tabpfn_ros_ratio:g}"
    if args.tabpfn_estimators != 1:
        default_name += f"-tabpfn-{args.tabpfn_estimators}-estimators"
    if args.audit_thresholds:
        default_name += "-threshold-audit"
    if args.combine_scores:
        default_name += "-ensemble"
    if args.richer_clinical:
        default_name += "-richer-clinical"
    if args.nested_sites:
        default_name += "-nested-sites"
    if args.within_sites:
        default_name += "-within-sites"
    if args.balance_threshold:
        default_name += "-balanced-threshold"
    output = args.output or ROOT / "results" / default_name
    print(run(
        args.source, output, use_published_label=args.published_label, augment_training=args.augment_training,
        tabpfn_ros=not args.no_tabpfn_ros, tabpfn_estimators=args.tabpfn_estimators,
        audit_thresholds=args.audit_thresholds, combine_scores=args.combine_scores,
        richer_clinical=args.richer_clinical,
        ros_ratio=args.tabpfn_ros_ratio,
        nested_sites=args.nested_sites,
        within_sites=args.within_sites,
        balance_threshold=args.balance_threshold,
    ).to_string(index=False))
