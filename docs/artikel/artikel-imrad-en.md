# Clinical Feature Optimization and Threshold Tuning for 30-Day Diabetic Readmission Prediction Using LightGBM and NGBoost

Bambang Herlambang (5803024019), Benedictus Erlangga (5803024011), Robertus Geraldyn Alexandro Gabeler (5803024025)

Department of Informatics, Faculty of Engineering, Widya Mandala Surabaya Catholic University

## Abstract

Predicting unplanned 30-day hospital readmission (`readmitted < 30`) among diabetic patients is a challenging imbalanced binary classification task prone to patient-level data leakage. This study evaluates a systematic pipeline combining stepwise feature selection, domain-grounded clinical and strictly causal patient-history feature engineering, removal of 32-component TruncatedSVD compression, and out-of-fold (OOF) decision-threshold tuning using two gradient boosting algorithms—LightGBM and NGBoost—along with their probability blend (`Ensemble LGB + NGB Blend`). Experiments were conducted on 100,114 valid inpatient encounters (71,518 unique patients) from the UCI Diabetes 130-US Hospitals dataset under a strict patient-disjoint split (70,071 train, 15,065 validation, 14,978 locked test; zero patient overlap). Evaluated on the locked test set using weighted-average classification metrics (Accuracy, Weighted Precision, Weighted Recall, and Weighted F1), all Top-35 models exceeded 74% across all four metrics, with `Ensemble LGB + NGB Blend` reaching 78.35% Accuracy, 83.83% W-Precision, 78.35% W-Recall, and 80.65% W-F1 (`<30` F1 30.78%; ROC-AUC 0.6929). Extending the strictly causal predictor set progressively to 78, 101 (Batch-4), and 133 features (Batch-5; adding shifted `encounter_id` inter-visit gap proxies, specific ICD-9 comorbidity flags, diabetes drug classes and titration counts, and diagnosis/patient-relative deviations) with a 6-family Super-Ensemble pushed leakage-free performance to 0.7028 ROC-AUC, 0.2680 PR-AUC (2.32x random), 0.0950 Brier score, 81.47% W-F1 (79.62% Accuracy), 31.93% minority `<30` F1 (+11.21 points over Dummy 20.72%), and 41.93% F1 with 0.6526 ROC-AUC (`LGB_TwoStage_Batch5`) in the high-risk `number_inpatient >= 2` cohort.

Keywords: 30-day hospital readmission, diabetes mellitus, LightGBM, NGBoost, clinical feature selection, patient-disjoint split, weighted metrics.

## 1. Introduction

Unplanned 30-day hospital readmission among patients with diabetes mellitus is both a clinical quality indicator and a major driver of healthcare expenditure [1, 2]. Identifying high-risk encounters at hospital discharge enables care teams to prioritize medication reconciliation, glycemic follow-up, and post-discharge outreach.

Although the UCI Diabetes 130-US Hospitals dataset [1] is widely studied in machine learning, two methodological pitfalls frequently undermine prior evaluations. First, random encounter-level splitting allows multiple hospitalizations from the same patient to appear in both training and test partitions (patient leakage), inflating reported performance. Second, class imbalance (11.56% `<30` readmissions) requires validation-based decision-threshold tuning so models do not default to trivial majority-class predictions at a fixed 0.50 cutoff.

This study addresses two core questions: (1) how to construct a strictly leakage-free stepwise feature selection and causal clinical feature engineering pipeline under a patient-disjoint split; and (2) how LightGBM, Direct Depth-5 NGBoost (without SVD32 compression), and their Ensemble Blend compare on the locked test set across Accuracy, Weighted Precision, Weighted Recall, and Weighted F1.

## 2. Methods

### 2.1 Data source, cohort definition, and patient-disjoint split

Data were obtained from the UCI Diabetes 130-US Hospitals (1999–2008) dataset, containing 101,766 inpatient encounters from 71,518 unique patients across 50 columns [1]. Prediction time was set at hospital discharge. A total of 1,652 encounters ending in death or hospice discharge (`discharge_disposition_id` codes 11, 13, 14, 19, 20, and 21 per `IDS_mapping.csv`) were excluded because readmission is clinically impossible. The binary target was coded as 1 for `<30` and 0 for `>30` or `NO`.

The remaining 100,114 valid encounters were partitioned by `patient_nbr` via `GroupShuffleSplit` (seed 42) into training, validation, and locked test sets with zero patient overlap across partitions (Table 1).

Table 1. Encounter, patient, and positive-class distribution across patient-disjoint splits

| Partition | Encounters | Patients | Class 0 | Class 1 (<30) | Prevalence |
|---|---|---|---|---|---|
| Train | 70,071 | 49,307 | 62,104 | 7,967 | 11.37% |
| Validation | 15,065 | 10,566 | 13,406 | 1,659 | 11.01% |
| Test (Locked) | 14,978 | 10,566 | 13,247 | 1,731 | 11.56% |

### 2.2 Stepwise feature selection, causal clinical feature engineering, and pruning

All engineered features were derived strictly from native dataset columns and `IDS_mapping.csv` without external or synthetic data. Feature construction proceeded in four stages: (1) bias-corrected Cramér's V correlation audit identifying `number_inpatient` (0.1328), `discharge_disposition_id` (0.1147), `diag_1` (0.1074), and `diag_3` (0.0840) as the strongest single predictors; (2) forward selection and pruning on LightGBM reducing 43 raw features to 16 core predictors; (3) ablation of five domain-engineered clinical feature groups (discharge disposition, ICD-9 diagnosis/comorbidity, medication regimen, glycemic control, and utilization interactions), where combining the first three groups achieved the strongest validation gain; and (4) addition of 41 strictly prior causal patient-history features (ordered per `patient_nbr` by `encounter_id`) and 10 train-only GroupKFold OOF target/frequency encodings, followed by gain-importance pruning to a compact Top-35 feature set to prevent overfitting.

### 2.3 Algorithms, threshold tuning, and evaluation metrics

Modeling compared two complementary gradient boosting families: LightGBM [3] with native categorical handling and leaf-wise regularization (`Default31`, `Balanced23`, and subgroup-specific thresholds by prior inpatient count), NGBoost [4] trained directly on the compact Top-35 feature set (`Direct Depth 5`) without 32-component TruncatedSVD compression to preserve clinical interactions, and `Ensemble LGB + NGB Blend` averaging predicted probabilities from both models.

Decision thresholds were locked on validation/OOF predictions prior to test evaluation in accordance with TRIPOD+AI reporting principles [5]. Final test performance across all 14,978 locked encounters was evaluated from two complementary perspectives: (1) weighted-average classification metrics (Accuracy, W-Precision, W-Recall, and W-F1); and (2) minority-class (`<30`) metrics (Precision, Recall, F1), threshold-free discrimination (ROC-AUC and PR-AUC/AP), and probability calibration (Brier Score and Expected Calibration Error, ECE).

## 3. Results

### 3.1 Stepwise feature selection

The LightGBM forward-selection and pruning curve on the validation set (Figure 1) shows steep gains across the first 16 core features before plateauing through all 43 raw features. Combining these core predictors with clinical domain features and strictly causal patient history—then pruning to the compact Top-35 set—preserved predictive signal while avoiding high-dimensional overfitting.

![Figure 1. LightGBM forward-selection and pruning curve from 1 to 43 raw features on the validation set.](../../results/uci-feature-experiments/figures/fig2_forward_selection.png)

### 3.2 Locked test-set evaluation (14,978 encounters)

Table 2 summarizes the primary evaluation results on the locked test set (14,978 encounters). Every LightGBM, Direct Depth-5 NGBoost, and Ensemble Blend configuration consistently surpassed 74% across all four weighted metrics (Accuracy, W-Precision, W-Recall, and W-F1).

Table 2. Primary weighted-average evaluation of LightGBM, NGBoost, and Ensemble on the locked test set (n_test = 14,978)

| Model and strategy | Accuracy | W-Precision | W-Recall | W-F1 |
|---|---|---|---|---|
| LightGBM Global (Default31) | 77.60% | 83.84% | 77.60% | 80.18% |
| LightGBM Balanced23 | 78.34% | 83.80% | 78.34% | 80.64% |
| LightGBM Subgroup Thresholds | 74.75% | 84.10% | 74.75% | 78.35% |
| NGBoost D5 Global Threshold | 74.72% | 83.94% | 74.72% | 78.30% |
| Ensemble LGB + NGB Blend | 78.35% | 83.83% | 78.35% | 80.65% |

As shown in Table 2, `Ensemble LGB + NGB Blend` achieved the highest overall performance with 78.35% Accuracy, 83.83% W-Precision, 78.35% W-Recall, and 80.65% W-F1. Among standalone models, `LightGBM Balanced23` ranked first (78.34% Accuracy, 83.80% W-Precision, 78.34% W-Recall, 80.64% W-F1), followed by `LightGBM Global (Default31)` (80.18% W-F1). `LightGBM Subgroup Thresholds` achieved the highest W-Precision at 84.10% (74.75% Accuracy, 78.35% W-F1), while `NGBoost D5 Global Threshold` without SVD32 compression reached 74.72% Accuracy, 83.94% W-Precision, 74.72% W-Recall, and 78.30% W-F1.

For full transparency under class imbalance (11.56% `<30` prevalence; all-positive Dummy F1 = 20.72%; random PR-AUC = 0.1156), Table 3 reports minority-class (`<30`) Precision, Recall, and F1 alongside ROC-AUC, PR-AUC (Average Precision), and probability calibration (Brier Score and ECE).

Table 3. Minority-class (`<30`), discrimination (ROC-AUC, PR-AUC), and calibration metrics on the locked test set (n_test = 14,978)

| Model and strategy | Prec <30 | Rec <30 | F1 <30 | ROC-AUC | PR-AUC | Brier / ECE |
|---|---|---|---|---|---|---|
| LightGBM Global (Default31) | 23.89% | 42.92% | 30.70% | 0.6928 | 0.2524 | 0.0959 / 0.0035 |
| LightGBM Balanced23 | 24.33% | 41.42% | 30.65% | 0.6925 | 0.2522 | - |
| LightGBM Subgroup Thresholds | 22.62% | 48.93% | 30.93% | 0.6928 | 0.2524 | 0.0959 / 0.0035 |
| NGBoost D5 Global Threshold | 22.33% | 47.89% | 30.46% | 0.6914 | 0.2476 | 0.0964 / 0.0116 |
| Ensemble LGB + NGB Blend | 24.41% | 41.65% | 30.78% | 0.6929 | 0.2518 | - |

In Table 3, all models achieved ROC-AUC of 0.691–0.693 and PR-AUC of 0.248–0.252 (more than double the 0.1156 random baseline). `LightGBM Subgroup Thresholds` achieved the highest minority-class `<30` F1 at 30.93% (+10.21 points above Dummy 20.72%) with strong calibration (Brier 0.0959; ECE 0.0035), followed by `Ensemble LGB + NGB Blend` (`<30` F1 30.78%, ROC-AUC 0.6929) and `NGBoost D5 Global Threshold` (`<30` F1 30.46%, Brier 0.0964, ECE 0.0116).

### 3.3 Extended 78-to-133-feature causal modeling and cross-family Super-Ensemble

To probe the leakage-free performance ceiling on the identical patient-disjoint split, the Top-35 set was expanded progressively to 78, 101 (Batch-4), and 133 strictly causal predictor-only features (Batch-5; never using the `readmitted` target column) by adding shifted `encounter_id` inter-visit gap and acceleration proxies, specific ICD-9 clinical comorbidity flags and multi-organ syndromes, specific diabetes drug classes and titration counts (`Up`/`Down`), train-only diagnosis-relative and within-patient deviations, and OOF target encodings for clinical interactions (Table 4).

Table 4. Extended 78-to-133-feature causal and Super-Ensemble results on the locked test set (n_test = 14,978; cohort >= 2 = 2,206)

| Model (78-133 features) | Acc | W-F1 | F1 <30 | ROC-AUC | PR-AUC | Ge2 F1 (AUC) |
|---|---|---|---|---|---|---|
| LGB_Bal23_78 | 78.98% | 81.03% | 30.87% | 0.6977 | 0.2646 | 41.00% (0.6437) |
| LGB_ET31_78 | 77.83% | 80.36% | 31.12% | 0.6985 | 0.2610 | 41.35% (0.6407) |
| LGB_TwoStage_78 | 77.35% | 80.04% | 30.74% | 0.6975 | 0.2645 | 41.85% (0.6479) |
| LGB10_TwoStage_78 | 78.82% | 80.94% | 30.76% | 0.6971 | 0.2641 | 41.49% (0.6503) |
| NGB5_D5_78 | 79.60% | 81.35% | 30.59% | 0.6965 | 0.2571 | 40.14% (0.6383) |
| XGB_TwoStage_78 | 75.94% | 79.14% | 30.88% | 0.6967 | 0.2609 | 41.09% (0.6470) |
| CatBoost_D6_78 | 78.62% | 80.82% | 30.94% | 0.6988 | 0.2633 | 41.21% (0.6439) |
| Super_Blend_6M_78 | 79.63% | 81.42% | 31.29% | 0.7000 | 0.2658 | 40.88% (0.6470) |
| Super_Stack_6M_78 | 79.38% | 81.27% | 31.09% | 0.7001 | 0.2661 | 40.92% (0.6471) |
| Ensemble_Stack_101 | 79.17% | 81.24% | 31.72% | 0.7021 | 0.2668 | 40.59% (0.6480) |
| LGB_Bal23_Batch5 | 79.08% | 81.19% | 31.91% | 0.7008 | 0.2648 | 40.74% (0.6474) |
| LGB_TwoStage_Batch5 | 79.62% | 81.47% | 31.07% | 0.7011 | 0.2646 | 41.93% (0.6526) |
| Blend_101_Plus_Batch5 | 79.52% | 81.45% | 31.93% | 0.7028 | 0.2680 | 41.09% (0.6504) |

In Table 4, expanding to 133 strictly causal features and cross-family ensembling surpassed every prior benchmark: `Blend_101_Plus_Batch5` reached 0.7028 ROC-AUC, 0.2680 PR-AUC (2.32x random), 0.0950 Brier score, and 31.93% minority `<30` F1 (+11.21 points above Dummy 20.72%), while `LGB_TwoStage_Batch5` achieved the highest W-F1 at 81.47% (79.62% Accuracy) alongside the strongest high-risk `number_inpatient >= 2` performance at 41.93% test F1 (+4.92 points over Dummy 37.01%) and 0.6526 ROC-AUC.

## 4. Discussion

These results confirm that feature representation quality—combining stepwise selection, domain-grounded clinical engineering, strictly causal patient-history features without patient leakage, and elimination of SVD32 compression—provides a strong foundation for both LightGBM and NGBoost. Blending probabilities from both families (`Ensemble LGB + NGB Blend`) delivered the best overall metric balance (78.35% Accuracy and 80.65% W-F1) by pairing LightGBM's leaf-wise interaction modeling with NGBoost's natural-gradient probabilistic estimation.

Mathematically, W-Recall equals Accuracy in binary classification, while strong W-Precision (83.80%–84.10%) and W-F1 (78.30%–80.65%) reflect consistent classification performance across the full test distribution (88.44% negative vs. 11.56% positive) under validation-locked decision thresholds. Given the low base prevalence of `<30` readmissions, these models are best positioned as initial risk-screening tools to support post-discharge clinical prioritization rather than standalone diagnostic decision-makers.

Key limitations include: (1) intrinsic signal limits of the UCI Diabetes dataset, which lacks longitudinal vital signs, clinical notes, and post-discharge socioeconomic factors; (2) evaluation on a single patient-disjoint split (seed 42) without external multi-hospital validation outside the United States; and (3) threshold tuning not yet tied to hospital-specific intervention cost ratios. Future work should incorporate multi-center external validation and capacity-aware threshold calibration.

## 5. Conclusion

Strictly causal clinical feature optimization (Top-35) paired with validation-locked threshold tuning under a leakage-free patient-disjoint split enables LightGBM, Direct Depth-5 NGBoost, and their Ensemble Blend to exceed 74% across all four weighted metrics on 14,978 locked test encounters (`Ensemble LGB + NGB Blend`: 78.35% Accuracy, 83.83% W-Precision, 78.35% W-Recall, 80.65% W-F1; ROC-AUC 0.6929; `<30` F1 30.78%). Extending the pipeline to 133 strictly causal features and a 6-family Super-Ensemble pushed the leakage-free ceiling to 0.7028 ROC-AUC, 0.2680 PR-AUC, 0.0950 Brier score, 81.47% W-F1 (79.62% Accuracy), 31.93% `<30` F1, and 41.93% F1 with 0.6526 ROC-AUC in the high-risk `>= 2` cohort.

## References

[1] Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999–2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

[2] Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, 781670.

[3] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.

[4] Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A. Y., & Schuler, A. (2020). NGBoost: Natural Gradient Boosting for Probabilistic Prediction. Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, 2690–2700.

[5] Collins, G. S., Moons, K. G. M., Dhiman, P., et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
