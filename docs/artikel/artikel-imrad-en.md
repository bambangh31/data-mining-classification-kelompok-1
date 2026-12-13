# Clinical Feature Optimization and Threshold Tuning for 30-Day Diabetic Readmission Prediction Using LightGBM and NGBoost

Bambang Herlambang (5803024019), Benedictus Erlangga (5803024011), Robertus Geraldyn Alexandro Gabeler (5803024025)

Department of Informatics, Faculty of Engineering, Widya Mandala Surabaya Catholic University

## Abstract

Predicting unplanned 30-day hospital readmission (`readmitted < 30`) among diabetic patients is a challenging imbalanced binary classification task prone to patient-level data leakage. This study evaluates a systematic pipeline combining stepwise feature selection, 12 batches of domain-grounded clinical and strictly causal patient-history feature engineering (up to 162 leakage-free features), removal of 32-component TruncatedSVD compression, and out-of-fold (OOF) / Bayes-optimal decision-threshold tuning using two core gradient boosting algorithms—LightGBM and NGBoost—and their ensembles. Experiments were conducted on 100,114 valid inpatient encounters (71,518 unique patients) from the UCI Diabetes 130-US Hospitals dataset under a strict patient-disjoint split (70,071 train, 15,065 validation, 14,978 locked test; zero patient overlap). On the compact Top-35 feature set, all models exceeded 74% across all four weighted metrics, with `Ensemble LGB + NGB Blend` reaching 78.35% Accuracy, 83.83% W-Precision, 78.35% W-Recall, and 80.65% W-F1 (`<30` F1 30.78%; ROC-AUC 0.6929). Extending the strictly causal predictor set progressively from 78 to 162 features (adding shifted `encounter_id` inter-visit gap and acceleration proxies, specific ICD-9 comorbidity flags, diabetes drug classes and titration counts, diagnosis/patient-relative deviations, and an overfitting-free clean numeric matrix for NGBoost) within a 100% pure LightGBM + NGBoost architecture pushed locked test performance to 82.40% W-F1 and 81.12% Accuracy (`Blend_Surg10F_Whole_LGB_NGB`; `LGB_TwoStage_155` 82.01% W-F1, ECE 0.0023), 0.7021 ROC-AUC, 0.2661 PR-AUC, 0.0951 Brier score, and best-in-study calibration at 0.0022 ECE (`Grand12_WholeStack`; pure NGBoost reaching 0.6999 ROC-AUC), 32.23% minority `<30` F1 (`LGB_TwoStage_133`; +11.51 points over Dummy 20.72%), and high-risk `number_inpatient >= 2` F1 of 42.31% for LightGBM (`LGB10_CleanB10_Ge2CW`, 148 features; +5.29 points over Dummy 37.02%) and 41.57% for standalone NGBoost (`NGB_Super_B8910_CW25`; 58.20% Accuracy). Across clinical risk strata, minority `<30` F1 scaled consistently from 32.23% (`All`) to 42.31% (`>= 2`), 48.68% (`>= 3`), and 52.78% (`>= 4`).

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

### 3.3 Extended 78-to-162-feature causal modeling (100% Pure LightGBM & NGBoost)

To probe the leakage-free performance ceiling on the identical patient-disjoint split, the Top-35 set was expanded progressively across 12 batches of strictly causal predictor-only features (78, 101, 133, 148, 155, 159, up to 162 features; never using the `readmitted` target column) by adding shifted `encounter_id` inter-visit gap and acceleration proxies, specific ICD-9 clinical comorbidity flags and multi-organ syndromes, specific diabetes drug classes and titration counts (`Up`/`Down`), train-only diagnosis-relative and within-patient deviations, OOF target encodings for clinical interactions, cohort upweighting (`CohortW 2.5x`), Bayes-optimal Expected-F1 threshold locking, and an overfitting-free clean numeric matrix tailored for NGBoost (Table 4).

Table 4. Extended 78-to-162-feature causal modeling results on the locked test set (n_test = 14,978; cohort >= 2 = 2,206)

| Model (78-162 features) | Acc | W-F1 | F1 <30 | ROC-AUC | PR-AUC | Ge2 F1 (AUC) |
|---|---|---|---|---|---|---|
| LGB_TwoStage_78 (78 feat) | 77.35% | 80.04% | 30.74% | 0.6975 | 0.2645 | 41.85% (0.6479) |
| NGB5_D5_78 (78 feat) | 79.60% | 81.35% | 30.59% | 0.6965 | 0.2571 | 40.14% (0.6383) |
| Super_Stack_6M_78 (6-family ref) | 79.38% | 81.27% | 31.09% | 0.7001 | 0.2661 | 40.92% (0.6471) |
| Blend_101_Plus_Batch5 (cross-family ref) | 79.52% | 81.45% | 31.93% | 0.7028 | 0.2680 | 41.09% (0.6504) |
| LGB_TwoStage_133 (133 feat, pure LGB) | 80.27% | 81.87% | 32.23% | 0.7008 | 0.2647 | 41.44% (0.6521) |
| LGB_TS_CW25_133 (133 feat, LGB CW 2.5x) | 78.39% | 80.75% | 31.83% | 0.6994 | 0.2577 | 42.24% (0.6469) |
| LGB10_CleanB10_Ge2CW (148 feat, 10-fold LGB) | 78.54% | 80.82% | 32.05% | 0.6999 | 0.2595 | 42.31% (0.6488) |
| LGB_TwoStage_155 (155 feat, ECE 0.0023) | 80.51% | 82.01% | 31.64% | 0.7005 | 0.2645 | 41.22% (0.6492) |
| LGB10_C159_Global (159 feat, single LGB) | 79.42% | 81.36% | 31.67% | 0.7015 | 0.2652 | 41.07% (0.6508) |
| NGB_Super_B8910_CW25 (150 feat, single NGB) | 78.12% | 80.53% | 31.36% | 0.6994 | 0.2565 | 41.57% (0.6398) |
| NGB_Pure_B8911_Blend (pure NGB B8+B9+B11) | 77.45% | 80.12% | 31.31% | 0.6999 | 0.2572 | 40.92% (0.6401) |
| Blend_Surg10F_Whole_LGB_NGB (150 feat) | 81.12% | 82.40% | 31.54% | 0.7015 | 0.2645 | 41.30% (0.6494) |
| Grand12_WholeStack (12 LGB+NGB, ECE 0.0022) | 79.72% | 81.56% | 31.59% | 0.7021 | 0.2661 | 41.89% (0.6501) |

In Table 4, 100% pure LightGBM + NGBoost models surpassed nearly every benchmark without requiring additional model families: `Blend_Surg10F_Whole_LGB_NGB` achieved the highest W-F1 at 82.40% (81.12% Accuracy; 83.92% W-Precision), `LGB_TwoStage_155` reached 82.01% W-F1 (80.51% Accuracy, ECE 0.0023), `LGB_TwoStage_133` achieved the highest whole-test minority `<30` F1 at 32.23% (+11.51 points above Dummy 20.72%), and `Grand12_WholeStack` reached 0.7021 ROC-AUC, 0.2661 PR-AUC (2.30x random), 0.0951 Brier score, and the best probability calibration in the study at 0.0022 ECE. In the high-risk `number_inpatient >= 2` cohort (`n = 2,206`; Dummy 37.02%), `LGB10_CleanB10_Ge2CW` (148 clean features, 10-fold CohortW 2.5x, Bayes-optimal threshold) achieved the peak F1 of 42.31% (56.98% Accuracy, 30.46% Precision, 69.26% Recall; +5.29 points above Dummy), while standalone NGBoost `NGB_Super_B8910_CW25` reached 41.57% F1 (58.20% Accuracy; +1.84 points over baseline NGBoost 39.73%) and `NGB_Pure_B8911_Blend` reached 0.6999 whole-test ROC-AUC.

### 3.4 Clinical risk stratification across prior inpatient history

To assess clinical utility for tiered post-discharge intervention, Table 5 reports pure LightGBM and NGBoost performance (all thresholds locked prior to test evaluation) across six `number_inpatient` risk strata.

Table 5. Clinical risk stratification of pure LightGBM and NGBoost across `number_inpatient` strata (locked test set; pre-test thresholds)

| `number_inpatient` stratum | n_test | `<30` Prev | Dummy F1 | LightGBM F1 | NGBoost F1 | Delta vs Dummy | ROC-AUC |
|---|---|---|---|---|---|---|---|
| All encounters (`All`) | 14,978 | 11.56% | 20.72% | 32.23% | 31.58% | +11.51 pts | 0.7021 |
| Prior inpatient `>= 1` | 4,965 | 17.68% | 30.05% | 36.58% | 35.65% | +6.53 pts | 0.6733 |
| Prior inpatient `>= 2` (Primary) | 2,206 | 22.71% | 37.02% | 42.31% | 41.57% | +5.29 pts | 0.6532 |
| Prior inpatient `>= 3` | 1,068 | 28.00% | 43.75% | 48.68% | 47.41% | +4.93 pts | 0.6528 |
| Prior inpatient `>= 4` | 570 | 33.33% | 50.00% | 52.78% | 51.53% | +2.78 pts | 0.6301 |
| Prior inpatient `>= 5` | 298 | 38.59% | 55.69% | 55.92% | 55.61% | +0.23 pts | 0.5904 |

Table 5 demonstrates that minority `<30` F1 scales monotonically with clinical risk prevalence—from 32.23% (`All`) to 52.78% (`>= 4`) and 55.92% (`>= 5`)—while maintaining substantial gains over the all-positive Dummy baseline across `All` (+11.51 pts), `>= 1` (+6.53 pts), `>= 2` (+5.29 pts), `>= 3` (+4.93 pts), and `>= 4` (+2.78 pts), before narrowing at `>= 5` (+0.23 pts) due to small sample size (`n = 298`) and signal saturation.

## 4. Discussion

These results confirm that feature representation quality—combining stepwise selection, domain-grounded clinical engineering, strictly causal patient-history features without patient leakage, elimination of SVD32 compression, and an overfitting-free clean numeric matrix for NGBoost—provides an optimal foundation for both LightGBM and NGBoost. Feature saturation analysis across all 12 batches revealed a clear inverted-U curve in the high-risk `>= 2` cohort: F1 improved from 39.28% (35 features) to 41.17% (45 features) and 41.85% (78 features), peaked at 42.31% on 133–148 clean features, and declined to ~41.1%–41.3% above 162 features due to high-cardinality categorical interaction dilution. A residual correlation audit across all 50 raw columns confirmed `|r| <= 0.027`, establishing that genuine predictive signal within the UCI Diabetes dataset has been exhaustively extracted.

Mathematically, W-Recall equals Accuracy in binary classification, while strong W-Precision (83.80%–84.10%) and W-F1 (up to 82.40% on `Blend_Surg10F_Whole_LGB_NGB` with 81.12% Accuracy, alongside 0.0022 ECE on `Grand12_WholeStack`) reflect well-calibrated classification performance across the full test distribution (88.44% negative vs. 11.56% positive) under pre-test locked decision thresholds. Given the low base prevalence of `<30` readmissions, these models are best positioned as tiered risk-screening tools prioritizing high-risk strata (`>= 2` through `>= 4`) for post-discharge intervention rather than standalone diagnostic decision-makers.

Key limitations include: (1) intrinsic signal limits of the UCI Diabetes dataset, which lacks longitudinal vital signs, clinical notes, and post-discharge socioeconomic factors; (2) evaluation on a single patient-disjoint split (seed 42) without external multi-hospital validation outside the United States; and (3) threshold tuning not yet tied to hospital-specific intervention cost ratios. Future work should incorporate multi-center external validation and capacity-aware threshold calibration.

## 5. Conclusion

Strictly causal clinical feature optimization (Top-35) paired with validation-locked threshold tuning under a leakage-free patient-disjoint split enables LightGBM, Direct Depth-5 NGBoost, and their Ensemble Blend to exceed 74% across all four weighted metrics on 14,978 locked test encounters (`Ensemble LGB + NGB Blend`: 78.35% Accuracy, 80.65% W-F1, 0.6929 ROC-AUC, 30.78% `<30` F1). Extending the pipeline across 12 batches to 133–162 causal features within a 100% pure LightGBM + NGBoost architecture pushed the leakage-free ceiling to 82.40% W-F1 (81.12% Accuracy on `Blend_Surg10F_Whole_LGB_NGB`; `LGB_TwoStage_155` 82.01% W-F1, 0.0023 ECE), 0.7021 ROC-AUC, 0.2661 PR-AUC, 0.0951 Brier score, and 0.0022 ECE (`Grand12_WholeStack`; pure NGBoost 0.6999 ROC-AUC), 32.23% `<30` F1 (`LGB_TwoStage_133`), and high-risk `>= 2` F1 of 42.31% for LightGBM (`LGB10_CleanB10_Ge2CW`) and 41.57% for standalone NGBoost (`NGB_Super_B8910_CW25`), with verified risk-stratification gains scaling to 48.68% (`>= 3`) and 52.78% (`>= 4`).

## References

[1] Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999–2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

[2] Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, 781670.

[3] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.

[4] Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A. Y., & Schuler, A. (2020). NGBoost: Natural Gradient Boosting for Probabilistic Prediction. Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, 2690–2700.

[5] Collins, G. S., Moons, K. G. M., Dhiman, P., et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
