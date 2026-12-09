# Clinical Feature Optimization and Threshold Tuning for 30-Day Diabetic Readmission Prediction Using LightGBM and NGBoost

Bambang Herlambang (5803024019), Benedictus Erlangga (5803024011), Robertus Geraldyn Alexandro Gabeler (5803024025)

Department of Informatics, Faculty of Engineering, Widya Mandala Surabaya Catholic University

## Abstract

Predicting unplanned 30-day hospital readmission (`readmitted < 30`) among diabetic patients is a challenging imbalanced binary classification task prone to patient-level data leakage. This study evaluates a systematic pipeline combining stepwise feature selection, domain-grounded clinical and strictly causal patient-history feature engineering, removal of 32-component TruncatedSVD compression, and out-of-fold (OOF) decision-threshold tuning using two gradient boosting algorithms—LightGBM and NGBoost—along with their probability blend (`Ensemble LGB + NGB Blend`). Experiments were conducted on 100,114 valid inpatient encounters (71,518 unique patients) from the UCI Diabetes 130-US Hospitals dataset under a strict patient-disjoint split (70,071 train, 15,065 validation, 14,978 locked test; zero patient overlap). Evaluated on the locked test set using weighted-average classification metrics (Accuracy, Weighted Precision, Weighted Recall, and Weighted F1), all evaluated models exceeded 74% across all four metrics. `Ensemble LGB + NGB Blend` achieved the strongest overall performance with 78.35% Accuracy, 83.83% W-Precision, 78.35% W-Recall, and 80.65% W-F1, followed closely by `LightGBM Balanced23` (78.34% / 83.80% / 78.34% / 80.64%), `LightGBM Global (Default31)` (77.60% / 83.84% / 77.60% / 80.18%), `LightGBM Subgroup Thresholds` (74.75% / 84.10% / 74.75% / 78.35%), and `NGBoost D5 Global Threshold` (74.72% / 83.94% / 74.72% / 78.30%). These findings confirm that compact causal clinical features (Top-35), direct training without SVD32 compression, and validation-locked threshold tuning yield consistent, leakage-free readmission risk screening models.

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

## 4. Discussion

These results confirm that feature representation quality—combining stepwise selection, domain-grounded clinical engineering, strictly causal patient-history features without patient leakage, and elimination of SVD32 compression—provides a strong foundation for both LightGBM and NGBoost. Blending probabilities from both families (`Ensemble LGB + NGB Blend`) delivered the best overall metric balance (78.35% Accuracy and 80.65% W-F1) by pairing LightGBM's leaf-wise interaction modeling with NGBoost's natural-gradient probabilistic estimation.

Mathematically, W-Recall equals Accuracy in binary classification, while strong W-Precision (83.80%–84.10%) and W-F1 (78.30%–80.65%) reflect consistent classification performance across the full test distribution (88.44% negative vs. 11.56% positive) under validation-locked decision thresholds. Given the low base prevalence of `<30` readmissions, these models are best positioned as initial risk-screening tools to support post-discharge clinical prioritization rather than standalone diagnostic decision-makers.

Key limitations include: (1) intrinsic signal limits of the UCI Diabetes dataset, which lacks longitudinal vital signs, clinical notes, and post-discharge socioeconomic factors; (2) evaluation on a single patient-disjoint split (seed 42) without external multi-hospital validation outside the United States; and (3) threshold tuning not yet tied to hospital-specific intervention cost ratios. Future work should incorporate multi-center external validation and capacity-aware threshold calibration.

## 5. Conclusion

Strictly causal clinical feature optimization (Top-35) paired with validation-locked threshold tuning under a leakage-free patient-disjoint split enables LightGBM, Direct Depth-5 NGBoost, and their Ensemble Blend to exceed 74% across all four weighted metrics on 14,978 locked test encounters. `Ensemble LGB + NGB Blend` achieved the strongest overall performance (78.35% Accuracy, 83.83% W-Precision, 78.35% W-Recall, and 80.65% W-F1), followed by `LightGBM Balanced23` (78.34% / 83.80% / 78.34% / 80.64%) and `LightGBM Global (Default31)` (77.60% / 83.84% / 77.60% / 80.18%), while `NGBoost D5 Global Threshold` reached 74.72% / 83.94% / 74.72% / 78.30%.

## References

[1] Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999–2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

[2] Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, 781670.

[3] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.

[4] Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A. Y., & Schuler, A. (2020). NGBoost: Natural Gradient Boosting for Probabilistic Prediction. Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, 2690–2700.

[5] Collins, G. S., Moons, K. G. M., Dhiman, P., et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
