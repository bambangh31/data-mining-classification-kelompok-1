# Clinical Feature Optimization, Threshold Tuning, and High-Risk Cohort Modeling for 30-Day Hospital Readmission Prediction in Diabetic Patients Using LightGBM and NGBoost

Bambang Herlambang (5803024019), Benedictus Erlangga (5803024011), Robertus Geraldyn Alexandro Gabeler (5803024025)

Department of Informatics, Faculty of Engineering, Widya Mandala Surabaya Catholic University

## Abstract

Predicting unplanned 30-day hospital readmission (`readmitted < 30`) among diabetic patients is a challenging imbalanced binary classification task prone to patient-level data leakage. This study evaluates a systematic improvement pipeline combining stepwise feature selection, domain-grounded clinical and strictly causal patient-history feature engineering, removal of 32-component TruncatedSVD compression, and out-of-fold (OOF) decision-threshold optimization using two gradient boosting algorithms: LightGBM and NGBoost. Experiments were conducted on 100,114 valid inpatient encounters (71,518 unique patients) from the UCI Diabetes 130-US Hospitals dataset under a strict patient-disjoint split (70,071 train, 15,065 validation, 14,978 locked test; zero patient overlap). Across the full test cohort (11.56% positive prevalence; all-positive Dummy F1 = 20.72%), weighted-average evaluation exceeded 74% across all four classification metrics: the LightGBM + NGBoost Ensemble Blend reached 78.35% accuracy/weighted recall, 83.83% weighted precision, and 80.65% weighted F1 (LightGBM Global: 77.60% / 83.84% / 80.18%; Direct Depth-5 NGBoost: 74.72% / 83.94% / 78.30%), while LightGBM achieved 80.85% test accuracy under the HighAcc_80pct policy. On the minority `<30` readmission class itself, LightGBM achieved 30.93% test F1 via subgroup-specific thresholds (+10.21 percentage points over Dummy), strong probability calibration (Brier score 0.0959; ECE 0.0035), and a Top-5% clinical prioritization lift of 3.20x (PPV 36.98%). Eliminating SVD32 compression raised Direct Depth-5 NGBoost from a historical Week-12 test F1 of 26.06% to 30.46% (ROC-AUC 0.6914) and increased recall more than sixfold among patients without prior inpatient admissions (from 3.28% to 20.98%). Within the high-risk recurrent-admission cohort (`number_inpatient >= 2`; n_test = 2,206; 501 positives; Dummy F1 = 37.01%), the pre-test-selected primary model (`V4_TwoStage_Weighted`, LightGBM) reached 41.17% test F1, whereas the LightGBM + NGBoost blend (`Blend_LGB_NGB` v3) achieved the highest exploratory test F1 of 41.29% (+4.28 points over Dummy) alongside the highest overall test ROC-AUC of 0.6956. Sensitivity analyses on narrower cohorts (`>= 5`: +0.27 points vs. Dummy; `>= 6`: 0.00 points vs. Dummy) confirm that `number_inpatient >= 2` is the most operationally meaningful high-risk threshold for clinical prioritization.

Keywords: 30-day hospital readmission, diabetes mellitus, LightGBM, NGBoost, clinical feature engineering, patient-disjoint split, TRIPOD+AI.

## 1. Introduction

Unplanned hospital readmission within 30 days of discharge among patients with diabetes mellitus is both a major quality-of-care indicator and a substantial financial burden on healthcare systems [1, 2]. Accurately identifying high-risk encounters at the time of hospital discharge enables clinical teams to prioritize medication reconciliation, glycemic monitoring, and post-discharge follow-up interventions.

Although the UCI Diabetes 130-US Hospitals dataset [1] is widely used in clinical machine learning benchmarks, two methodological pitfalls frequently undermine published results. First, random encounter-level splitting allows multiple hospitalizations from the same patient to appear in both training and test sets (patient leakage), producing artificially inflated performance estimates. Second, severe class imbalance (approximately 11.5% positive rate for `< 30` readmission) renders raw accuracy misleading, while naive resampling methods such as Random Oversampling (ROS) often degrade probability calibration without improving F1 once classification thresholds are tuned fairly.

In the initial phase of our project (Weeks 12–13), modeling with a shared 32-component TruncatedSVD representation yielded a historical test F1 of 26.06% (AP 0.2068) for NGBoost and 22.65% for Rotation Forest, with NGBoost recall dropping to only 3.28% among patients with zero prior inpatient visits. Furthermore, adding ROS to NGBoost produced nearly identical validation F1 compared to unresampled NGBoost after threshold alignment (0.2534 vs. 0.2540).

This study addresses three research questions: (1) how much discrimination and F1 gain can be achieved through stepwise feature selection, strictly causal clinical feature engineering, and importance-based pruning on LightGBM and NGBoost without data leakage; (2) whether training NGBoost directly on compact engineered features (Direct Depth 5 without SVD32) resolves the recall collapse in patients without prior inpatient history; and (3) how far F1 can be validly improved above the Dummy baseline (37.01%) in the high-risk `number_inpatient >= 2` cohort, and how sensitive those gains are when narrowing the cohort to `>= 5` and `>= 6`.

## 2. Methods

### 2.1 Data source, cohort definition, and patient-disjoint split

We used the UCI Diabetes 130-US Hospitals (1999–2008) dataset containing 101,766 inpatient encounters from 71,518 unique patients across 50 attributes [1]. Prediction time was defined at hospital discharge. A total of 1,652 encounters with deceased or hospice discharge dispositions (`discharge_disposition_id` codes 11, 13, 14, 19, 20, and 21 per `IDS_mapping.csv`) were excluded because they cannot clinically experience readmission. The binary target was coded as 1 for `<30` days and 0 for `>30` days or `NO`.

The remaining 100,114 valid encounters were partitioned by `patient_nbr` using `GroupShuffleSplit` (seed 42) into training, validation, and locked test sets with zero patient overlap across splits (Table 1). High-risk subgroup optimization focused on patients with recurrent inpatient history (`number_inpatient >= 2`), comprising 2,206 test encounters from 1,148 patients with 501 positive events (22.71% prevalence).

Table 1. Encounter, unique patient, and positive-class distribution across patient-disjoint splits

| Split | Encounters | Patients | Class 0 | Class 1 (<30) | Prevalence |
|---|---|---|---|---|---|
| Train | 70,071 | 49,307 | 62,104 | 7,967 | 11.37% |
| Validation | 15,065 | 10,566 | 13,406 | 1,659 | 11.01% |
| Test (Locked) | 14,978 | 10,566 | 13,247 | 1,731 | 11.56% |
| Test High-Risk >= 2 | 2,206 | 1,148 | 1,705 | 501 | 22.71% |

### 2.2 Feature selection, causal clinical engineering, and pruning

All engineered features were derived 100% from original dataset columns and `IDS_mapping.csv` without synthetic or external data. Feature construction proceeded in four stages: (1) bias-corrected Cramér's V association audit and sequential 1-to-4 feature combinations; (2) 22-step forward selection and pruning with LightGBM reducing 43 raw features to 16 core predictors; (3) ablation of five clinical feature groups—FE1 discharge clinical status, FE2 ICD-9 diagnosis groups and comorbidities, FE3 medication regimen and titration, FE4 glycemic control, and FE5 utilization/LACE interactions—where combining FE1+FE2+FE3 (34 features) achieved the best validation gain; and (4) expansion to 85 unified features by adding 41 strictly causal patient-history features (ordered per `patient_nbr` by `encounter_id` and shifted so each encounter uses strictly prior visits) plus 10 out-of-fold target/frequency encodings fitted via patient-grouped K-fold strictly inside the training set.

To prevent overfitting (confirmed against a 119-feature negative control), the 85 features were pruned by gain importance to a compact Top-35 set. For high-risk cohort optimization (v2–v4), five causal escalation features (recurrent primary diagnosis, inpatient acceleration, medication surge, length-of-stay surge, and facility-referral history) were added to form the Top-40 set.

### 2.3 Algorithms, threshold policies, and TRIPOD+AI reporting protocol

Modeling focused on two complementary gradient boosting frameworks: LightGBM [3] (leaf-wise tree regularization and native categorical support) and NGBoost [4] trained directly on compact features (Direct Depth 3, 4, and 5 without SVD32 compression) to preserve nonlinear clinical interactions and probabilistic calibration. Evaluation followed two tracks: (1) whole-cohort evaluation (14,978 test encounters) under OOF-tuned `F1_Optimal`, `HighAcc_80pct` (preserving >= 80% accuracy), subgroup-specific thresholds (`number_inpatient` = 0, 1, 2+), and Top-Decile Lift prioritization; and (2) high-risk cohort optimization (`number_inpatient >= 2`, v1–v4) covering cohort weighting, two-stage architectures, blending, and logit stacking.

In alignment with the TRIPOD+AI clinical prediction reporting guidelines [5], the pre-test-selected primary model was locked using combined validation and OOF selection criteria prior to inspecting test outcomes, and was explicitly separated from exploratory cross-candidate peak test scores and validation-only threshold scores.

## 3. Results

### 3.1 Feature selection and clinical feature-engineering ablation

Association auditing identified `number_inpatient` (Cramér's V = 0.1328), `discharge_disposition_id` (0.1147), `diag_1` (0.1074), and `diag_3` (0.0840) as the strongest single predictors of 30-day readmission. Forward selection and pruning compressed 43 raw features into 16 core predictors (validation F1 28.57%, ROC-AUC 0.6776). Adding the helpful clinical groups FE1+FE2+FE3 (34 features) raised validation F1 to 29.00% and ROC-AUC to 0.6796 (Table 2 and Figure 1).

Table 2. Ablation of clinical feature-engineering groups FE1–FE5 on LightGBM validation

| Configuration | Features | Val F1 | Val ROC-AUC | Val AP |
|---|---|---|---|---|
| FE0_Best_Forward_Selected | 16 | 28.57% | 0.6776 | 0.2338 |
| FE_Single_FE1_discharge_clinical | 21 | 28.69% | 0.6774 | 0.2353 |
| FE_Single_FE2_icd9_comorbidity | 23 | 28.91% | 0.6791 | 0.2365 |
| FE_Single_FE3_medication_regimen | 22 | 28.70% | 0.6771 | 0.2341 |
| FE_Single_FE4_glycemic_control | 20 | 28.63% | 0.6762 | 0.2319 |
| FE_Single_FE5_utilization_lace | 24 | 28.27% | 0.6762 | 0.2352 |
| FE_Combined_Helpful (FE1+FE2+FE3) | 34 | 29.00% | 0.6796 | 0.2367 |

![Figure 1. LightGBM forward selection and pruning trajectory from 1 to 43 features on the validation set.](../../results/uci-feature-experiments/figures/fig2_forward_selection.png)

### 3.2 Whole-cohort test evaluation (14,978 encounters)

Incorporating strictly causal patient history and pruning to Top-35 features substantially improved both algorithms over the 43-feature baseline and historical Week-12 models (Table 3 and Figure 2). Under `F1_Optimal`, single LightGBM models reached up to 30.79% test F1 (ROC-AUC 0.6939 for `ExtraTrees31`) and the LightGBM + NGBoost blend achieved 30.78% test F1 (78.35% accuracy). Under `HighAcc_80pct`, `LGB_T3_Balanced23` achieved the highest test accuracy of 80.85% while maintaining 30.32% F1.

Table 3. LightGBM, Direct NGBoost, and 2-model ensemble comparison on Top-35 features (n_test = 14,978)

| Configuration | Val F1 | Test Acc | Test F1 | Test AUC | Test Acc (80%) |
|---|---|---|---|---|---|
| LGB_T1_Default31 | 30.72% | 77.60% | 30.70% | 0.6928 | 80.69% |
| LGB_T2_Shallow15_Reg | 30.52% | 76.56% | 30.79% | 0.6920 | 80.43% |
| LGB_T3_Balanced23 | 30.60% | 78.34% | 30.65% | 0.6925 | 80.85% |
| LGB_T4_ExtraTrees31 | 30.61% | 76.15% | 30.77% | 0.6939 | 80.66% |
| NGB_T1_D3_150 | 29.91% | 76.89% | 30.15% | 0.6890 | 80.34% |
| NGB_T2_D4_180 | 30.11% | 75.62% | 30.20% | 0.6903 | 80.23% |
| NGB_T3_D5_180 | 30.22% | 74.72% | 30.46% | 0.6914 | 80.43% |
| Ensemble_LGB_NGB_Blend | 30.75% | 78.35% | 30.78% | 0.6929 | 80.50% |

Removing SVD32 compression proved decisive for NGBoost: `NGB_T3_D5_180` rose +4.40 F1 points over historical Week-12 NGBoost (26.06% to 30.46%) with 0.6914 ROC-AUC. Applying subgroup-specific thresholds (`number_inpatient` = 0, 1, 2+) further increased whole-cohort LightGBM minority-class (`<30`) test F1 to 30.93% (+10.21 points above all-positive Dummy 20.72%) while maintaining excellent probability calibration (Brier score 0.0959; ECE 0.0035). Evaluated using weighted averages across both classes, all primary models exceeded 74% on accuracy, weighted precision, weighted recall, and weighted F1 (up to 80.65%; Table 4).

Table 4. Weighted-average and minority-class (`<30`) test-set performance with calibration (n_test = 14,978)

| Model and strategy | Acc (W-Rec) | W-Prec | W-F1 | Prec / Rec <30 | F1 <30 | ECE |
|---|---|---|---|---|---|---|
| LightGBM Global (Default31) | 77.60% | 83.84% | 80.18% | 23.89% / 42.92% | 30.70% | 0.0035 |
| LightGBM Balanced23 | 78.34% | 83.80% | 80.64% | 24.33% / 41.42% | 30.65% | - |
| LightGBM Subgroup Thresholds | 74.75% | 84.10% | 78.35% | 22.62% / 48.93% | 30.93% | 0.0035 |
| NGBoost D5 Global Threshold | 74.72% | 83.94% | 78.30% | 22.33% / 47.89% | 30.46% | 0.0116 |
| Ensemble LGB + NGB Blend | 78.35% | 83.83% | 80.65% | 24.41% / 41.65% | 30.78% | - |

![Figure 2. Test-set progression in accuracy, positive-class F1, and ROC-AUC for LightGBM and NGBoost.](../../results/uci-feature-experiments/figures/fig5_lgbm_ngboost_progression.png)

### 3.3 Subgroup error analysis and clinical risk prioritization

Stratified error analysis by prior inpatient count confirmed a major recovery among patients without prior hospitalizations (`number_inpatient = 0`, n = 10,013): NGBoost recall jumped more than sixfold from 3.28% (Week-12 SVD32) to 20.98% (`NGB_T3_D5_180`, F1 21.03%), matching LightGBM (recall 19.93%, F1 21.17%).

For capacity-constrained hospital discharge workflows, Top-Decile Lift evaluation (Table 5) demonstrated that flagging only the highest-risk 5% of encounters with LightGBM (749 test visits) captured 277 readmissions at a Positive Predictive Value (PPV) of 36.98%—a 3.20x enrichment over random selection (11.56% base rate). At Top-10% (1,498 visits), the model captured 26.29% of all 30-day readmissions with a 2.63x lift.

Table 5. Clinical risk prioritization (Top-5%, Top-10%, and Top-20% lift) on the test set (n_test = 14,978)

| Model | Risk tier | Flagged | TP | PPV (Prec) | Recall | Lift |
|---|---|---|---|---|---|---|
| LightGBM_Top35 | Top 5% | 749 | 277 | 36.98% | 16.00% | 3.20x |
| LightGBM_Top35 | Top 10% | 1,498 | 455 | 30.37% | 26.29% | 2.63x |
| LightGBM_Top35 | Top 20% | 2,996 | 721 | 24.07% | 41.65% | 2.08x |
| NGBoost_D5_Top35 | Top 5% | 749 | 258 | 34.45% | 14.90% | 2.98x |
| NGBoost_D5_Top35 | Top 10% | 1,498 | 454 | 30.31% | 26.23% | 2.62x |
| Ensemble_LGB_NGB | Top 5% | 749 | 274 | 36.58% | 15.83% | 3.17x |

### 3.4 High-risk cohort optimization (`number_inpatient >= 2`) and sensitivity analysis

Within the high-risk `number_inpatient >= 2` cohort (n_test = 2,206; 501 positives; 22.71% prevalence), the all-positive Dummy baseline achieved 37.01% F1. Four iterative optimization rounds (v1–v4) consistently widened the margin over Dummy (Table 6).

The pre-test-selected primary model (`V4_TwoStage_Weighted`, cohort-weighted two-stage LightGBM) reached 41.17% test F1 (precision 28.92%, recall 71.46%), improving +0.31 points over the v3 pre-test winner (40.86%) and capturing 17 additional readmissions (358 vs. 341 of 501 events), although its 95% bootstrap confidence interval for the F1 difference (-0.96 to +1.63 points) was not statistically significant. Across exploratory cross-candidate comparisons, `Blend_LGB_NGB` v3 achieved the highest test F1 of 41.29% (precision 29.95%, recall 66.47%, accuracy 57.07%, +4.28 points over Dummy) as well as the highest ROC-AUC both within `>= 2` (0.6451) and across the entire 14,978-encounter test set (0.6956).

Table 6. Iterative F1 optimization on the high-risk `number_inpatient >= 2` cohort (n_test = 2,206)

| Stage and model | Val F1 | Test Acc | Test F1 | Test Prec / Rec | AUC >=2 (All) | Delta Dummy |
|---|---|---|---|---|---|---|
| Dummy (All Positive) | 36.62% | 22.71% | 37.01% | 22.71% / 100% | 0.5000 (-) | 0.00 pt |
| Baseline Top-35 (LGB) | - | 39.03% | 39.28% | 25.38% / 86.83% | 0.6360 (-) | +2.27 pt |
| v1: LGB_Global_w1 | 39.44% | 46.01% | 40.18% | 26.85% / 79.84% | 0.6413 (-) | +3.17 pt |
| v2: NGB5_Top40_D5_w1 | 38.56% | 46.51% | 39.73% | 26.70% / 77.64% | 0.6326 (0.6919) | +2.72 pt |
| v2: Stack LGB + NGB | 39.18% | 53.58% | 41.01% | 28.83% / 71.06% | 0.6428 (0.6955) | +4.00 pt |
| v3: LGB_Full_TwoStage | 41.29% | 55.26% | 40.86% | 29.20% / 68.06% | 0.6422 (0.6926) | +3.85 pt |
| v4: V4_TwoStage_Weighted (Primary) | 41.05% | 53.63% | 41.17% | 28.92% / 71.46% | 0.6336 (-) | +4.16 pt |
| v3: Blend_LGB_NGB (Exploratory) | 40.08% | 57.07% | 41.29% | 29.95% / 66.47% | 0.6451 (0.6956) | +4.28 pt |

In exploratory sensitivity analyses narrowing the cohort to `number_inpatient >= 5` and `>= 6` using the fixed v3 decision threshold (Table 7), raw F1 rose to 55.96% and 56.00% purely due to higher event prevalence (~38.6–38.9%), whereas the margin over the same-cohort Dummy baseline collapsed to +0.27 points at `>= 5` (reducing only 2 false alarms, from 183 to 181; 95% patient-bootstrap CI 49.59–61.50%) and 0.00 points at `>= 6` (all 162 visits flagged positive, identical to Dummy).

Table 7. Exploratory sensitivity analysis comparing `>= 2`, `>= 5`, and `>= 6` cohorts against Dummy

| Test cohort | Visits / patients | Positives (<30) | Best F1 | Dummy F1 | Margin |
|---|---|---|---|---|---|
| number_inpatient >= 2 | 2,206 / 1,148 | 501 (22.71%) | 41.29% (Primary 41.17%) | 37.01% | +4.28 pt |
| number_inpatient >= 5 | 298 / 139 | 115 (38.59%) | 55.96% (Stack LGB) | 55.69% | +0.27 pt |
| number_inpatient >= 6 | 162 / 81 | 63 (38.89%) | 56.00% (Blend v3) | 56.00% | 0.00 pt |

## 4. Discussion

Our findings demonstrate that systematic feature representation improvements—combining stepwise selection, domain-grounded clinical engineering, strictly causal patient history, and removal of SVD32 compression—yield substantially larger performance gains than naive class resampling (ROS). For NGBoost, training directly on compact features (Direct Depth 5) restored clinical interaction signals previously lost to linear SVD projection, driving a more than sixfold recall improvement in patients with no prior inpatient admissions.

Adhering to TRIPOD+AI reporting discipline [5], separating the pre-test-selected primary result (41.17%), the exploratory cross-candidate peak (41.29%), and validation-only threshold tuning (41.43% at validation cutoff 0.1981 in v4, which dropped to 39.85% on the test set) prevents optimism bias. Similarly, benchmarking against same-cohort Dummy baselines exposes why higher raw F1 scores in narrower subgroups (`>= 5` and `>= 6`) do not translate into meaningful operational triage gains.

Key limitations include: (1) intrinsic signal ceilings of the UCI Diabetes dataset—which lacks physician notes, longitudinal vital signs, and post-discharge socioeconomic factors—constraining leakage-free ROC-AUC to ~0.69–0.70; (2) reliance on a single US multi-hospital patient split (seed 42) without external international validation; and (3) repeated evaluation of v2–v4 candidates on the same test split, requiring 41.29% to be interpreted as exploratory. Prospective clinical deployment would require external validation and capacity-calibrated risk thresholds.

## 5. Conclusion

Strictly causal clinical feature optimization paired with LightGBM and Direct Depth-5 NGBoost under a patient-disjoint protocol consistently improves 30-day diabetic readmission prediction. Across all 14,978 test encounters, LightGBM achieved 80.85% test accuracy (`HighAcc_80pct`), 30.93% test F1 (+10.21 points above Dummy), strong calibration (ECE 0.0035), and a 3.20x Top-5% clinical lift, while Direct Depth-5 NGBoost rose to 30.46% test F1 and 0.6914 ROC-AUC. Within the high-risk `number_inpatient >= 2` cohort, the pre-test-selected primary model (`V4_TwoStage_Weighted`) achieved 41.17% test F1, and `Blend_LGB_NGB` v3 reached an exploratory peak of 41.29% (+4.28 points over Dummy 37.01%) alongside the highest overall test ROC-AUC of 0.6956.

## References

[1] Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999–2008. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J

[2] Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., & Clore, J. N. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records. BioMed Research International, 2014, 781670.

[3] Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. Advances in Neural Information Processing Systems (NeurIPS), 30.

[4] Duan, T., Avati, A., Ding, D. Y., Thai, K. K., Basu, S., Ng, A. Y., & Schuler, A. (2020). NGBoost: Natural Gradient Boosting for Probabilistic Prediction. Proceedings of the 37th International Conference on Machine Learning (ICML), PMLR 119, 2690–2700.

[5] Collins, G. S., Moons, K. G. M., Dhiman, P., et al. (2024). TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378
