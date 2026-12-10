# Final Capstone Research Report and Model Decision

## Fraud Analysis Using Machine Learning Algorithms

**Release scope:** Phases 1–6: business understanding, dataset understanding, EDA and cleaning, preprocessing, model development, evaluation, interpretation and research optimisation. Deployment and production integration are intentionally excluded.

## Executive summary

This capstone analyses the supplied `Purchase_Fraud_Data.csv` for two separate tasks:

1. **Fraud detection:** supervised binary classification (`class = 0` regular, `class = 1` fraud).
2. **Customer segmentation:** unsupervised clustering of target-free features.

The dataset contains 151,112 records and 12 fields. Fraud represents 9.36% of all records. A chronological 70/15/15 split was used. Fraud prevalence falls from 11.892% in training to 3.706% in validation and 3.229% in test. This temporal shift is a major limitation.

Eight classifiers were benchmarked in Phase 4. Phase 6 then tuned LightGBM, XGBoost and HistGradientBoosting and compared the leading candidates over three expanding chronological validation windows. CatBoost remains the primary classifier; tuned LightGBM (`leaves15_lr02`) is the backup. The latest three-fold temporal validation gives CatBoost a narrow mean PR-AUC lead (0.368243 vs 0.367636) and a higher mean ROC-AUC (0.751643 vs 0.746461); the gap is not decisive. Their mean temporal validation PR-AUC values are very close (0.3664 and 0.3676 respectively), so there is no decisive winner.

Clustering methods were compared on a common 2,500-record sample. BIRCH was selected for full-population assignment because it had the strongest silhouette among tested methods with native prediction. Diagonal Gaussian Mixture Model (GMM) is the backup. Agglomerative methods had higher sample-only silhouette scores but no native `predict` method in this implementation.

CatBoost's chronological test metrics at the original validation-selected F1 threshold are precision 0.2285, recall 0.1995, F1 0.2130, ROC-AUC 0.6717 and PR-AUC 0.1255. These are modest results, not production-grade performance. Account-age train-to-test PSI is 4.3718. Raw scores are poorly calibrated (Brier 0.1193); Phase 6 Platt calibration reduced test Brier to 0.0297 and log loss to 0.1296, but calibration stability on future periods is not established.

## 1. Business understanding — Phase 1

The business problem is to identify potentially fraudulent online purchases while avoiding unnecessary disruption to legitimate customers. The project also seeks to understand fraud-associated patterns and explore groups with similar observed characteristics.

| Business question | Analytical task | Learning type |
|---|---|---|
| Is this purchase fraudulent? | Predict `class` | Supervised binary classification |
| Which attributes are associated with fraud? | EDA, feature importance and error analysis | Descriptive / diagnostic |
| Are there groups with similar observed profiles? | Cluster target-free features | Unsupervised learning |

Fraud detection and clustering are separate tasks. The fraud target is excluded from clustering inputs and joined only after clustering for descriptive profiling.

Accuracy is not a suitable primary metric because the target is imbalanced. Validation PR-AUC / average precision is the primary classifier-selection metric; precision, recall and F1 describe threshold trade-offs.

## 2. Dataset understanding

The only modelling dataset used is the supplied `Purchase_Fraud_Data.csv`. Each row is one purchase record associated with a unique `user_id`.

- **Rows:** 151,112
- **Columns:** 12
- **Fraud records:** 14,151 (9.36%)
- **Regular records:** 136,961 (90.64%)
- **Unique user IDs:** 151,112
- **Exact duplicate rows:** none detected

Fields: `user_id`, `signup_time`, `purchase_time`, `purchase_value`, `device_id`, `source`, `browser`, `sex`, `ip_address`, `class`, `category`, `dob`.

The actual CSV contains `sex`, which was not listed in the initial project brief. Field names are standardised to lowercase for analysis.

### Data quality

| Field | Missing records | Treatment |
|---|---:|---|
| `sex` | 4,927 | Labelled `Unknown` for descriptive completeness; excluded from model inputs |
| `dob` | 4,924 | Retained as missing; not imputed; excluded from model inputs |
| Other fields | 0 | No missing-value treatment required |

The browser spelling `FireFox` is normalised to `Firefox`; category strings are normalised to lowercase underscore style. Raw IP numeric values are preserved rather than rounded or arbitrarily converted.

## 3. EDA and main findings — Phase 2

### Purchase value
Mean purchase value is 50,521.47; median is 50,484; standard deviation is 28,533.67; minimum is 1,016 and maximum is 100,092. Mean values are similar for fraud (about 50,838.79) and regular purchases (about 50,488.68). Purchase value alone is not a strong separator. No records were removed solely because an IQR rule flagged them.

### Fraud rates by category

| Category | Fraud rate |
|---|---:|
| Electronics | **14.37%** |
| Health care | 8.21% |
| Cosmetics | 8.02% |
| Apparels | 7.99% |
| Home essentials | 7.85% |

Electronics has the highest observed fraud rate. This is an association, not proof that all electronics purchases are risky.

### Fraud rates by source

| Source | Fraud rate |
|---|---:|
| Direct | **10.54%** |
| Ads | 9.21% |
| SEO | 8.93% |

### Fraud rates by browser

| Browser | Fraud rate |
|---|---:|
| Chrome | 9.88% |
| Firefox | 9.52% |
| Safari | 9.02% |
| Opera | 8.92% |
| IE | 8.68% |

Browser differences are relatively small; browser is retained as a candidate feature rather than treated as a standalone fraud rule.

### Account age

`account_age_hours = purchase_time - signup_time`.

| Account age at purchase | Records | Fraud records | Fraud rate |
|---|---:|---:|---:|
| Up to 1 hour | 5,670 | 5,633 | **99.35%** |
| 1–24 hours | 5,056 | 3,983 | **78.78%** |
| 1–7 days | 6,970 | 204 | 2.93% |
| 7–30 days | 27,274 | 869 | 3.19% |
| 30–60 days | 35,213 | 1,169 | 3.32% |
| 60–120 days | 70,929 | 2,293 | 3.23% |

This is the strongest initial EDA signal. It is unusually strong and may reflect a real pattern, dataset construction or a temporal/label artefact. It must not be assumed to generalise without prospective validation.

### Device and IP reuse

| Indicator | Device ID | IP address |
|---|---:|---:|
| Unique values | 137,956 | 143,512 |
| Values appearing more than once | 6,175 | 760 |
| Records associated with reused values | 19,331 | 8,360 |
| Maximum records per value | 20 | 20 |

Shared devices and IPs may be useful risk signals but can also be legitimate.

### Numeric associations with target

| Feature | Pearson correlation with `class` |
|---|---:|
| Account age hours | -0.3228 |
| Customer age | +0.2373 |
| Purchase value | +0.0036 |
| Raw IP numeric value | -0.0052 |

Raw IP numeric correlation is not meaningful because IP values are identifiers, not a continuous measurement scale. Customer age and sex are excluded from model inputs after privacy/fairness review; correlations are not interpreted causally.

## 4. Cleaning and preprocessing — Phase 3

### Cleaning decisions
- Parse signup and purchase timestamps as datetimes; parse DOB using the source format.
- Validate purchase timestamps are not earlier than signup timestamps.
- Retain missing DOB; use `Unknown` for missing categorical values where appropriate.
- Normalise browser/category text.
- Preserve raw IP representation.
- Keep the original CSV unchanged and save derived data separately.
- Do not remove records only because of IQR outlier flags.
- Exclude `user_id`, raw `device_id`, raw `ip_address`, `sex`, `dob` and target `class` from classifier inputs.

### Engineered features

**Numeric:** `purchase_value`, `account_age_hours`, `device_prior_transaction_count`, `ip_prior_transaction_count`, and cyclical sine/cosine encodings for purchase hour, weekday and month.

**Categorical:** `source`, `browser`, `category`.

Device/IP history counts use only strictly earlier purchase timestamps; equal timestamps are not treated as prior. This avoids future-information leakage in these counts.

### Chronological split

| Split | Rows | Fraud rows | Fraud rate |
|---|---:|---:|---:|
| Train | 105,778 | 12,579 | 11.892% |
| Validation | 22,667 | 840 | 3.706% |
| Test | 22,667 | 732 | 3.229% |

The chronological split preserves the temporal pattern rather than concealing it through random stratification.

### Preprocessing
- Numeric features are standardised.
- Categorical features are one-hot encoded with unknown-category handling.
- The fraud preprocessor is fitted on training only and reused unchanged for validation/test.
- A separate target-free matrix is built for clustering.
- No SMOTE or synthetic oversampling is applied in this final workflow; class imbalance is addressed with class weights or balanced ensembles where supported.

## 5. Classification experiments — Phase 4

Eight algorithms were tested: CatBoost, Histogram Gradient Boosting, LightGBM, Balanced Random Forest, Random Forest with balanced subsampling, XGBoost, EasyEnsemble and balanced Logistic Regression.

Each model is fitted on training data. Thresholds are selected on validation data by maximising F1. Models are ranked primarily by validation PR-AUC / average precision, with F1 secondary. Test metrics are descriptive only.

### Validation comparison

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **CatBoost** | 0.3567 | 0.2905 | 0.3202 | **0.7219** | **0.2778** |
| Histogram Gradient Boosting | 0.3415 | 0.2988 | 0.3187 | 0.7092 | 0.2725 |
| LightGBM | 0.3087 | 0.3333 | **0.3206** | 0.7068 | 0.2712 |
| Balanced Random Forest | 0.3002 | 0.3274 | 0.3132 | 0.7162 | 0.2683 |
| Random Forest | 0.2736 | 0.3417 | 0.3039 | 0.7103 | 0.2643 |
| XGBoost | **0.3571** | 0.2679 | 0.3061 | 0.7054 | 0.2620 |
| EasyEnsemble | 0.2418 | **0.3952** | 0.3000 | 0.6767 | 0.2055 |
| Logistic Regression | 0.1904 | 0.2560 | 0.2184 | 0.6878 | 0.1265 |

CatBoost leads validation PR-AUC and ROC-AUC. LightGBM has marginally higher validation F1; EasyEnsemble has the highest validation recall; XGBoost has marginally higher precision. No classifier leads every metric.

### Held-out test comparison

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| **CatBoost** | 0.2285 | 0.1995 | 0.2130 | 0.6717 | **0.1255** |
| LightGBM | 0.1921 | 0.2541 | 0.2188 | 0.6752 | 0.1197 |
| Histogram Gradient Boosting | 0.2049 | 0.2295 | 0.2165 | **0.6784** | 0.1197 |
| Balanced Random Forest | 0.2083 | 0.2199 | 0.2140 | 0.6684 | 0.1149 |
| XGBoost | **0.2336** | 0.1653 | 0.1936 | 0.6767 | 0.1146 |
| Random Forest | 0.1884 | 0.2582 | 0.2179 | 0.6671 | 0.1094 |
| Logistic Regression | 0.1496 | 0.3183 | 0.2035 | 0.6722 | 0.1025 |
| EasyEnsemble | 0.1709 | **0.3525** | **0.2302** | 0.6477 | 0.0811 |

**Primary classifier: CatBoost.** It is selected by the validation PR-AUC criterion and has the highest test PR-AUC.

**Backup classifier: LightGBM.** It is second-best on validation PR-AUC and has higher test recall (0.2541) and F1 (0.2188) than CatBoost at the validation-selected F1 thresholds, although its test PR-AUC is slightly lower. EasyEnsemble is a recall-focused comparison model, but its lower test PR-AUC (0.0811) makes it a weaker general backup.

The saved CatBoost threshold is **0.5334**, selected on validation by maximising F1. A validation-derived F2 threshold of **0.5150** gives test precision 0.1702, recall 0.3497 and F1 0.2290. It catches more fraud but generates more false alerts; threshold approval requires business costs and investigation-capacity decisions.

## 6. Clustering experiments — Phase 4

Clustering is target-free and compared on the same deterministic sample of 2,500 records. Tested algorithms: BIRCH, MiniBatch K-Means, diagonal/full GMM, Agglomerative Ward/average/complete, Spectral clustering and DBSCAN epsilon sweep.

| Algorithm | Silhouette | Davies–Bouldin | Native full-population prediction? |
|---|---:|---:|---|
| Agglomerative Complete | **0.6272** | **0.5401** | No |
| Agglomerative Average | 0.5960 | 0.6342 | No |
| **BIRCH** | **0.5298** | **0.7900** | **Yes** |
| Spectral nearest neighbours | 0.4083 | 1.0580 | No |
| Agglomerative Ward | 0.4179 | 1.1424 | No |
| GMM diagonal | 0.3906 | 1.2565 | Yes |
| GMM full | 0.3751 | 1.3364 | Yes |
| DBSCAN eps=3.0 | 0.3568 | 0.8390 | No |
| DBSCAN eps=2.0 | 0.2798 | 1.2222 | No |
| MiniBatch K-Means | 0.1450 | 2.7769 | Yes |

Agglomerative Complete has a higher sample silhouette, but it is sample-only and has no native `predict` method in this implementation. **BIRCH is selected** among methods with full-population prediction. **Diagonal GMM is the backup** assignable clusterer. DBSCAN is not selected because the tested settings produce all-noise, one-cluster or low-coverage results.

### Full-population BIRCH profiles

| Cluster | Records | Post-hoc fraud records | Observed fraud rate | Average account age |
|---|---:|---:|---:|---:|
| 0 | 147,589 | 11,297 | 7.65% | 1,376.67 hours |
| 1 | 3,523 | 2,854 | 81.01% | 277.78 hours |

Fraud labels are joined after clustering for descriptive profiling only. BIRCH is not a fraud classifier, and the minority cluster is not an automatic fraud rule or proven customer persona.

## 7. Evaluation and interpretation — Phase 5

Phase 5 loads the selected CatBoost model and frozen validation threshold; it does not refit or retune on test.

| Test metric | Result |
|---|---:|
| Records | 22,667 |
| Fraud records | 732 |
| Fraud prevalence | 3.229% |
| Precision | 0.2285 |
| Recall | 0.1995 |
| F1 | 0.2130 |
| ROC-AUC | 0.6717 |
| PR-AUC / average precision | 0.1255 |
| True negatives | 21,442 |
| False positives | 493 |
| False negatives | 586 |
| True positives | 146 |

At the saved threshold, 146 of 732 fraud records are detected and 586 are missed. This is not enough evidence for automatic blocking.

Permutation importance ranks `account_age_hours` and `device_prior_transaction_count` highest, followed by `source_Direct`, `category_electronics` and `purchase_value`. Importance describes predictive reliance, not causation.

Account-age train-to-test PSI is **4.3718**, a very large shift. Purchase-value PSI is near zero. CatBoost's Brier score is **0.1193**, compared with a constant-prevalence reference of about **0.0313**. The score is not well calibrated and should be treated as a ranking score, not a calibrated probability.

Sex and DOB-derived age are excluded from model inputs. Group diagnostics are descriptive only and do not establish fairness.

## 8. Final conclusions and limitations

1. The project separates supervised fraud classification from unsupervised customer segmentation.
2. Fraud is imbalanced, so accuracy alone is misleading.
3. Electronics, Direct source, recent account creation and shared device/IP patterns are EDA leads, not causal explanations.
4. Account age is both the strongest EDA/model signal and the most important generalisation risk due to severe temporal drift.
5. CatBoost is the primary classifier by validation PR-AUC; LightGBM is the backup.
6. BIRCH is the primary clusterer for full-population assignment; diagonal GMM is the backup.
7. Test ranking performance is modest. Experimental Platt calibration improves probability reliability on the available holdout, but future calibration stability is not established. These are educational research prototypes, not production-approved systems.

Limitations: only one supplied CSV was used; one unique user appears per row, so segmentation is a single observed snapshot rather than a repeat-purchase lifecycle; the dataset cannot resolve whether the account-age pattern is genuine or a construction artefact; expanding-window temporal validation has been performed, but a single dataset cannot establish long-term future performance; calibrated threshold approval, prospective monitoring, stability checks and operational controls remain future work.

## 9. Fraud model performance improvement and optimisation — Phase 6

Phase 6 was conducted before declaring the fraud classifier complete. It is a research exercise; deployment, hosting and production integration remain excluded.

### 9.1 Temporal deterioration and account-age ablation

The original chronological split has fraud prevalence of 11.89% in training, 3.71% in validation and 3.23% in test. Mean account age increases from 1,147.5 hours in training to 2,128.5 hours in test. The test set contains no records from accounts younger than 30 days, although the training data includes very high fraud rates for accounts younger than 24 hours.

CatBoost feature importance is concentrated in `account_age_hours` (68.25%) and `device_prior_transaction_count` (28.12%). Removing `account_age_hours` lowers PR-AUC from 27.78% to 13.03% on validation and from 12.55% to 11.54% on test (fixed 13-tree ablation). The no-age model has higher recall at its validation-selected threshold, but lower precision. Account age is retained in the reference model, with its temporal sensitivity explicitly documented.

The earlier quantile PSI implementation returned zero for some zero-heavy prior-count variables because quantile boundaries collapsed. Recalculation with discrete bins gives train-to-test PSI 0.287 for device prior count and 0.744 for IP prior count. IP prior counts are zero in validation and test.

### 9.2 Threshold optimisation

The original CatBoost threshold of 0.533416 remains the reference. Exact validation PR-curve thresholds were also tested:
- F1 maximum: 0.561165 (validation precision 40.61%, recall 26.79%, F1 32.28%).
- F2 maximum: 0.351290 (validation precision 23.05%, recall 40.36%, F2 35.09%).
- A validation recall constraint of at least 50% required flagging 3,285 of 22,667 validation transactions and produced only 12.79% precision.

The F2 threshold gives test recall 35.25% and precision 16.87% descriptively, compared with 19.95% recall and 22.85% precision at the original threshold. Thresholds change alert workload and the precision-recall trade-off; they do not change ranking metrics. No operational threshold is approved.

### 9.3 Class imbalance strategies

CatBoost with no class weights, `Balanced` and `SqrtBalanced` was compared, as was LightGBM with and without balanced weights. The unweighted CatBoost candidate has slightly higher validation PR-AUC (27.99%) but lower descriptive test PR-AUC (12.25%) than Balanced CatBoost (12.55%). No weighting strategy dominates across validation and test metrics. Balanced CatBoost remains the reference.

### 9.4 Alternative model tuning

Ten LightGBM and ten XGBoost configurations and eleven HistGradientBoosting configurations were tested:
- Tuned LightGBM `leaves15_lr02`: validation PR-AUC 27.83%; descriptive test PR-AUC 12.36%.
- Tuned XGBoost `depth6_slow`: validation PR-AUC 27.17%; descriptive test PR-AUC 11.99%.
- Tuned HistGradientBoosting `leaves15_slow`: validation PR-AUC 27.31%; descriptive test PR-AUC 12.26%.

These are modest improvements over the respective Phase 4 references. Threshold-level test metrics are mixed, so XGBoost and HistGradientBoosting remain experimental candidates.

### 9.5 Expanding-window temporal validation

The first 85% of the chronological data was evaluated with three expanding windows:
- Fold 1: train 0–50%, validate 50–60%.
- Fold 2: train 0–60%, validate 60–70%.
- Fold 3: train 0–70%, validate 70–85%.

Each fold fitted its own scaler and encoder on the fold training data only. The final 15% test period was not used in this experiment.

| Model | Mean PR-AUC | Standard deviation | Lowest fold PR-AUC | Mean ROC-AUC |
|---|---:|---:|---:|---:|
| Tuned LightGBM | **0.3676** | 0.0793 | 0.2781 | 0.7465 |
| CatBoost | 0.3664 | 0.0784 | 0.2778 | **0.7483** |
| Tuned HistGradientBoosting | 0.3622 | 0.0810 | 0.2715 | 0.7363 |
| Tuned XGBoost | 0.3553 | 0.0732 | 0.2717 | 0.7454 |

All four models decline across the three chronological validation windows. Tuned LightGBM leads mean PR-AUC by only 0.12 percentage points; CatBoost has slightly higher mean ROC-AUC. This difference is not decisive. CatBoost remains primary and tuned LightGBM is the backup.

### 9.6 Probability calibration

Platt scaling and isotonic regression were compared on a later chronological holdout within validation. Platt scaling was selected by Brier score and log loss, then refitted on all validation scores. The final test period was used only for descriptive evaluation.

| Test measure | Raw CatBoost | Platt calibrated |
|---|---:|---:|
| Brier score | 0.11929 | **0.02970** |
| Log loss | 0.42007 | **0.12963** |
| Mean predicted probability | 33.08% | **3.32%** |
| Observed fraud prevalence | 3.23% | 3.23% |
| PR-AUC | 0.12549 | 0.12549 |
| ROC-AUC | 0.67167 | 0.67167 |

Platt calibration substantially improves probability reliability against the validation-prevalence reference. Because it is a monotonic score transformation, PR-AUC and ROC-AUC remain unchanged. The calibration artifact is experimental and has no classification threshold assigned. The original raw-score threshold must not be applied to calibrated probabilities without a separate threshold-selection exercise.

### 9.7 Final Phase 6 decision

- **Primary fraud classifier:** CatBoost (`models/selected_fraud_model.joblib`).
- **Backup fraud classifier:** tuned LightGBM `leaves15_lr02` (`models/backup_fraud_classifier_lightgbm.joblib`).
- **Experimental alternatives:** tuned XGBoost `depth6_slow` and tuned HistGradientBoosting `leaves15_slow`.
- **Experimental calibration:** Platt calibrator for CatBoost; no calibrated-score threshold selected.
- **Clustering:** BIRCH primary and diagonal GMM backup; unchanged.
- **Deployment:** explicitly out of scope.

The original CatBoost artifact remains unchanged. The former Phase 4 LightGBM backup is preserved at `models/experiments/phase6/lightgbm_phase4_original_backup.joblib`. Test results remain descriptive and were not used to choose Phase 6 models or thresholds.

See `Phase_6_Non_Technical_Documentation.md`, `Phase_6_Technical_Implementation.md` and the individual Phase 6 step reports for complete experiment protocols and output files.

## Final model register

| Task | Primary | Backup | Selection basis |
|---|---|---|---|
| Fraud classification | CatBoost | Tuned LightGBM (`leaves15_lr02`) | Expanding-window temporal validation; candidates are close, no decisive winner |
| Customer clustering | BIRCH | Diagonal GMM | Internal metrics among algorithms supporting full-population assignment |

**Final deliverables:** a clean VS Code project, the Phase 1–5 capstone notebook and a separate Phase 6 optimisation notebook. Deployment is out of scope.

