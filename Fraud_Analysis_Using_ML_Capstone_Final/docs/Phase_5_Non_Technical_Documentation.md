# Phase 5 – Model Evaluation, Interpretation and Improvement
## Non-Technical Project Documentation

### Purpose
Phase 5 evaluates the selected CatBoost classifier using its frozen validation-selected threshold. It does not refit the model or tune the threshold on test data. It also investigates feature importance, errors, subgroup diagnostics, temporal drift and post-hoc cluster profiles.

### Frozen CatBoost test results

The chronological test set has 22,667 records, including 732 fraud records (3.229% prevalence).

| Metric | Result |
|---|---:|
| Precision | 0.2285 |
| Recall | 0.1995 |
| F1 | 0.2130 |
| ROC-AUC | 0.6717 |
| PR-AUC / average precision | 0.1255 |
| True negatives | 21,442 |
| False positives | 493 |
| False negatives | 586 |
| True positives | 146 |

The model identifies 146 of 732 fraud records at the saved threshold and misses 586. This is modest performance and does not justify automatic transaction blocking.

### Threshold trade-off
The saved threshold is 0.5334, selected on validation by maximising F1. A validation-derived F2 threshold of 0.515 increases test recall to 0.3497, but precision falls to 0.1702. Threshold choice depends on the cost of missed fraud and investigation capacity.

### Feature interpretation
Permutation importance ranks `account_age_hours` and `device_prior_transaction_count` highest, followed by `source_Direct`, `category_electronics` and `purchase_value`. Importance measures predictive reliance, not causation.

### Error and subgroup diagnostics
False positives and false negatives are summarised by source, browser and category. Sex and DOB-derived age are excluded from model inputs. Sex-group metrics are descriptive diagnostics only and do not establish fairness.

### Temporal drift and calibration
Fraud prevalence is 11.892% in training, 3.706% in validation and 3.229% in test. Account-age PSI from training to test is approximately **4.3718**, indicating a very large shift. Purchase-value PSI is near zero.

CatBoost's test Brier score is approximately **0.1193**, compared with a constant-prevalence reference of approximately **0.0313**. The scores are not well calibrated and should be treated as ranking scores, not reliable probabilities.

### Cluster profiling
BIRCH assigns all 151,112 records. Cluster 0 has 147,589 records and an observed post-hoc fraud rate of 7.65%; Cluster 1 has 3,523 records and an observed post-hoc fraud rate of 81.01%. The fraud label is joined after clustering and did not influence cluster formation. The minority cluster is exploratory, not a proven persona or fraud rule.

### Conclusion
CatBoost is the research-selected classifier; LightGBM is the backup. BIRCH is the selected full-population clusterer; diagonal GMM is the backup. Test performance is modest, account-age drift is high and calibration is weak. These are educational research prototypes, not production-approved systems.
