# Phase 6 – Step 4: LightGBM Optimisation

## Objective

Improve the existing LightGBM backup classifier without changing the official model register or using the chronological test set to choose hyperparameters.

Ten deterministic LightGBM configurations were compared. The candidates retained balanced class weights and used validation average precision (PR-AUC) for early stopping and model ranking. F1 and F2 thresholds were also selected using validation data.

## Validation search results

| Candidate | Best iteration | Validation PR-AUC | Validation ROC-AUC | Validation F1 |
|---|---:|---:|---:|---:|
| leaves15_lr02 | 102 | 0.2783 | 0.7238 | 0.3192 |
| leaves15_depth5 | 98 | 0.2769 | 0.7168 | 0.3183 |
| leaves31_depth8 | 98 | 0.2766 | 0.7168 | 0.3177 |
| leaves63_depth9 | 18 | 0.2764 | 0.7202 | 0.3186 |
| leaves63_depth7 | 18 | 0.2761 | 0.7211 | 0.3198 |
| leaves31_slow | 81 | 0.2761 | 0.7208 | 0.3195 |
| leaves31_lr03_reg5 | 80 | 0.2757 | 0.7201 | 0.3192 |
| leaves63_reg10 | 201 | 0.2754 | 0.7173 | 0.3197 |
| baseline_balanced_reference | 161 | 0.2741 | 0.7135 | 0.3187 |
| leaves31_fast | 33 | 0.2739 | 0.7219 | 0.3145 |

The selected candidate is **leaves15_lr02**. It uses 15 leaves, a learning rate of 0.02, 30 minimum child samples, and regularisation. Early stopping retained 102 boosting iterations.

## Comparison with the existing LightGBM backup

| Model | Validation PR-AUC | Test PR-AUC (descriptive) | Test precision at F1 threshold | Test recall at F1 threshold | Test F1 at F1 threshold |
|---|---:|---:|---:|---:|---:|
| Existing Phase 4 backup | 27.12% | 11.97% | 19.21% | 24.45% | 21.51% |
| Tuned candidate | 27.83% | 12.36% | 22.88% | 19.13% | 20.83% |

At the recall-oriented F2 thresholds, the tuned candidate has test F1 of 22.91%, compared with 22.73% for the existing backup. The improvement is small and the test recall is slightly lower.

## Interpretation

The tuned candidate improves validation PR-AUC by a modest amount and also has a small descriptive improvement in test PR-AUC. However, threshold-level metrics are mixed: the F1-oriented policy improves test precision but lowers recall and F1. The F2-oriented policy is broadly similar to the existing backup.

This is not enough evidence to replace the official LightGBM backup. The validation result comes from one chronological window, and temporal validation is still required.

## Decision

Keep the tuned LightGBM model as an **experimental candidate**, not as the official backup. Retain the existing LightGBM backup in `models/backup_fraud_classifier_lightgbm.joblib` and do not change `MODEL_REGISTER.json` yet.

## Generated outputs

- `outputs/phase6/phase6_step4_lightgbm_search_validation.csv`
- `outputs/phase6/phase6_step4_lightgbm_selected_candidate_test_descriptive.csv`
- `outputs/phase6/phase6_step4_lightgbm_optimization_summary.json`
- `src/phase6_step4_lightgbm_optimization.py`
- Experimental model: `models/experiments/phase6/lightgbm_tuned_candidate_leaves15_lr02.joblib`
