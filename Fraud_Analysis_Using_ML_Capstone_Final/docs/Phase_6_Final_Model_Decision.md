# Phase 6 – Final Model Decision

## Fraud classification

**Primary: CatBoost. Backup: tuned LightGBM (`leaves15_lr02`).**

The multi-window validation results are close:

| Model | Mean temporal PR-AUC | Mean temporal ROC-AUC | Lowest fold PR-AUC |
|---|---:|---:|---:|
| **CatBoost** | **0.368243** | **0.751643** | 0.277813 |
| Tuned LightGBM | 0.367636 | 0.746461 | **0.278147** |
| Tuned HistGradientBoosting | 0.362239 | 0.736283 | 0.271464 |
| Tuned XGBoost | 0.355625 | 0.744175 | 0.272377 |

The latest fold-level output gives CatBoost a very small mean PR-AUC lead of 0.000607 (about 0.061 percentage points) over tuned LightGBM. CatBoost also has higher mean ROC-AUC. Fold-to-fold standard deviations (about 0.08 PR-AUC) are much larger than the mean difference, so this is not a decisive separation.

CatBoost remains primary because it is the incumbent selected by the Phase 4 validation protocol and has the strongest latest mean temporal PR-AUC and mean ROC-AUC. Tuned LightGBM remains the close backup.

The final 15% test period is reported descriptively only. It was not used to select the primary or backup model.

## Threshold decision

Retain the original CatBoost threshold **0.5334158441** as the reference threshold. The Phase 6 F1-max threshold (0.561165) improves validation F1 only marginally and has lower test F1 descriptively. The F2-max threshold (0.351290) produces higher recall but lower precision and more alerts.

Neither threshold is business-approved. A final operational threshold requires expected costs of false positives and missed fraud, plus investigation capacity.

## Probability calibration

Keep the Platt calibrator as an experimental artifact. It substantially improves Brier score and log loss on the available test period, but does not change PR-AUC or ROC-AUC. It has no classification threshold assigned. Do not apply the original raw-score threshold to calibrated scores.

## Clustering

No change: BIRCH remains the primary full-population clusterer and diagonal GMM remains the backup.

## Final model artifact paths

- Primary fraud model: `models/selected_fraud_model.joblib`
- Backup fraud model: `models/backup_fraud_classifier_lightgbm.joblib`
- Former Phase 4 LightGBM backup: `models/experiments/phase6/lightgbm_phase4_original_backup.joblib`
- Tuned XGBoost candidate: `models/experiments/phase6/xgboost_tuned_candidate_depth6_slow.joblib`
- Tuned HistGradientBoosting candidate: `models/experiments/phase6/histgb_tuned_candidate_leaves15_slow.joblib`
- Experimental Platt calibrator: `models/experiments/phase6/catboost_platt_calibrator_experimental.joblib`

## Scope

This decision completes the research optimisation phase. Deployment, hosting, production payment integration, live monitoring and automatic transaction blocking remain out of scope.
