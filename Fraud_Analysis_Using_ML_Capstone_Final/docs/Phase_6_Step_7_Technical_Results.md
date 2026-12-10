# Phase 6 – Step 7 Technical Results: Expanding-Window Temporal Validation

## Protocol

- Dataset sorted by `purchase_time` using stable mergesort.
- Three expanding chronological folds: train 0–50%, validate 50–60%; train 0–60%, validate 60–70%; train 0–70%, validate 70–85%.
- Boundaries adjusted to keep identical timestamps together.
- Final 15% (85–100%) test window excluded from this experiment.
- Preprocessor refit on each fold's training subset only.
- Models: selected CatBoost, tuned LightGBM, tuned XGBoost and tuned HistGradientBoosting.
- XGBoost `scale_pos_weight` recalculated from each fold's training labels.
- F1/F2 thresholds selected within each fold's validation period; mean validation PR-AUC is the primary cross-fold comparison metric.

## Fold metadata

| Fold | Train n | Validation n | Train fraud % | Validation fraud % | Train start | Train end | Validation start | Validation end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fold_1 | 75556 | 15111 | 0.1481 | 0.0454 | 2015-01-01 00:00:44 | 2015-06-17 18:36:36 | 2015-06-17 18:36:37 | 2015-07-11 18:05:07 |
| fold_2 | 90667 | 15111 | 0.1310 | 0.0467 | 2015-01-01 00:00:44 | 2015-07-11 18:05:07 | 2015-07-11 18:06:31 | 2015-08-04 15:49:45 |
| fold_3 | 105778 | 22667 | 0.1189 | 0.0371 | 2015-01-01 00:00:44 | 2015-08-04 15:49:45 | 2015-08-04 15:50:42 | 2015-09-13 10:23:14 |

## Fold-level model performance

| Fold | Model | Best iteration | PR-AUC | ROC-AUC | F1 | F2 |
| --- | --- | --- | --- | --- | --- | --- |
| fold_1 | CatBoost_primary | 130 | 0.430344 | 0.776533 | 0.489002 | 0.470121 |
| fold_1 | LightGBM_tuned | 221 | 0.428946 | 0.762253 | 0.485252 | 0.467547 |
| fold_1 | XGBoost_tuned | 84 | 0.406846 | 0.756985 | 0.475303 | 0.468750 |
| fold_1 | HistGradientBoosting_tuned | 300 | 0.427184 | 0.758609 | 0.486063 | 0.469930 |
| fold_2 | CatBoost_primary | 126 | 0.396571 | 0.756474 | 0.443243 | 0.437072 |
| fold_2 | LightGBM_tuned | 47 | 0.395815 | 0.753524 | 0.433110 | 0.438620 |
| fold_2 | XGBoost_tuned | 14 | 0.387651 | 0.750249 | 0.424980 | 0.435586 |
| fold_2 | HistGradientBoosting_tuned | 300 | 0.388069 | 0.737309 | 0.436538 | 0.436906 |
| fold_3 | CatBoost_primary | 13 | 0.277813 | 0.721921 | 0.322812 | 0.350859 |
| fold_3 | LightGBM_tuned | 98 | 0.278147 | 0.723605 | 0.319454 | 0.351604 |
| fold_3 | XGBoost_tuned | 35 | 0.272377 | 0.725291 | 0.313805 | 0.349790 |
| fold_3 | HistGradientBoosting_tuned | 300 | 0.271464 | 0.712931 | 0.319666 | 0.351472 |

## Aggregate temporal validation results

| Model | Mean PR-AUC | SD PR-AUC | Min PR-AUC | Mean ROC-AUC | Mean F1 | Mean F2 |
| --- | --- | --- | --- | --- | --- | --- |
| CatBoost_primary | 0.368243 | 0.080114 | 0.277813 | 0.751643 | 0.418352 | 0.419351 |
| HistGradientBoosting_tuned | 0.362239 | 0.081010 | 0.271464 | 0.736283 | 0.414089 | 0.419436 |
| LightGBM_tuned | 0.367636 | 0.079250 | 0.278147 | 0.746461 | 0.412605 | 0.419257 |
| XGBoost_tuned | 0.355625 | 0.072731 | 0.272377 | 0.744175 | 0.404696 | 0.418042 |

## Interpretation and model decision

CatBoost has the highest latest mean PR-AUC (**0.368243**) and mean ROC-AUC (**0.751643**). Tuned LightGBM is extremely close at mean PR-AUC **0.367636** and mean ROC-AUC **0.746461**. The absolute mean PR-AUC difference is **0.000607** (about 0.061 percentage points), much smaller than the fold-to-fold standard deviations (approximately 0.08). Therefore, the results do not establish a decisive winner.

CatBoost remains the primary classifier because it is the established Phase 4 incumbent and leads the latest temporal mean PR-AUC and ROC-AUC. Tuned LightGBM (`leaves15_lr02`) remains the backup. Tuned HistGradientBoosting and XGBoost remain experimental candidates.

All four candidates deteriorate in the latest chronological fold relative to the earlier folds. This is evidence of temporal sensitivity and limits claims of future generalisation.

## Test-period separation

The final 15% test period was **not used** for fold construction, candidate selection or this temporal comparison. Its results remain descriptive and are documented separately in Phase 5 and the consolidated report.

