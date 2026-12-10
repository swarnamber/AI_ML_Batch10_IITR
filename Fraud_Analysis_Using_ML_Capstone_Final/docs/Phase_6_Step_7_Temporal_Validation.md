# Phase 6 – Step 7: Multi-Window Temporal Validation

## Objective

The earlier experiments used one chronological validation window. This step checks whether model performance is stable across several later time windows.

Three expanding-window validation folds were created from the first 85% of the chronologically ordered dataset. The final 15% test period was excluded entirely from this step.

Each fold has its own preprocessing transformer, fitted only on that fold's training records. This avoids using future validation data to calculate scaling or category encoding parameters.

## Fold design

| Fold | Training records | Validation records | Validation period | Validation fraud rate |
|---|---:|---:|---|---:|
| Fold 1 | 75,556 | 15,111 | 17 Jun – 11 Jul 2015 | 4.54% |
| Fold 2 | 90,667 | 15,111 | 11 Jul – 4 Aug 2015 | 4.67% |
| Fold 3 | 105,778 | 22,667 | 4 Aug – 13 Sep 2015 | 3.71% |

All boundaries were adjusted so records with identical purchase timestamps were not split between training and validation.

## Average PR-AUC across the three folds

| Model | Mean PR-AUC | Standard deviation | Lowest fold PR-AUC |
|---|---:|---:|---:|
| Tuned LightGBM | 36.76% | 7.93 pp | 27.81% |
| Primary CatBoost | 36.64% | 7.84 pp | 27.78% |
| Tuned HistGradientBoosting | 36.22% | 8.10 pp | 27.15% |
| Tuned XGBoost | 35.53% | 7.32 pp | 27.17% |

LightGBM has the highest mean PR-AUC, but its advantage over CatBoost is only about 0.12 percentage points. CatBoost has a slightly higher mean ROC-AUC. These differences are too small to justify changing the primary model on their own.

## Performance changes over time

All four models show lower PR-AUC in later validation windows:

| Model | Fold 1 | Fold 2 | Fold 3 |
|---|---:|---:|---:|
| CatBoost | 42.68% | 39.46% | 27.78% |
| LightGBM | 42.89% | 39.58% | 27.81% |
| XGBoost | 40.74% | 38.68% | 27.17% |
| HistGradientBoosting | 42.72% | 38.81% | 27.15% |

The drop is not unique to CatBoost. This suggests that changing the algorithm alone is unlikely to eliminate the temporal generalisation issue.

## Drift observations

The account-age PSI between each fold's training and validation periods is 0.321, 0.256 and 0.355. The discrete prior-count drift is also notable, particularly for IP history. The direction and size of the distribution changes vary by fold.

## Decision

- Keep CatBoost as the primary candidate and tuned LightGBM as a close alternative.
- Do not switch models based on the small difference in mean PR-AUC.
- Keep tuned XGBoost and HistGradientBoosting as secondary research candidates.
- Treat the temporal decline as a dataset/model stability issue requiring further investigation.
- Do not use the final 15% test period to select a model or threshold.

The next step is probability calibration and a final consolidated model comparison. Calibration can improve the interpretation of scores as probabilities, but it will not automatically improve PR-AUC or solve temporal drift.

## Generated outputs

- `outputs/phase6/phase6_step7_temporal_validation_fold_results.csv`
- `outputs/phase6/phase6_step7_temporal_validation_fold_metadata.csv`
- `outputs/phase6/phase6_step7_temporal_drift_by_fold.csv`
- `outputs/phase6/phase6_step7_temporal_validation_aggregate.csv`
- `outputs/phase6/phase6_step7_temporal_validation_pr_auc.png`
- `outputs/phase6/phase6_step7_temporal_validation_summary.json`
- `src/phase6_step7_temporal_validation.py`
