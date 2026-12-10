# Phase 6 – Step 8: Probability Calibration

## Objective

The selected CatBoost classifier produces scores that rank transactions, but the earlier evaluation showed that its raw scores are not reliable probabilities. This experiment checks whether a calibration layer can make the scores better reflect observed fraud frequency.

The base CatBoost model was frozen. Calibration methods were compared using a chronological split inside the validation period:
- First 70% of validation: fit the calibrator.
- Last 30% of validation: compare calibration methods.
- After selecting the method, refit it on all validation predictions.
- Evaluate the selected calibration layer once on the chronological test period.

The test period was not used to select the calibration method.

## Validation calibration holdout

| Method | Brier score | Log loss | Mean predicted probability | Observed fraud rate |
|---|---:|---:|---:|---:|
| Raw CatBoost | 0.11753 | 0.41639 | 32.79% | 3.21% |
| Platt scaling | **0.02959** | **0.13052** | 3.15% | 3.21% |
| Isotonic regression | 0.02966 | 0.13081 | 3.20% | 3.21% |

Platt scaling was selected because it achieved the lowest Brier score and log loss on the later validation holdout. Its results were close to isotonic regression.

## Test-period calibration results

| Measure | Raw CatBoost | Platt calibrated |
|---|---:|---:|
| Brier score | 0.11929 | **0.02970** |
| Log loss | 0.42007 | **0.12963** |
| Mean predicted probability | 33.08% | 3.32% |
| Observed fraud prevalence | 3.23% | 3.23% |
| PR-AUC | 12.55% | 12.55% |
| ROC-AUC | 67.17% | 67.17% |

For context, a constant prediction equal to the validation fraud prevalence (3.71%) gives a test Brier score of 0.03127 and log loss of 0.14296. The Platt-calibrated scores perform better than this reference on the test period.

## Interpretation

This is a strong improvement in probability calibration. Raw CatBoost scores average approximately 33%, even though the observed test fraud prevalence is about 3.23%. Platt scaling adjusts the average prediction to approximately 3.32%.

However, calibration does not improve the model's ability to rank fraud cases: PR-AUC and ROC-AUC remain unchanged. It improves the interpretation of scores as probabilities, not the underlying fraud detection ranking.

## Decision

Retain the Platt calibrator as an experimental calibration artifact for the CatBoost candidate. Do not overwrite the original selected model or apply the old raw-score threshold to calibrated scores. A separate threshold must be selected after calibration, and the calibration relationship should be rechecked on future temporal data.

This result is encouraging but does not establish long-term calibration stability or production readiness.

## Generated outputs

- `outputs/phase6/phase6_step8_validation_calibration_holdout.csv`
- `outputs/phase6/phase6_step8_test_calibration_comparison.csv`
- `outputs/phase6/phase6_step8_test_calibration_bins.csv`
- `outputs/phase6/phase6_step8_test_reliability_curve.png`
- `outputs/phase6/phase6_step8_calibration_summary.json`
- `src/phase6_step8_probability_calibration.py`
- Experimental calibrator: `models/experiments/phase6/catboost_platt_calibrator_experimental.joblib`
