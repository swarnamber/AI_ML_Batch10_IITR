# Phase 6 – Step 8 Technical Results: Probability Calibration

## Protocol

- Base classifier: frozen selected CatBoost artifact.
- Validation calibration split: first 70% chronological fit, last 30% chronological holdout; identical timestamps kept together.
- Calibrators compared on the holdout: raw scores, Platt sigmoid, isotonic regression.
- Selection metric: Brier score, with log loss as secondary.
- Selected method refit on the full validation predictions.
- Final test evaluation performed only after calibrator selection.
- No classifier refit, no model-register update, and no classification threshold selected.

## Validation holdout results

| method   |     brier |   log_loss |   mean_predicted_probability |   observed_prevalence |   pr_auc |   roc_auc |   ece_quantile_bins |
|:---------|----------:|-----------:|-----------------------------:|----------------------:|---------:|----------:|--------------------:|
| raw      | 0.117534  |   0.416391 |                    0.327865  |             0.0320541 | 0.141118 |  0.656408 |          0.295811   |
| platt    | 0.0295891 |   0.130524 |                    0.0315045 |             0.0320541 | 0.141118 |  0.656408 |          0.00617175 |
| isotonic | 0.0296618 |   0.130809 |                    0.0319699 |             0.0320541 | 0.118512 |  0.657862 |        nan          |

Constant calibration-fit prevalence baseline: Brier 0.031078; log loss 0.142534.

## Test-period results

| method                    |    brier |   log_loss |   mean_predicted_probability |   observed_test_prevalence |   pr_auc |   roc_auc |   ece_quantile_bins |
|:--------------------------|---------:|-----------:|-----------------------------:|---------------------------:|---------:|----------:|--------------------:|
| raw                       | 0.11929  |   0.420071 |                    0.330819  |                  0.0322936 | 0.125486 |  0.671672 |          0.298525   |
| platt_full_validation_fit | 0.029701 |   0.129634 |                    0.0332002 |                  0.0322936 | 0.125486 |  0.671672 |          0.00418388 |

Constant full-validation prevalence baseline: Brier 0.031273; log loss 0.142959.

## Calibration parameters

- Platt logistic coefficient: 2.14967036
- Intercept: -2.04445034
- Input: logit of clipped raw CatBoost probability score.
- Clip epsilon: 1e-06

## Interpretation

Platt scaling reduces test Brier score from 0.119290 to 0.029701 and log loss from 0.420071 to 0.129634. Mean predicted probability after calibration is 0.033200 versus observed test prevalence 0.032294.

Because the Platt mapping is monotonic, ranking metrics remain unchanged: test PR-AUC 0.125486 and ROC-AUC 0.671672. Isotonic regression produced similar holdout calibration error but introduced ties that lowered holdout PR-AUC.

The ECE values use ten approximately equal-frequency bins. They are descriptive and depend on binning choices.

## Decision and limitations

Keep the Platt calibrator as an experimental artifact. The original selected classifier is unchanged. A new decision threshold must be selected on calibrated validation scores before calibrated scores are used for classification. Calibration quality must be rechecked on future data because prevalence and score distributions can drift.

## Artifacts

- `src/phase6_step8_probability_calibration.py`
- `outputs/phase6/phase6_step8_validation_calibration_holdout.csv`
- `outputs/phase6/phase6_step8_test_calibration_comparison.csv`
- `outputs/phase6/phase6_step8_test_calibration_bins.csv`
- `outputs/phase6/phase6_step8_test_reliability_curve.png`
- `outputs/phase6/phase6_step8_calibration_summary.json`
- `models/experiments/phase6/catboost_platt_calibrator_experimental.joblib`
