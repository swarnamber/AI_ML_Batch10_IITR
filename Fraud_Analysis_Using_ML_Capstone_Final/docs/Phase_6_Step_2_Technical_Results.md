# Phase 6 – Step 2 Technical Implementation and Results

## Protocol

- Frozen CatBoost estimator loaded from `models/selected_fraud_model.joblib`.
- No estimator refitting.
- Validation scores used to select all thresholds.
- Exact thresholds evaluated from `precision_recall_curve`.
- Test scores were evaluated only after thresholds were fixed.
- PR-AUC and ROC-AUC are threshold-independent ranking metrics.

## Threshold policy comparison

| policy                               |   threshold |   validation_precision |   validation_recall |   validation_f1 |   validation_f2 |   validation_predicted_fraud |   test_precision_descriptive |   test_recall_descriptive |   test_f1_descriptive |   test_predicted_fraud_descriptive |
|:-------------------------------------|------------:|-----------------------:|--------------------:|----------------:|----------------:|-----------------------------:|-----------------------------:|--------------------------:|----------------------:|-----------------------------------:|
| Existing Phase 4 F1 threshold        |    0.533416 |               0.356725 |            0.290476 |        0.32021  |        0.301682 |                          684 |                    0.228482  |                  0.199454 |              0.212983 |                                639 |
| Validation F1-max threshold          |    0.561165 |               0.406137 |            0.267857 |        0.322812 |        0.28743  |                          554 |                    0.246377  |                  0.162568 |              0.195885 |                                483 |
| Validation F2-max threshold          |    0.35129  |               0.230455 |            0.403571 |        0.293379 |        0.350859 |                         1471 |                    0.168738  |                  0.352459 |              0.228218 |                               1529 |
| Validation precision >=40% threshold |    0.560345 |               0.40107  |            0.267857 |        0.321199 |        0.286917 |                          561 |                    0.248016  |                  0.170765 |              0.202265 |                                504 |
| Validation recall >=50% threshold    |    0.339529 |               0.127854 |            0.5      |        0.203636 |        0.316027 |                         3285 |                    0.0948696 |                  0.452186 |              0.156835 |                               3489 |

## Metric definitions

For precision \(P\) and recall \(R\):

\[
F_1 = \frac{2PR}{P+R}
\]

\[
F_2 = \frac{5PR}{4P+R}
\]

F2 gives recall more weight than precision. The 40% precision floor and 50% recall floor are illustrative constraints only; they are not business-approved targets.

## Interpretation

The validation F1-max threshold is 0.561165; it improves validation F1 from 0.3202 at the existing Phase 4 threshold to 0.3228. However, its descriptive test F1 is 0.1959, below the existing threshold's 0.2130.

The validation F2-max threshold is 0.351290; validation recall rises to 0.4036. Its descriptive test recall is 0.3525 and test precision is 0.1687. This is a recall-oriented trade-off, not a general improvement.

The validation recall-at-least-50% policy flags 3,285 validation records and achieves only 12.79% precision. This demonstrates the alert-volume cost of pursuing high recall on this validation population.

## Test-set restriction

The test set was not used to choose thresholds or models. The test metrics in the table are descriptive only. No claim is made that a validation-selected threshold is optimal for future data.

## Generated artifacts

- `outputs/phase6/phase6_step2_threshold_policy_comparison.csv`
- `outputs/phase6/phase6_step2_validation_threshold_curve.csv`
- `outputs/phase6/phase6_step2_threshold_optimization_summary.json`
- `outputs/phase6/phase6_step2_validation_threshold_tradeoff.png`
- `src/phase6_step2_threshold_optimization.py`
