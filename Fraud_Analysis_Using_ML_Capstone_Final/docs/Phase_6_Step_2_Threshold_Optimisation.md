# Phase 6 – Step 2: Threshold Optimisation

## Objective

The classifier produces a fraud score. A decision threshold determines which transactions are flagged. Changing the threshold changes the number of alerts and the balance between precision and recall; it does not change the model's underlying ranking ability (PR-AUC or ROC-AUC).

The CatBoost estimator was kept frozen. Thresholds were selected using the validation set only. The chronological test set was used only for descriptive evaluation after the validation-selected thresholds were fixed.

## Validation-selected threshold policies

| Policy | Threshold | Precision | Recall | F1 | F2 | Transactions flagged |
|---|---:|---:|---:|---:|---:|---:|
| Existing Phase 4 threshold | 0.533416 | 35.67% | 29.05% | 32.02% | 30.17% | 684 |
| Maximise validation F1 | 0.561165 | 40.61% | 26.79% | 32.28% | 28.74% | 554 |
| Maximise validation F2 | 0.351290 | 23.05% | 40.36% | 29.34% | 35.09% | 1,471 |
| Precision at least 40% | 0.560345 | 40.11% | 26.79% | 32.12% | 28.69% | 561 |
| Recall at least 50% | 0.339529 | 12.79% | 50.00% | 20.36% | 31.60% | 3,285 |

The precision and recall constraints are exploratory examples, not approved business requirements.

## Later-period diagnostic (test set)

The validation-selected thresholds were then applied unchanged to the test set. These results are descriptive and were not used to select a threshold.

| Policy | Test precision | Test recall | Test F1 | Test alerts |
|---|---:|---:|---:|---:|
| Existing Phase 4 threshold | 22.85% | 19.95% | 21.30% | 639 |
| Validation F1-max | 24.64% | 16.26% | 19.59% | 483 |
| Validation F2-max | 16.87% | 35.25% | 22.82% | 1,529 |
| Validation precision at least 40% | 24.80% | 17.08% | 20.23% | 504 |
| Validation recall at least 50% | 9.49% | 45.22% | 15.68% | 3,489 |

## Interpretation

- The validation F1-max threshold increases validation precision, but lowers recall. On the later test period it does not improve F1.
- The validation F2-max threshold is more recall-oriented. It raises test recall and produces a slightly higher test F1 than the existing threshold, but at a substantial precision cost.
- The recall-at-least-50% policy requires flagging about 3,285 of 22,667 validation transactions. On test, it flags 3,489 transactions and precision falls below 10%.
- Threshold optimisation does not repair the lower test PR-AUC or ROC-AUC. Those are ranking metrics and remain unchanged across threshold policies.

## Decision

Do not replace the current threshold with a universal new threshold yet. Retain both F1- and F2-oriented policies as research candidates. A final operational threshold requires an agreed cost of false positives, cost of missed fraud, investigation capacity, and prospective temporal validation.

No threshold was selected using test results.
