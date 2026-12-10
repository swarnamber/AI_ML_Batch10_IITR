# Phase 6 – Step 1: Temporal Performance Investigation and Feature Ablation

## Purpose

Before tuning additional algorithms, this experiment investigates why the selected CatBoost fraud classifier performs substantially better on chronological validation data than on the later chronological test data. The first controlled feature experiment compares the incumbent feature set with a version that excludes `account_age_hours`.

This is an exploratory research phase. It does not replace the selected Phase 1–5 model or change the model register.

## Key findings

### 1. The chronological populations differ

| Split | Records | Fraud records | Fraud prevalence | Mean account age |
|---|---:|---:|---:|---:|
| Training | 105,778 | 12,579 | 11.89% | 1,147.5 hours |
| Validation | 22,667 | 840 | 3.71% | 1,523.4 hours |
| Test | 22,667 | 732 | 3.23% | 2,128.5 hours |

The test period has a lower fraud prevalence and substantially older accounts on average than the training period.

### 2. Account age is a very strong training signal, but its distribution changes

In training, 5,659 records have an account age of one hour or less; 99.36% of those records are labelled fraud. A further 4,876 records are between one and 24 hours old, with a 79.47% fraud rate.

In validation, the corresponding groups are much smaller (11 and 180 records). In the test set, there are no records with account age under 30 days. The test population therefore does not contain the very young-account groups that were highly associated with fraud in training.

The previously calculated train-to-test PSI for `account_age_hours` is approximately **4.37**, indicating a substantial distribution shift. PSI is a screening statistic, not proof of causation.

### 3. The model relies heavily on a small number of features

The reproduced CatBoost model's feature importance is concentrated in:
- `account_age_hours`: 68.25%
- `device_prior_transaction_count`: 28.12%

All remaining features have much smaller individual importance values. Feature importance describes model reliance; it does not establish that a feature causes fraud.

### 4. Removing account age does not improve ranking performance

| Model | Dataset | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|
| Incumbent CatBoost | Validation | 27.78% | 72.19% | 35.67% | 29.05% | 32.02% |
| Incumbent CatBoost | Test (descriptive) | 12.55% | 67.17% | 22.85% | 19.95% | 21.30% |
| CatBoost without account age (13 trees) | Validation | 13.03% | 67.40% | 20.03% | 29.52% | 23.87% |
| CatBoost without account age (13 trees) | Test (descriptive) | 11.54% | 67.23% | 17.16% | 34.70% | 22.97% |

The feature-ablation model has lower PR-AUC on both validation and test. At its validation-selected threshold, it has higher test recall and slightly higher test F1, but this comes with lower precision. The trade-off does not demonstrate a generally better model.

A second no-account-age run using early stopping selected only one tree and performed worse on PR-AUC. A fixed 13-tree run is also reported to make the comparison less dependent on early stopping.

## Interpretation

The evidence supports the following cautious interpretation:

1. The model's validation-to-test deterioration is associated with a substantial chronological shift in the data.
2. `account_age_hours` is a major predictive feature and its distribution changes sharply between training and test.
3. Removing account age does not solve the ranking/generalisation problem; it reduces PR-AUC.
4. The model's decision threshold affects the precision-recall trade-off. A recall improvement alone should not be mistaken for better overall ranking.
5. Historical device/IP count features also shift. In particular, IP prior counts are nonzero in training but all zero in validation and test.

An additional implementation note: the earlier generic quantile-based PSI calculation returned zero for the prior-count features because the training quantile boundaries collapsed under their zero-heavy distributions. This step therefore recalculated their drift using explicit discrete bins. The corrected PSI values are 0.287 for device prior count and 0.744 for IP prior count (train to test).

## Decision

**Retain `account_age_hours` in the current candidate model for now.** The ablation did not show a convincing overall improvement from removing it. However, document the temporal instability and continue with threshold optimisation and temporal validation before making a final model decision.

No model selection or threshold tuning used the test set. Test figures above are descriptive diagnostics of the already-defined holdout and must not be used to choose the next model.

## Generated outputs

- `outputs/phase6/phase6_step1_temporal_split_diagnostics.csv`
- `outputs/phase6/phase6_step1_monthly_performance.csv`
- `outputs/phase6/phase6_step1_account_age_band_summary.csv`
- `outputs/phase6/phase6_step1_discrete_count_drift.csv`
- `outputs/phase6/phase6_step1_catboost_ablation_metrics.csv`
- `outputs/phase6/phase6_step1_catboost_feature_importance.csv`
- Experimental no-age models are stored under `models/experiments/phase6/` and do not replace the selected model.
