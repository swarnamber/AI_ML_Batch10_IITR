# Phase 6 – Fraud Model Performance Improvement and Optimisation

## Purpose and scope

Phase 6 was added to investigate the gap between validation and chronological test performance before declaring the fraud classifier complete. It is a research and optimisation phase, not deployment. Hosting, production payment integration, live scoring and monitoring remain out of scope.

The experiments use only the supplied `Purchase_Fraud_Data.csv` and the chronological splits created in Phase 3. The original Phase 1–5 artifacts are preserved, except that the official LightGBM backup now points to the tuned LightGBM candidate after the multi-window validation review. The former Phase 4 LightGBM backup is preserved under `models/experiments/phase6/`.

## Experiments completed

1. **Temporal performance investigation and CatBoost feature ablation.** Investigated prevalence and feature drift, then compared CatBoost with and without `account_age_hours`.
2. **Threshold optimisation.** Compared F1-, F2- and illustrative precision/recall-constrained operating points using validation data only.
3. **Class imbalance strategies.** Compared unweighted, balanced and square-root-balanced CatBoost, plus weighted/unweighted LightGBM.
4. **LightGBM optimisation.** Tested ten configurations and retained `leaves15_lr02` as the tuned backup candidate.
5. **XGBoost optimisation.** Tested ten configurations and retained `depth6_slow` as an experimental candidate.
6. **HistGradientBoosting optimisation.** Tested eleven configurations and retained `leaves15_slow` as an experimental candidate.
7. **Multi-window temporal validation.** Compared CatBoost, tuned LightGBM, tuned XGBoost and tuned HistGradientBoosting over three expanding chronological folds.
8. **Probability calibration.** Compared raw scores, Platt scaling and isotonic regression; selected Platt scaling using a chronological validation holdout.

## Main findings

### Temporal shift is the main concern

Fraud prevalence decreases from 11.89% in training to 3.71% in validation and 3.23% in test. Mean account age rises from 1,147.5 hours in training to 2,128.5 hours in test. The test period contains no transactions from accounts less than 30 days old, even though the training data contains very high fraud rates for very young accounts.

CatBoost relies heavily on `account_age_hours` (68.25% feature importance) and `device_prior_transaction_count` (28.12%). Removing account age reduces PR-AUC, so it was retained, but its temporal sensitivity remains a major limitation.

### Thresholds change the alert trade-off

The existing CatBoost threshold is 0.533416. A validation F2-max threshold of 0.351290 increases test recall from 19.95% to 35.25% descriptively, but precision falls from 22.85% to 16.87%. Threshold choice is a business decision, not a way to repair model ranking.

### Class weights have modest, inconsistent effects

Unweighted CatBoost slightly improves validation PR-AUC but not test PR-AUC. Balanced CatBoost remains the reference. No tested weighting approach dominates on all metrics.

### Alternative model tuning produced modest gains

- Tuned LightGBM (`leaves15_lr02`) improves validation PR-AUC to 27.83% and descriptive test PR-AUC to 12.36%.
- Tuned XGBoost (`depth6_slow`) improves validation PR-AUC to 27.17% and descriptive test PR-AUC to 11.99%.
- Tuned HistGradientBoosting (`leaves15_slow`) improves validation PR-AUC only marginally to 27.31% and descriptive test PR-AUC to 12.26%.

These improvements are not large enough to establish a decisive alternative to CatBoost.

### Multi-window validation confirms a shared temporal problem

Three expanding-window folds show declining PR-AUC for every model. Mean PR-AUC is 36.76% for tuned LightGBM and 36.64% for CatBoost; the difference is only 0.12 percentage points. CatBoost has slightly higher mean ROC-AUC. The models are effectively close, and there is no decisive winner.

### Platt scaling improves probability reliability

On the final test period, Platt scaling reduces Brier score from 0.11929 to 0.02970 and log loss from 0.42007 to 0.12963. Mean predicted probability becomes 3.32%, close to the observed 3.23% prevalence.

PR-AUC and ROC-AUC remain unchanged. Calibration improves probability interpretation, not fraud ranking. The calibrator is experimental and has no classification threshold assigned.

## Final model decisions

| Task | Primary | Backup | Decision |
|---|---|---|---|
| Fraud classification | CatBoost | Tuned LightGBM (`leaves15_lr02`) | Retain CatBoost as primary; tuned LightGBM is a close backup after multi-window validation |
| Customer clustering | BIRCH | Diagonal GMM | Unchanged from Phase 4 |

The tuned XGBoost and HistGradientBoosting candidates remain experimental alternatives. The Platt calibrator is a separate experimental artifact and does not replace the classifier.

## What has not been established

- No aspirational precision, recall, F1, ROC-AUC or PR-AUC target was forced.
- The test set was not used to select Phase 6 models or thresholds.
- One final chronological test window does not establish future performance.
- The source data does not prove whether the strong account-age relationship is a real fraud pattern or a dataset-construction artefact.
- No deployment or production readiness is claimed.
- The final decision threshold requires agreed false-positive/missed-fraud costs and investigation capacity.

## Detailed step reports

See the individual `Phase_6_Step_*` documents in `docs/` for each experiment's protocol, metrics, interpretation and generated artifacts.
