# Phase 5 – Technical Implementation

## Module and execution
`src/phase5_evaluation.py` implements `run_phase5(project_root, permutation_sample_size=2500, permutation_repeats=3)`.

## Frozen model and data
- Loads `models/selected_fraud_model.joblib` and reads model name, estimator and validation threshold.
- Loads validation/test matrices and targets from `data/processed/fraud_splits/`.
- Loads engineered train/validation/test detail tables for drift and group analysis.
- Does not refit the selected estimator or retune the threshold on test data.

## Metrics and threshold analysis
Calculates precision, recall, F1, ROC-AUC, average precision, Brier score, log loss and confusion-matrix counts. Threshold trade-offs are computed from validation predictions; the saved threshold remains the Phase 4 F1-maximising threshold.

## Permutation importance
Manual permutation importance is computed on a deterministic validation sample. Each feature is shuffled repeatedly and the decrease in validation average precision is measured. This avoids scikit-learn estimator-tag compatibility issues with CatBoost. Importance is predictive reliance, not causal effect.

## Error, group and drift analysis
- Errors are aggregated by source, browser and category; individual identifiers are not exported.
- Sex is not a model input; subgroup results are descriptive.
- Numeric and categorical PSI are computed against the training distribution. PSI is a screening indicator, not a significance test or causal diagnosis.

## Cluster reconciliation
The BIRCH assignment is merged with the engineered target table using a one-to-one `user_id` validation. The workflow fails if row counts differ, IDs are duplicated or any records are unmatched. The fraud target is joined only after clustering for post-hoc profiling.

## Outputs
Frozen-threshold validation/test metrics, threshold trade-off table and plot, test confusion matrix/ROC/PR/calibration plots, validation permutation importance, error summaries, subgroup diagnostics, numeric/categorical PSI, post-hoc cluster profile and `outputs/reports/phase5_evaluation_summary.json`.

## Interpretation
Test metrics are modest, account-age drift is very high and CatBoost score calibration is weak relative to a constant-prevalence baseline. Prospective validation, cost-sensitive threshold approval, calibration, privacy/fairness review and operational controls would be required before real-world use.
