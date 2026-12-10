# Phase 6 – Step 4 Technical Results: LightGBM Optimisation

## Protocol

- Ten deterministic hyperparameter configurations.
- Balanced class weights retained for the primary search.
- Validation `average_precision` used as the early-stopping metric (80-round patience).
- `subsample_freq=1` enabled row subsampling; setting `subsample` alone does not activate row sampling in LightGBM.
- Hyperparameters ranked by validation PR-AUC; validation F1 used as a secondary metric.
- Test was scored only for the validation-selected candidate and the pre-existing backup.
- Official backup artifact and model register were not changed.

## Search results

| model                       |   best_iteration |   validation_pr_auc |   validation_roc_auc |   f1_threshold |   validation_precision_f1 |   validation_recall_f1 |   validation_f1 |   f2_threshold |   validation_f2 |
|:----------------------------|-----------------:|--------------------:|---------------------:|---------------:|--------------------------:|-----------------------:|----------------:|---------------:|----------------:|
| leaves15_lr02               |              102 |            0.278264 |             0.723783 |       0.575746 |                  0.373802 |               0.278571 |        0.319236 |       0.504299 |        0.351753 |
| leaves15_depth5             |               98 |            0.276919 |             0.716769 |       0.594868 |                  0.373397 |               0.277381 |        0.318306 |       0.255639 |        0.35217  |
| leaves31_depth8             |               98 |            0.276642 |             0.716811 |       0.619035 |                  0.376221 |               0.275    |        0.317744 |       0.415669 |        0.3511   |
| leaves63_depth9             |               18 |            0.276422 |             0.720229 |       0.524273 |                  0.372019 |               0.278571 |        0.318584 |       0.451408 |        0.351118 |
| leaves63_depth7             |               18 |            0.27611  |             0.721123 |       0.527864 |                  0.379705 |               0.27619  |        0.319779 |       0.472712 |        0.350951 |
| leaves31_slow               |               81 |            0.276093 |             0.720761 |       0.552377 |                  0.356828 |               0.289286 |        0.319527 |       0.385357 |        0.351135 |
| leaves31_lr03_reg5          |               80 |            0.275655 |             0.720147 |       0.588999 |                  0.365591 |               0.283333 |        0.319249 |       0.452263 |        0.351026 |
| leaves63_reg10              |              201 |            0.275394 |             0.717268 |       0.617516 |                  0.393728 |               0.269048 |        0.319661 |       0.387045 |        0.350951 |
| baseline_balanced_reference |              161 |            0.274071 |             0.713491 |       0.619046 |                  0.385787 |               0.271429 |        0.318658 |       0.436427 |        0.350951 |
| leaves31_fast               |               33 |            0.273864 |             0.721877 |       0.58849  |                  0.361111 |               0.278571 |        0.314516 |       0.463736 |        0.3511   |

## Final descriptive comparison

| model                            | threshold_policy   |   threshold |   validation_pr_auc |   validation_precision |   validation_recall |   validation_f1 |   test_pr_auc_descriptive |   test_precision_descriptive |   test_recall_descriptive |   test_f1_descriptive |
|:---------------------------------|:-------------------|------------:|--------------------:|-----------------------:|--------------------:|----------------:|--------------------------:|-----------------------------:|--------------------------:|----------------------:|
| Existing Phase 4 LightGBM backup | validation_f1_max  |    0.516619 |            0.271192 |               0.312711 |            0.330952 |        0.321573 |                  0.119685 |                     0.19206  |                  0.244536 |              0.215144 |
| Existing Phase 4 LightGBM backup | validation_f2_max  |    0.399033 |            0.271192 |               0.244297 |            0.395238 |        0.301955 |                  0.119685 |                     0.169344 |                  0.345628 |              0.227314 |
| Tuned LightGBM (leaves15_lr02)   | validation_f1_max  |    0.575746 |            0.278264 |               0.373802 |            0.278571 |        0.319236 |                  0.123579 |                     0.228758 |                  0.191257 |              0.208333 |
| Tuned LightGBM (leaves15_lr02)   | validation_f2_max  |    0.504299 |            0.278264 |               0.246097 |            0.394048 |        0.302975 |                  0.123579 |                     0.173064 |                  0.338798 |              0.229099 |

## Selected candidate parameters

```json
{
  "boosting_type": "gbdt",
  "class_weight": "balanced",
  "colsample_bytree": 0.8,
  "importance_type": "split",
  "learning_rate": 0.02,
  "max_depth": -1,
  "min_child_samples": 30,
  "min_child_weight": 0.001,
  "min_split_gain": 0.0,
  "n_estimators": 600,
  "n_jobs": 4,
  "num_leaves": 15,
  "objective": null,
  "random_state": 42,
  "reg_alpha": 0.1,
  "reg_lambda": 1,
  "subsample": 0.8,
  "subsample_for_bin": 200000,
  "subsample_freq": 1,
  "verbosity": -1
}
```

Best iteration: 102

## Decision

The candidate `leaves15_lr02` is retained as an experimental model only. It shows a modest PR-AUC improvement over the existing backup, but threshold-level test metrics are mixed. The official backup is not replaced pending additional chronological validation.

## Artifacts

- `src/phase6_step4_lightgbm_optimization.py`
- `outputs/phase6/phase6_step4_lightgbm_search_validation.csv`
- `outputs/phase6/phase6_step4_lightgbm_selected_candidate_test_descriptive.csv`
- `outputs/phase6/phase6_step4_lightgbm_optimization_summary.json`
- `models/experiments/phase6/lightgbm_tuned_candidate_leaves15_lr02.joblib`
