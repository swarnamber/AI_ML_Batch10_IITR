# Phase 6 – Step 5 Technical Results: XGBoost Optimisation

## Protocol

- Ten deterministic hyperparameter configurations.
- `scale_pos_weight` fixed at the training negative-to-positive class ratio.
- Validation `aucpr` used for early stopping (70-round patience) and ranking.
- Validation F1 and F2 thresholds computed for each candidate.
- Test evaluated only for the validation-selected candidate and a reproduction of the Phase 4 baseline.
- Official model register unchanged.

## Search results

| model               |   best_iteration |   validation_pr_auc |   validation_roc_auc |   f1_threshold |   validation_precision_f1 |   validation_recall_f1 |   validation_f1 |   f2_threshold |   validation_f2 |
|:--------------------|-----------------:|--------------------:|---------------------:|---------------:|--------------------------:|-----------------------:|----------------:|---------------:|----------------:|
| depth6_slow         |               33 |            0.271658 |             0.727011 |       0.533977 |                  0.351032 |               0.283333 |        0.31357  |       0.486368 |        0.34979  |
| depth5_regularized  |               30 |            0.271638 |             0.725565 |       0.561994 |                  0.356601 |               0.279762 |        0.313542 |       0.474358 |        0.34979  |
| depth5_slow         |               48 |            0.27161  |             0.72311  |       0.553524 |                  0.353731 |               0.282143 |        0.313907 |       0.508856 |        0.349989 |
| depth3_slow         |              225 |            0.270023 |             0.723284 |       0.565637 |                  0.361635 |               0.27381  |        0.311653 |       0.499005 |        0.349863 |
| depth6_regularized  |               36 |            0.269298 |             0.727221 |       0.554242 |                  0.35725  |               0.284524 |        0.316766 |       0.47039  |        0.34979  |
| baseline_depth5     |               10 |            0.265958 |             0.718561 |       0.536542 |                  0.371336 |               0.271429 |        0.313618 |       0.502341 |        0.349863 |
| depth4_slow         |               35 |            0.264882 |             0.724901 |       0.579346 |                  0.3664   |               0.272619 |        0.312628 |       0.524223 |        0.350011 |
| depth3_fast         |               60 |            0.259224 |             0.726821 |       0.600784 |                  0.36063  |               0.272619 |        0.310508 |       0.525948 |        0.349937 |
| depth4_fast         |                7 |            0.253271 |             0.724867 |       0.539445 |                  0.36876  |               0.272619 |        0.313484 |       0.528834 |        0.349863 |
| depth4_more_samples |                7 |            0.252817 |             0.729492 |       0.525444 |                  0.375415 |               0.269048 |        0.313454 |       0.513383 |        0.34979  |

## Test descriptive comparison

| model                                 | threshold_policy   |   threshold |   validation_pr_auc |   validation_precision |   validation_recall |   validation_f1 |   test_pr_auc_descriptive |   test_precision_descriptive |   test_recall_descriptive |   test_f1_descriptive |
|:--------------------------------------|:-------------------|------------:|--------------------:|-----------------------:|--------------------:|----------------:|--------------------------:|-----------------------------:|--------------------------:|----------------------:|
| Existing Phase 4 XGBoost (reproduced) | validation_f1_max  |    0.595995 |            0.261953 |               0.364532 |            0.264286 |        0.306418 |                  0.114606 |                     0.234343 |                  0.15847  |              0.189079 |
| Existing Phase 4 XGBoost (reproduced) | validation_f2_max  |    0.380293 |            0.261953 |               0.239021 |            0.395238 |        0.297891 |                  0.114606 |                     0.167808 |                  0.334699 |              0.22354  |
| Tuned XGBoost (depth6_slow)           | validation_f1_max  |    0.533977 |            0.271658 |               0.351032 |            0.283333 |        0.31357  |                  0.119947 |                     0.225806 |                  0.210383 |              0.217822 |
| Tuned XGBoost (depth6_slow)           | validation_f2_max  |    0.486368 |            0.271658 |               0.237857 |            0.396429 |        0.297321 |                  0.119947 |                     0.170227 |                  0.348361 |              0.2287   |

## Selected candidate parameters

```json
{
  "objective": "binary:logistic",
  "base_score": null,
  "booster": null,
  "callbacks": null,
  "colsample_bylevel": null,
  "colsample_bynode": null,
  "colsample_bytree": 0.8,
  "device": null,
  "early_stopping_rounds": 70,
  "enable_categorical": false,
  "eval_metric": "aucpr",
  "feature_types": null,
  "feature_weights": null,
  "gamma": 0.1,
  "grow_policy": null,
  "importance_type": null,
  "interaction_constraints": null,
  "learning_rate": 0.02,
  "max_bin": null,
  "max_cat_threshold": null,
  "max_cat_to_onehot": null,
  "max_delta_step": null,
  "max_depth": 6,
  "max_leaves": null,
  "min_child_weight": 10,
  "missing": NaN,
  "monotone_constraints": null,
  "multi_strategy": null,
  "n_estimators": 900,
  "n_jobs": 4,
  "num_parallel_tree": null,
  "random_state": 42,
  "reg_alpha": 1,
  "reg_lambda": 10,
  "sampling_method": null,
  "scale_pos_weight": 7.40909452261706,
  "subsample": 0.8,
  "tree_method": "hist",
  "validate_parameters": null,
  "verbosity": null
}
```

Best iteration: 33

## Decision

Retain `depth6_slow` as an experimental candidate. The improvement over the Phase 4 XGBoost baseline is modest. It should be compared with the other optimised models in multi-window temporal validation before any official model-register change.

## Artifacts

- `src/phase6_step5_xgboost_optimization.py`
- `outputs/phase6/phase6_step5_xgboost_search_validation.csv`
- `outputs/phase6/phase6_step5_xgboost_selected_candidate_test_descriptive.csv`
- `outputs/phase6/phase6_step5_xgboost_optimization_summary.json`
- `models/experiments/phase6/xgboost_tuned_candidate_depth6_slow.joblib`
