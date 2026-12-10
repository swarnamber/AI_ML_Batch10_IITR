# Phase 6 – Step 6 Technical Results: HistGradientBoosting

## Protocol

- Eleven deterministic configurations.
- `class_weight='balanced'`.
- Internal random early stopping disabled for candidate search; fixed `max_iter` values evaluated on the chronological validation split.
- Candidate ranking by validation average precision (PR-AUC).
- F1 and F2 thresholds selected on validation only.
- Test evaluated only for the validation-selected candidate and reproduced Phase 4 baseline.
- Official model register unchanged.

## Search results

| model                 |   iterations |   validation_pr_auc |   validation_roc_auc |   f1_threshold |   validation_precision_f1 |   validation_recall_f1 |   validation_f1 |   f2_threshold |   validation_f2 |
|:----------------------|-------------:|--------------------:|---------------------:|---------------:|--------------------------:|-----------------------:|----------------:|---------------:|----------------:|
| leaves15_slow         |          300 |            0.27312  |             0.714177 |       0.611343 |                  0.391379 |               0.270238 |        0.319718 |       0.322237 |        0.351488 |
| leaves31_very_slow    |          400 |            0.270983 |             0.707601 |       0.539511 |                  0.332889 |               0.297619 |        0.314268 |       0.373574 |        0.351919 |
| leaves31_slow         |          300 |            0.268513 |             0.708039 |       0.514521 |                  0.313167 |               0.314286 |        0.313725 |       0.380409 |        0.352442 |
| leaves15_mid          |          250 |            0.267573 |             0.715602 |       0.54242  |                  0.338336 |               0.295238 |        0.315321 |       0.362714 |        0.351993 |
| leaves31_regularized  |          300 |            0.265538 |             0.70468  |       0.484973 |                  0.29118  |               0.32619  |        0.307692 |       0.309279 |        0.349803 |
| baseline_fixed160     |          160 |            0.264051 |             0.698242 |       0.525694 |                  0.332875 |               0.288095 |        0.30887  |       0.301533 |        0.350082 |
| leaves15_fast         |          200 |            0.263227 |             0.698039 |       0.470722 |                  0.286139 |               0.344048 |        0.312432 |       0.340936 |        0.347503 |
| leaves15_conservative |          250 |            0.262999 |             0.703638 |       0.498176 |                  0.3042   |               0.319048 |        0.311447 |       0.348758 |        0.350042 |
| leaves63_regularized  |          400 |            0.262447 |             0.698204 |       0.512372 |                  0.313939 |               0.308333 |        0.311111 |       0.309764 |        0.347366 |
| leaves31_large_leaf   |          350 |            0.261485 |             0.693486 |       0.486296 |                  0.306145 |               0.32619  |        0.31585  |       0.300072 |        0.344546 |
| leaves63_mid          |          300 |            0.259595 |             0.691773 |       0.489241 |                  0.306792 |               0.311905 |        0.309327 |       0.29203  |        0.344046 |

## Test descriptive comparison

| model                         | threshold_policy   |   threshold |   validation_pr_auc |   validation_precision |   validation_recall |   validation_f1 |   test_pr_auc_descriptive |   test_precision_descriptive |   test_recall_descriptive |   test_f1_descriptive |
|:------------------------------|:-------------------|------------:|--------------------:|-----------------------:|--------------------:|----------------:|--------------------------:|-----------------------------:|--------------------------:|----------------------:|
| Existing Phase 4 HGB baseline | validation_f1_max  |    0.543743 |             0.27249 |               0.345781 |            0.297619 |        0.319898 |                  0.119652 |                     0.20529  |                  0.222678 |              0.21363  |
| Existing Phase 4 HGB baseline | validation_f2_max  |    0.426586 |             0.27249 |               0.244477 |            0.395238 |        0.302093 |                  0.119652 |                     0.171622 |                  0.346995 |              0.229656 |
| Tuned HGB (leaves15_slow)     | validation_f1_max  |    0.611343 |             0.27312 |               0.391379 |            0.270238 |        0.319718 |                  0.122585 |                     0.234875 |                  0.180328 |              0.204019 |
| Tuned HGB (leaves15_slow)     | validation_f2_max  |    0.322237 |             0.27312 |               0.24183  |            0.396429 |        0.300406 |                  0.122585 |                     0.168304 |                  0.351093 |              0.227534 |

## Selected candidate parameters

```json
{
  "categorical_features": "from_dtype",
  "class_weight": "balanced",
  "early_stopping": false,
  "interaction_cst": null,
  "l2_regularization": 5.0,
  "learning_rate": 0.03,
  "loss": "log_loss",
  "max_bins": 255,
  "max_depth": null,
  "max_features": 1.0,
  "max_iter": 300,
  "max_leaf_nodes": 15,
  "min_samples_leaf": 50,
  "monotonic_cst": null,
  "n_iter_no_change": 10,
  "random_state": 42,
  "scoring": "loss",
  "tol": 1e-07,
  "validation_fraction": 0.1,
  "verbose": 0,
  "warm_start": false
}
```

## Decision

Retain `leaves15_slow` as an experimental candidate only. The validation PR-AUC improvement over the Phase 4 baseline is small, and test results are mixed. No official model-register change is justified.

## Artifacts

- `src/phase6_step6_histgb_optimization.py`
- `outputs/phase6/phase6_step6_histgb_search_validation.csv`
- `outputs/phase6/phase6_step6_histgb_selected_candidate_test_descriptive.csv`
- `outputs/phase6/phase6_step6_histgb_optimization_summary.json`
- `models/experiments/phase6/histgb_tuned_candidate_leaves15_slow.joblib`
