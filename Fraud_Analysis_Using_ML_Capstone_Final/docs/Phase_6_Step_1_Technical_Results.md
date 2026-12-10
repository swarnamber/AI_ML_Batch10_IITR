# Phase 6 – Step 1 Technical Results

## Reproducibility and scope

- Source data: existing Phase 3 engineered chronological splits.
- Existing selected model: CatBoost, 13 trees, threshold 0.533415844095.
- Train: 105,778 records; validation: 22,667; test: 22,667.
- Original selected artifact was loaded and not overwritten.
- Incumbent model was reproduced using the saved CatBoost hyperparameters, training split and validation early stopping.
- Ablation removed only `account_age_hours`; all other columns and split membership were retained.
- The no-age model was evaluated in two forms: validation early stopping (which selected one tree) and a fixed 13-tree sensitivity run.
- Thresholds were selected using validation F1 only. Test metrics are descriptive; they were not used to select models or thresholds.

## Temporal split profile

| split      |   records |   fraud_records |   fraud_prevalence | start_purchase_time   | end_purchase_time   |   account_age_mean_hours |   account_age_median_hours |   account_age_p05_hours |   account_age_p95_hours |   device_prior_mean |   ip_prior_mean |   ip_prior_nonzero_records |
|:-----------|----------:|----------------:|-------------------:|:----------------------|:--------------------|-------------------------:|---------------------------:|------------------------:|------------------------:|--------------------:|----------------:|---------------------------:|
| train      |    105778 |           12579 |          0.118919  | 2015-01-01 00:00:44   | 2015-08-04 15:49:45 |                  1147.51 |                    1048.15 |             0.000277778 |                 2636.14 |           0.460956  |        0.430515 |                       7600 |
| validation |     22667 |             840 |          0.0370583 | 2015-08-04 15:50:42   | 2015-09-13 10:23:14 |                  1523.42 |                    1526.37 |           254.101       |                 2747.05 |           0.0576168 |        0        |                          0 |
| test       |     22667 |             732 |          0.0322936 | 2015-09-13 10:25:11   | 2015-12-16 02:56:05 |                  2128.55 |                    2221.68 |          1117.35        |                 2825.63 |           0.0724842 |        0        |                          0 |

## Monthly validation/test diagnostics

Metrics below use the incumbent model and the frozen Phase 4 threshold. Small period samples, particularly December, should be interpreted cautiously.

| dataset    | period   |     n |   fraud |   fraud_rate |   pr_auc |   roc_auc |   precision |   recall |       f1 |   account_age_mean_hours |
|:-----------|:---------|------:|--------:|-------------:|---------:|----------:|------------:|---------:|---------:|-------------------------:|
| validation | 2015-08  | 16267 |     633 |    0.0389131 | 0.317499 |  0.74188  |    0.381132 | 0.319115 | 0.347377 |                  1467.93 |
| validation | 2015-09  |  6400 |     207 |    0.0323437 | 0.141267 |  0.660666 |    0.272727 | 0.202899 | 0.232687 |                  1664.44 |
| test       | 2015-09  |  7750 |     259 |    0.0334194 | 0.11755  |  0.657102 |    0.209524 | 0.169884 | 0.187633 |                  1857.38 |
| test       | 2015-10  |  9677 |     304 |    0.0314147 | 0.116691 |  0.682018 |    0.22695  | 0.210526 | 0.21843  |                  2132.87 |
| test       | 2015-11  |  4672 |     145 |    0.031036  | 0.1744   |  0.688561 |    0.263566 | 0.234483 | 0.248175 |                  2492.34 |
| test       | 2015-12  |   568 |      24 |    0.0422535 | 0.181416 |  0.599533 |    0.222222 | 0.166667 | 0.190476 |                  2762.47 |

## Account-age band profile

| account_age_band   |   test |   train |   validation |
|:-------------------|-------:|--------:|-------------:|
| 1-24h              |      0 |    4876 |          180 |
| 1-7d               |      0 |    6428 |          542 |
| 30-60d             |   2914 |   26189 |         6110 |
| 60-120d            |  19712 |   39126 |        12091 |
| 7-30d              |     41 |   23500 |         3733 |
| <=1h               |      0 |    5659 |           11 |

Counts by age band are shown above. The fraud-rate CSV is `outputs/phase6/phase6_step1_account_age_band_summary.csv`.

## CatBoost feature ablation

| experiment                                          | dataset          |   tree_count |   validation_selected_threshold |    pr_auc |   roc_auc |   precision |   recall |       f1 |   precision_at_original_threshold |   recall_at_original_threshold |   f1_at_original_threshold |
|:----------------------------------------------------|:-----------------|-------------:|--------------------------------:|----------:|----------:|------------:|---------:|---------:|----------------------------------:|-------------------------------:|---------------------------:|
| CatBoost incumbent (reproduced)                     | validation       |           13 |                        0.533416 | 0.277813  |  0.721921 |    0.356725 | 0.290476 | 0.32021  |                          0.356725 |                       0.290476 |                   0.32021  |
| CatBoost incumbent (reproduced)                     | test_descriptive |           13 |                        0.533416 | 0.125486  |  0.671672 |    0.228482 | 0.199454 | 0.212983 |                          0.228482 |                       0.199454 |                   0.212983 |
| CatBoost without account_age_hours (early stopping) | validation       |            1 |                        0.495    | 0.108326  |  0.672077 |    0.198565 | 0.296429 | 0.237822 |                          0        |                       0        |                   0        |
| CatBoost without account_age_hours (early stopping) | test_descriptive |            1 |                        0.495    | 0.0988951 |  0.676982 |    0.170861 | 0.352459 | 0.230152 |                          0        |                       0        |                   0        |
| CatBoost without account_age_hours (fixed 13 trees) | validation       |           13 |                        0.55     | 0.130343  |  0.673963 |    0.200323 | 0.295238 | 0.238691 |                          0.1992   |                       0.296429 |                   0.238278 |
| CatBoost without account_age_hours (fixed 13 trees) | test_descriptive |           13 |                        0.55     | 0.115389  |  0.672271 |    0.171622 | 0.346995 | 0.229656 |                          0.169887 |                       0.348361 |                   0.228392 |

## Incumbent feature importance

| feature                        |   importance |
|:-------------------------------|-------------:|
| account_age_hours              |   68.2531    |
| device_prior_transaction_count |   28.1158    |
| category_electronics           |    0.962283  |
| ip_prior_transaction_count     |    0.583189  |
| purchase_month_cos             |    0.468748  |
| purchase_hour_sin              |    0.347573  |
| source_Direct                  |    0.335157  |
| purchase_month_sin             |    0.243371  |
| purchase_hour_cos              |    0.167314  |
| purchase_day_cos               |    0.13307   |
| browser_Safari                 |    0.12402   |
| source_Ads                     |    0.0955486 |

## Drift checks

- Account-age PSI, train to validation: 0.354699
- Account-age PSI, train to test: 4.371804

Prior-count feature drift was recalculated with discrete bins `0`, `1`, `2–4`, and `5+`, because quantile-based bins collapse for zero-heavy discrete variables.

| feature                        |   psi_train_validation |   psi_train_test |
|:-------------------------------|-----------------------:|-----------------:|
| device_prior_transaction_count |               0.318976 |         0.286869 |
| ip_prior_transaction_count     |               0.744317 |         0.744317 |

## Interpretation and limitations

The feature ablation shows that account age materially contributes to ranking performance: removing it lowers validation and test PR-AUC. Its high feature importance and large train-to-test PSI nevertheless make it a major source of temporal sensitivity. The experiment does not prove causality or establish that account age alone explains the performance drop.

The validation period itself is not stationary: monthly validation PR-AUC is higher in August than September. This is an additional reason to use multiple chronological validation windows in the next experiment.

The no-age model's improved test recall and slightly higher F1 at a validation-selected threshold are accompanied by materially lower precision and lower PR-AUC. This is a threshold trade-off, not evidence of better ranking quality.

## Decision

Keep account age in the incumbent feature set pending further experiments. Continue to Step 2: threshold optimisation, keeping the original test set out of the tuning loop.
