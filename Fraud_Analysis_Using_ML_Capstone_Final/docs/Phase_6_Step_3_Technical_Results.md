# Phase 6 – Step 3 Technical Results: Class Imbalance

## Experiment design

The same chronological train/validation/test splits were used. CatBoost weighting policies were `None`, `Balanced` and `SqrtBalanced`; LightGBM policies were unweighted and balanced. Thresholds were selected using validation scores. Test metrics are descriptive only. The final Phase 1–5 selected model artifact was not overwritten.

## Validation F1-max operating points

| Model | Val PR-AUC | Val precision | Val recall | Val F1 | Test PR-AUC* | Test F1* |
| --- | --- | --- | --- | --- | --- | --- |
| CatBoost_none | 0.278933 | 0.377814 | 0.279762 | 0.321477 | 0.124900 | 0.212898 |
| CatBoost_Balanced | 0.277813 | 0.406137 | 0.267857 | 0.322812 | 0.125486 | 0.195885 |
| CatBoost_SqrtBalanced | 0.275543 | 0.339050 | 0.305952 | 0.321652 | 0.118841 | 0.223182 |
| LightGBM_none | 0.274686 | 0.392157 | 0.261905 | 0.314061 | 0.116888 | 0.172498 |
| LightGBM_balanced | 0.271476 | 0.328395 | 0.316667 | 0.322424 | 0.115660 | 0.218750 |

## Validation F2-max operating points

| Model | Val PR-AUC | Val precision | Val recall | Val F2 | Test PR-AUC* | Test F2* |
| --- | --- | --- | --- | --- | --- | --- |
| CatBoost_none | 0.278933 | 0.239943 | 0.397619 | 0.351431 | 0.124900 | 0.288229 |
| CatBoost_Balanced | 0.277813 | 0.230455 | 0.403571 | 0.350859 | 0.125486 | 0.289432 |
| CatBoost_SqrtBalanced | 0.275543 | 0.236325 | 0.401190 | 0.352069 | 0.118841 | 0.287483 |
| LightGBM_none | 0.274686 | 0.250765 | 0.390476 | 0.351328 | 0.116888 | 0.280028 |
| LightGBM_balanced | 0.271476 | 0.245381 | 0.395238 | 0.352217 | 0.115660 | 0.282955 |

*Test values are descriptive and were not used to select class-weight policies. The latest reproduced comparison table is `outputs/phase6/phase6_step3_class_imbalance_comparison_reproduced.csv`.*

## Interpretation

No class-weighting strategy delivers a consistent, compelling improvement over the incumbent. Unweighted CatBoost has the highest reproduced validation PR-AUC in this experiment (0.278933), while balanced CatBoost has a slightly higher validation F1 at its selected F1 threshold (0.322812 vs 0.321477). These are different operating-point trade-offs rather than a clear overall winner.

The experiment does not replace the final model-selection protocol. CatBoost remains the primary classifier and tuned LightGBM remains the backup based on the full expanding-window temporal validation results.
