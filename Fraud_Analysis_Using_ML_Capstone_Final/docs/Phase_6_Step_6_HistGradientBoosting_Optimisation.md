# Phase 6 – Step 6: HistGradientBoosting Optimisation

## Objective

Investigate whether HistGradientBoosting can provide a stronger alternative to the existing boosting models.

Eleven deterministic configurations were compared. The candidates retained balanced class weights and were trained with internal early stopping disabled. This means each candidate was fit on the training split for its specified number of iterations and then evaluated on the chronological validation split. The validation PR-AUC determined the ranking.

The original Phase 4 HistGradientBoosting model was also reproduced as a reference. Test metrics were calculated only for the selected validation candidate and that reference model.

## Validation search results

| Candidate | Iterations | Validation PR-AUC | Validation ROC-AUC | Validation F1 |
|---|---:|---:|---:|---:|
| leaves15_slow | 300 | 0.2731 | 0.7142 | 0.3197 |
| leaves31_very_slow | 400 | 0.2710 | 0.7076 | 0.3143 |
| leaves31_slow | 300 | 0.2685 | 0.7080 | 0.3137 |
| leaves15_mid | 250 | 0.2676 | 0.7156 | 0.3153 |
| leaves31_regularized | 300 | 0.2655 | 0.7047 | 0.3077 |
| baseline_fixed160 | 160 | 0.2641 | 0.6982 | 0.3089 |
| leaves15_fast | 200 | 0.2632 | 0.6980 | 0.3124 |
| leaves15_conservative | 250 | 0.2630 | 0.7036 | 0.3114 |
| leaves63_regularized | 400 | 0.2624 | 0.6982 | 0.3111 |
| leaves31_large_leaf | 350 | 0.2615 | 0.6935 | 0.3159 |
| leaves63_mid | 300 | 0.2596 | 0.6918 | 0.3093 |

The selected candidate is **leaves15_slow**: 15 leaf nodes, learning rate 0.03, 50 minimum samples per leaf, L2 regularisation 5, and 300 iterations.

## Selected candidate versus the original Phase 4 model

| Model | Validation PR-AUC | Test PR-AUC (descriptive) | Test precision at F1 threshold | Test recall at F1 threshold | Test F1 at F1 threshold |
|---|---:|---:|---:|---:|---:|
| Original Phase 4 HGB | 27.25% | 11.97% | 20.53% | 22.27% | 21.36% |
| Tuned candidate | 27.31% | 12.26% | 23.49% | 18.03% | 20.40% |

At the recall-oriented F2 thresholds, the original model has descriptive test F1 of 22.97%, compared with 22.75% for the tuned candidate. The tuned candidate has slightly higher test recall (35.11% versus 34.70%) but slightly lower precision.

## Interpretation

The validation PR-AUC improvement is very small, and the test threshold-level results are mixed. The tuned candidate does not demonstrate a convincing advantage over the original HGB model. The model family remains a useful reference, but it is not currently a leading replacement candidate.

## Decision

Keep the tuned HistGradientBoosting model as an experimental candidate only. Do not replace CatBoost or LightGBM based on these results.

## Generated outputs

- `outputs/phase6/phase6_step6_histgb_search_validation.csv`
- `outputs/phase6/phase6_step6_histgb_selected_candidate_test_descriptive.csv`
- `outputs/phase6/phase6_step6_histgb_optimization_summary.json`
- `src/phase6_step6_histgb_optimization.py`
- Experimental model: `models/experiments/phase6/histgb_tuned_candidate_leaves15_slow.joblib`
