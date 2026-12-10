# Phase 6 – Step 5: XGBoost Hyperparameter Tuning

## Objective

The existing XGBoost classifier was retested using a controlled set of ten configurations. The aim was to improve validation PR-AUC and check whether the candidate retains its ranking performance in the later period.

All candidates retained the original training class-imbalance weight (`scale_pos_weight`). Validation `aucpr` was used for early stopping and candidate ranking. The test set was scored only for the validation-selected candidate and a reproduction of the original Phase 4 XGBoost settings.

## Validation search results

| Candidate | Best iteration | Validation PR-AUC | Validation ROC-AUC | Validation F1 |
|---|---:|---:|---:|---:|
| depth6_slow | 33 | 0.2717 | 0.7270 | 0.3136 |
| depth5_regularized | 30 | 0.2716 | 0.7256 | 0.3135 |
| depth5_slow | 48 | 0.2716 | 0.7231 | 0.3139 |
| depth3_slow | 225 | 0.2700 | 0.7233 | 0.3117 |
| depth6_regularized | 36 | 0.2693 | 0.7272 | 0.3168 |
| baseline_depth5 | 10 | 0.2660 | 0.7186 | 0.3136 |
| depth4_slow | 35 | 0.2649 | 0.7249 | 0.3126 |
| depth3_fast | 60 | 0.2592 | 0.7268 | 0.3105 |
| depth4_fast | 7 | 0.2533 | 0.7249 | 0.3135 |
| depth4_more_samples | 7 | 0.2528 | 0.7295 | 0.3135 |

The selected candidate is **depth6_slow**: depth 6, learning rate 0.02, 10 minimum child weight, and regularisation. Early stopping retained 33 boosting iterations.

## Selected candidate versus the original Phase 4 configuration

| Model | Validation PR-AUC | Test PR-AUC (descriptive) | Test precision at F1 threshold | Test recall at F1 threshold | Test F1 at F1 threshold |
|---|---:|---:|---:|---:|---:|
| Original Phase 4 settings | 26.20% | 11.46% | 23.43% | 15.85% | 18.91% |
| Tuned candidate | 27.17% | 11.99% | 22.58% | 21.04% | 21.78% |

At the recall-oriented F2 thresholds, test F1 is 22.87% for the tuned candidate versus 22.35% for the original configuration. Test recall is 34.84% versus 33.47%.

## Interpretation

The tuned candidate improves validation PR-AUC by approximately 0.97 percentage points and descriptive test PR-AUC by approximately 0.53 percentage points. The F1-oriented test threshold produces a modest recall and F1 improvement, with a small precision reduction. The F2-oriented test metrics are also slightly better.

These are encouraging but modest gains. They are not sufficient to declare XGBoost superior or production-ready. A single chronological validation window and a single later holdout cannot establish stable future generalisation.

## Decision

Retain `depth6_slow` as an experimental XGBoost candidate. Do not replace the existing model decision yet. Compare it against tuned CatBoost and LightGBM during the later multi-window temporal validation stage.

## Generated outputs

- `outputs/phase6/phase6_step5_xgboost_search_validation.csv`
- `outputs/phase6/phase6_step5_xgboost_selected_candidate_test_descriptive.csv`
- `outputs/phase6/phase6_step5_xgboost_optimization_summary.json`
- `src/phase6_step5_xgboost_optimization.py`
- Experimental model: `models/experiments/phase6/xgboost_tuned_candidate_depth6_slow.joblib`
