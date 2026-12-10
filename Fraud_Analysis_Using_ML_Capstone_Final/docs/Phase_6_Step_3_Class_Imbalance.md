# Phase 6 – Step 3: Class Imbalance Strategy Experiments

## Objective

The fraud label is imbalanced: 11.89% fraud in training, 3.71% in validation and 3.23% in test. This experiment checks whether class weighting materially improves the ranking and classification trade-off.

The CatBoost and LightGBM algorithms were trained with alternative weighting policies. All candidates used the existing chronological training and validation splits. Model early stopping and threshold selection used validation data only. Test results are descriptive and did not select a strategy.

## Class-weighting candidates

- CatBoost: no class weights, `Balanced`, and `SqrtBalanced`.
- LightGBM: no class weights and `balanced`.
- For each model, validation F1-maximising and F2-maximising thresholds were recorded.
- The estimator selected in Phase 1–5 was not overwritten. New models are saved under `models/experiments/phase6/`.

## Results at validation F1-maximising thresholds

| Model / weighting | Validation PR-AUC | Validation ROC-AUC | Precision | Recall | F1 | Test PR-AUC (descriptive) |
|---|---:|---:|---:|---:|---:|---:|
| CatBoost_none | 0.2799 | 0.7277 | 35.98% | 29.17% | 0.3222 | 0.1225 |
| CatBoost_Balanced | 0.2778 | 0.7219 | 40.61% | 26.79% | 0.3228 | 0.1255 |
| CatBoost_SqrtBalanced | 0.2758 | 0.7269 | 37.18% | 27.26% | 0.3146 | 0.1120 |
| LightGBM_none | 0.2754 | 0.7196 | 29.37% | 33.81% | 0.3143 | 0.1188 |
| LightGBM_balanced | 0.2712 | 0.7068 | 31.27% | 33.10% | 0.3216 | 0.1197 |

## Recall-oriented F2 comparison

| Model / weighting | Validation F2 | Validation recall | Test recall (descriptive) | Test precision (descriptive) | Test F1 (descriptive) |
|---|---:|---:|---:|---:|---:|
| CatBoost_none | 0.3511 | 39.52% | 34.97% | 17.19% | 0.2305 |
| CatBoost_Balanced | 0.3509 | 40.36% | 35.25% | 16.87% | 0.2282 |
| CatBoost_SqrtBalanced | 0.3514 | 39.52% | 34.56% | 17.20% | 0.2297 |
| LightGBM_none | 0.3515 | 38.93% | 31.69% | 17.11% | 0.2222 |
| LightGBM_balanced | 0.3518 | 39.52% | 34.56% | 16.93% | 0.2273 |

## Existing balanced-training references from Phase 4

These results were already generated in Phase 4 and are included as context; they were not refit in this experiment.

| Model | Validation PR-AUC | Validation recall | Test PR-AUC (descriptive) | Test recall (descriptive) |
|---|---:|---:|---:|---:|
| balanced_random_forest | 0.2683 | 32.74% | 0.1149 | 21.99% |
| random_forest_balanced | 0.2643 | 34.17% | 0.1094 | 25.82% |
| easy_ensemble | 0.2055 | 39.52% | 0.0811 | 35.25% |

## Interpretation

1. No class-weighting strategy dominates across validation and test descriptive metrics.
2. Unweighted CatBoost has the highest validation PR-AUC in this experiment (27.99%), slightly above the incumbent Balanced CatBoost (27.78%). Its descriptive test PR-AUC is lower (12.25% versus 12.55%).
3. Balanced CatBoost has the highest test PR-AUC among the new candidates (12.55%), but this is a descriptive comparison, not a basis for selecting the strategy.
4. The F2 policies show similar validation recall across the weighted CatBoost variants. On test, their recall values are also similar, with precision remaining low.
5. Existing balanced ensembles provide higher recall at some thresholds but have lower PR-AUC, especially EasyEnsemble. This illustrates the precision/recall trade-off rather than a universal advantage of resampling.

## Decision

Retain the incumbent Balanced CatBoost as the reference candidate. Do not switch to unweighted CatBoost based on the small validation PR-AUC gain, because that gain does not carry through to the later test period. Continue to model-specific optimisation and multi-window temporal validation.

The results do not establish that class weighting is unnecessary or optimal; they show that the tested weighting choices have modest and inconsistent effects under this chronological split.

## Generated outputs

- `outputs/phase6/phase6_step3_class_imbalance_comparison.csv`
- `outputs/phase6/phase6_step3_existing_balanced_ensemble_reference.csv`
- `outputs/phase6/phase6_step3_class_imbalance_summary.json`
- `src/phase6_step3_class_imbalance.py`
- Experimental model artifacts under `models/experiments/phase6/`
