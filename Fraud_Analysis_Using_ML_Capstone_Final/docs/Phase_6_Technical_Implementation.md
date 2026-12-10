# Phase 6 – Technical Implementation and Reproducibility

## Execution scope

Phase 6 is implemented as independent Python scripts under `src/phase6_step*.py`. Run them from the project root after the Phase 3–5 processed splits and model artifacts exist. The scripts do not invoke deployment, hosting or live payment integration.

All model experiments use the supplied dataset only. The original selected CatBoost artifact remains unchanged. The original Phase 4 LightGBM backup is preserved under `models/experiments/phase6/lightgbm_phase4_original_backup.joblib`; the official backup path now contains the tuned LightGBM candidate.

## Run order in VS Code

```bash
python src/phase6_step1_temporal_ablation.py
python src/phase6_step2_threshold_optimization.py
python src/phase6_step3_class_imbalance.py
python src/phase6_step4_lightgbm_optimization.py
python src/phase6_step5_xgboost_optimization.py
python src/phase6_step6_histgb_optimization.py
python src/phase6_step7_temporal_validation.py
python src/phase6_step8_probability_calibration.py
```

The scripts use the Phase 3 chronological splits, preprocessor artifacts and model files. Phase 7 temporal validation fits a separate preprocessing transformer within each fold.

## Step-by-step implementation summary

| Step | Script | Method |
|---|---|---|
| 1 | `phase6_step1_temporal_ablation.py` | Chronological diagnostics; CatBoost with and without account age |
| 2 | `phase6_step2_threshold_optimization.py` | Exact validation PR-curve thresholds for F1, F2 and illustrative constraints |
| 3 | `phase6_step3_class_imbalance.py` | CatBoost none/Balanced/SqrtBalanced; LightGBM none/balanced |
| 4 | `phase6_step4_lightgbm_optimization.py` | Ten deterministic LightGBM configurations, validation average precision |
| 5 | `phase6_step5_xgboost_optimization.py` | Ten deterministic XGBoost configurations, validation AUC-PR |
| 6 | `phase6_step6_histgb_optimization.py` | Eleven HistGradientBoosting configurations; internal random early stopping disabled during search |
| 7 | `phase6_step7_temporal_validation.py` | Three expanding chronological folds; fold-specific preprocessing |
| 8 | `phase6_step8_probability_calibration.py` | Chronological validation calibration holdout; Platt vs isotonic |

## Temporal diagnostics and feature ablation

The chronological 70/15/15 split is retained for initial comparison. Account-age PSI train-to-test is 4.3718. The prior-count variables are zero-heavy, so their drift was recomputed with explicit discrete bins (`0`, `1`, `2–4`, `5+`): device prior count PSI 0.2869 and IP prior count PSI 0.7443.

CatBoost feature importance is concentrated in `account_age_hours` (68.25%) and `device_prior_transaction_count` (28.12%). Removing account age reduces validation PR-AUC from 0.2778 to 0.1303 in the fixed 13-tree comparison and test PR-AUC from 0.1255 to 0.1154. The no-age model increases recall at its validation-selected threshold but lowers precision. Account age remains in the reference model.

## Threshold policies

The frozen CatBoost model is not refit. Thresholds are selected using validation scores only:
- Existing Phase 4 threshold: 0.533416.
- Validation F1 maximum: 0.561165.
- Validation F2 maximum: 0.351290.
- Validation precision-at-least-40% example: 0.560345.
- Validation recall-at-least-50% example: 0.339529.

The precision/recall constraints are illustrative, not business-approved. Test results are descriptive only. PR-AUC and ROC-AUC are threshold-independent and do not change when the threshold changes.

## Class imbalance and model tuning

Class weighting was compared with no weights for CatBoost and LightGBM. Balanced CatBoost remains the reference because the unweighted model's small validation PR-AUC gain did not persist on the later test window.

Tuned model artifacts:
- LightGBM: `models/experiments/phase6/lightgbm_tuned_candidate_leaves15_lr02.joblib`
- XGBoost: `models/experiments/phase6/xgboost_tuned_candidate_depth6_slow.joblib`
- HistGradientBoosting: `models/experiments/phase6/histgb_tuned_candidate_leaves15_slow.joblib`

LightGBM tuning enables `subsample_freq=1`; setting `subsample` alone does not activate row sampling. LightGBM early stopping uses validation `average_precision`. XGBoost early stopping uses `aucpr`. HistGradientBoosting candidate search uses fixed iteration counts and the chronological validation split, with internal random early stopping disabled.

## Expanding-window temporal validation

The first 85% of the chronological dataset is used for three expanding-window folds:
- Fold 1: train 0–50%, validate 50–60%.
- Fold 2: train 0–60%, validate 60–70%.
- Fold 3: train 0–70%, validate 70–85%.

Identical purchase timestamps are kept together at boundaries. The final 15% test period is excluded from this experiment. Each fold fits its own `StandardScaler` and `OneHotEncoder` on fold training data only. XGBoost `scale_pos_weight` is recomputed from each fold's training labels.

Mean validation PR-AUC:
- Tuned LightGBM: 0.367636.
- CatBoost primary: 0.368243.
- Tuned HistGradientBoosting: 0.362239.
- Tuned XGBoost: 0.355625.

The LightGBM–CatBoost difference is 0.000607; this is not a decisive gap. CatBoost has the higher mean ROC-AUC (0.751643 vs 0.746461). All four models decline in later folds.

## Probability calibration

The frozen CatBoost model generates validation scores. The first 70% of the chronological validation period is used to fit Platt and isotonic calibrators; the later 30% is used to compare Brier score and log loss. Platt is selected and refit on the full validation scores. Only then is the final test set scored.

Test Brier score: raw 0.119290; Platt 0.029701. Test log loss: raw 0.420071; Platt 0.129634. Test mean predicted probability after Platt: 0.033200; test prevalence: 0.032294. PR-AUC and ROC-AUC remain 0.125486 and 0.671672.

The calibration artifact is `models/experiments/phase6/catboost_platt_calibrator_experimental.joblib`. It is not included in the classifier bundle, and no threshold is assigned to calibrated scores. A threshold must be selected separately before using calibrated probabilities for classification.

## Output locations

All Phase 6 result tables, JSON summaries and figures are stored in `outputs/phase6/`. Detailed experiment narratives are in the individual `docs/Phase_6_Step_*` files. The consolidated non-technical overview is `docs/Phase_6_Non_Technical_Documentation.md`.

## Reproducibility and safeguards

- Validation is used for early stopping, threshold selection and model ranking.
- The final test period is never used to choose a Phase 6 candidate or threshold.
- Phase 7 does not access the final 15% test period.
- Calibration method selection is performed on a chronological validation holdout.
- The original CatBoost artifact is preserved.
- The former Phase 4 LightGBM backup is retained as a separate experimental artifact.
- Seven existing unit tests pass after Phase 6 implementation.
- Deployment and production readiness are not claimed.
