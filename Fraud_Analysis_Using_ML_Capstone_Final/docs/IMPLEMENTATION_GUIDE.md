# Implementation Guide — Final Capstone

## Scope
Final release: Phases 1–6 research optimisation. Deployment, hosting, production payment integration and live monitoring are not included.

## Run the VS Code project
From the project root, activate the virtual environment, install `requirements.txt`, then run:

```bash
python main.py
```

## Run the notebook
Open `notebooks/Final_Fraud_Analysis_Capstone.ipynb` and execute cells from top to bottom using the same environment.

## Main modules
- `data_loader.py`: load source CSV and standardise column names.
- `phase1_dataset_profile.py`: dataset profile and target summary.
- `phase2_eda.py`: descriptive EDA, fraud-rate summaries, account-age analysis and entity reuse.
- `data_cleaning.py`: non-destructive cleaning.
- `phase3_preprocessing.py`: feature engineering, strictly prior device/IP counts, chronological splits and train-only preprocessing.
- `phase4_advanced_comparison.py`: eight fraud classifiers and expanded clustering comparison.
- `phase5_evaluation.py`: frozen evaluation, manual permutation importance, error analysis, subgroup diagnostics, drift and cluster profiling.

## Final models
- Fraud classification: CatBoost primary; LightGBM backup.
- Customer clustering: BIRCH primary; diagonal GMM backup.

See `Final_Capstone_Research_and_Model_Decision.md` for the complete research narrative and `models/MODEL_REGISTER.json` for current model artifact paths, thresholds, temporal validation and calibration status.

## Leakage controls
Chronological 70/15/15 split; preprocessor fitted on training only; device/IP history counts use strictly earlier timestamps; fraud target excluded from clustering; test set does not select models or thresholds.

## Limitations
Test fraud prevalence is much lower than training. Account age has severe temporal drift and model scores are poorly calibrated. Treat models as educational research prototypes.


## Phase 6 — Model performance improvement and optimisation

Run `python main.py` first if the Phase 3 splits and Phase 4/5 model artifacts do not exist. Then execute the following scripts from the project root, in order:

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

The scripts generate CSV tables, JSON summaries and figures under `outputs/phase6/`. Experimental model artifacts are stored under `models/experiments/phase6/`.

### Phase 6 final model decisions

- Fraud classification primary: CatBoost.
- Fraud classification backup: tuned LightGBM (`leaves15_lr02`).
- Experimental alternatives: tuned XGBoost (`depth6_slow`) and HistGradientBoosting (`leaves15_slow`).
- Experimental CatBoost probability calibration: Platt sigmoid calibrator. No classification threshold is assigned to calibrated scores.
- Clustering: BIRCH primary; diagonal GMM backup (unchanged).

The original CatBoost artifact is preserved. The former Phase 4 LightGBM backup is retained as `models/experiments/phase6/lightgbm_phase4_original_backup.joblib`. The official backup path now contains the tuned LightGBM candidate.

### Validation safeguards

- Thresholds and candidate selection use validation data only.
- Multi-window temporal validation uses three expanding chronological folds and fits preprocessing separately within each fold's training data.
- The final 15% test period is excluded from Phase 6 model selection and from the multi-window temporal validation.
- Probability calibration method selection uses a chronological split within validation; test is used only for final descriptive calibration evaluation.
- No deployment or production-readiness claim is made.
