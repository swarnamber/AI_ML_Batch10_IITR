# Phase 3 Technical Implementation Notes

## New module
`src/phase3_preprocessing.py`

## Main functions
- `prepare_base_data(data)`: parses dates, derives account age and cyclical calendar features, normalizes categorical labels.
- `_strictly_prior_count(...)`: counts same-identifier records at strictly earlier timestamps; ties are excluded.
- `add_historical_entity_features(data)`: adds prior device and IP usage counts.
- `create_chronological_splits(...)`: creates 70/15/15 chronological splits.
- `create_fraud_preprocessor()`: creates StandardScaler and OneHotEncoder transformations.
- `transform_fraud_splits(...)`: fits preprocessing on training data only and transforms validation/test.
- `create_segmentation_features(...)`: creates target-free customer segmentation inputs.
- `run_phase3(...)`: executes the complete phase and saves outputs.

## Run
From the project root:
```bash
python main.py
```

`main.py` now runs Phases 1, 2 and 3 sequentially.

## Phase 3 output paths
- `data/processed/purchase_fraud_phase3_engineered.csv`
- `data/processed/fraud_splits/train_engineered.csv`
- `data/processed/fraud_splits/validation_engineered.csv`
- `data/processed/fraud_splits/test_engineered.csv`
- `data/processed/fraud_splits/X_train.csv`
- `data/processed/fraud_splits/X_validation.csv`
- `data/processed/fraud_splits/X_test.csv`
- `data/processed/fraud_splits/y_train.csv`
- `data/processed/fraud_splits/y_validation.csv`
- `data/processed/fraud_splits/y_test.csv`
- `data/processed/fraud_splits/fraud_preprocessor.joblib`
- `data/processed/customer_segmentation_features.csv`
- `data/processed/customer_segmentation_matrix.csv`
- `data/processed/segmentation_preprocessor.joblib`
- `outputs/tables/phase3_chronological_split_summary.csv`
- `outputs/tables/phase3_feature_register.csv`
- `outputs/tables/phase3_transformed_matrix_summary.csv`
- `outputs/reports/phase3_preprocessing_metadata.json`

## Reproducibility and leakage controls
- The raw CSV is not modified.
- The fraud preprocessor is fitted on training data only.
- Validation and test are transformed using the fitted training preprocessor.
- Historical device/IP counts use only strictly earlier timestamps.
- Same-timestamp records do not count as prior activity.
- The target is not included in the segmentation matrix.
- No oversampling is performed in Phase 3.

## Dependency additions
`scikit-learn` and `joblib` have been added to `requirements.txt`.
