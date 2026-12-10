# Phase 4 – Technical Implementation

## Module
`src/phase4_advanced_comparison.py`, called through `run_advanced_phase4(project_root)`.

## Classification workflow
1. Load Phase 3 chronological train, validation and test matrices and labels.
2. Fit eight classifiers on training data.
3. Use validation predictions to select each classifier's F1-maximising threshold.
4. Rank models primarily by validation average precision (PR-AUC), with F1 secondary.
5. Save validation comparison and descriptive test comparison.
6. Save the selected bundle with model name, estimator and validation threshold.

The test set is not used to select a model or threshold. Primary model is CatBoost; LightGBM is the backup.

## Clustering workflow
The target-free segmentation matrix is converted to float32. A deterministic sample of 2,500 rows (`random_state=42`) is used to compare BIRCH, MiniBatch K-Means, diagonal/full GMM, agglomerative Ward/average/complete, spectral clustering and DBSCAN parameter settings.

Silhouette, Davies–Bouldin and Calinski–Harabasz scores are reported for assigned non-noise observations. DBSCAN coverage and noise counts are recorded. BIRCH is selected among methods with native `predict` support and assigns all 151,112 rows. The fraud target is not used for fit or assignment.

## Main outputs
- `outputs/tables/phase4_advanced_fraud_validation_comparison.csv`
- `outputs/tables/phase4_advanced_fraud_test_comparison.csv`
- `outputs/tables/phase4_advanced_clustering_comparison.csv`
- `outputs/tables/phase4_customer_cluster_profiles.csv`
- `outputs/reports/phase4_advanced_fraud_summary.json`
- `outputs/reports/phase4_advanced_clustering_summary.json`
- `data/processed/customer_segments_phase4.csv`
- `models/selected_fraud_model.joblib`
- `models/selected_customer_segmentation_model.joblib`

LightGBM and diagonal GMM backup artifacts are stored in `models/backup_fraud_classifier_lightgbm.joblib` and `models/backup_customer_clustering_gmm_diagonal.joblib`.

## Leakage and interpretation controls
- Chronological split is preserved.
- Validation is used for threshold selection.
- Test metrics are descriptive only.
- Fraud label is excluded from clustering.
- Internal cluster metrics describe geometric separation, not fraud-detection performance.
- Sample-only hierarchical and spectral algorithms are not selected for full-population assignment.
