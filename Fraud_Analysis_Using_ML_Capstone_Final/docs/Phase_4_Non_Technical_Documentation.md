# Phase 4 – Model Selection and Development
## Non-Technical Project Documentation

### Purpose
Phase 4 develops two separate solutions: supervised fraud classification using `class`, and unsupervised customer clustering using target-free features.

### Classifiers tested
CatBoost, Histogram Gradient Boosting, LightGBM, Balanced Random Forest, Random Forest with balanced subsampling, XGBoost, EasyEnsemble and balanced Logistic Regression.

Validation PR-AUC / average precision is the primary model-selection metric because fraud is the minority class. F1 is secondary. Each threshold is selected on validation data; test results are descriptive and do not determine the winner.

### Validation comparison

The following values are from the latest Phase 4 validation comparison output. PR-AUC / average precision is the primary selection metric; the threshold metrics are secondary.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Catboost | 0.3567 | 0.2905 | 0.3202 | 0.7219 | 0.2778 |
| Lightgbm | 0.3267 | 0.3143 | 0.3204 | 0.7087 | 0.2715 |
| Hist Gradient Boosting Reference | 0.3500 | 0.2833 | 0.3132 | 0.7091 | 0.2700 |
| Balanced Random Forest | 0.2727 | 0.3500 | 0.3066 | 0.7190 | 0.2670 |
| Random Forest Balanced | 0.3009 | 0.3060 | 0.3034 | 0.7101 | 0.2638 |
| Xgboost | 0.2663 | 0.3595 | 0.3060 | 0.7102 | 0.2632 |
| Easy Ensemble | 0.2418 | 0.3952 | 0.3000 | 0.6767 | 0.2055 |
| Logistic Regression Balanced | 0.1906 | 0.2560 | 0.2185 | 0.6879 | 0.1265 |

### Held-out test comparison

Test results are descriptive only and are not used to select the winning model.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- |
| Catboost | 0.2285 | 0.1995 | 0.2130 | 0.6717 | 0.1255 |
| Lightgbm | 0.2018 | 0.2391 | 0.2189 | 0.6742 | 0.1157 |
| Hist Gradient Boosting Reference | 0.2127 | 0.1967 | 0.2044 | 0.6744 | 0.1178 |
| Balanced Random Forest | 0.1881 | 0.2623 | 0.2191 | 0.6657 | 0.1145 |
| Xgboost | 0.1788 | 0.2883 | 0.2207 | 0.6767 | 0.1131 |
| Random Forest Balanced | 0.2130 | 0.1967 | 0.2045 | 0.6670 | 0.1078 |
| Logistic Regression Balanced | 0.1499 | 0.3183 | 0.2038 | 0.6722 | 0.1025 |
| Easy Ensemble | 0.1709 | 0.3525 | 0.2302 | 0.6477 | 0.0811 |

**Decision:** CatBoost remains primary because it leads the latest Phase 4 validation PR-AUC. LightGBM remains a close backup. The later Phase 6 experiments and expanding-window temporal validation are the final model-selection context. Test metrics are descriptive and do not determine the winner.

### Clustering tested
BIRCH, MiniBatch K-Means, diagonal and full GMM, Agglomerative Ward/average/complete, Spectral clustering and DBSCAN epsilon sweep. The target was excluded. Methods were compared on a common deterministic sample of 2,500 rows.

| Algorithm | Silhouette | Davies–Bouldin | Native full-population prediction? |
|---|---:|---:|---|
| Agglomerative Complete | 0.6272 | 0.5401 | No |
| Agglomerative Average | 0.5960 | 0.6342 | No |
| **BIRCH** | **0.5298** | **0.7900** | **Yes** |
| Spectral nearest neighbours | 0.4083 | 1.1754 | No |
| Agglomerative Ward | 0.4179 | 1.1424 | No |
| GMM diagonal | 0.3906 | 1.2565 | Yes |
| GMM full | 0.3751 | 1.3364 | Yes |
| DBSCAN eps=3.0 | 0.3568 | 0.8390 | No |
| DBSCAN eps=2.0 | 0.2798 | 1.2222 | No |
| MiniBatch K-Means | 0.1450 | 2.5844 | Yes |

Agglomerative Complete scores highest on the sample but has no native `predict` method in this implementation. BIRCH is selected among full-population assignable methods; diagonal GMM is the backup.

### Full-population BIRCH profile

| Cluster | Records | Post-hoc fraud records | Observed fraud rate |
|---|---:|---:|---:|
| 0 | 147,589 | 11,297 | 7.65% |
| 1 | 3,523 | 2,854 | 81.01% |

Fraud labels are joined after clustering for descriptive profiling only. BIRCH is not a fraud classifier, and a cluster is not an automatic fraud rule.

### Deliverables
- `src/phase4_advanced_comparison.py`
- `outputs/tables/phase4_advanced_fraud_validation_comparison.csv`
- `outputs/tables/phase4_advanced_fraud_test_comparison.csv`
- `outputs/tables/phase4_advanced_clustering_comparison.csv`
- `outputs/tables/phase4_customer_cluster_profiles.csv`
- `models/selected_fraud_model.joblib`
- `models/selected_customer_segmentation_model.joblib`
