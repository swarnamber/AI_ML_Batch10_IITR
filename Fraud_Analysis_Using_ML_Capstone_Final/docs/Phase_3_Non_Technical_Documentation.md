# Phase 3 – Data Preprocessing and Feature Engineering
## Non-Technical Project Documentation

### 1. Purpose of this phase
The purpose of Phase 3 is to prepare the purchase fraud data for the machine learning activities that follow. The work converts the cleaned source information into consistent, useful features and creates separate datasets for fraud detection and customer segmentation.

This phase does not train or evaluate a fraud prediction model. Model development and performance evaluation are reserved for later phases.

### 2. Two analytical datasets
The project has two related but different analytical objectives:

- **Fraud detection:** A supervised classification task. The target is `class`, where 0 means a regular transaction and 1 means a fraudulent transaction.
- **Customer segmentation:** An unsupervised task. The objective is to group customers based on similarities in their available purchase and transaction characteristics.

Separate feature preparation is used so that the fraud target is never included in customer segmentation inputs.

### 3. Feature engineering
The following features were prepared:

| Feature | Business meaning |
|---|---|
| `account_age_hours` | Time elapsed between account registration and purchase |
| `purchase_hour_sin` / `purchase_hour_cos` | Time of day represented in a circular form |
| `purchase_day_sin` / `purchase_day_cos` | Day of week represented in a circular form |
| `purchase_month_sin` / `purchase_month_cos` | Month represented in a circular form |
| `device_prior_transaction_count` | Number of records associated with the same device at strictly earlier purchase timestamps |
| `ip_prior_transaction_count` | Number of records associated with the same IP value at strictly earlier purchase timestamps |

Cyclical encoding is used because time values wrap around. For example, 23:00 and 00:00 are close in time even though their numeric hour values are far apart.

### 4. Historical device and IP usage
Device and IP reuse may provide useful context. However, a transaction must not use information from future transactions.

For each purchase, the project therefore counts only records with the same device or IP value and a strictly earlier purchase timestamp. Records with exactly the same timestamp are not counted as prior activity.

This makes the feature more consistent with what could have been known when a transaction was evaluated.

The raw device ID and IP value are not included directly in the initial model feature list. The IP value is stored as a floating-point number in the supplied file, and its original encoding has not been independently validated. It is therefore preserved for equality-based historical counting rather than converted into a dotted IP address.

### 5. Feature inclusion and exclusion
The initial fraud feature set includes purchase value, account age, historical device/IP counts, cyclical time features, source, browser and product category.

The following fields are excluded from the initial model inputs:

- Customer ID, because it is an identifier rather than a behavioral feature.
- Raw device ID and raw IP value, because direct identifiers are not used as model inputs.
- Sex and DOB-derived age, because demographic features require separate privacy and fairness justification.
- The target `class` as an input, because it is the outcome the model must predict.

The target is retained separately for supervised model training and evaluation.

### 6. Chronological dataset splitting
The dataset is sorted by purchase timestamp and divided into three sequential groups:

| Dataset | Share | Records | Fraud rate |
|---|---:|---:|---:|
| Training | 70% | 105,778 | 11.892% |
| Validation | 15% | 22,667 | 3.706% |
| Testing | 15% | 22,667 | 3.229% |

The training data contains earlier purchases. Validation and test data contain progressively later purchases.

The fraud rate changes considerably across these time periods. This indicates a change in the target distribution over time. It is an important limitation and must be considered when evaluating future models.

The split was not stratified because preserving the chronological order is the purpose of this validation design.

### 7. Encoding and scaling
Numerical variables are standardized using `StandardScaler`. Categorical variables are converted using one-hot encoding. Unknown categories are handled without causing transformation errors.

For fraud detection, the preprocessing transformer is fitted only on the training data. The same fitted transformer is then applied to validation and test data. This prevents information from later periods from influencing the preprocessing parameters.

The resulting fraud feature matrices contain 23 columns after encoding.

### 8. Customer segmentation preparation
A separate customer feature table and encoded matrix are created without the fraud target. The current source contains one unique user ID per row, so the segmentation describes each customer's observed record in this dataset. It does not represent a full repeat-purchase history or a long-term customer lifecycle.

The segmentation preprocessing transformer is fitted on the available unlabeled customer snapshot to prepare the dataset for exploratory clustering. The clustering algorithm and number of segments will be selected in a later phase.

### 9. Class imbalance
The fraud class represents a minority of the records. No oversampling or undersampling is performed in Phase 3. Any resampling strategy will be assessed during model development and applied only to training data, never to validation or test data.

### 10. Phase 3 outputs
The phase produces:
- A full engineered dataset.
- Chronological training, validation and test datasets.
- Separate feature and target files for each fraud split.
- Encoded fraud feature matrices.
- A saved preprocessing transformer for fraud detection.
- A customer segmentation feature table and encoded matrix.
- A feature register and split summary.

### 11. Limitations and points requiring attention
1. Fraud prevalence is materially different across the chronological splits.
2. The unusually high fraud rate for purchases soon after signup, identified in Phase 2, must be validated in later modelling.
3. The source IP value is numeric and fractional in the CSV. It is not converted into a dotted IP address.
4. Demographic attributes are excluded from initial model inputs pending privacy and fairness review.
5. The current file contains one row per unique customer ID; segmentation is based on this single observed record.
6. No machine learning model has been trained in this phase.

### 12. Phase 3 conclusion
Phase 3 converts the cleaned dataset into structured features suitable for subsequent fraud classification and customer segmentation. Time-related variables are represented in a way that preserves their cyclical nature, and device/IP usage counts are calculated using only strictly earlier transactions.

The fraud dataset is divided chronologically into training, validation and testing periods. Numerical scaling and categorical encoding are fitted on the training period and reused for later periods. A separate target-free customer feature matrix is also prepared for clustering.

The outputs of this phase establish a reproducible preprocessing foundation for model selection and development in Phase 4.
