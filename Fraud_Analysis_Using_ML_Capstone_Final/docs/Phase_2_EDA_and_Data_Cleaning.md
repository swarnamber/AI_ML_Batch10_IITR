# Phase 2: Exploratory Data Analysis and Data Cleaning

## 1. Objective
Perform a structured data quality assessment and exploratory analysis to understand distributions, missingness, fraud rates and potential feature engineering opportunities.

## 2. Initial structure and data quality
The dataset contains 151,112 records and 12 columns. The `sex` column has 4,927 missing values and `dob` has 4,924 missing values. No exact duplicate rows were detected. All user IDs are unique.

## 3. Data types
Date/time fields are initially loaded as text and must be parsed. `purchase_value` and `class` are numeric. Device ID, source, browser, sex and category are categorical. The IP field is stored as float64 and is preserved pending validation of its encoding.

## 4. Target imbalance
There are 14,151 fraud records (9.36%) and 136,961 regular records (90.64%). Future model evaluation should include precision, recall, F1, confusion matrix, ROC-AUC and PR-AUC rather than relying on accuracy alone.

## 5. Missingness decisions
Missing sex is labeled `Unknown`. Missing DOB remains missing; no unsupported demographic imputation is applied. Missingness is examined against the target rather than assuming that missing records should be deleted.

## 6. EDA findings
- Electronics fraud rate: approximately 14.37%.
- Direct source fraud rate: approximately 10.54%.
- Chrome fraud rate: approximately 9.88%.
- Mean purchase value: approximately 50,521.47; median: 50,484.
- Mean account age: approximately 1,351.06 hours.
- Fraud rate for purchases within one hour of signup: approximately 99.35%.
- Fraud rate for purchases between one and 24 hours after signup: approximately 78.78%.

The account-age pattern is unusually strong and must be validated in later phases. It may reflect the dataset's construction or a data-generation pattern and must not be assumed to generalize to production.

## 7. Device and IP reuse
The dataset contains 137,956 unique device IDs and 143,512 unique IP values. Repeated device and IP values may support frequency-based features. Historical fraud-rate features must be calculated using only information available before each prediction to avoid target leakage.

## 8. Numerical analysis
The purchase value has mean 50,521.47, median 50,484, minimum 1,016 and maximum 100,092. No purchase-value outlier is removed based solely on an IQR rule. Customer age is derived from DOB and purchase timestamp where DOB is valid; records below 18 are flagged for review rather than automatically deleted.

## 9. Cleaning decisions
- Parse signup and purchase timestamps.
- Parse DOB using the observed day-month-year format.
- Retain rows with missing DOB.
- Replace missing sex with `Unknown`.
- Standardize `FireFox` to `Firefox`.
- Standardize category labels to lowercase underscore-separated values.
- Preserve IP values pending representation validation.
- Create account age, customer age, purchase hour and purchase weekday.
- Keep the original raw file unchanged.

## 10. Limitations
The CSV is a single snapshot with one unique user ID per row. It does not provide repeated transaction histories for the same user. Cross-dataset correlation is not possible with this one file. Pearson correlation with the numeric IP representation should not be interpreted as a meaningful network relationship.

## 11. Phase 2 conclusion
The EDA identifies potentially useful associations, especially account age, product category, acquisition source and repeated device/IP identifiers. The data is ready for a controlled preprocessing and feature-engineering phase, but IP encoding and the unusually strong account-age relationship require further validation.
