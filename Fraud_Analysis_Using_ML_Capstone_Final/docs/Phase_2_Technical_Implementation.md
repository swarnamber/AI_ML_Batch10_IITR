# Phase 2 – Technical Implementation: EDA and Data Cleaning

## Purpose

Phase 2 performs descriptive analysis and conservative cleaning while retaining the original CSV unchanged. The analysis identifies candidate features and data-quality issues for later modelling; it does not train a model.

## Source modules

- `src/phase2_eda.py`: analysis-only date features and EDA summary functions.
- `src/data_cleaning.py`: non-destructive cleaning and cleaned CSV export.
- `main.py`: orchestrates Phase 1 and Phase 2 outputs before invoking Phases 3–5.

## EDA implementation

| Function | What it does |
|---|---|
| `add_analysis_features(data)` | Parses signup and purchase timestamps, parses DOB using `%d-%m-%Y`, calculates account age in hours and age at purchase, and derives purchase hour and weekday |
| `fraud_rate_by_category(data, column)` | Groups by a categorical field and calculates transaction count, fraud count and fraud rate |
| `numeric_summary(data, columns)` | Produces descriptive statistics for selected numeric variables |
| `missingness_by_target(data, column)` | Compares record counts and fraud rates for missing versus observed values |
| `device_ip_reuse(data)` | Summarises unique, reused and maximum-frequency device/IP identifiers |
| `account_age_fraud_summary(data)` | Groups transactions into account-age bands and calculates fraud rates |
| `numeric_target_correlations(data)` | Calculates Pearson correlations for selected numeric fields and the target |

The numeric correlation for the raw numeric IP representation is retained as a descriptive output only. It is not interpreted as a meaningful network or geographic relationship.

## Cleaning implementation

`clean_dataset(data)` returns a cleaned copy and applies these documented decisions:

- Parses `signup_time` and `purchase_time` as datetimes.
- Parses `dob` using the observed day-month-year format; invalid or missing DOB values remain missing.
- Replaces missing `sex` with `Unknown`.
- Normalises `FireFox` to `Firefox`.
- Trims `source` values.
- Converts category labels to lowercase and replaces spaces with underscores.
- Calculates `account_age_hours`, `customer_age`, `purchase_hour` and `purchase_day`.
- Preserves the original IP value; it is not converted to dotted-decimal notation because the supplied numeric representation has not been independently validated.
- Does not delete records based solely on an IQR outlier rule.

`save_cleaned_dataset()` writes the cleaned copy to the requested output path and creates parent directories when required.

## Main findings

- Electronics has the highest observed category fraud rate (approximately 14.37%).
- Direct source has an observed fraud rate of approximately 10.54%.
- Chrome has an observed fraud rate of approximately 9.88%; browser differences are relatively small.
- Purchase value distributions are similar for fraud and regular transactions.
- Purchases within one hour of signup have an observed fraud rate of approximately 99.35%; this unusual relationship is flagged for later temporal validation.
- Device and IP identifiers are reused, making historical frequency features candidates for Phase 3. Any historical feature must use only information available before the transaction.

## Outputs

Phase 2 tables are saved under `outputs/tables/`, including:

- `phase2_numeric_summary.csv`
- `phase2_fraud_by_category.csv`
- `phase2_fraud_by_source.csv`
- `phase2_fraud_by_browser.csv`
- `phase2_fraud_by_sex.csv`
- `phase2_missing_sex_vs_fraud.csv`
- `phase2_missing_dob_vs_fraud.csv`
- `phase2_device_ip_reuse.csv`
- `phase2_account_age_fraud.csv`
- `phase2_numeric_correlations.csv`

Visual summaries are saved under `outputs/figures/`. The cleaned analytical dataset is `data/processed/purchase_fraud_cleaned_phase2.csv`.

## Reproduction

Run `python main.py` from the project root. This invokes Phase 2 after loading and profiling the raw CSV. The analysis functions can also be imported from `src.phase2_eda` and cleaning functions from `src.data_cleaning`.

## Limitations

- This is one supplied CSV, so cross-dataset correlation and external IP enrichment are not performed.
- Every `user_id` is unique in this file; repeated customer lifecycle behaviour cannot be inferred.
- Shared devices or IPs are not, by themselves, proof of fraud.
- The strong account-age relationship may reflect the dataset's construction or sampling and is not assumed to generalise.
- Age derived from DOB is retained for descriptive analysis only; demographic features are excluded from the fraud model pending privacy and fairness justification.
