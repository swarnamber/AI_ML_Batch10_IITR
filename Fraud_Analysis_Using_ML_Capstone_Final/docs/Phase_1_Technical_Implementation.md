# Phase 1 – Technical Implementation: Business and Dataset Understanding

## Purpose

Phase 1 establishes the analytical scope and creates a reproducible structural profile of the supplied purchase-fraud CSV. It does not train a predictive model.

## Source data and loading

- Input: `data/raw/Purchase_Fraud_Data.csv`
- Loader: `src/data_loader.py`
- Expected fields: `user_id`, `signup_time`, `purchase_time`, `purchase_value`, `device_id`, `source`, `browser`, `sex`, `ip_address`, `class`, `category`, and `dob`.
- `load_purchase_data()` checks that the file exists and that the expected columns are present.
- `standardize_column_names()` returns a copy with lowercase, whitespace-free, underscore-separated column names. The raw CSV is not rewritten.

## Profiling implementation

Module: `src/phase1_dataset_profile.py`

| Function | Implementation | Output/use |
|---|---|---|
| `create_dataset_profile(data)` | Calculates data type, non-missing count, missing count, unique count and missing percentage for each column | Dataset profile table |
| `create_target_summary(data)` | Counts target classes and calculates their percentage of all records | Class distribution table |
| `create_business_summary(data)` | Calculates row/column counts, fraud and regular counts/rates, exact duplicate count and unique user count | Business summary |

The target interpretation follows the supplied project brief: `class = 1` is fraud and `class = 0` is regular.

## Dataset findings carried forward

- 151,112 records and 12 columns.
- 14,151 fraud records (9.36%) and 136,961 regular records (90.64%).
- 4,927 missing `sex` values and 4,924 missing `dob` values.
- No exact duplicate rows were detected.
- All 151,112 `user_id` values are unique.
- The actual CSV includes `sex`, which was not separately listed in the original project brief.

## Outputs

- `outputs/tables/phase1_dataset_profile.csv`
- `outputs/tables/phase1_target_distribution.csv`
- `outputs/reports/phase1_business_summary.txt`
- `outputs/figures/phase1_target_distribution.png`

## Reproduction

From the project root, use the configured Python environment and run `python main.py`. Phase 1 is executed at the beginning of the Phase 1–5 workflow. The Phase 1 functions can also be imported independently from `src.phase1_dataset_profile`.

## Scope and limitations

Phase 1 describes the supplied file; it does not establish that the patterns will generalise to another platform or time period. No external dataset was joined. Customer segmentation and supervised fraud detection are treated as separate analytical tasks in later phases.
