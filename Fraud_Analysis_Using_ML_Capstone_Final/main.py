"""Run the complete Phase 1–5 fraud analysis workflow from the project root."""

from pathlib import Path
import matplotlib.pyplot as plt

from src.data_loader import load_purchase_data, standardize_column_names
from src.phase1_dataset_profile import (
    create_dataset_profile, create_target_summary, create_business_summary
)
from src.phase2_eda import (
    add_analysis_features, fraud_rate_by_category, numeric_summary,
    missingness_by_target, device_ip_reuse, account_age_fraud_summary,
    numeric_target_correlations
)
from src.data_cleaning import clean_dataset, save_cleaned_dataset
from src.phase3_preprocessing import run_phase3
from src.phase4_advanced_comparison import run_advanced_phase4
from src.phase5_evaluation import run_phase5


ROOT = Path(__file__).resolve().parent
RAW_FILE = ROOT / "data" / "raw" / "Purchase_Fraud_Data.csv"
OUTPUT = ROOT / "outputs"
TABLES = OUTPUT / "tables"
FIGURES = OUTPUT / "figures"
REPORTS = OUTPUT / "reports"
PROCESSED = ROOT / "data" / "processed"


def save_bar_chart(data, category_column, value_column, title, y_label, file_name):
    """Save a simple bar chart using matplotlib."""
    plt.figure(figsize=(10, 5))
    plt.bar(data[category_column].astype(str), data[value_column])
    plt.title(title)
    plt.xlabel(category_column.replace("_", " ").title())
    plt.ylabel(y_label)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES / file_name, dpi=150)
    plt.close()


def main():
    for folder in [TABLES, FIGURES, REPORTS, PROCESSED]:
        folder.mkdir(parents=True, exist_ok=True)

    raw_data = load_purchase_data(RAW_FILE)
    data = standardize_column_names(raw_data)

    # Phase 1: business and dataset understanding
    profile = create_dataset_profile(data)
    target_summary = create_target_summary(data)
    business_summary = create_business_summary(data)

    profile.to_csv(TABLES / "phase1_dataset_profile.csv", index=False)
    target_summary.to_csv(TABLES / "phase1_target_distribution.csv", index=False)

    with open(REPORTS / "phase1_business_summary.txt", "w", encoding="utf-8") as file:
        for key, value in business_summary.items():
            file.write(f"{key}: {value}\n")

    # Phase 2: EDA
    analysis_data = add_analysis_features(data)

    numeric = numeric_summary(
        analysis_data, ["purchase_value", "account_age_hours", "customer_age"]
    )
    numeric.to_csv(TABLES / "phase2_numeric_summary.csv", index=False)

    for column in ["category", "source", "browser", "sex"]:
        fraud_rate_by_category(data, column).to_csv(
            TABLES / f"phase2_fraud_by_{column}.csv", index=False
        )

    missingness_by_target(data, "sex").to_csv(
        TABLES / "phase2_missing_sex_vs_fraud.csv", index=False
    )
    missingness_by_target(data, "dob").to_csv(
        TABLES / "phase2_missing_dob_vs_fraud.csv", index=False
    )
    device_ip_reuse(data).to_csv(
        TABLES / "phase2_device_ip_reuse.csv", index=False
    )
    account_age_fraud_summary(analysis_data).to_csv(
        TABLES / "phase2_account_age_fraud.csv", index=False
    )
    numeric_target_correlations(analysis_data).to_csv(
        TABLES / "phase2_numeric_correlations.csv", index=False
    )

    # Visualizations
    save_bar_chart(
        target_summary, "class_label", "records",
        "Transaction Class Distribution", "Number of records",
        "phase1_target_distribution.png"
    )

    for column in ["category", "source", "browser"]:
        summary = fraud_rate_by_category(data, column)
        save_bar_chart(
            summary, column, "fraud_rate_percent",
            f"Fraud Rate by {column.replace('_', ' ').title()}",
            "Fraud rate (%)", f"phase2_fraud_by_{column}.png"
        )

    age_summary = account_age_fraud_summary(analysis_data)
    save_bar_chart(
        age_summary, "account_age_band", "fraud_rate_percent",
        "Fraud Rate by Account Age", "Fraud rate (%)",
        "phase2_fraud_by_account_age.png"
    )

    # Cleaned analytical dataset
    cleaned_data = clean_dataset(data)
    save_cleaned_dataset(
        cleaned_data, PROCESSED / "purchase_fraud_cleaned_phase2.csv"
    )

    # Phase 3: leakage-aware feature engineering and preprocessing
    phase3_results = run_phase3(data, ROOT)

    # Save a visualization of the chronological fraud-rate shift.
    split_summary = phase3_results["split_summary"]
    save_bar_chart(
        split_summary, "dataset", "fraud_rate_percent",
        "Fraud Rate Across Chronological Splits", "Fraud rate (%)",
        "phase3_fraud_rate_by_split.png"
    )

    # Phase 4: supervised fraud model development and unsupervised segmentation
    phase4_results = run_advanced_phase4(ROOT)

    # Phase 5: evaluate the frozen Phase 4 model, interpret and audit its results
    phase5_results = run_phase5(ROOT)

    print("Phase 1, Phase 2, Phase 3, Phase 4 and Phase 5 analysis completed.")
    print("Chronological split summary:")
    print(phase3_results["split_summary"].to_string(index=False))
    print(f"Rows: {len(data):,}; Columns: {data.shape[1]}")
    print(f"Fraud rate: {business_summary['fraud_percentage']}%")
    print("Phase 4 selected fraud model:", phase4_results["fraud"]["selected_model"])
    print("Phase 4 selected customer clustering algorithm:", phase4_results["clustering"]["selected_model"])
    print("Phase 5 frozen-model test PR-AUC:", round(phase5_results["test_metrics"]["pr_auc_average_precision"], 4))
    print(f"Outputs saved under: {OUTPUT}")


if __name__ == "__main__":
    main()
