"""Phase 1: business and dataset understanding profile."""

import pandas as pd


def create_dataset_profile(data):
    """Create a compact profile of dataset size, types, missingness and target."""
    profile = pd.DataFrame({
        "column": data.columns,
        "data_type": [str(data[column].dtype) for column in data.columns],
        "non_missing_count": [data[column].notna().sum() for column in data.columns],
        "missing_count": [data[column].isna().sum() for column in data.columns],
        "unique_values": [data[column].nunique(dropna=True) for column in data.columns],
    })
    profile["missing_percentage"] = (
        profile["missing_count"] / len(data) * 100
    ).round(2)
    return profile


def create_target_summary(data, target_column="class"):
    """Return count and percentage for each target class."""
    counts = data[target_column].value_counts(dropna=False).sort_index()
    summary = counts.rename_axis("class").reset_index(name="records")
    summary["percentage"] = (summary["records"] / len(data) * 100).round(2)
    summary["class_label"] = summary["class"].map({
        0: "Regular transaction",
        1: "Fraud transaction"
    }).fillna("Other / missing")
    return summary[["class", "class_label", "records", "percentage"]]


def create_business_summary(data):
    """Return high-level facts used to frame the business problem."""
    return {
        "records": int(len(data)),
        "columns": int(data.shape[1]),
        "fraud_records": int((data["class"] == 1).sum()),
        "regular_records": int((data["class"] == 0).sum()),
        "fraud_percentage": round(float((data["class"] == 1).mean() * 100), 2),
        "regular_percentage": round(float((data["class"] == 0).mean() * 100), 2),
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "unique_customer_ids": int(data["user_id"].nunique()),
    }
