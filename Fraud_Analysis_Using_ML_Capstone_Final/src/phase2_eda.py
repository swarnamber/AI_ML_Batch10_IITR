"""Phase 2: exploratory data analysis and summary tables."""

import pandas as pd


def add_analysis_features(data):
    """Create analysis-only time and age features without changing raw data."""
    result = data.copy()

    result["signup_time"] = pd.to_datetime(
        result["signup_time"], errors="coerce"
    )
    result["purchase_time"] = pd.to_datetime(
        result["purchase_time"], errors="coerce"
    )
    result["dob_parsed"] = pd.to_datetime(
        result["dob"], format="%d-%m-%Y", errors="coerce"
    )

    result["account_age_hours"] = (
        result["purchase_time"] - result["signup_time"]
    ).dt.total_seconds() / 3600

    result["customer_age"] = (
        (result["purchase_time"] - result["dob_parsed"]).dt.total_seconds()
        / (365.2425 * 24 * 60 * 60)
    )

    result["purchase_hour"] = result["purchase_time"].dt.hour
    result["purchase_day"] = result["purchase_time"].dt.day_name()

    return result


def fraud_rate_by_category(data, column):
    """Summarize transaction count, fraud count and fraud rate by category."""
    summary = (
        data.groupby(column, dropna=False)["class"]
        .agg(transaction_count="count", fraud_count="sum", fraud_rate="mean")
        .reset_index()
    )
    summary["fraud_rate_percent"] = (summary["fraud_rate"] * 100).round(2)
    return summary.sort_values("fraud_rate", ascending=False)


def numeric_summary(data, columns):
    """Generate descriptive statistics for selected numerical columns."""
    return data[columns].describe().T.reset_index(names="feature")


def missingness_by_target(data, column):
    """Compare fraud rates for missing and observed values in one column."""
    result = data.assign(
        missing_status=data[column].isna().map({
            True: "Missing",
            False: "Available"
        })
    )
    summary = (
        result.groupby("missing_status")["class"]
        .agg(records="count", fraud_records="sum", fraud_rate="mean")
        .reset_index()
    )
    summary["fraud_rate_percent"] = (summary["fraud_rate"] * 100).round(2)
    return summary


def device_ip_reuse(data):
    """Summarize repeated device and IP identifiers."""
    device_counts = data["device_id"].value_counts()
    ip_counts = data["ip_address"].value_counts()

    return pd.DataFrame([
        {
            "identifier": "device_id",
            "unique_values": int(data["device_id"].nunique()),
            "values_used_more_than_once": int((device_counts > 1).sum()),
            "records_with_reused_value": int(data["device_id"].isin(
                device_counts[device_counts > 1].index
            ).sum()),
            "maximum_records_per_value": int(device_counts.max()),
        },
        {
            "identifier": "ip_address",
            "unique_values": int(data["ip_address"].nunique()),
            "values_used_more_than_once": int((ip_counts > 1).sum()),
            "records_with_reused_value": int(data["ip_address"].isin(
                ip_counts[ip_counts > 1].index
            ).sum()),
            "maximum_records_per_value": int(ip_counts.max()),
        }
    ])


def account_age_fraud_summary(data):
    """Summarize fraud rates across elapsed-time bands."""
    bins = [-float("inf"), 1, 24, 24 * 7, 24 * 30, 24 * 60, 24 * 120]
    labels = ["Up to 1 hour", "1–24 hours", "1–7 days",
              "7–30 days", "30–60 days", "60–120 days"]

    working = data.copy()
    working["account_age_band"] = pd.cut(
        working["account_age_hours"],
        bins=bins,
        labels=labels,
        right=True,
        include_lowest=True
    )

    summary = (
        working.groupby("account_age_band", observed=False)["class"]
        .agg(records="count", fraud_records="sum", fraud_rate="mean")
        .reset_index()
    )
    summary["fraud_rate_percent"] = (summary["fraud_rate"] * 100).round(2)
    return summary


def numeric_target_correlations(data):
    """Calculate Pearson correlation of selected numeric features with class."""
    columns = [
        "account_age_hours", "customer_age",
        "purchase_value", "ip_address", "class"
    ]
    correlations = (
        data[columns].corr(numeric_only=True)["class"]
        .drop("class")
        .rename("pearson_correlation_with_class")
    )
    result = correlations.to_frame().reset_index()
    result = result.rename(columns={"index": "feature"})
    return result
