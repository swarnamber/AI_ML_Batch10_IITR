"""Conservative cleaning and export functions for the Phase 2 dataset."""

from pathlib import Path
import pandas as pd


def clean_dataset(data):
    """
    Apply documented, conservative cleaning decisions.

    The raw dataset is not overwritten. Missing DOB remains missing.
    The IP value is preserved because its numeric representation needs
    domain validation before any conversion.
    """
    cleaned = data.copy()

    cleaned["signup_time"] = pd.to_datetime(
        cleaned["signup_time"], errors="coerce"
    )
    cleaned["purchase_time"] = pd.to_datetime(
        cleaned["purchase_time"], errors="coerce"
    )
    cleaned["dob"] = pd.to_datetime(
        cleaned["dob"], format="%d-%m-%Y", errors="coerce"
    )

    cleaned["sex"] = cleaned["sex"].fillna("Unknown")
    cleaned["browser"] = cleaned["browser"].replace({
        "FireFox": "Firefox"
    })
    cleaned["category"] = (
        cleaned["category"].astype("string").str.strip().str.lower()
        .str.replace(" ", "_", regex=False)
    )
    cleaned["source"] = (
        cleaned["source"].astype("string").str.strip()
    )

    cleaned["account_age_hours"] = (
        cleaned["purchase_time"] - cleaned["signup_time"]
    ).dt.total_seconds() / 3600

    cleaned["customer_age"] = (
        (cleaned["purchase_time"] - cleaned["dob"]).dt.total_seconds()
        / (365.2425 * 24 * 60 * 60)
    )

    cleaned["purchase_hour"] = cleaned["purchase_time"].dt.hour
    cleaned["purchase_day"] = cleaned["purchase_time"].dt.day_name()

    return cleaned


def save_cleaned_dataset(data, output_path):
    """Save cleaned analytical data as CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    return output_path
