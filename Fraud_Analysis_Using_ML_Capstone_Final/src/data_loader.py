"""Functions for loading and validating the raw purchase fraud dataset."""

from pathlib import Path
import pandas as pd


EXPECTED_COLUMNS = [
    "user_id", "signup_time", "purchase_time", "purchase_value",
    "device_id", "source", "browser", "sex", "ip_address",
    "class", "category", "dob"
]


def load_purchase_data(file_path):
    """Load the CSV file and perform basic structural checks."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}. "
            "Place Purchase_Fraud_Data.csv inside data/raw/."
        )

    data = pd.read_csv(file_path)

    missing_columns = [column for column in EXPECTED_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Expected columns are missing: {missing_columns}")

    return data


def standardize_column_names(data):
    """Return a copy with lowercase, whitespace-free column names."""
    cleaned = data.copy()
    cleaned.columns = (
        cleaned.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    return cleaned
