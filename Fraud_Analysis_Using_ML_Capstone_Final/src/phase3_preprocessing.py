"""Phase 3: leakage-aware feature engineering and preprocessing."""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET_COLUMN = "class"

NUMERIC_FEATURES = [
    "purchase_value",
    "account_age_hours",
    "device_prior_transaction_count",
    "ip_prior_transaction_count",
    "purchase_hour_sin",
    "purchase_hour_cos",
    "purchase_day_sin",
    "purchase_day_cos",
    "purchase_month_sin",
    "purchase_month_cos",
]

CATEGORICAL_FEATURES = ["source", "browser", "category"]

MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _assert_finite_matrix(matrix, split_name):
    """Raise a clear error if a transformed feature matrix contains NaN/Inf."""
    values = np.asarray(matrix, dtype=np.float64)
    finite = np.isfinite(values)
    if not finite.all():
        nan_count = int(np.isnan(values).sum())
        inf_count = int(np.isinf(values).sum())
        raise ValueError(
            f"Non-finite values found in the {split_name} feature matrix "
            f"(NaN={nan_count}, Inf={inf_count}). Check source features "
            "and preprocessing before model fitting."
        )


def prepare_base_data(data):
    """Parse source date columns and create non-target-derived time features."""
    result = data.copy()

    result["signup_time"] = pd.to_datetime(
        result["signup_time"], errors="coerce"
    )
    result["purchase_time"] = pd.to_datetime(
        result["purchase_time"], errors="coerce"
    )
    result["dob"] = pd.to_datetime(
        result["dob"], format="%d-%m-%Y", errors="coerce"
    )

    if result[["signup_time", "purchase_time"]].isna().any().any():
        raise ValueError("Signup or purchase timestamps could not be parsed.")

    if (result["purchase_time"] < result["signup_time"]).any():
        raise ValueError("Found purchases earlier than signup timestamps.")

    result["account_age_hours"] = (
        result["purchase_time"] - result["signup_time"]
    ).dt.total_seconds() / 3600

    result["purchase_hour"] = result["purchase_time"].dt.hour
    result["purchase_day_number"] = result["purchase_time"].dt.dayofweek
    result["purchase_month_number"] = result["purchase_time"].dt.month

    # Cyclical encoding preserves the circular nature of clock/calendar values.
    result["purchase_hour_sin"] = np.sin(
        2 * np.pi * result["purchase_hour"] / 24
    )
    result["purchase_hour_cos"] = np.cos(
        2 * np.pi * result["purchase_hour"] / 24
    )
    result["purchase_day_sin"] = np.sin(
        2 * np.pi * result["purchase_day_number"] / 7
    )
    result["purchase_day_cos"] = np.cos(
        2 * np.pi * result["purchase_day_number"] / 7
    )
    result["purchase_month_sin"] = np.sin(
        2 * np.pi * (result["purchase_month_number"] - 1) / 12
    )
    result["purchase_month_cos"] = np.cos(
        2 * np.pi * (result["purchase_month_number"] - 1) / 12
    )

    # Normalize text values without changing the raw input file.
    for column in ["source", "browser", "category"]:
        result[column] = result[column].astype("string").str.strip()

    result["browser"] = result["browser"].replace({"FireFox": "Firefox"})
    result["category"] = (
        result["category"].str.lower().str.replace(" ", "_", regex=False)
    )

    # Unknown is explicit for any missing model categorical value.
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].fillna("Unknown").astype(str)

    return result


def _strictly_prior_count(data, identifier_column, output_column):
    """
    Count records for the same identifier at strictly earlier timestamps.

    All rows sharing an identical timestamp receive the same prior count.
    This avoids treating another transaction at the same timestamp as prior.
    """
    working = data[[identifier_column, "purchase_time"]].copy()
    working["_row_order"] = np.arange(len(working))

    timestamp_counts = (
        working.groupby(
            [identifier_column, "purchase_time"],
            dropna=False,
            sort=False
        )
        .size()
        .rename("_records_at_timestamp")
        .reset_index()
        .sort_values("purchase_time", kind="mergesort")
    )

    timestamp_counts[output_column] = (
        timestamp_counts.groupby(identifier_column, dropna=False)[
            "_records_at_timestamp"
        ].cumsum()
        - timestamp_counts["_records_at_timestamp"]
    )

    mapped = working.merge(
        timestamp_counts[[identifier_column, "purchase_time", output_column]],
        on=[identifier_column, "purchase_time"],
        how="left",
        sort=False,
        validate="many_to_one"
    ).sort_values("_row_order")

    return mapped[output_column].fillna(0).astype("int64").to_numpy()


def add_historical_entity_features(data):
    """Add device/IP usage counts using only strictly earlier timestamps."""
    result = data.copy()

    result["device_prior_transaction_count"] = _strictly_prior_count(
        result, "device_id", "device_prior_transaction_count"
    )
    result["ip_prior_transaction_count"] = _strictly_prior_count(
        result, "ip_address", "ip_prior_transaction_count"
    )

    return result


def create_chronological_splits(data, train_fraction=0.70, validation_fraction=0.15):
    """Split rows chronologically by purchase time into train/validation/test."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than 1.")

    ordered = data.sort_values(
        "purchase_time", kind="mergesort"
    ).reset_index(drop=True)

    row_count = len(ordered)
    train_end = int(row_count * train_fraction)
    validation_end = int(row_count * (train_fraction + validation_fraction))

    train = ordered.iloc[:train_end].copy()
    validation = ordered.iloc[train_end:validation_end].copy()
    test = ordered.iloc[validation_end:].copy()

    if not (
        train["purchase_time"].max() <= validation["purchase_time"].min()
        and validation["purchase_time"].max() <= test["purchase_time"].min()
    ):
        raise ValueError("Chronological ordering failed.")

    return train, validation, test


def create_fraud_preprocessor():
    """Build preprocessing transformer; fit it only on training data."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, NUMERIC_FEATURES),
            ("categorical", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False
    )


def transform_fraud_splits(train, validation, test, output_dir):
    """Fit on train, transform validation/test, and save matrices and artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = create_fraud_preprocessor()

    X_train = train[MODEL_FEATURES].copy()
    X_validation = validation[MODEL_FEATURES].copy()
    X_test = test[MODEL_FEATURES].copy()

    y_train = train[TARGET_COLUMN].astype("int64")
    y_validation = validation[TARGET_COLUMN].astype("int64")
    y_test = test[TARGET_COLUMN].astype("int64")

    train_matrix = preprocessor.fit_transform(X_train)
    validation_matrix = preprocessor.transform(X_validation)
    test_matrix = preprocessor.transform(X_test)

    # Fail early with a useful diagnostic instead of allowing NaN/Inf values
    # to reach estimators and trigger opaque numerical warnings or failures.
    _assert_finite_matrix(train_matrix, "training")
    _assert_finite_matrix(validation_matrix, "validation")
    _assert_finite_matrix(test_matrix, "test")

    feature_names = preprocessor.get_feature_names_out()

    matrices = {
        "X_train": pd.DataFrame(train_matrix, columns=feature_names, index=train.index),
        "X_validation": pd.DataFrame(validation_matrix, columns=feature_names, index=validation.index),
        "X_test": pd.DataFrame(test_matrix, columns=feature_names, index=test.index),
    }
    targets = {
        "y_train": y_train,
        "y_validation": y_validation,
        "y_test": y_test,
    }

    for name, matrix in matrices.items():
        matrix.to_csv(output_dir / f"{name}.csv", index=False)

    for name, target in targets.items():
        target.to_frame(name=TARGET_COLUMN).to_csv(
            output_dir / f"{name}.csv", index=False
        )

    joblib.dump(preprocessor, output_dir / "fraud_preprocessor.joblib")

    return matrices, targets, preprocessor


def create_segmentation_features(engineered_data, output_dir):
    """
    Create an unsupervised customer feature matrix.

    The target, direct identifiers and demographic fields are excluded.
    This one-record-per-user dataset represents the observed customer snapshot.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = engineered_data[MODEL_FEATURES].copy()

    segmentation_preprocessor = create_fraud_preprocessor()
    matrix = segmentation_preprocessor.fit_transform(features)
    feature_names = segmentation_preprocessor.get_feature_names_out()

    segmentation_matrix = pd.DataFrame(matrix, columns=feature_names)
    segmentation_matrix.to_csv(
        output_dir / "customer_segmentation_matrix.csv", index=False
    )
    joblib.dump(
        segmentation_preprocessor,
        output_dir / "segmentation_preprocessor.joblib"
    )

    # Keep a readable unscaled feature table for cluster profiling later.
    readable = engineered_data[
        ["user_id", "purchase_time"] + MODEL_FEATURES
    ].copy()
    readable.to_csv(
        output_dir / "customer_segmentation_features.csv", index=False
    )

    return readable, segmentation_matrix, segmentation_preprocessor


def summarize_split(name, split):
    """Return a compact split summary for documentation and QA."""
    return {
        "dataset": name,
        "records": int(len(split)),
        "fraud_records": int(split[TARGET_COLUMN].sum()),
        "fraud_rate_percent": round(float(split[TARGET_COLUMN].mean() * 100), 3),
        "start_purchase_time": str(split["purchase_time"].min()),
        "end_purchase_time": str(split["purchase_time"].max()),
    }


def run_phase3(data, project_root):
    """Run the complete Phase 3 feature engineering and preprocessing workflow."""
    project_root = Path(project_root)
    processed_dir = project_root / "data" / "processed"
    tables_dir = project_root / "outputs" / "tables"
    reports_dir = project_root / "outputs" / "reports"

    for folder in [processed_dir, tables_dir, reports_dir]:
        folder.mkdir(parents=True, exist_ok=True)

    engineered = prepare_base_data(data)
    engineered = add_historical_entity_features(engineered)

    # Save a full engineered table for traceability and later analysis.
    engineered.to_csv(
        processed_dir / "purchase_fraud_phase3_engineered.csv", index=False
    )

    train, validation, test = create_chronological_splits(engineered)

    split_summary = pd.DataFrame([
        summarize_split("train", train),
        summarize_split("validation", validation),
        summarize_split("test", test),
    ])
    split_summary.to_csv(
        tables_dir / "phase3_chronological_split_summary.csv", index=False
    )

    split_dir = processed_dir / "fraud_splits"
    split_dir.mkdir(parents=True, exist_ok=True)

    for name, split in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        split.to_csv(split_dir / f"{name}_engineered.csv", index=False)

    matrices, targets, fraud_preprocessor = transform_fraud_splits(
        train, validation, test, split_dir
    )

    readable_segmentation, segmentation_matrix, segmentation_preprocessor = (
        create_segmentation_features(engineered, processed_dir)
    )

    feature_register = pd.DataFrame({
        "feature": MODEL_FEATURES,
        "feature_group": [
            "numeric" if feature in NUMERIC_FEATURES else "categorical"
            for feature in MODEL_FEATURES
        ],
        "included_in_initial_model": True,
        "reason": [
            "Transaction amount" if feature == "purchase_value" else
            "Elapsed time between signup and purchase" if feature == "account_age_hours" else
            "Number of same-device records at strictly earlier timestamps" if feature == "device_prior_transaction_count" else
            "Number of same-IP records at strictly earlier timestamps" if feature == "ip_prior_transaction_count" else
            "Cyclical purchase-time representation" if feature.startswith("purchase_") and feature.endswith(("_sin", "_cos")) else
            "Categorical transaction attribute encoded with one-hot encoding"
            for feature in MODEL_FEATURES
        ]
    })
    feature_register.to_csv(
        tables_dir / "phase3_feature_register.csv", index=False
    )

    # Record preprocessing output dimensions and target distribution.
    matrix_summary = pd.DataFrame([
        {
            "dataset": name,
            "records": int(matrix.shape[0]),
            "features_after_encoding": int(matrix.shape[1]),
        }
        for name, matrix in matrices.items()
    ])
    matrix_summary.to_csv(
        tables_dir / "phase3_transformed_matrix_summary.csv", index=False
    )

    metadata = {
        "phase": 3,
        "target": TARGET_COLUMN,
        "model_features": MODEL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "split_method": "chronological 70% / 15% / 15%",
        "preprocessor_fit_scope": "training data only for fraud classification",
        "segmentation_preprocessor_fit_scope": "full unlabeled customer snapshot for exploratory clustering preparation",
        "excluded_fields": [
            "user_id", "device_id", "ip_address", "sex", "dob", "class as input"
        ],
        "historical_count_rule": "strictly earlier purchase timestamps; equal timestamps are not prior",
    }
    with open(reports_dir / "phase3_preprocessing_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    return {
        "engineered": engineered,
        "train": train,
        "validation": validation,
        "test": test,
        "split_summary": split_summary,
        "matrices": matrices,
        "targets": targets,
        "segmentation_features": readable_segmentation,
        "segmentation_matrix": segmentation_matrix,
        "feature_register": feature_register,
    }
