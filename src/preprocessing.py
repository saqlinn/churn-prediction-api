from __future__ import annotations

import numpy as np
import pandas as pd


FEATURE_COLUMNS = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
)
NUMERIC_FEATURES = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_FEATURES = tuple(
    column for column in FEATURE_COLUMNS if column not in NUMERIC_FEATURES
)
NON_NEGATIVE_FEATURES = ("tenure", "MonthlyCharges", "TotalCharges")


def normalize_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    normalized = dataframe.copy()
    normalized.columns = [str(column).strip() for column in normalized.columns]
    if any(not column for column in normalized.columns):
        raise ValueError("The uploaded file contains an empty column name.")
    if normalized.columns.duplicated().any():
        raise ValueError("The uploaded file contains duplicate column names.")
    return normalized


def prepare_features(
    dataframe: pd.DataFrame,
    feature_columns: tuple[str, ...] | list[str] = FEATURE_COLUMNS,
    numeric_features: tuple[str, ...] | list[str] = NUMERIC_FEATURES,
    categorical_features: tuple[str, ...] | list[str] = CATEGORICAL_FEATURES,
) -> pd.DataFrame:
    missing_columns = [column for column in feature_columns if column not in dataframe.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}.")

    features = dataframe.loc[:, feature_columns].copy()
    for column in numeric_features:
        raw_values = features[column]
        text_values = raw_values.astype("string").str.strip()
        numeric_values = pd.to_numeric(text_values.mask(text_values.eq(""), np.nan), errors="coerce")
        non_empty = raw_values.notna() & raw_values.astype("string").str.strip().ne("")
        invalid = (non_empty & numeric_values.isna()) | (
            numeric_values.notna() & ~np.isfinite(numeric_values)
        )
        if invalid.any():
            raise ValueError(f"Column '{column}' contains invalid numeric values.")

        if column == "SeniorCitizen":
            outside_domain = numeric_values.notna() & ~numeric_values.isin((0, 1))
            if outside_domain.any():
                raise ValueError("Column 'SeniorCitizen' must contain only 0 or 1.")
        elif column in NON_NEGATIVE_FEATURES:
            if (numeric_values < 0).any():
                raise ValueError(f"Column '{column}' cannot contain negative values.")
        features[column] = numeric_values

    for column in categorical_features:
        values = features[column].astype("string").str.strip()
        values = values.mask(values.eq(""), np.nan)
        features[column] = values.where(values.notna(), np.nan).astype(object)

    return features
