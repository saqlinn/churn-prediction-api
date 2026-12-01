from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing import FEATURE_COLUMNS as TELCO_FEATURES


TARGET_ALIASES = (
    "churn",
    "customer churn",
    "churned",
    "attrition",
    "customer attrition",
    "is churned",
    "will churn",
)

IDENTIFIER_ALIASES = (
    "customerid",
    "customer id",
    "customer number",
    "client id",
    "client number",
    "subscriber id",
    "account id",
    "account number",
    "member id",
    "user id",
    "user identifier",
    "subscription id",
    "record id",
)

TELCO_NUMERIC_FEATURES = ("SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges")
CUSTOMER_CHURN_FEATURES = (
    "Age",
    "Gender",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Subscription Type",
    "Contract Length",
    "Total Spend",
    "Last Interaction",
)
CUSTOMER_CHURN_NUMERIC_FEATURES = (
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
    "Last Interaction",
)


@dataclass(frozen=True)
class SchemaDefinition:
    schema_id: str
    display_name: str
    feature_columns: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    feature_aliases: dict[str, tuple[str, ...]]


TELCO_SCHEMA = SchemaDefinition(
    schema_id="telco_churn",
    display_name="Telco Customer Churn",
    feature_columns=tuple(TELCO_FEATURES),
    numeric_features=TELCO_NUMERIC_FEATURES,
    categorical_features=tuple(
        feature for feature in TELCO_FEATURES if feature not in TELCO_NUMERIC_FEATURES
    ),
    feature_aliases={
        "gender": ("gender", "customer gender", "sex"),
        "SeniorCitizen": ("seniorcitizen", "senior citizen", "is senior citizen"),
        "Partner": ("partner", "has partner", "customer partner"),
        "Dependents": ("dependents", "has dependents", "dependent status"),
        "tenure": ("tenure", "customer tenure", "months active", "tenure months"),
        "PhoneService": ("phoneservice", "phone service", "has phone service"),
        "MultipleLines": ("multiplelines", "multiple lines", "multiple phone lines"),
        "InternetService": ("internetservice", "internet service", "internet provider"),
        "OnlineSecurity": ("onlinesecurity", "online security", "online security service"),
        "OnlineBackup": ("onlinebackup", "online backup", "online backup service"),
        "DeviceProtection": ("deviceprotection", "device protection", "device protection service"),
        "TechSupport": ("techsupport", "tech support", "technical support"),
        "StreamingTV": ("streamingtv", "streaming tv", "tv streaming"),
        "StreamingMovies": ("streamingmovies", "streaming movies", "movie streaming"),
        "Contract": ("contract", "contract type", "service contract"),
        "PaperlessBilling": ("paperlessbilling", "paperless billing", "paperless billing enabled"),
        "PaymentMethod": ("paymentmethod", "payment method", "billing payment method"),
        "MonthlyCharges": ("monthlycharges", "monthly charges", "monthly charge"),
        "TotalCharges": ("totalcharges", "total charges", "total charge"),
    },
)

CUSTOMER_CHURN_SCHEMA = SchemaDefinition(
    schema_id="customer_churn",
    display_name="Customer Churn",
    feature_columns=CUSTOMER_CHURN_FEATURES,
    numeric_features=CUSTOMER_CHURN_NUMERIC_FEATURES,
    categorical_features=tuple(
        feature
        for feature in CUSTOMER_CHURN_FEATURES
        if feature not in CUSTOMER_CHURN_NUMERIC_FEATURES
    ),
    feature_aliases={
        "Age": ("age", "customer age", "age in years"),
        "Gender": ("gender", "customer gender", "sex"),
        "Tenure": ("tenure", "customer tenure", "months active", "tenure months"),
        "Usage Frequency": (
            "usage frequency",
            "usage freq",
            "customer usage frequency",
            "usage frequency per month",
        ),
        "Support Calls": (
            "support calls",
            "number of support calls",
            "customer support calls",
            "support call count",
        ),
        "Payment Delay": (
            "payment delay",
            "payment delay days",
            "days payment late",
            "late payment days",
        ),
        "Subscription Type": (
            "subscription type",
            "subscription plan",
            "plan type",
            "membership type",
        ),
        "Contract Length": (
            "contract length",
            "contract duration",
            "contract term",
            "contract type",
        ),
        "Total Spend": (
            "total spend",
            "total spending",
            "lifetime spend",
            "customer lifetime spend",
        ),
        "Last Interaction": (
            "last interaction",
            "days since last interaction",
            "last contact",
            "last interaction days",
        ),
    },
)

KNOWN_SCHEMAS = {
    TELCO_SCHEMA.schema_id: TELCO_SCHEMA,
    CUSTOMER_CHURN_SCHEMA.schema_id: CUSTOMER_CHURN_SCHEMA,
}


def normalize_name(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def find_alias_columns(columns: list[str] | tuple[str, ...], aliases: tuple[str, ...]) -> list[str]:
    normalized_aliases = {normalize_name(alias) for alias in aliases}
    return [column for column in columns if normalize_name(column) in normalized_aliases]


def find_target_columns(columns: list[str] | tuple[str, ...]) -> list[str]:
    return find_alias_columns(columns, TARGET_ALIASES)


def find_identifier_columns(columns: list[str] | tuple[str, ...]) -> list[str]:
    aliases = set(find_alias_columns(columns, IDENTIFIER_ALIASES))
    identifier_prefixes = (
        "customer",
        "client",
        "subscriber",
        "account",
        "member",
        "user",
        "subscription",
        "record",
        "employee",
        "household",
        "contract",
        "order",
        "device",
        "transaction",
        "ticket",
        "policy",
        "case",
        "visitor",
    )
    for column in columns:
        normalized = normalize_name(column)
        if (
            normalized in {"id", "uuid"}
            or normalized.endswith(("identifier", "uuid"))
            or (
                normalized.endswith("id")
                and normalized[:-2].startswith(identifier_prefixes)
            )
        ):
            aliases.add(column)
    return [column for column in columns if column in aliases]


def build_custom_schema(
    schema_id: str,
    display_name: str,
    feature_columns: tuple[str, ...] | list[str],
    numeric_features: tuple[str, ...] | list[str],
) -> SchemaDefinition:
    columns = tuple(feature_columns)
    numeric = tuple(column for column in columns if column in set(numeric_features))
    categorical = tuple(column for column in columns if column not in numeric)
    return SchemaDefinition(
        schema_id=schema_id,
        display_name=display_name,
        feature_columns=columns,
        numeric_features=numeric,
        categorical_features=categorical,
        feature_aliases={column: (column,) for column in columns},
    )


def _column_type_error(series: pd.Series, canonical_name: str, numeric: bool) -> str | None:
    non_missing = series.dropna()
    if non_missing.empty:
        return f"Column '{canonical_name}' contains no usable values."
    if numeric:
        text = non_missing.astype("string").str.strip()
        converted = pd.to_numeric(text.mask(text.eq(""), np.nan), errors="coerce")
        invalid = (text.ne("") & converted.isna()) | (
            converted.notna() & ~np.isfinite(converted)
        )
        if invalid.any():
            return f"Column '{canonical_name}' must contain numeric values."
    return None


def map_columns(
    dataframe: pd.DataFrame,
    schema: SchemaDefinition,
    explicit_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    explicit_mapping = explicit_mapping or {}
    mapping: dict[str, str] = {}
    ambiguous: dict[str, list[str]] = {}
    type_errors: list[str] = []
    used_columns: dict[str, str] = {}

    unknown_mapping_keys = sorted(set(explicit_mapping) - set(schema.feature_columns))
    if unknown_mapping_keys:
        type_errors.append(
            "Explicit mapping contains unsupported feature names: "
            + ", ".join(unknown_mapping_keys)
            + "."
        )

    for feature in schema.feature_columns:
        if feature in explicit_mapping:
            candidates = [explicit_mapping[feature]]
            if candidates[0] not in dataframe.columns:
                type_errors.append(
                    f"Explicit mapping for '{feature}' refers to missing column '{candidates[0]}'."
                )
                continue
        else:
            aliases = schema.feature_aliases.get(feature, (feature,))
            candidates = find_alias_columns(list(dataframe.columns), aliases)

        if len(candidates) > 1:
            ambiguous[feature] = candidates
            continue
        if not candidates:
            continue

        source_column = candidates[0]
        if source_column in used_columns:
            ambiguous.setdefault(feature, []).append(source_column)
            ambiguous.setdefault(used_columns[source_column], []).append(source_column)
            continue

        type_error = _column_type_error(
            dataframe[source_column],
            feature,
            numeric=feature in schema.numeric_features,
        )
        if type_error:
            type_errors.append(type_error)
            continue

        mapping[feature] = source_column
        used_columns[source_column] = feature

    missing_features = [feature for feature in schema.feature_columns if feature not in mapping]
    matched_ratio = len(mapping) / len(schema.feature_columns)
    confidence = matched_ratio
    if not missing_features and not ambiguous and not type_errors:
        confidence = 1.0
    return {
        "schema_id": schema.schema_id,
        "mapping": mapping,
        "missing_features": missing_features,
        "ambiguous_features": ambiguous,
        "type_errors": type_errors,
        "confidence": confidence,
    }


def prepare_mapped_features(
    dataframe: pd.DataFrame,
    schema: SchemaDefinition,
    mapping: dict[str, str],
) -> pd.DataFrame:
    result = pd.DataFrame(index=dataframe.index)
    for feature in schema.feature_columns:
        result[feature] = dataframe[mapping[feature]]
    for feature in schema.numeric_features:
        values = result[feature]
        text = values.astype("string").str.strip()
        numeric = pd.to_numeric(text.mask(text.eq(""), np.nan), errors="coerce")
        invalid = values.notna() & text.ne("") & numeric.isna()
        if invalid.any() or (numeric.notna() & ~np.isfinite(numeric)).any():
            raise ValueError(f"Mapped feature '{feature}' contains invalid numeric values.")
        if feature in {"SeniorCitizen"} and (numeric.notna() & ~numeric.isin((0, 1))).any():
            raise ValueError("Mapped feature 'SeniorCitizen' must contain only 0 or 1.")
        if feature in {
            "Age",
            "tenure",
            "Tenure",
            "Usage Frequency",
            "Support Calls",
            "Payment Delay",
            "MonthlyCharges",
            "TotalCharges",
            "Total Spend",
            "Last Interaction",
        } and (numeric < 0).any():
            raise ValueError(f"Mapped feature '{feature}' cannot contain negative values.")
        result[feature] = numeric
    for feature in schema.categorical_features:
        values = result[feature].astype("string").str.strip()
        result[feature] = values.mask(values.eq(""), np.nan).where(values.notna(), np.nan).astype(object)
    return result.loc[:, schema.feature_columns]


def target_values_to_binary(target: pd.Series) -> tuple[pd.Series, list[str]]:
    aliases = {
        "yes": 1,
        "no": 0,
        "true": 1,
        "false": 0,
        "churned": 1,
        "retained": 0,
        "left": 1,
        "stayed": 0,
        "cancelled": 1,
        "canceled": 1,
        "active": 0,
        "inactive": 1,
    }
    mapped = []
    invalid_values: set[str] = set()
    for value in target:
        if pd.isna(value):
            mapped.append(np.nan)
            continue
        if isinstance(value, (bool, np.bool_)):
            mapped.append(int(value))
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            normalized = str(value).strip().casefold()
            binary_value = aliases.get(normalized)
            if binary_value is None:
                invalid_values.add(str(value))
                mapped.append(np.nan)
            else:
                mapped.append(binary_value)
            continue
        if numeric in (0, 1):
            mapped.append(int(numeric))
        else:
            invalid_values.add(str(value))
            mapped.append(np.nan)
    return pd.Series(mapped, index=target.index, dtype="float64"), sorted(invalid_values)


def detect_schema_mappings(
    dataframe: pd.DataFrame,
    explicit_mapping: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    return [
        map_columns(dataframe, schema, explicit_mapping=explicit_mapping)
        for schema in KNOWN_SCHEMAS.values()
    ]
