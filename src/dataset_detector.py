from __future__ import annotations

from typing import Any, Iterable

import pandas as pd

from src.schema_mapper import (
    KNOWN_SCHEMAS,
    SchemaDefinition,
    find_identifier_columns,
    find_target_columns,
    map_columns,
    normalize_name,
    target_values_to_binary,
)


_CUSTOMER_FEATURE_TERMS = {
    "age": ("age", "gender", "sex", "demographic"),
    "tenure": ("tenure", "monthsactive", "membershiplength", "customerage"),
    "usage": ("usage", "frequency", "activity", "interaction"),
    "support": ("support", "servicecall", "complaint", "ticket"),
    "payment": ("payment", "billing", "charge", "spend", "subscription"),
    "contract": ("contract", "subscription", "plan", "membership"),
    "service": ("internet", "phone", "streaming", "service"),
}


def _target_profile(dataframe: pd.DataFrame, candidates: list[str]) -> dict[str, Any]:
    if len(candidates) != 1:
        return {
            "column": None,
            "valid": False,
            "class_counts": {},
            "invalid_values": [],
        }

    column = candidates[0]
    mapped, invalid_values = target_values_to_binary(dataframe[column])
    class_counts = {
        str(int(label)): int(count)
        for label, count in mapped.value_counts(dropna=True).sort_index().items()
    }
    valid = (
        not invalid_values
        and not mapped.isna().any()
        and set(mapped.dropna().unique()) == {0.0, 1.0}
    )
    return {
        "column": column,
        "valid": valid,
        "class_counts": class_counts,
        "invalid_values": invalid_values[:10],
    }


def _customer_signals(
    dataframe: pd.DataFrame,
    identifiers: list[str],
) -> tuple[list[str], list[str]]:
    matched_features: list[str] = []
    for column in dataframe.columns:
        normalized = "".join(character for character in str(column).casefold() if character.isalnum())
        if column in identifiers:
            continue
        if any(term in normalized for terms in _CUSTOMER_FEATURE_TERMS.values() for term in terms):
            matched_features.append(str(column))

    evidence = []
    if identifiers:
        evidence.append("customer identifier column detected")
    if matched_features:
        evidence.append(
            f"{len(matched_features)} customer-related feature names detected"
        )
    numeric_count = sum(pd.api.types.is_numeric_dtype(dataframe[column]) for column in dataframe)
    categorical_count = sum(
        not pd.api.types.is_numeric_dtype(dataframe[column]) for column in dataframe
    )
    representative_checks = []
    for column in dataframe.columns:
        normalized = normalize_name(column)
        sample = dataframe[column].dropna().head(50)
        if not len(sample):
            continue
        values = {
            str(value).strip().casefold()
            for value in sample
            if isinstance(value, str)
        }
        if "gender" in normalized and values.intersection(
            {"female", "male", "non-binary", "other", "f", "m"}
        ):
            representative_checks.append("gender-like values corroborate a customer feature")
        if any(term in normalized for term in ("contract", "subscription", "plan")) and len(values) > 1:
            representative_checks.append("multiple plan/contract values were inspected")
        if any(term in normalized for terms in _CUSTOMER_FEATURE_TERMS.values() for term in terms):
            if pd.api.types.is_numeric_dtype(dataframe[column]):
                numeric_values = pd.to_numeric(sample, errors="coerce")
                if numeric_values.notna().any():
                    representative_checks.append("representative numeric customer measures were inspected")
    evidence.extend(dict.fromkeys(representative_checks))
    if numeric_count:
        evidence.append(f"{numeric_count} numeric columns inspected")
    if categorical_count:
        evidence.append(f"{categorical_count} categorical columns inspected")
    return matched_features, evidence


def _has_customer_identifier(identifiers: list[str]) -> bool:
    customer_prefixes = (
        "customer",
        "client",
        "subscriber",
        "account",
        "member",
        "user",
    )
    return any(
        normalize_name(column).startswith(customer_prefixes)
        for column in identifiers
    )


def detect_dataset(
    dataframe: pd.DataFrame,
    explicit_mapping: dict[str, str] | None = None,
    registered_schemas: Iterable[SchemaDefinition] | None = None,
) -> dict[str, Any]:
    target_candidates = find_target_columns(list(dataframe.columns))
    target_profile = _target_profile(dataframe, target_candidates)
    identifiers = find_identifier_columns(list(dataframe.columns))
    matched_features, evidence = _customer_signals(dataframe, identifiers)

    schema_definitions = dict(KNOWN_SCHEMAS) if registered_schemas is None else {}
    for schema in registered_schemas or ():
        schema_definitions.setdefault(schema.schema_id, schema)

    mappings = [
        map_columns(dataframe, schema, explicit_mapping=explicit_mapping)
        for schema in schema_definitions.values()
    ]
    complete_matches = [
        result
        for result in mappings
        if not result["missing_features"]
        and not result["ambiguous_features"]
        and not result["type_errors"]
    ]

    if len(complete_matches) == 1:
        match = complete_matches[0]
        schema = schema_definitions[match["schema_id"]]
        explanation = [
            f"All {len(schema.feature_columns)} required {schema.display_name} features map uniquely.",
            "Column value types were checked against the fitted schema.",
        ]
        if target_profile["valid"]:
            explanation.append(
                f"Binary churn target '{target_profile['column']}' has both classes."
            )
        elif target_candidates:
            explanation.append("A target-like column is present but its labels need validation.")
        if identifiers:
            explanation.append(f"Identifier '{identifiers[0]}' will not be used as a feature.")
        explanation.extend(evidence)
        return {
            "dataset_type": schema.schema_id,
            "display_name": schema.display_name,
            "confidence": 0.99 if target_profile["valid"] else 0.95,
            "explanation": explanation,
            "target_candidates": target_candidates,
            "target_profile": target_profile,
            "identifier_candidates": identifiers,
            "feature_signals": matched_features,
            "schema_matches": mappings,
        }

    best_match = max(mappings, key=lambda result: result["confidence"], default=None)
    customer_signal_count = len(matched_features)
    if (
        target_profile["valid"]
        and customer_signal_count >= 2
        and dataframe.shape[1] >= 4
    ):
        confidence = min(0.88, 0.55 + customer_signal_count * 0.04)
        explanation = [
            "A valid binary churn target was found.",
            f"{customer_signal_count} customer-related feature signals were found in headers and values.",
            "No complete registered schema matched; a separate schema may be trained after review.",
        ]
        if best_match and best_match["missing_features"]:
            explanation.append(
                "Closest known schema is missing: "
                + ", ".join(best_match["missing_features"][:8])
                + "."
            )
        explanation.extend(evidence)
        return {
            "dataset_type": "new_customer_churn_candidate",
            "display_name": "Unregistered customer churn schema",
            "confidence": confidence,
            "explanation": explanation,
            "target_candidates": target_candidates,
            "target_profile": target_profile,
            "identifier_candidates": identifiers,
            "feature_signals": matched_features,
            "schema_matches": mappings,
        }

    if customer_signal_count >= 2 or _has_customer_identifier(identifiers):
        dataset_type = "customer_data_unmapped"
        explanation = [
            "Customer-related columns or identifiers were detected.",
            "The available columns do not match an active model schema.",
        ]
        if target_candidates and not target_profile["valid"]:
            explanation.append("The target-like column is not a valid binary churn label.")
        confidence = min(0.75, 0.35 + customer_signal_count * 0.04)
    else:
        dataset_type = "unrelated"
        explanation = [
            "No supported churn schema or sufficient customer-related feature signals were found.",
            "Detection considered column semantics, data types, and target values; filenames were not used.",
        ]
        confidence = 0.05

    return {
        "dataset_type": dataset_type,
        "display_name": dataset_type.replace("_", " ").title(),
        "confidence": confidence,
        "explanation": explanation + evidence,
        "target_candidates": target_candidates,
        "target_profile": target_profile,
        "identifier_candidates": identifiers,
        "feature_signals": matched_features,
        "schema_matches": mappings,
    }
