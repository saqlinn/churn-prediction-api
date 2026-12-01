from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError, ParserError
from xlrd.biffh import XLRDError

from src.dataset_detector import detect_dataset
from src.preprocessing import normalize_columns
from src.schema_mapper import SchemaDefinition, target_values_to_binary


class DatasetValidationError(ValueError):
    def __init__(
        self,
        detail: str,
        *,
        status_code: int = 422,
        code: str = "invalid_dataset",
        extra: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.code = code
        self.extra = extra or {}

    def as_response(self) -> dict[str, Any]:
        return {"detail": self.detail, "code": self.code, **self.extra}


def read_customer_file(file: Any) -> pd.DataFrame:
    filename = getattr(file, "filename", "") or ""
    extension = Path(filename).suffix.casefold()
    if extension not in {".csv", ".xlsx", ".xls"}:
        raise DatasetValidationError(
            "Unsupported file format. Upload a .csv, .xlsx, or .xls file.",
            status_code=400,
            code="unsupported_file_format",
        )

    try:
        if extension == ".csv":
            dataframe = pd.read_csv(file.file)
        else:
            engine = "xlrd" if extension == ".xls" else "openpyxl"
            dataframe = pd.read_excel(file.file, engine=engine)
    except (
        EmptyDataError,
        ParserError,
        UnicodeDecodeError,
        ValueError,
        OSError,
        zipfile.BadZipFile,
        XLRDError,
    ) as exc:
        raise DatasetValidationError(
            f"Unable to read the uploaded {extension} file. Check that it is valid and not empty.",
            status_code=400,
            code="unreadable_file",
        ) from exc

    return normalize_dataset(dataframe)


def normalize_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    try:
        normalized = normalize_columns(dataframe)
    except ValueError as exc:
        raise DatasetValidationError(str(exc), code="invalid_columns") from exc

    normalized = normalized.dropna(axis=0, how="all").dropna(axis=1, how="all")
    if normalized.empty or not len(normalized.columns):
        raise DatasetValidationError(
            "The uploaded file contains no meaningful tabular customer data.",
            code="empty_dataset",
        )
    return normalized.reset_index(drop=True)


def validate_prediction_dataset(
    dataframe: pd.DataFrame,
    registered_schemas: tuple[SchemaDefinition, ...] | list[SchemaDefinition] | None = None,
    active_schema_ids: set[str] | None = None,
    explicit_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    detection = detect_dataset(
        dataframe,
        explicit_mapping=explicit_mapping,
        registered_schemas=registered_schemas,
    )
    if detection["dataset_type"] == "unrelated":
        raise DatasetValidationError(
            "This dataset does not appear to contain customer churn information.",
            code="unrelated_dataset",
            extra={"detection": detection},
        )

    if detection["dataset_type"] in {
        "customer_data_unmapped",
        "new_customer_churn_candidate",
    }:
        closest = detection["schema_matches"]
        ambiguous_matches = [
            match for match in closest if match["ambiguous_features"]
        ]
        if ambiguous_matches:
            raise DatasetValidationError(
                "Multiple source columns may map to the same churn feature; confirm the column mapping.",
                code="ambiguous_schema_mapping",
                extra={
                    "detection": detection,
                    "mapping_candidates": ambiguous_matches,
                },
            )
        missing = []
        if closest:
            best = max(closest, key=lambda match: match["confidence"])
            missing = best["missing_features"]
        if detection["dataset_type"] == "new_customer_churn_candidate":
            detail = (
                "This dataset has a churn label but no active compatible model. "
                "Train a new model version before prediction."
            )
            code = "model_not_registered"
        else:
            if missing:
                detail = (
                    "Missing required columns for the closest supported schema: "
                    + ", ".join(missing)
                    + "."
                )
            else:
                detail = (
                    "This dataset contains customer information but cannot be mapped "
                    "to a supported churn model."
                )
            code = "unsupported_customer_schema"
        raise DatasetValidationError(
            detail,
            code=code,
            extra={
                "detection": detection,
                "missing_features": missing,
                "mapping_candidates": closest,
            },
        )

    matching = [
        match
        for match in detection["schema_matches"]
        if match["schema_id"] == detection["dataset_type"]
    ]
    if not matching or matching[0]["missing_features"] or matching[0]["ambiguous_features"]:
        raise DatasetValidationError(
            "The customer columns could not be mapped uniquely to an active churn model.",
            code="ambiguous_schema_mapping",
            extra={
                "detection": detection,
                "mapping_candidates": matching,
            },
        )
    if matching[0]["type_errors"]:
        raise DatasetValidationError(
            "; ".join(matching[0]["type_errors"]),
            code="invalid_feature_values",
            extra={"detection": detection, "mapping_candidates": matching},
        )
    if (
        active_schema_ids is not None
        and detection["dataset_type"] not in active_schema_ids
    ):
        raise DatasetValidationError(
            f"No active model version is registered for dataset type '{detection['dataset_type']}'.",
            code="model_not_active",
            extra={
                "dataset_type": detection["dataset_type"],
                "detection": detection,
            },
        )
    return {"detection": detection, "mapping": matching[0]["mapping"]}


def validate_training_target(
    dataframe: pd.DataFrame,
    target_column: str,
    *,
    minimum_class_size: int = 10,
) -> pd.Series:
    if target_column not in dataframe.columns:
        raise DatasetValidationError(
            f"Training data must include target column '{target_column}'.",
            code="missing_target",
        )

    raw_target = dataframe[target_column]
    target, invalid_values = target_values_to_binary(raw_target)
    missing_count = int(target.isna().sum())
    if invalid_values or missing_count:
        invalid = ", ".join(invalid_values[:8])
        reasons = []
        if invalid_values:
            reasons.append(f"unsupported target labels: {invalid}")
        if missing_count:
            reasons.append(f"{missing_count} missing or invalid target values")
        raise DatasetValidationError(
            "Training target must contain only binary churn labels (0/1, Yes/No, or equivalent); "
            + "; ".join(reasons)
            + ".",
            code="invalid_target_labels",
            extra={"invalid_values": invalid_values[:8], "missing_target_count": missing_count},
        )

    target = target.astype(int)
    counts = target.value_counts()
    if set(counts.index) != {0, 1} or int(counts.min()) < minimum_class_size:
        raise DatasetValidationError(
            f"Training target must contain both classes with at least {minimum_class_size} rows each.",
            code="insufficient_target_classes",
            extra={"class_counts": {str(int(label)): int(count) for label, count in counts.items()}},
        )
    return target


def validate_training_features(
    dataframe: pd.DataFrame,
    feature_columns: tuple[str, ...] | list[str],
    identifier_columns: tuple[str, ...] | list[str] = (),
) -> pd.DataFrame:
    usable_features = [column for column in feature_columns if column not in identifier_columns]
    if len(usable_features) < 3:
        raise DatasetValidationError(
            "Unable to identify sufficient customer-related features for model training.",
            code="insufficient_features",
        )

    features = dataframe.loc[:, usable_features].copy()
    empty_columns = [column for column in features if features[column].notna().sum() == 0]
    features = features.drop(columns=empty_columns)
    if features.shape[1] < 3 or features.dropna(how="all").empty:
        raise DatasetValidationError(
            "Unable to identify sufficient customer-related features for model training.",
            code="insufficient_features",
        )

    for column in features.select_dtypes(include=["number"]).columns:
        values = features[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise DatasetValidationError(
                f"Feature '{column}' contains non-finite numeric values.",
                code="invalid_feature_values",
            )
    return features
