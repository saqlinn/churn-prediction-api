from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.dataset_validator import (
    DatasetValidationError,
    normalize_dataset,
    validate_training_features,
    validate_training_target,
)
from src.model_registry import ModelRegistry, ModelRegistryError
from src.schema_mapper import (
    KNOWN_SCHEMAS,
    SchemaDefinition,
    build_custom_schema,
    find_identifier_columns,
    find_target_columns,
    map_columns,
    normalize_name,
    prepare_mapped_features,
)


RANDOM_STATE = 42


def build_training_pipeline(
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    classifier: Any,
) -> Pipeline:
    numeric_preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_preprocessor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_preprocessor, list(numeric_features)),
            ("categorical", categorical_preprocessor, list(categorical_features)),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def tune_threshold(target: pd.Series, probabilities: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(target, probabilities)
    if not len(thresholds):
        return 0.5
    f1_values = 2 * precisions[:-1] * recalls[:-1] / (
        precisions[:-1] + recalls[:-1] + np.finfo(float).eps
    )
    return float(thresholds[int(np.argmax(f1_values))])


def evaluate_predictions(
    target: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    precisions, recalls, _ = precision_recall_curve(target, probabilities)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "pr_auc": float(auc(recalls, precisions)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "confusion_matrix": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
    }


def calibration_summary(
    target: pd.Series,
    probabilities: np.ndarray,
    bins: int = 10,
) -> dict[str, Any]:
    edges = np.linspace(0, 1, bins + 1)[1:-1]
    assignments = np.minimum(np.digitize(probabilities, edges), bins - 1)
    calibration_bins = []
    weighted_error = 0.0
    for bin_index in range(bins):
        selected = assignments == bin_index
        count = int(selected.sum())
        if not count:
            continue
        mean_predicted = float(probabilities[selected].mean())
        fraction_positive = float(target.to_numpy()[selected].mean())
        weighted_error += count / len(target) * abs(mean_predicted - fraction_positive)
        calibration_bins.append(
            {
                "count": count,
                "mean_predicted_probability": mean_predicted,
                "observed_churn_rate": fraction_positive,
            }
        )
    return {
        "brier_score": float(brier_score_loss(target, probabilities)),
        "expected_calibration_error": float(weighted_error),
        "bins": calibration_bins,
    }


def _candidate_classifiers() -> dict[str, Any]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=180,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
        ),
    }


def _feature_aliases_for(columns: list[str]) -> dict[str, tuple[str, ...]]:
    aliases: dict[str, tuple[str, ...]] = {}
    for column in columns:
        candidate_aliases = {column}
        normalized = normalize_name(column)
        for schema in KNOWN_SCHEMAS.values():
            for feature, feature_aliases in schema.feature_aliases.items():
                if normalized == normalize_name(feature) or any(
                    normalized == normalize_name(alias) for alias in feature_aliases
                ):
                    candidate_aliases.update(feature_aliases)
        aliases[column] = tuple(sorted(candidate_aliases))
    return aliases


def _infer_custom_schema(dataframe: pd.DataFrame, target_column: str) -> SchemaDefinition:
    identifier_columns = find_identifier_columns(list(dataframe.columns))
    candidate_columns = [
        column
        for column in dataframe.columns
        if column != target_column and column not in identifier_columns
    ]
    features = validate_training_features(
        dataframe,
        candidate_columns,
        identifier_columns=identifier_columns,
    )
    numeric_features = []
    for column in features.columns:
        values = features[column].dropna()
        if pd.api.types.is_numeric_dtype(features[column]):
            numeric_features.append(column)
            continue
        if len(values):
            converted = pd.to_numeric(values.astype("string").str.strip(), errors="coerce")
            if float(converted.notna().mean()) >= 0.98:
                numeric_features.append(column)

    schema_fingerprint = "\n".join(
        f"{column}:{'numeric' if column in numeric_features else 'categorical'}"
        for column in features.columns
    )
    suffix = hashlib.sha256(schema_fingerprint.encode("utf-8")).hexdigest()[:10]
    schema_id = f"custom_{suffix}"
    schema = build_custom_schema(
        schema_id=schema_id,
        display_name="Custom Customer Churn",
        feature_columns=tuple(features.columns),
        numeric_features=tuple(numeric_features),
    )
    return SchemaDefinition(
        schema_id=schema.schema_id,
        display_name=schema.display_name,
        feature_columns=schema.feature_columns,
        numeric_features=schema.numeric_features,
        categorical_features=schema.categorical_features,
        feature_aliases=_feature_aliases_for(list(schema.feature_columns)),
    )


def _resolve_training_schema(
    dataframe: pd.DataFrame,
    target_column: str | None,
    explicit_mapping: dict[str, str] | None,
) -> tuple[SchemaDefinition, dict[str, str], str]:
    target_candidates = find_target_columns(list(dataframe.columns))
    if target_column is None:
        if len(target_candidates) != 1:
            detail = (
                "A churn label is required to train a new model."
                if not target_candidates
                else "Multiple target-like columns found; select one with --target-column."
            )
            raise DatasetValidationError(
                detail,
                code="missing_target" if not target_candidates else "ambiguous_target",
                extra={"target_candidates": target_candidates},
            )
        target_column = target_candidates[0]
    if target_column not in dataframe.columns:
        raise DatasetValidationError(
            f"Training data must include target column '{target_column}'.",
            code="missing_target",
        )

    matches = [
        (schema, map_columns(dataframe, schema, explicit_mapping))
        for schema in KNOWN_SCHEMAS.values()
    ]
    complete_matches = [
        (schema, result)
        for schema, result in matches
        if not result["missing_features"]
        and not result["ambiguous_features"]
        and not result["type_errors"]
    ]
    if len(complete_matches) == 1:
        schema, result = complete_matches[0]
        return schema, result["mapping"], target_column
    if len(complete_matches) > 1:
        raise DatasetValidationError(
            "Training columns match multiple known schemas; explicit mapping is required.",
            code="ambiguous_schema",
            extra={"mapping_candidates": [result for _, result in complete_matches]},
        )
    if explicit_mapping:
        raise DatasetValidationError(
            "Explicit column mapping does not resolve a complete supported schema.",
            code="incomplete_mapping",
            extra={"mapping_candidates": [result for _, result in matches]},
        )

    schema = _infer_custom_schema(dataframe, target_column)
    mapping = map_columns(dataframe, schema)["mapping"]
    if len(mapping) != len(schema.feature_columns):
        raise DatasetValidationError(
            "Unable to map all custom training features to the new model schema.",
            code="incomplete_mapping",
        )
    return schema, mapping, target_column


def _map_features(
    dataframe: pd.DataFrame,
    schema: SchemaDefinition,
    explicit_mapping: dict[str, str] | None = None,
) -> pd.DataFrame:
    result = map_columns(dataframe, schema, explicit_mapping)
    if result["missing_features"] or result["ambiguous_features"] or result["type_errors"]:
        raise DatasetValidationError(
            "Training or evaluation data does not match the selected schema.",
            code="schema_mismatch",
            extra={"mapping": result},
        )
    try:
        return prepare_mapped_features(dataframe, schema, result["mapping"])
    except ValueError as exc:
        raise DatasetValidationError(str(exc), code="invalid_feature_values") from exc


def train_new_model(
    training_path: Path,
    *,
    registry: ModelRegistry,
    test_path: Path | None = None,
    target_column: str | None = None,
    explicit_mapping: dict[str, str] | None = None,
    version: str | None = None,
) -> dict[str, Any]:
    training_data = normalize_dataset(pd.read_csv(training_path))
    schema, feature_mapping, target_column = _resolve_training_schema(
        training_data,
        target_column,
        explicit_mapping,
    )
    if version is None:
        version = _next_version(registry, schema.schema_id)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version):
        raise ModelRegistryError(
            "Model version names may contain only letters, numbers, dots, underscores, and hyphens."
        )
    registered_versions = (
        registry.read()["models"].get(schema.schema_id, {}).get("versions", {})
    )
    if version in registered_versions:
        raise ModelRegistryError(
            f"Model version '{schema.schema_id}/{version}' already exists; choose a new version."
        )
    versioned_path = Path(schema.schema_id) / f"{version}.pkl"
    artifact_path = registry.models_dir / versioned_path
    if artifact_path.exists():
        raise ModelRegistryError(
            f"Model artifact already exists at '{artifact_path}'; refusing to overwrite it."
        )

    target = validate_training_target(training_data, target_column)
    X = prepare_mapped_features(training_data, schema, feature_mapping)

    if test_path:
        test_data = normalize_dataset(pd.read_csv(test_path))
        test_target_column = target_column
        if test_target_column not in test_data.columns:
            candidates = find_target_columns(list(test_data.columns))
            if len(candidates) != 1:
                raise DatasetValidationError(
                    "Evaluation data must contain exactly one churn target column.",
                    code="missing_test_target",
                    extra={"target_candidates": candidates},
                )
            test_target_column = candidates[0]
        y_test = validate_training_target(test_data, test_target_column)
        X_test = _map_features(test_data, schema)
        X_train, X_validation, y_train, y_validation = train_test_split(
            X,
            target,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=target,
        )
    else:
        X_development, X_test, y_development, y_test = train_test_split(
            X,
            target,
            test_size=0.20,
            random_state=RANDOM_STATE,
            stratify=target,
        )
        X_train, X_validation, y_train, y_validation = train_test_split(
            X_development,
            y_development,
            test_size=0.25,
            random_state=RANDOM_STATE,
            stratify=y_development,
        )

    comparison: dict[str, Any] = {}
    fitted_candidates: dict[str, Pipeline] = {}
    for name, classifier in _candidate_classifiers().items():
        candidate = build_training_pipeline(
            schema.numeric_features,
            schema.categorical_features,
            classifier,
        )
        fit_parameters = {}
        if name == "gradient_boosting":
            fit_parameters["classifier__sample_weight"] = compute_sample_weight(
                class_weight="balanced",
                y=y_train,
            )
        candidate.fit(X_train, y_train, **fit_parameters)
        probabilities = candidate.predict_proba(X_validation)[:, 1]
        threshold = tune_threshold(y_validation, probabilities)
        comparison[name] = evaluate_predictions(y_validation, probabilities, threshold)
        fitted_candidates[name] = candidate

    selected_name = max(
        comparison,
        key=lambda name: (
            comparison[name]["f1"],
            comparison[name]["pr_auc"],
            comparison[name]["recall"],
        ),
    )
    selected_classifier = _candidate_classifiers()[selected_name]
    calibrated_model = CalibratedClassifierCV(
        estimator=build_training_pipeline(
            schema.numeric_features,
            schema.categorical_features,
            selected_classifier,
        ),
        method="sigmoid",
        cv=3,
    )
    calibration_fit_parameters = {}
    if selected_name == "gradient_boosting":
        calibration_fit_parameters["classifier__sample_weight"] = compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )
    calibrated_model.fit(X_train, y_train, **calibration_fit_parameters)

    raw_validation_probabilities = fitted_candidates[selected_name].predict_proba(X_validation)[:, 1]
    calibrated_validation_probabilities = calibrated_model.predict_proba(X_validation)[:, 1]
    churn_threshold = tune_threshold(y_validation, calibrated_validation_probabilities)
    validation_metrics = evaluate_predictions(
        y_validation,
        calibrated_validation_probabilities,
        churn_threshold,
    )
    test_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, test_probabilities, churn_threshold)

    evaluation = {
        "training_data": str(training_path),
        "holdout_data": str(test_path) if test_path else None,
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_validation),
            "test": len(X_test),
        },
        "selection_rule": (
            "Highest validation F1 after threshold tuning; ties broken by PR-AUC, then recall."
        ),
        "validation_model_comparison": comparison,
        "selected_model": selected_name,
        "decision_threshold": churn_threshold,
        "calibrated_validation_metrics": validation_metrics,
        "calibrated_test_metrics": test_metrics,
        "calibration": {
            "raw_validation": calibration_summary(
                y_validation, raw_validation_probabilities
            ),
            "calibrated_validation": calibration_summary(
                y_validation, calibrated_validation_probabilities
            ),
            "calibrated_test": calibration_summary(y_test, test_probabilities),
        },
    }

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "pipeline": calibrated_model,
        "feature_columns": list(schema.feature_columns),
        "numeric_features": list(schema.numeric_features),
        "categorical_features": list(schema.categorical_features),
        "churn_threshold": churn_threshold,
        "evaluation": evaluation,
        "dataset_type": schema.schema_id,
        "model_version": version,
        "schema": {
            "schema_id": schema.schema_id,
            "display_name": schema.display_name,
            "feature_columns": list(schema.feature_columns),
            "numeric_features": list(schema.numeric_features),
            "categorical_features": list(schema.categorical_features),
            "feature_aliases": {
                name: list(aliases)
                for name, aliases in schema.feature_aliases.items()
            },
        },
        "training_mapping": feature_mapping,
    }

    temporary_artifact_path = artifact_path.with_suffix(
        artifact_path.suffix + f".{os.getpid()}.tmp"
    )
    registry_metadata = {
        "version": version,
        "dataset_type": schema.schema_id,
        "artifact_path": versioned_path.as_posix(),
        "decision_threshold": churn_threshold,
        "schema": artifact["schema"],
        "metrics": evaluation,
        "model_family": selected_name,
        "feature_mapping": feature_mapping,
    }
    try:
        joblib.dump(artifact, temporary_artifact_path, compress=3)
        os.replace(temporary_artifact_path, artifact_path)
        registry.register_version(registry_metadata, activate=False)
    except (ModelRegistryError, OSError, TypeError, ValueError):
        artifact_path.unlink(missing_ok=True)
        raise
    finally:
        temporary_artifact_path.unlink(missing_ok=True)
    return registry.get_version_metadata(schema.schema_id, version)


def _next_version(registry: ModelRegistry, schema_id: str) -> str:
    entry = registry.read()["models"].get(schema_id, {})
    existing = entry.get("versions", {})
    next_number = 1
    while f"{schema_id}-v{next_number}" in existing:
        next_number += 1
    return f"{schema_id}-v{next_number}"
