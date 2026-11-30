from __future__ import annotations

import argparse
import json
from pathlib import Path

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

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    normalize_columns,
    prepare_features,
)


BASE_DIR = Path(__file__).resolve().parents[1]
RANDOM_STATE = 42


def build_pipeline(classifier: object) -> Pipeline:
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
            ("numeric", numeric_preprocessor, list(NUMERIC_FEATURES)),
            ("categorical", categorical_preprocessor, list(CATEGORICAL_FEATURES)),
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


def load_training_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    dataframe = normalize_columns(pd.read_csv(path))
    if "Churn" not in dataframe.columns:
        raise ValueError("Training data must include the 'Churn' target column.")

    features = prepare_features(dataframe)
    target = dataframe["Churn"].astype("string").str.strip().map({"No": 0, "Yes": 1})
    if target.isna().any():
        raise ValueError("The 'Churn' column must contain only 'Yes' or 'No'.")
    return features, target.astype(int)


def tune_threshold(target: pd.Series, probabilities: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(target, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1_values = 2 * precisions[:-1] * recalls[:-1] / (
        precisions[:-1] + recalls[:-1] + np.finfo(float).eps
    )
    return float(thresholds[int(np.argmax(f1_values))])


def evaluate_predictions(
    target: pd.Series,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    precision_values, recall_values, _ = precision_recall_curve(target, probabilities)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(target, probabilities)),
        "pr_auc": float(auc(recall_values, precision_values)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "confusion_matrix": confusion_matrix(target, predictions, labels=[0, 1]).tolist(),
    }


def calibration_summary(target: pd.Series, probabilities: np.ndarray, bins: int = 10) -> dict:
    assignments = np.minimum(np.digitize(probabilities, np.linspace(0, 1, bins + 1)[1:-1]), bins - 1)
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


def candidate_classifiers() -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
        ),
    }


def train(data_path: Path, artifact_path: Path) -> dict:
    features, target = load_training_data(data_path)
    X_development, X_test, y_development, y_test = train_test_split(
        features,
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

    comparison = {}
    fitted_candidates = {}
    for name, classifier in candidate_classifiers().items():
        candidate = build_pipeline(classifier)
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
    selected_classifier = candidate_classifiers()[selected_name]
    calibrated_model = CalibratedClassifierCV(
        estimator=build_pipeline(selected_classifier),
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
    validation_probabilities = calibrated_model.predict_proba(X_validation)[:, 1]
    churn_threshold = tune_threshold(y_validation, validation_probabilities)
    validation_metrics = evaluate_predictions(
        y_validation,
        validation_probabilities,
        churn_threshold,
    )
    test_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, test_probabilities, churn_threshold)

    calibration = {
        "raw_validation": calibration_summary(y_validation, raw_validation_probabilities),
        "calibrated_validation": calibration_summary(y_validation, validation_probabilities),
        "calibrated_test": calibration_summary(y_test, test_probabilities),
    }
    results = {
        "data": str(data_path),
        "split_sizes": {
            "train": len(X_train),
            "validation": len(X_validation),
            "test": len(X_test),
        },
        "selection_rule": "Highest validation F1 after threshold tuning; ties broken by PR-AUC, then recall.",
        "validation_model_comparison": comparison,
        "selected_model": selected_name,
        "calibrated_validation_metrics": validation_metrics,
        "calibrated_test_metrics": test_metrics,
        "calibration": calibration,
    }

    artifact = {
        "pipeline": calibrated_model,
        "feature_columns": list(FEATURE_COLUMNS),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "churn_threshold": churn_threshold,
        "evaluation": results,
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the customer churn pipeline.")
    parser.add_argument(
        "--data",
        type=Path,
        default=BASE_DIR / "data" / "Customer-Churn.csv",
        help="Path to the labeled training CSV.",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=BASE_DIR / "models" / "churn_model.pkl",
        help="Output path for the fitted pipeline artifact.",
    )
    arguments = parser.parse_args()
    results = train(arguments.data, arguments.artifact)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
