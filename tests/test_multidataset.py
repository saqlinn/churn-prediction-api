from __future__ import annotations

import tempfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from unittest import TestCase

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from src.app import app
from src.dataset_detector import detect_dataset
from src.dataset_validator import (
    DatasetValidationError,
    validate_prediction_dataset,
    validate_training_target,
)
from src.model_registry import ModelRegistry, ModelRegistryError
from src.model_training import train_new_model
from src.schema_mapper import (
    CUSTOMER_CHURN_SCHEMA,
    map_columns,
    prepare_mapped_features,
)


def customer_churn_frame(rows: int = 30) -> pd.DataFrame:
    index = np.arange(rows)
    return pd.DataFrame(
        {
            "Customer Number": [f"C-{value:04d}" for value in index],
            "Customer Age": 20 + index % 45,
            "Customer Gender": index % 2,
            "Customer Tenure": index % 60,
            "Usage Freq": index % 30,
            "Number of Support Calls": index % 12,
            "Days Payment Late": index % 31,
            "Plan Type": np.where(index % 3, "Standard", "Basic"),
            "Contract Duration": np.where(index % 2, "Annual", "Monthly"),
            "Lifetime Spend": 200 + index * 12,
            "Days Since Last Interaction": index % 30,
            "Customer Churn": index % 2,
        }
    )


class MultiDatasetTests(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_customer_schema_maps_aliases_and_reordered_columns(self) -> None:
        dataframe = customer_churn_frame().sample(frac=1, axis=1, random_state=8)
        detected = detect_dataset(dataframe)
        self.assertEqual(detected["dataset_type"], "customer_churn")
        match = next(
            item
            for item in detected["schema_matches"]
            if item["schema_id"] == "customer_churn"
        )
        self.assertFalse(match["missing_features"])
        self.assertEqual(match["mapping"]["Age"], "Customer Age")
        self.assertNotIn("Customer Number", match["mapping"].values())

    def test_missing_values_and_numeric_coded_categories_are_preserved(self) -> None:
        dataframe = customer_churn_frame()
        dataframe.loc[0, "Customer Tenure"] = np.nan
        dataframe.loc[1, "Plan Type"] = "Unseen tier"
        match = map_columns(dataframe, CUSTOMER_CHURN_SCHEMA)
        self.assertFalse(match["type_errors"])
        features = prepare_mapped_features(
            dataframe,
            CUSTOMER_CHURN_SCHEMA,
            match["mapping"],
        )
        self.assertTrue(pd.isna(features.loc[0, "Tenure"]))
        self.assertEqual(features.loc[1, "Subscription Type"], "Unseen tier")
        self.assertEqual(features.loc[0, "Gender"], "0")

    def test_unlabelled_known_schema_is_compatible_for_prediction(self) -> None:
        dataframe = customer_churn_frame().drop(columns=["Customer Churn"])
        validated = validate_prediction_dataset(
            dataframe,
            active_schema_ids={"customer_churn"},
        )
        self.assertEqual(validated["detection"]["dataset_type"], "customer_churn")
        self.assertEqual(len(validated["mapping"]), 10)

    def test_ambiguous_columns_request_explicit_mapping(self) -> None:
        dataframe = customer_churn_frame()
        dataframe["Age"] = dataframe["Customer Age"]
        with self.assertRaises(DatasetValidationError) as raised:
            validate_prediction_dataset(
                dataframe,
                active_schema_ids={"customer_churn"},
            )
        self.assertEqual(raised.exception.code, "ambiguous_schema_mapping")
        self.assertIn("mapping_candidates", raised.exception.extra)

    def test_unrelated_csv_and_excel_are_rejected(self) -> None:
        unrelated = pd.DataFrame(
            {"Temperature": [12, 14], "Humidity": [45, 50], "WindSpeed": [4, 6]}
        )
        csv_response = self.client.post(
            "/predict",
            files={"file": ("weather.csv", unrelated.to_csv(index=False).encode(), "text/csv")},
        )
        workbook = BytesIO()
        unrelated.to_excel(workbook, index=False, engine="openpyxl")
        excel_response = self.client.post(
            "/predict",
            files={"file": ("weather.xlsx", workbook.getvalue(), "application/octet-stream")},
        )
        self.assertEqual(csv_response.status_code, 422)
        self.assertEqual(csv_response.json()["code"], "unrelated_dataset")
        self.assertEqual(excel_response.status_code, 422)
        self.assertEqual(excel_response.json()["code"], "unrelated_dataset")

    def test_customer_schema_without_an_active_model_is_not_scored(self) -> None:
        dataframe = customer_churn_frame()
        response = self.client.post(
            "/predict",
            files={"file": ("customers.csv", dataframe.to_csv(index=False).encode(), "text/csv")},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["code"], "model_not_active")

    def test_invalid_target_labels_are_rejected(self) -> None:
        target = pd.Series([0, 1, "unknown"])
        with self.assertRaises(DatasetValidationError) as raised:
            validate_training_target(
                pd.DataFrame({"Churn": target}),
                "Churn",
            )
        self.assertEqual(raised.exception.code, "invalid_target_labels")

    def test_new_labelled_schema_trains_as_an_inactive_version(self) -> None:
        rows = 180
        index = np.arange(rows)
        dataframe = pd.DataFrame(
            {
                "CustomerID": [f"U-{value:05d}" for value in index],
                "Age": 18 + index % 50,
                "Tenure": index % 48,
                "Monthly Spend": 50 + index * 4,
                "Plan": np.where(index % 2, "Basic", "Premium"),
                "Churn": index % 2,
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            models_directory = directory / "models"
            models_directory.mkdir()
            training_path = directory / "training.csv"
            dataframe.to_csv(training_path, index=False)
            registry = ModelRegistry(
                registry_path=models_directory / "model_registry.json",
                models_dir=models_directory,
            )
            metadata = train_new_model(training_path, registry=registry)
            self.assertTrue((models_directory / metadata["artifact_path"]).is_file())
            self.assertEqual(metadata["status"], "inactive")
            self.assertNotIn(metadata["dataset_type"], registry.active_schema_ids())
            artifact_path = models_directory / metadata["artifact_path"]
            original_artifact = artifact_path.read_bytes()
            with self.assertRaises(ModelRegistryError):
                train_new_model(
                    training_path,
                    registry=registry,
                    version=metadata["version"],
                )
            self.assertEqual(artifact_path.read_bytes(), original_artifact)
            registry.activate(metadata["dataset_type"], metadata["version"])
            with patch("src.app.model_registry", registry):
                single = self.client.post(
                    "/predict",
                    files={
                        "file": (
                            "customers.csv",
                            dataframe.iloc[[0]].to_csv(index=False).encode(),
                            "text/csv",
                        )
                    },
                )
                batch = self.client.post(
                    "/predict",
                    files={
                        "file": (
                            "customers.csv",
                            dataframe.to_csv(index=False).encode(),
                            "text/csv",
                        )
                    },
                )
                download = self.client.post(
                    "/download",
                    files={
                        "file": (
                            "customers.csv",
                            dataframe.to_csv(index=False).encode(),
                            "text/csv",
                        )
                    },
                )
            self.assertEqual(single.status_code, 200, single.text)
            self.assertEqual(batch.status_code, 200, batch.text)
            self.assertEqual(download.status_code, 200, download.text)
            self.assertEqual(single.json()["dataset_type"], metadata["dataset_type"])
            batch_probabilities = [
                row["Churn_Probability"] for row in batch.json()["data"]
            ]
            self.assertGreater(len(set(batch_probabilities)), 1)
            self.assertAlmostEqual(
                single.json()["data"][0]["Churn_Probability"],
                batch.json()["data"][0]["Churn_Probability"],
                places=12,
            )
            downloaded = pd.read_excel(BytesIO(download.content), engine="openpyxl")
            self.assertEqual(
                downloaded["Risk_Level"].tolist(),
                [row["Risk_Level"] for row in batch.json()["data"]],
            )

    def test_activating_one_schema_does_not_change_another_active_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            models_directory = Path(temporary_directory)
            registry_path = models_directory / "model_registry.json"
            registry = ModelRegistry(registry_path=registry_path, models_dir=models_directory)
            telco_artifact = models_directory / "telco.pkl"
            custom_artifact = models_directory / "customer.pkl"
            joblib.dump({"pipeline": object()}, telco_artifact)
            joblib.dump({"pipeline": object()}, custom_artifact)
            telco_metadata = {
                "version": "telco-v1",
                "dataset_type": "telco_churn",
                "status": "active",
                "artifact_path": "telco.pkl",
                "schema": {
                    "schema_id": "telco_churn",
                    "display_name": "Telco",
                    "feature_columns": ["tenure"],
                    "numeric_features": ["tenure"],
                    "categorical_features": [],
                    "feature_aliases": {"tenure": ["tenure"]},
                },
            }
            registry.save(
                {
                    "models": {
                        "telco_churn": {
                            "active_version": "telco-v1",
                            "versions": {"telco-v1": telco_metadata},
                        }
                    }
                }
            )
            registry.register_version(
                {
                    "version": "customer-v1",
                    "dataset_type": "customer_churn",
                    "artifact_path": "customer.pkl",
                    "schema": {
                        "schema_id": "customer_churn",
                        "display_name": "Customer",
                        "feature_columns": ["Age"],
                        "numeric_features": ["Age"],
                        "categorical_features": [],
                        "feature_aliases": {"Age": ["Age"]},
                    },
                }
            )
            registry.activate("customer_churn", "customer-v1")
            manifest = registry.read()["models"]
            self.assertEqual(manifest["telco_churn"]["active_version"], "telco-v1")
            self.assertEqual(manifest["customer_churn"]["active_version"], "customer-v1")

