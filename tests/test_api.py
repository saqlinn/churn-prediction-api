from __future__ import annotations

from io import BytesIO
from pathlib import Path
from unittest import TestCase

import pandas as pd
import xlwt
from fastapi.testclient import TestClient

from src.app import app


ROOT = Path(__file__).resolve().parents[1]


class PredictionApiTests(TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)
        cls.customers = pd.read_csv(ROOT / "data" / "Customer-Churn.csv").iloc[:8].copy()

    def upload_csv(self, dataframe: pd.DataFrame, filename: str = "customers.csv"):
        return self.client.post(
            "/predict",
            files={"file": (filename, dataframe.to_csv(index=False).encode(), "text/csv")},
        )

    def test_csv_and_xlsx_uploads_return_predictions(self) -> None:
        csv_response = self.upload_csv(self.customers)
        self.assertEqual(csv_response.status_code, 200)

        workbook = BytesIO()
        self.customers.to_excel(workbook, index=False, engine="openpyxl")
        xlsx_response = self.client.post(
            "/predict",
            files={
                "file": (
                    "customers.xlsx",
                    workbook.getvalue(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        self.assertEqual(xlsx_response.status_code, 200)
        self.assertEqual(xlsx_response.json()["total_customers"], len(self.customers))

    def test_xls_upload_uses_xlrd_reader(self) -> None:
        workbook = xlwt.Workbook(encoding="utf-8")
        sheet = workbook.add_sheet("Customers")
        for column_index, name in enumerate(self.customers.columns):
            sheet.write(0, column_index, str(name))
        for row_index, row in enumerate(self.customers.itertuples(index=False, name=None), start=1):
            for column_index, value in enumerate(row):
                sheet.write(row_index, column_index, "" if pd.isna(value) else value)
        output = BytesIO()
        workbook.save(output)
        response = self.client.post(
            "/predict",
            files={"file": ("customers.xls", output.getvalue(), "application/vnd.ms-excel")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total_customers"], len(self.customers))

    def test_original_training_dataset_upload(self) -> None:
        customers = pd.read_csv(ROOT / "data" / "Customer-Churn.csv")
        response = self.upload_csv(customers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["total_customers"], len(customers))

    def test_single_customer_probability_is_independent_of_batch(self) -> None:
        customers = pd.read_csv(ROOT / "data" / "Customer-Churn.csv")
        customer = customers.iloc[[0]]
        single_response = self.upload_csv(customer)
        batch_response = self.upload_csv(customers)
        self.assertEqual(single_response.status_code, 200)
        self.assertEqual(batch_response.status_code, 200)

        single_probability = single_response.json()["data"][0]["Churn_Probability"]
        batch_probability = batch_response.json()["data"][0]["Churn_Probability"]
        self.assertAlmostEqual(single_probability, batch_probability, places=12)

    def test_distinct_customer_features_can_produce_distinct_probabilities(self) -> None:
        response = self.upload_csv(self.customers.iloc[[0, 1]])
        self.assertEqual(response.status_code, 200)
        probabilities = [row["Churn_Probability"] for row in response.json()["data"]]
        self.assertNotEqual(probabilities[0], probabilities[1])

    def test_unseen_category_is_accepted_by_fitted_encoder(self) -> None:
        customer = self.customers.iloc[[0]].copy()
        customer["Contract"] = "Unseen contract"
        response = self.upload_csv(customer)
        self.assertEqual(response.status_code, 200)
        probability = response.json()["data"][0]["Churn_Probability"]
        self.assertTrue(0 <= probability <= 1)

    def test_missing_columns_return_422(self) -> None:
        response = self.upload_csv(pd.DataFrame({"customerID": ["C001"]}))
        self.assertEqual(response.status_code, 422)
        self.assertIn("Missing required columns", response.json()["detail"])

    def test_invalid_numeric_values_return_422(self) -> None:
        customer = self.customers.iloc[[0]].copy()
        customer["tenure"] = ["not-a-number"]
        response = self.upload_csv(customer)
        self.assertEqual(response.status_code, 422)
        self.assertIn("tenure", response.json()["detail"])

    def test_unsupported_and_empty_files_return_400(self) -> None:
        unsupported = self.client.post(
            "/predict",
            files={"file": ("customers.json", b"{}", "application/json")},
        )
        empty = self.client.post(
            "/predict",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        malformed = self.client.post(
            "/predict",
            files={"file": ("malformed.xlsx", b"not an Excel workbook", "application/octet-stream")},
        )
        malformed_xls = self.client.post(
            "/predict",
            files={"file": ("malformed.xls", b"not an Excel workbook", "application/octet-stream")},
        )
        self.assertEqual(unsupported.status_code, 400)
        self.assertEqual(empty.status_code, 400)
        self.assertEqual(malformed.status_code, 400)
        self.assertEqual(malformed_xls.status_code, 400)

    def test_cors_allows_local_frontend_without_opening_all_origins(self) -> None:
        local = self.client.options(
            "/predict",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        unconfigured = self.client.options(
            "/predict",
            headers={
                "Origin": "https://unconfigured.example",
                "Access-Control-Request-Method": "POST",
            },
        )
        deployed = self.client.options(
            "/predict",
            headers={
                "Origin": "https://churn-guard-final.vercel.app",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(local.headers["access-control-allow-origin"], "http://localhost:3000")
        self.assertEqual(
            deployed.headers["access-control-allow-origin"],
            "https://churn-guard-final.vercel.app",
        )
        self.assertNotIn("access-control-allow-origin", unconfigured.headers)

    def test_risk_boundaries_are_fixed(self) -> None:
        from src.app import classify_risk

        self.assertEqual(classify_risk(0.2999), "Low")
        self.assertEqual(classify_risk(0.30), "Medium")
        self.assertEqual(classify_risk(0.5999), "Medium")
        self.assertEqual(classify_risk(0.60), "High")

    def test_download_uses_same_risk_labels_as_prediction(self) -> None:
        upload = ("customers.csv", self.customers.to_csv(index=False).encode(), "text/csv")
        prediction = self.client.post("/predict", files={"file": upload})
        download = self.client.post("/download", files={"file": upload})
        self.assertEqual(prediction.status_code, 200)
        self.assertEqual(download.status_code, 200)

        downloaded = pd.read_excel(BytesIO(download.content), engine="openpyxl")
        prediction_labels = [row["Risk_Level"] for row in prediction.json()["data"]]
        self.assertEqual(downloaded["Risk_Level"].tolist(), prediction_labels)
