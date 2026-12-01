from __future__ import annotations

import os
from io import BytesIO

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from src.dataset_validator import (
    DatasetValidationError,
    read_customer_file,
    validate_prediction_dataset,
)
from src.model_registry import ModelRegistry
from src.schema_mapper import KNOWN_SCHEMAS, SchemaDefinition, prepare_mapped_features


LOW_RISK_MAX = 0.30
HIGH_RISK_MIN = 0.60
EXCEL_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

if not 0 <= LOW_RISK_MAX < HIGH_RISK_MIN <= 1:
    raise RuntimeError("Risk classification thresholds must satisfy 0 <= low < high <= 1.")

app = FastAPI(title="Customer Churn Prediction API")
model_registry = ModelRegistry()

configured_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:5173,http://127.0.0.1:5173,"
    "https://churn-guard-final.vercel.app",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip().rstrip("/") for origin in configured_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(DatasetValidationError)
async def dataset_validation_error_handler(
    _request: Request,
    exception: DatasetValidationError,
) -> JSONResponse:
    return JSONResponse(
        status_code=exception.status_code,
        content=jsonable_encoder(exception.as_response()),
    )


def classify_risk(probability: float) -> str:
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Churn probabilities must be finite values between 0 and 1.")
    if probability < LOW_RISK_MAX:
        return "Low"
    if probability < HIGH_RISK_MIN:
        return "Medium"
    return "High"


def _schema_for(schema_id: str) -> SchemaDefinition:
    if schema_id in KNOWN_SCHEMAS:
        return KNOWN_SCHEMAS[schema_id]
    for schema in model_registry.active_schema_definitions():
        if schema.schema_id == schema_id:
            return schema
    raise RuntimeError(f"No schema definition is available for active model '{schema_id}'.")


def predict_customers(dataframe: pd.DataFrame) -> dict:
    validated = validate_prediction_dataset(
        dataframe,
        registered_schemas=model_registry.all_schema_definitions(),
        active_schema_ids=model_registry.active_schema_ids(),
    )
    detection = validated["detection"]
    schema_id = detection["dataset_type"]
    schema = _schema_for(schema_id)
    artifact, model_metadata = model_registry.load_active(schema_id)
    try:
        features = prepare_mapped_features(dataframe, schema, validated["mapping"])
    except ValueError as exc:
        raise DatasetValidationError(
            str(exc),
            code="invalid_feature_values",
            extra={"detection": detection},
        ) from exc

    pipeline = artifact["pipeline"]
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise RuntimeError("The loaded model does not expose the churn class (1).")
    probabilities = pipeline.predict_proba(features)[:, classes.index(1)]
    risk_levels = [classify_risk(float(probability)) for probability in probabilities]
    threshold = float(model_metadata.get("decision_threshold", artifact["churn_threshold"]))
    churn_predictions = [
        "Yes" if probability >= threshold else "No"
        for probability in probabilities
    ]

    results = dataframe.copy()
    results["Churn_Probability"] = probabilities
    results["Risk_Level"] = risk_levels
    results["Churn_Prediction"] = churn_predictions
    safe_results = results.astype(object).where(pd.notna(results), None)
    records = jsonable_encoder(safe_results.to_dict(orient="records"))

    return {
        "total_customers": len(results),
        "high_risk": risk_levels.count("High"),
        "medium_risk": risk_levels.count("Medium"),
        "low_risk": risk_levels.count("Low"),
        "data": records,
        "dataset_type": schema_id,
        "model_version": model_metadata["version"],
        "detection": {
            "confidence": detection["confidence"],
            "explanation": detection["explanation"],
        },
        "results_dataframe": results,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    dataframe = read_customer_file(file)
    predictions = predict_customers(dataframe)
    predictions.pop("results_dataframe")
    return predictions


@app.post("/download")
async def download(file: UploadFile = File(...)) -> StreamingResponse:
    dataframe = read_customer_file(file)
    predictions = predict_customers(dataframe)
    output = BytesIO()
    predictions["results_dataframe"].to_excel(output, index=False, engine="openpyxl")
    output.seek(0)

    return StreamingResponse(
        output,
        media_type=EXCEL_MEDIA_TYPE,
        headers={"Content-Disposition": "attachment; filename=churn_predictions.xlsx"},
    )
