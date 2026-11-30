import os
import zipfile
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pandas.errors import EmptyDataError, ParserError
from xlrd.biffh import XLRDError

from src.preprocessing import normalize_columns, prepare_features


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
MODEL_ARTIFACT = joblib.load(MODEL_PATH)
model = MODEL_ARTIFACT["pipeline"]
FEATURE_COLUMNS = MODEL_ARTIFACT["feature_columns"]
NUMERIC_FEATURES = MODEL_ARTIFACT["numeric_features"]
CATEGORICAL_FEATURES = MODEL_ARTIFACT["categorical_features"]
CHURN_THRESHOLD = float(MODEL_ARTIFACT["churn_threshold"])

LOW_RISK_MAX = 0.30
HIGH_RISK_MIN = 0.60
EXCEL_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

if not 0 <= LOW_RISK_MAX < HIGH_RISK_MIN <= 1:
    raise RuntimeError("Risk classification thresholds must satisfy 0 <= low < high <= 1.")

app = FastAPI(title="Customer Churn Prediction API")

configured_origins = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:5173,http://127.0.0.1:5173",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in configured_origins.split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def read_customer_file(file: UploadFile) -> pd.DataFrame:
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    if extension not in {".csv", ".xlsx", ".xls"}:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file format. Upload a .csv, .xlsx, or .xls file.",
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
        raise HTTPException(
            status_code=400,
            detail=f"Unable to read the uploaded {extension} file. Check that it is valid and not empty.",
        ) from exc

    if dataframe.empty:
        raise HTTPException(status_code=422, detail="The uploaded file contains no customer rows.")

    try:
        return normalize_columns(dataframe)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def classify_risk(probability: float) -> str:
    if not np.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Churn probabilities must be finite values between 0 and 1.")
    if probability < LOW_RISK_MAX:
        return "Low"
    if probability < HIGH_RISK_MIN:
        return "Medium"
    return "High"


def predict_customers(dataframe: pd.DataFrame) -> dict:
    try:
        features = prepare_features(
            dataframe,
            feature_columns=FEATURE_COLUMNS,
            numeric_features=NUMERIC_FEATURES,
            categorical_features=CATEGORICAL_FEATURES,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    classes = list(model.classes_)
    if 1 not in classes:
        raise RuntimeError("The loaded model does not expose the churn class (1).")
    probabilities = model.predict_proba(features)[:, classes.index(1)]
    risk_levels = [classify_risk(float(probability)) for probability in probabilities]
    churn_predictions = ["Yes" if probability >= CHURN_THRESHOLD else "No" for probability in probabilities]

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

