import io
from fastapi import FastAPI, UploadFile, File
import pandas as pd
import joblib
from io import BytesIO
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(title="Customer Churn Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (safe for demo projects)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


import os
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

model = joblib.load(os.path.join(BASE_DIR, "models", "churn_model.pkl"))
feature_columns = joblib.load(os.path.join(BASE_DIR, "models", "feature_columns.pkl"))



def preprocess(df):
    df = df.copy()
    if "customerID" in df.columns:
        df.drop("customerID", axis=1, inplace=True)

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0)

    if "Churn" in df.columns:
        df.drop("Churn", axis=1, inplace=True)

    df = pd.get_dummies(df, drop_first=True)
    df = df.reindex(columns=feature_columns, fill_value=0)
    return df


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)

    X = preprocess(df)
    probs = model.predict_proba(X)[:, 1]

    prob_series = pd.Series(probs)
    low = prob_series.quantile(0.40)
    high = prob_series.quantile(0.75)

    def risk(p):
        if p < low:
            return "Low"
        elif p < high:
            return "Medium"
        else:
            return "High"

    df["Churn_Probability"] = probs
    df["Risk_Level"] = [risk(p) for p in probs]

    return {
        "total_customers": len(df),
        "high_risk": int((df["Risk_Level"] == "High").sum()),
        "medium_risk": int((df["Risk_Level"] == "Medium").sum()),
        "low_risk": int((df["Risk_Level"] == "Low").sum()),
        "data": df.to_dict(orient="records")
    }

@app.post("/download")
async def download(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)

    X = preprocess(df)
    probs = model.predict_proba(X)[:, 1]

    prob_series = pd.Series(probs)
    low = prob_series.quantile(0.40)
    high = prob_series.quantile(0.75)

    def risk(p):
        if p < low:
            return "Low"
        elif p < high:
            return "Medium"
        else:
            return "High"

    df["Churn_Probability"] = probs
    df["Risk_Level"] = [risk(p) for p in probs]

    output = BytesIO()
    df.to_excel(output, index=False)
    output.seek(0)

    return StreamingResponse(
        output,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=churn_predictions.xlsx"}
    )

