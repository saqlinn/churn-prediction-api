# ChurnGuard – Customer Churn Prediction API

An AI-powered Customer Churn Prediction API built with **Python, FastAPI and Scikit-learn**. The application analyzes customer data, predicts churn probabilities, classifies customers into risk categories, and generates downloadable Excel reports.

## Overview

ChurnGuard helps businesses identify customers who are likely to discontinue their services by analyzing customer information through a pre-trained Machine Learning model.

The API accepts customer data in CSV format, processes the input, predicts churn probabilities, and categorizes customers into Low, Medium, and High risk levels.

## Key Features

- **Customer Churn Prediction:** Predicts the probability of customer churn using a trained Machine Learning model.
- **Risk Classification:** Categorizes customers into Low, Medium, and High risk levels.
- **CSV File Upload:** Accepts customer datasets for batch prediction.
- **Excel Report Generation:** Downloads prediction results in Excel format.
- **Automated Data Preprocessing:** Handles missing values, categorical encoding, and feature alignment.
- **REST API:** Provides prediction services through FastAPI endpoints.
- **CORS Support:** Enables communication with the frontend application.

##  Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Backend Framework | FastAPI |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| File Processing | OpenPyXL |
| ASGI Server | Uvicorn |
| Deployment | Render |

##  Machine Learning Workflow

1. **Data Input:** Upload customer information through a CSV file.
2. **Data Preprocessing:** Remove unnecessary columns, handle missing values and convert categorical variables using one-hot encoding.
3. **Feature Alignment:** Match the processed input with the feature columns used during model training.
4. **Churn Prediction:** Generate churn probabilities using the pre-trained classification model.
5. **Risk Classification:** Calculate batch-specific probability thresholds and classify customers into three risk categories.
6. **Result Generation:** Return customer-level predictions as JSON or generate an Excel report.

##  Risk Classification

Customers are categorized based on their predicted churn probabilities within the uploaded dataset.

| Risk Level | Classification |
|---|---|
| Low | Below the 40th percentile |
| Medium | From the 40th percentile to below the 75th percentile |
| High | At or above the 75th percentile |

**Note:** Risk thresholds are calculated dynamically for each uploaded batch. These categories represent relative risk within the uploaded dataset, not fixed business probability thresholds.

## 📁 Project Structure

```text
churn-prediction-api/
│
├── data/
│   └── Customer datasets
│
├── models/
│   ├── churn_model.pkl
│   └── feature_columns.pkl
│
├── notebooks/
│   └── Model development and experimentation
│
├── src/
│   └── API source code
│
├── requirements.txt
└── README.md
```

## ⚙️ Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/saqlinn/churn-prediction-api.git

cd churn-prediction-api
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the API

If your FastAPI application file is `src/main.py`:

```bash
uvicorn src.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### 5. Explore API documentation

FastAPI provides interactive API documentation:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc

## 🔗 API Endpoints

### 1. Customer Churn Prediction

**Endpoint:** `/predict`

**Method:** `POST`

Accepts a CSV file and returns customer churn predictions in JSON format.

**Request:**

```bash
curl -X POST \
  "http://127.0.0.1:8000/predict" \
  -F "file=@customers.csv"
```

**Sample Response:**

```json
{
  "total_customers": 100,
  "high_risk": 25,
  "medium_risk": 35,
  "low_risk": 40,
  "data": [
    {
      "customerID": "C001",
      "Churn_Probability": 0.82,
      "Risk_Level": "High"
    }
  ]
}
```

The example illustrates the response structure; actual customer fields depend on the uploaded CSV.

### 2. Download Churn Prediction Report

**Endpoint:** `/download`

**Method:** `POST`

Accepts a CSV file, processes customer data, and generates an Excel report containing churn probabilities and risk classifications.

**Request:**

```bash
curl -X POST \
  "http://127.0.0.1:8000/download" \
  -F "file=@customers.csv" \
  --output churn_predictions.xlsx
```

**Output:**

```text
churn_predictions.xlsx
```

The generated Excel file includes the original customer data along with:

- Churn_Probability
- Risk_Level

## 📦 Model Artifacts

The API uses pre-trained Machine Learning artifacts stored in the `models/` directory.

- `churn_model.pkl` – Trained classification model used to predict customer churn probabilities.
- `feature_columns.pkl` – Saved feature column names used to maintain consistency between training and prediction data.

Both artifacts are loaded during API initialization using Joblib.

## ☁️ Deployment

The backend API is deployed using **Render**.

Production API URL:

```text
https://YOUR-RENDER-SERVICE.onrender.com
```

Replace this placeholder with your actual deployed API URL.

## 🔮 Future Improvements

- Customer segmentation and churn pattern analysis.
- Explainable AI for identifying key churn factors.
- Model performance monitoring.
- Improved validation and error handling.
- Authentication and API security.
- Business recommendations for customer retention.

## 👨‍💻 Author

**Saqlin Mustaq M**

AI/ML Engineer | Generative AI | Data Science

- GitHub: https://github.com/saqlinn
- LinkedIn: https://www.linkedin.com/in/saqlin-mustaq-94021129a/

---

⭐ If you find this project interesting, feel free to explore the repository and connect with me!
