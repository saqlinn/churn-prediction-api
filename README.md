# ChurnGuard Customer Churn Prediction API

FastAPI service that scores Telco customer records, returns churn probabilities and fixed risk labels, and exports prediction results as Excel.

## Requirements and local setup

Python 3.10 or later is recommended.

```bash
git clone https://github.com/saqlinn/churn-prediction-api.git
cd churn-prediction-api
python -m venv .venv
```

Activate the virtual environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` on macOS/Linux), then install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Train the model

The checked-in labeled dataset is used by default. Training creates a single `models/churn_model.pkl` artifact containing the fitted preprocessing and classifier pipeline, tuned churn threshold, feature schema, and evaluation summary.

```bash
python -m src.train_model
```

To train from another labeled CSV:

```bash
python -m src.train_model --data path/to/labeled_customers.csv --artifact models/churn_model.pkl
```

The training command makes stratified train, validation, and test splits. Imputation, scaling, and one-hot encoding are fit inside each estimator on training data only. It compares Logistic Regression, Random Forest, and Gradient Boosting on validation data; chooses by tuned-threshold F1, with PR-AUC and recall as tie-breakers; calibrates the chosen model using training-only cross-validation; tunes its churn threshold on validation data; and reports final held-out test metrics. The test split is not used for model selection or threshold tuning.

## Run the API

Train the artifact first if it is not present, then start the server from the project root:

```bash
uvicorn src.app:app --reload
```

The API is available at `http://127.0.0.1:8000`; interactive documentation is at `/docs` and `/redoc`.

## API endpoints

### `POST /predict`

Upload a `.csv`, `.xlsx`, or `.xls` customer file as multipart form field `file`. The required model features are the 19 customer fields in `data/Customer-Churn.csv`, excluding `customerID` and `Churn`. `customerID` and `Churn` may be included as additional columns; they are not used as model inputs. Unknown categorical values are accepted and ignored by the fitted encoder. Numeric values must be valid; blank numeric values are imputed by the fitted pipeline.

The response preserves the existing `total_customers`, `high_risk`, `medium_risk`, `low_risk`, and `data` fields. Each customer record also includes:

- `Churn_Probability`: calibrated probability in the range 0–1.
- `Churn_Prediction`: `Yes` or `No` using the validation-tuned model threshold.
- `Risk_Level`: fixed probability category.

Example:

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@customers.csv"
```

Missing model features, malformed files, unsupported formats, and invalid numeric values return descriptive HTTP 400 or 422 responses.

### `POST /download`

Accepts the same uploads and returns `churn_predictions.xlsx`. It uses the same prediction and risk-classification function as `/predict`.

```bash
curl -X POST http://127.0.0.1:8000/download -F "file=@customers.xlsx" --output churn_predictions.xlsx
```

### Risk categories

Risk labels are based on fixed probabilities, independent of upload batch composition:

| Label | Probability |
|---|---|
| Low | below 0.30 |
| Medium | 0.30 to below 0.60 |
| High | 0.60 or above |

These are stable starting thresholds; validate them against your business's intervention capacity and costs before relying on them for customer actions.

## CORS and deployment

Local development origins for ports 3000 and 5173 are allowed by default. Set `CORS_ORIGINS` to a comma-separated list of the exact production frontend origins (including any Vercel preview origins that need access), for example:

```text
CORS_ORIGINS=https://your-frontend.vercel.app
```

### Render

Create a Python web service with the repository root as its root directory:

- **Build command:** `pip install -r requirements.txt && python -m src.train_model`
- **Start command:** `uvicorn src.app:app --host 0.0.0.0 --port $PORT`
- **Environment:** Set `CORS_ORIGINS` to your production frontend origin(s).

The build command trains from the checked-in `data/Customer-Churn.csv` and writes the model artifact before the service starts. Ensure the training dataset is present in the deployed repository.
