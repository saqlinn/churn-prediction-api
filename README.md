# ChurnGuard Customer Churn Prediction API

FastAPI service for validating customer datasets, selecting a schema-specific fitted churn pipeline, returning stable customer probabilities and risk labels, and exporting predictions to Excel.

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

## Supported schemas and prediction behavior

The API currently recognizes two schema families:

1. **Telco Customer Churn** — the original 19-feature schema and checked-in fitted model `models/churn_model.pkl`.
2. **Customer Churn** — `Age`, `Gender`, `Tenure`, `Usage Frequency`, `Support Calls`, `Payment Delay`, `Subscription Type`, `Contract Length`, `Total Spend`, and `Last Interaction`. `CustomerID` is an identifier and `Churn` is a training target; neither is a model feature.

Header aliases and column order may vary when the mapping is unique and the values are compatible. Identifiers are excluded from model features. Numeric measures use median imputation and scaling; categorical values use most-frequent imputation and a fitted one-hot encoder with unknown-category handling. No inference-time dummy encoding or batch-derived risk cutoff is used.

Schema detection considers headers, data types, and representative values. It rejects unrelated files and reports missing or ambiguous mappings in a structured response. It does not claim that arbitrary datasets can be scored: an unfamiliar schema needs labeled training data, a separate fitted pipeline, and an explicit activation before it can serve predictions.

Each schema has independently versioned artifacts, feature metadata, a tuned binary decision threshold, and evaluation metrics. Training only registers an inactive version; model activation is a separate operation. An inactive model is never selected by `/predict`.

The second schema was evaluated during development on the supplied 440,832 non-empty training rows and 64,374-row test file. Its validation results did not generalize to that test file, so the candidate was deliberately **not activated or included as a deployable artifact**. See the training commands below to reproduce a new version after investigating the dataset shift.

## Train and manage model versions

The original Telco training command remains available:

```bash
python -m src.train_model
```

It trains the Telco model from `data/Customer-Churn.csv`. Do not use this command to overwrite the production Telco artifact during unrelated schema training.

Train a separate version from labeled CSV data, optionally providing a distinct holdout file:

```bash
python -m src.model_manager train `
  --data path/to/labeled_customers.csv `
  --test-data path/to/holdout_customers.csv
```

On macOS/Linux, use `\` instead of PowerShell's backtick for line continuation, or put the command on one line. The training process:

- Validates the binary target and class counts, excludes recognized identifiers, and uses stratified train/validation splits.
- Fits preprocessing inside each model pipeline using training data only.
- Compares Logistic Regression, Random Forest, and Gradient Boosting using tuned validation F1, with PR-AUC and recall as tie-breakers.
- Calibrates the selected model, tunes its decision threshold on validation data, and evaluates once on the final holdout.
- Stores a unique artifact below `models/<schema>/<version>.pkl` and records its schema, mapping, metrics, and status in `models/model_registry.json`.

For ambiguous headers, supply a JSON file mapping canonical feature names to source columns:

```json
{
  "Age": "Customer Age",
  "Gender": "Customer Gender"
}
```

```bash
python -m src.model_manager train --data path/to/labeled_customers.csv --mapping mapping.json
```

Training prints an activation command but does not run it. Review the holdout results first, then activate explicitly:

```bash
python -m src.model_manager list
python -m src.model_manager activate customer_churn customer_churn-v1
```

Activation affects only the named schema. Keep the matching artifact and registry manifest together when deploying. The registry refuses duplicate versions and missing or unsafe artifact paths.

## Run the API

```bash
uvicorn src.app:app --reload
```

The service is available at `http://127.0.0.1:8000`; interactive documentation is at `/docs` and `/redoc`.

## API endpoints

### `POST /predict`

Upload `.csv`, `.xlsx`, or `.xls` as multipart form field `file`:

```bash
curl -X POST http://127.0.0.1:8000/predict -F "file=@customers.csv"
```

The response preserves `total_customers`, `high_risk`, `medium_risk`, `low_risk`, `data`, and the per-customer `Churn_Probability`, `Churn_Prediction`, and `Risk_Level` fields. It also reports `dataset_type`, `model_version`, and detection confidence/explanation. Validation errors use HTTP 400 or 422 with a readable `detail`, a machine-readable `code`, and mapping candidates where applicable.

### `POST /download`

Uses the same validation, schema selection, prediction, threshold, and risk-label logic, then returns an Excel workbook:

```bash
curl -X POST http://127.0.0.1:8000/download -F "file=@customers.xlsx" --output churn_predictions.xlsx
```

### Risk bands

Risk labels are fixed and independent of model-specific decision thresholds and upload batch composition:

| Label | Probability |
|---|---|
| Low | below 0.30 |
| Medium | 0.30 to below 0.60 |
| High | 0.60 or above |

`Churn_Prediction` uses the selected model's validation-tuned decision threshold; `Risk_Level` always uses the bands above.

## Tests

Run the standard-library `unittest` suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests cover the original Telco API, CSV/XLS/XLSX parsing, alias and order mapping, missing values, ambiguous mappings, unrelated datasets, target validation, separate model activation, and prediction/download consistency.

## CORS and Render deployment

Local origins for ports 3000 and 5173 and the current Vercel origin are allowed by default. Override with a comma-separated list of exact frontend origins:

```text
CORS_ORIGINS=https://your-frontend.vercel.app,https://preview.example.vercel.app
```

For a Render Web Service:

- **Build command:** `pip install -r requirements.txt`
- **Start command:** `uvicorn src.app:app --host 0.0.0.0 --port $PORT`
- **Environment variable:** `CORS_ORIGINS` set to the deployed frontend origin(s).

The checked-in Telco model is ready at startup. To deploy another schema, include its validated versioned artifact and matching registry manifest in the deployment, or train it in the build environment from datasets made available there. Render's ordinary service filesystem is not a durable model store across deployments; use a persistent disk or re-provision the artifacts and registry on each deployment. Do not activate a version unless its artifact is present and its independent holdout results are acceptable.

## Frontend compatibility

The existing prediction fields are preserved, and the API adds metadata rather than replacing them. The current frontend can display the string `detail` for errors, but an interactive column-mapping confirmation flow requires frontend work. The frontend's chart color cutoffs should also be aligned with the API's fixed 0.30/0.60 risk bands if it still uses different values.
