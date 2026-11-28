# Real-Time Fraud Detection System

A FastAPI service that scores incoming transactions with a logistic regression fraud classifier, a decision-tree risk classifier, DBSCAN anomaly detection, and an optional Naive Bayes text classifier.

## Quick start

Requires Python 3.10 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts\generate_demo_data.py
python -m app.train --data data\demo_transactions.csv
uvicorn app.main:app --reload
```

The generated demo data is synthetic and is for local testing only. For actual training, provide labeled historical transactions in CSV format and pass that file to `app.train`. The model artifact is saved to `artifacts\fraud_models.joblib` by default. Set `FRAUD_MODEL_PATH` to load an artifact from another location.

## Training data

The CSV must include these columns:

| Column | Type | Description |
|---|---|---|
| `amount` | number | Transaction amount, in a consistent currency |
| `transaction_hour` | integer, 0–23 | Local transaction hour |
| `merchant_category` | text | Merchant category |
| `account_age_days` | integer | Account age in days |
| `transactions_last_24h` | integer | Recent transaction count |
| `distance_from_home_km` | number | Distance from the account holder's home |
| `is_international` | 0/1 or boolean | Whether the transaction is international |
| `is_fraud` | 0/1 | Ground-truth label (required) |

An optional `description` column enables the Naive Bayes text model when it contains non-empty examples for both labels. Training requires both fraud labels and at least two rows per class. The command reports holdout accuracy, precision, recall, ROC AUC, and average precision for each supervised model and their probability-average ensemble.

## API

Once trained, visit `http://127.0.0.1:8000/docs` for interactive API documentation.

- `GET /health` — confirms the model artifact loaded.
- `POST /score` — returns logistic regression and decision-tree fraud probabilities, their mean `risk_score`, a DBSCAN anomaly flag, optional Naive Bayes text probability, and `is_suspicious`. Suspicious is true when the average supervised probability is at least 0.5 or DBSCAN identifies an anomaly.

Example request:

```json
{
  "amount": 249.99,
  "transaction_hour": 2,
  "merchant_category": "online",
  "account_age_days": 90,
  "transactions_last_24h": 6,
  "distance_from_home_km": 180,
  "is_international": true,
  "description": "urgent wire transfer"
}
```

DBSCAN does not implement prediction for unseen samples in scikit-learn. The service flags a new transaction as an anomaly when no DBSCAN core sample from training is within the configured `eps` radius in standardized numeric-feature space.

## Streamlit app

Run the interactive fraud intelligence dashboard locally:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The dashboard uses the saved model artifact when available. Otherwise it trains from `data/demo_transactions.csv`; the synthetic demo data is for demonstration only. Use the top navigation to switch among **Overview**, **Anomalies**, **Score Transaction**, **Model Insights**, **Data Explorer**, **Batch Scoring**, **Threshold Lab**, and **Data Quality**. Interactive Plotly views include fraud KPIs, amount/hour/category/channel trends, DBSCAN/PCA anomaly maps, flagged transaction tables and downloads, supervised holdout ROC/precision-recall curves and confusion matrices, feature importance, Naive Bayes term evidence, and filterable transaction data. Batch scoring accepts CSV rows and preserves invalid rows with explicit error messages. The threshold lab compares confusion counts and precision, recall, specificity, and F1 on held-out data without changing the live policy. Dataset quality checks report missing columns/values, duplicate rows, invalid numeric fields, and fraud-label balance. The sidebar can train the app with uploaded labeled historical data for the current session. Holdout curves use the stratified test split and are unavailable for legacy artifacts without saved evaluation predictions.

### Deploy to Streamlit Community Cloud

1. Push this project to a GitHub repository, including `streamlit_app.py`, `app/`, `data/demo_transactions.csv`, and `requirements.txt`.
2. Open [share.streamlit.io](https://share.streamlit.io/) and create an app from that repository and branch.
3. Set the **Main file path** to `streamlit_app.py`, then deploy.

The saved `artifacts/fraud_models.joblib` is intentionally git-ignored. The deployed app trains on the included demo CSV when no model artifact is available. For real use, upload an appropriate labeled training CSV in the app; uploaded data is trained in memory for that app session and is not persisted across restarts.

## Tests

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

Model scores are decision support, not a substitute for a production fraud policy. Tune thresholds and validate on representative, time-appropriate data before deployment.
