import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse

from app.modeling import load_models
from app.schemas import Transaction, TransactionScore
from app.scoring import score_transaction


@asynccontextmanager
async def lifespan(application: FastAPI):
    model_path = Path(os.environ.get("FRAUD_MODEL_PATH", "artifacts/fraud_models.joblib"))
    application.state.models = load_models(model_path)
    yield


app = FastAPI(
    title="Real-Time Fraud Detection API",
    description="Scores transactions with supervised fraud models and DBSCAN anomaly detection.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health(request: Request) -> dict[str, str]:
    if not hasattr(request.app.state, "models"):
        raise HTTPException(status_code=503, detail="Fraud models are not loaded.")
    return {"status": "ok"}


@app.post("/score", response_model=TransactionScore)
def score(request: Request, transaction: Transaction) -> TransactionScore:
    models: dict[str, Any] | None = getattr(request.app.state, "models", None)
    if models is None:
        raise HTTPException(status_code=503, detail="Fraud models are not loaded.")
    return score_transaction(transaction, models)
