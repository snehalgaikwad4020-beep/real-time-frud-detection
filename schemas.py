from pydantic import BaseModel, Field


class Transaction(BaseModel):
    amount: float = Field(ge=0)
    transaction_hour: int = Field(ge=0, le=23)
    merchant_category: str = Field(min_length=1)
    account_age_days: int = Field(ge=0)
    transactions_last_24h: int = Field(ge=0)
    distance_from_home_km: float = Field(ge=0)
    is_international: bool
    description: str | None = None


class TransactionScore(BaseModel):
    logistic_regression_probability: float
    decision_tree_probability: float
    risk_score: float
    dbscan_anomaly: bool
    naive_bayes_probability: float | None = None
    is_suspicious: bool
