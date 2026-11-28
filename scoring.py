from typing import Any

import numpy as np
import pandas as pd

from app.modeling import DBSCAN_EPS, NUMERIC_FEATURES
from app.schemas import Transaction, TransactionScore


def score_transaction(transaction: Transaction, models: dict[str, Any]) -> TransactionScore:
    row = transaction.model_dump()
    features = pd.DataFrame([{key: value for key, value in row.items() if key != "description"}])
    features["is_international"] = int(features["is_international"].iloc[0])

    logistic_probability = float(models["logistic_regression"].predict_proba(features)[0][
        list(models["logistic_regression"].classes_).index(1)
    ])
    tree_probability = float(models["decision_tree"].predict_proba(features)[0][
        list(models["decision_tree"].classes_).index(1)
    ])
    risk_score = (logistic_probability + tree_probability) / 2

    scaled = models["numeric_scaler"].transform(features[NUMERIC_FEATURES])
    core_samples = models["dbscan"].components_
    dbscan_anomaly = (
        len(core_samples) == 0
        or float(np.min(np.linalg.norm(core_samples - scaled[0], axis=1))) > DBSCAN_EPS
    )

    text_probability = None
    text_model = models["text_model"]
    if text_model is not None and row.get("description", "").strip():
        text_probability = float(
            text_model.predict_proba([row["description"]])[0][list(text_model.classes_).index(1)]
        )

    return TransactionScore(
        logistic_regression_probability=logistic_probability,
        decision_tree_probability=tree_probability,
        risk_score=risk_score,
        dbscan_anomaly=dbscan_anomaly,
        naive_bayes_probability=text_probability,
        is_suspicious=risk_score >= 0.5 or dbscan_anomaly,
    )
