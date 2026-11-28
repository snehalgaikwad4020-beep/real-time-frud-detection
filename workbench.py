from typing import Any

import numpy as np
import pandas as pd
from pydantic import ValidationError
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from app.modeling import FEATURES, NUMERIC_FEATURES
from app.schemas import Transaction
from app.scoring import score_transaction


def score_batch(
    data: pd.DataFrame,
    models: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, int]]:
    missing = set(FEATURES) - set(data.columns)
    if missing:
        raise ValueError("Batch CSV is missing required columns: " + ", ".join(sorted(missing)))
    if data.empty:
        raise ValueError("Batch CSV contains no transactions.")

    output = data.copy().reset_index(drop=True)
    scores: list[dict[str, Any]] = []
    for row_number, row in output.iterrows():
        transaction_values = {feature: row[feature] for feature in FEATURES}
        transaction_values["description"] = row.get("description")
        try:
            transaction = Transaction.model_validate(transaction_values)
            result = score_transaction(transaction, models)
        except (ValidationError, ValueError, TypeError) as error:
            scores.append(
                {
                    "logistic_regression_probability": None,
                    "decision_tree_probability": None,
                    "risk_score": None,
                    "dbscan_anomaly": None,
                    "naive_bayes_probability": None,
                    "is_suspicious": None,
                    "scoring_error": f"Row {row_number + 2}: {error}",
                }
            )
        else:
            scores.append(
                {
                    **result.model_dump(),
                    "scoring_error": "",
                }
            )
    scored = pd.concat([output, pd.DataFrame(scores)], axis=1)
    successful = scored["scoring_error"].eq("")
    summary = {
        "total": len(scored),
        "scored": int(successful.sum()),
        "invalid": int((~successful).sum()),
        "suspicious": int(scored.loc[successful, "is_suspicious"].sum()),
    }
    return scored, summary


def evaluate_threshold(
    evaluation: dict[str, Any],
    threshold: float,
    model_name: str = "ensemble",
) -> tuple[dict[str, float | int], np.ndarray]:
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1.")
    if model_name not in {"logistic_regression", "decision_tree", "ensemble"}:
        raise ValueError(f"Unsupported threshold model: {model_name}")
    y_true = np.asarray(evaluation["y_true"], dtype=int)
    probabilities = np.asarray(evaluation[model_name], dtype=float)
    if y_true.size == 0 or y_true.shape != probabilities.shape:
        raise ValueError("Threshold evaluation predictions must match non-empty holdout labels.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Holdout labels must contain only 0 or 1.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Holdout probabilities must be finite values between 0 and 1.")

    predicted = probabilities >= threshold
    matrix = confusion_matrix(y_true, predicted, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    specificity = float(true_negative / (true_negative + false_positive)) if true_negative + false_positive else 0.0
    metrics: dict[str, float | int] = {
        "threshold": float(threshold),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "specificity": specificity,
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
    }
    return metrics, matrix


def inspect_dataset(data: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    if data.empty:
        raise ValueError("Dataset contains no rows.")

    column_rows = []
    for column in data.columns:
        missing_count = int(data[column].isna().sum())
        row: dict[str, Any] = {
            "column": column,
            "dtype": str(data[column].dtype),
            "missing": missing_count,
            "missing_rate": missing_count / len(data),
            "distinct_values": int(data[column].nunique(dropna=True)),
            "invalid_numeric": 0,
            "invalid_rate": 0.0,
        }
        if column in NUMERIC_FEATURES or column == "is_fraud":
            numeric = pd.to_numeric(data[column], errors="coerce")
            invalid_count = int((numeric.isna() & data[column].notna()).sum())
            row["invalid_numeric"] = invalid_count
            row["invalid_rate"] = invalid_count / len(data)
        column_rows.append(row)

    missing_required = sorted(set(FEATURES + ["is_fraud"]) - set(data.columns))
    duplicate_count = int(data.duplicated().sum())
    labels: dict[str, int] = {}
    fraud_rate: float | None = None
    if "is_fraud" in data:
        parsed_labels = pd.to_numeric(data["is_fraud"], errors="coerce")
        labels = {
            "legitimate": int((parsed_labels == 0).sum()),
            "fraud": int((parsed_labels == 1).sum()),
            "invalid": int((parsed_labels.isna() | ~parsed_labels.isin([0, 1])).sum()),
        }
        if labels["invalid"] == 0:
            fraud_rate = labels["fraud"] / len(data)

    report: dict[str, Any] = {
        "rows": len(data),
        "columns": len(data.columns),
        "duplicate_rows": duplicate_count,
        "missing_required_columns": missing_required,
        "fraud_rate": fraud_rate,
        "label_counts": labels,
    }
    return report, pd.DataFrame(column_rows)
