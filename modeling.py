from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import DBSCAN

NUMERIC_FEATURES = [
    "amount",
    "transaction_hour",
    "account_age_days",
    "transactions_last_24h",
    "distance_from_home_km",
    "is_international",
]
CATEGORICAL_FEATURES = ["merchant_category"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
LABEL = "is_fraud"
DBSCAN_EPS = 1.8
DBSCAN_MIN_SAMPLES = 8


def _prepare_data(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, bool]:
    missing = set(FEATURES + [LABEL]) - set(data.columns)
    if missing:
        raise ValueError(f"Training CSV is missing required columns: {', '.join(sorted(missing))}")
    if data.empty:
        raise ValueError("Training CSV contains no transactions.")

    frame = data[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[NUMERIC_FEATURES].isna().any().any():
        raise ValueError("Numeric feature columns must contain valid, non-empty numbers.")
    if not np.isfinite(frame[NUMERIC_FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Numeric feature columns must contain finite values.")
    if frame["merchant_category"].isna().any() or (frame["merchant_category"].astype(str).str.strip() == "").any():
        raise ValueError("merchant_category must be present for every transaction.")
    if (frame[["amount", "account_age_days", "transactions_last_24h", "distance_from_home_km"]] < 0).any().any():
        raise ValueError("amount, account_age_days, transactions_last_24h, and distance_from_home_km cannot be negative.")
    for column in ("transaction_hour", "account_age_days", "transactions_last_24h"):
        if not np.equal(frame[column] % 1, 0).all():
            raise ValueError(f"{column} must contain whole numbers.")
    if not frame["transaction_hour"].between(0, 23).all():
        raise ValueError("transaction_hour must be between 0 and 23.")
    if not frame["is_international"].isin([0, 1]).all():
        raise ValueError("is_international must contain only 0 or 1.")
    frame["merchant_category"] = frame["merchant_category"].astype(str)

    labels = pd.to_numeric(data[LABEL], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("is_fraud must contain only 0 (legitimate) or 1 (fraudulent).")
    labels = labels.astype(int)
    if labels.nunique() != 2 or labels.value_counts().min() < 2:
        raise ValueError("Training data must include at least two examples of each fraud label.")

    has_text = "description" in data.columns and data["description"].fillna("").astype(str).str.strip().ne("").any()
    if has_text:
        frame["description"] = data["description"].fillna("").astype(str)
    return frame, labels, bool(has_text)


def _make_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def _positive_probability(model: Any, features: pd.DataFrame) -> np.ndarray:
    class_index = list(model.classes_).index(1)
    return model.predict_proba(features)[:, class_index]


def train_models(data: pd.DataFrame) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    features, labels, has_text = _prepare_data(data)
    train_indices, test_indices = train_test_split(
        np.arange(len(features)),
        test_size=max(2, int(np.ceil(len(features) * 0.2))),
        random_state=42,
        stratify=labels,
    )
    x_train, x_test = features.iloc[train_indices], features.iloc[test_indices]
    y_train, y_test = labels.iloc[train_indices], labels.iloc[test_indices]

    logistic_regression = Pipeline(
        [
            ("preprocessor", _make_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    ).fit(x_train, y_train)
    decision_tree = Pipeline(
        [
            ("preprocessor", _make_preprocessor()),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=8,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    ).fit(x_train, y_train)

    logistic_probabilities = _positive_probability(logistic_regression, x_test)
    tree_probabilities = _positive_probability(decision_tree, x_test)
    combined_probabilities = (logistic_probabilities + tree_probabilities) / 2
    predictions = combined_probabilities >= 0.5
    metrics = {
        "logistic_regression": {
            "accuracy": float(accuracy_score(y_test, logistic_probabilities >= 0.5)),
            "precision": float(precision_score(y_test, logistic_probabilities >= 0.5, zero_division=0)),
            "recall": float(recall_score(y_test, logistic_probabilities >= 0.5, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, logistic_probabilities)),
            "average_precision": float(average_precision_score(y_test, logistic_probabilities)),
        },
        "decision_tree": {
            "accuracy": float(accuracy_score(y_test, tree_probabilities >= 0.5)),
            "precision": float(precision_score(y_test, tree_probabilities >= 0.5, zero_division=0)),
            "recall": float(recall_score(y_test, tree_probabilities >= 0.5, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, tree_probabilities)),
            "average_precision": float(average_precision_score(y_test, tree_probabilities)),
        },
        "ensemble": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision": float(precision_score(y_test, predictions, zero_division=0)),
            "recall": float(recall_score(y_test, predictions, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, combined_probabilities)),
            "average_precision": float(average_precision_score(y_test, combined_probabilities)),
        },
    }

    numeric_scaler = StandardScaler().fit(x_train[NUMERIC_FEATURES])
    scaled_numeric = numeric_scaler.transform(x_train[NUMERIC_FEATURES])
    dbscan = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit(scaled_numeric)

    text_model = None
    text_evaluation = None
    if has_text:
        text_train = x_train["description"].str.strip()
        non_empty = text_train.ne("")
        if non_empty.any() and y_train[non_empty].nunique() == 2:
            text_model = Pipeline(
                [
                    ("vectorizer", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
                    ("classifier", MultinomialNB()),
                ]
            ).fit(text_train[non_empty], y_train[non_empty])
            text_test = x_test["description"].str.strip()
            text_test_non_empty = text_test.ne("")
            if text_test_non_empty.any() and y_test[text_test_non_empty].nunique() == 2:
                text_evaluation = {
                    "y_true": y_test[text_test_non_empty].astype(int).tolist(),
                    "probabilities": _positive_probability(
                        text_model,
                        text_test[text_test_non_empty],
                    ).tolist(),
                }

    bundle: dict[str, Any] = {
        "logistic_regression": logistic_regression,
        "decision_tree": decision_tree,
        "numeric_scaler": numeric_scaler,
        "dbscan": dbscan,
        "text_model": text_model,
        "features": FEATURES,
        "evaluation": {
            "y_true": y_test.astype(int).tolist(),
            "logistic_regression": logistic_probabilities.tolist(),
            "decision_tree": tree_probabilities.tolist(),
            "ensemble": combined_probabilities.tolist(),
            "naive_bayes": text_evaluation,
        },
    }
    return bundle, metrics


def save_models(bundle: dict[str, Any], path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)


def load_models(path: str | Path) -> dict[str, Any]:
    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Train models first with `python -m app.train`."
        )
    bundle = joblib.load(model_path)
    required = {"logistic_regression", "decision_tree", "numeric_scaler", "dbscan", "text_model"}
    if not isinstance(bundle, dict) or not required.issubset(bundle):
        raise ValueError(f"Model artifact at {model_path} is invalid or incomplete.")
    return bundle
