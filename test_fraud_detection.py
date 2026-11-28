import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modeling import save_models, train_models
from app.plotly_views import (
    create_anomaly_figures,
    create_model_performance_figures,
    create_portfolio_figures,
    prepare_anomaly_data,
)
from app.schemas import Transaction
from app.scoring import score_transaction
from app.workbench import evaluate_threshold, inspect_dataset, score_batch
from app.visualizations import (
    create_cluster_profile_chart,
    create_cluster_visualization,
    create_dataset_dashboard,
    create_feature_signal_chart,
    create_naive_bayes_word_chart,
    create_probability_chart,
    create_risk_chart,
    create_supervised_performance_charts,
)


@pytest.fixture(scope="module")
def trained_models():
    rng = np.random.default_rng(10)
    rows = 150
    international = rng.binomial(1, 0.15, rows)
    count = rng.poisson(3, rows)
    amount = rng.uniform(5, 500, rows)
    fraud = ((international == 1) & (count > 3)) | (amount > 420)
    data = pd.DataFrame(
        {
            "amount": amount,
            "transaction_hour": rng.integers(0, 24, rows),
            "merchant_category": rng.choice(["retail", "travel", "online"], rows),
            "account_age_days": rng.integers(1, 3000, rows),
            "transactions_last_24h": count,
            "distance_from_home_km": rng.uniform(0, 200, rows),
            "is_international": international,
            "description": np.where(fraud, "suspicious online transfer", "ordinary local purchase"),
            "is_fraud": fraud.astype(int),
        }
    )
    bundle, metrics = train_models(data)
    return bundle, metrics


def test_training_includes_supervised_models_clustering_text_and_metrics(trained_models):
    bundle, metrics = trained_models

    assert bundle["logistic_regression"] is not None
    assert bundle["decision_tree"] is not None
    assert bundle["dbscan"] is not None
    assert bundle["text_model"] is not None
    assert set(bundle["evaluation"]) == {
        "y_true",
        "logistic_regression",
        "decision_tree",
        "ensemble",
        "naive_bayes",
    }
    assert bundle["evaluation"]["naive_bayes"] is not None
    assert set(metrics) == {"logistic_regression", "decision_tree", "ensemble"}
    assert all(0 <= score <= 1 for values in metrics.values() for score in values.values())


def test_scoring_returns_all_model_signals(trained_models):
    bundle, _ = trained_models
    transaction = Transaction(
        amount=475,
        transaction_hour=2,
        merchant_category="online",
        account_age_days=12,
        transactions_last_24h=8,
        distance_from_home_km=150,
        is_international=True,
        description="urgent wire transfer",
    )

    score = score_transaction(transaction, bundle)

    assert 0 <= score.logistic_regression_probability <= 1
    assert 0 <= score.decision_tree_probability <= 1
    assert 0 <= score.risk_score <= 1
    assert score.naive_bayes_probability is not None
    assert isinstance(score.dbscan_anomaly, bool)
    assert score.is_suspicious


def test_training_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="missing required columns"):
        train_models(pd.DataFrame({"amount": [1]}))


def test_matplotlib_charts_render_risk_model_signals_and_clusters(trained_models):
    bundle, _ = trained_models
    rng = np.random.default_rng(21)
    rows = 60
    international = rng.binomial(1, 0.15, rows)
    amount = rng.uniform(5, 500, rows)
    fraud = ((international == 1) & (amount > 250)).astype(int)
    reference_data = pd.DataFrame(
        {
            "amount": amount,
            "transaction_hour": rng.integers(0, 24, rows),
            "merchant_category": rng.choice(["retail", "travel", "online"], rows),
            "account_age_days": rng.integers(1, 3000, rows),
            "transactions_last_24h": rng.poisson(3, rows),
            "distance_from_home_km": rng.uniform(0, 200, rows),
            "is_international": international,
            "is_fraud": fraud,
        }
    )
    transaction = Transaction(
        amount=475,
        transaction_hour=2,
        merchant_category="online",
        account_age_days=12,
        transactions_last_24h=8,
        distance_from_home_km=150,
        is_international=True,
        description="urgent wire transfer",
    )
    score = score_transaction(transaction, bundle)

    risk_chart = create_risk_chart(score.risk_score)
    model_chart = create_probability_chart(score)
    cluster_chart, cluster_summary, cluster_count = create_cluster_visualization(
        reference_data, bundle, transaction
    )
    profile_chart = create_cluster_profile_chart(cluster_summary)
    feature_chart = create_feature_signal_chart(bundle)
    text_chart = create_naive_bayes_word_chart(bundle)
    roc_chart, pr_chart, confusion_chart, performance = create_supervised_performance_charts(
        bundle["evaluation"]
    )

    assert risk_chart.axes
    assert model_chart.axes
    assert cluster_chart.axes
    assert profile_chart.axes
    assert feature_chart.axes
    assert text_chart.axes
    assert roc_chart.axes
    assert pr_chart.axes
    assert confusion_chart.axes
    assert set(performance["Model"]) == {
        "Logistic Regression",
        "Decision Tree",
        "Probability Ensemble",
    }
    assert cluster_count >= 0
    assert {"group", "transactions", "fraud_count", "fraud_rate"}.issubset(cluster_summary.columns)

    import matplotlib.pyplot as plt

    plt.close(risk_chart)
    plt.close(model_chart)
    plt.close(cluster_chart)
    plt.close(profile_chart)
    plt.close(feature_chart)
    plt.close(text_chart)
    plt.close(roc_chart)
    plt.close(pr_chart)
    plt.close(confusion_chart)


def test_dataset_dashboard_summarizes_labeled_transactions_and_renders_charts():
    data = pd.DataFrame(
        {
            "amount": [10.0, 20.0, 100.0, 200.0],
            "transaction_hour": [1, 1, 12, 23],
            "merchant_category": ["retail", "retail", "travel", "travel"],
            "is_international": [0, 0, 1, 1],
            "is_fraud": [0, 0, 1, 0],
        }
    )

    stats, figures, category_summary = create_dataset_dashboard(data)

    assert stats == {
        "transactions": 4,
        "fraud_count": 1,
        "fraud_rate": 0.25,
        "average_amount": 82.5,
        "international_rate": 0.5,
    }
    assert set(figures) == {
        "amount_distribution",
        "hourly_activity",
        "merchant_categories",
        "international_activity",
    }
    assert all(figure.axes for figure in figures.values())
    assert set(category_summary.columns) >= {
        "merchant_category",
        "transactions",
        "fraud_count",
        "fraud_rate",
    }

    import matplotlib.pyplot as plt

    for figure in figures.values():
        plt.close(figure)


def test_dataset_dashboard_rejects_invalid_labels():
    data = pd.DataFrame(
        {
            "amount": [10.0],
            "transaction_hour": [1],
            "merchant_category": ["retail"],
            "is_international": [0],
            "is_fraud": [2],
        }
    )
    with pytest.raises(ValueError, match="fraud labels"):
        create_dataset_dashboard(data)


def test_interactive_plotly_views_cover_overview_anomalies_and_model_diagnostics(trained_models):
    bundle, _ = trained_models
    rng = np.random.default_rng(9)
    rows = 90
    international = rng.binomial(1, 0.2, rows)
    amount = rng.uniform(5, 500, rows)
    fraud = ((international == 1) & (amount > 260)).astype(int)
    data = pd.DataFrame(
        {
            "amount": amount,
            "transaction_hour": rng.integers(0, 24, rows),
            "merchant_category": rng.choice(["retail", "travel", "online"], rows),
            "account_age_days": rng.integers(1, 3000, rows),
            "transactions_last_24h": rng.poisson(3, rows),
            "distance_from_home_km": rng.uniform(0, 200, rows),
            "is_international": international,
            "description": np.where(fraud, "suspicious wire transfer", "ordinary local purchase"),
            "is_fraud": fraud,
        }
    )

    stats, overview_figures = create_portfolio_figures(data)
    anomaly_data, cluster_count = prepare_anomaly_data(data, bundle)
    anomaly_map, risk_distribution, alerts = create_anomaly_figures(anomaly_data)
    roc, precision_recall, confusion, metrics = create_model_performance_figures(bundle["evaluation"])

    assert stats["transactions"] == rows
    assert {"amount", "hourly", "categories", "channels"} == set(overview_figures)
    assert anomaly_data["cluster_id"].notna().all()
    assert cluster_count >= 0
    assert anomaly_map.data
    assert risk_distribution.data
    assert set(alerts.columns) >= {"alert_reason", "fraud_probability", "is_anomaly"}
    assert roc.data and precision_recall.data and confusion.data
    assert len(metrics) == 3


def test_batch_scoring_keeps_invalid_rows_and_scores_valid_transactions(trained_models):
    bundle, _ = trained_models
    batch = pd.DataFrame(
        {
            "amount": [25.0, -1.0],
            "transaction_hour": [12, 2],
            "merchant_category": ["retail", "online"],
            "account_age_days": [365, 14],
            "transactions_last_24h": [2, 8],
            "distance_from_home_km": [5.0, 180.0],
            "is_international": [False, True],
            "description": ["local grocery", "urgent transfer"],
        }
    )

    scored, summary = score_batch(batch, bundle)

    assert summary == {"total": 2, "scored": 1, "invalid": 1, "suspicious": 0}
    assert pd.notna(scored.loc[0, "risk_score"])
    assert pd.isna(scored.loc[1, "risk_score"])
    assert "scoring_error" in scored.columns
    assert "amount" in scored.columns
    with pytest.raises(ValueError, match="missing required columns"):
        score_batch(pd.DataFrame({"amount": [10]}), bundle)


def test_threshold_lab_reports_confusion_counts_and_metrics(trained_models):
    bundle, _ = trained_models
    evaluation = bundle["evaluation"]

    metrics, matrix = evaluate_threshold(evaluation, 0.5)

    assert matrix.sum() == len(evaluation["y_true"])
    assert metrics["true_positive"] + metrics["false_negative"] == sum(evaluation["y_true"])
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["recall"] <= 1
    assert 0 <= metrics["specificity"] <= 1
    with pytest.raises(ValueError, match="between 0 and 1"):
        evaluate_threshold(evaluation, 1.5)


def test_dataset_quality_report_finds_missing_duplicates_and_invalid_features():
    data = pd.DataFrame(
        {
            "amount": ["12.0", "not-a-number", "12.0"],
            "transaction_hour": [1, 2, 1],
            "merchant_category": ["retail", "online", "retail"],
            "account_age_days": [10, 20, 10],
            "transactions_last_24h": [1, 2, 1],
            "distance_from_home_km": [2.0, 4.0, 2.0],
            "is_international": [0, 1, 0],
            "is_fraud": [0, 1, 0],
        }
    )

    report, columns = inspect_dataset(data)

    assert report["rows"] == 3
    assert report["duplicate_rows"] == 1
    assert report["missing_required_columns"] == []
    assert report["label_counts"] == {"legitimate": 2, "fraud": 1, "invalid": 0}
    amount_quality = columns.loc[columns["column"] == "amount"].iloc[0]
    assert amount_quality["invalid_numeric"] == 1


def test_api_loads_models_and_scores_transaction(trained_models, tmp_path, monkeypatch):
    bundle, _ = trained_models
    artifact = tmp_path / "fraud_models.joblib"
    save_models(bundle, artifact)
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(artifact))

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post(
            "/score",
            json={
                "amount": 475,
                "transaction_hour": 2,
                "merchant_category": "online",
                "account_age_days": 12,
                "transactions_last_24h": 8,
                "distance_from_home_km": 150,
                "is_international": True,
                "description": "urgent wire transfer",
            },
        )
    assert response.status_code == 200
    assert response.json()["naive_bayes_probability"] is not None
