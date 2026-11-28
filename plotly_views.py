from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import DBSCAN
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from app.modeling import DBSCAN_EPS, DBSCAN_MIN_SAMPLES, FEATURES, NUMERIC_FEATURES
from app.schemas import Transaction

PLOTLY_TEMPLATE = "plotly_dark"
COLORS = {
    "background": "#0b1220",
    "fraud": "#fb7185",
    "safe": "#34d399",
    "blue": "#38bdf8",
    "purple": "#a78bfa",
    "yellow": "#fbbf24",
    "muted": "#64748b",
}


def prepare_anomaly_data(
    reference_data: pd.DataFrame,
    models: dict[str, Any],
    transaction: Transaction | None = None,
) -> tuple[pd.DataFrame, int]:
    required = set(FEATURES + ["is_fraud"])
    missing = required - set(reference_data.columns)
    if missing:
        raise ValueError("Anomaly analysis is missing columns: " + ", ".join(sorted(missing)))
    if len(reference_data) < 2:
        raise ValueError("At least two transactions are required for anomaly analysis.")

    frame = reference_data[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[NUMERIC_FEATURES].isna().any().any():
        raise ValueError("Anomaly analysis requires valid numeric transaction features.")
    frame["merchant_category"] = frame["merchant_category"].astype(str)
    frame["is_international"] = frame["is_international"].astype(int)
    labels = pd.to_numeric(reference_data["is_fraud"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Anomaly analysis requires is_fraud values of 0 or 1.")

    scaled = models["numeric_scaler"].transform(frame[NUMERIC_FEATURES])
    cluster_ids = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(scaled)
    pca = PCA(n_components=2).fit(scaled)
    coordinates = pca.transform(scaled)
    logistic = models["logistic_regression"]
    tree = models["decision_tree"]
    fraud_probability = (
        logistic.predict_proba(frame)[:, list(logistic.classes_).index(1)]
        + tree.predict_proba(frame)[:, list(tree.classes_).index(1)]
    ) / 2

    core_samples = scaled[cluster_ids != -1]
    if len(core_samples):
        nearest_neighbors = NearestNeighbors(n_neighbors=1).fit(core_samples)
        nearest_core_distance = nearest_neighbors.kneighbors(scaled, return_distance=True)[0][:, 0]
    else:
        nearest_core_distance = np.full(len(frame), np.inf)

    result = reference_data.reset_index(drop=True).copy()
    result["cluster_id"] = cluster_ids
    result["cluster"] = [
        "Noise / anomaly" if cluster == -1 else f"Cluster {cluster + 1}" for cluster in cluster_ids
    ]
    result["fraud_probability"] = fraud_probability
    result["nearest_core_distance"] = nearest_core_distance
    result["pca_1"] = coordinates[:, 0]
    result["pca_2"] = coordinates[:, 1]
    result["is_labeled_fraud"] = labels.astype(int).to_numpy()
    result["is_anomaly"] = (cluster_ids == -1) | (fraud_probability >= 0.5)
    result["alert_reason"] = np.select(
        [
            (cluster_ids == -1) & (fraud_probability >= 0.5),
            cluster_ids == -1,
            fraud_probability >= 0.5,
        ],
        [
            "DBSCAN anomaly + high supervised risk",
            "DBSCAN noise point",
            "High supervised risk",
        ],
        default="",
    )

    if transaction is not None:
        transaction_row = transaction.model_dump()
        input_features = pd.DataFrame(
            [{key: transaction_row[key] for key in FEATURES}]
        )
        input_features["is_international"] = input_features["is_international"].astype(int)
        input_scaled = models["numeric_scaler"].transform(input_features[NUMERIC_FEATURES])
        input_probability = (
            logistic.predict_proba(input_features)[0][list(logistic.classes_).index(1)]
            + tree.predict_proba(input_features)[0][list(tree.classes_).index(1)]
        ) / 2
        input_distance = (
            float(nearest_neighbors.kneighbors(input_scaled, return_distance=True)[0][0, 0])
            if len(core_samples)
            else float("inf")
        )
        input_cluster = "DBSCAN anomaly" if input_distance > DBSCAN_EPS else "Nearest known behavior"
        result = pd.concat(
            [
                result,
                pd.DataFrame(
                    [
                        {
                            **transaction_row,
                            "cluster_id": -2 if input_distance > DBSCAN_EPS else -3,
                            "cluster": "Scored transaction",
                            "fraud_probability": input_probability,
                            "nearest_core_distance": input_distance,
                            "pca_1": pca.transform(input_scaled)[0, 0],
                            "pca_2": pca.transform(input_scaled)[0, 1],
                            "is_labeled_fraud": -1,
                            "is_anomaly": input_distance > DBSCAN_EPS or input_probability >= 0.5,
                            "alert_reason": input_cluster,
                        }
                    ]
                ),
            ],
            ignore_index=True,
        )
    cluster_count = len(set(cluster_ids) - {-1})
    return result, cluster_count


def create_portfolio_figures(data: pd.DataFrame) -> tuple[dict[str, int | float], dict[str, go.Figure]]:
    required = {"amount", "transaction_hour", "merchant_category", "is_international", "is_fraud"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError("Portfolio dashboard is missing columns: " + ", ".join(sorted(missing)))
    if data.empty:
        raise ValueError("Portfolio dashboard has no transactions to display.")

    frame = data.copy()
    for column in ("amount", "transaction_hour", "is_fraud", "is_international"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[list(required - {"merchant_category"})].isna().any().any():
        raise ValueError("Portfolio dashboard contains invalid numeric values.")
    if not frame["is_fraud"].isin([0, 1]).all() or not frame["is_international"].isin([0, 1]).all():
        raise ValueError("Fraud and international flags must contain only 0 or 1.")
    frame["is_fraud"] = frame["is_fraud"].astype(int)
    frame["transaction_hour"] = frame["transaction_hour"].astype(int)
    frame["merchant_category"] = frame["merchant_category"].astype(str)
    frame["Fraud label"] = frame["is_fraud"].map({0: "Legitimate", 1: "Fraud"})
    frame["Channel"] = frame["is_international"].map({0: "Domestic", 1: "International"})

    fraud_count = int(frame["is_fraud"].sum())
    stats: dict[str, int | float] = {
        "transactions": len(frame),
        "fraud_count": fraud_count,
        "fraud_rate": fraud_count / len(frame),
        "average_amount": float(frame["amount"].mean()),
        "international_rate": float(frame["is_international"].mean()),
        "anomaly_count": 0,
    }

    amount = px.histogram(
        frame,
        x="amount",
        color="Fraud label",
        nbins=28,
        marginal="box",
        barmode="overlay",
        opacity=0.78,
        color_discrete_map={"Legitimate": COLORS["blue"], "Fraud": COLORS["fraud"]},
        title="Amount distribution by label",
        template=PLOTLY_TEMPLATE,
    )
    amount.update_xaxes(title="Transaction amount")
    amount.update_yaxes(title="Transaction count")

    hourly = (
        frame.groupby("transaction_hour", as_index=False)
        .agg(transactions=("is_fraud", "size"), fraud_count=("is_fraud", "sum"))
    )
    hourly["fraud_rate"] = hourly["fraud_count"] / hourly["transactions"]
    activity = make_subplots(specs=[[{"secondary_y": True}]])
    activity.add_trace(
        go.Bar(x=hourly["transaction_hour"], y=hourly["transactions"], name="Transactions", marker_color=COLORS["blue"]),
        secondary_y=False,
    )
    activity.add_trace(
        go.Scatter(
            x=hourly["transaction_hour"],
            y=hourly["fraud_rate"],
            name="Labeled fraud rate",
            mode="lines+markers",
            line={"color": COLORS["fraud"], "width": 3},
        ),
        secondary_y=True,
    )
    activity.update_layout(title="Transaction activity by hour", template=PLOTLY_TEMPLATE, hovermode="x unified")
    activity.update_xaxes(title="Hour of day", dtick=2)
    activity.update_yaxes(title="Transactions", secondary_y=False)
    activity.update_yaxes(title="Fraud rate", tickformat=".0%", secondary_y=True)

    category = (
        frame.groupby("merchant_category", as_index=False)
        .agg(transactions=("is_fraud", "size"), fraud_count=("is_fraud", "sum"))
    )
    category["fraud_rate"] = category["fraud_count"] / category["transactions"]
    category = category.sort_values("fraud_rate", ascending=True)
    categories = px.bar(
        category,
        x="fraud_rate",
        y="merchant_category",
        orientation="h",
        color="fraud_rate",
        color_continuous_scale=["#38bdf8", "#fbbf24", "#fb7185"],
        hover_data={"transactions": True, "fraud_count": True, "fraud_rate": ":.1%"},
        title="Fraud share by merchant category",
        template=PLOTLY_TEMPLATE,
    )
    categories.update_xaxes(title="Labeled fraud rate", tickformat=".0%")
    categories.update_yaxes(title="")
    categories.update_layout(coloraxis_showscale=False)

    channels = (
        frame.groupby("Channel", as_index=False)
        .agg(transactions=("is_fraud", "size"), fraud_count=("is_fraud", "sum"))
    )
    channels["fraud_rate"] = channels["fraud_count"] / channels["transactions"]
    channel_figure = make_subplots(specs=[[{"secondary_y": True}]])
    channel_figure.add_trace(
        go.Bar(
            x=channels["Channel"],
            y=channels["transactions"],
            name="Transactions",
            marker_color=[COLORS["blue"], COLORS["purple"]],
        ),
        secondary_y=False,
    )
    channel_figure.add_trace(
        go.Scatter(
            x=channels["Channel"],
            y=channels["fraud_rate"],
            name="Labeled fraud rate",
            mode="markers+lines",
            marker={"size": 12, "color": COLORS["fraud"]},
        ),
        secondary_y=True,
    )
    channel_figure.update_layout(title="Domestic vs international", template=PLOTLY_TEMPLATE)
    channel_figure.update_yaxes(title="Transactions", secondary_y=False)
    channel_figure.update_yaxes(title="Fraud rate", tickformat=".0%", secondary_y=True)

    return stats, {
        "amount": amount,
        "hourly": activity,
        "categories": categories,
        "channels": channel_figure,
    }


def create_model_performance_figures(
    evaluation: dict[str, Any],
) -> tuple[go.Figure, go.Figure, go.Figure, pd.DataFrame]:
    y_true = np.asarray(evaluation["y_true"], dtype=int)
    model_specs = [
        ("logistic_regression", "Logistic Regression", COLORS["blue"]),
        ("decision_tree", "Decision Tree", COLORS["purple"]),
        ("ensemble", "Probability Ensemble", COLORS["safe"]),
    ]
    roc = go.Figure()
    pr = go.Figure()
    matrices = make_subplots(
        rows=1,
        cols=len(model_specs),
        subplot_titles=[spec[1] for spec in model_specs],
        horizontal_spacing=0.12,
    )
    metric_rows = []
    for column, (key, name, color) in enumerate(model_specs, start=1):
        probabilities = np.asarray(evaluation[key], dtype=float)
        if probabilities.shape != y_true.shape:
            raise ValueError(f"Evaluation predictions for {name} do not match the label count.")
        false_positive, true_positive, _ = roc_curve(y_true, probabilities)
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        auc = float(roc_auc_score(y_true, probabilities))
        average_precision = float(average_precision_score(y_true, probabilities))
        roc.add_trace(
            go.Scatter(
                x=false_positive,
                y=true_positive,
                mode="lines",
                name=f"{name} · AUC {auc:.3f}",
                line={"color": color, "width": 3},
            )
        )
        pr.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=f"{name} · AP {average_precision:.3f}",
                line={"color": color, "width": 3},
            )
        )
        binary = probabilities >= 0.5
        metric_rows.append(
            {
                "Model": name,
                "ROC AUC": auc,
                "Average precision": average_precision,
                "Precision @ 0.50": precision_score(y_true, binary, zero_division=0),
                "Recall @ 0.50": recall_score(y_true, binary, zero_division=0),
            }
        )
        matrix = confusion_matrix(y_true, binary, labels=[0, 1])
        matrices.add_trace(
            go.Heatmap(
                z=matrix,
                x=["Predicted legitimate", "Predicted fraud"],
                y=["Actual legitimate", "Actual fraud"],
                text=matrix,
                texttemplate="%{text}",
                colorscale="Purples",
                showscale=column == len(model_specs),
                name=name,
            ),
            row=1,
            col=column,
        )

    roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random baseline",
            line={"color": COLORS["muted"], "dash": "dash"},
        )
    )
    roc.update_layout(
        title="ROC curves · holdout data",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
        template=PLOTLY_TEMPLATE,
    )
    pr.add_hline(
        y=float(y_true.mean()),
        line_dash="dash",
        line_color=COLORS["muted"],
        annotation_text=f"Fraud prevalence · {y_true.mean():.1%}",
    )
    pr.update_layout(
        title="Precision–recall curves · holdout data",
        xaxis_title="Recall",
        yaxis_title="Precision",
        template=PLOTLY_TEMPLATE,
    )
    matrices.update_layout(
        title="Confusion matrices · threshold 0.50",
        template=PLOTLY_TEMPLATE,
        height=380,
    )
    return roc, pr, matrices, pd.DataFrame(metric_rows)


def create_feature_importance_figure(models: dict[str, Any], top_n: int = 12) -> go.Figure:
    logistic = models["logistic_regression"]
    tree = models["decision_tree"]
    feature_names = np.asarray(
        logistic.named_steps["preprocessor"].get_feature_names_out(),
        dtype=str,
    )
    coefficients = logistic.named_steps["classifier"].coef_[0]
    importances = tree.named_steps["classifier"].feature_importances_
    if len(feature_names) != len(coefficients) or len(feature_names) != len(importances):
        raise ValueError("Feature names do not match fitted model dimensions.")
    selected = set(np.argsort(np.abs(coefficients))[-top_n:])
    selected.update(np.argsort(importances)[-top_n:])
    indices = sorted(selected, key=lambda index: max(abs(coefficients[index]), importances[index]))
    names = [
        feature_names[index].replace("numeric__", "").replace("categorical__", "")
        for index in indices
    ]
    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Logistic Regression · signed coefficient", "Decision Tree · importance"],
        horizontal_spacing=0.18,
    )
    figure.add_trace(
        go.Bar(
            x=coefficients[indices],
            y=names,
            orientation="h",
            marker_color=[COLORS["fraud"] if value > 0 else COLORS["blue"] for value in coefficients[indices]],
            name="Coefficient",
            hovertemplate="%{y}<br>Coefficient: %{x:.3f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=importances[indices],
            y=names,
            orientation="h",
            marker_color=COLORS["purple"],
            name="Importance",
            hovertemplate="%{y}<br>Importance: %{x:.3f}<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.add_vline(x=0, line_color="#e5e7eb", line_width=1, row=1, col=1)
    figure.update_layout(
        title="Model feature signals · not causal effects",
        template=PLOTLY_TEMPLATE,
        height=max(480, len(names) * 32),
        showlegend=False,
    )
    return figure


def create_text_evidence_figure(models: dict[str, Any], top_n: int = 12) -> go.Figure:
    text_model = models.get("text_model")
    if text_model is None:
        raise ValueError("Naive Bayes text model is not available.")
    vectorizer = text_model.named_steps["vectorizer"]
    classifier = text_model.named_steps["classifier"]
    classes = list(classifier.classes_)
    fraud = classes.index(1)
    legitimate = classes.index(0)
    values = classifier.feature_log_prob_[fraud] - classifier.feature_log_prob_[legitimate]
    terms = vectorizer.get_feature_names_out()
    if len(terms) == 0:
        raise ValueError("Naive Bayes model has no learned text terms.")
    indices = set(np.argsort(values)[:top_n]) | set(np.argsort(values)[-top_n:])
    indices = sorted(indices, key=lambda index: values[index])
    figure = go.Figure(
        go.Bar(
            x=values[list(indices)],
            y=terms[list(indices)],
            orientation="h",
            marker_color=[COLORS["fraud"] if value > 0 else COLORS["blue"] for value in values[list(indices)]],
            hovertemplate="%{y}<br>Log likelihood ratio: %{x:.3f}<extra></extra>",
        )
    )
    figure.add_vline(x=0, line_color="#e5e7eb", line_width=1)
    figure.update_layout(
        title="Naive Bayes · text evidence (positive leans toward fraud)",
        xaxis_title="Log likelihood ratio",
        yaxis_title="Learned terms",
        template=PLOTLY_TEMPLATE,
        height=max(450, len(indices) * 30),
    )
    return figure


def create_anomaly_figures(anomaly_data: pd.DataFrame) -> tuple[go.Figure, go.Figure, pd.DataFrame]:
    labeled = anomaly_data.copy()
    labeled["marker"] = labeled["is_labeled_fraud"].map(
        {-1: "Scored transaction", 0: "Legitimate label", 1: "Fraud label"}
    )
    plot = px.scatter(
        labeled,
        x="pca_1",
        y="pca_2",
        color="cluster",
        symbol="marker",
        size="fraud_probability",
        size_max=18,
        hover_data={
            "amount": ":.2f",
            "merchant_category": True,
            "fraud_probability": ":.1%",
            "nearest_core_distance": ":.3f",
            "alert_reason": True,
            "pca_1": False,
            "pca_2": False,
            "cluster_id": False,
            "is_anomaly": True,
        },
        title="DBSCAN behavior map · PCA projection",
        template=PLOTLY_TEMPLATE,
        color_discrete_sequence=px.colors.qualitative.Safe,
    )
    plot.update_layout(
        xaxis_title="Principal component 1",
        yaxis_title="Principal component 2",
        legend_title="DBSCAN group / label",
    )

    probabilities = px.histogram(
        labeled.loc[labeled["is_labeled_fraud"] >= 0],
        x="fraud_probability",
        color="is_labeled_fraud",
        nbins=24,
        barmode="overlay",
        opacity=0.78,
        color_discrete_map={0: COLORS["blue"], 1: COLORS["fraud"]},
        labels={"fraud_probability": "Supervised fraud probability", "is_labeled_fraud": "Actual label"},
        title="Supervised risk vs historical labels",
        template=PLOTLY_TEMPLATE,
    )
    probabilities.update_xaxes(tickformat=".0%")

    anomalies = labeled.loc[labeled["is_anomaly"]].sort_values(
        ["fraud_probability", "nearest_core_distance"],
        ascending=[False, False],
    )
    return plot, probabilities, anomalies
