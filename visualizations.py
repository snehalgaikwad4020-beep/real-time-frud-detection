from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from app.modeling import DBSCAN_EPS, DBSCAN_MIN_SAMPLES, NUMERIC_FEATURES
from app.schemas import Transaction, TransactionScore

BACKGROUND = "#101827"
TEXT_COLOR = "#e5e7eb"
MUTED_COLOR = "#94a3b8"
ACCENT_COLOR = "#38bdf8"
FRAUD_COLOR = "#fb7185"
SAFE_COLOR = "#34d399"


def create_risk_chart(risk_score: float) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(5, 3.4), facecolor=BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    color = FRAUD_COLOR if risk_score >= 0.5 else SAFE_COLOR
    axis.pie(
        [risk_score, 1 - risk_score],
        startangle=90,
        counterclock=False,
        colors=[color, "#253349"],
        wedgeprops={"width": 0.22, "edgecolor": BACKGROUND, "linewidth": 3},
    )
    axis.text(0, 0.08, f"{risk_score:.0%}", ha="center", va="center", color=TEXT_COLOR, fontsize=32, fontweight="bold")
    axis.text(0, -0.22, "FRAUD RISK", ha="center", va="center", color=MUTED_COLOR, fontsize=10)
    axis.set_title("Combined risk score", color=TEXT_COLOR, fontsize=13, loc="left", pad=12)
    axis.axis("equal")
    figure.tight_layout()
    return figure


def create_probability_chart(result: TransactionScore) -> plt.Figure:
    names = ["Logistic Regression", "Decision Tree"]
    probabilities = [
        result.logistic_regression_probability,
        result.decision_tree_probability,
    ]
    colors = [ACCENT_COLOR, "#a78bfa"]
    if result.naive_bayes_probability is not None:
        names.append("Naive Bayes · text")
        probabilities.append(result.naive_bayes_probability)
        colors.append("#fbbf24")

    figure, axis = plt.subplots(figsize=(7, 3.4), facecolor=BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    positions = np.arange(len(names))
    axis.barh(positions, probabilities, color=colors, height=0.55, zorder=2)
    axis.axvline(0.5, color="#f87171", linestyle="--", linewidth=1.4, alpha=0.9, zorder=1)
    axis.set_yticks(positions, labels=names, color=TEXT_COLOR)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.12)
    axis.set_xticks(np.linspace(0, 1, 6), labels=[f"{value:.0%}" for value in np.linspace(0, 1, 6)])
    axis.tick_params(axis="x", colors=MUTED_COLOR)
    axis.tick_params(axis="y", length=0, pad=9)
    axis.grid(axis="x", color="#334155", alpha=0.55, linewidth=0.7)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for position, probability in zip(positions, probabilities):
        axis.text(
            min(probability + 0.025, 1.015),
            position,
            f"{probability:.1%}",
            va="center",
            color=TEXT_COLOR,
            fontsize=10,
            fontweight="bold",
        )
    axis.set_title("Model signals", color=TEXT_COLOR, fontsize=13, loc="left", pad=12)
    figure.tight_layout()
    return figure


def create_supervised_performance_charts(
    evaluation: dict[str, Any],
) -> tuple[plt.Figure, plt.Figure, plt.Figure, pd.DataFrame]:
    y_true = np.asarray(evaluation["y_true"], dtype=int)
    model_names = [
        ("logistic_regression", "Logistic Regression", ACCENT_COLOR),
        ("decision_tree", "Decision Tree", "#a78bfa"),
        ("ensemble", "Probability Ensemble", "#34d399"),
    ]
    models = []
    for key, label, color in model_names:
        probabilities = np.asarray(evaluation[key], dtype=float)
        if probabilities.shape != y_true.shape:
            raise ValueError(f"Evaluation data for {label} does not match the label count.")
        models.append((label, color, probabilities))

    roc_figure, roc_axis = plt.subplots(figsize=(7, 4.2), facecolor=BACKGROUND)
    roc_axis.set_facecolor(BACKGROUND)
    pr_figure, pr_axis = plt.subplots(figsize=(7, 4.2), facecolor=BACKGROUND)
    pr_axis.set_facecolor(BACKGROUND)
    metric_rows = []
    for label, color, probabilities in models:
        false_positive, true_positive, _ = roc_curve(y_true, probabilities)
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        auc = float(roc_auc_score(y_true, probabilities))
        average_precision = float(average_precision_score(y_true, probabilities))
        roc_axis.plot(false_positive, true_positive, color=color, linewidth=2.2, label=f"{label} · AUC {auc:.3f}")
        pr_axis.plot(recall, precision, color=color, linewidth=2.2, label=f"{label} · AP {average_precision:.3f}")
        binary_predictions = probabilities >= 0.5
        metric_rows.append(
            {
                "Model": label,
                "ROC AUC": auc,
                "Average precision": average_precision,
                "Precision @ 0.50": precision_score(y_true, binary_predictions, zero_division=0),
                "Recall @ 0.50": recall_score(y_true, binary_predictions, zero_division=0),
            }
        )

    roc_axis.plot([0, 1], [0, 1], color=MUTED_COLOR, linestyle="--", linewidth=1, label="Random baseline")
    roc_axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="True positive rate")
    roc_axis.set_title("ROC curves · holdout data", color=TEXT_COLOR, loc="left")
    roc_axis.legend(frameon=False, labelcolor=TEXT_COLOR, fontsize=8, loc="lower right")

    prevalence = float(y_true.mean())
    pr_axis.axhline(prevalence, color=MUTED_COLOR, linestyle="--", linewidth=1, label=f"Fraud prevalence · {prevalence:.1%}")
    pr_axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
    pr_axis.set_title("Precision–recall curves · holdout data", color=TEXT_COLOR, loc="left")
    pr_axis.legend(frameon=False, labelcolor=TEXT_COLOR, fontsize=8, loc="best")

    for axis in (roc_axis, pr_axis):
        axis.tick_params(colors=MUTED_COLOR)
        axis.grid(color="#334155", alpha=0.45, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color("#334155")
    roc_figure.tight_layout()
    pr_figure.tight_layout()

    matrix_figure, matrix_axes = plt.subplots(
        1,
        len(models),
        figsize=(12, 3.9),
        facecolor=BACKGROUND,
        squeeze=False,
    )
    for axis, (label, _, probabilities) in zip(matrix_axes[0], models):
        axis.set_facecolor(BACKGROUND)
        matrix = confusion_matrix(y_true, probabilities >= 0.5, labels=[0, 1])
        axis.imshow(matrix, cmap="Purples", vmin=0)
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color=TEXT_COLOR,
                    fontsize=13,
                    fontweight="bold",
                )
        axis.set_xticks([0, 1], labels=["Legit", "Fraud"], color=MUTED_COLOR)
        axis.set_yticks([0, 1], labels=["Legit", "Fraud"], color=MUTED_COLOR)
        axis.set_xlabel("Predicted label", color=MUTED_COLOR)
        axis.set_ylabel("Actual label", color=MUTED_COLOR)
        axis.set_title(label, color=TEXT_COLOR, fontsize=10)
        for spine in axis.spines.values():
            spine.set_color("#334155")
    matrix_figure.suptitle("Confusion matrices · 0.50 probability threshold", color=TEXT_COLOR, fontsize=13)
    matrix_figure.tight_layout()
    return roc_figure, pr_figure, matrix_figure, pd.DataFrame(metric_rows)


def create_feature_signal_chart(models: dict[str, Any], top_n: int = 10) -> plt.Figure:
    logistic = models["logistic_regression"]
    decision_tree = models["decision_tree"]
    preprocessor = logistic.named_steps["preprocessor"]
    feature_names = np.asarray(preprocessor.get_feature_names_out(), dtype=str)
    coefficients = logistic.named_steps["classifier"].coef_[0]
    tree_importances = decision_tree.named_steps["classifier"].feature_importances_

    if len(feature_names) != len(coefficients) or len(feature_names) != len(tree_importances):
        raise ValueError("Model feature signals do not match their preprocessed feature names.")

    selected = set(np.argsort(np.abs(coefficients))[-top_n:])
    selected.update(np.argsort(tree_importances)[-top_n:])
    indices = sorted(selected, key=lambda index: max(abs(coefficients[index]), tree_importances[index]))
    labels = [feature_names[index].replace("numeric__", "").replace("categorical__", "") for index in indices]
    selected_coefficients = coefficients[indices]
    selected_importances = tree_importances[indices]

    figure, (coefficient_axis, importance_axis) = plt.subplots(
        1,
        2,
        figsize=(12, max(4.3, len(indices) * 0.34)),
        facecolor=BACKGROUND,
        gridspec_kw={"width_ratios": [1.2, 1]},
    )
    for axis in (coefficient_axis, importance_axis):
        axis.set_facecolor(BACKGROUND)
        axis.tick_params(colors=MUTED_COLOR, labelsize=8)
        axis.grid(axis="x", color="#334155", alpha=0.45, linewidth=0.7)
        axis.set_axisbelow(True)
        for spine in axis.spines.values():
            spine.set_color("#334155")

    coefficient_colors = [FRAUD_COLOR if value > 0 else ACCENT_COLOR for value in selected_coefficients]
    coefficient_axis.barh(labels, selected_coefficients, color=coefficient_colors)
    coefficient_axis.axvline(0, color=TEXT_COLOR, linewidth=0.8, alpha=0.7)
    coefficient_axis.set_title("Logistic Regression · signed coefficients", color=TEXT_COLOR, loc="left", fontsize=11)
    coefficient_axis.set_xlabel("Pushes score toward fraud  ←  →  legitimate", color=MUTED_COLOR, fontsize=8)
    importance_axis.barh(labels, selected_importances, color="#a78bfa")
    importance_axis.set_title("Decision Tree · feature importance", color=TEXT_COLOR, loc="left", fontsize=11)
    importance_axis.set_xlabel("Relative importance", color=MUTED_COLOR, fontsize=8)
    figure.suptitle("Which features influence each model?", color=TEXT_COLOR, fontsize=14, x=0.08, ha="left")
    figure.tight_layout()
    return figure


def create_naive_bayes_word_chart(models: dict[str, Any], top_n: int = 12) -> plt.Figure:
    text_model = models.get("text_model")
    if text_model is None:
        raise ValueError("No Naive Bayes text model is available.")

    vectorizer = text_model.named_steps["vectorizer"]
    classifier = text_model.named_steps["classifier"]
    class_indices = list(classifier.classes_)
    fraud_index = class_indices.index(1)
    legitimate_index = class_indices.index(0)
    evidence = classifier.feature_log_prob_[fraud_index] - classifier.feature_log_prob_[legitimate_index]
    vocabulary = vectorizer.get_feature_names_out()
    if len(vocabulary) == 0:
        raise ValueError("The Naive Bayes model has no learned text terms.")

    selected = set(np.argsort(evidence)[:top_n]) | set(np.argsort(evidence)[-top_n:])
    indices = sorted(selected, key=lambda index: evidence[index])
    labels = vocabulary[indices]
    values = evidence[indices]
    colors = [FRAUD_COLOR if value > 0 else ACCENT_COLOR for value in values]

    figure, axis = plt.subplots(figsize=(8, max(4, len(indices) * 0.34)), facecolor=BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    axis.barh(labels, values, color=colors)
    axis.axvline(0, color=TEXT_COLOR, linewidth=0.8)
    axis.set_xlabel("Log likelihood ratio  ·  positive = fraud-associated", color=MUTED_COLOR)
    axis.set_title("Naive Bayes · most discriminating text terms", color=TEXT_COLOR, loc="left", fontsize=13)
    axis.tick_params(colors=MUTED_COLOR, labelsize=8)
    axis.grid(axis="x", color="#334155", alpha=0.45, linewidth=0.7)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#334155")
    figure.tight_layout()
    return figure


def create_cluster_profile_chart(summary: pd.DataFrame) -> plt.Figure:
    required = {"group", "transactions", "fraud_rate"}
    if not required.issubset(summary.columns):
        raise ValueError("Cluster summary is missing group, transactions, or fraud_rate.")

    figure, count_axis = plt.subplots(figsize=(8, 3.8), facecolor=BACKGROUND)
    count_axis.set_facecolor(BACKGROUND)
    positions = np.arange(len(summary))
    bars = count_axis.bar(
        positions,
        summary["transactions"],
        color=["#64748b" if group == "Noise / unusual" else "#38bdf8" for group in summary["group"]],
        alpha=0.8,
        label="Transactions",
    )
    count_axis.set_xticks(positions, labels=summary["group"], rotation=20, ha="right", color=MUTED_COLOR)
    count_axis.set_ylabel("Transactions", color=MUTED_COLOR)
    count_axis.tick_params(axis="y", colors=MUTED_COLOR)
    count_axis.grid(axis="y", color="#334155", alpha=0.4, linewidth=0.7)
    count_axis.set_axisbelow(True)
    for spine in count_axis.spines.values():
        spine.set_color("#334155")
    fraud_axis = count_axis.twinx()
    fraud_axis.plot(
        positions,
        summary["fraud_rate"] * 100,
        color=FRAUD_COLOR,
        marker="o",
        linewidth=2.2,
        label="Labeled fraud share",
    )
    fraud_axis.set_ylabel("Labeled fraud share (%)", color=FRAUD_COLOR)
    fraud_axis.set_ylim(0, 105)
    fraud_axis.tick_params(axis="y", colors=FRAUD_COLOR)
    fraud_axis.spines["top"].set_visible(False)
    fraud_axis.spines["right"].set_color("#334155")
    count_axis.legend([bars, fraud_axis.lines[0]], ["Transactions", "Labeled fraud share"], frameon=False, labelcolor=TEXT_COLOR)
    count_axis.set_title("DBSCAN cluster size and fraud share", color=TEXT_COLOR, loc="left", fontsize=13)
    figure.tight_layout()
    return figure


def create_dataset_dashboard(
    reference_data: pd.DataFrame,
) -> tuple[dict[str, float | int], dict[str, plt.Figure], pd.DataFrame]:
    required_columns = {"amount", "transaction_hour", "merchant_category", "is_international", "is_fraud"}
    missing = required_columns - set(reference_data.columns)
    if missing:
        raise ValueError("Dashboard data is missing columns: " + ", ".join(sorted(missing)))
    if reference_data.empty:
        raise ValueError("Dashboard data contains no transactions.")

    data = reference_data.copy()
    data["amount"] = pd.to_numeric(data["amount"], errors="coerce")
    data["transaction_hour"] = pd.to_numeric(data["transaction_hour"], errors="coerce")
    data["is_fraud"] = pd.to_numeric(data["is_fraud"], errors="coerce")
    data["is_international"] = pd.to_numeric(data["is_international"], errors="coerce")
    if data[["amount", "transaction_hour", "is_fraud", "is_international"]].isna().any().any():
        raise ValueError("Dashboard amount, hour, fraud, and international fields must be valid numbers.")
    if (data["amount"] < 0).any() or not data["is_fraud"].isin([0, 1]).all():
        raise ValueError("Dashboard amounts cannot be negative and fraud labels must be 0 or 1.")
    if not data["transaction_hour"].between(0, 23).all():
        raise ValueError("Dashboard transaction hours must be between 0 and 23.")
    if not data["is_international"].isin([0, 1]).all():
        raise ValueError("Dashboard international values must be 0 or 1.")
    data["is_fraud"] = data["is_fraud"].astype(int)
    data["transaction_hour"] = data["transaction_hour"].astype(int)
    data["is_international"] = data["is_international"].astype(int)
    if data["merchant_category"].isna().any():
        raise ValueError("Dashboard merchant categories cannot be empty.")
    data["merchant_category"] = data["merchant_category"].astype(str)

    row_count = len(data)
    fraud_count = int(data["is_fraud"].sum())
    stats: dict[str, float | int] = {
        "transactions": row_count,
        "fraud_count": fraud_count,
        "fraud_rate": fraud_count / row_count,
        "average_amount": float(data["amount"].mean()),
        "international_rate": float(data["is_international"].mean()),
    }
    figures: dict[str, plt.Figure] = {}

    amount_figure, amount_axis = plt.subplots(figsize=(7, 3.7), facecolor=BACKGROUND)
    amount_axis.set_facecolor(BACKGROUND)
    for label, color in ((0, SAFE_COLOR), (1, FRAUD_COLOR)):
        amounts = data.loc[data["is_fraud"] == label, "amount"]
        if not amounts.empty:
            amount_axis.hist(
                np.log1p(amounts),
                bins=24,
                alpha=0.72,
                color=color,
                label="Fraud" if label else "Legitimate",
                edgecolor=BACKGROUND,
            )
    amount_axis.set_title("Transaction amount distribution", color=TEXT_COLOR, loc="left", fontsize=12)
    amount_axis.set_xlabel("Log-transformed amount · log(1 + amount)", color=MUTED_COLOR)
    amount_axis.set_ylabel("Transactions", color=MUTED_COLOR)
    amount_axis.legend(frameon=False, labelcolor=TEXT_COLOR)
    amount_axis.tick_params(colors=MUTED_COLOR)
    amount_axis.grid(axis="y", color="#334155", alpha=0.4)
    amount_axis.set_axisbelow(True)
    for spine in amount_axis.spines.values():
        spine.set_color("#334155")
    amount_figure.tight_layout()
    figures["amount_distribution"] = amount_figure

    hourly = (
        data.groupby("transaction_hour", sort=True)
        .agg(transactions=("is_fraud", "size"), fraud_count=("is_fraud", "sum"))
        .reindex(range(24), fill_value=0)
    )
    hourly["fraud_rate"] = np.divide(
        hourly["fraud_count"],
        hourly["transactions"],
        out=np.zeros(24, dtype=float),
        where=hourly["transactions"].to_numpy() > 0,
    )
    hour_figure, hour_axis = plt.subplots(figsize=(7, 3.7), facecolor=BACKGROUND)
    hour_axis.set_facecolor(BACKGROUND)
    hour_axis.bar(hourly.index, hourly["transactions"], color=ACCENT_COLOR, alpha=0.72, label="Transactions")
    hour_axis.set_xticks(range(0, 24, 2))
    hour_axis.set_xlabel("Hour of day", color=MUTED_COLOR)
    hour_axis.set_ylabel("Transactions", color=ACCENT_COLOR)
    hour_axis.tick_params(axis="x", colors=MUTED_COLOR)
    hour_axis.tick_params(axis="y", colors=ACCENT_COLOR)
    hour_axis.grid(axis="y", color="#334155", alpha=0.4)
    hour_axis.set_axisbelow(True)
    fraud_hour_axis = hour_axis.twinx()
    fraud_hour_axis.plot(
        hourly.index,
        hourly["fraud_rate"] * 100,
        color=FRAUD_COLOR,
        marker="o",
        markersize=3.5,
        linewidth=2,
        label="Fraud rate",
    )
    fraud_hour_axis.set_ylabel("Fraud rate (%)", color=FRAUD_COLOR)
    fraud_hour_axis.set_ylim(0, max(10, float(hourly["fraud_rate"].max() * 115)))
    fraud_hour_axis.tick_params(axis="y", colors=FRAUD_COLOR)
    fraud_hour_axis.spines["top"].set_visible(False)
    fraud_hour_axis.spines["right"].set_color("#334155")
    hour_axis.legend(
        [hour_axis.patches[0], fraud_hour_axis.lines[0]],
        ["Transactions", "Fraud rate"],
        frameon=False,
        labelcolor=TEXT_COLOR,
        loc="upper left",
    )
    hour_axis.set_title("Activity by hour", color=TEXT_COLOR, loc="left", fontsize=12)
    for spine in hour_axis.spines.values():
        spine.set_color("#334155")
    hour_figure.tight_layout()
    figures["hourly_activity"] = hour_figure

    category_summary = (
        data.groupby("merchant_category", sort=False)
        .agg(transactions=("is_fraud", "size"), fraud_count=("is_fraud", "sum"))
        .reset_index()
    )
    category_summary["fraud_rate"] = category_summary["fraud_count"] / category_summary["transactions"]
    category_summary = category_summary.sort_values("fraud_rate", ascending=False).head(12).sort_values(
        "fraud_rate", ascending=True
    )
    category_figure, category_axis = plt.subplots(
        figsize=(7, max(3.4, 0.38 * len(category_summary))),
        facecolor=BACKGROUND,
    )
    category_axis.set_facecolor(BACKGROUND)
    category_positions = np.arange(len(category_summary))
    category_axis.barh(
        category_positions,
        category_summary["fraud_rate"] * 100,
        color=FRAUD_COLOR,
        alpha=0.82,
        label="Fraud rate",
    )
    category_axis.set_yticks(category_positions, labels=category_summary["merchant_category"], color=TEXT_COLOR)
    category_axis.set_xlabel("Labeled fraud rate (%)", color=MUTED_COLOR)
    category_axis.set_title("Fraud rate by merchant category", color=TEXT_COLOR, loc="left", fontsize=12)
    category_axis.tick_params(axis="x", colors=MUTED_COLOR)
    category_axis.grid(axis="x", color="#334155", alpha=0.4)
    category_axis.set_axisbelow(True)
    for position, (_, row) in enumerate(category_summary.iterrows()):
        category_axis.text(
            row["fraud_rate"] * 100 + 0.4,
            position,
            f"{int(row['transactions']):,} tx · {row['fraud_rate']:.1%}",
            va="center",
            color=MUTED_COLOR,
            fontsize=8,
        )
    for spine in category_axis.spines.values():
        spine.set_color("#334155")
    category_figure.tight_layout()
    figures["merchant_categories"] = category_figure

    channel_summary = (
        data.groupby("is_international", sort=True)
        .agg(transactions=("is_fraud", "size"), fraud_count=("is_fraud", "sum"))
        .reindex([0, 1], fill_value=0)
    )
    channel_summary["fraud_rate"] = np.divide(
        channel_summary["fraud_count"],
        channel_summary["transactions"],
        out=np.zeros(len(channel_summary), dtype=float),
        where=channel_summary["transactions"].to_numpy() > 0,
    )
    channel_figure, channel_axis = plt.subplots(figsize=(6, 3.7), facecolor=BACKGROUND)
    channel_axis.set_facecolor(BACKGROUND)
    positions = np.arange(2)
    bars = channel_axis.bar(
        positions,
        channel_summary["transactions"],
        color=[ACCENT_COLOR, "#a78bfa"],
        width=0.55,
        alpha=0.8,
    )
    channel_axis.set_xticks(positions, labels=["Domestic", "International"], color=TEXT_COLOR)
    channel_axis.set_ylabel("Transactions", color=MUTED_COLOR)
    channel_axis.tick_params(axis="y", colors=MUTED_COLOR)
    channel_axis.grid(axis="y", color="#334155", alpha=0.4)
    channel_axis.set_axisbelow(True)
    fraud_channel_axis = channel_axis.twinx()
    fraud_channel_axis.plot(
        positions,
        channel_summary["fraud_rate"] * 100,
        color=FRAUD_COLOR,
        marker="D",
        linewidth=2,
        markersize=7,
    )
    fraud_channel_axis.set_ylabel("Labeled fraud rate (%)", color=FRAUD_COLOR)
    fraud_channel_axis.set_ylim(0, max(10, float(channel_summary["fraud_rate"].max() * 115)))
    fraud_channel_axis.tick_params(axis="y", colors=FRAUD_COLOR)
    fraud_channel_axis.spines["top"].set_visible(False)
    fraud_channel_axis.spines["right"].set_color("#334155")
    for bar, (_, row) in zip(bars, channel_summary.iterrows()):
        channel_axis.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(row['transactions']):,} tx",
            ha="center",
            va="bottom",
            color=TEXT_COLOR,
            fontsize=9,
        )
    channel_axis.set_title("Domestic vs international", color=TEXT_COLOR, loc="left", fontsize=12)
    for spine in channel_axis.spines.values():
        spine.set_color("#334155")
    channel_figure.tight_layout()
    figures["international_activity"] = channel_figure

    return stats, figures, category_summary.reset_index(drop=True)


def create_cluster_visualization(
    reference_data: pd.DataFrame,
    models: dict[str, Any],
    transaction: Transaction | None = None,
) -> tuple[plt.Figure, pd.DataFrame, int]:
    missing = set(NUMERIC_FEATURES + ["is_fraud"]) - set(reference_data.columns)
    if missing:
        raise ValueError(
            "Cluster visualization data is missing columns: "
            + ", ".join(sorted(missing))
        )
    if len(reference_data) < 2:
        raise ValueError("At least two reference transactions are needed for a cluster visualization.")

    numeric_features = reference_data[NUMERIC_FEATURES].copy()
    numeric_features["is_international"] = numeric_features["is_international"].astype(int)
    scaled_features = models["numeric_scaler"].transform(numeric_features)
    cluster_labels = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(scaled_features)
    projection = PCA(n_components=2).fit(scaled_features)
    coordinates = projection.transform(scaled_features)

    cluster_data = pd.DataFrame(
        {
            "cluster": cluster_labels,
            "is_fraud": pd.to_numeric(reference_data["is_fraud"], errors="raise").astype(int).to_numpy(),
        }
    )
    summary = (
        cluster_data.groupby("cluster", sort=True)
        .agg(transactions=("is_fraud", "size"), fraud_count=("is_fraud", "sum"))
        .reset_index()
    )
    summary["fraud_rate"] = summary["fraud_count"] / summary["transactions"]
    summary["group"] = summary["cluster"].map(
        lambda cluster: "Noise / unusual" if cluster == -1 else f"Cluster {cluster + 1}"
    )
    number_of_clusters = len(set(cluster_labels) - {-1})

    figure, axis = plt.subplots(figsize=(9, 5.1), facecolor=BACKGROUND)
    axis.set_facecolor(BACKGROUND)
    cluster_ids = sorted(set(cluster_labels))
    palette = plt.get_cmap("tab20", max(number_of_clusters, 1))
    handles = []
    cluster_index = 0
    for cluster_id in cluster_ids:
        mask = cluster_labels == cluster_id
        color = "#64748b" if cluster_id == -1 else palette(cluster_index)
        if cluster_id != -1:
            cluster_index += 1

        for is_fraud, marker in ((False, "o"), (True, "^")):
            subgroup = mask & (cluster_data["is_fraud"].to_numpy() == int(is_fraud))
            if not subgroup.any():
                continue
            axis.scatter(
                coordinates[subgroup, 0],
                coordinates[subgroup, 1],
                s=70 if cluster_id == -1 else 48,
                marker=marker,
                c=[color],
                alpha=0.85,
                edgecolors=FRAUD_COLOR if is_fraud else "#dbeafe",
                linewidths=1.0,
                zorder=3,
            )

        label = "Noise / unusual" if cluster_id == -1 else f"Cluster {cluster_id + 1}"
        handles.append(Patch(facecolor=color, label=label))

    if transaction is not None:
        transaction_features = pd.DataFrame(
            [
                {
                    **{key: value for key, value in transaction.model_dump().items() if key != "description"},
                    "is_international": int(transaction.is_international),
                }
            ]
        )[NUMERIC_FEATURES]
        transaction_scaled = models["numeric_scaler"].transform(transaction_features)
        transaction_coordinates = projection.transform(transaction_scaled)[0]
        axis.scatter(
            transaction_coordinates[0],
            transaction_coordinates[1],
            marker="*",
            s=300,
            c="#facc15",
            edgecolors="#fff7cc",
            linewidths=1.2,
            zorder=5,
        )
        axis.annotate(
            "Scored transaction",
            transaction_coordinates,
            xytext=(10, 11),
            textcoords="offset points",
            color="#facc15",
            fontsize=9,
            fontweight="bold",
        )
        handles.append(
            Line2D(
                [],
                [],
                marker="*",
                linestyle="",
                color="#facc15",
                markeredgecolor="#fff7cc",
                markersize=13,
                label="Scored transaction",
            )
        )

    handles.extend(
        [
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                color=TEXT_COLOR,
                label="Legitimate",
                markersize=7,
            ),
            Line2D(
                [],
                [],
                marker="^",
                linestyle="",
                color=FRAUD_COLOR,
                label="Historical fraud",
                markersize=7,
            ),
        ]
    )
    axis.set_title("Transaction behavior clusters", color=TEXT_COLOR, fontsize=14, loc="left", pad=12)
    axis.set_xlabel(f"Principal component 1 ({projection.explained_variance_ratio_[0]:.0%} variance)", color=MUTED_COLOR)
    axis.set_ylabel(f"Principal component 2 ({projection.explained_variance_ratio_[1]:.0%} variance)", color=MUTED_COLOR)
    axis.tick_params(colors=MUTED_COLOR)
    axis.grid(color="#334155", alpha=0.4, linewidth=0.7)
    for spine in axis.spines.values():
        spine.set_color("#334155")
    axis.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        frameon=False,
        labelcolor=TEXT_COLOR,
        fontsize=8,
    )
    figure.tight_layout()
    return figure, summary, number_of_clusters
