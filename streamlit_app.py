from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pydantic import ValidationError

from app.modeling import FEATURES, load_models, train_models
from app.plotly_views import (
    create_anomaly_figures,
    create_feature_importance_figure,
    create_model_performance_figures,
    create_portfolio_figures,
    create_text_evidence_figure,
    prepare_anomaly_data,
)
from app.schemas import Transaction
from app.scoring import score_transaction
from app.workbench import evaluate_threshold, inspect_dataset, score_batch

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "fraud_models.joblib"
DEMO_DATA_PATH = ROOT / "data" / "demo_transactions.csv"
NAVIGATION = [
    "Overview",
    "Anomalies",
    "Score Transaction",
    "Model Insights",
    "Data Explorer",
    "Batch Scoring",
    "Threshold Lab",
    "Data Quality",
]
NAVIGATION_LABELS = {
    "Overview": "🏠 Overview",
    "Anomalies": "🚨 Anomalies",
    "Score Transaction": "🧪 Score Transaction",
    "Model Insights": "🧠 Model Insights",
    "Data Explorer": "📋 Data Explorer",
    "Batch Scoring": "📦 Batch Scoring",
    "Threshold Lab": "🎚️ Threshold Lab",
    "Data Quality": "🩺 Data Quality",
}


@st.cache_resource
def load_default_models() -> tuple[dict[str, Any], dict[str, dict[str, float]], str, pd.DataFrame]:
    if not DEMO_DATA_PATH.is_file():
        raise FileNotFoundError(
            "No reference transaction dataset was found. Include data/demo_transactions.csv "
            "or train the app with a labeled CSV."
        )
    reference_data = pd.read_csv(DEMO_DATA_PATH)
    if MODEL_PATH.is_file():
        bundle = load_models(MODEL_PATH)
        if "evaluation" in bundle:
            return bundle, {}, "saved model artifact", reference_data
        bundle, metrics = train_models(reference_data)
        return bundle, metrics, "refitted from demo data (legacy artifact refreshed)", reference_data
    bundle, metrics = train_models(reference_data)
    return bundle, metrics, "synthetic demo dataset", reference_data


def _render_transaction_form() -> None:
    st.subheader("Score a transaction")
    with st.form("transaction_form"):
        left, right = st.columns(2)
        with left:
            amount = st.number_input("Amount", min_value=0.0, value=249.99, step=10.0)
            transaction_hour = st.slider("Transaction hour", min_value=0, max_value=23, value=2)
            merchant_category = st.text_input("Merchant category", value="online")
            account_age_days = st.number_input("Account age (days)", min_value=0, value=90, step=1)
        with right:
            transactions_last_24h = st.number_input(
                "Transactions in last 24 hours", min_value=0, value=6, step=1
            )
            distance_from_home_km = st.number_input(
                "Distance from home (km)", min_value=0.0, value=180.0, step=5.0
            )
            is_international = st.checkbox("International transaction", value=True)
            description = st.text_input("Transaction description (optional)", value="urgent wire transfer")
        submitted = st.form_submit_button("Analyze transaction", type="primary")

    if submitted:
        try:
            transaction = Transaction(
                amount=amount,
                transaction_hour=transaction_hour,
                merchant_category=merchant_category,
                account_age_days=account_age_days,
                transactions_last_24h=transactions_last_24h,
                distance_from_home_km=distance_from_home_km,
                is_international=is_international,
                description=description or None,
            )
            result = score_transaction(transaction, st.session_state["fraud_models"])
        except ValidationError as error:
            st.error(f"Please check the transaction details: {error}")
        else:
            st.session_state["last_transaction"] = transaction
            st.session_state["last_score"] = result


def _render_score_result() -> None:
    if "last_score" not in st.session_state:
        st.info("Enter a transaction above and select **Analyze transaction** to see its signals.")
        return

    result = st.session_state["last_score"]
    transaction = st.session_state["last_transaction"]
    if result.is_suspicious:
        st.error("⚠️ Suspicious activity flagged — review this transaction.")
    else:
        st.success("✅ No suspicious activity flagged by the current rules.")

    risk, logistic, tree, cluster = st.columns(4)
    risk.metric("Combined fraud risk", f"{result.risk_score:.1%}")
    logistic.metric("Logistic Regression", f"{result.logistic_regression_probability:.1%}")
    tree.metric("Decision Tree", f"{result.decision_tree_probability:.1%}")
    cluster.metric("DBSCAN behavior", "Unusual" if result.dbscan_anomaly else "In cluster")

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=result.risk_score * 100,
            number={"suffix": "%", "font": {"color": "#e5e7eb", "size": 38}},
            title={"text": "Combined supervised fraud risk", "font": {"color": "#e5e7eb"}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": "#fb7185" if result.risk_score >= 0.5 else "#34d399"},
                "steps": [
                    {"range": [0, 50], "color": "#12352f"},
                    {"range": [50, 100], "color": "#3a1e32"},
                ],
                "threshold": {"line": {"color": "#fbbf24", "width": 4}, "value": 50},
            },
        )
    )
    model_names = ["Logistic Regression", "Decision Tree"]
    model_probabilities = [
        result.logistic_regression_probability,
        result.decision_tree_probability,
    ]
    if result.naive_bayes_probability is not None:
        model_names.append("Naive Bayes (text, separate signal)")
        model_probabilities.append(result.naive_bayes_probability)
    comparison = go.Figure(
        go.Bar(
            x=model_probabilities,
            y=model_names,
            orientation="h",
            marker_color=["#38bdf8", "#a78bfa", "#fbbf24"][: len(model_names)],
            text=[f"{probability:.1%}" for probability in model_probabilities],
            textposition="outside",
            hovertemplate="%{y}<br>Fraud probability: %{x:.1%}<extra></extra>",
        )
    )
    comparison.add_vline(x=0.5, line_dash="dash", line_color="#fb7185", annotation_text="50% threshold")
    comparison.update_layout(
        title="Model probability comparison",
        xaxis={"range": [0, 1.15], "tickformat": ".0%", "title": "Fraud probability"},
        template="plotly_dark",
    )
    gauge_column, model_column = st.columns([0.8, 1.2], gap="large")
    with gauge_column:
        st.plotly_chart(figure, width="stretch")
    with model_column:
        st.plotly_chart(comparison, width="stretch")
    if result.naive_bayes_probability is not None:
        st.caption("Naive Bayes text probability is displayed separately and is not part of the combined score.")

    try:
        anomaly_data, _ = prepare_anomaly_data(
            st.session_state["fraud_reference_data"],
            st.session_state["fraud_models"],
            transaction,
        )
    except (ValueError, KeyError, TypeError) as error:
        st.warning(f"Could not place this transaction on the behavior map: {error}")
    else:
        map_figure = px.scatter(
            anomaly_data,
            x="pca_1",
            y="pca_2",
            color="cluster",
            symbol="is_labeled_fraud",
            hover_data=["amount", "merchant_category", "fraud_probability", "alert_reason"],
            title="Scored transaction vs historical behavior",
            template="plotly_dark",
        )
        st.plotly_chart(map_figure, width="stretch")


def _render_overview(data: pd.DataFrame) -> None:
    st.subheader("Fraud operations overview")
    st.caption(
        f"Active data: {st.session_state['fraud_model_source']} · "
        "KPIs use supplied historical labels; charts are interactive."
    )
    try:
        stats, figures = create_portfolio_figures(data)
        anomaly_data, anomaly_cluster_count = prepare_anomaly_data(data, st.session_state["fraud_models"])
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"Could not prepare the overview dashboard: {error}")
        return

    anomaly_count = int((anomaly_data["cluster_id"] == -1).sum())
    kpis = st.columns(6)
    kpis[0].metric("Transactions", f"{stats['transactions']:,}")
    kpis[1].metric("Labeled fraud", f"{stats['fraud_count']:,}")
    kpis[2].metric("Labeled fraud rate", f"{stats['fraud_rate']:.1%}")
    kpis[3].metric("DBSCAN anomalies", f"{anomaly_count:,}")
    kpis[4].metric("Average amount", f"{stats['average_amount']:,.2f}")
    kpis[5].metric("DBSCAN clusters", f"{anomaly_cluster_count:,}")

    left, right = st.columns(2, gap="large")
    left.plotly_chart(figures["amount"], width="stretch")
    right.plotly_chart(figures["hourly"], width="stretch")
    left, right = st.columns(2, gap="large")
    left.plotly_chart(figures["categories"], width="stretch")
    right.plotly_chart(figures["channels"], width="stretch")

    if "last_score" in st.session_state:
        st.divider()
        st.subheader("Latest scored transaction")
        _render_score_result()


def _render_anomaly_lab(data: pd.DataFrame) -> None:
    st.subheader("Anomaly & unusual activity lab")
    st.caption(
        "DBSCAN marks noise points from standardized numeric behavior. "
        "Supervised alerts use the mean Logistic Regression and Decision Tree probability; "
        "these are distinct signals."
    )
    try:
        anomaly_data, cluster_count = prepare_anomaly_data(
            data,
            st.session_state["fraud_models"],
            st.session_state.get("last_transaction"),
        )
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"Could not run anomaly analysis: {error}")
        return

    reference = anomaly_data.loc[anomaly_data["is_labeled_fraud"] >= 0]
    anomalous = reference.loc[reference["cluster_id"] == -1]
    supervised_alerts = reference.loc[reference["fraud_probability"] >= 0.5]
    combined_alerts = reference.loc[reference["is_anomaly"]]
    columns = st.columns(5)
    columns[0].metric("DBSCAN groups", f"{cluster_count:,}")
    columns[1].metric("Noise points", f"{len(anomalous):,}")
    columns[2].metric("Supervised alerts", f"{len(supervised_alerts):,}")
    columns[3].metric("Unique flagged", f"{len(combined_alerts):,}")
    columns[4].metric("Labeled fraud in alerts", f"{int(combined_alerts['is_labeled_fraud'].sum()):,}")

    map_figure, probability_figure, alerts = create_anomaly_figures(anomaly_data)
    st.plotly_chart(map_figure, width="stretch")
    st.plotly_chart(probability_figure, width="stretch")
    if alerts.empty:
        st.success("No transactions meet the current DBSCAN or supervised-alert rules.")
    else:
        st.markdown("#### Flagged transactions")
        visible_columns = [
            column
            for column in [
                "alert_reason",
                "amount",
                "transaction_hour",
                "merchant_category",
                "fraud_probability",
                "cluster",
                "nearest_core_distance",
                "is_labeled_fraud",
            ]
            if column in alerts.columns
        ]
        st.dataframe(
            alerts[visible_columns].style.format(
                {"fraud_probability": "{:.1%}", "nearest_core_distance": "{:.3f}"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download flagged transactions",
            data=alerts.to_csv(index=False).encode("utf-8"),
            file_name="flagged_transactions.csv",
            mime="text/csv",
        )


def _render_model_insights(models: dict[str, Any]) -> None:
    st.subheader("Model performance & explainability")
    st.caption(
        "Holdout performance is computed on the stratified test set. "
        "Feature and text views explain model signals, not causal effects."
    )
    evaluation = models.get("evaluation")
    if not evaluation:
        st.warning("This model artifact has no saved holdout predictions. Upload labeled CSV to retrain and evaluate.")
        return
    try:
        roc, precision_recall, confusion, metrics = create_model_performance_figures(evaluation)
        feature_figure = create_feature_importance_figure(models)
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"Could not create model diagnostics: {error}")
        return

    left, right = st.columns(2, gap="large")
    left.plotly_chart(roc, width="stretch")
    right.plotly_chart(precision_recall, width="stretch")
    st.plotly_chart(confusion, width="stretch")
    st.dataframe(
        metrics.style.format(
            {
                "ROC AUC": "{:.3f}",
                "Average precision": "{:.3f}",
                "Precision @ 0.50": "{:.1%}",
                "Recall @ 0.50": "{:.1%}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.plotly_chart(feature_figure, width="stretch")
    if models.get("text_model") is None:
        st.info("Naive Bayes text signals are unavailable. Train with descriptions for both fraud labels.")
    else:
        try:
            text_figure = create_text_evidence_figure(models)
        except (ValueError, KeyError, TypeError) as error:
            st.warning(f"Could not create Naive Bayes term analysis: {error}")
        else:
            st.plotly_chart(text_figure, width="stretch")


def _render_data_explorer(data: pd.DataFrame) -> None:
    st.subheader("Transaction data explorer")
    st.caption("Filter the active reference dataset, inspect individual rows, and download the selected records.")
    filtered = data.copy()
    if "is_fraud" in filtered:
        label_options = st.selectbox("Historical label", ["All", "Legitimate", "Fraud"], key="explorer_label")
        if label_options != "All":
            label_value = 1 if label_options == "Fraud" else 0
            filtered = filtered[pd.to_numeric(filtered["is_fraud"], errors="coerce") == label_value]
    if "merchant_category" in filtered:
        categories = sorted(filtered["merchant_category"].dropna().astype(str).unique().tolist())
        selected_categories = st.multiselect(
            "Merchant categories",
            categories,
            default=categories,
            key="explorer_categories",
        )
        filtered = filtered[filtered["merchant_category"].astype(str).isin(selected_categories)]
    if "amount" in filtered and not filtered.empty:
        amount_values = pd.to_numeric(filtered["amount"], errors="coerce").dropna()
        if not amount_values.empty:
            amount_range = st.slider(
                "Amount range",
                min_value=float(amount_values.min()),
                max_value=float(amount_values.max()),
                value=(float(amount_values.min()), float(amount_values.max())),
                key="explorer_amount",
            )
            filtered = filtered[
                pd.to_numeric(filtered["amount"], errors="coerce").between(*amount_range)
            ]
    st.metric("Matching transactions", f"{len(filtered):,} / {len(data):,}")

    if {"amount", "transaction_hour", "is_fraud"}.issubset(filtered.columns) and not filtered.empty:
        chart = px.scatter(
            filtered,
            x="transaction_hour",
            y="amount",
            color=filtered["is_fraud"].astype(str).map({"0": "Legitimate", "1": "Fraud"}),
            size="transactions_last_24h" if "transactions_last_24h" in filtered else None,
            hover_data=[column for column in ["merchant_category", "account_age_days", "distance_from_home_km"] if column in filtered],
            title="Filtered transactions · amount vs transaction hour",
            labels={"color": "Historical label", "transaction_hour": "Transaction hour", "amount": "Amount"},
            template="plotly_dark",
            color_discrete_map={"Legitimate": "#38bdf8", "Fraud": "#fb7185"},
        )
        st.plotly_chart(chart, width="stretch")
    st.dataframe(filtered, hide_index=True, width="stretch")
    st.download_button(
        "Download filtered CSV",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_transactions.csv",
        mime="text/csv",
        disabled=filtered.empty,
    )
    st.caption("Required model features: " + ", ".join(FEATURES + ["is_fraud"]))


def _render_batch_scoring(models: dict[str, Any], reference_data: pd.DataFrame) -> None:
    st.subheader("Batch transaction scoring")
    st.caption(
        "Upload a transaction CSV with the model feature columns. Invalid rows are preserved with "
        "a specific scoring_error; valid rows receive the available model signals."
    )
    with st.expander("Required CSV columns"):
        st.code(", ".join(FEATURES))
        st.caption("Optional text scoring: description. Historical is_fraud is optional.")
    uploaded_file = st.file_uploader(
        "Choose a transaction CSV to score",
        type=["csv"],
        key="batch_scoring_file",
    )
    use_demo = st.checkbox(
        "Score the active reference dataset instead",
        key="batch_score_reference",
    )
    run_batch = st.button(
        "Score batch",
        type="primary",
        disabled=uploaded_file is None and not use_demo,
        key="run_batch_scoring",
    )
    if run_batch:
        try:
            batch = reference_data.copy() if use_demo else pd.read_csv(uploaded_file)
            scored_batch, summary = score_batch(batch, models)
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not score the CSV: {error}")
        else:
            st.session_state["batch_results"] = scored_batch
            st.session_state["batch_summary"] = summary
    if "batch_results" not in st.session_state:
        return

    scored = st.session_state["batch_results"]
    summary = st.session_state["batch_summary"]
    first, second, third, fourth = st.columns(4)
    first.metric("Input rows", f"{summary['total']:,}")
    second.metric("Scored successfully", f"{summary['scored']:,}")
    third.metric("Suspicious", f"{summary['suspicious']:,}")
    fourth.metric("Needs attention", f"{summary['invalid']:,}")
    if summary["invalid"]:
        st.warning(
            f"{summary['invalid']} row(s) could not be scored. Review `scoring_error`; "
            "the output preserves the original rows."
        )
    st.dataframe(scored, hide_index=True, width="stretch")
    st.download_button(
        "Download scored transactions",
        data=scored.to_csv(index=False).encode("utf-8"),
        file_name="scored_transactions.csv",
        mime="text/csv",
        key="download_batch_results",
    )


def _render_threshold_lab(models: dict[str, Any]) -> None:
    st.subheader("Fraud decision threshold lab")
    st.caption(
        "Explore how a supervised probability cutoff changes holdout precision, recall, specificity, "
        "and false-positive/false-negative counts. DBSCAN anomalies are separate."
    )
    evaluation = models.get("evaluation")
    if not evaluation:
        st.warning("This model has no saved holdout predictions. Retrain with labeled data to use this lab.")
        return

    selection, slider = st.columns([1, 2])
    with selection:
        model_name = st.selectbox(
            "Supervised model",
            ["ensemble", "logistic_regression", "decision_tree"],
            format_func={
                "ensemble": "Probability ensemble",
                "logistic_regression": "Logistic Regression",
                "decision_tree": "Decision Tree",
            }.__getitem__,
        )
    with slider:
        threshold = st.slider(
            "Fraud probability threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.01,
        )
    try:
        metrics, matrix = evaluate_threshold(evaluation, threshold, model_name)
    except (ValueError, KeyError, TypeError) as error:
        st.error(f"Could not evaluate this threshold: {error}")
        return

    columns = st.columns(4)
    columns[0].metric("Precision", f"{metrics['precision']:.1%}")
    columns[1].metric("Recall", f"{metrics['recall']:.1%}")
    columns[2].metric("Specificity", f"{metrics['specificity']:.1%}")
    columns[3].metric("F1 score", f"{metrics['f1']:.3f}")
    left, right = st.columns([1, 1.5], gap="large")
    left.subheader("Holdout confusion matrix")
    left.dataframe(
        pd.DataFrame(
            matrix,
            index=["Actual legitimate", "Actual fraud"],
            columns=["Predicted legitimate", "Predicted fraud"],
        ),
        width="stretch",
    )
    left.caption(
        f"False positives: {metrics['false_positive']:,} · "
        f"False negatives: {metrics['false_negative']:,}"
    )

    thresholds = np.linspace(0.01, 0.99, 99)
    threshold_rows = []
    for candidate in thresholds:
        candidate_metrics, _ = evaluate_threshold(evaluation, float(candidate), model_name)
        threshold_rows.append({"threshold": candidate, **candidate_metrics})
    threshold_figure = px.line(
        pd.DataFrame(threshold_rows),
        x="threshold",
        y=["precision", "recall", "specificity", "f1"],
        title="Holdout metrics across probability thresholds",
        template="plotly_dark",
    )
    threshold_figure.add_vline(
        x=threshold,
        line_color="#fbbf24",
        line_dash="dash",
        annotation_text=f"Selected: {threshold:.0%}",
    )
    threshold_figure.update_xaxes(title="Fraud probability threshold", tickformat=".0%")
    threshold_figure.update_yaxes(title="Metric value", tickformat=".0%", range=[0, 1.05])
    right.plotly_chart(threshold_figure, width="stretch")
    st.caption(
        "This lab evaluates the selected threshold on holdout predictions only; "
        "it does not change the live scoring policy."
    )


def _render_data_quality(default_data: pd.DataFrame) -> None:
    st.subheader("Dataset quality and readiness")
    st.caption(
        "Review missing values, duplicate rows, invalid numeric entries, required training columns, "
        "and fraud-label balance before training."
    )
    upload = st.file_uploader(
        "Optionally inspect a different CSV",
        type=["csv"],
        key="quality_data_file",
    )
    if upload is None:
        data = default_data
        st.info("Inspecting the currently active reference dataset.")
    else:
        try:
            data = pd.read_csv(upload)
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
            st.error(f"Could not read the selected CSV: {error}")
            return
    try:
        report, column_report = inspect_dataset(data)
    except ValueError as error:
        st.error(f"Could not inspect this dataset: {error}")
        return

    metrics = st.columns(4)
    metrics[0].metric("Rows", f"{report['rows']:,}")
    metrics[1].metric("Columns", f"{report['columns']:,}")
    metrics[2].metric("Duplicate rows", f"{report['duplicate_rows']:,}")
    label_counts = report["label_counts"]
    metrics[3].metric(
        "Fraud / legitimate",
        f"{label_counts.get('fraud', 0):,} / {label_counts.get('legitimate', 0):,}",
    )
    if report["missing_required_columns"]:
        st.error("Missing required columns: " + ", ".join(report["missing_required_columns"]))
    elif label_counts.get("invalid", 0):
        st.error(f"{label_counts['invalid']} label(s) are missing or not 0/1.")
    else:
        st.success("Required model columns and binary fraud labels are present.")
    if label_counts.get("fraud", 0) < 2 or label_counts.get("legitimate", 0) < 2:
        st.warning("Training needs at least two examples for each fraud label.")
    if report["duplicate_rows"]:
        st.warning(f"Found {report['duplicate_rows']:,} exact duplicate rows.")

    formatted = column_report.copy()
    formatted["missing_rate"] = formatted["missing_rate"].map(lambda value: f"{value:.1%}")
    formatted["invalid_rate"] = formatted["invalid_rate"].map(lambda value: f"{value:.1%}")
    st.dataframe(formatted, hide_index=True, width="stretch")
    st.download_button(
        "Download quality report",
        data=column_report.to_csv(index=False).encode("utf-8"),
        file_name="dataset_quality_report.csv",
        mime="text/csv",
        key="download_quality_report",
    )


st.set_page_config(page_title="Real-Time Fraud Detection", page_icon="🛡️", layout="wide")
st.markdown(
    """
    <style>
    .stApp { background: radial-gradient(ellipse at 15% 0%, rgba(14,116,144,.16), transparent 34%), #0b1220; }
    [data-testid="stHeader"] { background: rgba(11,18,32,.72); }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, rgba(30,41,59,.92), rgba(15,23,42,.96));
        border: 1px solid rgba(148,163,184,.16); padding: 14px 18px; border-radius: 15px;
    }
    .hero {
        padding: 22px 28px; border-radius: 18px;
        background: linear-gradient(115deg, #12334a, #18243b 62%, #32244c);
        border: 1px solid rgba(125,211,252,.18); margin-bottom: 14px;
    }
    .hero h1 { margin: 0; color: #f8fafc; font-size: 2.1rem; }
    .hero p { color: #cbd5e1; margin: 7px 0 0; }
    div[role="radiogroup"] { gap: 8px; }
    div[role="radiogroup"] label {
        background: rgba(30,41,59,.78); border: 1px solid rgba(148,163,184,.2);
        border-radius: 12px; padding: 8px 13px;
    }
    div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(100deg, #0e7490, #4f46e5);
        border-color: rgba(125,211,252,.45);
    }
    div.stButton > button[kind="primaryFormSubmit"] {
        border-radius: 10px; border: 0; background: linear-gradient(100deg, #0891b2, #6366f1);
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    """
    <div class="hero">
      <h1>🛡️ Fraud Intelligence Center</h1>
      <p>Live scoring · anomaly discovery · model diagnostics · transaction operations</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "fraud_models" not in st.session_state:
    try:
        bundle, metrics, source, reference_data = load_default_models()
    except (FileNotFoundError, ValueError, pd.errors.ParserError, OSError) as error:
        st.error(f"Could not load the default fraud models: {error}")
        st.stop()
    st.session_state["fraud_models"] = bundle
    st.session_state["fraud_metrics"] = metrics
    st.session_state["fraud_model_source"] = source
    st.session_state["fraud_reference_data"] = reference_data

with st.sidebar:
    st.subheader("Model workspace")
    st.caption(f"Active model: {st.session_state['fraud_model_source']}")
    training_file = st.file_uploader(
        "Train with labeled historical transactions",
        type=["csv"],
        help="Include the required transaction features and an is_fraud column with 0/1 labels.",
    )
    if st.button("Train models from uploaded CSV", disabled=training_file is None):
        try:
            training_data = pd.read_csv(training_file)
            trained_bundle, trained_metrics = train_models(training_data)
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Could not train models: {error}")
        else:
            st.session_state["fraud_models"] = trained_bundle
            st.session_state["fraud_metrics"] = trained_metrics
            st.session_state["fraud_model_source"] = f"uploaded dataset ({len(training_data)} rows)"
            st.session_state["fraud_reference_data"] = training_data
            st.session_state.pop("last_transaction", None)
            st.session_state.pop("last_score", None)
            st.success("Models trained successfully for this session.")
            st.rerun()
    st.caption("Demo dataset is synthetic. Upload real labeled history for meaningful results.")

active_page = st.radio(
    "Main navigation",
    NAVIGATION,
    format_func=NAVIGATION_LABELS.__getitem__,
    horizontal=True,
    label_visibility="collapsed",
    key="main_navigation",
)
reference_data = st.session_state["fraud_reference_data"]
models = st.session_state["fraud_models"]

if active_page == "Overview":
    _render_overview(reference_data)
elif active_page == "Anomalies":
    _render_anomaly_lab(reference_data)
elif active_page == "Score Transaction":
    _render_transaction_form()
    _render_score_result()
elif active_page == "Model Insights":
    _render_model_insights(models)
elif active_page == "Data Explorer":
    _render_data_explorer(reference_data)
elif active_page == "Batch Scoring":
    _render_batch_scoring(models, reference_data)
elif active_page == "Threshold Lab":
    _render_threshold_lab(models)
elif active_page == "Data Quality":
    _render_data_quality(reference_data)

st.divider()
st.caption(
    "Decision support only: validate on representative labeled data and review alerts before taking action. "
    "Unsupervised DBSCAN anomalies and supervised fraud probabilities are separate signals."
)
