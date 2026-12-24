"""Model inventory, evaluation, and governance for existing CommerceIQ assets."""

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.workspace import show_chart

from src.data_loader import file_version, project_root
from src.delivery_risk_prediction import (
    EVALUATION_METRICS,
    FEATURE_COLUMNS,
    MODEL_FILES as DELIVERY_MODEL_FILES,
    TEST_CONFUSION,
    load_delivery_models,
)
from src.demand_forecasting import VALIDATION_BENCHMARK, SELECTED_MODEL


NAVY = "#101D35"
BLUE = "#2563EB"
CYAN = "#0891A8"
GREEN = "#078466"
AMBER = "#CF7909"
RED = "#D13D56"
MUTED = "#64748B"
GRID = "#E8EDF4"
SENTIMENT_COLORS = {"positive": GREEN, "neutral": AMBER, "negative": RED}

BRIER_SCORES = {
    ("Logistic Regression", "Validation"): 0.228736,
    ("Random Forest", "Validation"): 0.137770,
    ("XGBoost", "Validation"): 0.197044,
    ("Logistic Regression", "Final test"): 0.179099,
    ("Random Forest", "Final test"): 0.122594,
    ("XGBoost", "Final test"): 0.173916,
}

# Values transcribed from the delivery evaluation report's capacity table.
CAPACITY_RESULTS = pd.DataFrame(
    [
        (1, "Logistic Regression", 0.1852, 0.0263, 0.0375, 0.0136),
        (1, "Random Forest", 0.0815, 0.0116, 0.0458, 0.0167),
        (1, "XGBoost", 0.1333, 0.0190, 0.0583, 0.0212),
        (2, "Logistic Regression", 0.1370, 0.0390, 0.0522, 0.0379),
        (2, "Random Forest", 0.1111, 0.0316, 0.0438, 0.0318),
        (2, "XGBoost", 0.1111, 0.0316, 0.0522, 0.0379),
        (5, "Logistic Regression", 0.0948, 0.0674, 0.0594, 0.1076),
        (5, "Random Forest", 0.1244, 0.0885, 0.0360, 0.0652),
        (5, "XGBoost", 0.0948, 0.0674, 0.0493, 0.0894),
        (10, "Logistic Regression", 0.0963, 0.1370, 0.0527, 0.1909),
        (10, "Random Forest", 0.1289, 0.1834, 0.0376, 0.1364),
        (10, "XGBoost", 0.1044, 0.1486, 0.0410, 0.1485),
    ],
    columns=[
        "Alert capacity (%)",
        "Model",
        "Validation precision",
        "Validation recall",
        "Test precision",
        "Test recall",
    ],
)

DELIVERY_CLASS_COUNTS = pd.DataFrame(
    [
        ("Training", 30_794, 29_992, 802),
        ("Validation", 13_491, 12_542, 949),
        ("Final test", 23_917, 23_257, 660),
    ],
    columns=["Partition", "Orders", "On time", "Late target"],
)

FEATURE_INTERPRETATION = {
    "Logistic Regression coefficients": pd.DataFrame(
        [
            ("Alabama", 2.050934),
            ("Pernambuco", 1.185784),
            ("Paraíba", 1.173843),
            ("Paraná", -1.398971),
            ("Minas Gerais", -1.353829),
            ("Rondônia", -1.333231),
        ],
        columns=["Customer-state indicator", "Coefficient"],
    ),
    "Logistic Regression validation permutation importance": pd.DataFrame(
        [
            ("customer_state", 0.036170),
            ("total_freight", 0.017051),
            ("average_item_price", 0.014103),
            ("average_product_weight", 0.006166),
            ("purchase_to_approval_hours", 0.004186),
        ],
        columns=["Feature", "Mean AP decrease"],
    ),
    "Random Forest impurity importance": pd.DataFrame(
        [
            ("purchase_to_approval_hours", 0.089800),
            ("average_freight", 0.089271),
            ("total_freight", 0.077027),
            ("total_order_value", 0.066803),
            ("average_product_volume", 0.066016),
        ],
        columns=["Feature", "Impurity importance"],
    ),
    "XGBoost gain importance": pd.DataFrame(
        [
            ("customer_state_MG", 0.047952),
            ("customer_state_PR", 0.034161),
            ("average_freight", 0.033700),
            ("customer_state_BA", 0.031027),
            ("customer_state_RS", 0.030430),
            ("customer_state_SP", 0.029743),
        ],
        columns=["Feature", "Gain importance"],
    ),
}

MODEL_INVENTORY = [
    {
        "name": "Logistic Regression",
        "objective": "Rank delivered orders by risk of >3-calendar-day delivery delay.",
        "algorithm": "Class-weighted logistic regression in a preprocessing pipeline.",
        "artifacts": [
            "models/delivery_delay_logistic_baseline.joblib",
            "reports/delivery_delay_model_evaluation.md",
        ],
        "status": "Saved pipeline; validation and reconstructed final-test results documented.",
        "limitation": "Modest ranking signal, low precision at the fixed 0.50 threshold, and uncalibrated scores.",
    },
    {
        "name": "Random Forest",
        "objective": "Rank delivered orders by risk of >3-calendar-day delivery delay.",
        "algorithm": "300-tree Random Forest with balanced subsampling in a preprocessing pipeline.",
        "artifacts": [
            "models/delivery_delay_random_forest.joblib",
            "reports/delivery_delay_model_evaluation.md",
        ],
        "status": "Saved pipeline; validation and reconstructed final-test results documented.",
        "limitation": "Validation top-capacity precision did not generalize to final test; feature importance is not causal.",
    },
    {
        "name": "XGBoost",
        "objective": "Rank delivered orders by risk of >3-calendar-day delivery delay.",
        "algorithm": "Class-weighted XGBoost binary classifier in a preprocessing pipeline.",
        "artifacts": [
            "models/delivery_delay_xgboost.joblib",
            "reports/delivery_delay_model_evaluation.md",
        ],
        "status": "Saved pipeline; validation and reconstructed final-test results documented.",
        "limitation": "Low test average precision and uncalibrated scores; risk is conditional on eventual delivery.",
    },
    {
        "name": "ARIMA(2,1,1)",
        "objective": "Forecast aggregate weekly product-item demand.",
        "algorithm": "ARIMA time-series model selected in notebook 13 using the saved validation comparison.",
        "artifacts": [
            "data/processed/12_week_demand_forecast.csv",
            "data/processed/demand_forecast_metrics.csv",
            "data/processed/demand_forecast_test_results.csv",
        ],
        "status": "Selected model's saved validation/test metrics, test predictions, and future forecast available.",
        "limitation": "Fitted model object and forecast confidence intervals are not persisted; future forecast is aggregate only.",
    },
    {
        "name": "Multilingual sentiment analysis",
        "objective": "Summarize historical review sentiment and associated confidence scores.",
        "algorithm": "Saved review classifications and multilingual XLM-RoBERTa for live text prediction.",
        "artifacts": [
            "data/processed/customer_sentiment_analysis.csv",
            "data/processed/sentiment_summary.csv",
            "data/processed/negative_review_keywords.csv",
        ],
        "status": "Historical labels and scores are available. Text prediction loads pretrained weights on demand.",
        "limitation": "No independent labeled accuracy evaluation is available for this review population.",
    },
    {
        "name": "RFM customer segmentation",
        "objective": "Group customers using recency, purchase frequency, and monetary value.",
        "algorithm": "Rule-based RFM segmentation; not a trained or clustered ML model.",
        "artifacts": [
            "data/processed/customer_segmentation.csv",
            "data/processed/customer_segment_analysis.csv",
        ],
        "status": "Customer-level segment assignments and saved segment profiles available.",
        "limitation": "No supervised accuracy, silhouette score, or other clustering metric is applicable.",
    },
]


def load_validation_curves():
    root = project_root()
    paths = [root / "models" / filename for filename in DELIVERY_MODEL_FILES.values()]
    paths.extend(root / "data" / "processed" / name for name in ("X_validation.joblib", "y_validation.joblib"))
    return _validation_curves(tuple(file_version(path) for path in paths))


@st.cache_data(show_spinner="Calculating validation-only delivery curves...", max_entries=1)
def _validation_curves(versions: tuple) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Derive ROC/PR curves from the saved validation cohort and fixed pipelines."""
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    root = project_root() / "data" / "processed"
    x_path, y_path = root / "X_validation.joblib", root / "y_validation.joblib"
    if not x_path.is_file() or not y_path.is_file():
        raise FileNotFoundError("Saved validation features or labels are unavailable.")
    features, labels = joblib.load(x_path), joblib.load(y_path)
    if not isinstance(features, pd.DataFrame):
        raise ValueError("Saved validation features are not a pandas DataFrame.")
    if list(features.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Saved validation feature names/order differ from the trained pipeline.")
    labels = pd.Series(labels).reset_index(drop=True)
    if len(features) != len(labels) or labels.isna().any():
        raise ValueError("Saved validation features and labels do not align.")
    if not set(labels.unique()).issubset({0, 1}) or labels.nunique() != 2:
        raise ValueError("Saved validation labels must contain both binary classes.")

    models = load_delivery_models()
    roc_rows, pr_rows, diagnostics = [], [], []
    for model_name, model in models.items():
        positive_index = list(model.classes_).index(1)
        scores = model.predict_proba(features)[:, positive_index]
        fpr, tpr, _ = roc_curve(labels, scores)
        precision, recall, _ = precision_recall_curve(labels, scores)
        ap = float(average_precision_score(labels, scores))
        auc = float(roc_auc_score(labels, scores))
        expected = EVALUATION_METRICS.loc[
            EVALUATION_METRICS["Model"].eq(model_name)
            & EVALUATION_METRICS["Partition"].eq("Validation")
        ].iloc[0]
        if not np.isclose(ap, expected["Average Precision"], atol=1e-5):
            raise ValueError(f"{model_name} validation AP does not reconcile with the evaluation report.")
        if not np.isclose(auc, expected["ROC-AUC"], atol=1e-5):
            raise ValueError(f"{model_name} validation ROC-AUC does not reconcile with the evaluation report.")
        roc_rows.extend(
            {"Model": model_name, "False positive rate": x, "True positive rate": y}
            for x, y in zip(fpr, tpr)
        )
        pr_rows.extend(
            {"Model": model_name, "Recall": x, "Precision": y}
            for x, y in zip(recall, precision)
        )
        diagnostics.append({"Model": model_name, "Validation AP": ap, "Validation ROC-AUC": auc})
    return pd.DataFrame(roc_rows), pd.DataFrame(pr_rows), pd.DataFrame(diagnostics)


def _layout(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=22, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(color="#172033"),
        xaxis_gridcolor=GRID,
        yaxis_gridcolor=GRID,
        legend_title_text="",
    )
    return fig


def _kpi(label: str, value: str, caption: str) -> str:
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-caption">{caption}</div>'
        "</div>"
    )


def _render_inventory() -> None:
    st.markdown('<div class="section-title">Model and analytical asset inventory</div>', unsafe_allow_html=True)
    root = project_root()
    for row_start in range(0, len(MODEL_INVENTORY), 2):
        columns = st.columns(2, gap="medium")
        for column, model in zip(columns, MODEL_INVENTORY[row_start : row_start + 2]):
            artifact_lines = "<br>".join(f"<code>{name}</code>" for name in model["artifacts"])
            missing_artifacts = [
                artifact
                for artifact in model["artifacts"]
                if not (root / Path(artifact)).is_file()
            ]
            status = model["status"]
            if missing_artifacts:
                status += " Missing artifact(s): " + ", ".join(missing_artifacts) + "."
            with column:
                st.markdown(
                    f"""
                    <div class="insight-card" style="min-height:220px">
                      <div class="section-title">{model['name']}</div>
                      <div class="insight-label"><b>Business objective</b><br>{model['objective']}</div>
                      <div class="insight-label"><b>Method</b><br>{model['algorithm']}</div>
                      <div class="insight-label"><b>Available artifacts</b><br>{artifact_lines}</div>
                      <div class="insight-label"><b>Evaluation status</b><br>{status}</div>
                      <div class="insight-label"><b>Limitation</b><br>{model['limitation']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
    st.caption(
        "Inventory lists what is persisted in this project. A prediction CSV, analysis output, or rule-based segment assignment is not itself a fitted model artifact."
    )


def _delivery_metric_table() -> pd.DataFrame:
    metrics = EVALUATION_METRICS.copy()
    metrics["Brier score"] = [
        BRIER_SCORES[(row.Model, row.Partition)]
        for row in metrics.itertuples(index=False)
    ]
    return metrics


def _render_delivery_evaluation() -> None:
    st.markdown('<div class="section-title">Delivery risk model evaluation</div>', unsafe_allow_html=True)
    st.caption(
        "Documented results from reports/delivery_delay_model_evaluation.md. "
        "The final-test cohort was reconstructed under the documented chronological rules and used once in that report."
    )
    metrics = _delivery_metric_table()
    validation = metrics.loc[metrics["Partition"].eq("Validation")].drop(columns="Partition")
    test = metrics.loc[metrics["Partition"].eq("Final test")].drop(columns="Partition")
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Validation results</div>', unsafe_allow_html=True)
        st.dataframe(
            validation.style.format({column: "{:.4f}" for column in validation.columns if column != "Model"}),
            width="stretch",
            hide_index=True,
        )
    with right:
        st.markdown('<div class="section-title">Reconstructed final-test results</div>', unsafe_allow_html=True)
        st.dataframe(
            test.style.format({column: "{:.4f}" for column in test.columns if column != "Model"}),
            width="stretch",
            hide_index=True,
        )

    left, right = st.columns(2, gap="medium")
    with left:
        fig = px.bar(
            metrics,
            x="Model",
            y="Average Precision",
            color="Partition",
            barmode="group",
            color_discrete_map={"Validation": CYAN, "Final test": BLUE},
            labels={"Average Precision": "Average Precision (PR ranking metric)"},
        )
        fig.add_hline(
            y=949 / 13491,
            line_dash="dot",
            line_color=CYAN,
            annotation_text="Validation prevalence",
        )
        fig.add_hline(
            y=660 / 23917,
            line_dash="dash",
            line_color=BLUE,
            annotation_text="Final-test prevalence",
        )
        _layout(fig, 360)
        show_chart(fig, width="stretch", key="eval_delivery_ap")
    with right:
        fig = px.bar(
            metrics,
            x="Model",
            y="ROC-AUC",
            color="Partition",
            barmode="group",
            color_discrete_map={"Validation": CYAN, "Final test": BLUE},
        )
        fig.add_hline(y=0.5, line_dash="dot", line_color=MUTED, annotation_text="Random ranking (0.50)")
        _layout(fig, 360)
        show_chart(fig, width="stretch", key="eval_delivery_roc_auc")
    st.caption(
        "The report provides Average Precision (AP), not trapezoidal PR-AUC; AP is shown by its documented name. "
        "Horizontal AP references are partition prevalence, the no-skill PR baseline."
    )

    st.markdown('<div class="section-title">Class imbalance</div>', unsafe_allow_html=True)
    class_data = DELIVERY_CLASS_COUNTS.melt(
        id_vars=["Partition", "Orders"],
        value_vars=["On time", "Late target"],
        var_name="Class",
        value_name="Orders in class",
    )
    class_data["Share"] = class_data["Orders in class"] / class_data["Orders"]
    fig = px.bar(
        class_data,
        x="Partition",
        y="Orders in class",
        color="Class",
        barmode="stack",
        color_discrete_map={"On time": BLUE, "Late target": RED},
        custom_data=["Share"],
    )
    fig.update_traces(
        hovertemplate="%{x}<br>%{data.name}: %{y:,} orders (%{customdata[0]:.2%})<extra></extra>"
    )
    _layout(fig, 320)
    show_chart(fig, width="stretch", key="eval_delivery_imbalance")
    st.caption(
        "Training prevalence 2.60%, validation 7.03%, final test 2.76%. Class weighting addresses training imbalance but does not ensure calibration or useful precision."
    )

    st.markdown('<div class="section-title">Threshold-0.50 final-test confusion matrices</div>', unsafe_allow_html=True)
    matrix_columns = st.columns(3, gap="medium")
    for index, (model_name, values) in enumerate(TEST_CONFUSION.items()):
        tn, fp, fn, tp = values
        matrix = np.array([[tn, fp], [fn, tp]])
        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=["Predicted on time", "Predicted late"],
                y=["Actual on time", "Actual late"],
                text=matrix,
                texttemplate="%{text:,}",
                colorscale=[[0, "#DBEAFE"], [1, BLUE]],
                showscale=False,
                hovertemplate="%{y}<br>%{x}<br>Orders: %{z:,}<extra></extra>",
            )
        )
        fig.update_layout(
            title=model_name,
            height=290,
            margin=dict(l=8, r=8, t=38, b=8),
            paper_bgcolor="white",
            plot_bgcolor="white",
        )
        show_chart(
            fig, target=matrix_columns[index],
            width="stretch",
            key=f"eval_delivery_confusion_{index}",
        )

    st.markdown('<div class="section-title">ROC and precision-recall curves</div>', unsafe_allow_html=True)
    try:
        roc_data, pr_data, diagnostics = load_validation_curves()
        roc_fig = px.line(
            roc_data,
            x="False positive rate",
            y="True positive rate",
            color="Model",
            labels={"False positive rate": "False positive rate", "True positive rate": "True positive rate"},
        )
        roc_fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Random ranking",
                line=dict(color=MUTED, dash="dash"),
            )
        )
        _layout(roc_fig)
        pr_fig = px.line(
            pr_data,
            x="Recall",
            y="Precision",
            color="Model",
        )
        pr_fig.add_hline(
            y=949 / 13491,
            line_dash="dot",
            line_color=MUTED,
            annotation_text="Validation prevalence",
        )
        _layout(pr_fig)
        curve_left, curve_right = st.columns(2, gap="medium")
        with curve_left:
            show_chart(roc_fig, width="stretch", key="eval_delivery_validation_roc_curve")
        with curve_right:
            show_chart(pr_fig, width="stretch", key="eval_delivery_validation_pr_curve")
        st.dataframe(
            diagnostics.style.format({"Validation AP": "{:.6f}", "Validation ROC-AUC": "{:.6f}"}),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Curves are newly calculated diagnostics from persisted validation features and saved pipelines; their AP/ROC-AUC reconcile with the report. "
            "Final-test curves are not recalculated because the report designates that reconstructed cohort as a one-time held-out evaluation."
        )
    except (FileNotFoundError, ValueError, OSError, ImportError) as exc:
        st.info(f"Validation ROC/PR curves are unavailable: {exc}")

    st.markdown('<div class="section-title">Validation-to-test changes</div>', unsafe_allow_html=True)
    deltas = []
    for model_name in metrics["Model"].drop_duplicates():
        val = metrics.loc[
            metrics["Model"].eq(model_name) & metrics["Partition"].eq("Validation")
        ].iloc[0]
        final = metrics.loc[
            metrics["Model"].eq(model_name) & metrics["Partition"].eq("Final test")
        ].iloc[0]
        for metric in ("Average Precision", "ROC-AUC", "Precision", "Recall", "F1", "Brier score"):
            deltas.append(
                {
                    "Model": model_name,
                    "Metric": metric,
                    "Validation": val[metric],
                    "Final test": final[metric],
                    "Test minus validation": final[metric] - val[metric],
                }
            )
    delta_frame = pd.DataFrame(deltas)
    st.dataframe(
        delta_frame.style.format(
            {column: "{:+.4f}" if column == "Test minus validation" else "{:.4f}"
             for column in ("Validation", "Final test", "Test minus validation")}
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Lower AP/ROC-AUC/precision/recall/F1 on test should be read alongside the prevalence shift; Brier score changes alone do not establish calibration."
    )

    st.markdown('<div class="section-title">Top-capacity risk ranking</div>', unsafe_allow_html=True)
    capacity = CAPACITY_RESULTS.copy()
    chart_data = capacity.melt(
        id_vars=["Alert capacity (%)", "Model"],
        value_vars=["Validation precision", "Test precision"],
        var_name="Partition",
        value_name="Precision",
    )
    chart_data["Partition"] = chart_data["Partition"].map(
        {"Validation precision": "Validation", "Test precision": "Final test"}
    )
    fig = px.line(
        chart_data,
        x="Alert capacity (%)",
        y="Precision",
        color="Model",
        line_dash="Partition",
        markers=True,
        labels={"Precision": "Precision among top-ranked orders"},
    )
    fig.update_yaxes(tickformat=".0%")
    _layout(fig, 390)
    show_chart(fig, width="stretch", key="eval_delivery_capacity")
    st.dataframe(
        capacity.style.format(
            {
                column: "{:.2%}"
                for column in capacity.columns
                if column not in ("Alert capacity (%)", "Model")
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Capacity results are report values. The test-set capacity winners differ by capacity; this table is descriptive and does not select an operating threshold."
    )

    st.markdown('<div class="section-title">Feature interpretation from the evaluation report</div>', unsafe_allow_html=True)
    importance_columns = st.columns(2, gap="medium")
    for index, (label, frame) in enumerate(FEATURE_INTERPRETATION.items()):
        with importance_columns[index % 2]:
            st.markdown(f"**{label}**")
            st.dataframe(frame, width="stretch", hide_index=True)
    st.caption(
        "These values use different methods and are not directly comparable. Coefficients and importances are associations/diagnostics, not causal effects."
    )


def _render_demand_evaluation(data: Dict[str, pd.DataFrame]) -> None:
    st.markdown('<div class="section-title">Demand forecasting evaluation</div>', unsafe_allow_html=True)
    metrics = data.get("demand_forecast_metrics")
    test = data.get("demand_forecast_test_results")
    forecast = data.get("demand_forecast")
    if metrics is None or test is None or forecast is None:
        st.info("Saved demand evaluation or forecast outputs are unavailable.")
        return
    metrics = metrics.copy()
    metrics["MAE"] = pd.to_numeric(metrics["MAE"], errors="coerce")
    metrics["RMSE"] = pd.to_numeric(metrics["RMSE"], errors="coerce")
    metrics["MAPE"] = pd.to_numeric(metrics["MAPE"], errors="coerce")
    test = test.dropna(subset=["week_start", "Actual", "Predicted"]).copy()
    if test.empty:
        st.info("Saved demand test actuals/predictions are unavailable.")
        return
    test["residual"] = test["Actual"] - test["Predicted"]
    test["absolute_percentage_error"] = (
        test["residual"].abs() / test["Actual"].replace(0, np.nan) * 100
    )
    computed = {
        "MAE": float(test["residual"].abs().mean()),
        "RMSE": float(np.sqrt(np.mean(np.square(test["residual"])))),
        "MAPE": float(test["absolute_percentage_error"].mean()),
    }
    test_metric = metrics.loc[metrics["Dataset"].astype(str).str.lower().eq("test")]
    validation_metric = metrics.loc[
        metrics["Dataset"].astype(str).str.lower().eq("validation")
    ]
    if not test_metric.empty:
        expected = test_metric.iloc[0]
        for metric in computed:
            if pd.notna(expected[metric]) and not np.isclose(
                computed[metric], expected[metric], atol=1e-4
            ):
                st.warning(
                    f"Computed saved-test {metric} differs from demand_forecast_metrics.csv; "
                    "showing the persisted metric and the diagnostic residuals separately."
                )

    if not validation_metric.empty:
        st.markdown('<div class="section-title">Saved selected-model metrics</div>', unsafe_allow_html=True)
        st.dataframe(
            metrics.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "MAPE": "{:.3f}%"}),
            width="stretch",
            hide_index=True,
        )
    baseline = VALIDATION_BENCHMARK.copy()
    selected_row = baseline.loc[baseline["Model"].eq(SELECTED_MODEL)]
    saved_validation = validation_metric.iloc[0] if not validation_metric.empty else None
    if selected_row.empty:
        st.warning(f"{SELECTED_MODEL} is not present in the saved validation comparison.")
    else:
        lowest_mae_model = baseline.sort_values("MAE", ascending=True).iloc[0]["Model"]
        row = selected_row.iloc[0]
        if saved_validation is not None and not np.isclose(
            row["MAE"], saved_validation["MAE"], atol=1e-4
        ):
            st.warning("Selected-model validation MAE does not reconcile with the comparison table.")
        st.success(
            f"{SELECTED_MODEL} is the documented selection: it has the lowest recorded validation MAE "
            f"({row['MAE']:.3f}) in the saved model comparison. Lowest-MAE entry: {lowest_mae_model}."
        )

    st.markdown('<div class="section-title">Validation comparison (MAE, RMSE, MAPE)</div>', unsafe_allow_html=True)
    st.caption(
        "Baseline comparison values are from Notebook 13 and are validation-only. Final-test metrics are persisted only for ARIMA(2,1,1); no test baselines are inferred."
    )
    st.dataframe(
        baseline.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "MAPE": "{:.3f}%"}),
        width="stretch",
        hide_index=True,
    )
    comparison_metric = st.selectbox(
        "Validation metric",
        ["MAE", "RMSE", "MAPE"],
        key="evaluation_demand_metric",
    )
    color_map = {SELECTED_MODEL: BLUE}
    for model_name in baseline["Model"]:
        color_map.setdefault(model_name, CYAN)
    fig = px.bar(
        baseline.sort_values(comparison_metric),
        x=comparison_metric,
        y="Model",
        orientation="h",
        color="Model",
        color_discrete_map=color_map,
        labels={comparison_metric: comparison_metric},
    )
    fig.update_layout(
        height=390,
        margin=dict(l=12, r=12, t=18, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_gridcolor=GRID,
        yaxis_gridcolor=GRID,
        showlegend=False,
    )
    show_chart(fig, width="stretch", key="eval_demand_comparison")

    st.markdown('<div class="section-title">Persisted held-out test actuals vs predictions</div>', unsafe_allow_html=True)
    st.caption(
        f"Only {len(test):,} saved weekly test points are available. This is separate from the saved 12-week future forecast."
    )
    actual_fig = go.Figure()
    actual_fig.add_trace(
        go.Scatter(
            x=test["week_start"],
            y=test["Actual"],
            mode="lines+markers",
            name="Actual test demand",
            line=dict(color=NAVY, width=2),
        )
    )
    actual_fig.add_trace(
        go.Scatter(
            x=test["week_start"],
            y=test["Predicted"],
            mode="lines+markers",
            name=f"{SELECTED_MODEL} prediction",
            line=dict(color=CYAN, width=2),
        )
    )
    actual_fig.update_layout(yaxis_title="Weekly items ordered", xaxis_title="Test week")
    _layout(actual_fig, 360)
    show_chart(actual_fig, width="stretch", key="eval_demand_actual_predicted")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Test residuals (actual − predicted)</div>', unsafe_allow_html=True)
        residual_fig = px.line(
            test,
            x="week_start",
            y="residual",
            markers=True,
            color_discrete_sequence=[BLUE],
            labels={"week_start": "Test week", "residual": "Residual (items)"},
        )
        residual_fig.add_hline(y=0, line_dash="dot", line_color=MUTED)
        _layout(residual_fig, 320)
        show_chart(residual_fig, width="stretch", key="eval_demand_residual_timeline")
    with right:
        st.markdown('<div class="section-title">Test residual distribution</div>', unsafe_allow_html=True)
        residual_hist = px.histogram(
            test,
            x="residual",
            nbins=10,
            color_discrete_sequence=[AMBER],
            labels={"residual": "Residual (items)", "count": "Weeks"},
        )
        _layout(residual_hist, 320)
        show_chart(residual_hist, width="stretch", key="eval_demand_residual_histogram")
    residual_kpis = st.columns(3, gap="medium")
    residual_kpis[0].metric("Computed test MAE", f"{computed['MAE']:.2f} items", "Diagnostic from saved 13-point test predictions")
    residual_kpis[1].metric("Computed test RMSE", f"{computed['RMSE']:.2f} items", "Diagnostic from saved 13-point test predictions")
    residual_kpis[2].metric("Computed test MAPE", f"{computed['MAPE']:.2f}%", "Zero actual values excluded")

    if forecast is not None and not forecast.empty:
        st.markdown('<div class="section-title">Saved future forecast (not an evaluation set)</div>', unsafe_allow_html=True)
        future = forecast.dropna(subset=["week_start", "predicted_items_ordered"])
        fig = px.line(
            future,
            x="week_start",
            y="predicted_items_ordered",
            markers=True,
            color_discrete_sequence=[BLUE],
            labels={"week_start": "Forecast week", "predicted_items_ordered": "Forecast item demand"},
        )
        _layout(fig, 310)
        show_chart(fig, width="stretch", key="eval_demand_future_forecast")
        st.caption("Future forecast points are saved outputs, not observed outcomes; no confidence intervals are available.")


def _render_sentiment_evaluation(data: Dict[str, pd.DataFrame]) -> None:
    st.markdown('<div class="section-title">Sentiment evaluation and coverage</div>', unsafe_allow_html=True)
    try:
        from src.customer_sentiment import (
            load_clean_reviews,
            load_sentiment_references,
            prepare_review_data,
        )

        raw_reviews = load_clean_reviews()
        summary, _ = load_sentiment_references()
        reviews, _, duplicate_rows = prepare_review_data(
            raw_reviews,
            data["customer_sentiment"],
            data["orders"],
            data["product_sales"],
        )
    except (FileNotFoundError, ValueError, OSError, KeyError) as exc:
        st.info(f"Sentiment evaluation artifacts are unavailable: {exc}")
        return
    sentiment_counts = (
        reviews.loc[reviews["sentiment"].isin(SENTIMENT_COLORS)]
        .groupby("sentiment")["review_id"]
        .nunique()
        .reindex(["positive", "neutral", "negative"], fill_value=0)
    )
    classified = int(sentiment_counts.sum())
    total_reviews = int(reviews["review_id"].nunique())
    comments = int(
        reviews.loc[reviews["has_written_comment"], "review_id"].nunique()
    )
    missing_comments = total_reviews - comments
    agreement = reviews.loc[reviews["sentiment_agreement"].notna(), "sentiment_agreement"]
    agreement_rate = float(agreement.astype(bool).mean()) if not agreement.empty else np.nan
    confidence_coverage = int(
        reviews.loc[reviews["sentiment_confidence"].notna(), "review_id"].nunique()
    )
    cards = st.columns(4, gap="medium")
    cards[0].markdown(_kpi("Unique reviews", f"{total_reviews:,}", "Review IDs after deduplication"), unsafe_allow_html=True)
    cards[1].markdown(_kpi("Written comments", f"{comments:,}", "Title or message is present"), unsafe_allow_html=True)
    cards[2].markdown(_kpi("Missing comments", f"{missing_comments:,}", "No title and no message"), unsafe_allow_html=True)
    cards[3].markdown(_kpi("Saved sentiment labels", f"{classified:,}", "Unique review IDs with a saved label"), unsafe_allow_html=True)
    st.caption(
        f"Saved summary rows: {int(summary['Review_Count'].sum()):,}; repeated prediction rows excluded from distinct-review totals: {duplicate_rows:,}. "
        "Missing sentiment outputs are not assigned a neutral label."
    )
    if classified:
        dist = (
            reviews.loc[reviews["sentiment"].isin(SENTIMENT_COLORS)]
            .groupby("sentiment")["review_id"]
            .nunique()
            .reindex(["positive", "neutral", "negative"], fill_value=0)
            .rename_axis("sentiment")
            .reset_index(name="reviews")
        )
        dist["share"] = dist["reviews"] / classified
        left, right = st.columns(2, gap="medium")
        with left:
            fig = px.pie(
                dist,
                names="sentiment",
                values="reviews",
                hole=0.6,
                color="sentiment",
                color_discrete_map=SENTIMENT_COLORS,
                labels={"reviews": "Unique reviews"},
            )
            fig.update_traces(
                textinfo="percent",
                hovertemplate="%{label}<br>Unique reviews: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
            _layout(fig, 330)
            show_chart(fig, width="stretch", key="eval_sentiment_distribution")
        with right:
            labeled = reviews.loc[
                reviews["sentiment"].isin(SENTIMENT_COLORS)
                & reviews["review_score"].notna()
            ]
            matrix = pd.crosstab(labeled["review_score"], labeled["sentiment"]).reindex(
                index=[1, 2, 3, 4, 5],
                columns=["positive", "neutral", "negative"],
                fill_value=0,
            )
            fig = go.Figure(
                data=go.Heatmap(
                    z=matrix.to_numpy(),
                    x=matrix.columns.tolist(),
                    y=matrix.index.tolist(),
                    text=matrix.to_numpy(),
                    texttemplate="%{text:,}",
                    colorscale=[[0, "#EFF6FF"], [1, BLUE]],
                    colorbar_title="Reviews",
                    hovertemplate="Rating: %{y}<br>Sentiment: %{x}<br>Unique reviews: %{z:,}<extra></extra>",
                )
            )
            fig.update_layout(
                height=330,
                margin=dict(l=12, r=12, t=22, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_title="Saved sentiment",
                yaxis_title="Review rating",
            )
            show_chart(fig, width="stretch", key="eval_sentiment_rating_heatmap")
    else:
        st.info("No saved classified reviews are available.")
    st.metric(
        "Rating-sentiment agreement",
        f"{agreement_rate:.1%}" if np.isfinite(agreement_rate) else "—",
        help="Dataset agreement with its rating-derived category; not independently measured classification accuracy.",
    )
    st.caption(
        f"Saved confidence values exist for {confidence_coverage:,} unique reviews. Live inference uses a separate pretrained model. Independent accuracy on these reviews has not been established."
    )


def _render_rfm_evaluation(data: Dict[str, pd.DataFrame]) -> None:
    st.markdown('<div class="section-title">RFM segmentation evaluation</div>', unsafe_allow_html=True)
    rfm, summary = data.get("customer_rfm"), data.get("customer_segment_summary")
    if rfm is None or summary is None:
        st.info("Saved customer RFM assignments or segment summaries are unavailable.")
        return
    required = {"customer_unique_id", "Recency", "Frequency", "Monetary", "Customer_Segment"}
    if not required.issubset(rfm.columns):
        st.warning("RFM feature or segment columns are incomplete.")
        return
    if rfm["customer_unique_id"].duplicated().any():
        st.warning("The saved RFM dataset contains repeated customer IDs; segment counts use distinct IDs.")
    customer_count = int(rfm["customer_unique_id"].nunique())
    summary_count = int(pd.to_numeric(summary["Customer_Count"], errors="coerce").sum())
    cards = st.columns(3, gap="medium")
    cards[0].markdown(_kpi("RFM customers", f"{customer_count:,}", "Distinct customer_unique_id values"), unsafe_allow_html=True)
    cards[1].markdown(_kpi("Saved segments", f"{rfm['Customer_Segment'].nunique():,}", "Rule-based RFM labels"), unsafe_allow_html=True)
    cards[2].markdown(_kpi("Summary coverage", f"{summary_count:,}", "Customer count summed across saved segment profiles"), unsafe_allow_html=True)
    if customer_count != summary_count:
        st.warning("RFM detail rows and segment-summary coverage do not reconcile.")

    counts = (
        rfm.groupby("Customer_Segment")["customer_unique_id"]
        .nunique()
        .sort_values(ascending=True)
        .rename("Customers")
        .reset_index()
    )
    fig = px.bar(
        counts,
        x="Customers",
        y="Customer_Segment",
        orientation="h",
        color_discrete_sequence=[BLUE],
        labels={"Customer_Segment": "Saved RFM segment"},
    )
    _layout(fig, 350)
    show_chart(fig, width="stretch", key="eval_rfm_distribution")
    profiles = summary.copy()
    available = [
        name
        for name in (
            "Customer_Segment",
            "Customer_Count",
            "Customer_Percentage",
            "Average_Recency",
            "Average_Frequency",
            "Average_Monetary",
            "Median_Monetary",
            "Total_Revenue",
            "Revenue_Percentage",
        )
        if name in profiles.columns
    ]
    st.markdown('<div class="section-title">Saved segment profiles</div>', unsafe_allow_html=True)
    formatters = {
        column: "{:,.2f}"
        for column in (
            "Customer_Percentage",
            "Revenue_Percentage",
            "Average_Recency",
            "Average_Frequency",
            "Average_Monetary",
            "Median_Monetary",
            "Total_Revenue",
        )
        if column in profiles.columns
    }
    st.dataframe(
        profiles[available].style.format(formatters),
        width="stretch",
        hide_index=True,
    )
    columns = st.columns(3, gap="medium")
    for column, metric, title, color in zip(
        columns,
        ("Average_Recency", "Average_Frequency", "Average_Monetary"),
        ("Average recency (days)", "Average orders per customer", "Average monetary value (R$)"),
        (CYAN, BLUE, GREEN),
    ):
        if metric not in profiles:
            continue
        chart = px.bar(
            profiles.sort_values(metric),
            x=metric,
            y="Customer_Segment",
            orientation="h",
            color_discrete_sequence=[color],
            labels={metric: title, "Customer_Segment": "Saved RFM segment"},
        )
        _layout(chart, 350)
        show_chart(chart, target=column, width="stretch", key=f"eval_rfm_{metric}")
    st.info(
        "RFM segments are rule-based analytical groupings, not fitted clusters or supervised predictions. "
        "No clustering scores, supervised accuracy, or model-validation metrics are claimed."
    )


def _render_governance() -> None:
    st.markdown('<div class="section-title">Model governance and readiness</div>', unsafe_allow_html=True)
    st.warning(
        "Production readiness: not established. These assets are historical analytical outputs and exploratory decision support, not validated live operating systems."
    )
    governance = [
        (
            "Delivery target and leakage control",
            "The binary target is delivered orders more than 3 normalized calendar days beyond the estimate. "
            "Prediction is at approval; actual delivery, estimate outcome, and target fields are used only for cohort/label construction. "
            "The cohort excludes cancellations and unresolved orders.",
        ),
        (
            "Chronological evaluation",
            "Train approvals run through Oct 2017, validation covers Jan–Feb 2018, and the reconstructed final test covers May–Aug 2018 "
            "with maturity cutoffs. Original final-test artifacts were not retained; reconstruction is documented and must remain a one-time holdout.",
        ),
        (
            "Class imbalance and distribution shift",
            "Late-target prevalence was 2.60% in train, 7.03% in validation, and 2.76% in test. "
            "Low prevalence reduces alert precision; geographic and temporal shifts can change ranking and alert yield.",
        ),
        (
            "Calibration",
            "No final calibration model was fit. Class weighting and Brier scores do not prove calibrated individual probabilities; delivery scores are risk-ranking outputs.",
        ),
        (
            "Demand model scope",
            "ARIMA(2,1,1) was selected by lowest validation MAE among the saved comparison. Only its test metrics and aggregate saved forecast are present; "
            "the fitted model object, category forecasts, and confidence intervals are unavailable.",
        ),
        (
            "Sentiment and RFM",
            "Historical sentiment scores do not establish independent classification accuracy for live predictions. "
            "RFM is rule-based and has no supervised or clustering score.",
        ),
        (
            "Recommended next steps",
            "Use representative current operating data, predeclare decision costs and evaluation criteria, validate prospectively, monitor by time and geography, "
            "assess calibration before interpreting probabilities, and retain separate untouched test data. Evaluate new NLP models against independent multilingual labels.",
        ),
    ]
    for title, body in governance:
        with st.expander(title, expanded=title == "Delivery target and leakage control"):
            st.write(body)


def render_model_performance(data: Dict[str, pd.DataFrame]) -> None:
    """Render the seventh CommerceIQ page without fitting or tuning models."""
    st.markdown(
        '<div class="page-eyebrow">CommerceIQ · Model Governance</div>'
        '<h1 class="page-title">Model Performance &amp; Evaluation</h1>'
        '<div class="page-subtitle">Review saved model assets, evaluation evidence, analytical outputs, and governance limitations.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Evaluation results belong to different tasks and are shown in separate sections. No model is retrained, tuned, or selected from final-test results here."
    )
    # Keep the widget value when its tab is not rendered.
    if "evaluation_demand_metric" in st.session_state:
        st.session_state["evaluation_demand_metric"] = st.session_state["evaluation_demand_metric"]
    inventory_tab, delivery_tab, demand_tab, sentiment_tab, rfm_tab, governance_tab = st.tabs(
        [
            "Model inventory",
            "Delivery risk",
            "Demand forecasting",
            "Sentiment",
            "RFM segmentation",
            "Governance",
        ],
        key="model_performance_tabs", on_change="rerun",
    )
    if inventory_tab.open:
        with inventory_tab:
            _render_inventory()
    if delivery_tab.open:
        with delivery_tab:
            _render_delivery_evaluation()
    if demand_tab.open:
        with demand_tab:
            _render_demand_evaluation(data)
    if sentiment_tab.open:
        with sentiment_tab:
            _render_sentiment_evaluation(data)
    if rfm_tab.open:
        with rfm_tab:
            _render_rfm_evaluation(data)
    if governance_tab.open:
        with governance_tab:
            _render_governance()
