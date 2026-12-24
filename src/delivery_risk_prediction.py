"""Historical delivery analytics and saved-model delivery-risk decision support."""

from datetime import date
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.workspace import show_chart

from src.data_loader import file_version, project_root


NAVY = "#101D35"
BLUE = "#2563EB"
CYAN = "#0891A8"
GREEN = "#078466"
AMBER = "#CF7909"
RED = "#D13D56"
MUTED = "#64748B"
GRID = "#E8EDF4"
DEFAULT_THRESHOLD = 0.50

MODEL_FILES = {
    "Logistic Regression": "delivery_delay_logistic_baseline.joblib",
    "Random Forest": "delivery_delay_random_forest.joblib",
    "XGBoost": "delivery_delay_xgboost.joblib",
}

FEATURE_COLUMNS = (
    "approval_hour",
    "approval_day_of_week",
    "approval_month",
    "approval_is_weekend",
    "purchase_to_approval_hours",
    "item_count",
    "unique_product_count",
    "unique_seller_count",
    "total_price",
    "total_freight",
    "total_order_value",
    "average_item_price",
    "average_freight",
    "unique_category_count",
    "total_product_weight",
    "average_product_weight",
    "average_product_volume",
    "missing_product_measurements",
    "customer_state",
    "seller_state_count",
    "same_state_seller_fraction",
)
CATEGORICAL_COLUMNS = ("customer_state",)
INTEGER_COLUMNS = (
    "approval_hour",
    "approval_day_of_week",
    "approval_month",
    "approval_is_weekend",
    "item_count",
    "unique_product_count",
    "unique_seller_count",
    "unique_category_count",
    "missing_product_measurements",
    "seller_state_count",
)
NON_NEGATIVE_COLUMNS = tuple(
    column
    for column in FEATURE_COLUMNS
    if column not in CATEGORICAL_COLUMNS
    and column
    not in ("approval_day_of_week", "approval_month", "same_state_seller_fraction")
)

# Results transcribed from the saved evaluation report. The confusion matrices
# and threshold metrics are specifically for the documented 0.50 threshold.
EVALUATION_METRICS = pd.DataFrame(
    [
        ("Logistic Regression", "Validation", 0.107323, 0.625435, 0.112500, 0.578504, 0.188369),
        ("Random Forest", "Validation", 0.101175, 0.611350, 0.124294, 0.092729, 0.106216),
        ("XGBoost", "Validation", 0.096036, 0.606117, 0.105015, 0.445732, 0.169982),
        ("Logistic Regression", "Final test", 0.040040, 0.576473, 0.043961, 0.306061, 0.076879),
        ("Random Forest", "Final test", 0.033102, 0.551605, 0.039666, 0.057576, 0.046972),
        ("XGBoost", "Final test", 0.034838, 0.555953, 0.033871, 0.286364, 0.060577),
    ],
    columns=[
        "Model",
        "Partition",
        "Average Precision",
        "ROC-AUC",
        "Precision",
        "Recall",
        "F1",
    ],
)
TEST_CONFUSION = {
    "Logistic Regression": (18864, 4393, 458, 202),
    "Random Forest": (22337, 920, 622, 38),
    "XGBoost": (17866, 5391, 471, 189),
}


def validate_feature_frame(
    frame: pd.DataFrame,
    expected_columns: Iterable[str] = FEATURE_COLUMNS,
) -> pd.DataFrame:
    """Validate batch inference columns and values, preserving the model schema."""
    expected = list(expected_columns)
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
        raise ValueError(f"CSV has duplicate column names: {', '.join(duplicates)}.")

    provided = list(frame.columns)
    has_order_id = provided[:1] == ["order_id"]
    feature_columns = provided[1:] if has_order_id else provided
    if feature_columns != expected:
        missing = [column for column in expected if column not in feature_columns]
        extra = [column for column in feature_columns if column not in expected]
        details = []
        if missing:
            details.append(f"missing: {', '.join(missing)}")
        if extra:
            details.append(f"unexpected: {', '.join(extra)}")
        if not missing and not extra:
            details.append("feature columns are not in the saved model order")
        raise ValueError(
            "The CSV must contain the exact 21 training features in the saved order"
            + (f" ({'; '.join(details)})." if details else ".")
        )
    if frame.empty:
        raise ValueError("The CSV contains no orders to score.")

    features = frame.loc[:, expected].copy()
    if features.isna().any(axis=None):
        counts = features.isna().sum()
        missing = counts[counts.gt(0)]
        details = ", ".join(f"{name}: {count}" for name, count in missing.items())
        raise ValueError(f"Missing feature values must be supplied before scoring ({details}).")

    if not pd.api.types.is_string_dtype(features["customer_state"].dtype):
        raise ValueError("customer_state must contain text state codes.")
    if features["customer_state"].astype(str).str.strip().eq("").any():
        raise ValueError("customer_state cannot contain blank values.")

    for column in expected:
        if column in CATEGORICAL_COLUMNS:
            continue
        if not pd.api.types.is_numeric_dtype(features[column].dtype) or pd.api.types.is_bool_dtype(
            features[column].dtype
        ):
            raise ValueError(f"{column} must be a numeric column.")
        values = features[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{column} contains a non-finite value.")
        if column in INTEGER_COLUMNS and not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{column} must contain whole-number values.")

    ranges = {
        "approval_hour": (0, 23),
        "approval_day_of_week": (0, 6),
        "approval_month": (1, 12),
        "approval_is_weekend": (0, 1),
        "same_state_seller_fraction": (0, 1),
    }
    for column, (minimum, maximum) in ranges.items():
        if not features[column].between(minimum, maximum).all():
            raise ValueError(f"{column} must be between {minimum} and {maximum}.")
    for column in NON_NEGATIVE_COLUMNS:
        if features[column].lt(0).any():
            raise ValueError(f"{column} cannot be negative.")
    return features


def historical_delivery_frame(orders: pd.DataFrame) -> pd.DataFrame:
    """Derive historical delivery intervals from order-level timestamps."""
    required = {
        "order_id",
        "order_status",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "customer_state",
        "total_freight",
    }
    missing = required.difference(orders.columns)
    if missing:
        raise ValueError(
            "Order data is missing delivery fields: " + ", ".join(sorted(missing))
        )

    frame = orders.copy()
    date_columns = (
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    )
    for column in date_columns:
        frame[column] = pd.to_datetime(frame[column], errors="coerce")

    frame["delivery_days"] = (
        frame["order_delivered_customer_date"] - frame["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400
    frame["calendar_delay_days"] = (
        frame["order_delivered_customer_date"].dt.normalize()
        - frame["order_estimated_delivery_date"].dt.normalize()
    ).dt.days
    frame["delivery_resolved"] = (
        frame["order_status"].eq("delivered")
        & frame["order_delivered_customer_date"].notna()
        & frame["order_estimated_delivery_date"].notna()
    )
    frame["historically_late"] = frame["delivery_resolved"] & frame[
        "calendar_delay_days"
    ].gt(0)
    frame["ml_target_late"] = frame["delivery_resolved"] & frame[
        "calendar_delay_days"
    ].gt(3)
    return frame


def filter_delivery_orders(
    orders: pd.DataFrame,
    start_date: date,
    end_date: date,
    state: str,
    status: str,
) -> pd.DataFrame:
    """Filter one-row-per-order data without joining item-grain rows."""
    frame = historical_delivery_frame(orders)
    purchase_dates = frame["order_purchase_timestamp"]
    mask = purchase_dates.notna() & purchase_dates.dt.date.ge(start_date) & purchase_dates.dt.date.le(
        end_date
    )
    if state == "(Missing state)":
        mask &= frame["customer_state"].isna()
    elif state != "All states":
        mask &= frame["customer_state"].astype(str).eq(state)
    if status == "(Missing status)":
        mask &= frame["order_status"].isna()
    elif status != "All statuses":
        mask &= frame["order_status"].astype(str).eq(status)
    return frame.loc[mask].copy()


def _sum_order_counts(frame: pd.DataFrame) -> int:
    return int(frame["order_id"].nunique(dropna=True))


def _delivery_kpis(frame: pd.DataFrame) -> Dict[str, Optional[float]]:
    delivered = frame.loc[frame["order_status"].eq("delivered")]
    resolved = frame.loc[frame["delivery_resolved"]]
    on_time_count = int((resolved["calendar_delay_days"] <= 0).sum())
    late = resolved.loc[resolved["calendar_delay_days"].gt(0), "calendar_delay_days"]
    delivery_times = resolved["delivery_days"].dropna()
    resolved_count = len(resolved)
    return {
        "orders": _sum_order_counts(frame),
        "delivered": _sum_order_counts(delivered),
        "on_time_rate": on_time_count / resolved_count if resolved_count else None,
        "late_rate": int(late.size) / resolved_count if resolved_count else None,
        "average_delivery_days": float(delivery_times.mean()) if not delivery_times.empty else None,
        "average_delay_days": float(late.mean()) if not late.empty else None,
        "unresolved": _sum_order_counts(delivered) - _sum_order_counts(resolved),
        "historically_late": int(late.size),
        "ml_target_late": int(resolved["calendar_delay_days"].gt(3).sum()),
        "resolved": resolved_count,
    }


def load_delivery_model(name: str):
    path = project_root() / "models" / MODEL_FILES[name]
    return _read_model(name, file_version(path))


def load_delivery_models() -> Dict[str, object]:
    """All pipelines are needed only for comparative validation curves."""
    return {name: load_delivery_model(name) for name in MODEL_FILES}


@st.cache_resource(show_spinner="Loading saved delivery pipeline...", max_entries=len(MODEL_FILES))
def _read_model(name: str, version: tuple):
    path = Path(version[0])
    try:
        model = joblib.load(path)
    except (OSError, EOFError, ImportError) as exc:
        raise ValueError(f"Could not load the saved {name} pipeline. Check the model file and dependencies.") from exc
    actual_features = list(getattr(model, "feature_names_in_", []))
    if actual_features != list(FEATURE_COLUMNS):
        raise ValueError(
            f"{name} feature schema does not match the documented 21 training features."
        )
    if not callable(getattr(model, "predict_proba", None)):
        raise ValueError(f"{name} does not expose a saved predict_proba interface.")
    classes = list(getattr(model, "classes_", []))
    if 1 not in classes:
        raise ValueError(f"{name} does not include the documented positive class (1).")
    return model


def _predict(
    model: object,
    features: pd.DataFrame,
    threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return uncalibrated scores and threshold decisions from a saved pipeline."""
    features = validate_feature_frame(features)
    positive_index = list(model.classes_).index(1)
    scores = np.empty(len(features), dtype=float)
    for start in range(0, len(features), 4096):
        batch = features.iloc[start : start + 4096]
        probabilities = np.asarray(model.predict_proba(batch), dtype=float)
        if probabilities.shape != (len(batch), len(model.classes_)):
            raise ValueError("The saved pipeline returned an unexpected number of rows or classes.")
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1)):
            raise ValueError("The saved pipeline returned invalid class probabilities.")
        scores[start : start + len(batch)] = probabilities[:, positive_index]
    return scores, scores >= threshold


def _read_filters(orders: pd.DataFrame) -> Tuple[date, date, str, str, str, float]:
    dates = pd.to_datetime(orders["order_purchase_timestamp"], errors="coerce").dropna()
    if dates.empty:
        raise ValueError("Order history has no valid purchase dates for delivery filters.")
    min_date, max_date = dates.min().date(), dates.max().date()
    states = sorted(orders["customer_state"].dropna().astype(str).unique())
    statuses = sorted(orders["order_status"].dropna().astype(str).unique())
    state_options = ["All states"] + states
    status_options = ["All statuses"] + statuses
    if orders["customer_state"].isna().any():
        state_options.append("(Missing state)")
    if orders["order_status"].isna().any():
        status_options.append("(Missing status)")
    defaults = {
        "delivery_date_range": (min_date, max_date),
        "delivery_state": "All states",
        "delivery_status": "All statuses",
        "delivery_model": "Logistic Regression",
        "delivery_threshold": DEFAULT_THRESHOLD,
    }
    with st.sidebar:
        st.markdown(
            '<div class="nav-label">Delivery risk filters</div>',
            unsafe_allow_html=True,
        )
        if st.button("Reset Delivery Filters", width="stretch", key="delivery_reset"):
            for key, value in defaults.items():
                st.session_state[key] = value
        for key, value in defaults.items():
            st.session_state.setdefault(key, value)
        selected_dates = st.date_input(
            "Purchase date range",
            min_value=min_date,
            max_value=max_date,
            key="delivery_date_range",
        )
        if isinstance(selected_dates, (tuple, list)):
            if len(selected_dates) == 0:
                start_date = end_date = min_date
            elif len(selected_dates) == 1:
                start_date = end_date = selected_dates[0]
            else:
                start_date, end_date = selected_dates[0], selected_dates[1]
        else:
            start_date = end_date = selected_dates
        state = st.selectbox("Customer state", state_options, key="delivery_state")
        status = st.selectbox("Order status", status_options, key="delivery_status")
        model = st.selectbox("Saved model", list(MODEL_FILES), key="delivery_model")
        threshold = st.slider(
            "Inference score threshold",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            key="delivery_threshold",
            help="Default 0.50 matches the report's fixed evaluation threshold. This affects inference only.",
        )
    return start_date, end_date, state, status, model, float(threshold)


def _money(value: Optional[float]) -> str:
    return f"R$ {value:,.2f}" if value is not None and np.isfinite(value) else "—"


def _rate(value: Optional[float]) -> str:
    return f"{value:.1%}" if value is not None and np.isfinite(value) else "—"


def _kpi_cards(metrics: Dict[str, Optional[float]]) -> None:
    cards = [
        ("Total Orders", f"{metrics['orders']:,}", "Distinct order IDs in selected history"),
        ("Delivered Orders", f"{metrics['delivered']:,}", "Orders with delivered status"),
        ("On-Time Rate", _rate(metrics["on_time_rate"]), "Among delivered orders with valid delivery and estimate dates"),
        ("Historical Late Rate", _rate(metrics["late_rate"]), "Any positive calendar-day delay among resolved deliveries"),
        (
            "Average Delivery Time",
            f"{metrics['average_delivery_days']:.1f} days"
            if metrics["average_delivery_days"] is not None
            else "—",
            "Purchase timestamp to customer delivery timestamp",
        ),
        (
            "Average Delay",
            f"{metrics['average_delay_days']:.1f} days"
            if metrics["average_delay_days"] is not None
            else "—",
            "Positive calendar-day delay among historically late orders",
        ),
    ]
    columns = st.columns(3, gap="medium")
    for index, (label, value, caption) in enumerate(cards):
        with columns[index % 3]:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-label">{label}</div>
                  <div class="kpi-value">{value}</div>
                  <div class="kpi-caption">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _monthly_performance(frame: pd.DataFrame) -> pd.DataFrame:
    resolved = frame.loc[frame["delivery_resolved"]].copy()
    if resolved.empty:
        return pd.DataFrame(columns=["month", "on_time_rate", "historical_late_rate", "orders"])
    resolved["month"] = resolved["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    summary = (
        resolved.groupby("month", as_index=False)
        .agg(
            on_time_rate=("calendar_delay_days", lambda x: float(x.le(0).mean())),
            historical_late_rate=("calendar_delay_days", lambda x: float(x.gt(0).mean())),
            orders=("order_id", "nunique"),
        )
        .sort_values("month")
    )
    return summary


def _state_performance(frame: pd.DataFrame) -> pd.DataFrame:
    resolved = frame.loc[frame["delivery_resolved"]].copy()
    if resolved.empty:
        return pd.DataFrame(columns=["customer_state", "orders", "late_orders", "late_rate", "avg_delay_days"])
    summary = (
        resolved.groupby("customer_state", as_index=False, dropna=False)
        .agg(
            orders=("order_id", "nunique"),
            late_orders=("historically_late", "sum"),
            late_rate=("historically_late", "mean"),
            avg_delay_days=(
                "calendar_delay_days",
                lambda values: float(values[values.gt(0)].mean())
                if values.gt(0).any()
                else np.nan,
            ),
        )
    )
    summary["customer_state"] = summary["customer_state"].fillna("(Missing state)")
    return summary


def _freight_delivery_summary(frame: pd.DataFrame) -> pd.DataFrame:
    # total_freight is already order-grain, so this avoids item-level payment/delay duplication.
    sample = frame.loc[
        frame["delivery_resolved"]
        & frame["total_freight"].notna()
        & frame["delivery_days"].notna(),
        ["total_freight", "delivery_days"],
    ].copy()
    if len(sample) < 2:
        return pd.DataFrame(columns=["Freight band", "Average freight", "Average delivery days", "Orders"])
    try:
        sample["Freight band"] = pd.qcut(
            sample["total_freight"], q=min(8, sample["total_freight"].nunique()), duplicates="drop"
        )
    except ValueError:
        return pd.DataFrame(columns=["Freight band", "Average freight", "Average delivery days", "Orders"])
    if sample["Freight band"].isna().all():
        return pd.DataFrame(columns=["Freight band", "Average freight", "Average delivery days", "Orders"])
    result = (
        sample.groupby("Freight band", observed=True, as_index=False)
        .agg(
            average_freight=("total_freight", "mean"),
            average_delivery_days=("delivery_days", "mean"),
            orders=("delivery_days", "size"),
        )
        .rename(
            columns={
                "average_freight": "Average freight",
                "average_delivery_days": "Average delivery days",
                "orders": "Orders",
            }
        )
    )
    result["Freight band"] = result["Freight band"].astype(str)
    return result


def _render_historical(frame: pd.DataFrame) -> None:
    metrics = _delivery_kpis(frame)
    _kpi_cards(metrics)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Monthly delivery performance</div>', unsafe_allow_html=True)
        monthly = _monthly_performance(frame)
        if monthly.empty:
            st.info("No delivered orders with valid delivery and estimate dates match these filters.")
        else:
            chart_data = monthly.melt(
                id_vars=["month", "orders"],
                value_vars=["on_time_rate", "historical_late_rate"],
                var_name="measure",
                value_name="rate",
            )
            chart_data["measure"] = chart_data["measure"].map(
                {"on_time_rate": "On time", "historical_late_rate": "Historically late"}
            )
            fig = px.line(
                chart_data,
                x="month",
                y="rate",
                color="measure",
                markers=True,
                color_discrete_map={"On time": GREEN, "Historically late": RED},
                custom_data=["orders"],
                labels={"month": "Purchase month", "rate": "Share of resolved deliveries", "measure": ""},
            )
            fig.update_traces(
                hovertemplate="%{x|%B %Y}<br>%{y:.1%}<br>Orders: %{customdata[0]:,}<extra></extra>"
            )
            fig.update_layout(
                height=330,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                yaxis_tickformat=".0%",
                yaxis_gridcolor=GRID,
                xaxis_gridcolor=GRID,
                legend_title_text="",
            )
            show_chart(fig, width="stretch", key="delivery_monthly_chart")
    with right:
        st.markdown('<div class="section-title">State-wise historical delays</div>', unsafe_allow_html=True)
        states = _state_performance(frame)
        if states.empty:
            st.info("No valid delivered orders are available for state comparisons.")
        else:
            display = states.sort_values(["late_orders", "late_rate"], ascending=True).tail(10)
            fig = px.bar(
                display,
                x="late_orders",
                y="customer_state",
                orientation="h",
                color="late_rate",
                color_continuous_scale=["#93C5FD", RED],
                custom_data=["orders", "late_rate", "avg_delay_days"],
                labels={
                    "late_orders": "Historically late orders",
                    "customer_state": "Customer state",
                    "late_rate": "Historical late rate",
                },
            )
            fig.update_traces(
                hovertemplate=(
                    "%{y}<br>Late orders: %{x:,}<br>Resolved orders: %{customdata[0]:,}"
                    "<br>Late rate: %{customdata[1]:.1%}<br>Average delay: %{customdata[2]:.1f} days<extra></extra>"
                )
            )
            fig.update_layout(
                height=330,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_gridcolor=GRID,
                yaxis_gridcolor=GRID,
                coloraxis_colorbar_title="Late rate",
            )
            show_chart(fig, width="stretch", key="delivery_state_chart")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Delivery time distribution</div>', unsafe_allow_html=True)
        delivery_times = frame.loc[frame["delivery_resolved"], "delivery_days"].dropna()
        if delivery_times.empty:
            st.info("No valid purchase-to-delivery durations match these filters.")
        else:
            fig = px.histogram(
                delivery_times.to_frame("delivery_days"),
                x="delivery_days",
                nbins=36,
                color_discrete_sequence=[BLUE],
                labels={"delivery_days": "Purchase to delivery (days)", "count": "Orders"},
            )
            fig.update_layout(
                height=310,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_gridcolor=GRID,
                yaxis_gridcolor=GRID,
                showlegend=False,
            )
            show_chart(fig, width="stretch", key="delivery_time_histogram")
    with right:
        st.markdown('<div class="section-title">Freight and delivery relationship</div>', unsafe_allow_html=True)
        freight = _freight_delivery_summary(frame)
        if freight.empty:
            st.info("Insufficient order-level freight and delivery data for this comparison.")
        else:
            fig = px.bar(
                freight,
                x="Freight band",
                y="Average delivery days",
                color="Average delivery days",
                color_continuous_scale=["#93C5FD", RED],
                custom_data=["Average freight", "Orders"],
                labels={"Average delivery days": "Average delivery time (days)", "Freight band": "Order freight band"},
            )
            fig.update_traces(
                hovertemplate=(
                    "%{x}<br>Average freight: R$ %{customdata[0]:,.2f}"
                    "<br>Average delivery: %{y:.1f} days<br>Orders: %{customdata[1]:,}<extra></extra>"
                )
            )
            fig.update_layout(
                height=310,
                margin=dict(l=12, r=12, t=18, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                xaxis_gridcolor=GRID,
                yaxis_gridcolor=GRID,
                coloraxis_showscale=False,
            )
            show_chart(fig, width="stretch", key="delivery_freight_chart")

    resolved = frame.loc[frame["delivery_resolved"]]
    st.markdown('<div class="section-title">Historical late delivery vs. ML target</div>', unsafe_allow_html=True)
    st.caption(
        "Historical lateness means delivery after the estimated calendar date (>0 days). "
        "The model target is narrower: more than 3 calendar days late. Counts below describe the selected historical orders, not model test performance."
    )
    target_columns = st.columns(3)
    target_columns[0].metric("Resolved delivered orders", f"{len(resolved):,}")
    target_columns[1].metric(
        "Historically late (>0 days)",
        f"{int(resolved['calendar_delay_days'].gt(0).sum()):,}",
    )
    target_columns[2].metric(
        "ML target-positive (>3 days)",
        f"{int(resolved['calendar_delay_days'].gt(3).sum()):,}",
    )
    _render_historical_insights(frame, metrics)


def _render_historical_insights(
    frame: pd.DataFrame,
    metrics: Dict[str, Optional[float]],
) -> None:
    st.markdown('<div class="section-title">Operational insights</div>', unsafe_allow_html=True)
    states = _state_performance(frame)
    monthly = _monthly_performance(frame)
    insights: List[Tuple[str, str]] = []
    if not states.empty:
        highest = states.sort_values(["late_orders", "late_rate"], ascending=False).iloc[0]
        state_name = str(highest["customer_state"])
        insights.append(
            (
                "Largest observed late-order volume",
                f"{state_name}: {int(highest['late_orders']):,} late orders among "
                f"{int(highest['orders']):,} resolved deliveries ({highest['late_rate']:.1%}).",
            )
        )
    if not monthly.empty:
        worst = monthly.sort_values(["historical_late_rate", "month"], ascending=[False, True]).iloc[0]
        insights.append(
            (
                "Highest monthly late rate",
                f"{worst['month']:%B %Y}: {worst['historical_late_rate']:.1%} "
                f"of {int(worst['orders']):,} resolved deliveries were late.",
            )
        )
    if metrics["average_delay_days"] is not None:
        insights.append(
            (
                "Logistics review opportunity",
                f"Historically late orders averaged {metrics['average_delay_days']:.1f} calendar days beyond estimate; "
                "review handoff and route exceptions before proactive customer updates.",
            )
        )
    if not insights:
        st.info("No delivery insights can be calculated for the current filter selection.")
        return
    columns = st.columns(min(3, len(insights)), gap="medium")
    for index, (label, description) in enumerate(insights):
        with columns[index % len(columns)]:
            st.markdown(
                f"""
                <div class="insight-card">
                  <div class="insight-label">{label}</div>
                  <div class="insight-value">{description}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


@st.fragment
def _render_single_prediction(
    model_name: str,
    threshold: float,
) -> None:
    st.markdown('<div class="section-title">Single-order risk assessment</div>', unsafe_allow_html=True)
    st.caption(
        "Enter the 21 values available at order approval. All fields are required; "
        "these are not populated from post-approval delivery outcomes."
    )
    labels = {
        "approval_hour": ("Approval hour", 0, 23, 1, "24-hour clock."),
        "approval_day_of_week": ("Approval day of week", 0, 6, 1, "Monday=0 through Sunday=6."),
        "approval_month": ("Approval month", 1, 12, 1, "Calendar month number."),
        "approval_is_weekend": ("Approval is weekend (0/1)", 0, 1, 1, "0=no, 1=yes."),
        "purchase_to_approval_hours": ("Purchase to approval (hours)", 0, None, 0.1, ""),
        "item_count": ("Item count", 0, None, 1, ""),
        "unique_product_count": ("Unique products", 0, None, 1, ""),
        "unique_seller_count": ("Unique sellers", 0, None, 1, ""),
        "total_price": ("Total item price (R$)", 0, None, 0.01, ""),
        "total_freight": ("Total freight (R$)", 0, None, 0.01, ""),
        "total_order_value": ("Total order value (R$)", 0, None, 0.01, "Saved training definition: item price + freight."),
        "average_item_price": ("Average item price (R$)", 0, None, 0.01, ""),
        "average_freight": ("Average freight per item (R$)", 0, None, 0.01, ""),
        "unique_category_count": ("Unique categories", 0, None, 1, ""),
        "total_product_weight": ("Total product weight (g)", 0, None, 0.1, ""),
        "average_product_weight": ("Average product weight (g)", 0, None, 0.1, ""),
        "average_product_volume": ("Average product volume (cm³)", 0, None, 0.1, ""),
        "missing_product_measurements": ("Missing product measurements", 0, None, 1, ""),
        "customer_state": ("Customer state code", None, None, None, "Two-letter state code."),
        "seller_state_count": ("Distinct seller states", 0, None, 1, ""),
        "same_state_seller_fraction": ("Same-state seller fraction", 0, 1, 0.01, "From 0 to 1."),
    }
    with st.form("delivery_single_order_form"):
        columns = st.columns(3, gap="medium")
        values: Dict[str, object] = {}
        for index, feature in enumerate(FEATURE_COLUMNS):
            label, minimum, maximum, step, help_text = labels[feature]
            with columns[index % 3]:
                if feature in CATEGORICAL_COLUMNS:
                    values[feature] = st.text_input(
                        label,
                        value="",
                        key=f"delivery_single_{feature}",
                        help=help_text,
                    )
                else:
                    widget_minimum = (
                        int(minimum)
                        if feature in INTEGER_COLUMNS and minimum is not None
                        else float(minimum)
                        if minimum is not None
                        else None
                    )
                    widget_maximum = (
                        int(maximum)
                        if feature in INTEGER_COLUMNS and maximum is not None
                        else float(maximum)
                        if maximum is not None
                        else None
                    )
                    values[feature] = st.number_input(
                        label,
                        min_value=widget_minimum,
                        max_value=widget_maximum,
                        value=None,
                        step=int(step) if feature in INTEGER_COLUMNS else float(step),
                        key=f"delivery_single_{feature}",
                        help=help_text or None,
                    )
        submitted = st.form_submit_button("Score order", type="primary")
    if not submitted:
        return
    missing = [name for name, value in values.items() if value is None or value == ""]
    if missing:
        st.error("Complete every required model input before scoring.")
        return
    row: Dict[str, object] = {}
    for feature in FEATURE_COLUMNS:
        value = values[feature]
        row[feature] = (
            str(value).strip()
            if feature in CATEGORICAL_COLUMNS
            else int(value)
            if feature in INTEGER_COLUMNS
            else float(value)
        )
    features = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    try:
        scores, decisions = _predict(load_delivery_model(model_name), features, threshold)
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"Could not score orders: {exc}")
        return
    is_flagged = bool(decisions[0])
    st.markdown("---")
    score_col, outcome_col = st.columns(2, gap="medium")
    score_col.metric("Model risk score", f"{scores[0]:.4f}")
    outcome_col.metric(
        "Threshold decision",
        "Prioritize for review" if is_flagged else "Below review threshold",
    )
    if is_flagged:
        st.warning(
            "This order is above the selected score threshold. Consider a human review of fulfillment readiness, "
            "seller handoff, and route expectations; this is not a guaranteed late-delivery prediction."
        )
    else:
        st.success(
            "This order is below the selected score threshold. Continue standard monitoring; a lower score does not guarantee on-time delivery."
        )
    st.caption(
        f"{model_name} score at threshold {threshold:.2f}. Scores are uncalibrated ranking outputs, not reliable real-world probabilities."
    )


@st.fragment
def _render_batch_prediction(
    active: bool,
    model_name: str,
    threshold: float,
) -> None:
    st.markdown('<div class="section-title">Batch order scoring</div>', unsafe_allow_html=True)
    st.caption(
        "Upload a CSV with the exact 21 saved model features in training order. "
        "An optional leading order_id column is retained only for result traceability and is never scored."
    )
    uploaded = st.file_uploader(
        "Approval-time feature CSV",
        type=["csv"],
        key="delivery_batch_upload",
    )
    # Keep the uploader mounted across tab switches without rescoring a hidden file.
    if not active:
        return
    if uploaded is None:
        st.info("Choose a compatible CSV to run saved-pipeline inference.")
        return
    try:
        frame = pd.read_csv(uploaded, low_memory=False)
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        return
    try:
        scores, decisions = _predict(load_delivery_model(model_name), frame, threshold)
    except (OSError, ValueError, TypeError) as exc:
        st.error(f"Could not score orders: {exc}")
        return
    results = pd.DataFrame(
        {
            "model": model_name,
            "risk_score_uncalibrated": scores,
            "threshold": threshold,
            "predicted_class": decisions.astype(int),
            "review_priority": np.where(decisions, "Prioritize review", "Standard monitoring"),
            "recommended_action": np.where(
                decisions,
                "Review fulfillment readiness, seller handoff, and route expectations",
                "Continue standard monitoring; do not treat as guaranteed on-time",
            ),
        }
    )
    if "order_id" in frame.columns:
        results.insert(0, "order_id", frame["order_id"].to_numpy())
    st.success(f"Scored {len(results):,} orders with the saved {model_name} pipeline.")
    st.dataframe(results.head(100), width="stretch", hide_index=True)
    st.download_button(
        "Download batch predictions",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="commerceiq_delivery_risk_predictions.csv",
        mime="text/csv",
        key="delivery_batch_download",
    )
    st.caption(
        "Risk scores are uncalibrated ranking outputs, not probabilities. "
        "Predictions are experimental decision support and require human review."
    )


def _feature_importance(model: object, model_name: str) -> pd.DataFrame:
    preprocessor = getattr(model, "named_steps", {}).get("preprocessor")
    classifier = getattr(model, "named_steps", {}).get("classifier")
    if preprocessor is None or classifier is None or not hasattr(preprocessor, "get_feature_names_out"):
        return pd.DataFrame()
    names = np.asarray(preprocessor.get_feature_names_out(), dtype=str)
    if hasattr(classifier, "coef_"):
        values = np.asarray(classifier.coef_).reshape(-1)
        kind = "Logistic Regression coefficient"
    elif hasattr(classifier, "feature_importances_"):
        values = np.asarray(classifier.feature_importances_).reshape(-1)
        kind = "Tree feature importance"
    else:
        return pd.DataFrame()
    if len(names) != len(values):
        return pd.DataFrame()
    table = pd.DataFrame({"feature": names, "value": values})
    table["importance_kind"] = kind
    table["abs_value"] = table["value"].abs()
    return table.nlargest(12, "abs_value").sort_values("value")


def _render_model_performance(
    models: Dict[str, object],
    selected_model: str,
    test_y: Optional[pd.Series] = None,
) -> None:
    st.markdown('<div class="section-title">Saved evaluation results</div>', unsafe_allow_html=True)
    st.caption(
        "Values are taken from reports/delivery_delay_model_evaluation.md. "
        "Average Precision (AP) is the report's precision-recall ranking metric; it is not a calibrated probability. "
        "Precision, recall, F1, and confusion matrices use the documented 0.50 cutoff."
    )
    if test_y is not None and len(test_y):
        st.caption(
            f"Persisted final-test cohort: {len(test_y):,} labels; "
            f"{int(pd.Series(test_y).eq(1).sum()):,} positive ({pd.Series(test_y).mean():.2%}). "
            "The saved final-test metrics are displayed as reported and are not recalculated here."
        )
    summary = EVALUATION_METRICS.copy()
    st.dataframe(
        summary.style.format(
            {
                "Average Precision": "{:.4f}",
                "ROC-AUC": "{:.4f}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1": "{:.4f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    left, right = st.columns(2, gap="medium")
    with left:
        fig = px.bar(
            summary,
            x="Model",
            y="Average Precision",
            color="Partition",
            barmode="group",
            color_discrete_map={"Validation": CYAN, "Final test": BLUE},
            labels={"Average Precision": "Average Precision (AP)"},
        )
        fig.update_layout(
            height=330,
            margin=dict(l=12, r=12, t=18, b=10),
            paper_bgcolor="white",
            plot_bgcolor="white",
            yaxis_gridcolor=GRID,
            legend_title_text="",
        )
        show_chart(fig, width="stretch", key="delivery_ap_chart")
    with right:
        fig = px.bar(
            summary,
            x="Model",
            y="ROC-AUC",
            color="Partition",
            barmode="group",
            color_discrete_map={"Validation": CYAN, "Final test": BLUE},
        )
        fig.update_layout(
            height=330,
            margin=dict(l=12, r=12, t=18, b=10),
            paper_bgcolor="white",
            plot_bgcolor="white",
            yaxis_gridcolor=GRID,
            legend_title_text="",
        )
        show_chart(fig, width="stretch", key="delivery_roc_chart")

    confusion = TEST_CONFUSION[selected_model]
    tn, fp, fn, tp = confusion
    st.markdown(
        f'<div class="section-title">Final-test confusion matrix · {selected_model} · threshold 0.50</div>',
        unsafe_allow_html=True,
    )
    matrix = np.array([[tn, fp], [fn, tp]])
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=["Predicted on-time", "Predicted late"],
            y=["Actual on-time", "Actual late"],
            text=matrix,
            texttemplate="%{text:,}",
            colorscale=[[0, "#DBEAFE"], [1, "#2563EB"]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Orders: %{z:,}<extra></extra>",
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=12, r=12, t=18, b=10),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    show_chart(fig, width="stretch", key="delivery_confusion_matrix")

    st.markdown('<div class="section-title">Saved-pipeline feature interpretation</div>', unsafe_allow_html=True)
    importance = _feature_importance(models[selected_model], selected_model)
    if importance.empty:
        st.info("No compatible coefficient or feature-importance values are exposed by this saved pipeline.")
    else:
        fig = px.bar(
            importance,
            x="value",
            y="feature",
            orientation="h",
            color="value",
            color_continuous_scale=["#2563EB", "#E2E8F0", RED]
            if selected_model == "Logistic Regression"
            else ["#93C5FD", BLUE],
            labels={
                "value": importance["importance_kind"].iloc[0],
                "feature": "Transformed feature",
            },
        )
        fig.update_layout(
            height=390,
            margin=dict(l=12, r=12, t=18, b=10),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_gridcolor=GRID,
            yaxis_gridcolor=GRID,
            coloraxis_showscale=False,
        )
        show_chart(fig, width="stretch", key="delivery_feature_importance")
        st.caption(
            "Logistic coefficients describe conditional associations in model log-odds; tree importances are model-specific split diagnostics. "
            "Neither is causal. The saved report notes class imbalance and validation-to-test degradation."
        )
    st.warning(
        "Experimental decision support only: final-test average precision was 0.033–0.040 against a 2.76% positive prevalence, "
        "and all models degraded versus validation on several metrics. Scores are not calibrated probabilities; "
        "the cohort contains delivered historical orders only."
    )


def _load_test_labels() -> Optional[pd.Series]:
    root = project_root() / "data" / "processed"
    files = ("y_test.joblib", "X_test.joblib", "test_order_ids.joblib")
    return _read_test_labels(tuple(file_version(root / name) for name in files))


@st.cache_data(show_spinner=False, max_entries=1)
def _read_test_labels(versions: tuple) -> Optional[pd.Series]:
    label_path, feature_path, order_id_path = (Path(entry[0]) for entry in versions)
    if not label_path.is_file() or not feature_path.is_file() or not order_id_path.is_file():
        return None
    labels = joblib.load(label_path)
    features = joblib.load(feature_path)
    order_ids = joblib.load(order_id_path)
    if not isinstance(features, pd.DataFrame):
        raise ValueError("Saved delivery test features are not a pandas DataFrame.")
    if list(features.columns) != list(FEATURE_COLUMNS):
        raise ValueError("Saved delivery test feature columns/order do not match model inputs.")
    if not pd.api.types.is_string_dtype(features["customer_state"].dtype):
        raise ValueError("Saved delivery test customer_state values are not text.")
    for column in FEATURE_COLUMNS:
        if column in CATEGORICAL_COLUMNS:
            continue
        if not pd.api.types.is_numeric_dtype(features[column].dtype):
            raise ValueError(f"Saved delivery test feature {column} is not numeric.")
        values = features[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Saved delivery test feature {column} contains non-finite values.")
        if column in INTEGER_COLUMNS and not np.equal(values, np.floor(values)).all():
            raise ValueError(f"Saved delivery test feature {column} contains non-integer values.")
    if len(features) != len(labels) or len(features) != len(order_ids):
        raise ValueError("Saved delivery test features, labels, and order IDs do not align.")
    if not set(pd.Series(labels).dropna().unique()).issubset({0, 1}):
        raise ValueError("Saved delivery test labels contain values other than 0 and 1.")
    return pd.Series(labels).reset_index(drop=True)


def _render_prediction_section(
    active: bool,
    model_name: str,
    threshold: float,
) -> None:
    st.markdown('<div class="section-title">Interactive ML prediction</div>', unsafe_allow_html=True)
    st.info(
        "Experimental approval-time decision support. Only the saved 21-feature schema is accepted. "
        "Risk scores are uncalibrated ranking outputs and must not be interpreted as reliable probabilities."
    )
    single_tab, batch_tab = st.tabs(["Single order", "Batch CSV"])
    with single_tab:
        _render_single_prediction(model_name, threshold)
    with batch_tab:
        _render_batch_prediction(active, model_name, threshold)


def render_delivery_risk_prediction(data: Dict[str, pd.DataFrame]) -> None:
    """Render the fifth CommerceIQ page."""
    st.markdown(
        '<div class="page-eyebrow">CommerceIQ · Logistics</div>'
        '<h1 class="page-title">Delivery Risk Prediction</h1>'
        '<div class="page-subtitle">Explore historical fulfillment performance and evaluate saved approval-time risk models.</div>',
        unsafe_allow_html=True,
    )
    orders = data.get("orders")
    if orders is None:
        st.error("Order history was not provided by the shared dashboard data loader.")
        return
    try:
        filters = _read_filters(orders)
    except (FileNotFoundError, ValueError, OSError, TypeError) as exc:
        st.error(f"Delivery risk page could not initialize: {exc}")
        return

    st.caption(
        "Historical dataset only; it does not represent live operations. Historical late status (>0 days) is separate from the ML label (>3 calendar days late)."
    )
    overview_tab, prediction_tab, performance_tab = st.tabs(
        ["Delivery overview", "Interactive prediction", "Model performance"],
        key="delivery_risk_prediction_tabs", on_change="rerun",
    )
    if overview_tab.open:
        with overview_tab:
            _render_historical(filter_delivery_orders(orders, *filters[:4]))
    with prediction_tab:
        _render_prediction_section(prediction_tab.open, filters[4], filters[5])
    if performance_tab.open:
        with performance_tab:
            try:
                model_name = filters[4]
                _render_model_performance({model_name: load_delivery_model(model_name)}, model_name, _load_test_labels())
            except (FileNotFoundError, ValueError, OSError, TypeError) as exc:
                st.error(f"Delivery evaluation unavailable: {exc}")
