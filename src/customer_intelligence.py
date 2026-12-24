"""Customer Intelligence page using prepared customer RFM and order-level data."""

from dataclasses import dataclass
from datetime import date
from html import escape
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.workspace import show_chart


NAVY = "#101D35"
BLUE = "#2563EB"
CYAN = "#0891A8"
GREEN = "#078466"
AMBER = "#CF7909"
RED = "#D13D56"
MUTED = "#64748B"
GRID = "#E8EDF4"
PALETTE = [BLUE, CYAN, GREEN, AMBER, RED, "#7C3AED", "#0F766E"]
ALL_STATES = "All states"
ALL_SEGMENTS = "All segments"
ALL_STATUSES = "All statuses"
UNCLASSIFIED = "Unclassified / no saved RFM"

# Existing EDA spending segmentation: 50th and 90th percentiles of lifetime
# payment spending (the notebook reports thresholds of R$108.00 and R$319.57).
SPENDING_LOW_MAX = 108.00
SPENDING_MEDIUM_MAX = 319.57


@dataclass(frozen=True)
class CustomerFilters:
    start_date: date
    end_date: date
    state: str
    segment: str
    status: str


def validate_customer_data(data: Dict[str, pd.DataFrame]) -> None:
    """Validate customer and order analytical keys before applying aggregates."""
    orders = data["orders"]
    rfm = data["customer_rfm"]
    if orders[["order_id"]].isna().any(axis=None) or orders["order_id"].duplicated().any():
        raise ValueError("The orders dataset must contain one non-missing row per order_id.")
    if rfm["customer_unique_id"].isna().any() or rfm["customer_unique_id"].duplicated().any():
        raise ValueError("The saved RFM dataset must contain one row per customer_unique_id.")


def _read_filters(data: Dict[str, pd.DataFrame]) -> CustomerFilters:
    orders = data["orders"]
    valid_dates = orders["order_purchase_timestamp"].dropna()
    if valid_dates.empty:
        raise ValueError("No valid purchase dates are available for customer filtering.")
    min_date, max_date = valid_dates.min().date(), valid_dates.max().date()
    states = sorted(orders["customer_state"].dropna().astype(str).unique())
    segments = sorted(data["customer_rfm"]["Customer_Segment"].dropna().astype(str).unique())
    statuses = sorted(orders["order_status"].dropna().astype(str).unique())
    state_options = [ALL_STATES] + states
    if orders["customer_state"].isna().any():
        state_options.append("(Missing state)")
    segment_options = [ALL_SEGMENTS] + segments + [UNCLASSIFIED]
    status_options = [ALL_STATUSES] + statuses
    if orders["order_status"].isna().any():
        status_options.append("(Missing status)")

    defaults = {
        "customer_date_range": (min_date, max_date),
        "customer_state_filter": ALL_STATES,
        "customer_segment_filter": ALL_SEGMENTS,
        "customer_status_filter": ALL_STATUSES,
    }
    with st.sidebar:
        st.markdown('<div class="nav-label">Customer filters</div>', unsafe_allow_html=True)
        if st.button("Reset Customer Filters", width="stretch", key="customer_reset"):
            for key, value in defaults.items():
                st.session_state[key] = value
        for key, value in defaults.items():
            st.session_state.setdefault(key, value)

        selected_range = st.date_input(
            "Purchase date range",
            min_value=min_date,
            max_value=max_date,
            key="customer_date_range",
            help="Selected-period activity is based on order purchase dates.",
        )
        if isinstance(selected_range, (tuple, list)):
            if not selected_range:
                start_date = end_date = min_date
            elif len(selected_range) == 1:
                start_date = end_date = selected_range[0]
            else:
                start_date, end_date = selected_range
        else:
            start_date = end_date = selected_range
        state = st.selectbox("Customer state", state_options, key="customer_state_filter")
        segment = st.selectbox(
            "Saved customer segment", segment_options, key="customer_segment_filter"
        )
        status = st.selectbox("Order status", status_options, key="customer_status_filter")

    return CustomerFilters(start_date, end_date, state, segment, status)


def filter_customer_orders(
    data: Dict[str, pd.DataFrame],
    filters: CustomerFilters,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Filter orders then retain one saved RFM row per selected customer."""
    orders = data["orders"]
    dates = orders["order_purchase_timestamp"]
    mask = (
        dates.notna()
        & dates.dt.date.ge(filters.start_date)
        & dates.dt.date.le(filters.end_date)
    )
    if filters.state == "(Missing state)":
        mask &= orders["customer_state"].isna()
    elif filters.state != ALL_STATES:
        mask &= orders["customer_state"].astype(str).eq(filters.state)
    if filters.status == "(Missing status)":
        mask &= orders["order_status"].isna()
    elif filters.status != ALL_STATUSES:
        mask &= orders["order_status"].astype(str).eq(filters.status)

    filtered = orders.loc[mask].copy()
    rfm = data["customer_rfm"].copy()
    if filters.segment == UNCLASSIFIED:
        valid_rfm_ids = set(rfm["customer_unique_id"].dropna())
        filtered = filtered.loc[~filtered["customer_unique_id"].astype(object).isin(valid_rfm_ids)]
        rfm = rfm.iloc[0:0].copy()
    elif filters.segment != ALL_SEGMENTS:
        rfm = rfm.loc[rfm["Customer_Segment"].astype(str).eq(filters.segment)]
        filtered = filtered.loc[filtered["customer_unique_id"].astype(object).isin(rfm["customer_unique_id"])]
    rfm = rfm.loc[rfm["customer_unique_id"].astype(object).isin(filtered["customer_unique_id"].dropna())]
    return filtered, rfm


def _customer_totals(orders: pd.DataFrame, column: str) -> pd.Series:
    """Use single rows directly. Preserve Series.sum rounding for repeat customers."""
    ids = orders["customer_unique_id"]
    repeat = ids.duplicated(keep=False)
    singles = orders.loc[~repeat, ["customer_unique_id", column]].set_index("customer_unique_id")[column]
    multiple = orders.loc[repeat].groupby("customer_unique_id")[column].agg(
        lambda values: values.sum(min_count=1)
    )
    return pd.concat([singles, multiple])


def build_customer_summary(
    orders: pd.DataFrame,
    rfm: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate at customer grain before joining saved lifetime RFM data."""
    if orders.empty:
        return pd.DataFrame(
            columns=[
                "customer_unique_id",
                "period_orders",
                "period_revenue",
                "first_purchase",
                "last_purchase",
                "Customer_Segment",
                "Recency",
                "Frequency",
                "Monetary",
            ]
        )
    eligible = orders.dropna(subset=["customer_unique_id", "order_id"]).copy()
    groups = eligible.groupby("customer_unique_id")
    summary = groups.agg(
        period_orders=("order_id", "nunique"),
        first_purchase=("order_purchase_timestamp", "min"),
        last_purchase=("order_purchase_timestamp", "max"),
        customer_state=("customer_state", "first"),
    )
    summary.insert(1, "period_revenue", _customer_totals(eligible, "total_sales"))
    summary = summary.reset_index()
    rfm_columns = [
        "customer_unique_id",
        "Recency",
        "Frequency",
        "Monetary",
        "Customer_Segment",
    ]
    summary = summary.merge(
        rfm[rfm_columns],
        on="customer_unique_id",
        how="left",
        validate="one_to_one",
    )
    summary["Customer_Segment"] = summary["Customer_Segment"].fillna(UNCLASSIFIED)
    return summary


def segment_lifetime_spending(orders: pd.DataFrame) -> pd.DataFrame:
    """Apply the existing EDA's fixed lifetime payment-spending thresholds."""
    if orders.empty:
        return pd.DataFrame(columns=["customer_unique_id", "lifetime_payment_spending", "Spending_Segment"])
    eligible = orders.dropna(subset=["customer_unique_id"])
    spending = (
        _customer_totals(eligible, "payment_value")
        .sort_index()
        .rename("lifetime_payment_spending")
        .reset_index()
    )
    values = spending["lifetime_payment_spending"]
    spending["Spending_Segment"] = np.select(
        [
            values.le(SPENDING_LOW_MAX),
            values.gt(SPENDING_LOW_MAX) & values.le(SPENDING_MEDIUM_MAX),
            values.gt(SPENDING_MEDIUM_MAX),
        ],
        ["Low Value", "Medium Value", "High Value"],
        default="Unavailable",
    )
    return spending


def selected_period_repeat_metrics(orders: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """Return per-customer purchase counts and mean inter-order gap in days."""
    if orders.empty:
        return pd.DataFrame(columns=["customer_unique_id", "orders"]), float("nan")
    valid = orders.dropna(
        subset=["customer_unique_id", "order_id", "order_purchase_timestamp"]
    ).drop_duplicates(["customer_unique_id", "order_id"])
    frequency = (
        valid.groupby("customer_unique_id")["order_id"]
        .nunique()
        .rename("orders")
        .reset_index()
    )
    ordered = valid.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    gaps = (
        ordered.groupby("customer_unique_id")["order_purchase_timestamp"]
        .diff()
        .dt.total_seconds()
        .div(86400)
        .dropna()
    )
    return frequency, float(gaps.mean()) if not gaps.empty else float("nan")


def cohort_retention(
    orders: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Compute selected-window customer cohorts from distinct IDs and purchase months."""
    columns = ["cohort_month", "period_number", "retention_pct", "customers"]
    if orders.empty:
        return pd.DataFrame(columns=columns)
    frame = orders.dropna(
        subset=["customer_unique_id", "order_id", "order_purchase_timestamp"]
    ).drop_duplicates(["customer_unique_id", "order_id"])
    frame["activity_month"] = frame["order_purchase_timestamp"].dt.to_period("M")
    first_month = frame.groupby("customer_unique_id")["activity_month"].min()
    frame["cohort_month"] = frame["customer_unique_id"].map(first_month)
    selected_start = pd.Period(start_date, freq="M")
    selected_end = pd.Period(end_date, freq="M")
    frame = frame.loc[
        frame["cohort_month"].between(selected_start, selected_end)
        & frame["activity_month"].le(selected_end)
    ].copy()
    frame["period_number"] = (
        frame["activity_month"].astype("int64") - frame["cohort_month"].astype("int64")
    )
    counts = (
        frame.groupby(["cohort_month", "period_number"])["customer_unique_id"]
        .nunique()
        .rename("customers")
        .reset_index()
    )
    cohort_sizes = counts.loc[counts["period_number"].eq(0)].set_index("cohort_month")["customers"]
    counts["retention_pct"] = (
        counts["customers"] / counts["cohort_month"].map(cohort_sizes) * 100
    )
    counts["cohort_month"] = counts["cohort_month"].astype(str)
    return counts[columns].sort_values(["cohort_month", "period_number"])


def _money(value: object) -> str:
    return "—" if value is None or pd.isna(value) else f"R$ {float(value):,.2f}"


def _cards(summary: pd.DataFrame, orders: pd.DataFrame) -> None:
    customer_count = summary["customer_unique_id"].nunique()
    period_order_count = orders["order_id"].nunique()
    repeat_customers = int(summary["period_orders"].gt(1).sum())
    one_time_customers = int(summary["period_orders"].eq(1).sum())
    repeat_rate = repeat_customers / customer_count * 100 if customer_count else None
    total_revenue = summary["period_revenue"].sum(min_count=1)
    average_spending = (
        total_revenue / customer_count
        if customer_count and pd.notna(total_revenue)
        else None
    )
    average_orders = period_order_count / customer_count if customer_count else None
    known_rfm = summary["Monetary"].dropna()
    average_monetary = known_rfm.mean() if not known_rfm.empty else None

    cards = [
        ("Unique Customers", f"{customer_count:,}", "Selected-period distinct customer IDs"),
        ("Repeat Customers", f"{repeat_customers:,}", "More than one distinct order in selected period"),
        ("One-Time Customers", f"{one_time_customers:,}", "Exactly one distinct order in selected period"),
        ("Repeat Purchase Rate", f"{repeat_rate:.1f}%" if repeat_rate is not None else "—", "Repeat customers ÷ selected-period customers"),
        ("Average Customer Spending", _money(average_spending), "Selected-period product revenue ÷ customers"),
        ("Average Orders / Customer", f"{average_orders:.2f}" if average_orders is not None else "—", "Selected-period distinct orders ÷ customers"),
        ("Customer Revenue", _money(total_revenue), "Selected-period order product sales; excludes freight"),
        ("Average Customer Monetary", _money(average_monetary), "Mean saved lifetime RFM Monetary; precomputed snapshot"),
    ]
    for offset in range(0, len(cards), 4):
        cols = st.columns(4, gap="small")
        for col, (title, value, caption) in zip(cols, cards[offset : offset + 4]):
            col.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-label">{escape(title)}</div>
                  <div class="kpi-value">{escape(value)}</div>
                  <div class="kpi-caption">{escape(caption)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _layout(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=16, t=22, b=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#172033", size=12),
        hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF"),
        legend=dict(font=dict(color=MUTED)),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


def _segment_summary(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    return (
        summary.groupby("Customer_Segment", as_index=False, dropna=False)
        .agg(
            customers=("customer_unique_id", "nunique"),
            selected_revenue=("period_revenue", lambda values: values.sum(min_count=1)),
            avg_selected_spending=("period_revenue", "mean"),
            avg_lifetime_monetary=("Monetary", "mean"),
            avg_lifetime_frequency=("Frequency", "mean"),
            avg_lifetime_recency=("Recency", "mean"),
        )
        .sort_values("selected_revenue", ascending=False, na_position="last")
    )


def _render_segmentation(summary: pd.DataFrame, saved_summary: pd.DataFrame) -> None:
    table = _segment_summary(summary)
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Customer Segment Distribution</div>', unsafe_allow_html=True)
        if table.empty:
            st.info("No customer segment records match the selected filters.")
        else:
            fig = px.pie(
                table,
                names="Customer_Segment",
                values="customers",
                hole=0.63,
                color_discrete_sequence=PALETTE,
            )
            fig.update_traces(
                textinfo="percent",
                hovertemplate="%{label}<br>%{value:,} customers (%{percent})<extra></extra>",
            )
            show_chart(_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Selected-Period Revenue by Segment</div>', unsafe_allow_html=True)
        if table.empty:
            st.info("No segment revenue is available.")
        else:
            ordered = table.sort_values("selected_revenue")
            fig = px.bar(
                ordered,
                x="selected_revenue",
                y="Customer_Segment",
                orientation="h",
                custom_data=["customers", "avg_selected_spending"],
                labels={"selected_revenue": "Product revenue (R$)", "Customer_Segment": "Saved RFM segment"},
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(
                hovertemplate="%{y}<br>Revenue: R$ %{x:,.2f}<br>Customers: %{customdata[0]:,}"
                "<br>Average customer revenue: R$ %{customdata[1]:,.2f}<extra></extra>"
            )
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_layout(fig), width="stretch")
    st.markdown('<div class="section-title">Segment Comparison</div>', unsafe_allow_html=True)
    if table.empty:
        st.info("No segment comparison is available.")
    else:
        display = table.rename(
            columns={
                "Customer_Segment": "Saved RFM Segment",
                "customers": "Customers",
                "selected_revenue": "Selected-Period Product Revenue",
                "avg_selected_spending": "Avg Selected-Period Revenue / Customer",
                "avg_lifetime_monetary": "Avg Lifetime RFM Monetary",
                "avg_lifetime_frequency": "Avg Lifetime RFM Frequency",
                "avg_lifetime_recency": "Avg Lifetime RFM Recency (days)",
            }
        )
        st.dataframe(
            display.style.format(
                {
                    "Customers": "{:,.0f}",
                    "Selected-Period Product Revenue": lambda value: _money(value),
                    "Avg Selected-Period Revenue / Customer": lambda value: _money(value),
                    "Avg Lifetime RFM Monetary": lambda value: _money(value),
                    "Avg Lifetime RFM Frequency": "{:.2f}",
                    "Avg Lifetime RFM Recency (days)": "{:.0f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    with st.expander("Saved full-history RFM segment benchmark"):
        st.caption("This is the existing precomputed segment summary, not recalculated for the selected date range.")
        st.dataframe(saved_summary, width="stretch", hide_index=True)


def _render_rfm(summary: pd.DataFrame) -> None:
    usable = summary.dropna(subset=["Recency", "Frequency", "Monetary"]).copy()
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">RFM Segment Distribution</div>', unsafe_allow_html=True)
        if usable.empty:
            st.info("No saved RFM records match this selection.")
        else:
            counts = usable.groupby("Customer_Segment", as_index=False)["customer_unique_id"].nunique()
            counts = counts.rename(columns={"customer_unique_id": "customers"})
            fig = px.bar(
                counts.sort_values("customers"),
                x="customers",
                y="Customer_Segment",
                orientation="h",
                labels={"customers": "Customers", "Customer_Segment": "Saved RFM segment"},
                color_discrete_sequence=[CYAN],
            )
            show_chart(_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Revenue by RFM Segment</div>', unsafe_allow_html=True)
        if usable.empty:
            st.info("No RFM segment revenue is available.")
        else:
            rfm_rev = (
                usable.groupby("Customer_Segment", as_index=False)["Monetary"]
                .sum(min_count=1)
                .sort_values("Monetary")
            )
            fig = px.bar(
                rfm_rev,
                x="Monetary",
                y="Customer_Segment",
                orientation="h",
                labels={"Monetary": "Saved lifetime RFM Monetary (R$)", "Customer_Segment": "RFM segment"},
                color_discrete_sequence=[BLUE],
            )
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_layout(fig), width="stretch")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Recency vs Monetary Value</div>', unsafe_allow_html=True)
        if usable.empty:
            st.info("No complete RFM records are available.")
        else:
            fig = px.scatter(
                usable,
                x="Recency",
                y="Monetary",
                color="Customer_Segment",
                hover_data={"customer_unique_id": True, "Frequency": True},
                labels={"Recency": "Recency at saved reference date (days)", "Monetary": "Lifetime monetary (R$)"},
                color_discrete_sequence=PALETTE,
                opacity=0.6,
            )
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Frequency vs Monetary Value</div>', unsafe_allow_html=True)
        if usable.empty:
            st.info("No complete RFM records are available.")
        else:
            fig = px.scatter(
                usable,
                x="Frequency",
                y="Monetary",
                color="Customer_Segment",
                hover_data={"customer_unique_id": True, "Recency": True},
                labels={"Frequency": "Lifetime distinct orders", "Monetary": "Lifetime monetary (R$)"},
                color_discrete_sequence=PALETTE,
                opacity=0.6,
            )
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_layout(fig), width="stretch")
    if usable.empty:
        return
    rfm_table = (
        usable.groupby("Customer_Segment", as_index=False)
        .agg(
            customers=("customer_unique_id", "nunique"),
            avg_recency=("Recency", "mean"),
            avg_frequency=("Frequency", "mean"),
            avg_monetary=("Monetary", "mean"),
            total_monetary=("Monetary", lambda values: values.sum(min_count=1)),
        )
        .sort_values("total_monetary", ascending=False)
    )
    st.markdown('<div class="section-title">RFM Summary</div>', unsafe_allow_html=True)
    st.dataframe(
        rfm_table.style.format(
            {
                "customers": "{:,.0f}",
                "avg_recency": "{:.0f}",
                "avg_frequency": "{:.2f}",
                "avg_monetary": lambda value: _money(value),
                "total_monetary": lambda value: _money(value),
            }
        ),
        width="stretch",
        hide_index=True,
    )


def _render_repeat(orders: pd.DataFrame) -> None:
    frequency, mean_gap = selected_period_repeat_metrics(orders)
    repeat_count = int(frequency["orders"].gt(1).sum()) if not frequency.empty else 0
    one_time_count = int(frequency["orders"].eq(1).sum()) if not frequency.empty else 0
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Repeat vs One-Time Customers</div>', unsafe_allow_html=True)
        distribution = pd.DataFrame(
            {"Purchase pattern": ["Repeat (2+ orders)", "One-time (1 order)"], "Customers": [repeat_count, one_time_count]}
        )
        if distribution["Customers"].sum() == 0:
            st.info("No selected-period customer orders are available.")
        else:
            fig = px.pie(
                distribution,
                names="Purchase pattern",
                values="Customers",
                hole=0.64,
                color_discrete_sequence=[BLUE, CYAN],
            )
            fig.update_traces(textinfo="percent", hovertemplate="%{label}<br>%{value:,} customers (%{percent})<extra></extra>")
            show_chart(_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Purchase Frequency Distribution</div>', unsafe_allow_html=True)
        if frequency.empty:
            st.info("No purchase frequency is available.")
        else:
            counts = frequency["orders"].value_counts().sort_index().rename_axis("orders").reset_index(name="customers")
            fig = px.bar(
                counts,
                x="orders",
                y="customers",
                labels={"orders": "Distinct orders per customer", "customers": "Customers"},
                color_discrete_sequence=[CYAN],
            )
            show_chart(_layout(fig), width="stretch")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Orders per Customer</div>', unsafe_allow_html=True)
        if frequency.empty:
            st.info("No selected-period order counts are available.")
        else:
            fig = px.histogram(
                frequency,
                x="orders",
                nbins=max(5, min(20, int(frequency["orders"].max()))),
                labels={"orders": "Distinct orders in selected period", "count": "Customers"},
                color_discrete_sequence=[BLUE],
            )
            show_chart(_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Time Between Purchases</div>', unsafe_allow_html=True)
        if pd.isna(mean_gap):
            st.info("At least two dated orders per customer are required to calculate purchase gaps.")
        else:
            st.metric("Mean gap between consecutive selected-period purchases", f"{mean_gap:.1f} days")
            st.caption("Mean elapsed time across observed consecutive order pairs; not a forecast.")


def _render_spending(spending: pd.DataFrame) -> None:
    table = (
        spending.dropna(subset=["spending"])
        .groupby("Spending_Segment", as_index=False)
        .agg(
            customers=("customer_unique_id", "nunique"),
            revenue=("spending", lambda values: values.sum(min_count=1)),
            average_spending=("spending", "mean"),
            median_spending=("spending", "median"),
        )
        .sort_values("average_spending")
    )
    st.caption(
        f"Lifetime spending segments reuse the EDA cut points: Low Value ≤ R$ {SPENDING_LOW_MAX:,.2f}; "
        f"Medium Value > R$ {SPENDING_LOW_MAX:,.2f} to R$ {SPENDING_MEDIUM_MAX:,.2f}; "
        f"High Value > R$ {SPENDING_MEDIUM_MAX:,.2f}. Spending is recorded payment value, not product revenue."
    )
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Lifetime Spending Segment Distribution</div>', unsafe_allow_html=True)
        if table.empty:
            st.info("No saved-RFM customers with lifetime payment records match this selection.")
        else:
            fig = px.pie(
                table,
                names="Spending_Segment",
                values="customers",
                hole=0.64,
                color_discrete_sequence=[CYAN, BLUE, AMBER],
            )
            fig.update_traces(textinfo="percent", hovertemplate="%{label}<br>%{value:,} customers (%{percent})<extra></extra>")
            show_chart(_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Payment Spending by Segment</div>', unsafe_allow_html=True)
        if table.empty:
            st.info("No lifetime payment spending is available.")
        else:
            fig = px.bar(
                table.sort_values("revenue"),
                x="revenue",
                y="Spending_Segment",
                orientation="h",
                custom_data=["customers", "average_spending"],
                labels={"revenue": "Lifetime payment value (R$)", "Spending_Segment": "Spending segment"},
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(
                hovertemplate="%{y}<br>Payment value: R$ %{x:,.2f}<br>Customers: %{customdata[0]:,}"
                "<br>Average spending: R$ %{customdata[1]:,.2f}<extra></extra>"
            )
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_layout(fig), width="stretch")
    if not table.empty:
        st.dataframe(
            table.style.format(
                {
                    "customers": "{:,.0f}",
                    "revenue": lambda value: _money(value),
                    "average_spending": lambda value: _money(value),
                    "median_spending": lambda value: _money(value),
                }
            ),
            width="stretch",
            hide_index=True,
        )
        high_value = spending.loc[
            spending["Spending_Segment"].eq("High Value"), "spending"
        ].dropna()
        if not high_value.empty:
            fig = px.histogram(
                high_value.to_frame(name="spending"),
                x="spending",
                nbins=35,
                labels={"spending": "Lifetime payment spending (R$)", "count": "Customers"},
                color_discrete_sequence=[CYAN],
            )
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            st.markdown('<div class="section-title">Lifetime Customer Spending Distribution</div>', unsafe_allow_html=True)
            show_chart(_layout(fig), width="stretch")


def _render_retention(
    summary: pd.DataFrame,
    all_orders: pd.DataFrame,
    start_date: date,
    end_date: date,
) -> None:
    valid = summary.dropna(subset=["Recency"]).copy()
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Saved Customer Recency Distribution</div>', unsafe_allow_html=True)
        if valid.empty:
            st.info("No saved RFM recency values match this selection.")
        else:
            fig = px.histogram(
                valid,
                x="Recency",
                nbins=35,
                labels={"Recency": "Days since last purchase at saved RFM reference date", "count": "Customers"},
                color_discrete_sequence=[BLUE],
            )
            fig.add_vline(x=409, line_dash="dash", line_color=AMBER, annotation_text="Existing RFM boundary")
            show_chart(_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Monthly Active Customers</div>', unsafe_allow_html=True)
        activity = all_orders.dropna(
            subset=["customer_unique_id", "order_purchase_timestamp"]
        ).copy()
        activity = activity.loc[
            activity["order_purchase_timestamp"].dt.date.ge(start_date)
            & activity["order_purchase_timestamp"].dt.date.le(end_date)
        ]
        if activity.empty:
            st.info("No valid customer activity dates match this selection.")
        else:
            activity["month"] = activity["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
            active = (
                activity.groupby("month")["customer_unique_id"]
                .nunique()
                .rename("customers")
                .reset_index()
            )
            fig = px.line(
                active,
                x="month",
                y="customers",
                markers=True,
                labels={"month": "Purchase month", "customers": "Distinct active customers"},
            )
            fig.update_traces(line=dict(color=CYAN, width=3))
            fig.update_xaxes(tickformat="%b %Y")
            show_chart(_layout(fig), width="stretch")

    recency_cutoff = 409
    high_value_cutoff = valid["Monetary"].quantile(0.90) if not valid.empty else np.nan
    inactive = valid.loc[
        valid["Recency"].gt(recency_cutoff)
        & valid["Monetary"].ge(high_value_cutoff)
    ].sort_values("Monetary", ascending=False)
    st.markdown('<div class="section-title">Historical High-Value Inactivity Proxy</div>', unsafe_allow_html=True)
    if inactive.empty:
        st.info("No customers meet the displayed historical recency and monetary criteria.")
    else:
        st.write(
            f"{len(inactive):,} customers in this selection have saved RFM Recency above "
            f"{recency_cutoff} days and Monetary in the selected customers’ top decile "
            f"(≥ {_money(high_value_cutoff)}). This is a retention review cohort, not a churn classification."
        )
        st.dataframe(
            inactive[
                ["customer_unique_id", "Recency", "Frequency", "Monetary", "Customer_Segment"]
            ].head(20).style.format(
                {
                    "Recency": "{:,.0f}",
                    "Frequency": "{:,.0f}",
                    "Monetary": lambda value: _money(value),
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.caption("Customer IDs are pseudonymous source identifiers; no names or contact data are shown.")


def _render_geography(orders: pd.DataFrame) -> None:
    if orders.empty:
        st.info("No geographic records match the selected filters.")
        return
    order_customers = orders.dropna(subset=["customer_unique_id"]).copy()
    state_orders = (
        order_customers.groupby(["customer_state", "customer_unique_id"], dropna=False)
        .agg(
            orders=("order_id", "nunique"),
            revenue=("total_sales", lambda values: values.sum(min_count=1)),
        )
        .reset_index()
    )
    geo = (
        state_orders.groupby("customer_state", dropna=False)
        .agg(
            customers=("customer_unique_id", "nunique"),
            revenue=("revenue", lambda values: values.sum(min_count=1)),
            average_spending=("revenue", "mean"),
        )
        .reset_index()
    )
    state_repeat = (
        state_orders.assign(repeat=state_orders["orders"].gt(1))
        .groupby("customer_state", dropna=False)["repeat"]
        .mean()
        .mul(100)
        .rename("repeat_rate")
        .reset_index()
    )
    geo = geo.merge(state_repeat, on="customer_state", validate="one_to_one").sort_values(
        "revenue", ascending=False, na_position="last"
    )
    geo["customer_state"] = geo["customer_state"].fillna("(Missing state)")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Customers by State</div>', unsafe_allow_html=True)
        top = geo.sort_values("customers").tail(10)
        fig = px.bar(
            top,
            x="customers",
            y="customer_state",
            orientation="h",
            labels={"customers": "Distinct customers", "customer_state": "State"},
            color_discrete_sequence=[CYAN],
        )
        show_chart(_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Product Revenue by State</div>', unsafe_allow_html=True)
        top = geo.sort_values("revenue").tail(10)
        fig = px.bar(
            top,
            x="revenue",
            y="customer_state",
            orientation="h",
            labels={"revenue": "Selected-period product revenue (R$)", "customer_state": "State"},
            color_discrete_sequence=[BLUE],
        )
        fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
        show_chart(_layout(fig), width="stretch")
    st.markdown('<div class="section-title">State Customer Metrics</div>', unsafe_allow_html=True)
    st.dataframe(
        geo.style.format(
            {
                "customers": "{:,.0f}",
                "revenue": lambda value: _money(value),
                "average_spending": lambda value: _money(value),
                "repeat_rate": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )


def _render_cohorts(
    population_orders: pd.DataFrame,
    filters: CustomerFilters,
) -> None:
    st.caption(
        "Cohorts use each customer’s first observed order within the filtered order-status/state scope. "
        "The heatmap covers observed selected-window months only; recent cohorts have shorter follow-up."
    )
    retention = cohort_retention(
        population_orders,
        filters.start_date,
        filters.end_date,
    )
    if retention.empty:
        st.info("The selected period and filters do not contain enough customer purchase activity for cohorts.")
        return
    pivot = retention.pivot(
        index="cohort_month",
        columns="period_number",
        values="retention_pct",
    ).sort_index()
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale=["#F4F7FB", "#93C5FD", BLUE, NAVY],
        labels={"x": "Months since first observed purchase", "y": "Cohort month", "color": "Retained (%)"},
        text_auto=".0f",
    )
    fig.update_traces(
        hovertemplate="Cohort: %{y}<br>Months since first: %{x}<br>Retention: %{z:.1f}%<extra></extra>"
    )
    fig.update_layout(coloraxis_colorbar_ticksuffix="%")
    show_chart(_layout(fig, max(340, min(650, 28 * len(pivot)))), width="stretch")


def _render_insights(
    summary: pd.DataFrame,
    orders: pd.DataFrame,
    spending: pd.DataFrame,
) -> None:
    st.markdown('<div class="section-title">Customer Intelligence Insights</div>', unsafe_allow_html=True)
    insights = []
    segment = _segment_summary(summary)
    if not segment.empty:
        top = segment.sort_values("selected_revenue", ascending=False).iloc[0]
        insights.append(
            ("Highest segment revenue", f"{top['Customer_Segment']} · {_money(top['selected_revenue'])}")
        )
    else:
        insights.append(("Highest segment revenue", "Unavailable in this selection"))

    freq, _ = selected_period_repeat_metrics(orders)
    customers = len(freq)
    repeat = int(freq["orders"].gt(1).sum()) if customers else 0
    rate = repeat / customers * 100 if customers else None
    insights.append(
        ("Selected-period repeat rate", f"{rate:.1f}%" if rate is not None else "Unavailable")
    )

    if not spending.empty:
        high = spending.loc[spending["Spending_Segment"].eq("High Value")]
        high_count = high["customer_unique_id"].nunique()
        insights.append(("High-spending customers", f"{high_count:,} in selected customers"))
    else:
        insights.append(("High-spending customers", "Unavailable"))

    inactive_count = 0
    if {"Recency", "Monetary"}.issubset(summary.columns):
        known = summary.dropna(subset=["Recency", "Monetary"])
        if not known.empty:
            cutoff = known["Monetary"].quantile(0.90)
            inactive_count = int((known["Recency"].gt(409) & known["Monetary"].ge(cutoff)).sum())
    insights.append(("Retention review cohort", f"{inactive_count:,} high-value / long-recency customers"))
    cols = st.columns(4, gap="small")
    for col, (label, value) in zip(cols, insights):
        col.markdown(
            f'<div class="insight-card"><div class="insight-label">{escape(label)}</div>'
            f'<div class="insight-value">{escape(value)}</div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        "Retention review uses Recency >409 days and saved Monetary ≥ the selected customers’ 90th percentile. "
        "It is an analytical flag, not a churn claim."
    )


def render_customer_intelligence(data: Dict[str, pd.DataFrame]) -> None:
    """Render the Customer Intelligence page from saved customer RFM outputs."""
    try:
        validate_customer_data(data)
        filters = _read_filters(data)
    except (ValueError, KeyError) as exc:
        st.error(f"Customer Intelligence could not validate the data: {exc}")
        return

    # Keep an all-history, state/status/segment-filtered population for RFM,
    # lifetime spending, cohort first-purchase dates, and activity trends.
    full_dates = data["orders"]["order_purchase_timestamp"].dropna()
    full_scope = CustomerFilters(
        full_dates.min().date(),
        full_dates.max().date(),
        filters.state,
        filters.segment,
        filters.status,
    )
    population_orders, population_rfm = filter_customer_orders(data, full_scope)
    if filters == full_scope:
        period_orders, selected_rfm = population_orders, population_rfm
    else:
        period_orders, selected_rfm = filter_customer_orders(data, filters)
    summary = build_customer_summary(period_orders, selected_rfm)

    rfm_lookup = population_rfm[
        ["customer_unique_id", "Recency", "Frequency", "Monetary", "Customer_Segment"]
    ]
    lifetime_spending = segment_lifetime_spending(population_orders).rename(
        columns={"lifetime_payment_spending": "spending"}
    )
    spending_for_selected = summary[["customer_unique_id"]].drop_duplicates().merge(
        lifetime_spending,
        on="customer_unique_id",
        how="left",
        validate="one_to_one",
    ) if not summary.empty else lifetime_spending.iloc[0:0].copy()

    st.markdown('<div class="page-eyebrow">CommerceIQ · Customer Analytics</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Customer Intelligence</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Understand customer value, purchasing behavior, segment mix and retention patterns.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Selected-period orders: {filters.start_date:%d %b %Y} – {filters.end_date:%d %b %Y}. "
        "Saved RFM and spending metrics are lifetime snapshots based on historical source analysis."
    )
    _cards(summary, period_orders)
    if period_orders.empty:
        st.info("No customer orders match these filters. Broaden the date range or reset the customer filters.")
        return

    _render_insights(summary, period_orders, spending_for_selected)
    _render_tabs(summary, data["customer_segment_summary"], period_orders, spending_for_selected, population_orders, rfm_lookup, filters)

    rfm_coverage = summary["Monetary"].notna().sum()
    st.caption(
        f"Selected-period behavior uses {summary['customer_unique_id'].nunique():,} distinct customers and "
        f"{period_orders['order_id'].nunique():,} distinct orders. "
        f"Saved RFM coverage: {rfm_coverage:,} customers. "
        "Product revenue comes from the order-level prepared master (one row per order); payment spending is "
        "aggregated separately from that same one-row-per-order source. No customer names are inferred."
    )


@st.fragment
def _render_tabs(summary, segment_summary, period_orders, spending_for_selected, population_orders, rfm_lookup, filters):
    segment_tab, rfm_tab, repeat_tab, spending_tab, retention_tab, geo_tab, cohort_tab = st.tabs(
        [
            "Segmentation",
            "RFM Analysis",
            "Repeat Purchases",
            "Spending",
            "Retention",
            "Geography",
            "Cohorts",
        ],
        key="customer_intelligence_tabs", on_change="rerun",
    )
    if segment_tab.open:
        with segment_tab:
            _render_segmentation(summary, segment_summary)
    if rfm_tab.open:
        with rfm_tab:
            _render_rfm(summary)
    if repeat_tab.open:
        with repeat_tab:
            _render_repeat(period_orders)
    if spending_tab.open:
        with spending_tab:
            _render_spending(spending_for_selected)
    if retention_tab.open:
        with retention_tab:
            _render_retention(
                build_customer_summary(population_orders, rfm_lookup),
                population_orders,
                filters.start_date,
                filters.end_date,
            )
    if geo_tab.open:
        with geo_tab:
            _render_geography(period_orders)
    if cohort_tab.open:
        with cohort_tab:
            _render_cohorts(population_orders, filters)
