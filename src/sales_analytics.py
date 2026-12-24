"""Sales Analytics page built from CommerceIQ's prepared order, item, and payment data."""

from dataclasses import dataclass
from datetime import date, timedelta
from html import escape
from typing import Dict, Optional, Tuple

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
ALL_CATEGORIES = "All categories"
ALL_STATUSES = "All statuses"
ALL_PAYMENT_TYPES = "All payment types"
MISSING_STATE = "(Missing state)"
MISSING_CATEGORY = "(Uncategorized)"
MISSING_STATUS = "(Missing status)"
MISSING_PAYMENT_TYPE = "(Missing payment type)"


@dataclass(frozen=True)
class SalesFilters:
    start_date: date
    end_date: date
    customer_state: str
    product_category: str
    order_status: str
    payment_type: str


def validate_sales_data(data: Dict[str, pd.DataFrame]) -> None:
    """Reject duplicate analytical keys or orphaned records rather than double-counting."""
    primary_keys = {
        "orders": ["order_id"],
        "product_sales": ["order_id", "order_item_id"],
        "payments": ["order_id", "payment_sequential"],
        "sellers": ["seller_id"],
    }
    for name, columns in primary_keys.items():
        frame = data[name]
        if frame[columns].isna().any(axis=None):
            raise ValueError(f"{name} contains missing values in its analytical key.")
        if frame.duplicated(columns).any():
            key = " + ".join(columns)
            raise ValueError(f"{name} contains duplicate records for key: {key}.")

    order_ids = set(data["orders"]["order_id"])
    item_order_ids = set(data["product_sales"]["order_id"])
    payment_order_ids = set(data["payments"]["order_id"])
    seller_ids = set(data["sellers"]["seller_id"])
    missing_item_orders = item_order_ids - order_ids
    missing_payment_orders = payment_order_ids - order_ids
    missing_sellers = set(data["product_sales"]["seller_id"]) - seller_ids
    if missing_item_orders:
        raise ValueError(
            f"{len(missing_item_orders):,} item order IDs have no matching order record."
        )
    if missing_payment_orders:
        raise ValueError(
            f"{len(missing_payment_orders):,} payment order IDs have no matching order record."
        )
    if missing_sellers:
        raise ValueError(f"{len(missing_sellers):,} item seller IDs have no seller lookup record.")


def _date_range_value(value: object, min_date: date) -> Tuple[date, date]:
    if isinstance(value, (tuple, list)):
        if not value:
            return min_date, min_date
        if len(value) == 1:
            return value[0], value[0]
        return value[0], value[1]
    return value, value


def _render_sales_filters(data: Dict[str, pd.DataFrame]) -> SalesFilters:
    orders = data["orders"]
    valid_dates = orders["order_purchase_timestamp"].dropna()
    if valid_dates.empty:
        raise ValueError("No valid order purchase dates are available for filtering.")
    min_date = valid_dates.min().date()
    max_date = valid_dates.max().date()

    states = sorted(orders["customer_state"].dropna().astype(str).unique())
    categories = sorted(
        data["product_sales"]["product_category_name_english"]
        .dropna()
        .astype(str)
        .unique()
    )
    statuses = sorted(orders["order_status"].dropna().astype(str).unique())
    payment_types = sorted(data["payments"]["payment_type"].dropna().astype(str).unique())

    with st.sidebar:
        st.markdown('<div class="nav-label">Sales filters</div>', unsafe_allow_html=True)
        default_filters = {
            "sales_date_range": (min_date, max_date),
            "sales_state": ALL_STATES,
            "sales_category": ALL_CATEGORIES,
            "sales_status": ALL_STATUSES,
            "sales_payment_type": ALL_PAYMENT_TYPES,
        }
        if st.button("Reset Sales Filters", width="stretch", key="sales_reset"):
            for key, value in default_filters.items():
                st.session_state[key] = value
        for key, value in default_filters.items():
            st.session_state.setdefault(key, value)

        selected_range = st.date_input(
            "Order purchase date",
            min_value=min_date,
            max_value=max_date,
            key="sales_date_range",
            help="The order-level purchase timestamp defines the selected period.",
        )
        start_date, end_date = _date_range_value(selected_range, min_date)

        state_options = [ALL_STATES] + states
        if orders["customer_state"].isna().any():
            state_options.append(MISSING_STATE)
        customer_state = st.selectbox(
            "Customer state", state_options, key="sales_state"
        )

        category_options = [ALL_CATEGORIES] + categories
        if data["product_sales"]["product_category_name_english"].isna().any():
            category_options.append(MISSING_CATEGORY)
        product_category = st.selectbox(
            "Product category", category_options, key="sales_category"
        )

        status_options = [ALL_STATUSES] + statuses
        if orders["order_status"].isna().any():
            status_options.append(MISSING_STATUS)
        order_status = st.selectbox(
            "Order status", status_options, key="sales_status"
        )

        payment_options = [ALL_PAYMENT_TYPES] + payment_types
        if data["payments"]["payment_type"].isna().any():
            payment_options.append(MISSING_PAYMENT_TYPE)
        payment_type = st.selectbox(
            "Payment type", payment_options, key="sales_payment_type"
        )
        st.caption("A payment-type selection limits analysis to orders with that recorded method.")
        st.markdown(
            """
            <div class="sidebar-footer">
              CommerceIQ Analytics &nbsp;·&nbsp; v1.0.0<br>
              Historical dataset; not a live market feed.
            </div>
            """,
            unsafe_allow_html=True,
        )

    return SalesFilters(
        start_date=start_date,
        end_date=end_date,
        customer_state=customer_state,
        product_category=product_category,
        order_status=order_status,
        payment_type=payment_type,
    )


def filter_sales_data(
    data: Dict[str, pd.DataFrame],
    filters: SalesFilters,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply shared order criteria, then category/payment criteria at their own grain."""
    orders = data["orders"]
    purchase_dates = orders["order_purchase_timestamp"]
    order_mask = (
        purchase_dates.notna()
        & purchase_dates.dt.date.ge(filters.start_date)
        & purchase_dates.dt.date.le(filters.end_date)
    )

    if filters.customer_state == MISSING_STATE:
        order_mask &= orders["customer_state"].isna()
    elif filters.customer_state != ALL_STATES:
        order_mask &= orders["customer_state"].astype(str).eq(filters.customer_state)

    if filters.order_status == MISSING_STATUS:
        order_mask &= orders["order_status"].isna()
    elif filters.order_status != ALL_STATUSES:
        order_mask &= orders["order_status"].astype(str).eq(filters.order_status)

    candidate_orders = orders.loc[order_mask]
    selected_ids = set(candidate_orders["order_id"].dropna())

    items = data["product_sales"]
    item_mask = items["order_id"].astype(object).isin(selected_ids)
    if filters.product_category == MISSING_CATEGORY:
        item_mask &= items["product_category_name_english"].isna()
    elif filters.product_category != ALL_CATEGORIES:
        item_mask &= items["product_category_name_english"].astype(str).eq(
            filters.product_category
        )
    candidate_items = items.loc[item_mask]
    if filters.product_category != ALL_CATEGORIES:
        selected_ids.intersection_update(candidate_items["order_id"].dropna())

    payments = data["payments"]
    payment_mask = payments["order_id"].astype(object).isin(selected_ids)
    if filters.payment_type == MISSING_PAYMENT_TYPE:
        payment_mask &= payments["payment_type"].isna()
    elif filters.payment_type != ALL_PAYMENT_TYPES:
        payment_mask &= payments["payment_type"].astype(str).eq(filters.payment_type)
    candidate_payments = payments.loc[payment_mask]
    if filters.payment_type != ALL_PAYMENT_TYPES:
        selected_ids.intersection_update(candidate_payments["order_id"].dropna())

    filtered_orders = candidate_orders.loc[
        candidate_orders["order_id"].astype(object).isin(selected_ids)
    ].copy()
    filtered_items = candidate_items.loc[
        candidate_items["order_id"].astype(object).isin(selected_ids)
    ].copy()
    filtered_payments = candidate_payments.loc[
        candidate_payments["order_id"].astype(object).isin(selected_ids)
    ].copy()
    return filtered_orders, filtered_items, filtered_payments


def currency(value: object) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"R$ {float(value):,.2f}"


def _sum_or_missing(values: pd.Series) -> float:
    return values.sum(min_count=1)


def _sales_revenue(items: pd.DataFrame) -> float:
    return _sum_or_missing(items["price"])


def _money_card(
    label: str,
    value: str,
    caption: str,
) -> str:
    return (
        '<div class="kpi-card">'
        f'<div class="kpi-label">{escape(label)}</div>'
        f'<div class="kpi-value">{escape(value)}</div>'
        f'<div class="kpi-caption">{escape(caption)}</div>'
        "</div>"
    )


def _render_kpis(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    growth: Optional[float],
) -> None:
    total_revenue = _sales_revenue(items)
    order_count = orders["order_id"].nunique(dropna=True)
    item_count = int(items["order_item_id"].notna().sum())
    valid_price_count = int(items["price"].notna().sum())
    total_freight = _sum_or_missing(items["freight_value"])
    item_order_count = items["order_id"].nunique(dropna=True)

    product_aov = total_revenue / order_count if order_count and pd.notna(total_revenue) else None
    average_price = (
        total_revenue / valid_price_count
        if valid_price_count and pd.notna(total_revenue)
        else None
    )
    average_items = item_count / item_order_count if item_order_count else None
    growth_label = f"{growth:+.1f}%" if growth is not None else "—"
    growth_caption = (
        "Versus the equal-length prior period"
        if growth is not None
        else "Unavailable: no complete comparable prior period"
    )

    cards = [
        ("Total Product Revenue", currency(total_revenue), "Sum of item price; excludes freight"),
        ("Total Orders", f"{order_count:,}", "Distinct matching order IDs"),
        ("Items Sold", f"{item_count:,}", "Count of item records"),
        ("Product-Sales AOV", currency(product_aov), "Product revenue ÷ distinct matching orders"),
        ("Average Selling Price", currency(average_price), "Product revenue ÷ items with a valid price"),
        ("Total Freight", currency(total_freight), "Sum of item-level freight"),
        ( "Revenue Growth", growth_label, growth_caption),
        (
            "Average Items / Order",
            f"{average_items:.2f}" if average_items is not None else "—",
            "Item records ÷ orders represented in item data",
        ),
    ]
    for offset in range(0, len(cards), 4):
        columns = st.columns(4, gap="small")
        for column, (label, value, caption) in zip(columns, cards[offset : offset + 4]):
            column.markdown(
                _money_card(label, value, caption),
                unsafe_allow_html=True,
            )


def _plot_layout(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=16, t=24, b=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#172033", size=12),
        hoverlabel=dict(bgcolor=NAVY, font_color="#FFFFFF"),
        legend=dict(font=dict(color=MUTED)),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


def monthly_revenue(items: pd.DataFrame) -> pd.DataFrame:
    frame = items.loc[
        items["order_purchase_timestamp"].notna() & items["price"].notna(),
        ["order_purchase_timestamp", "price"],
    ].copy()
    if frame.empty:
        return pd.DataFrame(columns=["month", "revenue"])
    frame["month"] = frame["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    return (
        frame.groupby("month", as_index=False, sort=True)["price"]
        .sum(min_count=1)
        .rename(columns={"price": "revenue"})
        .sort_values("month")
    )


def monthly_growth(monthly: pd.DataFrame) -> pd.DataFrame:
    result = monthly.copy()
    if result.empty:
        result["growth_pct"] = pd.Series(dtype="float64")
        return result
    previous = result["revenue"].shift(1)
    result["growth_pct"] = np.where(
        previous.notna() & previous.ne(0),
        (result["revenue"] - previous) / previous * 100,
        np.nan,
    )
    return result


def category_performance(items: pd.DataFrame) -> pd.DataFrame:
    if items.empty:
        return pd.DataFrame(
            columns=["category", "revenue", "units", "average_price", "freight", "freight_share"]
        )
    frame = items.assign(
        category=items["product_category_name_english"].fillna(MISSING_CATEGORY)
    )
    result = (
        frame.groupby("category", as_index=False, dropna=False)
        .agg(
            revenue=("price", lambda values: values.sum(min_count=1)),
            units=("order_item_id", "count"),
            average_price=("price", "mean"),
            freight=("freight_value", lambda values: values.sum(min_count=1)),
        )
    )
    total_revenue = result["revenue"].sum(min_count=1)
    result["revenue_contribution_pct"] = (
        result["revenue"] / total_revenue * 100
        if pd.notna(total_revenue) and total_revenue != 0
        else np.nan
    )
    result["freight_share"] = np.where(
        result["revenue"].notna() & result["revenue"].ne(0),
        result["freight"] / result["revenue"] * 100,
        np.nan,
    )
    return result.sort_values("revenue", ascending=False, na_position="last")


def product_performance(items: pd.DataFrame) -> pd.DataFrame:
    if items.empty:
        return pd.DataFrame(columns=["product_id", "revenue", "units", "average_price"])
    result = (
        items.groupby("product_id", as_index=False)
        .agg(
            revenue=("price", lambda values: values.sum(min_count=1)),
            units=("order_item_id", "count"),
            average_price=("price", "mean"),
        )
        .sort_values("revenue", ascending=False, na_position="last")
    )
    return result


def seller_performance(
    items: pd.DataFrame,
    sellers: pd.DataFrame,
) -> pd.DataFrame:
    if items.empty:
        return pd.DataFrame(
            columns=[
                "seller_id",
                "revenue",
                "units",
                "average_price",
                "orders",
                "seller_city",
                "seller_state",
            ]
        )
    result = (
        items.groupby("seller_id", as_index=False)
        .agg(
            revenue=("price", lambda values: values.sum(min_count=1)),
            units=("order_item_id", "count"),
            average_price=("price", "mean"),
            orders=("order_id", "nunique"),
        )
        .merge(
            sellers[["seller_id", "seller_city", "seller_state"]],
            on="seller_id",
            how="left",
            validate="one_to_one",
        )
        .sort_values("revenue", ascending=False, na_position="last")
    )
    return result


def state_performance(
    items: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    if items.empty:
        return pd.DataFrame(columns=["customer_state", "revenue", "freight", "units"])
    state_by_order = orders[["order_id", "customer_state"]]
    frame = items.merge(
        state_by_order,
        on="order_id",
        how="left",
        validate="many_to_one",
    )
    return (
        frame.groupby("customer_state", as_index=False, dropna=False)
        .agg(
            revenue=("price", lambda values: values.sum(min_count=1)),
            freight=("freight_value", lambda values: values.sum(min_count=1)),
            units=("order_item_id", "count"),
        )
        .sort_values("revenue", ascending=False, na_position="last")
    )


def payment_performance(payments: pd.DataFrame) -> pd.DataFrame:
    if payments.empty:
        return pd.DataFrame(
            columns=["payment_type", "payment_value", "payments", "orders", "share_pct"]
        )
    frame = payments.assign(
        method=payments["payment_type"].fillna(MISSING_PAYMENT_TYPE)
    )
    result = (
        frame.groupby("method", as_index=False)
        .agg(
            payment_value=("payment_value", lambda values: values.sum(min_count=1)),
            payments=("payment_sequential", "count"),
            orders=("order_id", "nunique"),
        )
        .rename(columns={"method": "payment_type"})
        .sort_values("payment_value", ascending=False, na_position="last")
    )
    total = result["payment_value"].sum(min_count=1)
    result["share_pct"] = (
        result["payment_value"] / total * 100
        if pd.notna(total) and total != 0
        else np.nan
    )
    return result


def _weekly_revenue(items: pd.DataFrame) -> pd.DataFrame:
    frame = items.loc[
        items["order_purchase_timestamp"].notna() & items["price"].notna(),
        ["order_purchase_timestamp", "price"],
    ].copy()
    if frame.empty:
        return pd.DataFrame(columns=["week", "revenue"])
    frame["week"] = frame["order_purchase_timestamp"].dt.to_period("W-SUN").dt.start_time
    return (
        frame.groupby("week", as_index=False)["price"]
        .sum(min_count=1)
        .rename(columns={"price": "revenue"})
        .sort_values("week")
    )


def _weekday_revenue(items: pd.DataFrame) -> pd.DataFrame:
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    frame = items.loc[
        items["order_purchase_timestamp"].notna() & items["price"].notna(),
        ["order_purchase_timestamp", "price"],
    ].copy()
    if frame.empty:
        return pd.DataFrame(columns=["weekday", "revenue", "active_days"])
    frame["day"] = frame["order_purchase_timestamp"].dt.normalize()
    frame["weekday"] = frame["order_purchase_timestamp"].dt.day_name()
    result = (
        frame.groupby("weekday", as_index=False)
        .agg(revenue=("price", lambda values: values.sum(min_count=1)), active_days=("day", "nunique"))
    )
    result["weekday"] = pd.Categorical(result["weekday"], categories=names, ordered=True)
    return result.sort_values("weekday")


def _freight_monthly(items: pd.DataFrame) -> pd.DataFrame:
    frame = items.loc[
        items["order_purchase_timestamp"].notna() & items["freight_value"].notna(),
        ["order_purchase_timestamp", "freight_value"],
    ].copy()
    if frame.empty:
        return pd.DataFrame(columns=["month", "freight"])
    frame["month"] = frame["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    return (
        frame.groupby("month", as_index=False)["freight_value"]
        .sum(min_count=1)
        .rename(columns={"freight_value": "freight"})
        .sort_values("month")
    )


def _growth_for_period(
    data: Dict[str, pd.DataFrame],
    filters: SalesFilters,
    current_revenue: float,
) -> Optional[float]:
    duration = (filters.end_date - filters.start_date).days + 1
    previous_end = filters.start_date - timedelta(days=1)
    previous_start = previous_end - timedelta(days=duration - 1)
    first_available = data["orders"]["order_purchase_timestamp"].min().date()
    if previous_start < first_available:
        return None

    previous_filters = SalesFilters(
        start_date=previous_start,
        end_date=previous_end,
        customer_state=filters.customer_state,
        product_category=filters.product_category,
        order_status=filters.order_status,
        payment_type=filters.payment_type,
    )
    _, previous_items, _ = filter_sales_data(data, previous_filters)
    previous_revenue = _sales_revenue(previous_items)
    if (
        pd.isna(previous_revenue)
        or previous_revenue == 0
        or pd.isna(current_revenue)
    ):
        return None
    return (current_revenue - previous_revenue) / previous_revenue * 100


def _render_revenue_section(
    items: pd.DataFrame,
    monthly: pd.DataFrame,
    weekdays: pd.DataFrame,
) -> None:
    growth = monthly_growth(monthly)
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Monthly Product Revenue</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Item price grouped by purchase month · freight excluded</div>',
            unsafe_allow_html=True,
        )
        if monthly.empty:
            st.info("No valid dated item revenue is available for this selection.")
        else:
            fig = px.line(
                monthly,
                x="month",
                y="revenue",
                markers=True,
                custom_data=["revenue"],
                labels={"month": "Purchase month", "revenue": "Product revenue (R$)"},
            )
            fig.update_traces(
                line=dict(color=BLUE, width=3),
                marker=dict(size=6, color=CYAN),
                hovertemplate="%{x|%B %Y}<br>Revenue: R$ %{y:,.2f}<extra></extra>",
            )
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            fig.update_xaxes(tickformat="%b %Y")
            show_chart(_plot_layout(fig), width="stretch")
            peak = monthly.loc[monthly["revenue"].idxmax()]
            low = monthly.loc[monthly["revenue"].idxmin()]
            st.caption(
                f"Peak: {peak['month']:%B %Y} ({currency(peak['revenue'])})"
                f" · Lowest: {low['month']:%B %Y} ({currency(low['revenue'])})"
            )
    with right:
        st.markdown('<div class="section-title">Month-over-Month Revenue Growth</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Change from the preceding calendar month; the first month and zero baselines are unavailable</div>',
            unsafe_allow_html=True,
        )
        valid_growth = growth.dropna(subset=["growth_pct"])
        if valid_growth.empty:
            st.info("Growth needs at least two months and a non-zero previous-month revenue.")
        else:
            valid_growth = valid_growth.assign(
                direction=np.where(valid_growth["growth_pct"] >= 0, "Increase", "Decrease")
            )
            fig = px.bar(
                valid_growth,
                x="month",
                y="growth_pct",
                color="direction",
                color_discrete_map={"Increase": GREEN, "Decrease": RED},
                labels={"month": "Month", "growth_pct": "Revenue change (%)"},
                hover_data={"direction": False, "growth_pct": ":.1f"},
            )
            fig.add_hline(y=0, line_color=GRID)
            fig.update_yaxes(ticksuffix="%", zeroline=False)
            fig.update_xaxes(tickformat="%b %Y")
            show_chart(_plot_layout(fig), width="stretch")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Revenue by Day of Week</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Total product revenue by purchase weekday; hover shows the number of dates represented</div>',
            unsafe_allow_html=True,
        )
        if weekdays.empty:
            st.info("No weekday revenue is available for this selection.")
        else:
            fig = px.bar(
                weekdays,
                x="weekday",
                y="revenue",
                custom_data=["active_days"],
                labels={"weekday": "Purchase weekday", "revenue": "Product revenue (R$)"},
                color_discrete_sequence=[CYAN],
            )
            fig.update_traces(
                hovertemplate="%{x}<br>Revenue: R$ %{y:,.2f}<br>Dates: %{customdata[0]}<extra></extra>"
            )
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_plot_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Weekly Revenue Distribution</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Weekly item-price totals across the selected period</div>',
            unsafe_allow_html=True,
        )
        weekly = _weekly_revenue(items)
        if weekly.empty:
            st.info("No weekly revenue is available for this selection.")
        else:
            fig = px.area(
                weekly,
                x="week",
                y="revenue",
                labels={"week": "Week starting", "revenue": "Product revenue (R$)"},
            )
            fig.update_traces(
                line=dict(color=BLUE, width=2),
                fillcolor="rgba(37,99,235,0.12)",
                hovertemplate="%{x|%d %b %Y}<br>Revenue: R$ %{y:,.2f}<extra></extra>",
            )
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_plot_layout(fig), width="stretch")


def _render_category_section(
    items: pd.DataFrame,
    categories: pd.DataFrame,
) -> None:
    left, right = st.columns(2, gap="medium")
    top_revenue = categories.head(10).sort_values("revenue", ascending=True)
    top_units = categories.sort_values("units", ascending=False).head(10).sort_values("units")
    with left:
        st.markdown('<div class="section-title">Top Categories by Product Revenue</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Sum of item price; labels include each category’s revenue contribution</div>',
            unsafe_allow_html=True,
        )
        if top_revenue.empty:
            st.info("No category revenue is available for this selection.")
        else:
            fig = px.bar(
                top_revenue,
                x="revenue",
                y="category",
                orientation="h",
                custom_data=["revenue_contribution_pct", "units"],
                labels={"revenue": "Product revenue (R$)", "category": "Category"},
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(
                hovertemplate="%{y}<br>Revenue: R$ %{x:,.2f}<br>Contribution: %{customdata[0]:.1f}%"
                "<br>Units: %{customdata[1]:,}<extra></extra>"
            )
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_plot_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Top Categories by Units Sold</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Count of actual order-item records</div>',
            unsafe_allow_html=True,
        )
        if top_units.empty:
            st.info("No item units are available for this selection.")
        else:
            fig = px.bar(
                top_units,
                x="units",
                y="category",
                orientation="h",
                labels={"units": "Item records", "category": "Category"},
                color_discrete_sequence=[CYAN],
            )
            fig.update_traces(hovertemplate="%{y}<br>Items: %{x:,}<extra></extra>")
            show_chart(_plot_layout(fig), width="stretch")

    left, right = st.columns([0.85, 1.15], gap="medium")
    with left:
        st.markdown('<div class="section-title">Revenue Contribution</div>', unsafe_allow_html=True)
        if categories.empty:
            st.info("No category contribution is available.")
        else:
            fig = px.treemap(
                categories,
                path=["category"],
                values="revenue",
                color="revenue",
                color_continuous_scale=["#DCEBFF", BLUE, NAVY],
                custom_data=["revenue_contribution_pct", "units"],
            )
            fig.update_traces(
                hovertemplate="%{label}<br>Revenue: R$ %{value:,.2f}<br>"
                "Contribution: %{customdata[0]:.1f}%<br>Units: %{customdata[1]:,}<extra></extra>"
            )
            fig.update_layout(coloraxis_showscale=False)
            show_chart(_plot_layout(fig, 370), width="stretch")
    with right:
        st.markdown('<div class="section-title">Top 10 Products by Revenue</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Product names are not present in the available catalog; products are identified by product ID</div>',
            unsafe_allow_html=True,
        )
        products = product_performance(items).head(10).copy()
        if products.empty:
            st.info("No product-level revenue is available for this selection.")
        else:
            products = products.rename(
                columns={
                    "product_id": "Product ID",
                    "revenue": "Product Revenue",
                    "units": "Items Sold",
                    "average_price": "Average Item Price",
                }
            )
            st.dataframe(
                products.style.format(
                    {
                        "Product Revenue": lambda value: currency(value),
                        "Items Sold": "{:,.0f}",
                        "Average Item Price": lambda value: currency(value),
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    st.markdown('<div class="section-title">Category Performance Matrix</div>', unsafe_allow_html=True)
    if categories.empty:
        st.info("No category performance is available for this selection.")
    else:
        matrix = categories.rename(
            columns={
                "category": "Category",
                "revenue": "Product Revenue",
                "units": "Units Sold",
                "average_price": "Average Item Price",
                "freight": "Freight Value",
                "revenue_contribution_pct": "Revenue Contribution (%)",
                "freight_share": "Freight / Revenue (%)",
            }
        )
        matrix = matrix[
            [
                "Category",
                "Product Revenue",
                "Units Sold",
                "Average Item Price",
                "Revenue Contribution (%)",
                "Freight Value",
                "Freight / Revenue (%)",
            ]
        ]
        st.dataframe(
            matrix.style.format(
                {
                    "Product Revenue": lambda value: currency(value),
                    "Units Sold": "{:,.0f}",
                    "Average Item Price": lambda value: currency(value),
                    "Revenue Contribution (%)": "{:.1f}%",
                    "Freight Value": lambda value: currency(value),
                    "Freight / Revenue (%)": "{:.1f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        top_units_category = categories.sort_values("units", ascending=False).iloc[0]
        high_value_category = categories.sort_values("average_price", ascending=False).iloc[0]
        st.caption(
            f"Highest unit volume: {top_units_category['category']} "
            f"({int(top_units_category['units']):,} items) · Highest average item price: "
            f"{high_value_category['category']} ({currency(high_value_category['average_price'])}). "
            "These are sales-value comparisons, not profit or margin estimates."
        )


def _render_seller_section(
    performance: pd.DataFrame,
    total_revenue: float,
) -> None:
    left, right = st.columns(2, gap="medium")
    top_revenue = performance.head(10).sort_values("revenue")
    top_volume = performance.sort_values("units", ascending=False).head(10).sort_values("units")
    with left:
        st.markdown('<div class="section-title">Top Sellers by Product Revenue</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Seller IDs with verified city/state lookup</div>',
            unsafe_allow_html=True,
        )
        if top_revenue.empty:
            st.info("No seller revenue is available for this selection.")
        else:
            fig = px.bar(
                top_revenue,
                x="revenue",
                y="seller_id",
                orientation="h",
                custom_data=["seller_city", "seller_state"],
                labels={"revenue": "Product revenue (R$)", "seller_id": "Seller ID"},
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(
                hovertemplate="%{y}<br>Revenue: R$ %{x:,.2f}<br>City: %{customdata[0]}"
                "<br>State: %{customdata[1]}<extra></extra>"
            )
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_plot_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Top Sellers by Items Sold</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Order-item rows, not distinct order count</div>',
            unsafe_allow_html=True,
        )
        if top_volume.empty:
            st.info("No seller item volume is available for this selection.")
        else:
            fig = px.bar(
                top_volume,
                x="units",
                y="seller_id",
                orientation="h",
                custom_data=["revenue"],
                labels={"units": "Item records", "seller_id": "Seller ID"},
                color_discrete_sequence=[CYAN],
            )
            fig.update_traces(
                hovertemplate="%{y}<br>Items: %{x:,}<br>Revenue: R$ %{customdata[0]:,.2f}<extra></extra>"
            )
            show_chart(_plot_layout(fig), width="stretch")

    left, right = st.columns([1.15, 0.85], gap="medium")
    with left:
        st.markdown('<div class="section-title">Seller Performance Comparison</div>', unsafe_allow_html=True)
        if performance.empty:
            st.info("No seller comparison is available for this selection.")
        else:
            display = performance.head(20).rename(
                columns={
                    "seller_id": "Seller ID",
                    "seller_city": "City",
                    "seller_state": "State",
                    "revenue": "Product Revenue",
                    "units": "Items Sold",
                    "average_price": "Average Item Price",
                    "orders": "Distinct Orders",
                }
            )
            display = display[
                [
                    "Seller ID",
                    "City",
                    "State",
                    "Product Revenue",
                    "Items Sold",
                    "Average Item Price",
                    "Distinct Orders",
                ]
            ]
            st.dataframe(
                display.style.format(
                    {
                        "Product Revenue": lambda value: currency(value),
                        "Items Sold": "{:,.0f}",
                        "Average Item Price": lambda value: currency(value),
                        "Distinct Orders": "{:,.0f}",
                    }
                ),
                width="stretch",
                hide_index=True,
            )
    with right:
        st.markdown('<div class="section-title">Seller Revenue Concentration</div>', unsafe_allow_html=True)
        denominator = total_revenue
        if performance.empty or pd.isna(denominator) or denominator == 0:
            st.info("Seller concentration is unavailable for this selection.")
        else:
            curve = performance.sort_values("revenue", ascending=False).head(100).copy()
            curve["seller_rank"] = np.arange(1, len(curve) + 1)
            curve["cumulative_pct"] = curve["revenue"].cumsum() / denominator * 100
            fig = px.line(
                curve,
                x="seller_rank",
                y="cumulative_pct",
                markers=False,
                labels={"seller_rank": "Seller rank", "cumulative_pct": "Cumulative revenue (%)"},
            )
            fig.update_traces(
                line=dict(color=CYAN, width=3),
                hovertemplate="Top %{x} sellers<br>Cumulative revenue: %{y:.1f}%<extra></extra>",
            )
            fig.update_yaxes(ticksuffix="%", rangemode="tozero")
            show_chart(_plot_layout(fig, 350), width="stretch")
            top_10_share = performance.head(10)["revenue"].sum(min_count=1) / denominator * 100
            st.caption(
                f"Top 10 sellers account for {top_10_share:.1f}% of filtered product revenue. "
                "The curve denominator includes all filtered seller revenue."
            )
    st.caption(
        "Seller performance measures recorded sales volume and value only; cost and margin data are not available."
    )


def _render_payment_section(payments: pd.DataFrame) -> None:
    performance = payment_performance(payments)
    payment_count = int(payments["payment_sequential"].notna().sum())
    total_value = _sum_or_missing(payments["payment_value"])
    average_value = payments["payment_value"].mean()
    average_installments = payments["payment_installments"].mean()
    metric_columns = st.columns(4, gap="small")
    payment_metrics = [
        ("Recorded Payment Value", currency(total_value), "Payment records; not product revenue"),
        ("Payment Records", f"{payment_count:,}", "Rows at payment-sequence grain"),
        ("Average Payment Value", currency(average_value), "Mean of recorded payment rows"),
        (
            "Average Installments",
            f"{average_installments:.2f}" if pd.notna(average_installments) else "—",
            "Mean across payment records",
        ),
    ]
    for column, (label, value, caption) in zip(metric_columns, payment_metrics):
        column.markdown(_money_card(label, value, caption), unsafe_allow_html=True)

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Payment Method Distribution</div>', unsafe_allow_html=True)
        if performance.empty:
            st.info("No payment records match the selected filters.")
        else:
            fig = px.pie(
                performance,
                names="payment_type",
                values="payments",
                hole=0.64,
                color_discrete_sequence=PALETTE,
            )
            fig.update_traces(
                textinfo="percent",
                hovertemplate="%{label}<br>%{value:,} records (%{percent})<extra></extra>",
            )
            show_chart(_plot_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Recorded Payment Value by Method</div>', unsafe_allow_html=True)
        if performance.empty:
            st.info("No payment values are available for this selection.")
        else:
            chart_data = performance.sort_values("payment_value", ascending=True)
            fig = px.bar(
                chart_data,
                x="payment_value",
                y="payment_type",
                orientation="h",
                custom_data=["payments", "orders", "share_pct"],
                labels={"payment_value": "Recorded payment value (R$)", "payment_type": "Method"},
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(
                hovertemplate="%{y}<br>Value: R$ %{x:,.2f}<br>Records: %{customdata[0]:,}"
                "<br>Orders: %{customdata[1]:,}<br>Payment value share: %{customdata[2]:.1f}%<extra></extra>"
            )
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_plot_layout(fig), width="stretch")

    installment_data = payments.dropna(subset=["payment_installments"]).copy()
    installment_data["payment_installments"] = installment_data[
        "payment_installments"
    ].astype(int)
    installment_summary = (
        installment_data.groupby("payment_installments", as_index=False)
        .agg(
            payments=("payment_sequential", "count"),
            average_payment=("payment_value", "mean"),
            payment_value=("payment_value", lambda values: values.sum(min_count=1)),
        )
        .sort_values("payment_installments")
    )
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Installment Distribution</div>', unsafe_allow_html=True)
        if installment_summary.empty:
            st.info("Installment counts are unavailable for this selection.")
        else:
            fig = px.bar(
                installment_summary,
                x="payment_installments",
                y="payments",
                labels={"payment_installments": "Installments", "payments": "Payment records"},
                color_discrete_sequence=[CYAN],
            )
            fig.update_traces(hovertemplate="%{x} installments<br>%{y:,} records<extra></extra>")
            show_chart(_plot_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Average Payment by Installment Count</div>', unsafe_allow_html=True)
        if installment_summary.empty:
            st.info("Payment values by installment count are unavailable.")
        else:
            fig = px.line(
                installment_summary,
                x="payment_installments",
                y="average_payment",
                markers=True,
                labels={
                    "payment_installments": "Installments",
                    "average_payment": "Average payment per record (R$)",
                },
            )
            fig.update_traces(
                line=dict(color=BLUE, width=3),
                hovertemplate="%{x} installments<br>Average: R$ %{y:,.2f}<extra></extra>",
            )
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_plot_layout(fig), width="stretch")
    st.caption(
        "Payments can contain multiple rows per order. All payment totals and method comparisons are aggregated "
        "directly from payment records and are not joined to item rows."
    )


def _render_freight_section(
    items: pd.DataFrame,
    orders: pd.DataFrame,
    categories: pd.DataFrame,
) -> None:
    revenue = _sales_revenue(items)
    freight = _sum_or_missing(items["freight_value"])
    item_count = int(items["order_item_id"].notna().sum())
    valid_price_count = int(items["price"].notna().sum())
    average_freight = freight / item_count if item_count and pd.notna(freight) else None
    average_price = revenue / valid_price_count if valid_price_count and pd.notna(revenue) else None
    freight_share = freight / revenue * 100 if pd.notna(revenue) and revenue else None
    positive_price = items.loc[items["price"].gt(0), ["price", "freight_value"]].dropna()
    mean_item_ratio = (
        (positive_price["freight_value"] / positive_price["price"]).mean() * 100
        if not positive_price.empty
        else None
    )
    metric_columns = st.columns(5, gap="small")
    metrics = [
        ("Freight Value", currency(freight), "Sum across item records"),
        ("Average Freight / Item", currency(average_freight), "Freight ÷ item records"),
        ("Freight / Product Revenue", f"{freight_share:.1f}%" if freight_share is not None else "—", "Aggregate freight share"),
        ("Average Item Price", currency(average_price), "Item revenue ÷ priced items"),
        ("Mean Item Freight / Price", f"{mean_item_ratio:.1f}%" if mean_item_ratio is not None else "—", "Mean ratio for positive-price items"),
    ]
    for column, (label, value, caption) in zip(metric_columns, metrics):
        column.markdown(_money_card(label, value, caption), unsafe_allow_html=True)

    category_burden = categories.dropna(subset=["freight_share"]).sort_values(
        "freight_share", ascending=False
    ).head(10).sort_values("freight_share")
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Freight Burden by Category</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Category freight total relative to category product revenue</div>',
            unsafe_allow_html=True,
        )
        if category_burden.empty:
            st.info("No category freight ratios are available.")
        else:
            fig = px.bar(
                category_burden,
                x="freight_share",
                y="category",
                orientation="h",
                custom_data=["freight", "revenue"],
                labels={"freight_share": "Freight / product revenue (%)", "category": "Category"},
                color_discrete_sequence=[AMBER],
            )
            fig.update_traces(
                hovertemplate="%{y}<br>Freight share: %{x:.1f}%<br>Freight: R$ %{customdata[0]:,.2f}"
                "<br>Product revenue: R$ %{customdata[1]:,.2f}<extra></extra>"
            )
            fig.update_xaxes(ticksuffix="%")
            show_chart(_plot_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Item Freight vs Product Price</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Density heatmap uses all valid item records in the current selection</div>',
            unsafe_allow_html=True,
        )
        scatter_data = items.loc[
            items["price"].notna() & items["freight_value"].notna()
        ]
        if scatter_data.empty:
            st.info("No item price/freight pairs are available.")
        else:
            fig = px.density_heatmap(
                scatter_data,
                x="price",
                y="freight_value",
                nbinsx=35,
                nbinsy=30,
                color_continuous_scale=["#E8F1FF", CYAN, BLUE, NAVY],
                labels={"price": "Product price (R$)", "freight_value": "Freight (R$)"},
            )
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_plot_layout(fig), width="stretch")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Freight Over Time</div>', unsafe_allow_html=True)
        monthly = _freight_monthly(items)
        if monthly.empty:
            st.info("No dated freight totals are available.")
        else:
            fig = px.area(
                monthly,
                x="month",
                y="freight",
                labels={"month": "Purchase month", "freight": "Freight value (R$)"},
            )
            fig.update_traces(
                line=dict(color=CYAN, width=2),
                fillcolor="rgba(6,182,212,0.15)",
                hovertemplate="%{x|%B %Y}<br>Freight: R$ %{y:,.2f}<extra></extra>",
            )
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            fig.update_xaxes(tickformat="%b %Y")
            show_chart(_plot_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Freight by Customer State</div>', unsafe_allow_html=True)
        states = state_performance(items, orders).head(10).sort_values("freight")
        if states.empty:
            st.info("No state freight totals are available.")
        else:
            states["customer_state"] = states["customer_state"].fillna(MISSING_STATE)
            fig = px.bar(
                states,
                x="freight",
                y="customer_state",
                orientation="h",
                labels={"freight": "Freight value (R$)", "customer_state": "Customer state"},
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(hovertemplate="%{y}<br>Freight: R$ %{x:,.2f}<extra></extra>")
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(_plot_layout(fig), width="stretch")
    st.caption(
        "Freight is a shipping charge. Ratios compare recorded freight with item price and do not represent profit or loss."
    )


def _render_business_insights(
    items: pd.DataFrame,
    payments: pd.DataFrame,
    categories: pd.DataFrame,
    sellers: pd.DataFrame,
    states: pd.DataFrame,
    monthly: pd.DataFrame,
    weekdays: pd.DataFrame,
    growth: Optional[float],
) -> None:
    st.markdown('<div class="section-title">Filtered Business Insights</div>', unsafe_allow_html=True)
    insights = []
    if not monthly.empty:
        peak = monthly.loc[monthly["revenue"].idxmax()]
        insights.append(("Peak revenue month", f"{peak['month']:%B %Y} · {currency(peak['revenue'])}"))
    else:
        insights.append(("Peak revenue month", "Unavailable in this selection"))

    if not categories.empty and categories["revenue"].notna().any():
        category = categories.loc[categories["revenue"].idxmax()]
        insights.append(("Top category by revenue", f"{category['category']} · {currency(category['revenue'])}"))
        unit_category = categories.loc[categories["units"].idxmax()]
        insights.append(("Top category by units", f"{unit_category['category']} · {int(unit_category['units']):,} items"))
    else:
        insights.extend(
            [
                ("Top category by revenue", "Unavailable in this selection"),
                ("Top category by units", "Unavailable in this selection"),
            ]
        )

    if not sellers.empty:
        seller = sellers.iloc[0]
        insights.append(("Top seller", f"{seller['seller_id']} · {currency(seller['revenue'])}"))
    else:
        insights.append(("Top seller", "Unavailable in this selection"))

    state_rows = states.dropna(subset=["revenue"]) if not states.empty else states
    if not state_rows.empty:
        state = state_rows.iloc[0]
        state_name = state["customer_state"] if pd.notna(state["customer_state"]) else MISSING_STATE
        insights.append(("Highest revenue state", f"{state_name} · {currency(state['revenue'])}"))
    else:
        insights.append(("Highest revenue state", "Unavailable in this selection"))

    if not weekdays.empty:
        weekday = weekdays.loc[weekdays["revenue"].idxmax()]
        insights.append(("Strongest sales weekday", f"{weekday['weekday']} · {currency(weekday['revenue'])}"))
    else:
        insights.append(("Strongest sales weekday", "Unavailable in this selection"))

    payment_mix = payment_performance(payments)
    if not payment_mix.empty:
        method = payment_mix.sort_values("payments", ascending=False).iloc[0]
        insights.append(("Most used payment method", f"{method['payment_type']} · {int(method['payments']):,} records"))
    else:
        insights.append(("Most used payment method", "Unavailable in this selection"))

    product_revenue = _sales_revenue(items)
    freight = _sum_or_missing(items["freight_value"])
    freight_pct = freight / product_revenue * 100 if pd.notna(product_revenue) and product_revenue else None
    insights.append(
        (
            "Freight / product revenue",
            f"{freight_pct:.1f}%" if freight_pct is not None else "Unavailable in this selection",
        )
    )
    if growth is not None:
        insights.append(("Revenue growth", f"{growth:+.1f}% vs equal-length prior period"))

    for offset in range(0, len(insights), 4):
        columns = st.columns(4, gap="small")
        for column, (label, value) in zip(columns, insights[offset : offset + 4]):
            column.markdown(
                f"""
                <div class="insight-card">
                  <div class="insight-label">{escape(label)}</div>
                  <div class="insight-value">{escape(value)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_sales_analytics(data: Dict[str, pd.DataFrame]) -> None:
    """Render the Sales Analytics page without altering Executive Overview data logic."""
    try:
        validate_sales_data(data)
        filters = _render_sales_filters(data)
    except (ValueError, KeyError) as exc:
        st.error(f"Sales Analytics could not validate the required data: {exc}")
        return

    orders, items, payments = filter_sales_data(data, filters)
    monthly = monthly_revenue(items)
    categories = category_performance(items)
    sellers = seller_performance(items, data["sellers"])
    states = state_performance(items, orders)
    weekdays = _weekday_revenue(items)
    revenue = _sales_revenue(items)
    growth = _growth_for_period(data, filters, revenue)

    st.markdown('<div class="page-eyebrow">CommerceIQ · Sales Performance</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Sales Analytics</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Explore revenue performance, product sales, category contribution, seller performance and payment trends.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Historical data · {filters.start_date:%d %b %Y} – {filters.end_date:%d %b %Y}"
        f" · {orders['order_id'].nunique():,} filtered orders"
    )
    _render_kpis(orders, items, growth)

    if orders.empty and items.empty and payments.empty:
        st.info("No records match the selected filters. Adjust a filter or use Reset Sales Filters.")
        return

    _render_business_insights(
        items,
        payments,
        categories,
        sellers,
        states,
        monthly,
        weekdays,
        growth,
    )
    _render_tabs(items, monthly, weekdays, categories, sellers, revenue, payments, orders)

    uncategorized = int(items["product_category_name_english"].isna().sum())
    orders_without_payment = orders.loc[
        ~orders["order_id"].astype(object).isin(data["payments"]["order_id"])
    ]["order_id"].nunique()
    invalid_order_dates = int(data["orders"]["order_purchase_timestamp"].isna().sum())
    invalid_item_dates = int(
        items["order_purchase_timestamp"].isna().sum()
    )
    missing_prices = int(items["price"].isna().sum())
    missing_freight = int(items["freight_value"].isna().sum())
    missing_payment_values = int(payments["payment_value"].isna().sum())
    st.caption(
        f"Product revenue and freight are summed at item grain; payment value is summed directly at payment-record grain. "
        f"{uncategorized:,} item rows have no English category and are grouped as Uncategorized; "
        f"{orders_without_payment:,} selected orders have no payment record. "
        f"Excluded/missing values in selection: {missing_prices:,} item prices, {missing_freight:,} freight values, "
        f"{missing_payment_values:,} payment values; {invalid_order_dates:,} invalid order dates and "
        f"{invalid_item_dates:,} invalid item dates. "
        "All results describe the available historical dataset, not current market performance."
    )


@st.fragment
def _render_tabs(items, monthly, weekdays, categories, sellers, revenue, payments, orders):
    revenue_tab, category_tab, seller_tab, payment_tab, freight_tab = st.tabs(
        ["Revenue", "Products & Categories", "Seller Performance", "Payments", "Freight & Logistics"],
        key="sales_analytics_tabs", on_change="rerun",
    )
    if revenue_tab.open:
        with revenue_tab:
            _render_revenue_section(items, monthly, weekdays)
    if category_tab.open:
        with category_tab:
            _render_category_section(items, categories)
    if seller_tab.open:
        with seller_tab:
            _render_seller_section(sellers, revenue)
    if payment_tab.open:
        with payment_tab:
            _render_payment_section(payments)
    if freight_tab.open:
        with freight_tab:
            _render_freight_section(items, orders, categories)
