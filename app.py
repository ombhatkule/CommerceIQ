"""CommerceIQ Executive Overview Streamlit application."""

from html import escape
from typing import Dict, Iterable, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.workspace import add_styles, render_sidebar, show_chart

from src.data_loader import DashboardData


NAVY = "#101D35"
BLUE = "#2563EB"
CYAN = "#0891A8"
GREEN = "#078466"
AMBER = "#CF7909"
RED = "#D13D56"
MUTED = "#64748B"
GRID = "#E8EDF4"
CHART_COLORS = [BLUE, CYAN, GREEN, AMBER, RED, "#7C3AED", "#0F766E"]


st.set_page_config(
    page_title="CommerceIQ | Business Intelligence",
    page_icon=":material/monitoring:",
    layout="wide",
    initial_sidebar_state="auto",
)


def render_overview_sidebar(
    orders: pd.DataFrame,
) -> Tuple[pd.Timestamp, pd.Timestamp, str, str]:
    with st.sidebar:
        st.markdown('<div class="nav-label">Overview filters</div>', unsafe_allow_html=True)
        valid_dates = orders["order_purchase_timestamp"].dropna()
        if valid_dates.empty:
            raise ValueError("No valid order purchase dates are available for filtering.")
        min_date = valid_dates.min().date()
        max_date = valid_dates.max().date()
        selection = st.date_input(
            "Order date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            help="Filters orders by their purchase timestamp.",
        )
        if isinstance(selection, (tuple, list)):
            if len(selection) == 0:
                start_date = end_date = min_date
            elif len(selection) == 1:
                start_date = end_date = selection[0]
            else:
                start_date, end_date = selection[0], selection[1]
        else:
            start_date = end_date = selection

        state_values = sorted(orders["customer_state"].dropna().astype(str).unique())
        state_options = ["All states"] + state_values
        if orders["customer_state"].isna().any():
            state_options.append("(Missing state)")
        selected_state = st.selectbox("Customer state", state_options)

        status_values = sorted(orders["order_status"].dropna().astype(str).unique())
        status_options = ["All statuses"] + status_values
        if orders["order_status"].isna().any():
            status_options.append("(Missing status)")
        selected_status = st.selectbox("Order status", status_options)
        st.markdown(
            """
            <div class="sidebar-footer">
              CommerceIQ Analytics &nbsp;·&nbsp; v1.0.0<br>
              Historical dataset; not a live market feed.
            </div>
            """,
            unsafe_allow_html=True,
        )

    return (
        pd.Timestamp(start_date),
        pd.Timestamp(end_date),
        selected_state,
        selected_status,
    )


def filter_data(
    data: Dict[str, pd.DataFrame],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    selected_state: str,
    selected_status: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply sidebar selections at each dataset's natural grain."""
    orders = data["orders"]
    dates = orders["order_purchase_timestamp"]
    mask = dates.notna() & dates.dt.date.ge(start_date.date()) & dates.dt.date.le(
        end_date.date()
    )
    if selected_state == "(Missing state)":
        mask &= orders["customer_state"].isna()
    elif selected_state != "All states":
        mask &= orders["customer_state"].astype(str).eq(selected_state)
    if selected_status == "(Missing status)":
        mask &= orders["order_status"].isna()
    elif selected_status != "All statuses":
        mask &= orders["order_status"].astype(str).eq(selected_status)

    filtered_orders = orders.loc[mask].copy()
    selected_order_ids = filtered_orders["order_id"].dropna().unique()
    selected_customer_ids = filtered_orders["customer_unique_id"].dropna().unique()

    product_sales = data["product_sales"]
    filtered_products = product_sales.loc[
        product_sales["order_id"].astype(object).isin(selected_order_ids)
    ].copy()
    segments = data["customer_segments"]
    filtered_segments = segments.loc[
        segments["customer_unique_id"].astype(object).isin(selected_customer_ids)
    ].copy()
    sentiment = data["customer_sentiment"]
    filtered_sentiment = sentiment.loc[
        sentiment["order_id"].astype(object).isin(selected_order_ids)
    ].copy()
    return filtered_orders, filtered_products, filtered_segments, filtered_sentiment


def money(value: float) -> str:
    if pd.isna(value):
        return "—"
    return f"R$ {value:,.2f}"


def render_kpis(orders: pd.DataFrame) -> None:
    order_count = orders["order_id"].nunique(dropna=True)
    total_sales = orders["total_sales"].sum(min_count=1)
    total_payments = orders["payment_value"].sum(min_count=1)
    average_order_value = (
        total_payments / order_count if order_count and pd.notna(total_payments) else float("nan")
    )
    total_customers = orders["customer_unique_id"].nunique(dropna=True)
    missing_payments = int(orders["payment_value"].isna().sum())
    cards: Iterable[Tuple[str, str, str]] = [
        ("Total Product Sales", money(total_sales), "Item sales; excludes freight"),
        ("Total Orders", f"{order_count:,}", "Distinct order IDs"),
        (
            "Total Payments",
            money(total_payments),
            "Recorded payments; includes freight"
            + (f" · {missing_payments} missing" if missing_payments else ""),
        ),
        ("Average Order Value", money(average_order_value), "Payments divided by distinct orders"),
        ("Total Customers", f"{total_customers:,}", "Distinct customer IDs"),
    ]
    columns = st.columns(5, gap="small")
    for column, (label, value, caption) in zip(columns, cards):
        column.markdown(
            f"""
            <div class="kpi-card">
              <div class="kpi-label">{escape(label)}</div>
              <div class="kpi-value">{escape(value)}</div>
              <div class="kpi-caption">{escape(caption)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def chart_layout(fig: go.Figure, height: int = 330) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=16, t=22, b=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans, sans-serif", color="#172033", size=12),
        legend=dict(font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#101D35", font_color="#FFFFFF"),
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False)
    return fig


def render_empty(message: str) -> None:
    st.info(message)


def monthly_sales(orders: pd.DataFrame) -> pd.DataFrame:
    valid = orders.loc[
        orders["order_purchase_timestamp"].notna()
        & orders["total_sales"].notna(),
        ["order_purchase_timestamp", "total_sales"],
    ].copy()
    if valid.empty:
        return pd.DataFrame(columns=["month", "total_sales"])
    valid["month"] = valid["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    return (
        valid.groupby("month", as_index=False, sort=True)["total_sales"]
        .sum()
        .sort_values("month")
    )


def status_counts(orders: pd.DataFrame) -> pd.DataFrame:
    counts = (
        orders.dropna(subset=["order_id"])
        .groupby("order_status", dropna=False)["order_id"]
        .nunique()
        .rename("orders")
        .reset_index()
        .rename(columns={"order_status": "status"})
    )
    counts["status"] = counts["status"].fillna("(Missing)")
    return counts.sort_values("orders", ascending=False)


def render_charts(
    orders: pd.DataFrame,
    products: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    monthly = monthly_sales(orders)
    states = (
        orders.dropna(subset=["customer_state", "order_id"])
        .groupby("customer_state", as_index=False)["total_sales"]
        .sum(min_count=1)
        .sort_values("total_sales", ascending=False)
        .head(10)
        .sort_values("total_sales", ascending=True)
    )
    categories = products.copy()
    categories["product_category_name_english"] = categories[
        "product_category_name_english"
    ].fillna("(Uncategorized)")
    categories = (
        categories.groupby("product_category_name_english", as_index=False)["price"]
        .sum(min_count=1)
        .sort_values("price", ascending=False)
        .head(10)
        .sort_values("price", ascending=True)
    )
    statuses = status_counts(orders)

    left, right = st.columns([1.45, 1], gap="medium")
    with left:
        st.markdown('<div class="section-title">Monthly Sales Trend</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Order-level product sales by purchase month · excludes freight</div>',
            unsafe_allow_html=True,
        )
        if monthly.empty:
            render_empty("No valid dated product sales are available for this selection.")
        else:
            fig = px.line(
                monthly,
                x="month",
                y="total_sales",
                markers=True,
                labels={"month": "Purchase month", "total_sales": "Product sales (R$)"},
            )
            fig.update_traces(line=dict(color=BLUE, width=3), marker=dict(size=6, color=BLUE), fill="tozeroy", fillcolor="rgba(37,99,235,.075)")
            fig.update_yaxes(tickprefix="R$ ", tickformat=",.0f")
            fig.update_xaxes(tickformat="%b %Y")
            show_chart(chart_layout(fig, 340), width="stretch")
    with right:
        st.markdown('<div class="section-title">Order Status Distribution</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Distinct orders in the selected period</div>',
            unsafe_allow_html=True,
        )
        if statuses.empty:
            render_empty("No orders match the selected filters.")
        else:
            fig = px.pie(
                statuses,
                names="status",
                values="orders",
                hole=0.66,
                color_discrete_sequence=CHART_COLORS,
            )
            fig.update_traces(
                textinfo="percent",
                textposition="inside",
                hovertemplate="%{label}<br>%{value:,} orders (%{percent})<extra></extra>",
            )
            fig.update_layout(showlegend=True, legend_title_text="", uniformtext_minsize=11, uniformtext_mode="hide")
            show_chart(chart_layout(fig, 340), width="stretch")

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Top 10 States by Product Sales</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Customer state · product sales exclude freight</div>',
            unsafe_allow_html=True,
        )
        if states.empty:
            render_empty("No state sales are available for this selection.")
        else:
            fig = px.bar(
                states,
                x="total_sales",
                y="customer_state",
                orientation="h",
                labels={"total_sales": "Product sales (R$)", "customer_state": "State"},
                text_auto=",.0f",
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(textposition="auto", cliponaxis=False)
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(chart_layout(fig, 360).update_layout(margin_r=62), width="stretch")
    with right:
        st.markdown('<div class="section-title">Top 10 Product Categories</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-note">Sum of item price from the item-grain dataset · excludes freight</div>',
            unsafe_allow_html=True,
        )
        if categories.empty:
            render_empty("No categorized item sales are available for this selection.")
        else:
            fig = px.bar(
                categories,
                x="price",
                y="product_category_name_english",
                orientation="h",
                labels={"price": "Item price (R$)", "product_category_name_english": "Category"},
                text_auto=",.0f",
                color_discrete_sequence=[CYAN],
            )
            fig.update_traces(textposition="auto", cliponaxis=False)
            fig.update_xaxes(tickprefix="R$ ", tickformat=",.0f")
            show_chart(chart_layout(fig, 360).update_layout(margin_r=62), width="stretch")

    return monthly, states, statuses


def delivery_summary(orders: pd.DataFrame) -> Dict[str, int]:
    normalized = orders["delivery_status"].astype("string").str.strip().str.casefold()
    order_ids = orders["order_id"]
    counts = {
        "On Time": int(order_ids[normalized.eq("on time")].nunique()),
        "Late": int(order_ids[normalized.eq("late")].nunique()),
        "Not Delivered": int(order_ids[normalized.eq("not delivered")].nunique()),
    }
    return counts


def render_delivery(orders: pd.DataFrame) -> Dict[str, int]:
    st.markdown('<div class="section-title">Delivery Status Summary</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Distinct orders classified in the existing historical delivery-status field</div>',
        unsafe_allow_html=True,
    )
    counts = delivery_summary(orders)
    columns = st.columns(3)
    for column, (label, value), color in zip(
        columns,
        counts.items(),
        (GREEN, AMBER, MUTED),
    ):
        column.metric(label, f"{value:,}", label_visibility="visible")
        column.markdown(
            f'<div style="height:3px;background:{color};border-radius:3px;margin:-12px 12px 12px;"></div>',
            unsafe_allow_html=True,
        )
    return counts


def render_insights(
    orders: pd.DataFrame,
    monthly: pd.DataFrame,
    states: pd.DataFrame,
    statuses: pd.DataFrame,
    delivery: Dict[str, int],
) -> None:
    st.markdown('<div class="section-title">Business Insights</div>', unsafe_allow_html=True)
    insights = []
    if not monthly.empty:
        peak_month = monthly.loc[monthly["total_sales"].idxmax()]
        insights.append(
            (
                "Highest revenue month",
                f"{peak_month['month']:%B %Y} · {money(peak_month['total_sales'])}",
            )
        )
    else:
        insights.append(("Highest revenue month", "Not available for this selection"))

    if not states.empty:
        peak_state = states.loc[states["total_sales"].idxmax()]
        insights.append(
            ("Highest revenue state", f"{peak_state['customer_state']} · {money(peak_state['total_sales'])}")
        )
    else:
        insights.append(("Highest revenue state", "Not available for this selection"))

    if not statuses.empty:
        common = statuses.sort_values(["orders", "status"], ascending=[False, True]).iloc[0]
        insights.append(("Most common order status", f"{common['status']} · {int(common['orders']):,} orders"))
    else:
        insights.append(("Most common order status", "No matching orders"))

    delivered = delivery["On Time"] + delivery["Late"]
    on_time_share = delivery["On Time"] / delivered * 100 if delivered else None
    delivery_text = (
        f"{on_time_share:.1f}% on time among delivered orders"
        if on_time_share is not None
        else "No delivered orders in this selection"
    )
    insights.append(("Delivery performance", delivery_text))

    columns = st.columns(4, gap="small")
    for column, (label, value) in zip(columns, insights):
        column.markdown(
            f"""
            <div class="insight-card">
              <div class="insight-label">{escape(label)}</div>
              <div class="insight-value">{escape(value)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_customer_context(
    segments: pd.DataFrame,
    sentiment: pd.DataFrame,
) -> None:
    with st.expander("Customer and review context", expanded=False):
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown('<div class="section-title">Customer Segment Mix</div>', unsafe_allow_html=True)
            segment_counts = (
                segments.groupby("Customer_Segment", dropna=False)["customer_unique_id"]
                .nunique()
                .rename("customers")
                .reset_index()
            )
            segment_counts["Customer_Segment"] = segment_counts["Customer_Segment"].fillna("(Missing)")
            if segment_counts.empty:
                render_empty("No matching customer segments are available.")
            else:
                fig = px.pie(
                    segment_counts,
                    names="Customer_Segment",
                    values="customers",
                    hole=0.62,
                    color_discrete_sequence=CHART_COLORS,
                )
                fig.update_traces(textinfo="percent", hovertemplate="%{label}<br>%{value:,} customers (%{percent})<extra></extra>")
                show_chart(chart_layout(fig, 300), width="stretch")
        with right:
            st.markdown('<div class="section-title">Review Sentiment</div>', unsafe_allow_html=True)
            sentiment_counts = (
                sentiment["sentiment"].fillna("(Missing)").value_counts().rename_axis("sentiment")
                .reset_index(name="reviews")
            )
            if sentiment_counts.empty:
                render_empty("No matching review sentiment records are available.")
            else:
                fig = px.pie(
                    sentiment_counts,
                    names="sentiment",
                    values="reviews",
                    hole=0.62,
                    color="sentiment",
                    color_discrete_map={"positive": GREEN, "neutral": CYAN, "negative": RED},
                )
                fig.update_traces(textinfo="percent", hovertemplate="%{label}<br>%{value:,} reviews (%{percent})<extra></extra>")
                show_chart(chart_layout(fig, 300), width="stretch")
        st.caption(
            "Supporting summaries are restricted to the selected customers/orders where source identifiers allow; "
            "they are historical records, not live feedback."
        )


def main() -> None:
    add_styles()
    selected_page = render_sidebar()
    try:
        render_page(selected_page, DashboardData())
    except (OSError, ValueError) as exc:
        st.error(f"CommerceIQ could not load its prepared dashboard data: {exc}")


def render_page(selected_page: str, data: DashboardData) -> None:
    if selected_page == "Sales Analytics":
        from src.sales_analytics import render_sales_analytics

        render_sales_analytics(data)
        return
    if selected_page == "Customer Intelligence":
        from src.customer_intelligence import render_customer_intelligence

        render_customer_intelligence(data)
        return
    if selected_page == "Demand Forecasting":
        from src.demand_forecasting import render_demand_forecasting

        render_demand_forecasting(data)
        return
    if selected_page == "Delivery Risk Prediction":
        from src.delivery_risk_prediction import render_delivery_risk_prediction

        render_delivery_risk_prediction(data)
        return
    if selected_page == "Customer Sentiment Analysis":
        from src.customer_sentiment import render_customer_sentiment

        render_customer_sentiment(data)
        return
    if selected_page == "Model Performance & Evaluation":
        from src.model_performance import render_model_performance

        render_model_performance(data)
        return
    if selected_page == "AI Business Insights":
        from src.ai_business_insights import render_ai_business_insights

        render_ai_business_insights(data)
        return

    try:
        start_date, end_date, selected_state, selected_status = render_overview_sidebar(
            data["orders"]
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    filtered_orders, filtered_products, filtered_segments, filtered_sentiment = filter_data(
        data, start_date, end_date, selected_state, selected_status
    )

    st.markdown('<div class="page-eyebrow">CommerceIQ · Business Performance</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Executive Overview</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Monitor historical e-commerce performance, customer activity and business health.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Historical data · {start_date:%d %b %Y} – {end_date:%d %b %Y}"
        f" · {len(filtered_orders):,} filtered order records"
    )
    if filtered_orders.empty:
        st.info("No orders match the selected filters. Choose a wider date range or different filter values.")
        render_kpis(filtered_orders)
        return

    render_kpis(filtered_orders)
    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    monthly, states, statuses = render_charts(filtered_orders, filtered_products)
    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
    delivery = render_delivery(filtered_orders)
    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    render_insights(filtered_orders, monthly, states, statuses, delivery)
    render_customer_context(filtered_segments, filtered_sentiment)
    st.caption(
        "Product sales exclude freight. Payments include recorded freight and other payment components; "
        "orders with missing payment values are not interpreted as zero. "
        "All figures describe the available historical dataset, not current market performance."
    )


if __name__ == "__main__":
    main()
