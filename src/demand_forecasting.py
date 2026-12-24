"""Demand Forecasting dashboard based on saved weekly demand artifacts."""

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
SELECTED_MODEL = "ARIMA(2,1,1)"

# Validation comparison recorded in Notebook 13. These are evaluation results,
# not live model predictions; only the selected model has saved future forecasts.
VALIDATION_BENCHMARK = pd.DataFrame(
    [
        ("ARIMA(2,1,1)", 191.818806, 274.625563, 11.705764),
        ("ARIMA(1,1,2)", 193.301041, 274.939079, 11.774635),
        ("Moving Average", 193.846154, 278.539322, 11.961346),
        ("ARIMA(1,1,1)", 195.013401, 275.226268, 11.864514),
        ("Naive", 215.461538, 308.429900, 13.987000),
        ("Holt Damped Trend", 306.651838, 416.207400, 19.825783),
        ("Holt Linear Trend", 358.919000, 468.203000, 22.850000),
        ("Seasonal Naive", 1156.076923, 1195.616256, 59.996416),
    ],
    columns=["Model", "MAE", "RMSE", "MAPE"],
)


@dataclass(frozen=True)
class ForecastFilters:
    start_date: date
    end_date: date
    category: str
    horizon: int


def validate_forecast_data(data: Dict[str, pd.DataFrame]) -> None:
    """Validate keys, available horizon, and finite numeric observations."""
    historical = data["weekly_category_demand"]
    forecast = data["demand_forecast"]
    metrics = data["demand_forecast_metrics"]
    test = data["demand_forecast_test_results"]
    if historical[["week_start", "category_name"]].isna().any(axis=None):
        raise ValueError("Weekly category demand contains missing date/category keys.")
    if historical.duplicated(["week_start", "category_name"]).any():
        raise ValueError("Weekly category demand contains duplicate week/category rows.")
    if forecast["week_start"].isna().any() or forecast["week_start"].duplicated().any():
        raise ValueError("Saved forecast dates must be present and unique.")
    predictions = forecast["predicted_items_ordered"]
    if predictions.empty or not np.isfinite(predictions.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Each saved forecast week requires a finite numeric prediction.")
    if metrics[["Dataset", "Model"]].isna().any(axis=None):
        raise ValueError("Saved forecast evaluation metrics are missing model/dataset labels.")
    if test[["week_start", "Actual", "Predicted"]].dropna().empty:
        raise ValueError("Saved test actual/predicted values are not available.")


def _read_filters(data: Dict[str, pd.DataFrame]) -> ForecastFilters:
    historical, forecast, test = (
        data["weekly_category_demand"],
        data["demand_forecast"],
        data["demand_forecast_test_results"],
    )
    valid_week_starts = historical["week_start"].dropna()
    if valid_week_starts.empty:
        raise ValueError("Historical weekly demand has no valid dates.")
    # Notebook 13's final test actuals end at the last complete historical week.
    # The category table has a partial week after this cutoff; keep it out of history.
    history_end = test["week_start"].dropna().max()
    if pd.isna(history_end):
        history_end = forecast["week_start"].dropna().min() - pd.Timedelta(weeks=1)
    history = historical.loc[historical["week_start"].le(history_end)]
    if history.empty:
        raise ValueError("No complete historical weeks are available before the forecast.")
    min_date, max_date = history["week_start"].min().date(), history["week_start"].max().date()
    category_values = sorted(history["category_name"].dropna().astype(str).unique())
    options = ["All categories"] + category_values
    if history["category_name"].isna().any():
        options.append("(Missing category)")
    max_horizon = int(forecast["predicted_items_ordered"].notna().sum())
    if max_horizon < 1:
        raise ValueError("No valid forecast horizon is available.")

    defaults = {
        "forecast_date_range": (min_date, max_date),
        "forecast_category": "All categories",
        "forecast_horizon": max_horizon,
    }
    with st.sidebar:
        st.markdown('<div class="nav-label">Forecast filters</div>', unsafe_allow_html=True)
        if st.button("Reset Forecast Filters", width="stretch", key="forecast_reset"):
            for key, value in defaults.items():
                st.session_state[key] = value
        for key, value in defaults.items():
            st.session_state.setdefault(key, value)
        selected_range = st.date_input(
            "Historical date range",
            min_value=min_date,
            max_value=max_date,
            key="forecast_date_range",
            help="Limits historical charts and history-based KPIs to complete weeks.",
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

        category = st.selectbox(
            "Product category",
            options,
            key="forecast_category",
            help="Category selection applies to observed historical demand only.",
        )
        horizon = st.slider(
            "Forecast horizon (weeks)",
            min_value=1,
            max_value=max_horizon,
            key="forecast_horizon",
            help="Shows a prefix of the already-saved 12-week aggregate forecast.",
        )
        st.selectbox(
            "Forecast model",
            [SELECTED_MODEL],
            index=0,
            disabled=True,
            help="Only the selected ARIMA(2,1,1) future forecast is saved; model retraining/switching is unavailable.",
        )

    return ForecastFilters(start_date, end_date, category, int(horizon))


def filtered_history(
    data: Dict[str, pd.DataFrame],
    filters: ForecastFilters,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return category rows and aggregate weekly demand within the historical cutoff."""
    history = data["weekly_category_demand"]
    end_of_saved_test = data["demand_forecast_test_results"]["week_start"].max()
    date_mask = (
        history["week_start"].notna()
        & history["week_start"].dt.date.ge(filters.start_date)
        & history["week_start"].dt.date.le(filters.end_date)
        & history["week_start"].le(end_of_saved_test)
    )
    date_rows = history.loc[date_mask]
    mask = date_mask.copy()
    if filters.category == "(Missing category)":
        mask &= history["category_name"].isna()
    elif filters.category != "All categories":
        mask &= history["category_name"].astype(str).eq(filters.category)
    selected = history.loc[mask].copy()
    weekly = (
        selected.groupby("week_start", as_index=False)["items_ordered"]
        .sum(min_count=1)
    )
    complete_weeks = pd.DatetimeIndex(date_rows["week_start"].drop_duplicates().sort_values())
    weekly = (
        weekly.set_index("week_start")
        .reindex(complete_weeks, fill_value=0)
        .rename_axis("week_start")
        .reset_index()
        .sort_values("week_start")
    )
    return selected, weekly


def selected_forecast(
    data: Dict[str, pd.DataFrame],
    horizon: int,
) -> pd.DataFrame:
    """Select a supported prefix of the saved aggregate forecast, without refitting."""
    forecast = data["demand_forecast"].dropna(
        subset=["week_start", "predicted_items_ordered"]
    )
    return forecast.sort_values("week_start").head(horizon).copy()


def actual_vs_predicted(data: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the persisted held-out test predictions with valid dates and values."""
    test = data["demand_forecast_test_results"].dropna(
        subset=["week_start", "Actual", "Predicted"]
    )
    return test.sort_values("week_start").copy()


def weekly_moving_average(weekly: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    result = weekly.sort_values("week_start").copy()
    result["moving_average"] = result["items_ordered"].rolling(
        window=window, min_periods=window
    ).mean()
    return result


def expected_growth(
    history: pd.DataFrame,
    forecast: pd.DataFrame,
) -> Optional[float]:
    """Compare saved forecast total against the preceding equal number of weeks."""
    horizon = len(forecast)
    if horizon == 0 or len(history) < horizon:
        return None
    baseline = history.sort_values("week_start").tail(horizon)["items_ordered"].sum(
        min_count=1
    )
    predicted = forecast["predicted_items_ordered"].sum(min_count=1)
    if pd.isna(baseline) or pd.isna(predicted) or baseline == 0:
        return None
    return float((predicted - baseline) / baseline * 100)


def _currencyless(value: object, decimals: int = 0) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):,.{decimals}f}"


def _kpi_cards(
    weekly: pd.DataFrame,
    forecast: pd.DataFrame,
    growth: Optional[float],
    metrics: pd.DataFrame,
) -> None:
    demand = weekly["items_ordered"].dropna()
    future = forecast["predicted_items_ordered"].dropna()
    total_historical = demand.sum() if not demand.empty else None
    average_week = demand.mean() if not demand.empty else None
    peak = demand.max() if not demand.empty else None
    forecast_total = future.sum() if not future.empty else None
    best = SELECTED_MODEL
    mae = rmse = None
    test_rows = metrics.loc[
        metrics["Dataset"].astype(str).str.casefold().eq("test")
        & metrics["Model"].astype(str).eq(SELECTED_MODEL)
    ]
    if not test_rows.empty:
        mae = test_rows.iloc[0]["MAE"]
        rmse = test_rows.iloc[0]["RMSE"]

    values = [
        ("Historical Demand", _currencyless(total_historical), "Items in selected historical weeks"),
        ("Average Weekly Demand", _currencyless(average_week, 1), "Mean observed items per selected week"),
        ("Peak Weekly Demand", _currencyless(peak), "Highest observed selected week"),
        ("Forecasted Demand", _currencyless(forecast_total), f"Saved forecast · {len(future)} weeks"),
        (
            "Expected Demand Growth",
            f"{growth:+.1f}%" if growth is not None else "—",
            "Aggregate forecast vs preceding equal-length weeks",
        ),
        ("Selected Model", best, "Notebook-selected; no fitted model file saved"),
        ("Test MAE", _currencyless(mae, 1), "Saved held-out test metric · items"),
        ("Test RMSE", _currencyless(rmse, 1), "Saved held-out test metric · items"),
    ]
    for offset in range(0, len(values), 4):
        cols = st.columns(4, gap="small")
        for col, (label, value, caption) in zip(cols, values[offset : offset + 4]):
            col.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-label">{escape(label)}</div>
                  <div class="kpi-value">{escape(value)}</div>
                  <div class="kpi-caption">{escape(caption)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _plot_layout(fig: go.Figure, height: int = 340) -> go.Figure:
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


def _monthly_demand(weekly: pd.DataFrame) -> pd.DataFrame:
    frame = weekly.dropna(subset=["week_start", "items_ordered"]).copy()
    if frame.empty:
        return pd.DataFrame(columns=["month", "demand"])
    frame["month"] = frame["week_start"].dt.to_period("M").dt.to_timestamp()
    return (
        frame.groupby("month", as_index=False)["items_ordered"]
        .sum(min_count=1)
        .rename(columns={"items_ordered": "demand"})
        .sort_values("month")
    )


def _render_historical(
    weekly: pd.DataFrame,
    selected_category: str,
) -> None:
    st.markdown('<div class="section-title">Weekly Demand and 4-Week Moving Average</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-note">Observed order-item counts only; moving average is descriptive and is not a forecast</div>',
        unsafe_allow_html=True,
    )
    if weekly.empty:
        st.info("No historical demand matches the selected period/category.")
        return
    moving = weekly_moving_average(weekly)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=moving["week_start"],
            y=moving["items_ordered"],
            name="Observed demand",
            mode="lines",
            line=dict(color=BLUE, width=2),
            hovertemplate="%{x|%d %b %Y}<br>Observed: %{y:,.0f} items<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=moving["week_start"],
            y=moving["moving_average"],
            name="4-week moving average",
            mode="lines",
            line=dict(color=CYAN, width=3, dash="dot"),
            hovertemplate="%{x|%d %b %Y}<br>4-week average: %{y:,.1f} items<extra></extra>",
        )
    )
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(title="Items ordered")
    show_chart(_plot_layout(fig, 390), width="stretch")
    if selected_category == "All categories":
        monthly = _monthly_demand(weekly)
        if not monthly.empty:
            fig = px.bar(
                monthly,
                x="month",
                y="demand",
                labels={"month": "Month (by week start)", "demand": "Observed items"},
                color_discrete_sequence=[BLUE],
            )
            fig.update_traces(
                hovertemplate="%{x|%B %Y}<br>Demand: %{y:,.0f} items<extra></extra>"
            )
            fig.update_xaxes(tickformat="%b %Y")
            st.markdown('<div class="section-title">Monthly Demand</div>', unsafe_allow_html=True)
            show_chart(_plot_layout(fig, 320), width="stretch")
    else:
        st.caption("Monthly roll-up is available for the full selected category and included in the chart below.")
        monthly = _monthly_demand(weekly)
        fig = px.line(
            monthly,
            x="month",
            y="demand",
            markers=True,
            labels={"month": "Month (by week start)", "demand": "Observed items"},
            color_discrete_sequence=[CYAN],
        )
        fig.update_xaxes(tickformat="%b %Y")
        show_chart(_plot_layout(fig, 320), width="stretch")


def _render_category(weekly_category: pd.DataFrame) -> None:
    if weekly_category.empty:
        st.info("No category demand matches the selected filters.")
        return
    summary = (
        weekly_category.groupby("category_name", as_index=False)["items_ordered"]
        .sum(min_count=1)
        .rename(columns={"items_ordered": "historical_demand"})
        .sort_values("historical_demand", ascending=False)
    )
    total = summary["historical_demand"].sum(min_count=1)
    summary["contribution_pct"] = (
        summary["historical_demand"] / total * 100
        if pd.notna(total) and total
        else np.nan
    )
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="section-title">Top Categories by Historical Demand</div>', unsafe_allow_html=True)
        top = summary.head(10).sort_values("historical_demand")
        fig = px.bar(
            top,
            x="historical_demand",
            y="category_name",
            orientation="h",
            custom_data=["contribution_pct"],
            labels={"historical_demand": "Observed item records", "category_name": "Category"},
            color_discrete_sequence=[BLUE],
        )
        fig.update_traces(
            hovertemplate="%{y}<br>Observed items: %{x:,.0f}<br>Selected-period share: %{customdata[0]:.1f}%<extra></extra>"
        )
        show_chart(_plot_layout(fig), width="stretch")
    with right:
        st.markdown('<div class="section-title">Category Demand Contribution</div>', unsafe_allow_html=True)
        fig = px.treemap(
            summary.head(30),
            path=["category_name"],
            values="historical_demand",
            color="historical_demand",
            color_continuous_scale=["#E8F1FF", CYAN, BLUE, NAVY],
            custom_data=["contribution_pct"],
        )
        fig.update_traces(
            hovertemplate="%{label}<br>Observed items: %{value:,.0f}<br>Share: %{customdata[0]:.1f}%<extra></extra>"
        )
        fig.update_layout(coloraxis_showscale=False)
        show_chart(_plot_layout(fig, 350), width="stretch")
    monthly = weekly_category.copy()
    monthly["month"] = monthly["week_start"].dt.to_period("M").dt.to_timestamp()
    seasonality = (
        monthly.groupby(monthly["month"].dt.month)["items_ordered"]
        .mean()
        .reindex(range(1, 13))
        .rename_axis("month_number")
        .reset_index(name="average_weekly_demand")
    )
    seasonality["month_name"] = pd.to_datetime(
        seasonality["month_number"], format="%m"
    ).dt.month_name()
    seasonality = seasonality.dropna(subset=["average_weekly_demand"])
    if not seasonality.empty:
        st.markdown('<div class="section-title">Demand Seasonality by Month of Year</div>', unsafe_allow_html=True)
        st.caption("Historical average weekly demand grouped by the month containing week_start; limited historical cycles.")
        fig = px.bar(
            seasonality,
            x="month_name",
            y="average_weekly_demand",
            labels={"month_name": "Month of year", "average_weekly_demand": "Average weekly items"},
            color_discrete_sequence=[CYAN],
        )
        show_chart(_plot_layout(fig, 310), width="stretch")

    low = summary.sort_values("historical_demand").head(5)
    high = summary.head(5)
    st.markdown('<div class="section-title">Category Demand Summary</div>', unsafe_allow_html=True)
    st.dataframe(
        summary.rename(
            columns={
                "category_name": "Category",
                "historical_demand": "Observed Items",
                "contribution_pct": "Share of Selected Demand (%)",
            }
        ).style.format(
            {
                "Observed Items": "{:,.0f}",
                "Share of Selected Demand (%)": "{:.1f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Highest observed category: {high.iloc[0]['category_name']} "
        f"({_currencyless(high.iloc[0]['historical_demand'])} items). "
        f"Lowest (among categories with rows): {low.iloc[0]['category_name']} "
        f"({_currencyless(low.iloc[0]['historical_demand'])} items). "
        "No category-level future forecast is saved."
    )


def _render_forecast(
    aggregate_history: pd.DataFrame,
    forecast: pd.DataFrame,
    category: str,
) -> None:
    st.markdown('<div class="section-title">Historical vs Saved Aggregate Forecast</div>', unsafe_allow_html=True)
    if forecast.empty:
        st.info("No saved forecast values are available.")
        return
    fig = go.Figure()
    visible_history = aggregate_history.dropna(subset=["week_start", "items_ordered"])
    if not visible_history.empty:
        fig.add_trace(
            go.Scatter(
                x=visible_history["week_start"],
                y=visible_history["items_ordered"],
                name="Observed historical demand",
                mode="lines",
                line=dict(color=BLUE, width=2),
                hovertemplate="%{x|%d %b %Y}<br>Observed: %{y:,.0f} items<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=forecast["week_start"],
            y=forecast["predicted_items_ordered"],
            name=f"Saved forecast · {SELECTED_MODEL}",
            mode="lines+markers",
            line=dict(color=CYAN, width=3, dash="dash"),
            marker=dict(size=7),
            hovertemplate="%{x|%d %b %Y}<br>Forecast: %{y:,.1f} items<extra></extra>",
        )
    )
    fig.add_vline(
        x=forecast["week_start"].min(),
        line_dash="dot",
        line_color=MUTED,
        annotation_text="Forecast starts",
        annotation_position="top",
    )
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(title="Items ordered")
    show_chart(_plot_layout(fig, 400), width="stretch")
    if category != "All categories":
        st.info(
            "This chart uses aggregate historical demand so it can be compared consistently with the saved "
            "aggregate forecast. The selected category filter applies to the Historical Demand and Category "
            "Demand tabs only; category-level future predictions are not present in the project artifacts."
        )
    st.caption(
        "Future forecast values are the saved output of the selected ARIMA configuration. "
        "No confidence interval or fitted model artifact is available."
    )


def _render_test_evaluation(
    test: pd.DataFrame,
    metrics: pd.DataFrame,
) -> None:
    st.markdown('<div class="section-title">Held-Out Test: Actual vs Predicted</div>', unsafe_allow_html=True)
    if test.empty:
        st.info("Saved held-out actual/predicted rows are unavailable.")
        return
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test["week_start"], y=test["Actual"], name="Actual",
            mode="lines+markers", line=dict(color=BLUE, width=2),
            hovertemplate="%{x|%d %b %Y}<br>Actual: %{y:,.0f} items<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test["week_start"], y=test["Predicted"], name="Predicted",
            mode="lines+markers", line=dict(color=AMBER, width=2, dash="dash"),
            hovertemplate="%{x|%d %b %Y}<br>Predicted: %{y:,.1f} items<extra></extra>",
        )
    )
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    fig.update_yaxes(title="Items ordered")
    show_chart(_plot_layout(fig), width="stretch")

    model_metrics = metrics.loc[metrics["Model"].astype(str).eq(SELECTED_MODEL)].copy()
    if not model_metrics.empty:
        st.markdown('<div class="section-title">Saved Evaluation Metrics</div>', unsafe_allow_html=True)
        st.dataframe(
            model_metrics.rename(
                columns={
                    "Dataset": "Evaluation Split",
                    "Model": "Model",
                    "MAE": "MAE (items)",
                    "RMSE": "RMSE (items)",
                    "MAPE": "MAPE (%)",
                }
            ).style.format(
                {
                    "MAE (items)": "{:,.2f}",
                    "RMSE (items)": "{:,.2f}",
                    "MAPE (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
    st.caption("These are stored evaluation predictions, not future forecast values.")


def _render_model_comparison(metrics: pd.DataFrame) -> None:
    st.markdown('<div class="section-title">Validation Model Comparison</div>', unsafe_allow_html=True)
    comparison = VALIDATION_BENCHMARK.copy()
    comparison["Selection"] = np.where(
        comparison["Model"].eq(SELECTED_MODEL),
        "Selected (lowest validation MAE)",
        "",
    )
    st.dataframe(
        comparison.style.format(
            {
                "MAE": "{:,.3f}",
                "RMSE": "{:,.3f}",
                "MAPE": "{:.3f}%",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Validation benchmark transcribed from Notebook 13's recorded comparison table. "
        "Selection criterion was lowest validation MAE. Only ARIMA(2,1,1) has a persisted future forecast "
        "and saved test metrics in the dashboard data."
    )
    selected_metrics = metrics.loc[
        metrics["Model"].astype(str).eq(SELECTED_MODEL)
    ]
    if not selected_metrics.empty:
        fig = px.bar(
            comparison.sort_values("MAE"),
            x="MAE",
            y="Model",
            orientation="h",
            color="Model",
            color_discrete_sequence=PALETTE,
            labels={"MAE": "Validation MAE (items)"},
        )
        fig.update_layout(showlegend=False)
        show_chart(_plot_layout(fig, 370), width="stretch")
    else:
        st.info("No selected-model validation metric is present in the saved metrics CSV.")


def _render_insights(
    aggregate_history: pd.DataFrame,
    forecast: pd.DataFrame,
    growth: Optional[float],
) -> None:
    st.markdown('<div class="section-title">Demand-Based Planning Signals</div>', unsafe_allow_html=True)
    values = forecast["predicted_items_ordered"].dropna()
    historical = aggregate_history.sort_values("week_start")["items_ordered"].dropna()
    rolling_baseline = historical.tail(4).mean() if len(historical) >= 4 else np.nan
    forecast_average = values.mean() if not values.empty else np.nan
    if pd.notna(rolling_baseline) and rolling_baseline > 0 and pd.notna(forecast_average):
        ratio = forecast_average / rolling_baseline
        if ratio >= 1.2:
            signal = "Higher demand signal"
            note = f"Forecast average is {ratio:.2f}× the latest 4-week observed average."
            color = AMBER
        elif ratio <= 0.8:
            signal = "Lower demand signal"
            note = f"Forecast average is {ratio:.2f}× the latest 4-week observed average."
            color = CYAN
        else:
            signal = "Near recent demand level"
            note = f"Forecast average is {ratio:.2f}× the latest 4-week observed average."
            color = GREEN
    else:
        signal, note, color = "Insufficient baseline", "Four valid observed weeks are needed.", MUTED

    if not values.empty:
        peak_position = values.idxmax()
        peak_forecast = forecast.loc[peak_position]
        peak_text = f"{peak_forecast['week_start']:%d %b %Y} · {_currencyless(peak_forecast['predicted_items_ordered'])} items"
    else:
        peak_text = "Not available"
    growth_text = f"{growth:+.1f}%" if growth is not None else "Unavailable"
    insights = [
        ("Forecast-based demand signal", signal, note, color),
        ("Peak forecast week", peak_text, "Saved aggregate forecast; no category split.", BLUE),
        ("Forecast vs prior equal window", growth_text, "Historical baseline is the immediately preceding matching number of weeks.", CYAN),
    ]
    cols = st.columns(3, gap="small")
    for col, (title, value, detail, accent) in zip(cols, insights):
        col.markdown(
            f"""
            <div class="insight-card" style="border-left:3px solid {accent}">
              <div class="insight-label">{escape(title)}</div>
              <div class="insight-value">{escape(value)}</div>
              <div class="kpi-caption">{escape(detail)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.caption(
        "Signals compare forecast demand with observed demand only. They are planning prompts—not inventory, "
        "stockout, overstock, or service-level measurements."
    )


def render_demand_forecasting(data: Dict[str, pd.DataFrame]) -> None:
    """Render the Demand Forecasting page without refitting forecasting models."""
    try:
        validate_forecast_data(data)
        filters = _read_filters(data)
    except (ValueError, KeyError) as exc:
        st.error(f"Demand Forecasting could not validate the saved data: {exc}")
        return

    selected_rows, weekly = filtered_history(data, filters)
    forecast = selected_forecast(data, filters.horizon)
    test = actual_vs_predicted(data)
    metrics = data["demand_forecast_metrics"]
    history_dates = data["weekly_category_demand"]["week_start"].dropna()
    complete_end = data["demand_forecast_test_results"]["week_start"].max()
    aggregate_filters = ForecastFilters(
        history_dates.min().date(),
        complete_end.date(),
        "All categories",
        filters.horizon,
    )
    _, aggregate_history = filtered_history(data, aggregate_filters)
    growth = expected_growth(aggregate_history, forecast)
    aggregate_chart_filters = ForecastFilters(
        filters.start_date,
        filters.end_date,
        "All categories",
        filters.horizon,
    )
    _, aggregate_chart_history = filtered_history(data, aggregate_chart_filters)

    st.markdown('<div class="page-eyebrow">CommerceIQ · Demand Planning</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="page-title">Demand Forecasting</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Explore historical weekly demand, the saved aggregate forecast and documented model evaluation.</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Historical window: {filters.start_date:%d %b %Y} – {filters.end_date:%d %b %Y}"
        f" · {len(weekly):,} complete historical weeks"
    )
    _kpi_cards(weekly, forecast, growth, metrics)
    if weekly.empty:
        st.info("No historical demand matches the selected date/category filters. Adjust filters to view historical analysis.")
    _render_insights(aggregate_history, forecast, growth)

    _render_tabs(weekly, filters, aggregate_chart_history, forecast, test, metrics, selected_rows)

    latest_history_date = data["demand_forecast_test_results"]["week_start"].max()
    if pd.notna(latest_history_date):
        trailing = data["weekly_category_demand"].loc[
            data["weekly_category_demand"]["week_start"].le(latest_history_date)
        ]
        trailing_total = trailing.groupby("week_start")["items_ordered"].sum().sum()
        st.caption(
            f"Historical demand is restricted to complete weeks through {latest_history_date:%d %b %Y}; "
            "the two later category rows are partial post-cutoff periods and excluded from historical KPIs. "
            f"Selected-window historical items: {_currencyless(weekly['items_ordered'].sum())}. "
            f"Saved full-history demand through cutoff: {_currencyless(trailing_total)}. "
            "Forecast intervals are unavailable; all demand signals are based on historical Olist data."
        )


@st.fragment
def _render_tabs(weekly, filters, aggregate_chart_history, forecast, test, metrics, selected_rows):
    history_tab, forecast_tab, category_tab, performance_tab = st.tabs(
        ["Historical Demand", "Demand Forecast", "Category Demand", "Model Performance"],
        key="demand_forecasting_tabs", on_change="rerun",
    )
    if history_tab.open:
        with history_tab:
            _render_historical(weekly, filters.category)
    if forecast_tab.open:
        with forecast_tab:
            _render_forecast(aggregate_chart_history, forecast, filters.category)
            _render_test_evaluation(test, metrics)
    if category_tab.open:
        with category_tab:
            _render_category(selected_rows)
            st.info(
                "The available forecast is aggregate-only. Category-specific future forecasts, category growth "
                "predictions, and category confidence intervals are not available."
            )
    if performance_tab.open:
        with performance_tab:
            _render_model_comparison(metrics)
