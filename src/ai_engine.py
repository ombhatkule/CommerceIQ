"""Allowlisted, data-grounded business analytics and optional Groq commentary."""

from dataclasses import dataclass
import json
import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from src.customer_intelligence import selected_period_repeat_metrics
from src.customer_sentiment import (
    load_clean_reviews,
    load_sentiment_references,
    negative_keyword_counts,
    prepare_review_data,
)
from src.data_loader import project_root
from src.delivery_risk_prediction import (
    EVALUATION_METRICS,
    historical_delivery_frame,
    _state_performance,
)
from src.demand_forecasting import SELECTED_MODEL, expected_growth
from src.sales_analytics import (
    category_performance,
    monthly_revenue,
    seller_performance,
)


GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
MAX_QUESTION_LENGTH = 1000
SENTIMENT_LABELS = ("positive", "neutral", "negative")


@dataclass
class AnalyticsAnswer:
    """Verified deterministic response and metadata for a supported question."""

    intent: str
    response: str
    sources: Tuple[str, ...]
    period: str
    definition: str
    limitations: str
    chart_type: Optional[str] = None
    chart_data: Optional[pd.DataFrame] = None
    facts: Optional[Dict[str, Any]] = None
    followups: Tuple[str, ...] = ()


def _require_columns(frame: pd.DataFrame, columns: Tuple[str, ...], source: str) -> None:
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{source} is missing required columns: {', '.join(sorted(missing))}")


def _date_period(values: pd.Series) -> str:
    dates = pd.to_datetime(values, errors="coerce").dropna()
    if dates.empty:
        return "No valid dates available"
    return f"{dates.min():%d %b %Y} – {dates.max():%d %b %Y}"


def _money(value: Any) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"R$ {float(value):,.2f}"


def calculate_sales_analytics(data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Summarize order-grain sales and item-grain category/seller performance."""
    orders, items = data["orders"], data["product_sales"]
    _require_columns(
        orders,
        ("order_id", "order_purchase_timestamp", "total_sales", "payment_value"),
        "Master orders",
    )
    _require_columns(
        items,
        (
            "order_id",
            "order_item_id",
            "price",
            "freight_value",
            "product_category_name_english",
            "seller_id",
        ),
        "Product sales",
    )
    if orders["order_id"].duplicated().any():
        raise ValueError("Master orders must contain one row per order_id.")
    sales = pd.to_numeric(orders["total_sales"], errors="coerce")
    payments = pd.to_numeric(orders["payment_value"], errors="coerce")
    category = category_performance(items)
    seller = seller_performance(items, data["sellers"])
    monthly = monthly_revenue(items)
    return {
        "product_sales": float(sales.sum(min_count=1)) if sales.notna().any() else None,
        "payment_value": float(payments.sum(min_count=1)) if payments.notna().any() else None,
        "order_count": int(orders["order_id"].nunique()),
        "period": _date_period(orders["order_purchase_timestamp"]),
        "categories": category,
        "sellers": seller,
        "monthly": monthly,
    }


def calculate_customer_analytics(data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Compute repeat purchase and saved RFM segment summaries at customer grain."""
    orders = data["orders"]
    _require_columns(
        orders,
        ("customer_unique_id", "order_id", "order_purchase_timestamp"),
        "Master orders",
    )
    frequency, _ = selected_period_repeat_metrics(orders)
    customer_count = int(frequency["customer_unique_id"].nunique())
    repeat_count = int(frequency["orders"].gt(1).sum())
    rfm = data["customer_rfm"]
    _require_columns(
        rfm,
        ("customer_unique_id", "Recency", "Frequency", "Monetary", "Customer_Segment"),
        "RFM customer data",
    )
    segment_summary = data["customer_segment_summary"].copy()
    if "Customer_Count" not in segment_summary:
        raise ValueError("Saved customer segment summary has no Customer_Count column.")
    return {
        "customer_count": customer_count,
        "repeat_count": repeat_count,
        "repeat_rate": repeat_count / customer_count if customer_count else None,
        "frequency": frequency,
        "segments": segment_summary,
        "period": _date_period(orders["order_purchase_timestamp"]),
    }


def calculate_delivery_analytics(data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Aggregate historical late deliveries from order-level timestamps."""
    orders = data["orders"]
    frame = historical_delivery_frame(orders)
    states = _state_performance(frame)
    resolved = frame.loc[frame["delivery_resolved"]]
    late_count = int(resolved["historically_late"].sum())
    resolved_count = len(resolved)
    late_rate = late_count / resolved_count if resolved_count else None
    return {
        "resolved_count": resolved_count,
        "late_count": late_count,
        "late_rate": late_rate,
        "ml_target_count": int(resolved["ml_target_late"].sum()),
        "states": states.sort_values(
            ["late_rate", "late_orders"], ascending=False, na_position="last"
        ),
        "period": _date_period(frame.loc[frame["delivery_resolved"], "order_delivered_customer_date"]),
    }


def calculate_demand_analytics(data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Summarize the saved aggregate demand forecast and equal-horizon baseline."""
    weekly = data["weekly_category_demand"].copy()
    forecast = data["demand_forecast"].dropna(
        subset=["week_start", "predicted_items_ordered"]
    ).sort_values("week_start")
    test = data["demand_forecast_test_results"]
    _require_columns(weekly, ("week_start", "items_ordered"), "Weekly category demand")
    _require_columns(forecast, ("week_start", "predicted_items_ordered"), "Saved forecast")
    cutoff = test["week_start"].dropna().max() if "week_start" in test else pd.NaT
    if pd.notna(cutoff):
        weekly = weekly.loc[weekly["week_start"].le(cutoff)]
    history = (
        weekly.groupby("week_start", as_index=False)["items_ordered"]
        .sum(min_count=1)
        .sort_values("week_start")
    )
    horizon = len(forecast)
    growth = expected_growth(history, forecast) if horizon else None
    baseline = (
        float(history.tail(horizon)["items_ordered"].sum(min_count=1))
        if horizon and len(history) >= horizon
        else None
    )
    forecast_total = float(forecast["predicted_items_ordered"].sum(min_count=1))
    return {
        "model": SELECTED_MODEL,
        "forecast": forecast,
        "forecast_total": forecast_total,
        "forecast_average": float(forecast["predicted_items_ordered"].mean()),
        "horizon": horizon,
        "growth_pct": growth,
        "baseline_total": baseline,
        "history": history,
        "history_period": _date_period(history["week_start"]),
        "forecast_period": _date_period(forecast["week_start"]),
    }


def calculate_sentiment_analytics(data: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Summarize unique review labels and saved keyword evidence without raw text."""
    raw_reviews = load_clean_reviews()
    _, keyword_reference = load_sentiment_references()
    reviews, _, duplicate_rows = prepare_review_data(
        raw_reviews,
        data["customer_sentiment"],
        data["orders"],
        data["product_sales"],
    )
    total = int(reviews["review_id"].nunique())
    comments = int(reviews.loc[reviews["has_written_comment"], "review_id"].nunique())
    classified = reviews.loc[reviews["sentiment"].isin(SENTIMENT_LABELS)]
    class_count = int(classified["review_id"].nunique())
    negative = int(
        classified.loc[classified["sentiment"].eq("negative"), "review_id"].nunique()
    )
    keywords = negative_keyword_counts(reviews, keyword_reference).head(8)
    return {
        "total_reviews": total,
        "written_comments": comments,
        "classified_reviews": class_count,
        "negative_reviews": negative,
        "negative_pct": negative / class_count if class_count else None,
        "keywords": keywords,
        "period": _date_period(reviews["review_creation_date"]),
        "duplicate_prediction_rows": duplicate_rows,
        "saved_confidence_reviews": int(
            reviews.loc[reviews["sentiment_confidence"].notna(), "review_id"].nunique()
        ),
    }


def calculate_model_analytics() -> Dict[str, Any]:
    """Return documented final-test delivery ranking metrics, without rescoring test."""
    final_test = EVALUATION_METRICS.loc[
        EVALUATION_METRICS["Partition"].eq("Final test")
    ].copy()
    if final_test.empty:
        raise ValueError("Documented final-test delivery metrics are unavailable.")
    best = final_test.sort_values(
        ["Average Precision", "ROC-AUC"], ascending=False
    ).iloc[0]
    return {
        "results": final_test.sort_values("Average Precision", ascending=False),
        "best_model": str(best["Model"]),
        "best_ap": float(best["Average Precision"]),
        "best_roc_auc": float(best["ROC-AUC"]),
        "period": "Approval dates 01 May–17 Aug 2018; delivered cohort",
    }


def build_analytics_snapshot(data: Dict[str, pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    """Compute the page's small, reusable aggregate snapshot once per session."""
    functions: Dict[str, Callable[[], Dict[str, Any]]] = {
        "sales": lambda: calculate_sales_analytics(data),
        "customers": lambda: calculate_customer_analytics(data),
        "delivery": lambda: calculate_delivery_analytics(data),
        "demand": lambda: calculate_demand_analytics(data),
        "sentiment": lambda: calculate_sentiment_analytics(data),
        "models": calculate_model_analytics,
    }
    snapshot = {}
    for name, function in functions.items():
        try:
            snapshot[name] = {"available": True, **function()}
        except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
            snapshot[name] = {"available": False, "error": str(exc)}
    return snapshot


def classify_question(question: str) -> Optional[str]:
    """Map natural-language prompts to an explicit allowlist; never execute input."""
    text = re.sub(r"\s+", " ", question.casefold()).strip()
    if not text:
        return None
    if any(term in text for term in ("complaint", "complaints", "sentiment", "negative feedback")):
        return "sentiment"
    if "seller" in text and any(term in text for term in ("sales", "revenue", "top", "performance")):
        return "sellers"
    if ("delivery" in text or "late" in text or "delay" in text) and any(
        term in text for term in ("model", "best", "performs", "risk")
    ):
        return "delivery_model"
    if any(term in text for term in ("segment", "rfm", "retention", "repeat customer")):
        if any(term in text for term in ("repeat", "rate", "purchase")) and "segment" not in text:
            return "repeat"
        return "segments"
    if any(term in text for term in ("repeat purchase", "repeat customer rate", "returning customer")):
        return "repeat"
    if any(term in text for term in ("demand", "forecast", "next 12 week", "next twelve week")):
        return "demand"
    if any(term in text for term in ("category", "categories", "product")) and any(
        term in text for term in ("sales", "revenue", "highest", "top", "generate")
    ):
        return "categories"
    if any(term in text for term in ("state", "states")) and any(
        term in text for term in ("delay", "late", "delivery")
    ):
        return "delivery_states"
    if any(term in text for term in ("revenue", "sales", "payment", "orders")):
        return "sales"
    if any(term in text for term in ("improve", "recommend", "business performance", "action")):
        return "recommendations"
    return None


def _answer(
    intent: str,
    response: str,
    sources: Tuple[str, ...],
    period: str,
    definition: str,
    limitations: str,
    chart_type: Optional[str] = None,
    chart_data: Optional[pd.DataFrame] = None,
    facts: Optional[Dict[str, Any]] = None,
    followups: Tuple[str, ...] = (),
) -> AnalyticsAnswer:
    return AnalyticsAnswer(
        intent=intent,
        response=response,
        sources=sources,
        period=period,
        definition=definition,
        limitations=limitations,
        chart_type=chart_type,
        chart_data=chart_data,
        facts=facts or {},
        followups=followups,
    )


def _sales_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    sales = snapshot["sales"]
    monthly = sales["monthly"].tail(18).copy()
    response = (
        f"Historical product sales total {_money(sales['product_sales'])} across "
        f"{sales['order_count']:,} distinct orders. Recorded payments total "
        f"{_money(sales['payment_value'])} and are a separate order-level measure."
    )
    return _answer(
        "sales",
        response,
        ("data/processed/powerbi_master_orders.csv", "data/processed/powerbi_product_sales.csv"),
        sales["period"],
        "Product sales are the sum of order-level total_sales (excluding freight); payment_value is reported separately. Orders are distinct order_id values.",
        "Historical Olist data, not current live performance. Missing payment values are not interpreted as zero.",
        "line",
        monthly.rename(columns={"month": "Period", "revenue": "Product sales"}),
        {"total_product_sales": sales["product_sales"], "payments": sales["payment_value"]},
        ("Which product categories generate the highest sales?", "What is the repeat customer rate?"),
    )


def _category_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    categories = snapshot["sales"]["categories"].dropna(subset=["revenue"]).head(10).copy()
    chart = categories.rename(columns={"category": "Category", "revenue": "Product sales"})
    top = categories.head(5)
    summary = "; ".join(
        f"{row.category}: {_money(row.revenue)}"
        for row in top.itertuples(index=False)
    )
    return _answer(
        "categories",
        f"Top product categories by item-price revenue: {summary}.",
        ("data/processed/powerbi_product_sales.csv",),
        snapshot["sales"]["period"],
        "Category revenue sums price at the order-item grain; freight is excluded and no order-level payments are joined.",
        "Category amounts are historical product sales and may include a missing-category bucket in the full chart.",
        "bar",
        chart,
        {"top_categories": top[["category", "revenue"]].to_dict("records")},
        ("Which sellers have the highest product sales?", "What is our total revenue?"),
    )


def _seller_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    sellers = snapshot["sales"]["sellers"].dropna(subset=["revenue"]).copy()
    # Aggregate locations for display rather than exposing seller identifiers.
    by_location = (
        sellers.groupby(["seller_state", "seller_city"], dropna=False, as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("orders", "sum"))
        .sort_values("revenue", ascending=False)
        .head(10)
    )
    if by_location.empty:
        return _answer(
            "sellers",
            "Seller performance is unavailable because no valid item-price records were found.",
            ("data/processed/powerbi_product_sales.csv", "data/cleaned/sellers_cleaned.csv"),
            snapshot["sales"]["period"],
            "Seller revenue aggregates item price by seller location.",
            "No valid seller records are available.",
        )
    top = by_location.head(5)
    details = []
    for row in top.itertuples(index=False):
        city = "(unknown city)" if pd.isna(row.seller_city) else str(row.seller_city)
        state = "(unknown state)" if pd.isna(row.seller_state) else str(row.seller_state)
        details.append(f"{city}, {state}: {_money(row.revenue)}")
    chart = by_location.copy()
    chart["Seller location"] = (
        chart["seller_city"].fillna("(unknown city)").astype(str)
        + ", "
        + chart["seller_state"].fillna("(unknown state)").astype(str)
    )
    return _answer(
        "sellers",
        f"Top seller locations by item-price revenue: {'; '.join(details)}.",
        ("data/processed/powerbi_product_sales.csv", "data/cleaned/sellers_cleaned.csv"),
        snapshot["sales"]["period"],
        "Item-price revenue is aggregated per seller, then grouped by location; seller IDs are omitted from the answer.",
        "Location aggregates may combine multiple sellers in the same city and state; historical results are not a seller quality ranking.",
        "bar",
        chart.rename(columns={"revenue": "Product sales"}),
        {"top_locations": top[["seller_state", "seller_city", "revenue"]].to_dict("records")},
        ("Which product categories generate the highest sales?", "What is our total revenue?"),
    )


def _repeat_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    customers = snapshot["customers"]
    rate = customers["repeat_rate"]
    percent = f"{rate:.1%}" if rate is not None else "unavailable"
    frequency = customers["frequency"].copy()
    distribution = (
        frequency["orders"].value_counts().sort_index().rename_axis("Orders per customer")
        .reset_index(name="Customers")
    )
    return _answer(
        "repeat",
        f"{customers['repeat_count']:,} of {customers['customer_count']:,} customers placed multiple distinct orders "
        f"({percent} repeat purchase rate).",
        ("data/processed/powerbi_master_orders.csv",),
        customers["period"],
        "Repeat customer rate = distinct customer_unique_id values with more than one distinct order_id divided by customers with at least one valid order.",
        "The calculation uses the available historical order table and its included order statuses; it does not imply future retention.",
        "bar",
        distribution.tail(12),
        {"repeat_customer_rate": rate, "repeat_customers": customers["repeat_count"]},
        ("Which customer segments need attention?", "What is our total revenue?"),
    )


def _segment_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    segments = snapshot["customers"]["segments"].copy()
    attention_names = {"At Risk Repeat", "Hibernating Repeat", "Lost One-Time"}
    attention = segments.loc[segments["Customer_Segment"].isin(attention_names)].copy()
    if attention.empty:
        attention = segments.sort_values("Average_Recency", ascending=False).head(3).copy()
    attention = attention.sort_values("Customer_Count", ascending=False)
    lines = []
    for row in attention.itertuples(index=False):
        lines.append(
            f"{row.Customer_Segment}: {int(row.Customer_Count):,} customers, "
            f"average recency {float(row.Average_Recency):.0f} days, "
            f"average frequency {float(row.Average_Frequency):.2f}, "
            f"average monetary value {_money(row.Average_Monetary)}"
        )
    chart = attention.rename(
        columns={"Customer_Segment": "Segment", "Customer_Count": "Customers"}
    )
    return _answer(
        "segments",
        "Existing RFM labels that may merit retention review: " + "; ".join(lines) + ".",
        ("data/processed/customer_segmentation.csv", "data/processed/customer_segment_analysis.csv"),
        "Lifetime RFM snapshot in the saved customer segmentation output",
        "Uses the existing rule-based RFM segment labels and their saved customer count, average recency, frequency, and monetary profiles.",
        "Segment labels are analytical rules, not a supervised prediction or clustering model; recency is measured as stored in the RFM artifact.",
        "bar",
        chart,
        {"segments": attention[["Customer_Segment", "Customer_Count", "Average_Recency", "Average_Frequency", "Average_Monetary"]].to_dict("records")},
        ("What is the repeat customer rate?", "How can we improve business performance?"),
    )


def _delivery_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    delivery = snapshot["delivery"]
    states = delivery["states"].dropna(subset=["late_rate"]).head(10).copy()
    if states.empty:
        return _answer(
            "delivery_states",
            "State-level delivery delay results are unavailable because no resolved delivered orders were found.",
            ("data/processed/powerbi_master_orders.csv",),
            delivery["period"],
            "Historical late rate = delivered orders with actual delivery after the estimated calendar date divided by resolved delivered orders.",
            "No valid resolved deliveries were available.",
        )
    top = states.head(5)
    details = "; ".join(
        f"{row.customer_state}: {float(row.late_rate):.1%} late "
        f"({int(row.late_orders):,} of {int(row.orders):,} resolved)"
        for row in top.itertuples(index=False)
    )
    return _answer(
        "delivery_states",
        f"States with the highest historical late-delivery rates: {details}. "
        f"Across the dataset, {delivery['late_count']:,} of {delivery['resolved_count']:,} resolved deliveries "
        f"were late ({delivery['late_rate']:.1%}).",
        ("data/processed/powerbi_master_orders.csv",),
        delivery["period"],
        "Historical late means actual delivery occurred after the estimated date (>0 calendar days); the delivery ML label is stricter (>3 days).",
        "State rankings are descriptive, small samples can have unstable rates, and these historical associations are not causal or live logistics risks.",
        "bar",
        states.rename(columns={"customer_state": "State", "late_rate": "Late delivery rate"}),
        {"resolved_late_rate": delivery["late_rate"], "late_orders": delivery["late_count"]},
        ("Which delivery risk model performs best?", "How can we improve business performance?"),
    )


def _demand_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    demand = snapshot["demand"]
    growth = demand["growth_pct"]
    growth_text = f"{growth:+.1f}%" if growth is not None else "unavailable"
    response = (
        f"The saved {demand['model']} forecast totals {demand['forecast_total']:,.0f} items over "
        f"{demand['horizon']} weeks (average {demand['forecast_average']:,.0f} per week). "
        f"That is a {growth_text} change versus the preceding equal-length historical window."
    )
    chart = demand["forecast"].rename(
        columns={"week_start": "Week", "predicted_items_ordered": "Forecast items"}
    )
    return _answer(
        "demand",
        response,
        (
            "data/processed/12_week_demand_forecast.csv",
            "data/processed/weekly_category_demand.csv",
            "data/processed/demand_forecast_metrics.csv",
        ),
        f"Forecast {demand['forecast_period']}; historical baseline through {demand['history_period']}",
        "Expected demand is the sum of saved aggregate weekly item forecasts. Growth compares its total with the preceding 12 complete historical weeks.",
        "Forecast values are predictions, not observed outcomes or inventory availability. The saved forecast is aggregate and has no confidence intervals.",
        "line",
        chart,
        {"forecast_total_items": demand["forecast_total"], "growth_pct": growth},
        ("Which product categories generate the highest sales?", "How can we improve business performance?"),
    )


def _sentiment_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    sentiment = snapshot["sentiment"]
    keywords = sentiment["keywords"].copy()
    keyword_text = "; ".join(
        f"{row.Keyword} ({int(row['Negative review count']):,} unique negative reviews)"
        for _, row in keywords.head(5).iterrows()
    )
    if not keyword_text:
        keyword_text = "No matching saved negative-keyword terms were found."
    chart = keywords.head(10).rename(
        columns={"Negative review count": "Negative reviews"}
    )
    negative_pct = sentiment["negative_pct"]
    pct_text = f"{negative_pct:.1%}" if negative_pct is not None else "unavailable"
    return _answer(
        "sentiment",
        f"{sentiment['negative_reviews']:,} of {sentiment['classified_reviews']:,} uniquely classified reviews "
        f"are negative ({pct_text}). Frequent negative-review terms from the saved keyword vocabulary: {keyword_text}.",
        (
            "data/processed/powerbi_customer_sentiment.csv",
            "data/cleaned/order_reviews_cleaned.csv",
            "data/processed/negative_review_keywords.csv",
        ),
        sentiment["period"],
        "Negative share uses unique review IDs with an available saved sentiment label. Keyword counts count each distinct negative review once per saved term.",
        "Reviews without saved model outputs are excluded from sentiment percentages, not treated as neutral. No live multilingual inference model or independent accuracy evaluation is available.",
        "bar",
        chart,
        {"negative_share": negative_pct, "top_keywords": keywords.head(5)[["Keyword", "Negative review count"]].to_dict("records")},
        ("Which customer segments need attention?", "How can we improve business performance?"),
    )


def _model_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    models = snapshot["models"]
    result = models["results"].head(3).copy()
    lines = "; ".join(
        f"{row['Model']}: AP {row['Average Precision']:.4f}, ROC-AUC {row['ROC-AUC']:.4f}"
        for _, row in result.iterrows()
    )
    return _answer(
        "delivery_model",
        f"By documented final-test Average Precision, {models['best_model']} ranks first "
        f"(AP {models['best_ap']:.4f}, ROC-AUC {models['best_roc_auc']:.4f}). "
        f"Final-test comparison: {lines}.",
        ("reports/delivery_delay_model_evaluation.md",),
        models["period"],
        "Model ranking uses documented final-test Average Precision for the >3-calendar-day delivery-delay target; ROC-AUC is also provided.",
        "Final-test results are from a reconstructed, one-time held-out cohort. Scores are uncalibrated, class imbalance is substantial, and this result does not establish production readiness.",
        "bar",
        result.rename(columns={"Model": "Model name"}),
        {"selected_by_test_ap": models["best_model"], "average_precision": models["best_ap"]},
        ("Which states have the highest delivery delays?", "How can we improve business performance?"),
    )


def _recommendations_answer(snapshot: Dict[str, Dict[str, Any]]) -> AnalyticsAnswer:
    categories = snapshot["sales"]["categories"].dropna(subset=["revenue"]).head(3)
    delivery = snapshot["delivery"]["states"].dropna(subset=["late_rate"]).head(1)
    customers = snapshot["customers"]
    demand = snapshot["demand"]
    sentiment = snapshot["sentiment"]
    recommendations = []
    if not categories.empty:
        recommendations.append(
            f"Review the top product categories ({', '.join(categories['category'].head(3).astype(str))}) for assortment and margin opportunities; this view reports sales, not margin."
        )
    if not delivery.empty:
        state = delivery.iloc[0]
        recommendations.append(
            f"Investigate fulfillment handoffs and carrier routes in {state['customer_state']}, which has the highest observed state late rate in this dataset."
        )
    recommendations.append(
        f"Consider tailored retention outreach for saved RFM segments with elevated recency; {customers['repeat_count']:,} customers have repeat orders."
    )
    if demand["growth_pct"] is not None and demand["growth_pct"] < 0:
        recommendations.append(
            "Use the saved lower aggregate demand forecast for scenario planning, not as evidence of actual inventory surplus."
        )
    if sentiment["negative_pct"] is not None:
        recommendations.append(
            f"Review recurring issues in negative feedback; {sentiment['negative_pct']:.1%} of reviews with saved labels are negative."
        )
    chart = categories.head(8).rename(
        columns={"category": "Category", "revenue": "Product sales"}
    )
    return _answer(
        "recommendations",
        "Evidence-based opportunities:\n\n"
        + "\n".join(f"- {item}" for item in recommendations)
        + "\n\nThese are review priorities, not guaranteed interventions or causal conclusions.",
        (
            "data/processed/powerbi_master_orders.csv",
            "data/processed/powerbi_product_sales.csv",
            "data/processed/customer_segment_analysis.csv",
            "data/processed/12_week_demand_forecast.csv",
            "data/processed/powerbi_customer_sentiment.csv",
        ),
        "Source-specific historical periods are shown in each supporting dashboard; demand is a saved future forecast.",
        "Recommendations summarize aggregate sales, historical delivery, repeat-order, RFM, demand forecast, and saved sentiment outputs.",
        "No causal impact or guaranteed improvement is estimated. Forecasts are not observed demand; sentiment labels have no independent accuracy evaluation.",
        "bar",
        chart,
        {
            "top_categories": categories["category"].head(3).astype(str).tolist(),
            "worst_delivery_state": delivery.iloc[0]["customer_state"] if not delivery.empty else None,
            "repeat_rate": customers["repeat_rate"],
            "forecast_growth_pct": demand["growth_pct"],
            "negative_sentiment_pct": sentiment["negative_pct"],
        },
        ("What is our total revenue?", "Which customer segments need attention?"),
    )


def answer_business_question(
    question: str,
    snapshot: Dict[str, Dict[str, Any]],
) -> Optional[AnalyticsAnswer]:
    """Return an answer only through fixed, reviewed analytics handlers."""
    if not isinstance(question, str) or not question.strip():
        return None
    if len(question) > MAX_QUESTION_LENGTH:
        raise ValueError(f"Question is too long; limit is {MAX_QUESTION_LENGTH} characters.")
    intent = classify_question(question)
    if intent is None:
        return None
    section_by_intent = {
        "sales": "sales",
        "categories": "sales",
        "sellers": "sales",
        "repeat": "customers",
        "segments": "customers",
        "delivery_states": "delivery",
        "demand": "demand",
        "sentiment": "sentiment",
        "delivery_model": "models",
        "recommendations": None,
    }
    required_section = section_by_intent[intent]
    if required_section is not None and not snapshot.get(required_section, {}).get("available", True):
        reason = snapshot.get(required_section, {}).get("error", "Source data is unavailable.")
        return _answer(
            intent,
            f"I cannot answer this question from the available project data: {reason}",
            (),
            "Unavailable",
            "No metric was calculated.",
            "The required source or artifact was not available.",
        )
    if intent == "recommendations" and not all(
        snapshot.get(name, {}).get("available", True)
        for name in ("sales", "customers", "delivery", "demand", "sentiment", "models")
    ):
        return _answer(
            intent,
            "I cannot build the cross-domain business recommendations because one or more analytics sources are unavailable.",
            (),
            "Unavailable",
            "No cross-domain recommendation was calculated.",
            "Inspect each evaluation section for missing project artifacts.",
        )
    handlers: Dict[str, Callable[[Dict[str, Dict[str, Any]]], AnalyticsAnswer]] = {
        "sales": _sales_answer,
        "categories": _category_answer,
        "sellers": _seller_answer,
        "repeat": _repeat_answer,
        "segments": _segment_answer,
        "delivery_states": _delivery_answer,
        "demand": _demand_answer,
        "sentiment": _sentiment_answer,
        "delivery_model": _model_answer,
        "recommendations": _recommendations_answer,
    }
    handler = handlers.get(intent or "")
    return handler(snapshot) if handler else None


def build_dynamic_insights(
    snapshot: Dict[str, Dict[str, Any]],
) -> List[Dict[str, str]]:
    """Build high-level insight cards solely from computed aggregate outputs."""
    sales = snapshot.get("sales", {})
    customers = snapshot.get("customers", {})
    delivery = snapshot.get("delivery", {})
    demand = snapshot.get("demand", {})
    sentiment = snapshot.get("sentiment", {})
    models = snapshot.get("models", {})
    sales_available = sales.get("available", True)
    customers_available = customers.get("available", True)
    delivery_available = delivery.get("available", True)
    demand_available = demand.get("available", True)
    sentiment_available = sentiment.get("available", True)
    models_available = models.get("available", True)
    categories = (
        sales["categories"].dropna(subset=["revenue"])
        if sales_available
        else pd.DataFrame()
    )
    top_category = categories.iloc[0] if not categories.empty else None
    state = (
        delivery["states"].dropna(subset=["late_rate"])
        if delivery_available
        else pd.DataFrame()
    )
    top_state = state.iloc[0] if not state.empty else None
    keywords = sentiment.get("keywords", pd.DataFrame()) if sentiment_available else pd.DataFrame()
    keyword = keywords.iloc[0] if not keywords.empty else None
    growth = demand.get("growth_pct") if demand_available else None
    return [
        {
            "title": "Revenue performance",
            "body": (
                f"{_money(sales['product_sales'])} product sales across {sales['order_count']:,} distinct orders; "
                "freight is excluded from product sales."
                if sales_available
                else "Sales data or required columns are unavailable."
            ),
            "source": "Order-level master dataset",
        },
        {
            "title": "Top category",
            "body": (
                f"{top_category['category']} leads by item-price revenue at {_money(top_category['revenue'])}."
                if top_category is not None
                else "Category revenue is unavailable."
            ),
            "source": "Item-grain product sales",
        },
        {
            "title": "Retention opportunity",
            "body": (
                f"{customers['repeat_rate']:.1%} of customers have multiple distinct orders; "
                "use saved RFM labels to guide retention review."
                if customers_available and customers["repeat_rate"] is not None
                else "Repeat-order rate is unavailable."
            ),
            "source": "Distinct customer and order IDs",
        },
        {
            "title": "Delivery bottleneck",
            "body": (
                f"{top_state['customer_state']} has the highest historical late rate "
                f"({top_state['late_rate']:.1%}, {int(top_state['late_orders']):,} orders)."
                if top_state is not None
                else "State-level resolved delivery data is unavailable."
            ),
            "source": "Delivered orders with valid actual/estimated dates",
        },
        {
            "title": "Demand forecast",
            "body": (
                f"Saved {demand['model']} projects a {growth:+.1f}% change over the next "
                f"{demand['horizon']} weeks versus the preceding equal-length baseline."
                if demand_available and growth is not None
                else "Saved forecast comparison is unavailable."
            ),
            "source": "Saved aggregate forecast; not observed outcomes",
        },
        {
            "title": "Customer feedback",
            "body": (
                f"{sentiment['negative_pct']:.1%} of classified reviews are negative; "
                f"leading saved keyword: {keyword['Keyword']}."
                if sentiment_available and sentiment["negative_pct"] is not None and keyword is not None
                else "Sentiment output is unavailable."
            ),
            "source": "Unique classified review IDs",
        },
        {
            "title": "Model limitations",
            "body": (
                f"{models['best_model']} leads by final-test AP ({models['best_ap']:.4f}), "
                "but held-out performance is modest and scores are uncalibrated."
                if models_available
                else "Documented delivery model evaluation is unavailable."
            ),
            "source": "Documented delivery model evaluation",
        },
    ]


def groq_configuration() -> Tuple[str, str]:
    """Read optional Groq credentials/model from environment or Streamlit secrets."""
    def secret(name: str) -> str:
        try:
            value = st.secrets.get(name, "")
        except StreamlitSecretNotFoundError:
            value = ""
        return str(value).strip()

    api_key = os.getenv("GROQ_API_KEY", "").strip() or secret("GROQ_API_KEY")
    model = (
        os.getenv("GROQ_MODEL", "").strip()
        or secret("GROQ_MODEL")
        or DEFAULT_GROQ_MODEL
    )
    if len(model) > 160:
        raise ValueError("GROQ_MODEL must be no more than 160 characters.")
    return api_key, model


def generate_qualitative_context(
    answer: AnalyticsAnswer,
) -> Tuple[Optional[str], str]:
    """Ask Groq only for qualitative context; deterministic metrics remain authoritative."""
    api_key, model = groq_configuration()
    if not api_key:
        return None, "Groq is not configured; showing the local analytics answer."

    # Never transmit the user's raw prompt, review text, customer identifiers, or row-level data.
    def numeric_facts(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: numeric_facts(item)
                for key, item in value.items()
                if isinstance(item, dict)
                or isinstance(item, list)
                or isinstance(item, (int, float, np.integer, np.floating))
            }
        if isinstance(value, list):
            return [numeric_facts(item) for item in value if isinstance(item, dict)]
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            return float(value) if np.isfinite(value) else None
        return None

    aggregate_payload = {
        "analytics_topic": answer.intent,
        "verified_numeric_facts": numeric_facts(answer.facts or {}),
        "metric_definition": answer.definition,
        "limitations": answer.limitations,
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Provide only a brief qualitative explanation or practical follow-up based on the verified "
                "aggregate facts supplied. Do not repeat, calculate, invent, or mention any number, date, "
                "percentage, currency, count, model score, or identifier. Do not claim causality or guaranteed results. "
                "The local analytics answer is authoritative. Return plain text only."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(aggregate_payload, ensure_ascii=False),
        },
    ]
    try:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 160,
        }
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
        response = requests.post(
            GROQ_ENDPOINT,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=(4, 18),
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        if not isinstance(content, str):
            raise ValueError("Groq returned a non-text response.")
        content = content.strip()
        if (
            not content
            or len(content) > 800
            or re.search(r"\d|%|R\$|USD|BRL", content, flags=re.IGNORECASE)
        ):
            return None, "Groq response was outside the qualitative-only format; local analytics answer shown."
        return content, f"Optional qualitative context from Groq ({model}); local metrics remain authoritative."
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError):
        return None, "Groq is unavailable; the local verified analytics answer is shown."
