"""Cached access to CommerceIQ's prepared dashboard datasets."""

from pathlib import Path
from typing import Dict

import pandas as pd
import streamlit as st


DATA_FILES = {
    "orders": Path("data/processed/powerbi_master_orders.csv"),
    "product_sales": Path("data/processed/powerbi_product_sales.csv"),
    "customer_segments": Path("data/processed/powerbi_customer_segments.csv"),
    "customer_sentiment": Path("data/processed/powerbi_customer_sentiment.csv"),
    "payments": Path("data/cleaned/order_payments_cleaned.csv"),
    "sellers": Path("data/cleaned/sellers_cleaned.csv"),
    "customer_rfm": Path("data/processed/customer_segmentation.csv"),
    "customer_segment_summary": Path("data/processed/customer_segment_analysis.csv"),
    "weekly_category_demand": Path("data/processed/weekly_category_demand.csv"),
    "demand_forecast": Path("data/processed/12_week_demand_forecast.csv"),
    "demand_forecast_metrics": Path("data/processed/demand_forecast_metrics.csv"),
    "demand_forecast_test_results": Path(
        "data/processed/demand_forecast_test_results.csv"
    ),
}

REQUIRED_COLUMNS = {
    "orders": {
        "order_id",
        "order_status",
        "order_purchase_timestamp",
        "customer_unique_id",
        "customer_state",
        "total_sales",
        "payment_value",
        "delivery_status",
    },
    "product_sales": {
        "order_id",
        "order_item_id",
        "product_id",
        "seller_id",
        "price",
        "freight_value",
        "order_purchase_timestamp",
        "product_category_name_english",
    },
    "customer_segments": {"customer_unique_id", "Customer_Segment"},
    "customer_sentiment": {"order_id", "sentiment"},
    "payments": {
        "order_id",
        "payment_sequential",
        "payment_type",
        "payment_installments",
        "payment_value",
    },
    "sellers": {"seller_id", "seller_city", "seller_state"},
    "customer_rfm": {
        "customer_unique_id",
        "Recency",
        "Frequency",
        "Monetary",
        "Customer_Segment",
    },
    "customer_segment_summary": {
        "Customer_Segment",
        "Customer_Count",
        "Average_Recency",
        "Average_Frequency",
        "Average_Monetary",
        "Total_Revenue",
        "Revenue_Percentage",
    },
    "weekly_category_demand": {"week_start", "category_name", "items_ordered"},
    "demand_forecast": {"week_start", "predicted_items_ordered"},
    "demand_forecast_metrics": {"Dataset", "Model", "MAE", "RMSE", "MAPE"},
    "demand_forecast_test_results": {"Actual", "Predicted"},
}


def project_root() -> Path:
    """Resolve the project root relative to this module, not the current directory."""
    return Path(__file__).resolve().parents[1]


@st.cache_data(show_spinner="Loading prepared CommerceIQ data...")
def load_dashboard_data() -> Dict[str, pd.DataFrame]:
    """Read, validate, and normalize the dashboard CSV sources."""
    root = project_root()
    frames: Dict[str, pd.DataFrame] = {}

    for name, relative_path in DATA_FILES.items():
        path = root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Required {name} dataset was not found: {path}")

        if name == "demand_forecast_test_results":
            frame = pd.read_csv(path, index_col=0, low_memory=False).reset_index()
            frame = frame.rename(columns={frame.columns[0]: "week_start"})
        else:
            frame = pd.read_csv(path, low_memory=False)
        missing_columns = REQUIRED_COLUMNS[name].difference(frame.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{path} is missing required columns: {missing}")
        frames[name] = frame

    orders = frames["orders"]
    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    for column in ("total_sales", "payment_value"):
        orders[column] = pd.to_numeric(orders[column], errors="coerce")

    products = frames["product_sales"]
    products["order_purchase_timestamp"] = pd.to_datetime(
        products["order_purchase_timestamp"], errors="coerce"
    )
    for column in ("price", "freight_value"):
        products[column] = pd.to_numeric(products[column], errors="coerce")

    payments = frames["payments"]
    for column in ("payment_sequential", "payment_installments", "payment_value"):
        payments[column] = pd.to_numeric(payments[column], errors="coerce")

    rfm = frames["customer_rfm"]
    for column in ("Recency", "Frequency", "Monetary"):
        rfm[column] = pd.to_numeric(rfm[column], errors="coerce")

    weekly = frames["weekly_category_demand"]
    weekly["week_start"] = pd.to_datetime(weekly["week_start"], errors="coerce")
    weekly["items_ordered"] = pd.to_numeric(weekly["items_ordered"], errors="coerce")

    forecast = frames["demand_forecast"]
    forecast["week_start"] = pd.to_datetime(forecast["week_start"], errors="coerce")
    forecast["predicted_items_ordered"] = pd.to_numeric(
        forecast["predicted_items_ordered"], errors="coerce"
    )

    metrics = frames["demand_forecast_metrics"]
    for column in ("MAE", "RMSE", "MAPE"):
        metrics[column] = pd.to_numeric(metrics[column], errors="coerce")

    test_results = frames["demand_forecast_test_results"]
    test_results["week_start"] = pd.to_datetime(
        test_results["week_start"], errors="coerce"
    )
    for column in ("Actual", "Predicted"):
        test_results[column] = pd.to_numeric(test_results[column], errors="coerce")

    return frames
