"""Cached access to CommerceIQ's prepared dashboard datasets."""

from collections.abc import Mapping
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


@st.cache_resource(show_spinner="Preparing verified CommerceIQ data...")
def _cloud_directory():
    from cloud_release import private_runtime

    try:
        repo = st.secrets.get("HF_REPO_ID")
        filename = st.secrets.get("HF_BUNDLE_FILE")
        token = st.secrets.get("HF_TOKEN")
        url = st.secrets.get("COMMERCEIQ_BUNDLE_URL")
    except FileNotFoundError:
        repo = filename = token = url = None
    if repo or filename:
        if not (repo and filename and token):
            raise ValueError("Set HF_REPO_ID, HF_BUNDLE_FILE and HF_TOKEN in Streamlit Secrets.")
        return private_runtime(hf=(repo, filename, token))
    if not url:
        raise ValueError("Set HF_REPO_ID, HF_BUNDLE_FILE and HF_TOKEN or COMMERCEIQ_BUNDLE_URL in Streamlit Secrets.")
    return private_runtime(url)


def project_root() -> Path:
    """Prefer the existing local release, including mounted Docker volumes."""
    root = Path(__file__).resolve().parents[1]
    if (root / DATA_FILES["orders"]).is_file():
        return root
    return Path(_cloud_directory().name)


DATE_COLUMNS = {
    "orders": "order_purchase_timestamp",
    "product_sales": "order_purchase_timestamp",
    "weekly_category_demand": "week_start",
    "demand_forecast": "week_start",
    "demand_forecast_test_results": "week_start",
}
NUMERIC_COLUMNS = {
    "orders": ("total_sales", "payment_value"),
    "product_sales": ("price", "freight_value"),
    "payments": ("payment_sequential", "payment_installments", "payment_value"),
    "customer_rfm": ("Recency", "Frequency", "Monetary"),
    "weekly_category_demand": ("items_ordered",),
    "demand_forecast": ("predicted_items_ordered",),
    "demand_forecast_metrics": ("MAE", "RMSE", "MAPE"),
    "demand_forecast_test_results": ("Actual", "Predicted"),
}


def file_version(path: Path):
    """Include missing files so removal and restoration also invalidate derived caches."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return str(path), None, None
    return str(path), info.st_mtime_ns, info.st_size


@st.cache_data(show_spinner=False, max_entries=len(DATA_FILES))
def _read_frame(name: str, version: tuple) -> pd.DataFrame:
    path = Path(version[0])
    if not path.is_file():
        raise FileNotFoundError(f"Required {name} dataset was not found: {path.name}")
    if name == "demand_forecast_test_results":
        frame = pd.read_csv(path, index_col=0, low_memory=False).reset_index()
        frame = frame.rename(columns={frame.columns[0]: "week_start"})
    else:
        frame = pd.read_csv(path, low_memory=False)
    missing_columns = REQUIRED_COLUMNS[name].difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{path.name} is missing required columns: {missing}")
    if name in DATE_COLUMNS:
        column = DATE_COLUMNS[name]
        frame[column] = pd.to_datetime(frame[column], errors="coerce")
    for column in NUMERIC_COLUMNS.get(name, ()):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


class DashboardData(Mapping[str, pd.DataFrame]):
    """One run's view. Read a private copy only when a page requests that table."""

    def __init__(self):
        self._frames = {}
        self.root = project_root()

    def __iter__(self):
        return iter(DATA_FILES)

    def __len__(self):
        return len(DATA_FILES)

    def __getitem__(self, name):
        if name not in self._frames:
            version = file_version(self.root / DATA_FILES[name])
            self._frames[name] = _read_frame(name, version)
        return self._frames[name]


def load_dashboard_data() -> Dict[str, pd.DataFrame]:
    """Materialize every table for offline validation and export."""
    return dict(DashboardData())
