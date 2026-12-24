"""Offline regression checks. Run from the project root with unittest discovery."""
import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import sentiment_engine
from src.ai_engine import classify_question
from src.customer_intelligence import selected_period_repeat_metrics
from src.data_loader import load_dashboard_data
from src.delivery_risk_prediction import FEATURE_COLUMNS, validate_feature_frame
from src.demand_forecasting import actual_vs_predicted, selected_forecast, validate_forecast_data
from src.sales_analytics import monthly_growth, monthly_revenue

ROOT = Path(__file__).resolve().parents[1]


class OfflineLogic(unittest.TestCase):
    def test_revenue_excludes_freight_and_missing_dates(self):
        items = pd.DataFrame({
            "order_purchase_timestamp": pd.to_datetime(["2018-01-01", "2018-01-03", None]),
            "price": [10, 15, 100],
            "freight_value": [8, 5, 7],
        })
        self.assertEqual(monthly_revenue(items)["revenue"].tolist(), [25])

    def test_growth_with_zero_base(self):
        result = monthly_growth(pd.DataFrame({"revenue": [0, 20, 25]}))
        self.assertTrue(result.growth_pct.iloc[:2].isna().all())
        self.assertEqual(result.growth_pct.iloc[2], 25)

    def test_repeat_purchases_deduplicate_orders(self):
        orders = pd.DataFrame({
            "customer_unique_id": ["a", "b", "a", "a"],
            "order_id": [2, 3, 1, 1],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-01-04", "2018-01-08", "2018-01-01", "2018-01-01"]
            ),
        })
        counts, gap = selected_period_repeat_metrics(orders)
        self.assertEqual(counts.set_index("customer_unique_id").orders.to_dict(), {"a": 2, "b": 1})
        self.assertEqual(gap, 3)

    def test_delivery_schema_rejects_reordered_or_incomplete_batches(self):
        self.assertEqual(len(FEATURE_COLUMNS), 21)
        for columns in (FEATURE_COLUMNS[::-1], FEATURE_COLUMNS[:-1], FEATURE_COLUMNS * 2):
            with self.subTest(columns=len(columns)), self.assertRaisesRegex(ValueError, "order|missing|duplicate"):
                validate_feature_frame(pd.DataFrame([[1] * len(columns)], columns=columns))

    @patch.object(sentiment_engine, "_load_sentiment_resources", side_effect=AssertionError)
    def test_invalid_reviews_never_initialize_model(self, loader):
        for review in ("   ", "x" * (sentiment_engine.MAX_REVIEW_CHARACTERS + 1)):
            with self.assertRaises(sentiment_engine.SentimentInputError):
                sentiment_engine.predict_sentiment(review)
        loader.assert_not_called()

    def test_local_intent_routing(self):
        for question, expected in [
            ("Top sellers by revenue", "sellers"),
            ("Next 12 weeks demand", "demand"),
            ("Best delivery model", "delivery_model"),
            ("Customer sentiment", "sentiment"),
            ("What is the weather?", None),
        ]:
            with self.subTest(question=question):
                self.assertEqual(classify_question(question), expected)


class LocalSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dashboard_data.__wrapped__()

    def test_orders(self):
        orders = self.data["orders"]
        self.assertEqual(len(orders), 99441)
        self.assertEqual(orders.order_id.nunique(), 99441)
        self.assertEqual(orders.customer_unique_id.nunique(), 96096)

    def test_product_revenue(self):
        products = self.data["product_sales"]
        self.assertEqual(len(products), 112650)
        self.assertAlmostEqual(monthly_revenue(products).revenue.sum(), 13591643.70, places=2)

    def test_sentiment_distribution(self):
        counts = self.data["customer_sentiment"].sentiment.str.lower().value_counts()
        self.assertEqual(counts.to_dict(), {"positive": 21493, "negative": 9869, "neutral": 9588})

    def test_forecast_horizon(self):
        validate_forecast_data(self.data)
        forecast = selected_forecast(self.data, 12)
        self.assertEqual(forecast.week_start.tolist(), pd.date_range("2018-08-27", periods=12, freq="7D").tolist())
        pd.testing.assert_frame_equal(selected_forecast(self.data, 4), forecast.head(4))

    def test_arima_test_metrics(self):
        results = actual_vs_predicted(self.data)
        self.assertEqual(len(results), 13)
        errors = (results.Actual - results.Predicted).abs()
        metrics = self.data["demand_forecast_metrics"].set_index("Dataset").loc["Test"]
        for name, calculated, baseline in [
            ("MAE", errors.mean(), 285.09617667),
            ("RMSE", (errors.pow(2).mean()) ** 0.5, 355.10551380),
            ("MAPE", (errors / results.Actual).mean() * 100, 18.16498568),
        ]:
            with self.subTest(metric=name):
                self.assertAlmostEqual(calculated, baseline, places=6)
                self.assertAlmostEqual(calculated, metrics[name], places=6)


class ArtifactIntegrity(unittest.TestCase):
    def test_local_files(self):
        manifest = Path(__file__).with_name("artifacts.sha256").read_text(encoding="ascii")
        self.assertEqual(len(manifest.splitlines()), 32)
        for line in manifest.splitlines():
            expected, relative = line.split("  ")
            with self.subTest(path=relative), (ROOT / relative).open("rb") as source:
                self.assertEqual(hashlib.file_digest(source, "sha256").hexdigest(), expected)
