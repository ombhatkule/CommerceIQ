"""Synthetic reliability tests. No model downloads, credentials or business files."""
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import pandas as pd
import requests

from src import ai_engine as ai
from src import data_loader, demand_forecasting as demand
from src import delivery_risk_prediction as delivery
from src import sentiment_engine as nlp
from src.customer_intelligence import cohort_retention
from src.sales_analytics import validate_sales_data


class ProviderChecks(TestCase):
    def setUp(self):
        self.post = self.enterContext(patch.object(ai.requests, "post"))
        self.config = self.enterContext(patch.object(ai, "groq_configuration", return_value=("dummy", "offline")))
        self.answer = ai.AnalyticsAnswer(
            "sales", "PRIVATE_RESULT", ("PRIVATE_SOURCE",), "PRIVATE_PERIOD",
            "Sales excluding freight", "Historical data",
            chart_data=pd.DataFrame({"order_id": ["PRIVATE_ROW"]}),
            facts={"total": 12, "comment": "PRIVATE_COMMENT", "rows": [{"name": "PRIVATE_NAME", "value": 2}]},
        )

    def reply(self, text):
        self.post.return_value.json.return_value = {"choices": [{"message": {"content": text}}]}
        return ai.generate_qualitative_context(self.answer)[0]

    def test_only_aggregate_payload(self):
        self.assertEqual(self.reply("Review category trends."), "Review category trends.")
        payload = self.post.call_args.kwargs["json"]
        self.assertNotIn("PRIVATE", json.dumps(payload))
        body = json.loads(payload["messages"][1]["content"])
        self.assertEqual(body["verified_numeric_facts"], {"total": 12, "rows": [{"value": 2}]})
        self.assertEqual(self.post.call_args.kwargs["timeout"], (4, 18))

    def test_unconfigured_never_calls_provider(self):
        self.config.return_value = ("", "")
        self.assertIsNone(ai.generate_qualitative_context(self.answer)[0])
        self.post.assert_not_called()

    def test_timeout_and_http_failure(self):
        for failure in (requests.Timeout(), requests.ConnectionError(), requests.HTTPError()):
            with self.subTest(failure=type(failure)):
                self.post.side_effect = failure
                self.assertIsNone(ai.generate_qualitative_context(self.answer)[0])

    def test_malformed_provider_responses(self):
        for response in ({}, {"choices": []}, {"choices": [None]}, None):
            self.post.return_value.json.return_value = response
            self.assertIsNone(ai.generate_qualitative_context(self.answer)[0])
        for invalid in ("", "Sales rose 25%", 123, "a" * 801):
            self.assertIsNone(self.reply(invalid))

    def test_unsupported_and_oversized_queries(self):
        self.assertIsNone(ai.answer_business_question("What is the weather?", {}))
        with self.assertRaises(ValueError):
            ai.answer_business_question("x" * (ai.MAX_QUESTION_LENGTH + 1), {})
        self.post.assert_not_called()


class DataChecks(TestCase):
    def test_bad_schema_does_not_expose_local_directory(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sellers.csv"
            for content in (None, "seller_id\n1\n"):
                if content:
                    path.write_text(content)
                with self.assertRaises((FileNotFoundError, ValueError)) as caught:
                    data_loader._read_frame("sellers", data_loader.file_version(path))
                self.assertNotIn(directory, str(caught.exception))

    def test_orphan_and_duplicate_records(self):
        frames = {
            "orders": pd.DataFrame({"order_id": [1]}),
            "product_sales": pd.DataFrame({"order_id": [1], "order_item_id": [1], "seller_id": [2]}),
            "payments": pd.DataFrame({"order_id": [1], "payment_sequential": [1]}),
            "sellers": pd.DataFrame({"seller_id": [2]}),
        }
        validate_sales_data(frames)
        frames["orders"] = pd.DataFrame({"order_id": [1, 1]})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_sales_data(frames)
        frames["orders"] = pd.DataFrame({"order_id": [3]})
        with self.assertRaisesRegex(ValueError, "matching order"):
            validate_sales_data(frames)

    def test_cohort_deduplicates_and_excludes_older_customers(self):
        orders = pd.DataFrame({
            "customer_unique_id": list("aaabbc"), "order_id": [1, 1, 2, 3, 4, 5],
            "order_purchase_timestamp": pd.to_datetime(
                ["2018-01-03", "2018-01-03", "2018-02-05", "2017-12-01", "2018-02-03", "2018-01-04"]
            ),
        })
        cohorts = cohort_retention(orders, date(2018, 1, 1), date(2018, 2, 28))
        self.assertEqual(cohorts.customers.tolist(), [2, 1])
        self.assertEqual(cohorts.retention_pct.tolist(), [100, 50])

    def test_forecast_cutoff_and_missing_category_weeks(self):
        history = pd.DataFrame({"week_start": pd.date_range("2018-01-01", periods=3, freq="7D"),
                                "category_name": ["a", "b", "a"], "items_ordered": [3, 5, 200]})
        data = {"weekly_category_demand": history, "demand_forecast_test_results": history.iloc[:2]}
        filters = demand.ForecastFilters(date(2018, 1, 1), date(2018, 1, 31), "a", 4)
        _, weekly = demand.filtered_history(data, filters)
        self.assertEqual(weekly.items_ordered.tolist(), [3, 0])

    def test_nonfinite_forecasts_rejected(self):
        weeks = pd.date_range("2018-01-01", periods=2, freq="7D")
        frames = {
            "weekly_category_demand": pd.DataFrame({"week_start": weeks, "category_name": ["a", "a"]}),
            "demand_forecast": pd.DataFrame({"week_start": weeks, "predicted_items_ordered": [2, np.inf]}),
            "demand_forecast_metrics": pd.DataFrame({"Dataset": ["Test"], "Model": ["ARIMA"]}),
            "demand_forecast_test_results": pd.DataFrame({"week_start": weeks, "Actual": [2, 1], "Predicted": [1, 2]}),
        }
        with self.assertRaisesRegex(ValueError, "finite"):
            demand.validate_forecast_data(frames)


class PredictionChecks(TestCase):
    def test_delivery_business_and_model_cutoffs(self):
        frame = pd.DataFrame({
            "order_id": range(4), "order_status": ["delivered"] * 3 + ["canceled"],
            "order_purchase_timestamp": "2018-01-01", "order_estimated_delivery_date": "2018-01-02",
            "order_delivered_customer_date": ["2018-01-02", "2018-01-05", "2018-01-06", "2018-01-06"],
            "customer_state": "SP", "total_freight": 1,
        })
        result = delivery.historical_delivery_frame(frame)
        self.assertEqual(result.historically_late.tolist(), [False, True, True, False])
        self.assertEqual(result.ml_target_late.tolist(), [False, False, True, False])

    def test_batch_traceability_and_invalid_features(self):
        frame = pd.DataFrame(1, columns=delivery.FEATURE_COLUMNS, index=[0])
        frame["customer_state"] = "SP"
        frame.insert(0, "order_id", "fixture")
        self.assertNotIn("order_id", delivery.validate_feature_frame(frame))
        for field, value in [("approval_hour", 25), ("customer_state", " "), ("total_price", np.inf),
                             ("approval_month", 0), ("item_count", 1.5), ("customer_state", None)]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                delivery.validate_feature_frame(frame.assign(**{field: value}))

    def test_bad_model_scores(self):
        frame = pd.DataFrame(1, columns=delivery.FEATURE_COLUMNS, index=[0, 1])
        frame["customer_state"] = "SP"
        model = Mock(classes_=[0, 1])
        for values in ([[0, 1]], [[0, 1.2], [0, -0.2]], [[0, np.nan], [0, 1]]):
            model.predict_proba.return_value = np.asarray(values)
            with self.subTest(values=values), self.assertRaises(ValueError):
                delivery._predict(model, frame, .5)

    def test_sentiment_label_contract(self):
        labels = {0: "negative", 1: "neutral", 2: "positive"}
        self.assertEqual(nlp._validated_label_map(SimpleNamespace(id2label=labels)), labels)
        with self.assertRaises(nlp.SentimentModelError):
            nlp._validated_label_map(SimpleNamespace(id2label=labels, label2id={"neutral": 0}))

    @patch.object(nlp, "_load_sentiment_resources")
    def test_multilingual_input_truncation_and_invalid_probabilities(self, load):
        resource = MagicMock()
        load.return_value = resource
        resource.id_to_label = {0: "negative", 1: "neutral", 2: "positive"}
        resource.tokenizer.side_effect = lambda text, **options: (
            {"input_ids": MagicMock()} if options["truncation"] else {"input_ids": [1] * 257}
        )
        output = resource.torch.softmax.return_value.cpu.return_value.tolist
        output.return_value = [.1, .2, .7]
        result = nlp.predict_sentiment("Entrega rápida e ótima qualidade!")
        self.assertTrue(result.was_truncated)
        self.assertEqual(result.sentiment, "positive")
        self.assertEqual(resource.tokenizer.call_args.kwargs["max_length"], 256)
        output.return_value = [.1, .1, .1]
        with self.assertRaises(nlp.SentimentInferenceError):
            nlp.predict_sentiment("Excellent quality")


class WorkflowChecks(TestCase):
    def test_review_export_preserves_filtered_portuguese_text(self):
        from io import BytesIO
        from src.customer_sentiment import EXPLORER_COLUMNS, _filtered_explorer, review_csv_bytes

        reviews = pd.DataFrame("", index=range(2), columns=EXPLORER_COLUMNS)
        reviews["review_comment_message"] = ["Ótimo, chegou rápido!", "Atraso"]
        reviews["private_field"] = "omitted"
        subset = _filtered_explorer(reviews, "Ótimo,")
        exported = pd.read_csv(BytesIO(review_csv_bytes(subset)), encoding="utf-8-sig")
        self.assertEqual(exported.review_comment_message.tolist(), ["Ótimo, chegou rápido!"])
        self.assertEqual(exported.columns.tolist(), list(EXPLORER_COLUMNS))

    def test_history_export_includes_evidence(self):
        from src.ai_business_insights import _history_download

        answer = ai.AnalyticsAnswer("sales", "Result", ("sample.csv",), "January", "Revenue", "Historic")
        text = _history_download([
            {"role": "user", "content": "Sales?"},
            {"role": "assistant", "content": answer.response, "answer": answer, "context": "Check trends."},
        ])
        for field in ("Sales?", "Result", "sample.csv", "January", "Revenue", "Historic", "Check trends."):
            self.assertIn(field, text)

    def test_split_payments_count_distinct_orders(self):
        from src.sales_analytics import payment_performance

        payments = pd.DataFrame({
            "order_id": [1, 1, 2], "payment_sequential": [1, 2, 1],
            "payment_type": ["card", "card", "cash"], "payment_value": [12, 8, 60],
        })
        methods = payment_performance(payments).set_index("payment_type")
        self.assertEqual(methods.loc["card", "orders"], 1)
        self.assertEqual(methods.loc["card", "payments"], 2)
        self.assertEqual(methods.loc["card", "share_pct"], 25)
        self.assertEqual(methods.share_pct.sum(), 100)

    def test_growth_needs_equal_nonzero_baseline(self):
        historical = pd.DataFrame({"week_start": pd.date_range("2018-01-01", periods=3),
                                   "items_ordered": [250, 2, 2]})
        forecast = pd.DataFrame({"predicted_items_ordered": [3, 3]})
        self.assertEqual(demand.expected_growth(historical, forecast), 50)
        self.assertIsNone(demand.expected_growth(historical.head(1), forecast))
        self.assertIsNone(demand.expected_growth(historical.assign(items_ordered=0), forecast))
