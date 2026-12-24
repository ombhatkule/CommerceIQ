"""Offline checks for lazy loading, cache versions and optimized calculations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from src import data_loader as loader
from src.customer_intelligence import segment_lifetime_spending
from src.delivery_risk_prediction import FEATURE_COLUMNS, _predict
from src import ai_business_insights as assistant


class PerformanceContracts(unittest.TestCase):
    def test_only_requested_table_is_read(self):
        with patch.object(loader, "_read_frame", return_value=pd.DataFrame()) as read:
            data = loader.DashboardData()
            read.assert_not_called()
            self.assertIs(data["orders"], data.get("orders"))
            read.assert_called_once()
            self.assertEqual(read.call_args.args[0], "orders")

    def test_frame_isolation_and_refresh(self):
        with TemporaryDirectory() as directory, patch.object(loader, "project_root", return_value=Path(directory)):
            path = Path(directory) / loader.DATA_FILES["sellers"]
            path.parent.mkdir(parents=True)
            path.write_text("seller_id,seller_city,seller_state\n1,ABC,SP\n")
            first = loader.DashboardData()["sellers"]
            first.loc[0, "seller_city"] = "edited"
            self.assertEqual(first.seller_city[0], "edited")
            self.assertEqual(loader.DashboardData()["sellers"].seller_city[0], "ABC")
            path.write_text("seller_id,seller_city,seller_state\n1,Updated,SP\n")
            self.assertEqual(loader.DashboardData()["sellers"].seller_city[0], "Updated")
            with self.assertRaises(FileNotFoundError):
                loader.DashboardData()["orders"]

    def test_assistant_refreshes_when_inputs_change(self):
        with patch.object(assistant, "st") as ui, patch.object(assistant, "file_version") as version, \
                patch.object(assistant, "build_analytics_snapshot", side_effect=[{"v": 1}, {"v": 2}]) as build:
            ui.session_state = {}
            version.return_value = ("input", 1, 1)
            self.assertEqual(assistant._get_snapshot({}), {"v": 1})
            self.assertEqual(assistant._get_snapshot({}), {"v": 1})
            version.return_value = ("input", 2, 1)
            self.assertEqual(assistant._get_snapshot({}), {"v": 2})
            self.assertEqual(build.call_count, 2)

    def test_spending_keeps_missing_values_and_boundaries(self):
        orders = pd.DataFrame({
            "customer_unique_id": ["a", "b", "c", "b", "d", "e", "e"],
            "payment_value": [None, 100, 319.57, 8, 320, None, None],
        })
        result = segment_lifetime_spending(orders)
        self.assertEqual(result.Spending_Segment.tolist(),
                         ["Unavailable", "Low Value", "Medium Value", "High Value", "Unavailable"])
        self.assertEqual(result.lifetime_payment_spending.isna().sum(), 2)

    def test_scoring_chunks_preserve_order_and_threshold(self):
        model = Mock(classes_=[1, 0])
        model.predict_proba.side_effect = lambda batch: np.column_stack((batch.total_price, 1 - batch.total_price))
        frame = pd.DataFrame(1, index=range(8201), columns=FEATURE_COLUMNS)
        frame["customer_state"] = "SP"
        frame["total_price"] = np.linspace(0, 1, 8201)
        scores, flags = _predict(model, frame, 0.5)
        np.testing.assert_array_equal(scores, frame.total_price)
        np.testing.assert_array_equal(flags, frame.total_price >= 0.5)
        self.assertEqual([len(call.args[0]) for call in model.predict_proba.call_args_list],
                         [4096, 4096, 9])
