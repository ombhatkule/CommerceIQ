"""Run separately with python tests/ui_checks.py. Uses only local artifacts."""
from contextlib import chdir
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class DashboardChecks(unittest.TestCase):
    def page(self, name):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        app.session_state["workspace_page"] = name
        return app.run()

    def healthy(self, app):
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertFalse(app.error, [e.value for e in app.error])

    def test_navigation(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
        self.assertEqual(len(NAVIGATION), 8)
        for i, page in enumerate(NAVIGATION):
            with self.subTest(page=page):
                if i:
                    app.radio(key="workspace_page").set_value(page).run()
                self.healthy(app)
                self.assertTrue(any(page in unescape(m.value) for m in app.markdown))

    def test_secondary_tabs(self):
        # Select each alternate default in a fresh session. AppTest has no tab click API.
        original = st.tabs
        def select(labels, **kwargs):
            if kwargs.get("key"):
                kwargs["default"] = labels[index]
            return original(labels, **kwargs)

        with patch.object(st, "tabs", select):
            for page, count in zip(list(NAVIGATION)[1:7], (5, 7, 4, 3, 4, 6), strict=True):
                for index in range(1, count):
                    with self.subTest(page=page, tab=index):
                        app = self.page(page)
                        self.healthy(app)
                        self.assertGreater(len(app.tabs[index]), 0)

    def test_chat_history_and_isolation(self):
        page = "AI Business Insights"
        app = self.page(page)
        app.chat_input[0].set_value("What is our total revenue?").run()
        self.healthy(app)
        self.assertEqual(len(app.chat_message), 2)
        self.assertIsNotNone(app.session_state["ai_chat_history"][-1]["answer"])
        other = self.page(page)
        self.healthy(other)
        self.assertFalse(other.chat_message)
        app.button(key="ai-clear-chat").click().run()
        self.healthy(app)
        self.assertFalse(app.chat_message)

    def test_nlp_failure_and_recovery(self):
        app = self.page("Customer Sentiment Analysis")
        app.text_area(key="sentiment_nlp_text").set_value("Entrega rápida")
        with patch.object(sentiment, "predict_sentiment", side_effect=SentimentModelError("Offline")):
            app.button(key="sentiment_nlp_predict").click().run()
        self.assertFalse(app.exception)
        self.assertEqual([e.value for e in app.error], ["Offline"])
        self.assertTrue(app.get("plotly_chart"))
        result = SentimentResult("positive", {"positive": .8, "neutral": .1, "negative": .1}, 4, False)
        with patch.object(sentiment, "predict_sentiment", return_value=result):
            app.button(key="sentiment_nlp_predict").click().run()
        self.healthy(app)
        self.assertEqual(app.session_state["sentiment_nlp_result"], result)

    def test_delivery_form(self):
        app = self.page("Delivery Risk Prediction")
        def submit():
            next(button for button in app.button if button.label == "Score order").click().run()
        submit()
        self.assertTrue(any("Complete every" in e.value for e in app.error))
        for field in app.number_input:
            field.set_value(1)
        app.text_input(key="delivery_single_customer_state").set_value("SP")
        submit()
        self.healthy(app)
        self.assertTrue(any(m.label == "Model risk score" for m in app.metric))

    def test_missing_orders_isolated(self):
        with patch.dict(DATA_FILES, orders=Path("missing-fixture.csv")):
            app = self.page("Executive Overview")
            self.assertFalse(app.exception)
            self.assertTrue(app.error)
            app.radio(key="workspace_page").set_value("Demand Forecasting").run()
            self.healthy(app)
            self.assertTrue(app.get("plotly_chart"))


if __name__ == "__main__":
    from html import unescape
    with TemporaryDirectory() as temp, chdir(temp):
        config = Path(".streamlit")
        config.mkdir()
        theme = (ROOT / config / "config.toml").read_text(encoding="utf-8")
        (config / "config.toml").write_text(
            theme + "\n[secrets]\nfiles = []\n[browser]\ngatherUsageStats = false\n", encoding="utf-8"
        )
        import streamlit as st
        from streamlit.testing.v1 import AppTest
        from src.workspace import NAVIGATION
        from src.data_loader import DATA_FILES
        from src import ai_business_insights as assistant, customer_sentiment as sentiment
        from src.sentiment_engine import SentimentModelError, SentimentResult

        with patch.object(assistant, "groq_configuration", return_value=("", "")), \
                patch.object(assistant, "generate_qualitative_context", return_value=(None, "Offline")), \
                patch("requests.sessions.Session.request", side_effect=AssertionError("Unexpected network request")):
            unittest.main(verbosity=2)
