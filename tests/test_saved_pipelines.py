"""Integration test for the trusted local validation cohort and saved pipelines."""
import hashlib
from pathlib import Path
import unittest

import joblib
import numpy as np

from src.delivery_risk_prediction import MODEL_FILES, _predict, load_delivery_model


class SavedPipelineChecks(unittest.TestCase):
    def test_chunked_validation_predictions(self):
        root = Path(__file__).resolve().parents[1]
        manifest = Path(__file__).with_name("artifacts.sha256").read_text(encoding="ascii")
        expected = {path: digest for digest, path in (line.split("  ") for line in manifest.splitlines())}
        validation = "data/processed/X_validation.joblib"
        for path in [validation, *("models/" + name for name in MODEL_FILES.values())]:
            with (root / path).open("rb") as stream:
                self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(), expected[path], path)
        features = joblib.load(root / validation).dropna().iloc[:8200]
        self.assertEqual(len(features), 8200)
        for name in MODEL_FILES:
            with self.subTest(model=name):
                model = load_delivery_model(name)
                expected_scores = model.predict_proba(features)[:, list(model.classes_).index(1)]
                scores, decisions = _predict(model, features, 0.5)
                np.testing.assert_allclose(scores, expected_scores, atol=1e-12)
                np.testing.assert_array_equal(decisions, expected_scores >= 0.5)
