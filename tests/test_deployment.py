"""Source-only deployment checks. No external services or model files required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import deploy
from src.data_loader import DATA_FILES
from src.customer_sentiment import REVIEW_FILES
from src.delivery_risk_prediction import MODEL_FILES
from src.model_performance import MODEL_INVENTORY


class DeploymentChecks(TestCase):
    def test_runtime_inventory(self):
        selected = set(deploy.runtime_files())
        required = set(DATA_FILES.values()) | set(map(Path, REVIEW_FILES))
        required.update(Path("models") / name for name in MODEL_FILES.values())
        required.update(Path("data/processed") / name for name in (
            "X_test.joblib", "y_test.joblib", "test_order_ids.joblib",
            "X_validation.joblib", "y_validation.joblib",
        ))
        for entry in MODEL_INVENTORY:
            required.update(Path(f) for f in entry["artifacts"] if not f.startswith("reports/"))
        self.assertEqual(selected, required)

    def test_integrity_before_startup(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(ValueError, "Missing runtime file"):
                deploy.check(root)
            first = root / next(iter(deploy.runtime_files()))
            first.parent.mkdir(parents=True)
            first.write_bytes(b"damaged")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                deploy.check(root)
            with self.assertRaisesRegex(ValueError, "already exists"):
                deploy.prepare(root, root)

    def test_port_validation(self):
        for value in ("0", "65536", "invalid"):
            with self.subTest(value=value), patch.object(deploy.os, "getenv", return_value=value):
                with self.assertRaises(ValueError):
                    deploy.port()

    def test_image_allowlist(self):
        patterns = (deploy.ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertEqual(next(p for p in patterns if p and not p.startswith("#")), "**")
        included = {p[1:] for p in patterns if p.startswith("!") and not p.endswith("/")}
        for path in included:
            self.assertTrue((deploy.ROOT / path).is_file(), path)
            self.assertNotIn(Path(path).parts[0], {"data", "hub", "models", ".git", ".cache"})
        self.assertEqual({p for p in included if p.startswith(".streamlit/")}, {".streamlit/config.toml"})
        self.assertIn("src/workspace.css", included)
        self.assertIn("reports/delivery_delay_model_evaluation.md", included)
