"""Unit tests and an API-to-evaluator replay without a JVM dependency."""

from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from src.serving.app import create_app
from src.serving.preprocess import MODEL_COLUMNS, PRODUCT_FIELDS, prepare_candidates
from src.serving.replay import check_changed, compare_runs, run_replay

MODEL = dict(model_name="test-model", model_version="1.0.0", model_sha256="model", serving_sha256="service")
QUERY = {
    "query_id": 42, "query": "blue cotton", "product_locale": "us",
    "candidates": [{"product_id": "B", "product_title": "blue"}, {"product_id": "A", "product_title": "cotton"}],
}


class PreprocessingTests(unittest.TestCase):
    def test_notebook_cleaning_and_fallback(self):
        inputs = pd.DataFrame([{
            "query": "  Size  <  3 inches ", "product_title": "<p>Red &amp; blue</p>",
            "product_description": "<style>a{}</style>", "product_bullet_point": "<b>cotton</b>",
            "product_brand": "RED & BLUE", "product_color": None,
        }])
        prepared = prepare_candidates(inputs)
        row = prepared.iloc[0]
        self.assertEqual(len(prepared[list(MODEL_COLUMNS)].columns), 18)
        self.assertEqual(row.query_text, "Size < 3 inches")
        self.assertEqual(row.product_text, "Title: Red & blue\nDetails: cotton")
        self.assertTrue(row.product_description_clean_missing)
        self.assertEqual(row.product_description_clean_length, 0)


class ServingTests(unittest.TestCase):
    def test_model_loads_once_and_both_endpoints_agree(self):
        def predict(frame):
            self.assertEqual(tuple(frame.columns), MODEL_COLUMNS)
            return np.full(len(frame), 0.5)

        with patch("src.serving.app.load_registered_model", return_value=(predict, MODEL)) as loader:
            with TestClient(create_app(loader)) as client:
                self.assertEqual(client.get("/health").json()["model_version"], "1.0.0")
                single = client.post("/rerank", json=QUERY).json()
                batch = client.post("/rerank/batch", json={"queries": [QUERY, {**QUERY, "query_id": 8}]}).json()
                self.assertEqual(single["ranked_products"], batch["results"][0]["ranked_products"])
                self.assertEqual([row["product_id"] for row in single["ranked_products"]], ["A", "B"])
                self.assertGreaterEqual(single["latency_ms"], 0)
                self.assertTrue(single["request_id"])
            loader.assert_called_once_with()

    def test_invalid_requests_fail_validation(self):
        with TestClient(create_app(lambda: (None, MODEL))) as client:
            for payload in (
                {**QUERY, "query": " "}, {**QUERY, "candidates": []},
                {**QUERY, "candidates": [QUERY["candidates"][0]] * 2},
                {**QUERY, "esci_label": "E"},
            ):
                with self.subTest(payload=payload):
                    self.assertEqual(client.post("/rerank", json=payload).status_code, 422)

    def test_invalid_model_output_includes_request_id(self):
        with TestClient(create_app(lambda: (lambda frame: [float("nan")] * len(frame), MODEL))) as client:
            with patch("src.serving.app.LOGGER") as logger:
                response = client.post("/rerank", json=QUERY)
                self.assertEqual(response.status_code, 500)
                self.assertTrue(response.json()["detail"]["request_id"])
                logger.exception.assert_called_once()


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.clean = pd.DataFrame([
            {**dict.fromkeys(PRODUCT_FIELDS), "query": "blue cotton", "query_id": 42, "product_locale": "us",
             "product_id": "A", "product_title": "cotton", "product_description": "cotton", "esci_label": "E"},
            {**dict.fromkeys(PRODUCT_FIELDS), "query": "blue cotton", "query_id": 42, "product_locale": "us",
             "product_id": "B", "product_title": "blue", "product_description": "other", "esci_label": "I"},
        ])
        self.changed = self.clean.copy()
        self.changed.loc[0, ["product_title", "product_description"]] = ["orange", "red"]

    def test_changed_run_requires_identical_labels_and_effective_field_changes(self):
        with self.assertRaisesRegex(ValueError, "product_title"):
            check_changed(self.clean, self.clean)
        with self.assertRaisesRegex(ValueError, "product_description"):
            check_changed(self.clean, self.changed.assign(product_description=self.clean.product_description))
        with self.assertRaisesRegex(ValueError, "labels"):
            check_changed(self.clean, self.changed.assign(esci_label="I"))
        self.assertEqual(check_changed(self.clean, self.changed)["product_title"]["clean_text_changes"], 1)

    def test_replay_writes_complete_evidence_and_compares_runs(self):
        def predict(frame):
            return frame["product_title_clean"].map({"cotton": 1.0, "blue": 0.1, "orange": 0.0}).to_numpy()

        with TemporaryDirectory() as tmp, TestClient(create_app(lambda: (predict, MODEL))) as client:
            root = Path(tmp)
            original = root / "test.parquet"
            modified = root / "test_changed.parquet"
            self.clean.to_parquet(original, index=False)
            self.changed.to_parquet(modified, index=False)
            with patch("src.serving.replay.httpx.Client", return_value=nullcontext(client)):
                before = run_replay(original, "clean", root / "clean", "", 64, original, 1)
                after = run_replay(modified, "changed", root / "changed", "", 64, original, 1)
            self.assertEqual(before["ndcg@10"], 1.0)
            self.assertLess(after["ndcg@10"], before["ndcg@10"])
            self.assertEqual(pd.read_parquet(root / "clean/predictions.parquet")["product_id"].tolist(), ["A", "B"])
            self.assertEqual(len(pd.read_parquet(root / "clean/requests.parquet")), 1)
            self.assertIn("NDCG@10", compare_runs(root / "clean", root / "changed"))
            after["model_sha256"] = "other model"
            (root / "changed/summary.json").write_text(json.dumps(after), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model_sha256"):
                compare_runs(root / "clean", root / "changed")

    def test_failed_replay_publishes_diagnostic_only(self):
        with TemporaryDirectory() as tmp, TestClient(create_app(lambda: (lambda frame: [], MODEL))) as client:
            root = Path(tmp)
            original = root / "test.parquet"
            self.clean.to_parquet(original, index=False)
            with patch("src.serving.replay.httpx.Client", return_value=nullcontext(client)):
                with patch("src.serving.app.LOGGER"):
                    with self.assertRaisesRegex(Exception, "500"):
                        run_replay(original, "clean", root / "clean", "", 64, original, 1)
            self.assertFalse((root / "clean").exists())
            diagnostic = json.loads((root / "clean.failure.json").read_text(encoding="utf-8"))
            self.assertEqual(diagnostic["last_batch"]["status_code"], 500)
            self.assertIn("request_id", diagnostic["last_batch"]["response"])


if __name__ == "__main__":
    unittest.main()
