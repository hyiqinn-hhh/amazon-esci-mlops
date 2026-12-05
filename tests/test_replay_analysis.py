"""Synthetic API evidence tests; no production results or model required."""

from contextlib import nullcontext, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd

from src.monitoring.analyze_replays import analyze
from src.monitoring.outcome_metrics import compare_replays, ranking_metrics, score_metrics
from src.monitoring.replay_inputs import load_replay
from src.serving.app import create_app
from src.serving.preprocess import PRODUCT_FIELDS
from src.serving.replay import run_replay

MODEL = {"model_name": "synthetic-test-model", "model_version": "1.0.0",
         "model_sha256": "fixture-model", "serving_sha256": "fixture-service"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


class ReplayAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = TemporaryDirectory()
        root = Path(cls.fixture.name)
        rows = []
        for qid, count in [(1, 2), (2, 2), (3, 6)]:
            for i in range(count):
                relevant = i == 0 and qid != 2
                rows.append({**dict.fromkeys(PRODUCT_FIELDS), "query_id": qid,
                             "product_id": f"P{qid}-{i}", "product_locale": "us", "query": "cotton",
                             "esci_label": "E" if relevant else "I",
                             "product_title": "relevant" if relevant else "other",
                             "product_description": "details"})
        clean = pd.DataFrame(rows)
        changed = clean.copy()
        changed.loc[changed.esci_label.eq("E"), ["product_title", "product_description"]] = ["wrong", ""]
        # Synthetic fixtures may depend on labels to create an exact expected
        # metric; production corruption never uses labels for selection.
        clean.to_parquet(root / "clean_input.parquet", index=False)
        changed.to_parquet(root / "changed_input.parquet", index=False)

        def predict(frame):
            return frame.product_title_clean.map({"relevant": 1., "other": .1, "wrong": 0.}).to_numpy()

        with TestClient(create_app(lambda: (predict, MODEL))) as client, redirect_stdout(io.StringIO()):
            with patch("src.serving.replay.httpx.Client", return_value=nullcontext(client)):
                for variant in ["clean", "changed"]:
                    run_replay(root / f"{variant}_input.parquet", variant, root / variant,
                               "", 2, root / "clean_input.parquet", 1)
        # Deterministic timing with different request sizes (4 and 6 candidates).
        for variant, times in [("clean", [10., 90.]), ("changed", [20., 100.])]:
            folder = root / variant
            requests = pd.read_parquet(folder / "requests.parquet")
            requests["latency_ms"] = times
            requests["client_latency_ms"] = np.asarray(times) + 2
            requests.to_parquet(folder / "requests.parquet", index=False)
            summary = json.loads((folder / "summary.json").read_text())
            summary.update(service_p50_ms=float(np.median(times)), service_p95_ms=float(np.quantile(times, .95)),
                           client_p95_ms=float(np.quantile(np.asarray(times) + 2, .95)))
            write_json(folder / "summary.json", summary)

    @classmethod
    def tearDownClass(cls):
        cls.fixture.cleanup()

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "evidence"
        shutil.copytree(self.fixture.name, self.root)

    def load(self, variant):
        return load_replay(self.root / variant, variant, self.root / f"{variant}_input.parquet")

    def change_table(self, filename, transform, variant="changed"):
        path = self.root / variant / filename
        transform(pd.read_parquet(path)).to_parquet(path, index=False)

    def change_summary(self, updates, variant="changed"):
        path = self.root / variant / "summary.json"
        value = json.loads(path.read_text())
        value.update(updates)
        write_json(path, value)

    def test_real_replay_contract_and_known_metrics(self):
        summary, tables = compare_replays(self.load("clean"), self.load("changed"))
        expected_after = (1 / np.log2(3) + 0 + 1 / np.log2(7)) / 3
        self.assertAlmostEqual(summary["ranking"]["clean"], 2 / 3)
        self.assertAlmostEqual(summary["ranking"]["changed"], expected_after)
        self.assertEqual(summary["ranking"]["degraded_queries"], 2)
        self.assertEqual(summary["ranking"]["unchanged_queries"], 1)
        self.assertEqual(summary["latency"]["clean"]["service_ms"]["p50"], 50)
        self.assertEqual(summary["latency"]["clean"]["service_ms"]["p95"], 86)
        self.assertEqual(summary["latency"]["changed_minus_clean"]["service_p50_ms"], 10)
        self.assertAlmostEqual(summary["scores"]["wasserstein_distance"], .2)
        self.assertEqual(tables["score_distribution.csv"].clean_count.sum(), 10)
        self.assertEqual(tables["score_distribution.csv"].changed_count.sum(), 10)
        self.assertEqual(len(tables["request_latency.csv"]), 2)
        self.assertEqual(set(tables["latency_by_batch_size.csv"].candidates), {4, 6})

    def test_arbitrary_table_order_is_accepted(self):
        for variant in ["clean", "changed"]:
            for name in ["predictions.parquet", "requests.parquet", "per_query.parquet"]:
                self.change_table(name, lambda frame: frame.sample(frac=1, random_state=7), variant)
        result, _ = compare_replays(self.load("clean"), self.load("changed"))
        self.assertEqual(result["validation_status"], "passed")

    def test_missing_file_and_no_partial_output(self):
        (self.root / "changed/requests.parquet").unlink()
        out = self.root / "analysis"
        with self.assertRaisesRegex(FileNotFoundError, "requests.parquet"):
            analyze(self.root / "clean", self.root / "changed", self.root / "clean_input.parquet",
                    self.root / "changed_input.parquet", out)
        self.assertFalse(out.exists())

    def test_missing_candidates_are_rejected_against_original_input(self):
        self.change_table("predictions.parquet", lambda frame: frame.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "full input"):
            self.load("changed")

    def test_duplicate_candidates_are_rejected(self):
        self.change_table("predictions.parquet", lambda frame: pd.concat([frame, frame.iloc[:1]]))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.load("changed")

    def test_prediction_and_request_links_are_checked(self):
        self.change_table("predictions.parquet", lambda frame: frame.assign(request_id="unknown"))
        with self.assertRaisesRegex(ValueError, "request IDs"):
            self.load("changed")

    def test_request_counts_are_checked(self):
        self.change_table("requests.parquet", lambda frame: frame.assign(candidates=999))
        with self.assertRaisesRegex(ValueError, "counts"):
            self.load("changed")

    def test_invalid_score_is_rejected(self):
        self.change_table("predictions.parquet", lambda frame: frame.assign(score=np.inf))
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            self.load("changed")

    def test_wrong_ranks_are_rejected(self):
        self.change_table("predictions.parquet", lambda frame: frame.assign(rank=1))
        with self.assertRaisesRegex(ValueError, "ranks"):
            self.load("changed")

    def test_saved_per_query_metrics_are_recomputed(self):
        self.change_table("per_query.parquet", lambda frame: frame.assign(ndcg=.99))
        with self.assertRaisesRegex(ValueError, "shared evaluator"):
            self.load("changed")

    def test_saved_summary_metric_is_recomputed(self):
        self.change_summary({"ndcg@10": .99})
        with self.assertRaisesRegex(ValueError, "ndcg@10"):
            self.load("changed")

    def test_negative_latency_is_rejected(self):
        self.change_table("requests.parquet", lambda frame: frame.assign(latency_ms=-1))
        with self.assertRaisesRegex(ValueError, "latency_ms"):
            self.load("changed")

    def test_mixed_request_version_is_rejected(self):
        self.change_table("requests.parquet", lambda frame: frame.assign(model_sha256="other"))
        with self.assertRaisesRegex(ValueError, "model_sha256"):
            self.load("changed")

    def test_different_models_across_runs_are_rejected(self):
        self.change_table("requests.parquet", lambda frame: frame.assign(model_sha256="other"))
        self.change_summary({"model_sha256": "other"})
        with self.assertRaisesRegex(ValueError, "model_sha256 differs"):
            compare_replays(self.load("clean"), self.load("changed"))

    def test_input_file_hash_is_checked(self):
        self.change_summary({"input_sha256": "wrong"})
        with self.assertRaisesRegex(ValueError, "Input file SHA"):
            self.load("changed")

    def test_changes_manifest_is_checked(self):
        self.change_summary({"changed_features": {}})
        with self.assertRaisesRegex(ValueError, "changed_features"):
            compare_replays(self.load("clean"), self.load("changed"))

    def test_batch_membership_must_match_even_when_each_run_is_internally_valid(self):
        # Swap complete queries 1 and 3 between batches. Both runs remain
        # complete and have the same configured batch size, but paired request
        # latency would compare different workloads without the pair check.
        path = self.root / "changed/predictions.parquet"
        predictions = pd.read_parquet(path)
        first = predictions.loc[predictions.query_id.eq(1), "request_id"].iloc[0]
        last = predictions.loc[predictions.query_id.eq(3), "request_id"].iloc[0]
        predictions.loc[predictions.query_id.eq(1), "request_id"] = last
        predictions.loc[predictions.query_id.eq(3), "request_id"] = first
        predictions.to_parquet(path, index=False)
        counts = predictions.groupby("request_id").size()
        self.change_table("requests.parquet", lambda frame: frame.assign(candidates=frame.request_id.map(counts)))
        with self.assertRaisesRegex(ValueError, "batch membership"):
            compare_replays(self.load("clean"), self.load("changed"))

    def test_failed_status_and_duplicate_requests_are_rejected(self):
        original = pd.read_parquet(self.root / "changed/requests.parquet")
        for bad in [original.assign(status_code=500), pd.concat([original, original.iloc[:1]])]:
            with self.subTest():
                bad.to_parquet(self.root / "changed/requests.parquet", index=False)
                with self.assertRaises(ValueError):
                    self.load("changed")

    def test_saved_latency_summary_is_checked(self):
        self.change_summary({"service_p95_ms": 999})
        with self.assertRaisesRegex(ValueError, "service_p95_ms"):
            self.load("changed")

    def test_constant_scores_and_zero_baseline_have_defined_outputs(self):
        before, after = self.load("clean"), self.load("changed")
        # Exercise computation edge cases in memory; no synthetic results are
        # exported outside temporary test directories.
        before.predictions["score"] = .5
        after.predictions["score"] = .5
        scores, histogram = score_metrics(before, after)
        self.assertEqual(scores["wasserstein_distance"], 0)
        self.assertIsNone(scores["normalized_wasserstein_distance"])
        self.assertEqual(histogram.clean_count.sum(), 10)
        before.metrics["ndcg@10"] = 0
        ranking, _ = ranking_metrics(before, after)
        self.assertIsNone(ranking["relative_change_percent"])
        json.dumps({"scores": scores, "ranking": ranking}, allow_nan=False)

    def test_cli_writes_only_calculations_and_refuses_overwrite(self):
        out = self.root / "analysis"
        command = [sys.executable, "-m", "src.monitoring.analyze_replays", "--clean", str(self.root / "clean"),
                   "--changed", str(self.root / "changed"), "--clean-input", str(self.root / "clean_input.parquet"),
                   "--changed-input", str(self.root / "changed_input.parquet"), "--out", str(out)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(set(p.name for p in out.iterdir()), {"analysis.json", "score_distribution.csv",
                         "per_query_changes.csv", "request_latency.csv", "latency_by_batch_size.csv"})
        saved = (out / "analysis.json").read_bytes()
        second = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(second.returncode, 2)
        self.assertIn("already exists", second.stderr)
        self.assertEqual(saved, (out / "analysis.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
