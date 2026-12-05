"""Alert decisions and persistent watcher behavior on synthetic evidence."""

import copy
import fcntl
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from src.monitoring.alerts import evaluate_alerts, load_policy
from src.monitoring.report import NUMERIC, CATEGORICAL
from src.monitoring.watch import Monitor
import test_replay_analysis as fixtures

POLICY_PATH = Path("config/monitoring_policy.json")


def example_inputs():
    rows = [{"feature": name, "distance": 0., "method": "synthetic distance"} for name in NUMERIC + CATEGORICAL]
    return {"comparisons": {name: copy.deepcopy(rows) for name in ["train_vs_clean", "train_vs_changed", "clean_vs_changed"]}}


def example_outcomes():
    return {"scores": {"normalized_wasserstein_distance": 0., "wasserstein_distance": 0.},
            "ranking": {"delta": 0.}, "latency": {
                "clean": {"service_ms": {"p95": 100.}}, "changed": {"service_ms": {"p95": 100.}}}}


class AlertTests(unittest.TestCase):
    def test_clean_checks_are_ok(self):
        result = evaluate_alerts(example_inputs(), example_outcomes(), load_policy(POLICY_PATH))
        self.assertEqual(result["status"], "OK")
        self.assertEqual(result["alerts"], [])
        self.assertEqual(len(result["checks"]), 33)

    def test_single_feature_can_alert_below_global_drift_share(self):
        inputs = example_inputs()
        inputs["comparisons"]["train_vs_changed"][0]["distance"] = .1
        result = evaluate_alerts(inputs, example_outcomes(), load_policy(POLICY_PATH))
        self.assertEqual(result["status"], "WARNING")
        self.assertEqual(len(result["alerts"]), 1)
        self.assertEqual(result["alerts"][0]["scope"], "train_vs_changed:query_length")

    def test_ranking_score_and_latency_rules(self):
        outcomes = example_outcomes()
        outcomes["ranking"]["delta"] = -.02
        outcomes["scores"]["normalized_wasserstein_distance"] = .1
        outcomes["latency"]["changed"]["service_ms"]["p95"] = 200.
        result = evaluate_alerts(example_inputs(), outcomes, load_policy(POLICY_PATH))
        self.assertEqual({a["rule"] for a in result["alerts"]},
                         {"ranking_degradation", "score_distribution", "service_latency"})
        outcomes["latency"]["changed"]["service_ms"]["p95"] = 150.
        result = evaluate_alerts(example_inputs(), outcomes, load_policy(POLICY_PATH))
        self.assertNotIn("service_latency", {a["rule"] for a in result["alerts"]})

    def test_constant_scores_do_not_silently_pass_changed_distribution(self):
        outcomes = example_outcomes()
        outcomes["scores"] = {"normalized_wasserstein_distance": None, "wasserstein_distance": .2}
        result = evaluate_alerts(example_inputs(), outcomes, load_policy(POLICY_PATH))
        self.assertEqual(result["alerts"][0]["rule"], "score_baseline_constant")

    def test_incomplete_input_metrics_and_invalid_policy_are_rejected(self):
        inputs = example_inputs()
        inputs["comparisons"]["train_vs_clean"].pop()
        with self.assertRaises(ValueError):
            evaluate_alerts(inputs, example_outcomes(), load_policy(POLICY_PATH))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.json"
            for invalid in [True, float("nan"), -1]:
                policy = load_policy(POLICY_PATH)
                policy["input_distance"] = invalid
                path.write_text(json.dumps(policy))
                with self.assertRaises(ValueError):
                    load_policy(path)


class WatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.ReplayAnalysisTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        fixtures.ReplayAnalysisTests.tearDownClass()

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        shutil.copytree(fixtures.ReplayAnalysisTests.fixture.name, self.root / "data")
        self.data = self.root / "data"
        self.policy = self.root / "policy.json"
        shutil.copy2(POLICY_PATH, self.policy)
        self.options = dict(clean=self.data / "clean", changed=self.data / "changed",
                            reference=self.data / "clean_input.parquet", clean_input=self.data / "clean_input.parquet",
                            changed_input=self.data / "changed_input.parquet", output=self.root / "monitor",
                            policy=self.policy, settle_seconds=0, incomplete_timeout=10)
        self.monitor = Monitor(**self.options)

    def process(self):
        with patch("src.monitoring.watch.input_statistics", return_value=example_inputs()):
            return self.monitor.tick()

    def alert(self, event):
        return json.loads(Path(event["alerts"]).read_text())

    def test_process_once_then_deduplicate_after_restart(self):
        event = self.process()
        self.assertEqual(event["state"], "PROCESSED")
        self.assertEqual(event["status"], "WARNING")
        self.assertIn("run_ids", self.alert(event))
        restarted = Monitor(**self.options)
        with patch("src.monitoring.watch.analyze", side_effect=AssertionError("must not reanalyze")):
            repeat = restarted.tick()
        self.assertEqual(repeat["state"], "SKIPPED")
        self.assertEqual(event["event_id"], repeat["event_id"])
        self.assertEqual(len(list((self.root / "monitor/events").iterdir())), 1)

    def test_missing_results_wait_then_error_and_recover_when_files_arrive(self):
        path = self.data / "changed/requests.parquet"
        content = path.read_bytes()
        path.unlink()
        now = time.time() + 1
        self.assertEqual(self.monitor.tick(now=now)["state"], "WAITING")
        event = self.monitor.tick(now=now + 11)
        self.assertEqual(self.alert(event)["alerts"][0]["rule"], "incomplete_evidence")
        self.assertEqual(self.monitor.tick(now=now + 12)["state"], "SKIPPED")
        path.write_bytes(content)
        recovered = self.process()
        self.assertEqual(recovered["state"], "PROCESSED")
        self.assertNotEqual(recovered["event_id"], event["event_id"])

    def test_failure_marker_alerts_without_waiting_for_complete_results(self):
        (self.data / "changed/requests.parquet").unlink()
        (self.data / "changed.failure.json").write_text(json.dumps({"run_id": "failed-run", "error": "HTTP 500"}))
        event = self.monitor.tick()
        self.assertEqual(event["status"], "ERROR")
        self.assertEqual(self.alert(event)["alerts"][0]["rule"], "replay_failure")

    def test_no_replay_yet_does_not_generate_timeout_alarm(self):
        shutil.rmtree(self.data / "clean")
        shutil.rmtree(self.data / "changed")
        now = time.time() + 1
        self.assertEqual(self.monitor.tick(now=now)["state"], "WAITING")
        self.assertEqual(self.monitor.tick(now=now + 1000)["state"], "WAITING")
        self.assertFalse((self.root / "monitor/events").exists())

    def test_invalid_evidence_creates_error_instead_of_success(self):
        path = self.data / "changed/summary.json"
        summary = json.loads(path.read_text())
        summary["ndcg@10"] = .99
        path.write_text(json.dumps(summary))
        event = self.monitor.tick()
        self.assertEqual(event["status"], "ERROR")
        self.assertEqual(self.alert(event)["alerts"][0]["rule"], "monitoring_failure")
        self.assertFalse((Path(event["alerts"]).parent / "analysis").exists())

    def test_settling_files_are_not_analyzed(self):
        monitor = Monitor(**{**self.options, "settle_seconds": 60})
        with patch("src.monitoring.watch.analyze", side_effect=AssertionError("must wait")):
            self.assertEqual(monitor.tick()["state"], "WAITING")
        self.assertFalse((self.root / "monitor/events").exists())

    def test_mutation_during_processing_discards_event(self):
        def modify(*args):
            path = self.data / "changed/summary.json"
            path.write_text(path.read_text() + "\n")
            return example_inputs()
        with patch("src.monitoring.watch.input_statistics", side_effect=modify):
            result = self.monitor.tick()
        self.assertEqual(result["state"], "WAITING")
        self.assertEqual(list((self.root / "monitor/events").iterdir()), [])

    def test_policy_change_triggers_new_event_and_new_decisions(self):
        first = self.process()
        policy = load_policy(self.policy)
        policy.update(version="1.0.1", ndcg_absolute_drop=1., score_normalized_distance=100.)
        self.policy.write_text(json.dumps(policy))
        second = self.process()
        self.assertEqual(second["status"], "OK")
        self.assertNotEqual(first["event_id"], second["event_id"])

    def test_second_worker_cannot_run_same_output(self):
        output = self.root / "monitor"
        output.mkdir()
        with (output / ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(self.monitor.tick()["state"], "BUSY")

    def test_one_shot_cli_waiting_exit_code_and_no_fake_analysis(self):
        command = [sys.executable, "-m", "src.monitoring.watch", "--once", "--settle-seconds", "0",
                   "--clean", str(self.data / "absent-clean"), "--changed", str(self.data / "absent-changed"),
                   "--reference", str(self.options["reference"]), "--clean-input", str(self.options["clean_input"]),
                   "--changed-input", str(self.options["changed_input"]), "--policy", str(self.policy),
                   "--output", str(self.options["output"])]
        completed = subprocess.run(command, text=True, capture_output=True)
        self.assertEqual(completed.returncode, 3, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["state"], "WAITING")
        self.assertFalse((self.root / "monitor/events").exists())

    @unittest.skipUnless(importlib.util.find_spec("evidently"), "Install requirements-person4.txt")
    def test_full_synthetic_monitor_includes_real_evidently_metrics(self):
        event = self.monitor.tick()
        self.assertEqual(event["state"], "PROCESSED")
        self.assertEqual(event["status"], "WARNING", self.alert(event))
        metrics_path = Path(event["alerts"]).parent / "input_metrics.json"
        metrics = json.loads(metrics_path.read_text())
        self.assertEqual(metrics["profiles"]["clean"]["pairs"], 10)
        self.assertEqual(len(metrics["comparisons"]["clean_vs_changed"]), 10)


if __name__ == "__main__":
    unittest.main()
