"""Poll local replay evidence and publish deduplicated monitoring events.

Run continuously while the process is alive, or use --once from a scheduler
or after replay completion. No background service is installed by this command.
Exit codes in --once mode: 0 OK, 1 warning, 2 error, 3 waiting, 4 busy.
Skipped events retain their original OK/warning/error exit code.
"""

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from src.monitoring.alerts import evaluate_alerts, load_policy
from src.monitoring.analyze_replays import analyze
from src.monitoring.dataset import sha256
from src.monitoring.replay_inputs import FILES
from src.monitoring.report import compare_features, profile, read_features


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    """Called under the monitor lock, so the temporary name is single-writer."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def inventory(paths):
    result = {}
    for name, path in paths.items():
        try:
            s = path.stat()
            result[name] = {"path": str(path.resolve()), "size": s.st_size, "mtime_ns": s.st_mtime_ns,
                            "ctime_ns": s.st_ctime_ns, "inode": s.st_ino}
        except FileNotFoundError:
            result[name] = None
    return result


def input_statistics(reference, clean, changed, threshold):
    frames = {name: read_features(path) for name, path in [("train", reference), ("clean", clean), ("changed", changed)]}
    comparisons = {}
    for left, right in [("train", "clean"), ("train", "changed"), ("clean", "changed")]:
        _, _, rows = compare_features(frames[left], frames[right], threshold=threshold)
        comparisons[f"{left}_vs_{right}"] = rows
    return {"profiles": {name: profile(frame) for name, frame in frames.items()}, "comparisons": comparisons}


class Monitor:
    def __init__(self, *, clean, changed, reference, clean_input, changed_input, output,
                 policy, settle_seconds=2, incomplete_timeout=600):
        if not all(math.isfinite(x) for x in [settle_seconds, incomplete_timeout]) or settle_seconds < 0 or incomplete_timeout <= 0:
            raise ValueError("settle_seconds must be nonnegative and incomplete_timeout positive")
        self.clean, self.changed = Path(clean), Path(changed)
        self.reference, self.clean_input, self.changed_input = map(Path, [reference, clean_input, changed_input])
        self.output, self.policy_path = Path(output), Path(policy)
        self.settle_seconds, self.incomplete_timeout = settle_seconds, incomplete_timeout
        self.trigger_config = {"settle_seconds": settle_seconds, "incomplete_timeout_seconds": incomplete_timeout}
        self.paths = {f"{variant}/{name}": folder / name
                      for variant, folder in [("clean", self.clean), ("changed", self.changed)] for name in FILES}
        self.paths.update(reference=self.reference, clean_input=self.clean_input, changed_input=self.changed_input,
                          policy=self.policy_path)
        self.paths.update({f"{variant}_failure": folder.with_name(folder.name + ".failure.json")
                           for variant, folder in [("clean", self.clean), ("changed", self.changed)]})

    def tick(self, now=None):
        now = time.time() if now is None else now
        self.output.mkdir(parents=True, exist_ok=True)
        with (self.output / ".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"state": "BUSY", "status": "WAITING", "reason": "Another monitor owns the output directory"}
            try:
                result = self._tick(now)
            except Exception as exc:
                result = {"state": "FAILED", "status": "ERROR", "reason": str(exc)}
            result["checked_at_utc"] = datetime.fromtimestamp(now, timezone.utc).isoformat()
            atomic_json(self.output / "status.json", result)
            return result

    def _tick(self, now):
        state_path = self.output / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        current = inventory(self.paths)
        policy = load_policy(self.policy_path)
        # Source changes invalidate prior processing even if all evidence is unchanged.
        implementation = {str(p): sha256(p) for directory in [Path(__file__).parent,
                          Path(__file__).parents[1] / "evaluation", Path(__file__).parents[1] / "serving"]
                          for p in sorted(directory.glob("*.py"))}
        signature = digest({"inventory": current, "policy": policy, "implementation": implementation,
                            "trigger_config": self.trigger_config})
        if state.get("completed_signature") == signature:
            return {"state": "SKIPPED", "status": state["status"], "event_id": state["event_id"]}
        missing = [name for name, value in current.items() if value is None and not name.endswith("_failure")]
        failures = [name for name, value in current.items() if value is not None and name.endswith("_failure")]
        existing = [value for value in current.values() if value is not None]
        newest = max((value["mtime_ns"] / 1e9 for value in existing), default=0)
        if newest > now - self.settle_seconds:
            return {"state": "WAITING", "status": "WAITING", "reason": "Files are still settling"}
        if missing and not failures:
            if not any(value is not None and "/" in name for name, value in current.items()):
                state.pop("pending_since", None)
                atomic_json(state_path, state)
                return {"state": "WAITING", "status": "WAITING", "missing": missing,
                        "reason": "Waiting for first replay files; incomplete-set timer has not started"}
            since = state.get("pending_since", now)
            state.update(pending_since=since)
            atomic_json(state_path, state)
            if now - since < self.incomplete_timeout:
                return {"state": "WAITING", "status": "WAITING", "missing": missing}
        else:
            state.pop("pending_since", None)

        try:
            hashes = {name: sha256(self.paths[name]) if value is not None else None for name, value in current.items()}
        except OSError:
            if inventory(self.paths) != current:
                return {"state": "WAITING", "status": "WAITING", "reason": "Files changed while hashing"}
            raise
        if inventory(self.paths) != current:
            return {"state": "WAITING", "status": "WAITING", "reason": "Files changed while hashing"}
        # Use content hashes for persistent deduplication; paths distinguish different runs with identical bytes.
        event_id = digest({"files": hashes, "paths": {k: str(p.resolve()) for k, p in self.paths.items()},
                           "policy": policy, "implementation": implementation, "trigger_config": self.trigger_config})
        jobs = self.output / "events"
        jobs.mkdir(exist_ok=True)
        destination = jobs / event_id
        if destination.exists():
            alert = json.loads((destination / "alerts.json").read_text())
            return self._finish(state, signature, event_id, alert, "SKIPPED")
        with TemporaryDirectory(prefix=".monitor-", dir=self.output) as tmp:
            stage = Path(tmp) / "event"
            stage.mkdir()
            try:
                if failures:
                    diagnostics = {name: json.loads(self.paths[name].read_text()) for name in failures}
                    alert = {"status": "ERROR", "alerts": [{"rule": "replay_failure", "scope": "replay",
                             "status": "ERROR", "reason": "Person 3 published replay failure diagnostics",
                             "diagnostics": diagnostics}]}
                elif missing:
                    alert = {"status": "ERROR", "alerts": [{"rule": "incomplete_evidence", "scope": "replay",
                             "status": "ERROR", "reason": "Required files did not arrive within the configured timeout",
                             "missing": missing, "timeout_seconds": self.incomplete_timeout}]}
                else:
                    outcomes = analyze(self.clean, self.changed, self.clean_input, self.changed_input, stage / "analysis")
                    inputs = input_statistics(self.reference, self.clean_input, self.changed_input, policy["input_distance"])
                    atomic_json(stage / "input_metrics.json", inputs)
                    alert = evaluate_alerts(inputs, outcomes, policy)
                    alert["run_ids"] = {name: outcomes["runs"][name]["summary"]["run_id"] for name in ["clean", "changed"]}
                    alert["model"] = {key: outcomes["runs"]["clean"]["summary"][key]
                                      for key in ["model_name", "model_version", "model_sha256", "serving_sha256"]}
            except Exception as exc:
                alert = {"status": "ERROR", "alerts": [{"rule": "monitoring_failure", "scope": "validation_or_analysis",
                         "status": "ERROR", "reason": str(exc), "exception_type": type(exc).__name__}]}
            if inventory(self.paths) != current:
                return {"state": "WAITING", "status": "WAITING", "reason": "Inputs changed during analysis; result discarded"}
            alert.update(event_id=event_id, evaluated_at_utc=datetime.now(timezone.utc).isoformat(),
                         policy=policy, source_sha256=hashes, implementation_sha256=implementation,
                         trigger_config=self.trigger_config)
            atomic_json(stage / "alerts.json", alert)
            stage.rename(destination)
        return self._finish(state, signature, event_id, alert, "PROCESSED")

    def _finish(self, state, signature, event_id, alert, action):
        result = {"state": action, "status": alert["status"], "event_id": event_id,
                  "alerts": str(self.output / "events" / event_id / "alerts.json"),
                  "triggered_rules": sorted({item["rule"] for item in alert["alerts"]})}
        atomic_json(self.output / "latest.json", result)
        state.update(completed_signature=signature, event_id=event_id, status=alert["status"])
        atomic_json(self.output / "state.json", state)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean", type=Path, default=Path("artifacts/person3/clean"))
    parser.add_argument("--changed", type=Path, default=Path("artifacts/person3/changed"))
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--clean-input", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--changed-input", type=Path, default=Path("data/processed/test_changed.parquet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/person4/monitoring"))
    parser.add_argument("--policy", type=Path, default=Path("config/monitoring_policy.json"))
    parser.add_argument("--interval", type=float, default=30)
    parser.add_argument("--settle-seconds", type=float, default=2)
    parser.add_argument("--incomplete-timeout", type=float, default=600)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be positive")
    options = vars(args).copy()
    once, interval = options.pop("once"), options.pop("interval")
    try:
        monitor = Monitor(**options)
        while True:
            try:
                result = monitor.tick()
            except Exception as exc:
                # Configuration, filesystem or state errors are visible on
                # stdout; keep watching so an operator can repair the cause.
                result = {"state": "FAILED", "status": "ERROR", "reason": str(exc)}
            print(json.dumps(result, allow_nan=False), flush=True)
            if once:
                code = 4 if result["state"] == "BUSY" else {"OK": 0, "WARNING": 1, "ERROR": 2, "WAITING": 3}[result["status"]]
                raise SystemExit(code)
            time.sleep(interval)
    except KeyboardInterrupt:
        return
    except Exception as exc:
        print(json.dumps({"state": "FAILED", "status": "ERROR", "reason": str(exc)}), flush=True)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
