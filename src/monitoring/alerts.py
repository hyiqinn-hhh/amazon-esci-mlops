"""Explicit, versioned alert decisions; no network notification side effects."""

import json
import math
from pathlib import Path

from src.monitoring.report import NUMERIC, CATEGORICAL

RULES = {"input_distance", "score_normalized_distance", "ndcg_absolute_drop",
         "service_p95_ratio", "service_p95_increase_ms"}


def load_policy(path):
    policy = json.loads(Path(path).read_text())
    if not isinstance(policy, dict) or set(policy) != RULES | {"version", "description"}:
        raise ValueError("Alert policy has missing or unknown fields")
    for key in ["version", "description"]:
        if not isinstance(policy[key], str) or not policy[key].strip():
            raise ValueError(f"Policy {key} must be a nonblank string")
    for key in RULES:
        value = policy[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Policy {key} must be finite and positive")
    if policy["service_p95_ratio"] <= 1:
        raise ValueError("service_p95_ratio must be greater than 1")
    return policy


def evaluate_alerts(input_metrics, outcomes, policy):
    """Evaluate every feature individually; distances are not p-values."""
    checks = []

    def record(rule, scope, observed, threshold, triggered, reason):
        checks.append({"rule": rule, "scope": scope, "observed": observed, "threshold": threshold,
                       "status": "WARNING" if triggered else "OK", "reason": reason})

    comparisons = input_metrics["comparisons"]
    if set(comparisons) != {"train_vs_clean", "train_vs_changed", "clean_vs_changed"}:
        raise ValueError("Input monitoring is missing a required comparison")
    for comparison, rows in comparisons.items():
        features = [row["feature"] for row in rows]
        if len(features) != len(set(features)) or set(features) != set(NUMERIC + CATEGORICAL):
            raise ValueError(f"Incomplete or duplicate monitored features in {comparison}")
        for row in rows:
            distance = float(row["distance"])
            if not math.isfinite(distance) or distance < 0:
                raise ValueError("Invalid input drift distance")
            record("input_drift", f"{comparison}:{row['feature']}", distance, policy["input_distance"],
                   distance >= policy["input_distance"],
                   f"{row['method']} distance; feature-level decision independent of dataset drift share")

    scores = outcomes["scores"]
    normalized = scores["normalized_wasserstein_distance"]
    if normalized is None:
        changed = scores["wasserstein_distance"] > 0
        record("score_baseline_constant", "clean_vs_changed", scores["wasserstein_distance"], 0,
               changed, "Clean scores are constant: normalized drift is undefined; nonzero raw change needs review")
    else:
        record("score_distribution", "clean_vs_changed", normalized, policy["score_normalized_distance"],
               normalized >= policy["score_normalized_distance"], "Wasserstein distance divided by clean score standard deviation")
    drop = -outcomes["ranking"]["delta"]
    record("ranking_degradation", "clean_vs_changed", drop, policy["ndcg_absolute_drop"],
           drop >= policy["ndcg_absolute_drop"], "Absolute decrease in query-averaged NDCG@10")
    clean_p95 = outcomes["latency"]["clean"]["service_ms"]["p95"]
    changed_p95 = outcomes["latency"]["changed"]["service_ms"]["p95"]
    increase = changed_p95 - clean_p95
    triggered = changed_p95 >= clean_p95 * policy["service_p95_ratio"] and increase >= policy["service_p95_increase_ms"]
    record("service_latency", "clean_vs_changed",
           {"clean_p95_ms": clean_p95, "changed_p95_ms": changed_p95, "increase_ms": increase},
           {"ratio": policy["service_p95_ratio"], "increase_ms": policy["service_p95_increase_ms"]},
           triggered, "Both relative and absolute request-level p95 increases must exceed thresholds; not a causal claim")
    alerts = [check for check in checks if check["status"] != "OK"]
    return {"status": "WARNING" if alerts else "OK", "policy": policy,
            "input_comparison_status": {
                comparison: "WARNING" if any(c["status"] == "WARNING" and c["scope"].startswith(comparison + ":")
                                              for c in checks) else "OK"
                for comparison in comparisons},
            "checks": checks, "alerts": alerts,
            "interpretation": "Synthetic metadata corruption monitoring; no concept-drift claim or causal latency attribution"}
