"""Compute machine-readable replay comparisons; no charts or prose reports."""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from src.evaluation.ranking import KEY
from src.monitoring.replay_inputs import QUERY_KEY, ReplayRun, validate_pair


def distribution(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("A distribution needs nonempty, finite values")
    return {"count": len(values), "mean": float(values.mean()), "std": float(values.std()),
            "min": float(values.min()), "p05": float(np.quantile(values, .05)),
            "p50": float(np.quantile(values, .5)), "p95": float(np.quantile(values, .95)),
            "max": float(values.max())}


def score_metrics(clean: ReplayRun, changed: ReplayRun):
    """Candidate-weighted descriptive distances, not probability calibration."""
    paired = clean.predictions[KEY + ["score"]].merge(
        changed.predictions[KEY + ["score"]], on=KEY, validate="one_to_one", suffixes=("_clean", "_changed"))
    before, after = paired.score_clean.to_numpy(), paired.score_changed.to_numpy()
    distance = float(wasserstein_distance(before, after))
    reference_std = float(np.std(before))
    delta = after - before
    lower, upper = float(min(before.min(), after.min())), float(max(before.max(), after.max()))
    if lower == upper:
        padding = max(abs(lower) * .01, .5)
        lower, upper = lower - padding, upper + padding
    edges = np.linspace(lower, upper, 21)
    before_counts, _ = np.histogram(before, bins=edges)
    after_counts, _ = np.histogram(after, bins=edges)
    histogram = pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:],
                              "clean_count": before_counts, "changed_count": after_counts})
    metrics = {
        "unit": "candidate pair; scores are ranking values, not calibrated probabilities",
        "clean": distribution(before), "changed": distribution(after),
        "wasserstein_distance": distance,
        "reference_standard_deviation": reference_std,
        "normalized_wasserstein_distance": distance / reference_std if reference_std > 0 else None,
        "normalization_note": "null when clean score standard deviation is zero; no automatic drift threshold",
        "paired_mean_delta": float(delta.mean()), "paired_mean_absolute_delta": float(np.abs(delta).mean()),
        "paired_max_absolute_delta": float(np.abs(delta).max()),
        "histogram_bins": 20, "histogram_intervals": "left-inclusive/right-exclusive; final bin includes upper edge",
    }
    return metrics, histogram


def ranking_metrics(clean: ReplayRun, changed: ReplayRun):
    paired = clean.per_query.merge(changed.per_query, on=QUERY_KEY, validate="one_to_one",
                                   suffixes=("_clean", "_changed"))
    paired["ndcg_delta"] = paired.ndcg_changed - paired.ndcg_clean
    before, after = clean.metrics["ndcg@10"], changed.metrics["ndcg@10"]
    tolerance = 1e-12
    metrics = {
        "metric": "query-averaged NDCG@10, recomputed with Person 1 evaluator",
        "clean": before, "changed": after, "delta": after - before,
        "relative_change_percent": 100 * (after - before) / before if before else None,
        "queries": len(paired), "improved_queries": int(paired.ndcg_delta.gt(tolerance).sum()),
        "degraded_queries": int(paired.ndcg_delta.lt(-tolerance).sum()),
        "unchanged_queries": int(paired.ndcg_delta.abs().le(tolerance).sum()),
        "equality_tolerance": tolerance,
    }
    return metrics, paired.sort_values(["ndcg_delta", *QUERY_KEY]).reset_index(drop=True)


def latency_metrics(clean: ReplayRun, changed: ReplayRun):
    """One observation per HTTP request; never weight by candidate count."""
    metrics = {"unit": "HTTP batch request; p50/p95 are not per-query latencies",
               "warmup_policy": "include all recorded requests; no automatic warmup removal",
               "causal_limit": "paired workload, but runtime/environment differences can still affect latency"}
    strata = []
    for name, run in [("clean", clean), ("changed", changed)]:
        requests = run.requests
        metrics[name] = {
            "requests": len(requests), "service_ms": distribution(requests.latency_ms),
            "client_ms": distribution(requests.client_latency_ms),
            "queries_per_request": distribution(requests.queries),
            "candidates_per_request": distribution(requests.candidates),
        }
        for (queries, candidates), group in requests.groupby(["queries", "candidates"], sort=True):
            strata.append({"variant": name, "queries": int(queries), "candidates": int(candidates),
                           "requests": len(group), "service_p50_ms": float(group.latency_ms.quantile(.5)),
                           "service_p95_ms": float(group.latency_ms.quantile(.95)),
                           "client_p50_ms": float(group.client_latency_ms.quantile(.5)),
                           "client_p95_ms": float(group.client_latency_ms.quantile(.95))})
    columns = ["batch", "request_id", "queries", "candidates", "latency_ms", "client_latency_ms"]
    paired = clean.requests[columns].merge(changed.requests[columns], on="batch", validate="one_to_one",
                                          suffixes=("_clean", "_changed")).sort_values("batch")
    for column in ["latency_ms", "client_latency_ms"]:
        paired[f"{column}_delta"] = paired[f"{column}_changed"] - paired[f"{column}_clean"]
    metrics["changed_minus_clean"] = {
        f"{kind}_{quantile}_ms": metrics["changed"][f"{kind}_ms"][quantile] - metrics["clean"][f"{kind}_ms"][quantile]
        for kind in ["service", "client"] for quantile in ["p50", "p95"]
    }
    return metrics, paired.reset_index(drop=True), pd.DataFrame(strata)


def compare_replays(clean: ReplayRun, changed: ReplayRun):
    changes = validate_pair(clean, changed)
    scores, histogram = score_metrics(clean, changed)
    ranking, per_query = ranking_metrics(clean, changed)
    latency, requests, strata = latency_metrics(clean, changed)
    summary = {
        "schema_version": "1.0.0", "validation_status": "passed",
        "scope": "analysis of supplied replay evidence; no new model inference performed",
        "runs": {name: {"directory": str(run.directory), "summary": run.summary,
                        "evidence_sha256": run.file_hashes}
                 for name, run in [("clean", clean), ("changed", changed)]},
        "changed_features": changes, "scores": scores, "ranking": ranking, "latency": latency,
    }
    tables = {"score_distribution.csv": histogram, "per_query_changes.csv": per_query,
              "request_latency.csv": requests, "latency_by_batch_size.csv": strata}
    return summary, tables
