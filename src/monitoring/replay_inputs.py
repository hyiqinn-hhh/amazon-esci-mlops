"""Read and validate Person 3 replay evidence against its original input.

Counts in a summary alone cannot prove completeness: the supplied input file
is the independent candidate/label reference. No model or server is loaded.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.ranking import KEY, evaluate_predictions
from src.monitoring.dataset import sha256
from src.serving.replay import MODEL_FIELDS, RAW_COLUMNS, check_changed, read_input

QUERY_KEY = ["product_locale", "query_id"]
FILES = ("predictions.parquet", "requests.parquet", "per_query.parquet", "summary.json")
PREDICTION_COLUMNS = [*RAW_COLUMNS, "score", "rank", "request_id", "run_id", "variant", "model_version"]
REQUEST_COLUMNS = ["run_id", "variant", "request_id", "batch", "queries", "candidates",
                   "status_code", "latency_ms", "client_latency_ms", "completed_at_utc", *MODEL_FIELDS]
PER_QUERY_COLUMNS = [*QUERY_KEY, "candidates", "dcg", "idcg", "ndcg"]


@dataclass
class ReplayRun:
    directory: Path
    summary: dict
    predictions: pd.DataFrame
    requests: pd.DataFrame
    per_query: pd.DataFrame
    truth: pd.DataFrame
    metrics: dict
    file_hashes: dict


def require_columns(frame, columns, name, nullable=()):
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name}: missing columns {missing}")
    required = [c for c in columns if c not in nullable]
    if frame.empty or frame[required].isna().any().any():
        raise ValueError(f"{name}: empty table or null required values")


def numeric(frame, column, name, *, integer=False, minimum=None):
    series = frame[column]
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise ValueError(f"{name}.{column}: expected numeric values")
    values = series.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}.{column}: nonfinite values")
    if integer and not np.equal(values, np.floor(values)).all():
        raise ValueError(f"{name}.{column}: expected integers")
    if minimum is not None and (values < minimum).any():
        raise ValueError(f"{name}.{column}: values below {minimum}")


def same_table(left, right, columns, sort_by, message, *, exact=True):
    try:
        pd.testing.assert_frame_equal(
            left[columns].sort_values(sort_by).reset_index(drop=True),
            right[columns].sort_values(sort_by).reset_index(drop=True),
            check_dtype=False, check_exact=exact, atol=1e-10, rtol=0,
        )
    except AssertionError as exc:
        raise ValueError(message) from exc


def summary_number(summary, key, expected, *, tolerance=0):
    value = summary.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not np.isfinite(value) or not np.isclose(value, expected, atol=tolerance, rtol=0)):
        raise ValueError(f"summary.{key}: does not match recomputed evidence ({expected})")


def _bad_json_constant(value):
    raise ValueError(f"summary.json: invalid numeric constant {value}")


def load_replay(directory, variant, input_path):
    """Return validated evidence, rejecting partial, stale or mixed runs."""
    directory, input_path = Path(directory), Path(input_path)
    if variant not in ("clean", "changed"):
        raise ValueError("Expected variant clean or changed")
    missing = [str(directory / name) for name in FILES if not (directory / name).is_file()]
    if not input_path.is_file():
        missing.append(str(input_path))
    if missing:
        raise FileNotFoundError("Missing replay inputs: " + ", ".join(missing))
    summary = json.loads((directory / "summary.json").read_text(), parse_constant=_bad_json_constant)
    if not isinstance(summary, dict):
        raise ValueError("summary.json: expected an object")
    for key in ["run_id", "variant", *MODEL_FIELDS, "input_sha256", "candidate_labels_sha256"]:
        if not isinstance(summary.get(key), str) or not summary[key].strip():
            raise ValueError(f"summary.{key}: expected nonblank string")
    if summary["variant"] != variant:
        raise ValueError(f"Expected {variant} replay, got {summary['variant']}")
    batch_size = summary.get("batch_size")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 64:
        raise ValueError("summary.batch_size: expected integer in 1..64")
    if sha256(input_path) != summary["input_sha256"]:
        raise ValueError("Input file SHA-256 does not match replay summary")

    truth = read_input(input_path)
    # Person 3 hashes candidates in locale/query/product order, not KEY order.
    candidate_hash = hashlib.sha256(truth[[*KEY, "esci_label"]].to_csv(index=False).encode()).hexdigest()
    if candidate_hash != summary["candidate_labels_sha256"]:
        raise ValueError("Candidate/label hash does not match input")
    # Avoid loading the large cleaned/product_text columns, which are not used
    # for outcome analysis. Raw metadata is still checked against the input.
    predictions = pd.read_parquet(directory / "predictions.parquet", columns=PREDICTION_COLUMNS)
    requests = pd.read_parquet(directory / "requests.parquet", columns=REQUEST_COLUMNS)
    saved_per_query = pd.read_parquet(directory / "per_query.parquet", columns=PER_QUERY_COLUMNS)
    nullable = ["product_title", "product_description", "product_bullet_point", "product_brand", "product_color"]
    require_columns(predictions, PREDICTION_COLUMNS, "predictions", nullable=nullable)
    require_columns(requests, REQUEST_COLUMNS, "requests")
    require_columns(saved_per_query, PER_QUERY_COLUMNS, "per_query")
    if predictions.duplicated(KEY).any() or saved_per_query.duplicated(QUERY_KEY).any():
        raise ValueError("Duplicate candidate or per-query keys")
    if requests.request_id.duplicated().any() or requests.batch.duplicated().any():
        raise ValueError("Duplicate request IDs or batch numbers")
    for frame, name in [(predictions, "predictions"), (requests, "requests")]:
        if not frame.request_id.map(lambda value: isinstance(value, str) and bool(value.strip())).all():
            raise ValueError(f"{name}: invalid request_id")
        for key in ["run_id", "variant", "model_version"]:
            if not frame[key].eq(summary[key]).all():
                raise ValueError(f"{name}.{key}: inconsistent run metadata")
    for key in MODEL_FIELDS:
        if not requests[key].eq(summary[key]).all():
            raise ValueError(f"requests.{key}: inconsistent model/serving metadata")
    for column in ["batch", "queries", "candidates", "status_code"]:
        numeric(requests, column, "requests", integer=True, minimum=1)
    if not requests.status_code.eq(200).all():
        raise ValueError("Replay contains unsuccessful HTTP requests")
    if sorted(requests.batch.tolist()) != list(range(1, len(requests) + 1)):
        raise ValueError("Request batch numbers must be contiguous from 1")
    ordered = requests.sort_values("batch")
    if (ordered.queries.gt(batch_size).any()
            or not ordered.iloc[:-1].queries.eq(batch_size).all()):
        raise ValueError("Request query counts violate replay batch size")
    for column in ["latency_ms", "client_latency_ms"]:
        numeric(requests, column, "requests", minimum=0)
    pd.to_datetime(requests.completed_at_utc, utc=True, errors="raise")
    numeric(predictions, "score", "predictions")
    numeric(predictions, "rank", "predictions", integer=True, minimum=1)
    same_table(truth, predictions, list(RAW_COLUMNS), KEY,
               "Predictions do not match the full input candidates, labels or raw metadata")

    if set(predictions.request_id) != set(requests.request_id):
        raise ValueError("Prediction and request IDs do not match exactly")
    if predictions.groupby(QUERY_KEY).request_id.nunique().ne(1).any():
        raise ValueError("A query's candidates span multiple requests")
    observed = predictions.groupby("request_id").size().rename("candidates").to_frame()
    observed["queries"] = predictions.drop_duplicates(QUERY_KEY).groupby("request_id").size()
    same_table(requests, observed.reset_index(), ["request_id", "candidates", "queries"], ["request_id"],
               "Request candidate/query counts do not match predictions")
    ranked = predictions.sort_values([*QUERY_KEY, "score", "product_id"], ascending=[True, True, False, True])
    expected_rank = ranked.groupby(QUERY_KEY).cumcount() + 1
    if not ranked["rank"].eq(expected_rank).all():
        raise ValueError("Stored ranks disagree with scores and product-ID tie breaking")

    metrics, per_query = evaluate_predictions(truth, predictions, k=10)
    for column in ["candidates", "dcg", "idcg", "ndcg"]:
        numeric(saved_per_query, column, "per_query", integer=column == "candidates", minimum=0)
    same_table(per_query, saved_per_query, PER_QUERY_COLUMNS, QUERY_KEY,
               "Saved per-query metrics disagree with the shared evaluator", exact=False)
    for key, expected in metrics.items():
        summary_number(summary, key, expected, tolerance=1e-10 if key == "ndcg@10" else 0)
    summary_number(summary, "http_requests", len(requests))
    for key, column, quantile in [("service_p50_ms", "latency_ms", .5),
                                  ("service_p95_ms", "latency_ms", .95),
                                  ("client_p95_ms", "client_latency_ms", .95)]:
        summary_number(summary, key, requests[column].quantile(quantile), tolerance=.0005001)
    return ReplayRun(directory, summary, predictions, requests, per_query, truth, metrics,
                     {name: sha256(directory / name) for name in FILES})


def validate_pair(clean, changed):
    """Require the same candidates, model, serving code and batch membership."""
    if (clean.summary["variant"], changed.summary["variant"]) != ("clean", "changed"):
        raise ValueError("Expected one clean and one changed replay")
    if clean.summary["run_id"] == changed.summary["run_id"]:
        raise ValueError("Clean and changed must be distinct replay runs")
    for key in [*MODEL_FIELDS, "batch_size", "candidate_labels_sha256", "pairs", "queries"]:
        if clean.summary[key] != changed.summary[key]:
            raise ValueError(f"Runs are not comparable: {key} differs")
    changes = check_changed(clean.truth, changed.truth)
    if changed.summary.get("changed_features") != changes:
        raise ValueError("summary.changed_features disagrees with actual input changes")
    if clean.summary.get("changed_features") != {}:
        raise ValueError("Clean summary unexpectedly records changed features")
    same_table(clean.truth, changed.truth,
               [*KEY, "product_bullet_point", "product_brand", "product_color"], KEY,
               "Changed input modifies raw fields outside title/description")
    assignments = []
    for run in [clean, changed]:
        assignments.append(run.predictions[[*QUERY_KEY, "request_id"]].drop_duplicates().merge(
            run.requests[["request_id", "batch"]], on="request_id", validate="many_to_one"))
    same_table(*assignments, [*QUERY_KEY, "batch"], QUERY_KEY,
               "Clean/changed batch membership differs; request latencies are not paired")
    return changes
