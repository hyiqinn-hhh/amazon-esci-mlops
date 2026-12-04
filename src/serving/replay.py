"""Replay complete query groups through the deployed API and evaluate them offline."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import httpx
import pandas as pd

from src.evaluation.ranking import GAINS, KEY, evaluate_predictions
from src.serving.app import MAX_BATCH_QUERIES
from src.serving.preprocess import PRODUCT_FIELDS, clean_product_text, prepare_candidates

RAW_COLUMNS = (*KEY, "query", *PRODUCT_FIELDS, "esci_label")
SORT_COLUMNS = ["product_locale", "query_id", "product_id"]
MODEL_FIELDS = ("model_name", "model_version", "model_sha256", "serving_sha256")
CHANGED_FEATURES = ("product_title", "product_description")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_input(path):
    frame = pd.read_parquet(path, columns=list(RAW_COLUMNS)).sort_values(SORT_COLUMNS, ignore_index=True)
    if frame.empty or frame[[*KEY, "query", "esci_label"]].isna().any().any():
        raise ValueError("Input requires candidate keys, query text and labels")
    if frame.duplicated(KEY).any() or not frame["esci_label"].isin(GAINS).all():
        raise ValueError("Duplicate candidate keys or unknown relevance labels")
    if not frame["product_locale"].eq("us").all() or frame["query"].str.strip().eq("").any():
        raise ValueError("Expected US candidates with nonblank search text")
    if frame.groupby(["product_locale", "query_id"])["query"].nunique().gt(1).any():
        raise ValueError("A query ID maps to more than one query text")
    return frame


def check_changed(clean, changed):
    identity = [*KEY, "esci_label", "query"]
    if not clean[identity].equals(changed[identity]):
        raise ValueError("Changed data must retain all keys, query text and labels from the original test split")
    changes = {}
    for feature in CHANGED_FEATURES:
        raw_changes = clean[feature].fillna("").ne(changed[feature].fillna(""))
        if not raw_changes.any():
            raise ValueError(f"Changed data must modify {feature}")
        affected = raw_changes[raw_changes].index
        effective = clean.loc[affected, feature].map(clean_product_text).ne(
            changed.loc[affected, feature].map(clean_product_text)
        )
        if not effective.any():
            raise ValueError(f"Changes to {feature} disappear after text cleaning")
        changes[feature] = {"raw_changes": int(raw_changes.sum()), "clean_text_changes": int(effective.sum())}
    return changes


def query_batches(frame, batch_size):
    batch = []
    for (locale, query_id), group in frame.groupby(["product_locale", "query_id"], sort=False):
        candidates = group[["product_id", *PRODUCT_FIELDS]].astype(object)
        batch.append({
            "query_id": int(query_id), "query": group["query"].iloc[0], "product_locale": locale,
            "candidates": candidates.where(candidates.notna(), None).to_dict("records"),
        })
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def collect_predictions(batch, response):
    expected_queries = {(query["query_id"], query["product_locale"]): query for query in batch}
    predictions = []
    for result in response["results"]:
        key = (result["query_id"], result["product_locale"])
        query = expected_queries.pop(key, None)
        if query is None:
            raise ValueError(f"API returned an unexpected or repeated query: {key}")
        expected = {candidate["product_id"] for candidate in query["candidates"]}
        for rank, product in enumerate(result["ranked_products"], start=1):
            product_id, score = product["product_id"], product["score"]
            if product_id not in expected or not isfinite(score) or product["rank"] != rank:
                raise ValueError(f"Invalid or repeated ranking result for query {key}, product {product_id}")
            expected.remove(product_id)
            predictions.append({
                "query_id": key[0], "product_locale": key[1], "product_id": product_id,
                "score": score, "rank": rank, "request_id": response["request_id"],
            })
        if expected:
            raise ValueError(f"API omitted {len(expected)} candidates for query {key}")
    if expected_queries:
        raise ValueError(f"API omitted {len(expected_queries)} queries")
    return predictions


def run_replay(input_path, variant, out, base_url, batch_size, reference_clean, timeout):
    if out.exists():
        raise FileExistsError(f"Use a new output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid4())
    failure_path = out.with_name(f"{out.name}.failure.json")
    requests, predictions = [], []
    current_batch = None
    try:
        frame = read_input(input_path)
        changes = check_changed(read_input(reference_clean), frame) if variant == "changed" else {}
        with httpx.Client(base_url=base_url, timeout=timeout) as client:
            health = client.get("/health")
            health.raise_for_status()
            metadata = {key: health.json()[key] for key in MODEL_FIELDS}
            for batch_number, batch in enumerate(query_batches(frame, batch_size), start=1):
                current_batch = {"batch": batch_number, "first_query_id": batch[0]["query_id"]}
                started = perf_counter()
                response = client.post("/rerank/batch", json={"queries": batch})
                client_latency = (perf_counter() - started) * 1000
                current_batch["status_code"] = response.status_code
                if response.is_error:
                    # The service's error request ID connects replay failures to its logs.
                    current_batch["response"] = response.text[:2000]
                response.raise_for_status()
                body = response.json()
                if any(body[key] != value for key, value in metadata.items()):
                    raise ValueError("Model or serving revision changed during replay")
                predictions.extend(collect_predictions(batch, body))
                requests.append({
                    "run_id": run_id, "variant": variant, "request_id": body["request_id"],
                    "batch": batch_number, "queries": len(batch),
                    "candidates": sum(len(query["candidates"]) for query in batch),
                    "status_code": response.status_code, "latency_ms": body["latency_ms"],
                    "client_latency_ms": round(client_latency, 3),
                    "completed_at_utc": datetime.now(timezone.utc).isoformat(), **metadata,
                })
                if batch_number == 1 or batch_number % 10 == 0:
                    print(f"{variant}: {batch_number} requests, {len(predictions):,}/{len(frame):,} candidates", flush=True)

        scores = pd.DataFrame(predictions)
        metrics, per_query = evaluate_predictions(frame, scores)
        request_frame = pd.DataFrame(requests)
        prepared = prepare_candidates(frame)
        evidence = pd.concat([frame, prepared], axis=1).merge(scores, on=KEY, validate="one_to_one")
        evidence = evidence.assign(run_id=run_id, variant=variant, model_version=metadata["model_version"])
        candidate_hash = hashlib.sha256(frame[[*KEY, "esci_label"]].to_csv(index=False).encode()).hexdigest()
        with input_path.open("rb") as handle:
            input_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        summary = {
            "run_id": run_id, "variant": variant, **metadata, **metrics,
            "input": str(input_path), "input_sha256": input_hash, "candidate_labels_sha256": candidate_hash,
            "batch_size": batch_size, "http_requests": len(request_frame), "changed_features": changes,
            "service_p50_ms": round(request_frame["latency_ms"].quantile(0.50), 3),
            "service_p95_ms": round(request_frame["latency_ms"].quantile(0.95), 3),
            "client_p95_ms": round(request_frame["client_latency_ms"].quantile(0.95), 3),
        }
        # Publish a directory only once all of its evidence files are complete.
        with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
            stage = Path(temp) / "result"
            stage.mkdir()
            evidence.to_parquet(stage / "predictions.parquet", index=False)
            request_frame.to_parquet(stage / "requests.parquet", index=False)
            per_query.to_parquet(stage / "per_query.parquet", index=False)
            write_json(stage / "summary.json", summary)
            stage.rename(out)
    except Exception as exc:
        write_json(failure_path, {
            "variant": variant, "run_id": run_id, "completed_requests": len(requests),
            "completed_candidates": len(predictions), "last_batch": current_batch, "error": str(exc),
        })
        raise
    failure_path.unlink(missing_ok=True)
    return summary


def compare_runs(clean, changed):
    records = [json.loads((folder / "summary.json").read_text(encoding="utf-8")) for folder in (clean, changed)]
    before, after = records
    if (before["variant"], after["variant"]) != ("clean", "changed"):
        raise ValueError("Comparison requires one clean run and one changed run")
    for key in (*MODEL_FIELDS, "batch_size", "candidate_labels_sha256", "pairs", "queries"):
        if before[key] != after[key]:
            raise ValueError(f"Runs are not comparable: {key} differs")
    measurements = {
        "NDCG@10": ("ndcg@10", ".6f"), "Queries": ("queries", ",d"), "Candidate pairs": ("pairs", ",d"),
        "Service p50 per batch (ms)": ("service_p50_ms", ".3f"),
        "Service p95 per batch (ms)": ("service_p95_ms", ".3f"),
        "Client p95 per batch (ms)": ("client_p95_ms", ".3f"),
    }
    lines = [
        "# Clean and changed API replay", "", f"Model {before['model_name']} {before['model_version']}", "",
        "| Measurement | Clean | Changed | Changed − clean |", "| --- | ---: | ---: | ---: |",
    ]
    for label, (key, fmt) in measurements.items():
        lines.append(f"| {label} | {before[key]:{fmt}} | {after[key]:{fmt}} | {after[key] - before[key]:+{fmt}} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--variant", choices=("validation", "clean", "changed"), required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--reference-clean", type=Path, default=Path("data/processed/test.parquet"))
    run.add_argument("--base-url", default="http://127.0.0.1:8000")
    run.add_argument("--batch-size", type=int, default=MAX_BATCH_QUERIES, choices=range(1, MAX_BATCH_QUERIES + 1), metavar="1..64")
    run.add_argument("--timeout", type=float, default=120, help="Per-request timeout in seconds")
    compare = commands.add_parser("compare")
    compare.add_argument("--clean", type=Path, required=True)
    compare.add_argument("--changed", type=Path, required=True)
    compare.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        summary = run_replay(args.input, args.variant, args.out, args.base_url, args.batch_size, args.reference_clean, args.timeout)
        print(json.dumps(summary, indent=2))
    else:
        report = compare_runs(args.clean, args.changed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report, encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
