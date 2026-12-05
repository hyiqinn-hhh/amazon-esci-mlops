"""FastAPI service for single-query and batched product reranking."""

from contextlib import asynccontextmanager
import hashlib
import json
import logging
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from src.serving.preprocess import MODEL_COLUMNS, prepare_candidates

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models/esci-relevance-ranker-v1.0.0"
MAX_BATCH_QUERIES = 64
MAX_QUERY_CANDIDATES = 256
LOGGER = logging.getLogger("uvicorn.error")
Nonblank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_id: Nonblank
    product_title: str | None = None
    product_description: str | None = None
    product_bullet_point: str | None = None
    product_brand: str | None = None
    product_color: str | None = None


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_id: int = Field(ge=0)
    query: Nonblank
    product_locale: Literal["us"] = "us"
    candidates: list[Candidate] = Field(min_length=1, max_length=MAX_QUERY_CANDIDATES)

    @field_validator("candidates")
    @classmethod
    def unique_candidates(cls, candidates):
        if len({candidate.product_id for candidate in candidates}) != len(candidates):
            raise ValueError("Duplicate product_id in query")
        return candidates


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    queries: list[Query] = Field(min_length=1, max_length=MAX_BATCH_QUERIES)

    @field_validator("queries")
    @classmethod
    def unique_queries(cls, queries):
        if len({(query.query_id, query.product_locale) for query in queries}) != len(queries):
            raise ValueError("Duplicate query in batch")
        return queries


def load_registered_model():
    import mlflow.pyfunc

    provenance = json.loads((ROOT / "artifacts/person3_handoff.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    for file in sorted([MODEL_PATH / "MLmodel", MODEL_PATH / "python_model.pkl", *MODEL_PATH.glob("artifacts/*")]):
        digest.update(file.name.encode())
        with file.open("rb") as handle:
            digest.update(hashlib.file_digest(handle, "sha256").digest())
    code_digest = hashlib.sha256()
    for file in (Path(__file__), Path(__file__).with_name("preprocess.py")):
        code_digest.update(file.read_bytes())
    model = mlflow.pyfunc.load_model(str(MODEL_PATH))
    return model.predict, {
        "model_name": provenance["registered_model"],
        "model_version": provenance["semver"],
        "model_sha256": digest.hexdigest(),
        "serving_sha256": code_digest.hexdigest(),
    }


def create_app(loader=load_registered_model):
    lock = Lock()

    @asynccontextmanager
    async def lifespan(service):
        service.state.predict, service.state.model = loader()
        yield

    service = FastAPI(title="Amazon ESCI relevance ranking", lifespan=lifespan)

    @service.get("/health")
    def health():
        return {"status": "ready", **service.state.model}

    def rerank_queries(queries):
        started = perf_counter()
        request_id = str(uuid4())
        raw = pd.DataFrame.from_records([
            {"query": query.query, **candidate.model_dump()}
            for query in queries for candidate in query.candidates
        ])
        try:
            inputs = prepare_candidates(raw).loc[:, list(MODEL_COLUMNS)]
            with lock:
                scores = np.asarray(service.state.predict(inputs), dtype=float)
            if scores.shape != (len(raw),) or not np.isfinite(scores).all():
                raise ValueError("Expected one finite score per candidate")
        except Exception as exc:
            LOGGER.exception("ESCI prediction failed request_id=%s", request_id)
            raise HTTPException(500, detail={"error": "Prediction failed", "request_id": request_id}) from exc

        results = []
        offset = 0
        for query in queries:
            stop = offset + len(query.candidates)
            ordered = sorted(zip(scores[offset:stop], query.candidates), key=lambda pair: (-pair[0], pair[1].product_id))
            results.append({
                "query_id": query.query_id,
                "product_locale": query.product_locale,
                "ranked_products": [
                    {"product_id": candidate.product_id, "rank": rank, "score": float(score)}
                    for rank, (score, candidate) in enumerate(ordered, start=1)
                ],
            })
            offset = stop
        metadata = {
            "request_id": request_id,
            "latency_ms": round((perf_counter() - started) * 1000, 3),
            **service.state.model,
        }
        LOGGER.info("esci_inference %s", json.dumps({**metadata, "queries": len(queries), "candidates": len(raw)}))
        return metadata, results

    @service.post("/rerank")
    def rerank(query: Query):
        metadata, results = rerank_queries([query])
        return {**metadata, **results[0]}

    @service.post("/rerank/batch")
    def rerank_batch(batch: Batch):
        metadata, results = rerank_queries(batch.queries)
        return {**metadata, "results": results}

    return service


app = create_app()
