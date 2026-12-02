"""Score candidates with NDCG@10 and compare against reference baselines.

Everything here funnels into Person 1's ``evaluate_predictions``: this module
never reimplements NDCG, tie-breaking or the ESCI gain mapping. Its job is to
turn a trained model into the exact ``(query_id, product_id, product_locale,
score)`` frame that evaluator demands, and to produce comparison points that
make the AutoML result interpretable.

Three reference points are provided, in increasing order of strength.

``random_baseline`` is the floor. Because queries keep their official
candidate lists, a random ranking still scores well above zero, so quoting an
NDCG@10 without this number makes the model look better than it is.

``bm25_baseline`` ranks by the BM25 feature alone, with no learning at all.
This is the honest "did machine learning actually help?" control: if a trained
model cannot beat a single hand-written retrieval score, the modelling effort
bought nothing.

``CrossEncoderBaseline`` is the pretrained transformer promised in the
proposal, used zero-shot. It is the strongest reference and the most expensive
one, and the accuracy/latency trade-off against the tabular model is the
substantive finding to report: a cross-encoder runs a full transformer forward
pass per candidate, while the AutoML winner scores a 32-float row.

The project metric is query-averaged NDCG@10, which is not the RMSE that the
AutoML leaderboard sorts by. ``rank_leaderboard_by_ndcg`` re-scores the top
leaderboard entries with the real metric, and that ordering is what selects
the model to register.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.evaluation.ranking import evaluate_predictions

# The identifier triple Person 1's evaluator joins on.
KEY = ["query_id", "product_id", "product_locale"]

# Zero-shot reranker trained on MS MARCO. Small enough to run on CPU over the
# whole validation split in minutes.
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def truth_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Extract the columns ``evaluate_predictions`` needs as ground truth."""
    return frame[KEY + ["esci_label"]].copy()


def predictions_frame(frame: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Attach ``scores`` to the identifier columns of ``frame``.

    Row order is assumed to match, which holds because every scorer in this
    project transforms rows positionally and never reorders them.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if scores.shape[0] != len(frame):
        raise ValueError(
            f"Got {scores.shape[0]} scores for {len(frame)} rows"
        )
    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")
    out = frame[KEY].copy()
    out["score"] = scores
    return out


def ndcg(frame: pd.DataFrame, scores: np.ndarray, k: int = 10) -> dict:
    """Query-averaged NDCG@k for ``scores`` over the candidates in ``frame``."""
    summary, _ = evaluate_predictions(
        truth_frame(frame), predictions_frame(frame, scores), k=k
    )
    return summary


@dataclass
class ScoredResult:
    """One scorer's metric plus the cost of producing it."""

    name: str
    metrics: dict
    scoring_seconds: float
    rows: int
    extra: dict = field(default_factory=dict)

    @property
    def ndcg10(self) -> float:
        return float(self.metrics.get("ndcg@10", float("nan")))

    @property
    def ms_per_1k_rows(self) -> float:
        return 1000.0 * self.scoring_seconds / max(self.rows, 1) * 1000.0

    def as_row(self) -> dict:
        row = {
            "name": self.name,
            "ndcg@10": self.ndcg10,
            "queries": self.metrics.get("queries"),
            "pairs": self.metrics.get("pairs"),
            "scoring_seconds": round(self.scoring_seconds, 2),
            "ms_per_1k_rows": round(self.ms_per_1k_rows, 1),
        }
        row.update(self.extra)
        return row


# -- baselines -------------------------------------------------------------


def random_baseline(
    frame: pd.DataFrame, *, seed: int = 42, k: int = 10
) -> ScoredResult:
    """Rank candidates uniformly at random: the floor for this metric."""
    start = time.perf_counter()
    scores = np.random.default_rng(seed).random(len(frame))
    elapsed = time.perf_counter() - start
    return ScoredResult("random", ndcg(frame, scores, k), elapsed, len(frame))


def bm25_baseline(
    frame: pd.DataFrame, features: pd.DataFrame, *, k: int = 10
) -> ScoredResult:
    """Rank by the BM25 feature alone, with no model fitted on top."""
    if "bm25" not in features.columns:
        raise ValueError("Feature table has no 'bm25' column")
    start = time.perf_counter()
    scores = features["bm25"].to_numpy(dtype=np.float64)
    elapsed = time.perf_counter() - start
    return ScoredResult("bm25_only", ndcg(frame, scores, k), elapsed, len(frame))


class CrossEncoderBaseline:
    """Zero-shot pretrained cross-encoder, the proposal's stated baseline.

    Loaded lazily so that the rest of the pipeline does not require torch.
    """

    def __init__(
        self,
        model_name: str = CROSS_ENCODER_MODEL,
        *,
        batch_size: int = 128,
        max_length: int = 256,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        self._device = device
        self._model = None
        self._tokenizer = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self._device is None:
            # Apple Silicon GPU when present, otherwise CPU. CUDA is checked
            # first so the same code runs on a lab machine.
            if torch.cuda.is_available():
                self._device = "cuda"
            elif torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )
        self._model.eval().to(self._device)

    @property
    def device(self) -> str:
        self._load()
        return str(self._device)

    def score(self, queries: list[str], documents: list[str]) -> np.ndarray:
        """Return one relevance logit per (query, document) pair."""
        import torch

        self._load()
        assert self._model is not None and self._tokenizer is not None

        out = np.empty(len(queries), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, len(queries), self.batch_size):
                stop = start + self.batch_size
                batch = self._tokenizer(
                    queries[start:stop],
                    documents[start:stop],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self._device)
                logits = self._model(**batch).logits
                out[start:stop] = logits.squeeze(-1).float().cpu().numpy()
        return out


def cross_encoder_baseline(
    frame: pd.DataFrame,
    *,
    text_field: str = "product_title_clean",
    k: int = 10,
    batch_size: int = 128,
    model_name: str = CROSS_ENCODER_MODEL,
) -> ScoredResult:
    """Score every candidate with the pretrained cross-encoder."""
    encoder = CrossEncoderBaseline(model_name, batch_size=batch_size)
    queries = frame["query_text"].fillna("").astype(str).tolist()
    documents = frame[text_field].fillna("").astype(str).tolist()

    start = time.perf_counter()
    scores = encoder.score(queries, documents)
    elapsed = time.perf_counter() - start

    return ScoredResult(
        f"cross_encoder({text_field})",
        ndcg(frame, scores, k),
        elapsed,
        len(frame),
        extra={"device": encoder.device, "model": model_name},
    )


# -- AutoML model scoring --------------------------------------------------


def evaluate_h2o_model(
    model_id: str,
    frame: pd.DataFrame,
    features: pd.DataFrame,
    *,
    k: int = 10,
    name: str | None = None,
) -> ScoredResult:
    """Score one trained H2O model and return its NDCG@k."""
    from src.training.automl import get_model, predict_scores

    model = get_model(model_id)
    start = time.perf_counter()
    scores = predict_scores(model, features)
    elapsed = time.perf_counter() - start
    return ScoredResult(
        name or model_id, ndcg(frame, scores, k), elapsed, len(frame),
        extra={"model_id": model_id},
    )


def rank_leaderboard_by_ndcg(
    leaderboard: pd.DataFrame,
    frame: pd.DataFrame,
    features: pd.DataFrame,
    *,
    top_n: int = 5,
    k: int = 10,
) -> pd.DataFrame:
    """Re-rank the top AutoML models by the project metric.

    The leaderboard is sorted by RMSE on ``gain``, a pointwise regression
    error. NDCG@10 is a ranking metric evaluated per query, so the two can
    disagree; this returns both orderings side by side.
    """
    from src.training.automl import model_family

    rows = []
    for rank, model_id in enumerate(leaderboard["model_id"].head(top_n), start=1):
        result = evaluate_h2o_model(model_id, frame, features, k=k)
        row = result.as_row()
        row["rmse_rank"] = rank
        row["family"] = model_family(model_id)
        rows.append(row)

    table = pd.DataFrame(rows).sort_values(f"ndcg@{k}", ascending=False)
    table.insert(0, "ndcg_rank", range(1, len(table) + 1))
    return table.reset_index(drop=True)


def comparison_table(results: list[ScoredResult], k: int = 10) -> pd.DataFrame:
    """Collect scorers into one table sorted by the project metric."""
    table = pd.DataFrame([r.as_row() for r in results])
    return table.sort_values(f"ndcg@{k}", ascending=False).reset_index(drop=True)
