"""Shared query-level ranking evaluation for clean and changed API predictions."""
import numpy as np
import pandas as pd

GAINS = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
KEY = ["query_id", "product_id", "product_locale"]

def evaluate_predictions(truth, predictions, k=10):
    """Return (summary, per-query table). Scores are higher-is-better.

    Predictions must contain exactly one finite score for every truth candidate.
    Ties break by product_id ascending, independently of labels and row order.
    Linear ESCI gains; zero-IDCG queries score 0 and remain in the macro average.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    for frame, cols in [(truth, KEY + ["esci_label"]), (predictions, KEY + ["score"])]:
        if not set(cols).issubset(frame.columns):
            raise ValueError(f"Required columns: {cols}")
        if frame[cols].isna().any().any() or frame.duplicated(KEY).any():
            raise ValueError("Missing values or duplicate candidate keys")
    if truth.empty or not truth.esci_label.isin(GAINS).all():
        raise ValueError("Empty truth or unknown ESCI labels")
    p = predictions[KEY + ["score"]].copy()
    try:
        p["score"] = pd.to_numeric(p.score, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError("Scores must be numeric") from exc
    if not np.isfinite(p.score.to_numpy(dtype=float)).all():
        raise ValueError("Scores must be finite")
    joined = truth[KEY + ["esci_label"]].merge(p, on=KEY, how="outer", indicator=True, validate="one_to_one")
    if not joined._merge.eq("both").all():
        raise ValueError("Prediction keys must match the complete truth candidate set")
    joined["gain"] = joined.esci_label.map(GAINS)
    rows = []
    for (locale, qid), group in joined.groupby(["product_locale", "query_id"], sort=True):
        discount = 1 / np.log2(np.arange(min(k, len(group))) + 2)
        ranked = group.sort_values(["score", "product_id"], ascending=[False, True])
        dcg = float(np.dot(ranked.gain.to_numpy()[:k], discount))
        idcg = float(np.dot(np.sort(group.gain.to_numpy())[::-1][:k], discount))
        rows.append({"product_locale": locale, "query_id": qid, "candidates": len(group),
                     "dcg": dcg, "idcg": idcg, "ndcg": dcg / idcg if idcg else 0.0})
    per_query = pd.DataFrame(rows)
    return {f"ndcg@{k}": float(per_query.ndcg.mean()), "queries": len(per_query),
            "pairs": len(joined), "zero_idcg_queries": int(per_query.idcg.eq(0).sum())}, per_query
