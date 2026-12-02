"""Query-product similarity features for the ESCI relevance ranker.

The ranker is a tabular regression model: every (query, product) candidate row
becomes one feature vector, and the target is Person 1's linear ESCI ``gain``
(E=1.0, S=0.1, C=0.01, I=0.0). The model's output is used directly as the
``score`` column consumed by ``src.evaluation.evaluate_predictions``.

Two design rules drive this module.

Corpus statistics are *fitted*, not computed per split. IDF weights, the
vocabulary and the average document length all come from the training split
only. Recomputing them on validation or test would leak information across
splits, and more importantly a deployed service scoring a single request has
no corpus to compute them from. ``QueryProductFeaturizer`` is therefore a
fit/transform object that is pickled alongside the model so that Person 3's
API produces byte-identical features at serving time.

Features must genuinely depend on the product text. Person 4's drift
experiment corrupts ``product_title`` and ``product_description``; if the
model leaned on, say, title *length* alone, corrupted inputs would leave
NDCG@10 untouched and the whole demonstration would be vacuous. The lexical
overlap and weighted-similarity blocks below are the intended workhorses, and
``automl.py`` reports H2O variable importance so this can be verified rather
than assumed.

Never pass ``esci_label``, ``gain``, ``query_id``, ``product_id``, ``split`` or
``project_split`` to a model: the first two are the target and the rest are
identifiers that leak split membership. See the data contract in README.md.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

# Candidate product-text representations. Person 1's README asks us to pick
# between these two on validation NDCG@10 and then use the winner consistently
# in training and serving.
TEXT_FIELDS = ("product_title_clean", "product_text")

# Numeric columns Person 1 already derived. They are cheap, legitimate
# predictors (length and missingness genuinely correlate with listing quality)
# and they are recomputed by Person 4 after corrupting the raw fields, so they
# stay consistent in the drift experiment.
PASSTHROUGH_NUMERIC = (
    "query_length",
    "product_title_clean_length",
    "product_description_clean_length",
    "product_bullet_point_clean_length",
    "product_brand_clean_length",
    "product_color_clean_length",
    "product_text_length",
)
PASSTHROUGH_BOOL = (
    "query_missing",
    "product_title_clean_missing",
    "product_description_clean_missing",
    "product_bullet_point_clean_missing",
    "product_brand_clean_missing",
    "product_color_clean_missing",
)

# Columns that must never reach a model, as either feature or side input.
FORBIDDEN_PREDICTORS = frozenset(
    {
        "esci_label",
        "gain",
        "query_id",
        "product_id",
        "example_id",
        "split",
        "project_split",
        "small_version",
        "large_version",
    }
)

TARGET = "gain"

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization, shared by every text feature."""
    return _TOKEN_RE.findall(text.lower())


def _as_str_list(frame: pd.DataFrame, column: str) -> list[str]:
    """Return a column as plain Python strings with missing values as ''."""
    return frame[column].fillna("").astype(str).tolist()


@dataclass
class QueryProductFeaturizer:
    """Fit corpus statistics on train, then build features for any split.

    Parameters
    ----------
    text_field:
        Which product representation to compare the query against; one of
        :data:`TEXT_FIELDS`.
    max_features:
        Vocabulary cap for the word-level vectorizers. Bounds memory on the
        335k-row training split without measurably changing the features.
    char_max_features:
        Vocabulary cap for the character 3-gram vectorizer, which is far
        denser than the word one.
    k1, b:
        Standard BM25 saturation and length-normalization constants.
    """

    text_field: str = "product_title_clean"
    max_features: int = 200_000
    char_max_features: int = 50_000
    k1: float = 1.5
    b: float = 0.75

    # Fitted state.
    word_vectorizer: TfidfVectorizer | None = field(default=None, repr=False)
    char_vectorizer: TfidfVectorizer | None = field(default=None, repr=False)
    count_vectorizer: CountVectorizer | None = field(default=None, repr=False)
    bm25_idf: np.ndarray | None = field(default=None, repr=False)
    avg_doc_length: float = 0.0
    feature_names_: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.text_field not in TEXT_FIELDS:
            raise ValueError(f"text_field must be one of {TEXT_FIELDS}")

    # -- fitting -----------------------------------------------------------

    def fit(self, train: pd.DataFrame) -> "QueryProductFeaturizer":
        """Learn vocabulary, IDF weights and average document length.

        Fitted on the product side only: the document corpus is what a search
        index would have offline, whereas queries arrive at request time.
        """
        docs = _as_str_list(train, self.text_field)

        self.word_vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            max_features=self.max_features,
            min_df=2,
        ).fit(docs)

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 3),
            max_features=self.char_max_features,
            min_df=2,
        ).fit(docs)

        # BM25 needs raw term frequencies plus its own IDF variant, so it gets
        # a separate count vectorizer sharing the word vocabulary.
        self.count_vectorizer = CountVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            vocabulary=self.word_vectorizer.vocabulary_,
        )
        doc_counts = self.count_vectorizer.transform(docs)

        n_docs = doc_counts.shape[0]
        df = np.asarray((doc_counts > 0).sum(axis=0)).ravel()
        # Robertson/Sparck-Jones IDF, floored at zero so that terms appearing
        # in more than half the corpus cannot contribute negative evidence.
        self.bm25_idf = np.maximum(
            np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)), 0.0
        )
        self.avg_doc_length = float(np.asarray(doc_counts.sum(axis=1)).mean()) or 1.0

        self.feature_names_ = self._build_feature_names()
        return self

    @property
    def fitted(self) -> bool:
        return self.word_vectorizer is not None

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise RuntimeError("Call fit() on the training split first")

    # -- transformation ----------------------------------------------------

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Build the numeric feature table for ``frame``.

        Returns a DataFrame with the same row order and index as ``frame``,
        containing only model-safe predictors.
        """
        self._require_fitted()
        missing = [c for c in self._required_columns() if c not in frame.columns]
        if missing:
            raise ValueError(f"Input is missing required columns: {missing}")

        queries = _as_str_list(frame, "query_text")
        docs = _as_str_list(frame, self.text_field)

        features: dict[str, np.ndarray] = {}
        features.update(self._lexical_overlap(queries, docs))
        features.update(self._weighted_similarity(queries, docs))
        features.update(self._attribute_match(frame, queries))

        out = pd.DataFrame(features, index=frame.index)
        for column in PASSTHROUGH_NUMERIC:
            out[column] = frame[column].to_numpy(dtype=np.float64)
        for column in PASSTHROUGH_BOOL:
            out[column] = frame[column].to_numpy(dtype=bool).astype(np.float64)

        out = out[self.feature_names_]
        if not np.isfinite(out.to_numpy(dtype=np.float64)).all():
            raise ValueError("Feature matrix contains non-finite values")
        return out

    def fit_transform(self, train: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train).transform(train)

    # -- feature blocks ----------------------------------------------------

    def _lexical_overlap(
        self, queries: list[str], docs: list[str]
    ) -> dict[str, np.ndarray]:
        """Plain token-set agreement between query and product text.

        Deliberately unweighted: this block is what degrades most visibly when
        Person 4 replaces the product title with unrelated text.
        """
        n = len(queries)
        n_query_tokens = np.zeros(n)
        n_doc_tokens = np.zeros(n)
        overlap_count = np.zeros(n)
        coverage = np.zeros(n)
        jaccard = np.zeros(n)
        all_matched = np.zeros(n)
        first_token_match = np.zeros(n)
        last_token_match = np.zeros(n)

        for i, (query, doc) in enumerate(zip(queries, docs)):
            q_tokens = tokenize(query)
            d_tokens = tokenize(doc)
            q_set, d_set = set(q_tokens), set(d_tokens)
            n_query_tokens[i] = len(q_tokens)
            n_doc_tokens[i] = len(d_tokens)
            if not q_set:
                continue
            shared = q_set & d_set
            overlap_count[i] = len(shared)
            coverage[i] = len(shared) / len(q_set)
            union = len(q_set | d_set)
            jaccard[i] = len(shared) / union if union else 0.0
            all_matched[i] = float(len(shared) == len(q_set))
            # Head and tail query tokens carry most of the intent in search
            # ("running shoes" -> the head noun is usually last in English).
            first_token_match[i] = float(q_tokens[0] in d_set)
            last_token_match[i] = float(q_tokens[-1] in d_set)

        return {
            "n_query_tokens": n_query_tokens,
            "n_doc_tokens": n_doc_tokens,
            "overlap_count": overlap_count,
            "query_term_coverage": coverage,
            "jaccard": jaccard,
            "all_query_terms_matched": all_matched,
            "first_query_token_match": first_token_match,
            "last_query_token_match": last_token_match,
        }

    def _weighted_similarity(
        self, queries: list[str], docs: list[str]
    ) -> dict[str, np.ndarray]:
        """IDF-aware similarity: TF-IDF cosines and BM25."""
        assert self.word_vectorizer is not None
        assert self.char_vectorizer is not None
        assert self.count_vectorizer is not None
        assert self.bm25_idf is not None

        # TfidfVectorizer L2-normalizes its output, so a row-wise dot product
        # is already the cosine similarity.
        q_word = self.word_vectorizer.transform(queries)
        d_word = self.word_vectorizer.transform(docs)
        tfidf_cosine = np.asarray(q_word.multiply(d_word).sum(axis=1)).ravel()

        q_char = self.char_vectorizer.transform(queries)
        d_char = self.char_vectorizer.transform(docs)
        char_cosine = np.asarray(q_char.multiply(d_char).sum(axis=1)).ravel()

        doc_counts = self.count_vectorizer.transform(docs)
        query_hits = self.count_vectorizer.transform(queries)
        query_hits.data = np.ones_like(query_hits.data)  # presence, not count

        doc_lengths = np.asarray(doc_counts.sum(axis=1)).ravel()
        # BM25 term weight: idf * tf*(k1+1) / (tf + k1*(1 - b + b*dl/avgdl)).
        # Computed on the sparse .data array so only stored terms are touched.
        rows = np.repeat(
            np.arange(doc_counts.shape[0]), np.diff(doc_counts.indptr)
        )
        norm = self.k1 * (
            1.0 - self.b + self.b * doc_lengths[rows] / self.avg_doc_length
        )
        weights = sp.csr_matrix(
            (
                doc_counts.data * (self.k1 + 1.0) / (doc_counts.data + norm),
                doc_counts.indices,
                doc_counts.indptr,
            ),
            shape=doc_counts.shape,
        )
        weights = weights.multiply(self.bm25_idf[np.newaxis, :]).tocsr()
        bm25 = np.asarray(weights.multiply(query_hits).sum(axis=1)).ravel()

        # IDF-weighted recall: what fraction of the query's *informative* mass
        # the document covers. Rare query terms dominate, unlike plain coverage.
        query_idf_total = np.asarray(
            query_hits.multiply(self.bm25_idf[np.newaxis, :]).sum(axis=1)
        ).ravel()
        matched = query_hits.multiply(doc_counts > 0)
        matched_idf = np.asarray(
            matched.multiply(self.bm25_idf[np.newaxis, :]).sum(axis=1)
        ).ravel()
        with np.errstate(divide="ignore", invalid="ignore"):
            idf_coverage = np.where(
                query_idf_total > 0, matched_idf / query_idf_total, 0.0
            )

        return {
            "tfidf_cosine": tfidf_cosine,
            "char3_cosine": char_cosine,
            "bm25": bm25,
            "bm25_per_query_token": np.where(
                query_hits.getnnz(axis=1) > 0,
                bm25 / np.maximum(query_hits.getnnz(axis=1), 1),
                0.0,
            ),
            "idf_weighted_coverage": idf_coverage,
            "doc_length_tokens": doc_lengths,
        }

    def _attribute_match(
        self, frame: pd.DataFrame, queries: list[str]
    ) -> dict[str, np.ndarray]:
        """Whether the query names the product's brand or colour.

        Shoppers frequently search by brand ("sony headphones") or colour
        ("black running shoes"), and a mismatch there is a strong Substitute
        signal rather than an Exact one.
        """
        brands = _as_str_list(frame, "product_brand_clean")
        colors = _as_str_list(frame, "product_color_clean")

        n = len(queries)
        brand_match = np.zeros(n)
        color_match = np.zeros(n)
        brand_token_overlap = np.zeros(n)

        for i, (query, brand, color) in enumerate(zip(queries, brands, colors)):
            q_set = set(tokenize(query))
            if not q_set:
                continue
            b_tokens = set(tokenize(brand))
            c_tokens = set(tokenize(color))
            if b_tokens:
                shared = b_tokens & q_set
                brand_token_overlap[i] = len(shared) / len(b_tokens)
                brand_match[i] = float(bool(shared))
            if c_tokens:
                color_match[i] = float(bool(c_tokens & q_set))

        return {
            "brand_in_query": brand_match,
            "brand_token_overlap": brand_token_overlap,
            "color_in_query": color_match,
            "has_brand": np.array(
                [float(bool(b.strip())) for b in brands]
            ),
            "has_color": np.array(
                [float(bool(c.strip())) for c in colors]
            ),
        }

    # -- bookkeeping -------------------------------------------------------

    def _required_columns(self) -> list[str]:
        return [
            "query_text",
            self.text_field,
            "product_brand_clean",
            "product_color_clean",
            *PASSTHROUGH_NUMERIC,
            *PASSTHROUGH_BOOL,
        ]

    def _build_feature_names(self) -> list[str]:
        return [
            # lexical overlap
            "n_query_tokens",
            "n_doc_tokens",
            "overlap_count",
            "query_term_coverage",
            "jaccard",
            "all_query_terms_matched",
            "first_query_token_match",
            "last_query_token_match",
            # weighted similarity
            "tfidf_cosine",
            "char3_cosine",
            "bm25",
            "bm25_per_query_token",
            "idf_weighted_coverage",
            "doc_length_tokens",
            # attribute match
            "brand_in_query",
            "brand_token_overlap",
            "color_in_query",
            "has_brand",
            "has_color",
            # Person 1 passthrough
            *PASSTHROUGH_NUMERIC,
            *PASSTHROUGH_BOOL,
        ]


def check_no_leakage(features: pd.DataFrame) -> None:
    """Fail loudly if a forbidden column ever reaches the feature table."""
    leaked = sorted(FORBIDDEN_PREDICTORS & set(features.columns))
    if leaked:
        raise ValueError(f"Forbidden predictors present in features: {leaked}")
