# Handoff: trained model → deployment

**From** Person 2 (@CiiiW, training pipeline and AutoML)
**To** Person 3 (Docker/FastAPI deployment and inference validation)

You need three things from this document: how to load the model, what to send
it, and the two environment constraints that will otherwise cost you an
afternoon. Everything else is background.

---

## 1. Load the model

The model is committed to this repository, so you do not need to run the
training pipeline or have access to my MLflow database:

```python
import mlflow

model = mlflow.pyfunc.load_model("models/esci-relevance-ranker-v1.0.0")
```

It is an `mlflow.pyfunc` model that bundles the fitted featurizer **and** the
H2O regressor. You do not implement feature engineering — send raw rows, get
scores back.

If you would rather pull from the registry, rerun `python -m src.training.flow`
to build your own `mlflow.db`, then load `models:/esci-relevance-ranker@v1-0-0`.
**Pin the alias, never the integer version**: MLflow's registry versions are
bare integers, and the syllabus asks for semantic versioning, so the semantic
version lives in the `v1-0-0` alias and the `semver` tag.

---

## 2. Input and output contract

### Input

A pandas DataFrame, one row per (query, candidate product). These columns are
required:

| Column | Type |
|---|---|
| `query_text` | string |
| `product_text` | string |
| `product_title_clean` | string |
| `product_brand_clean` | string |
| `product_color_clean` | string |
| `query_length` | int |
| `product_title_clean_length` | int |
| `product_description_clean_length` | int |
| `product_bullet_point_clean_length` | int |
| `product_brand_clean_length` | int |
| `product_color_clean_length` | int |
| `product_text_length` | int |
| `query_missing` | bool |
| `product_title_clean_missing` | bool |
| `product_description_clean_missing` | bool |
| `product_bullet_point_clean_missing` | bool |
| `product_brand_clean_missing` | bool |
| `product_color_clean_missing` | bool |

Every one of these is already present in `data/processed/*.parquet`. **Passing
extra columns is fine** — the model declares a signature and MLflow drops the
rest, so you can hand it a whole 46-column frame unchanged.

Missing text must be an empty string, not `None`. Person 1's prepared files
already satisfy this.

### Output

A 1-D float array, one score per input row, **in input order**. Higher means
more relevant. Scores are a regression onto Person 1's gain scale
(E=1.0, S=0.1, C=0.01, I=0.0), so they land roughly in `[0, 1]` — but treat
them as **ranking scores only**. They are not calibrated probabilities and
nothing downstream should interpret their absolute value.

To rank, sort each query's candidates by score descending.

### Smallest working example

```python
import mlflow, pandas as pd

model = mlflow.pyfunc.load_model("models/esci-relevance-ranker-v1.0.0")
rows  = pd.read_parquet("data/processed/test.parquet").head(20)
ranked = rows.assign(score=model.predict(rows)).sort_values(
    ["query_id", "score"], ascending=[True, False]
)
```

---

## 3. Two environment constraints — read these before building the image

**Java 17 must be on PATH.** The model wraps an H2O regressor, and H2O is a
Java service that the Python package starts as a subprocess. Without a JVM the
model fails at load time, not at predict time.

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless
```

On macOS note that `/usr/bin/java` is a **stub, not a JVM** — it exits non-zero
and opens a GUI dialog. H2O finds it first on PATH and then fails with an
unrelated-looking `H2OConnectionError`. `src/training/automl.py::find_java_home`
already probes for a real JDK and pins `H2O_JAVA_HOME`; the model calls it on
load, so you get this handling for free.

**`h2o==3.46.0.12` exactly.** Two separate reasons, both non-negotiable:

- h2o **3.48+ refuses to start without a commercial licence key**.
- MOJO export is *also* licence-gated in 3.46, so the model ships as a binary
  H2O model, and **binary H2O models can only be loaded by the version that
  wrote them**. A different patch version will fail to deserialize.

The version is already pinned in the model's own `requirements.txt`, so
`mlflow models build-docker` picks it up automatically. If you write the
Dockerfile by hand, copy the pin.

One more that will bite you independently of the model: **`pyarrow>=21`**.
Person 1 wrote the parquet files with pyarrow 23, and older readers fail with
`Repetition level histogram size mismatch`.

---

## 4. Performance

Measured over the full validation split (83,995 candidate rows, Apple M-series
CPU):

| | |
|---|---|
| Scoring throughput | ~13 ms per 1,000 candidates |
| A typical query (20 candidates) | well under 1 ms of model time |
| Cold start | a few seconds — the JVM boots on first load |

**Start the H2O cluster once at application startup, not per request.** Loading
the pyfunc model boots the JVM; if you do that inside a request handler you
will pay seconds per call. Load the model at FastAPI startup and keep it.

Set `H2O_MAX_MEM` if 2 GB (the default here) is more than your container has.

---

## 5. What this matters for in the drift experiment

Person 4 corrupts `product_title` and `product_description`. The model's
decisions are dominated by query-product text similarity — `query_term_coverage`
29.8%, `idf_weighted_coverage` 12.9%, `all_query_terms_matched` 12.1%,
`char3_cosine` 10.0%, so **64.8% of variable importance** sits on features
computed from exactly those fields. Corrupted input will move NDCG@10
measurably; that is by design, not luck.

**One thing to get right:** after corrupting the raw fields, the `*_clean`,
`*_clean_length` and `*_clean_missing` columns must be **regenerated**, not
carried over. Person 1's README says the same. If the cleaned text still
reflects the original titles, you will be scoring clean data with a corrupted
label on it and the experiment proves nothing.

---

## 6. Reference numbers to validate against

Validation split, 4,178 queries / 83,995 pairs, scored with Person 1's
`src.evaluation.evaluate_predictions`:

| Ranking | NDCG@10 |
|---|---|
| Pretrained cross-encoder (zero-shot) | 0.7362 |
| **This model (AutoML GBM)** | **0.7147** |
| BM25 alone | 0.6846 |
| Random | 0.5743 |

If your deployed endpoint scores the **validation** split and does not
reproduce **0.7147**, something differs between training and serving — check
column types and missing-value handling first.

The **test** split has not been touched by training and is yours; expect a
number near but not identical to 0.7147.

---

## Questions

Ping me (@CiiiW). The pipeline that produced all of this is
`src/training/`, run with `python -m src.training.flow`; the results and
figures are in `notebooks/02_training_automl.ipynb`.
