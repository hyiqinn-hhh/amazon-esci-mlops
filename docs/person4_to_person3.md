# Person 4 → Person 3: changed test input and monitoring

The complete changed dataset is `data/processed/test_changed.parquet`, tracked
with Git LFS. It preserves **181,701 candidate pairs, 8,956 queries and all 46
prepared columns**. Original keys, query text, labels, split assignments,
bullet points, brand and color are unchanged. Only raw title/description and
their derived fields change. No model is retrained.

## Get the data and run the changed experiment

This work is on `jiaying/monitoring-drift`, based on
`ray/deployment-validation`. Review through a PR; do not merge into main
directly. While Person 3's PR is pending, the Person 4 PR targets that branch.

From a checkout of the Person 4 branch after `git lfs pull`:

```bash
mkdir -p artifacts/person3/input
cp data/processed/test_changed.parquet artifacts/person3/input/test_changed.parquet
docker exec esci-serving python -m src.serving.replay run \
  --variant changed --input artifacts/person3/input/test_changed.parquet \
  --reference-clean data/processed/test.parquet --out artifacts/person3/changed
docker exec esci-serving python -m src.serving.replay compare \
  --clean artifacts/person3/clean --changed artifacts/person3/changed \
  --out artifacts/person3/comparison.md
```

Use the existing Person 3 container, model, serving revision and batch size
for both clean and changed runs. If either revision changes, rerun both.
For a repeat run choose a new output directory rather than overwriting evidence.
The ignored `artifacts/person3/input/` copy is a local container input;
the canonical shared copy is the LFS file under `data/processed/`.

The exact changed-file SHA-256 is in
[`dataset_manifest.json`](../artifacts/person4/dataset_manifest.json).
Check a received file with `shasum -a 256 <path>`.

## Fixed corruption rules

- Seed **42**, two independent NumPy RNG streams, sorted unique
  `(product_locale, product_id)` catalog; selections are independent of labels.
- Titles: sample **30% of all unique products** (floor of the product count),
  then replace each with a donor title whose cleaned text differs from its own.
  Donors come from the same input catalog. A different title is not guaranteed
  irrelevant to every query; this simulates metadata misassignment.
- Descriptions: sample **50% of products with nonempty cleaned descriptions**
  and replace the raw description with an empty string. Already empty or
  HTML-only descriptions are not eligible.
- Apply a product's modification consistently to every occurrence across
  queries. Preserve all candidate groups. Fractions are product-level, so the
  pair-level changed proportions need not equal exactly 30% or 50%.
- Rebuild all cleaned fields, legacy text fields, lengths, missingness flags,
  `product_text` and `product_text_source`. Serving preprocessing is reused.
  When descriptions disappear, retained bullet points can supply details.

Measured counts:

| Quantity | Count |
| --- | ---: |
| Unique test products | 164,900 |
| Title-modified products | 49,470 |
| Products eligible for description removal | 84,189 |
| Description-removed products | 42,094 |
| Products with both changes | 12,699 |
| Candidate rows with changed titles | 54,551 |
| Candidate rows with changed descriptions | 45,363 |

The optional `test_changed_audit.parquet` contains one row per affected product,
title before/after, modification flags and original cleaned-description length.
It is a generated local file, excluded from Git and not required by serving or
monitoring. The reproduction command below creates it alongside the changed
dataset. The committed manifest retains the original generation paths,
input/output/audit hashes and implementation hashes for provenance.

## Reproduce without a model, JVM or API

Use a separate Python 3.13 environment. Evidently 0.7.19 needs pandas 2.3.3;
do not install these dependencies into Person 3's pinned model environment.

```bash
python3.13 -m venv .venv-person4
.venv-person4/bin/python -m pip install -r requirements-person4.txt
.venv-person4/bin/python -m unittest discover -s tests -v
# Defaults point at the committed changed file, so use fresh paths to reproduce:
.venv-person4/bin/python -m src.monitoring.dataset \
  --output artifacts/person4/reproduced/test_changed.parquet \
  --manifest artifacts/person4/reproduced/manifest.json
.venv-person4/bin/python -m src.monitoring.report --out artifacts/person4/reproduced/reports
```

Commands run from the repository root. Generation refuses to overwrite
existing outputs. The complete result passes Person 3's `read_input` and
`check_changed`, including effective changes after cleaning.

## What monitoring covers now

Extract the committed `artifacts/person4/reports.zip` into `artifacts/person4/`
and open `artifacts/person4/reports/index.html`. It links to three offline
Evidently reports: train vs clean, train vs changed, and clean vs changed.
All **335,658 training pairs** and both complete test copies are included;
no test subsampling or label-driven selection is used.

The ten monitored features are query/title/description/combined-text lengths;
query term coverage, Jaccard overlap and all-terms-matched; title/description
missingness; and description/bullet/metadata/title fallback source.
Raw text is reprocessed, so stale prepared columns cannot hide corruption.
Empty strings and HTML-only content count as missing.

Numeric features use normalized Wasserstein distance; categorical features
use Jensen–Shannon distance. Both flag at **distance ≥ 0.1**, fixed before test
reporting. These are descriptive defaults, not p-values or calibrated
production alerts. Feature-level results matter more than the preset's
global 50% drift-share flag because several features are correlated.

The monitoring unit is a candidate pair. Repeated products therefore carry
more weight; query length is candidate-weighted too. Clean-vs-changed uses
exactly the same candidates. A natural train/test difference is not caused
by the perturbation. A non-drifting marginal does not prove unchanged relevance.

The manifest and input findings are committed under `artifacts/person4/`.
CSV/JSON results are stored once inside the shared ZIP. Download and unzip
[`reports.zip`](../artifacts/person4/reports.zip), then open `reports/index.html`
to view all three Evidently reports without installing Python. Full HTML and
raw JSON exports exist in the ignored `reports/` folder after extraction. The
command above regenerates a separate bundle under `reproduced/` without
overwriting the committed ZIP. Evidently API reference:
https://evidentlyai.github.io/evidently/api-reference/v0.7.19/evidently/core/report.html

## Return these artifacts to Person 4

For **both** `artifacts/person3/clean/` and `artifacts/person3/changed/`:

- `predictions.parquet`: inputs, candidate keys, prediction scores and request IDs.
- `requests.parquet`: request-level status, batch sizes, service/client latency.
- `per_query.parquet`: query-level NDCG values.
- `summary.json`: model/serving identity, coverage and metrics.

These artifacts have now been received and independently validated; see the
[Person 3 handoff](person3_to_person4.md) and [verified results](person3_results.md).
Request latency is analyzed once per request, not replicated once per candidate
after joining logs. The input experiment alone does not establish a
model-performance decline or concept drift.
