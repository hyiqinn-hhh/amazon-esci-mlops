# Amazon ESCI MLOps Group Project

Product search relevance ranking using Prefect, MLflow, Docker/FastAPI, and Evidently.

## Dataset

Official source: https://github.com/amazon-science/esci-data

The actual raw files are tracked in `data/raw/` and the prepared train/validation/test files are tracked in `data/processed/`. Parquet files use Git LFS because they exceed ordinary GitHub file limits. The query-source CSV, dataset license, and notice are also included in `data/raw/`.

Install Git LFS before cloning, then run:

```bash
git lfs install
git clone https://github.com/hyiqinn-hhh/amazon-esci-mlops.git
cd amazon-esci-mlops
git lfs pull
```

Source revision: `7916cdf6ab75a462e77f20ab40428a10923998d5`. Task selection: `small_version == 1` and `product_locale == 'us'`. Product metadata is joined on product ID and locale. The official test split is preserved.

Primary metric: query-averaged NDCG@10. Document relevance gains and tie handling before implementation. Never tune using held-out test results.

## Team responsibilities

| Member | Account | Ownership |
| --- | --- | --- |
| Person 1 | @hyiqinn-hhh | Dataset, EDA, train/validation/test preparation, shared evaluator, dataset/metric slides |
| Person 2 | @CiiiW | Prefect pipeline, AutoML search, MLflow tracking/registry, training slides |
| Person 3 | To be added | Docker/FastAPI deployment, clean and changed inference validation, video demo |
| Person 4 | @zhongjiaying | Evidently monitoring, reproducible title/description corruption, drift comparisons, automated alerts |

## Collaboration

Collaborator invitations have been sent to @RuiGong01, @zhongjiaying, and @CiiiW; recipients must accept their invitations. Each person works on their own branch, commits using their own GitHub-linked email, and opens a pull request for review. GitHub contributor credit appears when their authored commits are merged into main; collaborator access alone does not create contribution credit.

## Delivery checklist

- [x] EDA, label counts, missing values, query/candidate counts, text lengths.
- [x] Reproducible query-grouped validation split and NDCG@10 evaluator.
- [x] Training pipeline and explicit automated model search results.
- [x] Selected model registered and deployed for inference.
- [x] Monitoring reports/dashboard with training reference data.
- [x] Clean test API predictions, metric, and monitoring evidence.
- [x] Separate changed test copy modifying product_title and product_description with a fixed seed, preserving labels and IDs.
- [x] Changed test API predictions, metric, and monitoring comparison using the same model.
- [x] Automated input/score/ranking/latency checks and persistent alert deduplication, verified with real replay evidence.
- [ ] Presentation with GitHub link, member contributions, and video demo of steps #7 and #9.

Status on this branch: serving, paired test replays, input monitoring and automated alerts are implemented. Person 3's full clean/changed API evidence has been independently checked against the input files and shared evaluator by Person 4. Each run contains 8,956 queries, 181,701 candidate pairs and 140 successful HTTP batches. NDCG@10 is 0.716876 on clean data and 0.695951 on changed data. Monitoring triggers input drift, score drift and ranking degradation warnings; replaying the monitoring check deduplicates the event. See the [evidence scope and reproduction instructions](docs/person3_to_person4.md). The final team presentation/video delivery remains to be verified; the ZIP does not include the validation replay, standalone API example or video. These branch-level checks do not imply that the PRs have been merged into main.


## Person 1 notebook

Open `notebooks/01_eda_and_data_preparation.ipynb` in VS Code. It contains executed EDA, findings in Markdown cells, query-grouped splitting, preprocessing, and metric examples.

Install `requirements-person1.txt` in a Python 3.11 environment to rerun the notebook. After `git lfs pull`, the actual raw and processed files are present in their respective folders. Run the notebook through Section 7.1 to regenerate the processed files after changing preparation rules. The export verifies each saved file before replacing an existing copy.

Use the training file as the monitoring reference. Local prepared files: `data/processed/train.parquet`, `validation.parquet`, and `test.parquet`. Training/validation/test contain 335,658 / 83,995 / 181,701 pairs, respectively.

## Person 2 training pipeline

One command runs preprocessing, the AutoML search, evaluation, tracking and
registration:

```bash
python -m src.training.flow                       # full run, ~17 min
python -m src.training.flow --sample-queries 500  # quick check, ~2 min
python -m src.training.flow --no-cross-encoder    # skip the slow baseline
```

Install `requirements-person2.txt` in a Python 3.13 environment. **A real
Java 17 JDK is also required** for the H2O backend (`brew install openjdk@17`
on macOS); the pipeline locates it and pins `H2O_JAVA_HOME` itself, so it does
not need to be on PATH.

Browse the tracked experiments with `mlflow ui --backend-store-uri sqlite:///mlflow.db`.
Results, figures and findings are in `notebooks/02_training_automl.ipynb`,
which rebuilds every figure from logged artifacts and never retrains.

| Module | Responsibility |
|---|---|
| `src/training/features.py` | 32 query-product similarity features; target is Person 1's `gain` |
| `src/training/automl.py` | H2O AutoML search, Java preflight, model scoring |
| `src/training/evaluate.py` | NDCG@10 via Person 1's evaluator, plus three baselines |
| `src/training/tracking.py` | MLflow runs, pyfunc packaging, semver registry |
| `src/training/reporting.py` | Figures rebuilt from logged artifacts |
| `src/training/flow.py` | Prefect flow tying the above into one command |

### Approach

AutoML tools search tabular model families and cannot search transformer
architectures, so the requirement to use AutoML to refine the category of
algorithms drives the design: query-product text is reduced to similarity
features, AutoML searches regressors over them, and the pretrained
cross-encoder from the proposal is kept as a zero-shot baseline to measure
against.

Cross-validation is disabled. Roughly twenty rows share a query, so random
folds would place candidates of the same query on both sides of a split;
Person 1's query-grouped validation split is used for ranking instead. The
AutoML leaderboard sorts by RMSE, which is a pointwise proxy — the top models
are re-scored with NDCG@10 and that ordering selects what gets registered.
The held-out test split is never read here.

### Results

Validation split, 4,178 queries / 83,995 pairs. Both product-text
representations were searched independently; `product_text` won (0.7147)
over `product_title_clean` (0.7098).

| Ranking | NDCG@10 | Scoring cost |
|---|---|---|
| Pretrained cross-encoder, zero-shot | 0.7362 | 5,397 ms / 1k |
| **Registered model — AutoML GBM** | **0.7147** | **13 ms / 1k** |
| BM25 alone | 0.6846 | <1 ms / 1k |
| Random | 0.5743 | <1 ms / 1k |

GBM took the top seven leaderboard places under both representations. The
registered model gives up 0.0215 NDCG@10 to the cross-encoder while scoring
roughly 415x faster — and the cross-encoder figure is already GPU-accelerated.
Measured against the random floor, the GBM captures 87% of the cross-encoder's
gain for 1/415 of the compute.

### Registered model

`esci-relevance-ranker` 1.0.0, alias `v1-0-0`, committed at
`models/esci-relevance-ranker-v1.0.0/` so it can be loaded without access to a
local MLflow database:

```python
model = mlflow.pyfunc.load_model("models/esci-relevance-ranker-v1.0.0")
scores = model.predict(raw_candidate_rows)   # raw columns in, scores out
```

The artifact bundles the fitted featurizer with the H2O model, so serving does
not reimplement feature engineering — the usual source of training-serving
skew, and here also a way to silently invalidate the drift experiment. Pin the
**alias**, not MLflow's integer version. See
[`docs/person2_to_person3.md`](docs/person2_to_person3.md) for the full
deployment contract.

### Environment constraints discovered

| Constraint | Why |
|---|---|
| `pyarrow>=21` | Files written by pyarrow 23 fail on older readers with `Repetition level histogram size mismatch`. **Affects everyone on this repo.** |
| `h2o==3.46.0.12` exactly | 3.48+ refuses to start without a commercial licence; MOJO export is licence-gated even in 3.46, so the model ships as a binary H2O model, which only loads under the version that wrote it. |
| Java 17 JDK | H2O is a Java service. On macOS `/usr/bin/java` is a stub, not a JVM, and H2O finds it first — `find_java_home` probes by exit code and pins `H2O_JAVA_HOME`. |
| SQLite MLflow backend | MLflow 3 rejects the filesystem tracking store, and the Model Registry needs a database regardless. |
| No XGBoost on Apple Silicon | H2O skips it; the search covers GBM, DRF, XRT, GLM and Deep Learning. |


## Shared evaluation and data contract

`src/evaluation/ranking.py` provides `evaluate_predictions(truth, predictions, k=10)`, returning summary metrics and a per-query table. Truth needs query_id, product_id, product_locale, esci_label; predictions need the same three IDs plus score. Larger scores mean greater relevance. Candidate keys must match exactly, with no duplicates or nonfinite scores.

NDCG@10 uses linear gains E=1, S=0.1, C=0.01, I=0; ties break by product ID; zero-IDCG queries score zero; queries receive equal weight. Run evaluator tests with `python -m unittest discover -s tests -v`.

For the clean title-only baseline, use `query_text` with `product_title_clean`. For the enriched candidate, use `query_text` with `product_text`. Choose between them using validation NDCG@10 and use that representation consistently in training and serving. The legacy `product_title_text` and `product_description_text` fields only normalize whitespace and may retain HTML; they are kept for comparison, not recommended as the HTML-cleaned inputs. Original text, missingness indicators, character lengths, IDs, labels, gains, official split and project_split are retained. Never use labels, gains, IDs or split flags as model predictors. For corrupted inputs, regenerate cleaned text and length/missingness fields after changing the original fields.

## Product-text improvements

Section 5.8 of the notebook cleans recognizable HTML tags, decodes HTML entities, and normalizes whitespace in product metadata while preserving original text and query wording. It adds `*_clean`, `*_clean_missing`, and `*_clean_length` fields.

`product_text` contains the title, description when available (otherwise bullet points), and available brand/color. `product_text_source` records description/bullet_points/metadata_only/title_only; `product_text_length` measures characters. Compare this enriched input against the query/title baseline on validation before choosing it for training.

The conflicting-label audit checks identical normalized query and enriched product text with different labels in the development pool. It flags examples for review and does not change benchmark labels or remove candidates. Rebuild all cleaned and enriched fields after changing raw test features for the later corruption experiment.

## Person 3 — Deployment and Inference Validation

[Notebook 03](notebooks/03_deployment_and_inference_validation.ipynb) shows the deployment and measured results. [Presentation notes](docs/person3_slides.md) contain the video sequence. The API uses the checked-in MLflow GBM v1.0.0. Its request accepts one query with candidate product identifiers and raw metadata, and it returns the candidate rankings with the model version, request ID and service latency. The batch route uses the same scorer for full-dataset validation.

The [test results](docs/person3_results.md) summarize both full replays and the monitoring alerts. Download the [replay evidence ZIP](artifacts/person3/person3-replay-evidence.zip) through Git LFS and use the [Person 3 to Person 4 handoff](docs/person3_to_person4.md) to extract and verify the evidence.

### Build and start the service

Use Docker Desktop or Docker Engine, and run these commands from the repository root after Git LFS has populated `data/processed/`. The image includes the model and Java 17. The bind mounts keep the datasets on disk and write the experiments to the host.

With [Docker Engine in Lima](https://lima-vm.io/docs/examples/containers/docker/), run the same commands from the repository root inside the VM shell. Mount the checkout into the VM so it can read the inputs and write the evidence directory.

```bash
mkdir -p artifacts/person3/input
docker build -t esci-person3:1.0.0 .
docker run --rm --entrypoint python esci-person3:1.0.0 -m unittest discover -s tests -v
docker run --rm -d --name esci-serving \
  -p 127.0.0.1:8000:8000 \
  --mount "type=bind,source=$PWD/data/processed,target=/app/data/processed,readonly" \
  --mount "type=bind,source=$PWD/artifacts/person3,target=/app/artifacts/person3" \
  esci-person3:1.0.0
curl --fail --retry 15 --retry-connrefused --retry-delay 2 http://127.0.0.1:8000/health
```

Use the interactive API documentation at [localhost:8000/docs](http://127.0.0.1:8000/docs) or call the single-query endpoint from the terminal:

```bash
curl --fail-with-body -sS http://127.0.0.1:8000/rerank \
  -H 'Content-Type: application/json' \
  --data '{
    "query_id": 7,
    "query": "blue cotton shirt",
    "candidates": [
      {"product_id":"shirt","product_title":"Blue cotton shirt"},
      {"product_id":"shoes","product_title":"Leather running shoes"}
    ]
  }'
```

The US locale defaults to `us`. Each candidate needs a unique `product_id` in its query. `product_title`, `product_description`, `product_bullet_point`, `product_brand` and `product_color` are raw text fields and may be null. Ranking scores come from the registered model. Ground-truth labels stay in the replay client for offline evaluation.

### Run the two experiments

First check the deployed model on validation and then complete Canvas #7 on the original test set:

```bash
docker exec esci-serving python -m src.serving.replay run \
  --variant validation --input data/processed/validation.parquet --out artifacts/person3/validation
docker exec esci-serving python -m src.serving.replay run \
  --variant clean --input data/processed/test.parquet --out artifacts/person3/clean
```

Expect validation NDCG@10 near `0.7147`. The original test run covers 8,956 queries and 181,701 candidates. Each command publishes its output directory after scoring the complete input. Choose a new output directory for a repeat run or archive the previous directory first. On failure, inspect `<out>.failure.json` and `docker logs esci-serving`.

For Canvas #9, put Person 4's Parquet copy at `artifacts/person3/input/test_changed.parquet`. It needs the original query, product metadata, candidate keys and relevance labels, with effective changes in both the title and description. The script checks those two fields and uses the same container and batch size as #7:

```bash
docker exec esci-serving python -m src.serving.replay run \
  --variant changed --input artifacts/person3/input/test_changed.parquet \
  --reference-clean data/processed/test.parquet --out artifacts/person3/changed
docker exec esci-serving python -m src.serving.replay compare \
  --clean artifacts/person3/clean --changed artifacts/person3/changed \
  --out artifacts/person3/comparison.md
```

Each completed run has `summary.json` for coverage, NDCG@10, batch latency and model identity, `predictions.parquet` for candidate keys, scores and input monitoring fields, `requests.parquet` for per-HTTP-request status and latency, and `per_query.parquet` for the shared evaluator's query-level metric. Give Person 4 the clean and changed predictions and requests to join by `request_id`. Use the training split as the input monitoring reference. Notebook 03 reads the structured monitoring event directly after the watcher runs; neither `comparison.md` nor `monitoring.md` is required. If the serving revision or model changes, record both runs with that same revision and model.

To rerun Notebook 03, use a Python 3.13 kernel with `requirements-person4.txt` and `ipykernel` installed. Populate the original/changed input Parquet files with Git LFS, extract the replay ZIP and run the watcher below. The notebook validates full replay records against their inputs, recomputes the comparison and checks monitoring provenance before displaying alerts. It performs no new API inference. Missing standalone example/validation files are explicitly identified, and an example from the real batch replay remains available. Compact executed outputs can also be reviewed on GitHub.

Recorded latency is per HTTP batch and includes all requests. The clean and changed logs are about 36 hours apart, so these measurements do not isolate the latency effect of changed inputs. A performance benchmark needs warmup, repeated interleaved runs in the same environment and a recorded container image digest.

Stop the demonstration service with `docker stop esci-serving`.

## Person 4 — Changed test data and input monitoring

The complete changed copy is `data/processed/test_changed.parquet` (Git LFS).
It retains all 181,701 candidates, 8,956 queries and original relevance labels.
Seed 42 selects products for title replacement (30% of unique products) and
description removal (50% of products with a nonempty cleaned description).
Derived fields are rebuilt with serving preprocessing. Generation, audit
hashes, Person 3's copy/run commands and the monitoring interpretation are in
[`docs/person4_to_person3.md`](docs/person4_to_person3.md).

Input-only Evidently reports compare training/clean, training/changed and
clean/changed datasets. Extract `artifacts/person4/reports.zip` into
`artifacts/person4/`, then open `artifacts/person4/reports/index.html`.
To regenerate them in the separate `requirements-person4.txt` environment,
run `python -m src.monitoring.report --out artifacts/person4/reproduced/reports`.
CSV/JSON results are bundled inside the ZIP; the data manifest and findings
remain under `artifacts/person4/`. Actual prediction, NDCG and latency comparisons
have passed validation against Person 3's paired API replay evidence; see
the [verified results](docs/person3_results.md). Input drift alone is not a
claim of concept drift or guaranteed performance degradation.

The repository retains shared input data, replay evidence and the report bundle.
The proposal DOCX, generated audit table, duplicate loose report exports, local
environments and runtime monitoring outputs are ignored. The five small files
under `tests/` verify ranking, serving, data preservation, replay completeness
and alert behavior; they are retained as executable checks.

### Automatic monitoring and alerts

Use the separate Person 4 environment (`requirements-person4.txt`, Python
3.13). On macOS/Linux, the following foreground process checks for completed
Person 3 clean/changed replay directories every 30 seconds. It runs only while
the process is alive; stop with Ctrl+C. It does not install an OS service.

```bash
.venv-person4/bin/python -m src.monitoring.watch --interval 30
```

The defaults read `artifacts/person3/{clean,changed}/`, the original/changed
Parquet files under `data/processed/`, and `train.parquet` as the reference.
Both replay directories must contain `predictions.parquet`, `requests.parquet`,
`per_query.parquet` and `summary.json`. Alternate paths are CLI arguments.
The watcher validates candidate completeness, input hashes, metrics, model
identity and paired batch membership before computing monitoring decisions.
It recomputes input features and Evidently distances; it never substitutes
synthetic results or reuses an unverified old input report.

For a scheduler or a post-replay hook after Person 3 atomically publishes both
completed replay directories, run once:

```bash
.venv-person4/bin/python -m src.monitoring.watch --once --settle-seconds 0
```

Exit codes: **0** OK, **1** WARNING, **2** ERROR, **3** WAITING (files still
missing/settling), **4** BUSY (another monitor owns the output lock). A skipped
duplicate retains its original alert-status exit code. A nonzero warning is
an intentional alert outcome, not a Python crash.

Alert rules live in [`config/monitoring_policy.json`](config/monitoring_policy.json):

| Rule | Default | Severity |
| --- | --- | --- |
| Input drift | Any individual feature distance ≥ 0.1 | WARNING |
| Prediction score drift | Normalized Wasserstein distance ≥ 0.1 | WARNING |
| Ranking degradation | Absolute NDCG@10 decrease ≥ 0.02 | WARNING |
| Service latency | Request p95 increases by both ≥ 50% and ≥ 100 ms | WARNING |
| Replay failure, invalid evidence or analysis failure | Diagnostic file or failed validation/computation | ERROR |
| Incomplete evidence | Missing files for 600 seconds after replay evidence starts arriving | ERROR |

These are **engineering defaults, not calibrated production SLAs**. The input
threshold is unchanged from the original input experiment; outcome thresholds
were declared before real API results arrived. Validate policy changes on
development data and update the policy version. Do not tune thresholds to make
the held-out corruption experiment alarm. Scores are not probabilities.
If clean scores are constant, any nonzero raw score-distribution distance
triggers a review warning because normalized distance is undefined.

Input checks are feature-level, independent of Evidently's aggregate 50%
drift-share flag. Alerts distinguish train-vs-clean, train-vs-changed, and
clean-vs-changed scopes; a baseline warning is not attributed to corruption.
Input/model metric warnings do not establish concept drift or causal latency
changes. Whole-request p95 includes all recorded requests, including warmup.

Runtime outputs (ignored by Git) are under `artifacts/person4/monitoring/`:

- `status.json`: current heartbeat, including WAITING/ERROR; stdout also emits
  structured status. BUSY cannot overwrite the active worker's heartbeat.
- `latest.json`: pointer to the most recently processed event; consult
  `status.json` too because newer inputs may still be pending.
- `events/<event_id>/alerts.json`: explicit OK/WARNING/ERROR, rule decisions,
  per-comparison input status, observed values, thresholds, run/model identity
  when validated, UTC evaluation time, source hashes and policy provenance.
- Successful analysis events also contain `input_metrics.json` and
  `analysis/` with the JSON/CSV outcome calculations. These are runtime
  artifacts, not new presentation drafts or sample experimental results.

An OS lock prevents overlapping workers. Files must settle (default 2 seconds),
and a before/after inventory check discards results if sources change mid-run.
Content, policy and implementation hashes provide persistent deduplication
across restarts; unchanged evidence does not rerun expensive analysis.
`<clean-dir>.failure.json` or `<changed-dir>.failure.json` is surfaced immediately
after settling, even when the successful replay files are absent.
Before any replay file has arrived, the monitor stays WAITING without a timeout
alarm. Once files start arriving, the incomplete-set timer applies; adjust
`--incomplete-timeout` if the planned gap between clean/changed runs is longer.
Corrected/new evidence, changed policy or changed implementation triggers a new
event. Unchanged failures remain deduplicated: after repairing an external
dependency without changing evidence, use a fresh `--output` directory to
request a new attempt. Previously published events are never overwritten.
No email, Slack or other external notification is sent.
