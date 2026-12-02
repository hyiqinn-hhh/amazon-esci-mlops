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
| Person 4 | To be added | Evidently monitoring, reproducible title/description corruption, drift comparisons |

## Collaboration

Collaborator invitations have been sent to @RuiGong01, @zhongjiaying, and @CiiiW; recipients must accept their invitations. Each person works on their own branch, commits using their own GitHub-linked email, and opens a pull request for review. GitHub contributor credit appears when their authored commits are merged into main; collaborator access alone does not create contribution credit.

## Delivery checklist

- [x] EDA, label counts, missing values, query/candidate counts, text lengths.
- [x] Reproducible query-grouped validation split and NDCG@10 evaluator.
- [x] Training pipeline and explicit automated model search results.
- [x] Selected model registered. [ ] Deployed for inference.
- [ ] Monitoring reports/dashboard with training/validation reference data.
- [ ] Clean test API predictions, metric, and monitoring evidence.
- [ ] Separate changed test copy modifying product_title and product_description with a fixed seed, preserving labels and IDs.
- [ ] Changed test API predictions, metric, and monitoring comparison using the same model.
- [ ] Presentation with GitHub link, member contributions, and video demo of steps #7 and #9.

Status: Person 1 data preparation, EDA, reproducible split export, and shared evaluation are implemented. Person 2 training pipeline, AutoML search, MLflow tracking and the semantically versioned model registry are implemented, and `esci-relevance-ranker` 1.0.0 is registered and committed under `models/`. Dataset/metric and training presentation content is in the notebooks; a presentation deck is still to be assembled. Serving and monitoring belong to the remaining work.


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
