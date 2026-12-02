# Slide material — Person 2 (training pipeline, AutoML, MLflow)

Everything needed to build the training slides and speak to them. Numbers are
copy-paste ready; nothing here needs to be looked up again.

**Budget: ~2 minutes.** The presentation is 10 minutes across four people, so
plan for **three slides**. Content for a fourth (shared Challenges slide) is at
the end — that one belongs to whoever assembles the deck, not to this section.

**Figures** are cell outputs in `notebooks/02_training_automl.ipynb`, sections
2–6. Open it in VS Code and screenshot, or ask for PNG exports.

---

## Which requirements these slides discharge

| Required PPT point | Covered by |
|---|---|
| Pipeline you used to train the model | Slide 1 |
| AutoML results and the chosen algorithm | Slide 2 |
| Metric to evaluate the model *(justification half; Person 1 owns the definition)* | Slide 2 + 3 |
| Experimentation tracking — MLflow dashboard showing algorithm selection | Slide 1 (screenshot) + Slide 2 |
| Which member did which part | Contribution statement below |

---

## Slide 1 — Training pipeline

**Title:** From prepared data to a registered model, in one command

**Show:**
- A left-to-right flow diagram (build this in PowerPoint, it's five boxes):

  ```
  Person 1's splits → Feature engineering → H2O AutoML → NDCG@10 evaluation → MLflow Registry
     (parquet)          32 features          12 models      vs 3 baselines      v1.0.0
                                      ───── all orchestrated by Prefect ─────
  ```
- A **live MLflow UI screenshot** — this is explicitly required
  ("your MLflow/tracking dashboard showing algorithm selection"). Capture it
  with:
  ```bash
  mlflow ui --backend-store-uri sqlite:///mlflow.db
  ```
  Screenshot the runs table showing both `automl-product_text` and
  `automl-product_title_clean` runs with their metrics, plus the Models tab
  showing `esci-relevance-ranker` version 1 with alias `v1-0-0`.

**Say (~40s):**

> Person 1 handed me prepared splits. I built a Prefect pipeline with five
> stages — featurize, AutoML search, evaluate, track, register — that runs as a
> single command and takes 17 minutes end to end. Every stage is a Prefect task
> with its own status and retry policy, and every experiment is logged to
> MLflow. The output is a registered model, version 1.0.0, that Person 3 loads
> by alias.

**Have ready if asked:** `python -m src.training.flow`. Prefect over Airflow
because Airflow needs a database, scheduler and webserver; Prefect is a
decorator on functions we already had.

---

## Slide 2 — AutoML results and the chosen algorithm

**Title:** AutoML picked the family; the real metric picked the model

**Show:** two figures side by side.
- **Left:** the leaderboard dot plot (notebook §2). GBM holds ranks 1–7.
- **Right:** the RMSE→NDCG slope chart (notebook §3), with the crossing orange lines.

**Numbers:**

| | |
|---|---|
| Models trained | 12 per text representation, 24 total |
| Families searched | GBM, Deep Learning, XRT, GLM, DRF |
| Leaderboard outcome | **GBM took ranks 1–7** under *both* representations |
| Selected model | GBM, NDCG@10 **0.7147** |

**Say (~45s):**

> H2O AutoML trained twelve models across five families. GBM took the top seven
> places under both text representations, so gradient boosting isn't a guess —
> it's a result.
>
> But here's the part worth your attention. AutoML ranks by RMSE, which scores
> one candidate at a time. Our metric is NDCG@10, which scores a *ranked list*
> per query. Those orderings disagree — the RMSE winner dropped to third on
> NDCG. So selection runs on the project metric, not the leaderboard's default
> sort. And a 15,000-row smoke test showed no disagreement at all; only the full
> run exposed it.

**This is the strongest 30 seconds in your section.** It demonstrates you
understand metric–objective alignment, which is exactly what the syllabus's
"Evaluation Metric: Justification" asks for.

---

## Slide 3 — Is it any good? Accuracy against cost

**Title:** 87% of a transformer's gain, at 1/415 of the compute

**Show:** the baselines bar chart (notebook §4) and/or the accuracy-vs-latency
scatter (notebook §6).

**Numbers (validation split: 4,178 queries / 83,995 pairs):**

| Ranking | NDCG@10 | Cost per 1k candidates |
|---|---|---|
| Pretrained cross-encoder, zero-shot | 0.7362 | 5,397 ms *(on GPU)* |
| **Registered model — AutoML GBM** | **0.7147** | **13 ms** |
| BM25 alone, no learning | 0.6846 | <1 ms |
| Random | 0.5743 | <1 ms |

Derived, say these out loud:
- Gap to cross-encoder: **−0.0215**
- Speed advantage: **~415×**
- Lift over random: cross-encoder **+0.1619**, GBM **+0.1404** → GBM captures
  **87%** of the gain
- Representation choice: `product_text` **0.7147** beat `product_title_clean`
  **0.7098**

**Say (~35s):**

> A bare NDCG number means nothing without a floor. Random ranking already
> scores 0.574, because Amazon pre-filtered the candidate lists. Against that
> floor: the pretrained cross-encoder adds 0.162, my GBM adds 0.140 — 87% of
> the gain. But the cross-encoder costs 5,400 milliseconds per thousand
> candidates *on a GPU*; the GBM costs 13 on CPU. For a search system with a
> latency budget, that's not a close call.

**If asked "why didn't you beat the transformer?"** — answer directly: a
zero-shot cross-encoder is a strong baseline trained on millions of search
pairs; matching 97% of it with 32 hand-built features and a tree model, at 415×
the speed, is the expected and desirable outcome for a ranking layer. Fine-tuning
one is listed in future work.

---

## Your individual contribution statement

Each member must explicitly state their contributions. Say this:

> I owned the training stage. I built the feature engineering that turns query
> and product text into 32 numeric similarity features, ran the H2O AutoML
> search over five model families, evaluated candidates with the team's shared
> NDCG@10 metric against three baselines including a pretrained cross-encoder,
> tracked every experiment in MLflow, registered the selected model under
> semantic version 1.0.0, and orchestrated all of it as a Prefect pipeline that
> runs with one command.

---

## Content for the shared Challenges & Future Work slide

This slide is worth 5 points on its own and is easy to forget. Contribute
these — pick two or three, don't list all seven:

| Challenge | Resolution |
|---|---|
| **Licence changes broke the toolchain twice.** H2O 3.48+ won't start without a commercial licence, and MOJO model export is gated even in 3.46 | Pinned `h2o==3.46.0.12` and shipped a binary model instead, which makes the exact pin a correctness requirement, not a preference |
| **Cross-split version mismatch.** Person 1 wrote parquet with pyarrow 23; older readers fail outright | Pinned `pyarrow>=21` and flagged it to the team — it affects every downstream member |
| **Query grouping breaks cross-validation.** ~20 rows share a query, so random CV folds leak a query's candidates across the split | Disabled CV, ranked on Person 1's query-grouped validation split; cost us stacked ensembles |
| **The AutoML default metric isn't our metric.** RMSE rankings disagreed with NDCG@10 at full scale, though not in smoke tests | Re-score top leaderboard models with the project metric before selecting |
| macOS `/usr/bin/java` is a stub, not a JVM, and H2O finds it first | Probe candidates by exit code, pin `H2O_JAVA_HOME` |
| MLflow 3 removed the file-based tracking store; forbids `@` in metric names | SQLite backend; store `ndcg_at_10` |
| No XGBoost on Apple Silicon | Searched the remaining five families, noted the gap |

**Future work (training side):**
- Fine-tune a lightweight cross-encoder and enter it on the same NDCG@10 table
  — close the 0.0215 gap, measure what it costs in latency.
- Add listwise features (each similarity score's rank within its own candidate
  set), which pointwise regression structurally cannot express.
- Distil cross-encoder scores into a feature, inheriting its judgement without
  a forward pass per candidate at serving time.

---

## Likely questions

**"Why a tree model when your proposal said cross-encoder?"**
> The assignment requires AutoML to select the algorithm family, and AutoML
> tools search tabular models, not transformer architectures. So we kept the
> cross-encoder as the baseline it was proposed to be, and let AutoML search
> over similarity features. That's also what production search ranking actually
> uses — latency budgets rule out a transformer pass per candidate.

**"How do you know the model isn't cheating on some shortcut feature?"**
> Variable importance: 64.8% sits on query-product text similarity —
> `query_term_coverage` alone is 29.8%. That's also why Person 4's corruption
> experiment will register a real effect. Figure in notebook §5.

**"How is the test set protected?"**
> The training pipeline never opens `test.parquet`. Model selection runs
> entirely on the query-grouped validation split. Test is Person 3's.

**"What does semantic versioning mean here?"**
> MLflow numbers registry versions with bare integers. We tag each version with
> a `semver` tag and a matching alias, `v1-0-0`, and deployment pins the alias.
