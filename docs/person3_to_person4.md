# Person 3 to Person 4 handoff

Both full test replays are complete. Person 3 ran the original and changed Parquet files through the same Dockerized FastAPI service and registered model `esci-relevance-ranker` `1.0.0`. The [results summary](person3_results.md) and [Notebook 03](../notebooks/03_deployment_and_inference_validation.ipynb) contain the measured results. [Person 3 deployment PR](https://github.com/hyiqinn-hhh/amazon-esci-mlops/pull/2)

## Download the replay evidence

The [replay evidence ZIP](../artifacts/person3/person3-replay-evidence.zip) contains the four files for each completed run. Download it from GitHub or use Git LFS from a checkout containing the archive’s pointer. Extract into `artifacts/person3/` to use the monitoring command below. The archive is approximately 576 MB. Use a fresh output location if you already have replay folders to preserve.

```bash
git lfs pull --include="artifacts/person3/person3-replay-evidence.zip" --exclude=""
```

Archive SHA-256 is `e87ada84bf5875d16149c2f39629a6a66713a6592e7738d272e1e6c120653bc6`.

Verify the downloaded archive before extracting it:

```bash
python3.13 - <<'PY'
import hashlib
from pathlib import Path
archive = Path('artifacts/person3/person3-replay-evidence.zip')
with archive.open('rb') as handle:
    actual = hashlib.file_digest(handle, 'sha256').hexdigest()
expected = 'e87ada84bf5875d16149c2f39629a6a66713a6592e7738d272e1e6c120653bc6'
assert actual == expected, 'Archive checksum mismatch'
print('Verified:', actual)
PY
```

After the checksum succeeds, extract into a directory without existing clean/changed runs:

```bash
unzip -n artifacts/person3/person3-replay-evidence.zip -d artifacts/person3
```

### Evidence scope

The archive contains exactly eight files: four each under `clean/` and `changed/`. It does **not** contain `validation/`, `example.json`, `comparison.md`, `monitoring.md` or the demo video. Validation numbers in the results document are Person 3's previously recorded results, not an independently verified validation replay from this archive. To verify them, obtain the original full validation folder from Person 3 or rerun the README validation command against the deployed service in a fresh output directory.

Notebook 03 works with the eight-file handoff: it checks both test runs against the canonical input Parquet files and computes the comparison directly. If `example.json` is absent, it displays one query from a recorded batch, clearly distinguishing batch latency from single-query latency. Monitoring is read from a matching structured event under `artifacts/person4/monitoring/` or `monitoring_real/`; no manually written Markdown is needed. Missing evidence is never replaced with invented results.

| Replay | Local folder relative to the repository root | Run ID | NDCG@10 |
| --- | --- | --- | ---: |
| Original test, Canvas #7 | `artifacts/person3/clean/` | `54b621ef-1941-4a08-b175-2202cedb8863` | 0.716876 |
| Changed test, Canvas #9 | `artifacts/person3/changed/` | `171a7ba2-c09d-46bb-8ae8-c0133d6b6477` | 0.695951 |

Each folder contains the same four files.

| File | What to use it for |
| --- | --- |
| `predictions.parquet` | One row per query–candidate pair, with candidate IDs, raw and prepared input fields, offline labels, rank, score, and `request_id`. Use it for paired prediction and input analysis. |
| `requests.parquet` | One row per HTTP batch, with `request_id`, model identity, status, query and candidate counts, API latency, and client latency. Use this table for latency percentiles. |
| `per_query.parquet` | One row per query and locale, with candidate count, DCG, ideal DCG, and NDCG@10 from the shared evaluator. Use it for paired query-level ranking differences. |
| `summary.json` | Run ID, input SHA-256, model and serving hashes, candidate-and-label hash, coverage, timing, and NDCG@10. Use it to verify the two runs describe the intended inputs and service. |

Within each run, match prediction rows to their HTTP batch on `request_id`. For paired clean–changed prediction comparisons, match on `query_id`, `product_id`, and `product_locale`. For paired NDCG@10 comparisons, match on `query_id` and `product_locale`. Compute latency from the request table so each HTTP batch contributes once.

## Reproduce the monitoring check

Use a checkout containing both the replay archive and Person 4's monitoring implementation (the `jiaying/monitoring-drift` integration branch contains both). Create the separate monitoring environment with Python 3.13:

```bash
python3.13 -m venv .venv-person4
.venv-person4/bin/python -m pip install -r requirements-person4.txt
```

With the original, changed, and training Parquet files at their default Git LFS paths and the two replay folders copied into place, run:

```bash
.venv-person4/bin/python -m src.monitoring.watch --once --settle-seconds 0
```

If the changed Parquet was copied to `artifacts/person3/input/test_changed.parquet`, pass `--changed-input artifacts/person3/input/test_changed.parquet`. Both runs should validate **8,956 queries**, **181,701 candidates**, and **140 HTTP batches**. The changed file’s SHA-256 matches the [Person 4 dataset manifest](https://github.com/hyiqinn-hhh/amazon-esci-mlops/blob/ced490489dba813e241996504cb30fd46eb82542/artifacts/person4/dataset_manifest.json). The [Person 3 replay commands](../README.md#run-the-two-experiments) regenerate both folders if needed.

The policy run on the completed pair returned `WARNING` and triggered `input_drift`, `ranking_degradation`, and `score_distribution`. The ranking alert used a drop of **0.020926**, and the normalized score distance was **0.127934**. Service p95 rose by **49.897 ms** and stayed below the latency alert thresholds. Exit code `1` is the watcher’s documented warning status.

Person 4 independently reproduced these results from the downloaded ZIP, verified its checksum and the local model/serving hashes, and repeated the watcher invocation: the second run returned `SKIPPED` with the same event ID. To inspect the output, follow `artifacts/person4/monitoring/latest.json` to `events/<event_id>/alerts.json`; the same event folder contains `input_metrics.json` and `analysis/analysis.json` plus comparison CSV files. `--output artifacts/person4/monitoring_real` selects the alternate directory used for the independent verification.

The recorded clean requests span **2026-12-04 07:10:57–07:13:22 UTC** and changed requests **2026-12-05 19:48:06–19:50:32 UTC**. Batch membership matches, but the runs are approximately 36 hours apart. Latency differences are descriptive and cannot be attributed solely to changed data. Model and serving hashes are available; a container image digest is not included in this archive.
