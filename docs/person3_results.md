# Person 3 deployment and test results

The deployed model was the registered `esci-relevance-ranker` GBM `1.0.0`, served by FastAPI in Docker. The replay evidence verifies identical model and serving hashes, candidate keys, relevance labels, and batch membership. Person 3 reports using the same container image; the archive does not include its image digest. NDCG@10 was computed with [Person 1’s shared evaluator](../src/evaluation/ranking.py) and independently recomputed by Person 4 for both test runs.

## Full API replay

| Dataset | Queries | Candidate pairs | HTTP batches | NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Validation | 4,178 | 83,995 | 66 | 0.714685 |
| Original test, Canvas #7 | 8,956 | 181,701 | 140 | 0.716876 |
| Changed test, Canvas #9 | 8,956 | 181,701 | 140 | 0.695951 |

The validation result recorded by Person 3 reproduces Person 2’s handoff benchmark of **0.7147**; its underlying replay files are not included in the shared ZIP and have not been independently checked by Person 4. Both test runs are included and independently verified. The change in test NDCG@10 was **−0.020926** on the 0–1 scale, a **2.919% relative decrease**. Of the 8,956 queries, 4,478 degraded, 3,418 improved and 1,060 were unchanged (tolerance 1e-12). Both test runs returned an HTTP 200 for every batch and one score for every candidate. Differences are calculated from the unrounded values.

| Timing | Original test | Changed test | Changed − original |
| --- | ---: | ---: | ---: |
| Service p50 | 915.689 ms | 908.210 ms | −7.479 ms |
| Service p95 | 1,047.405 ms | 1,097.302 ms | +49.897 ms |
| Client p95 | 1,083.463 ms | 1,301.445 ms | +217.982 ms |

Timing is reported per HTTP batch of up to 64 queries. Client timing includes request and response handling, and service timing measures the API handler.

The clean request timestamps are December 4, 2026, 07:10–07:13 UTC; changed requests are December 5, 2026, 19:48–19:50 UTC. These single runs are about 36 hours apart and include all recorded requests without warmup removal. Matching batch membership makes the workloads comparable, but does not control runtime conditions. The latency differences are descriptive, not evidence that metadata corruption caused a slowdown. For a controlled benchmark, warm up the service and alternate repeated clean/changed runs under the same environment, recording the image digest and runtime configuration.

## Changed data and monitoring

Person 4 used seed **42** to sample products for title replacement and description removal. The modified fields affected **54,551 title rows** and **45,363 description rows**. The replay verified that both fields changed after text cleaning and that the candidate keys, search queries, and relevance labels matched the original test split. The measured ranking difference reflects the combined effect of the two changes. [Person 4 data handoff and method](https://github.com/hyiqinn-hhh/amazon-esci-mlops/blob/ced490489dba813e241996504cb30fd46eb82542/docs/person4_to_person3.md)

| Input comparison | Features flagged at distance ≥ 0.10 | Feature-level status |
| --- | ---: | --- |
| Training vs. original test | 0/10 | OK |
| Training vs. changed test | 4/10 | WARNING |
| Original vs. changed test | 5/10 | WARNING |

The dashboard’s aggregate drift threshold is 50% of monitored features. The alert policy evaluates each feature at its own distance threshold. [Person 4 Evidently reports](https://github.com/hyiqinn-hhh/amazon-esci-mlops/blob/ced490489dba813e241996504cb30fd46eb82542/artifacts/person4/reports.zip)

| Outcome check | Observed | Policy threshold | Status |
| --- | ---: | --- | --- |
| Absolute NDCG@10 drop | 0.020926 | ≥ 0.02 | WARNING |
| Normalized prediction-score distance | 0.127934 | ≥ 0.10 | WARNING |
| Service p95 increase per HTTP batch | +49.897 ms | ≥ 100 ms and ≥ 50% | OK |

See [Notebook 03](../notebooks/03_deployment_and_inference_validation.ipynb) for the verified batch example and full comparison. The standalone API example and validation replay require the additional files identified in the handoff. See the [replay commands](../README.md#run-the-two-experiments) to reproduce the results and the [Person 3 to Person 4 handoff](person3_to_person4.md) for the evidence files.
