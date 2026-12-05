# Person 3 deployment and test results

The deployed model was the registered `esci-relevance-ranker` GBM `1.0.0`, served by FastAPI in Docker. Both test runs used the same container image, model, serving revision, candidate keys, relevance labels, and batch membership. NDCG@10 was computed with [Person 1’s shared evaluator](../src/evaluation/ranking.py).

## Full API replay

| Dataset | Queries | Candidate pairs | HTTP batches | NDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Validation | 4,178 | 83,995 | 66 | 0.714685 |
| Original test, Canvas #7 | 8,956 | 181,701 | 140 | 0.716876 |
| Changed test, Canvas #9 | 8,956 | 181,701 | 140 | 0.695951 |

The validation result reproduces Person 2’s handoff benchmark of **0.7147**. The change in test NDCG@10 was **−0.020926** on the 0–1 scale. Both test runs returned an HTTP 200 for every batch and one score for every candidate. Differences are calculated from the unrounded values.

| Timing | Original test | Changed test | Changed − original |
| --- | ---: | ---: | ---: |
| Service p50 | 915.689 ms | 908.210 ms | −7.479 ms |
| Service p95 | 1,047.405 ms | 1,097.302 ms | +49.897 ms |
| Client p95 | 1,083.463 ms | 1,301.445 ms | +217.982 ms |

Timing is reported per HTTP batch of up to 64 queries. Client timing includes request and response handling, and service timing measures the API handler.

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

See [Notebook 03](../notebooks/03_deployment_and_inference_validation.ipynb) for the executed API example and full comparison. See the [replay commands](../README.md#run-the-two-experiments) to reproduce the results and the [Person 3 to Person 4 handoff](person3_to_person4.md) for the evidence files.
