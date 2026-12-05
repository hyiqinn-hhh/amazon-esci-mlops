# Person 3 deployment and inference validation

## Slide 1  From the registered model to a running API

- Docker image with Python 3.13 and Java 17. FastAPI loads the registered MLflow model `esci-relevance-ranker` v1.0.0 when the service starts.
- Show the serving flow: **search query and candidates → Person 1 text preparation → registered GBM → ranked products and request log**.
- Show `GET /health` returning the version, then a real `POST /rerank` response with the top products, relevance scores, request ID and latency.
- Person 3 contribution: container packaging, single-query and batch endpoints, parity tests, and full clean and changed API replay using the shared evaluator.

## Slide 2  Original and changed test results

Both runs used the same Docker image, model and batch membership. Each covered **8,956 queries and 181,701 candidate pairs** in **140 HTTP requests**.

| Measurement | Original test | Changed test | Changed − original |
| --- | ---: | ---: | ---: |
| NDCG@10 | 0.716876 | 0.695951 | −0.020926 |
| Service p95 per HTTP batch | 1,047.405 ms | 1,097.302 ms | +49.897 ms |

Helen used seed 42 to replace selected titles and remove selected descriptions. The changes affected **54,551 title rows** and **45,363 description rows**. Against the training reference, **0/10** original features and **4/10** changed features crossed the fixed 0.10 distance threshold. The direct clean–changed comparison flagged **5/10**. The automated policy evaluates individual features. The Evidently dashboard also shows its separate 50% aggregate threshold.

The paired replay triggered ranking degradation and prediction-score drift warnings. The NDCG@10 drop exceeded the 0.02 policy threshold, and normalized score distance reached **0.127934** against a 0.10 threshold. Service p95 stayed within the configured latency limits.

[Executed Notebook 03](../notebooks/03_deployment_and_inference_validation.ipynb) · [Person 4 input findings](https://github.com/hyiqinn-hhh/amazon-esci-mlops/blob/ced490489dba813e241996504cb30fd46eb82542/artifacts/person4/findings.md)

## Video sequence

1. **Canvas #7.** Show the container and model version, a representative original query through the API, the saved full original test NDCG@10 and the matching clean monitoring view.
2. **Canvas #9.** Show the two changed fields for the same representative query. Call the same endpoint, then show the full changed test score, its difference from the original score and the corresponding Evidently result.
3. Credit Person 1 for the data and shared evaluator, Person 2 for the training and model registration, Person 3 for the deployment and API replays, and Person 4 for the changed data and monitoring.

The local recording is `artifacts/person3/esci-deployment-demo.mp4`. Both sections use actual `/rerank` responses for query `57996` and the corresponding Evidently report views. The full test scores come from the full API replays.

[Project repository](https://github.com/hyiqinn-hhh/amazon-esci-mlops) · [Canvas assignment](https://canvas.uchicago.edu/courses/73402/assignments/907456)
