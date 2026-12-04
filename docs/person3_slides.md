# Person 3 deployment and inference validation

## Slide 1  From the registered model to a running API

- Docker image with Python 3.13 and Java 17. FastAPI loads the registered MLflow model `esci-relevance-ranker` v1.0.0 when the service starts.
- Show the serving flow: **search query and candidates → Person 1 text preparation → registered GBM → ranked products and request log**.
- Show `GET /health` returning the version, then a real `POST /rerank` response with the top products, relevance scores, request ID and latency.
- Person 3 contribution: container packaging, single-query and batch endpoints, parity tests, and full clean and changed API replay using the shared evaluator.

## Slide 2  Original and changed test results

Use the executed tables in [Notebook 03](../notebooks/03_deployment_and_inference_validation.ipynb). Both runs cover the same query–product pairs and use the same model and order of batching. Label the latency as **milliseconds per HTTP batch**. The validation check of 0.7147 is the model handoff benchmark. The original and changed test scores belong in the final comparison table.

Person 4 supplies the title and description perturbation details, the clean report and the changed report. Add the dashboard view that shows which input metrics changed and which alerts fired. Show any threshold and the training reference used.

## Video sequence

1. **Canvas #7.** Show the container and model version, a representative original query through the API, the saved full original test NDCG@10 and the matching clean monitoring view.
2. **Canvas #9.** Show the two changed fields for the same representative query. Call the same endpoint, then show the full changed test score, its difference from the original score and the corresponding Evidently result.
3. Credit Person 1 for the data and shared evaluator, Person 2 for the training and model registration, Person 3 for the deployment and API replays, and Person 4 for the changed data and monitoring.

[Project repository](https://github.com/hyiqinn-hhh/amazon-esci-mlops) · [Canvas assignment](https://canvas.uchicago.edu/courses/73402/assignments/907456)
