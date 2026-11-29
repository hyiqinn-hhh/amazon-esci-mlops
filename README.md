# Amazon ESCI MLOps Group Project

Product search relevance ranking using Prefect, MLflow, Docker/FastAPI, and Evidently.

## Dataset

Official source: https://github.com/amazon-science/esci-data

The original dataset files are available in this repository's **Releases → dataset-v1**. Download examples.parquet, products.parquet, and sources.csv using their full shopping_queries_dataset_* filenames. These are the unmodified multilingual source files. For our English Task 1 project, filter examples to small_version == 1 and product_locale == 'us'. Join products on both product_id and product_locale. Preserve the official split column; create a query-grouped validation set only from training data.

Source revision: 7916cdf6ab75a462e77f20ab40428a10923998d5. Original dataset license and notice accompany the release. Full data is stored as release assets to keep large binary files out of code history.

Primary metric: query-averaged NDCG@10. Document relevance gains and tie handling before implementation. Never tune using held-out test results.

## Team responsibilities

| Member | Account | Ownership |
| --- | --- | --- |
| Person 1 | @hyiqinn-hhh | Dataset, EDA, train/validation/test preparation, shared evaluator, dataset/metric slides |
| Person 2 | To be added | Prefect pipeline, AutoML search, MLflow tracking/registry, training slides |
| Person 3 | To be added | Docker/FastAPI deployment, clean and changed inference validation, video demo |
| Person 4 | To be added | Evidently monitoring, reproducible title/description corruption, drift comparisons |

## Collaboration

Teammates will be invited as collaborators once their usernames are supplied. Each person works on their own branch, commits using their own GitHub-linked email, and opens a pull request for review. GitHub contributor credit appears when their authored commits are merged into main; collaborator access alone does not create contribution credit.

## Delivery checklist

- [ ] EDA, label counts, missing values, query/candidate counts, text lengths.
- [ ] Reproducible query-grouped validation split and NDCG@10 evaluator.
- [ ] Training pipeline and explicit automated model search results.
- [ ] Selected model registered and deployed for inference.
- [ ] Monitoring reports/dashboard with training/validation reference data.
- [ ] Clean test API predictions, metric, and monitoring evidence.
- [ ] Separate changed test copy modifying product_title and product_description with a fixed seed, preserving labels and IDs.
- [ ] Changed test API predictions, metric, and monitoring comparison using the same model.
- [ ] Presentation with GitHub link, member contributions, and video demo of steps #7 and #9.

Status: Repository and dataset setup. Model training, serving, and monitoring are not yet implemented.
