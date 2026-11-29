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

Status: Person 1 data preparation, EDA, split exports, and shared evaluation are complete. Model training, serving, and monitoring belong to the remaining work.


## Person 1: run the notebook

```bash
python -m pip install -r requirements-person1.txt
python scripts/download_data.py
python -m unittest discover -s tests -v
```

Open `notebooks/01_eda_and_data_preparation.ipynb` in VS Code, select a Python environment with these packages, and choose **Run All**. The committed notebook contains executed outputs. Exact execution versions are saved in `reports/data_metadata.json` and `requirements-person1-lock.txt` (Python 3.11). The notebook supports running from the repository root or `notebooks/`.

Prepared files are written to `data/processed/`: train, validation, test, and a training-only monitoring reference. These files and the original downloads are excluded from Git; every teammate can recreate them using the pinned download and notebook. Original full data also remains available in the dataset-v1 GitHub release.

Read `docs/data_contract.md` for the schema and evaluation interface. `reports/person1_findings.md` contains measured findings and Person 1 presentation notes. Figures are in `reports/figures/`. No trained model or deployed-test performance is claimed in this contribution.
