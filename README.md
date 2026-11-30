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

Collaborator invitations have been sent to @RuiGong01, @zhongjiaying, and @CiiiW; recipients must accept their invitations. Each person works on their own branch, commits using their own GitHub-linked email, and opens a pull request for review. GitHub contributor credit appears when their authored commits are merged into main; collaborator access alone does not create contribution credit.

## Delivery checklist

- [x] EDA, label counts, missing values, query/candidate counts, text lengths.
- [x] Reproducible query-grouped validation split and NDCG@10 evaluator.
- [ ] Training pipeline and explicit automated model search results.
- [ ] Selected model registered and deployed for inference.
- [ ] Monitoring reports/dashboard with training/validation reference data.
- [ ] Clean test API predictions, metric, and monitoring evidence.
- [ ] Separate changed test copy modifying product_title and product_description with a fixed seed, preserving labels and IDs.
- [ ] Changed test API predictions, metric, and monitoring comparison using the same model.
- [ ] Presentation with GitHub link, member contributions, and video demo of steps #7 and #9.

Status: Person 1 data preparation, EDA, reproducible split export, and shared evaluation are implemented. Dataset/metric presentation content is in the notebook; a presentation deck is still to be assembled. Model training, serving, and monitoring belong to the remaining work.


## Person 1 notebook

Open `notebooks/01_eda_and_data_preparation.ipynb` in VS Code. It contains executed EDA, findings in Markdown cells, query-grouped splitting, preprocessing, and metric examples.

Install `requirements-person1.txt` in a Python 3.11 environment to rerun it. Place the three dataset files from the [dataset release](https://github.com/hyiqinn-hhh/amazon-esci-mlops/releases/tag/dataset-v1) in `data/raw/`. Large raw and prepared datasets stay local. Run all cells in order, including the export cell in Section 7.1, to create the processed files. The notebook verifies each saved file before replacing an existing copy. A fresh clone contains no processed datasets. Download the ready-to-use [processed datasets from processed-v1](https://github.com/hyiqinn-hhh/amazon-esci-mlops/releases/tag/processed-v1) into `data/processed/`, or reproduce them by running the notebook.

Use the training file as the monitoring reference. Local prepared files: `data/processed/train.parquet`, `validation.parquet`, and `test.parquet`. Training/validation/test contain 335,658 / 83,995 / 181,701 pairs, respectively.

## Shared evaluation and data contract

`src/evaluation/ranking.py` provides `evaluate_predictions(truth, predictions, k=10)`, returning summary metrics and a per-query table. Truth needs query_id, product_id, product_locale, esci_label; predictions need the same three IDs plus score. Larger scores mean greater relevance. Candidate keys must match exactly, with no duplicates or nonfinite scores.

NDCG@10 uses linear gains E=1, S=0.1, C=0.01, I=0; ties break by product ID; zero-IDCG queries score zero; queries receive equal weight. Run evaluator tests with `python -m unittest discover -s tests -v`.

For the clean title-only baseline, use `query_text` with `product_title_clean`. For the enriched candidate, use `query_text` with `product_text`. Choose between them using validation NDCG@10 and use that representation consistently in training and serving. The legacy `product_title_text` and `product_description_text` fields only normalize whitespace and may retain HTML; they are kept for comparison, not recommended as the HTML-cleaned inputs. Original text, missingness indicators, character lengths, IDs, labels, gains, official split and project_split are retained. Never use labels, gains, IDs or split flags as model predictors. For corrupted inputs, regenerate cleaned text and length/missingness fields after changing the original fields.

## Product-text improvements

Section 5.8 of the notebook cleans recognizable HTML tags, decodes HTML entities, and normalizes whitespace in product metadata while preserving original text and query wording. It adds `*_clean`, `*_clean_missing`, and `*_clean_length` fields.

`product_text` contains the title, description when available (otherwise bullet points), and available brand/color. `product_text_source` records description/bullet_points/metadata_only/title_only; `product_text_length` measures characters. Compare this enriched input against the query/title baseline on validation before choosing it for training.

The conflicting-label audit checks identical normalized query and enriched product text with different labels in the development pool. It flags examples for review and does not change benchmark labels or remove candidates. Rebuild all cleaned and enriched fields after changing raw test features for the later corruption experiment.
