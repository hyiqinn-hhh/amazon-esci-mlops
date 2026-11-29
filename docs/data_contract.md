# Data and evaluation handoff

Run `python scripts/download_data.py`, then run every cell in `notebooks/01_eda_and_data_preparation.ipynb`.

## Files

- data/processed/train.parquet: model training and monitoring reference.
- data/processed/validation.parquet: algorithm/configuration selection only.
- data/processed/test.parquet: final clean and changed deployed-inference experiments only.
- data/processed/monitoring_reference.parquet: same training rows, provided for the monitoring owner.
- reports/split_manifest.csv: stable example-to-split assignments, committed for reproducibility.
- reports/data_metadata.json: source hashes, seed, versions, split counts, manifest hash.

## Schema

Keys: example_id identifies a row; (query_id, product_id, product_locale) identifies a candidate. Each query must retain its complete candidate set. Original split is train/test; project_split is train/validation/test.

Predictors: query_text, product_title_text, product_description_text. Original query, product_title, product_description are retained, together with optional product_bullet_point, product_brand, product_color. Cleaned fields fill null with empty string and collapse whitespace. No lowercasing or stop-word removal. *_missing means null or blank original text; *_length is cleaned character count.

Outcome: esci_label. gain is the fixed mapping E=1/S=0.1/C=0.01/I=0. Never feed labels/gain, row IDs, or split flags to the model. Optional metadata and derived text indicators require an explicit feature decision from the training owner.

For changed data, modify raw title and description and RECOMPUTE cleaned text, missingness, and lengths. Preserve IDs, labels, candidate sets, and query text. Score both experiments with the same deployed model.

## Evaluator

```python
from src.evaluation.ranking import evaluate_predictions
summary, per_query = evaluate_predictions(truth, predictions, k=10)
```

Truth needs query_id/product_id/product_locale/esci_label. Predictions need query_id/product_id/product_locale/score. Larger score means more relevant. Keys must match exactly; duplicates, nonfinite values, missing and extra candidates fail. Tie break is ascending product ID. Linear gains and logarithmic discounts; macro mean over queries; zero-IDCG queries score zero and are counted. This project's cutoff is 10, not a claim of exact competition leaderboard equivalence.

Person 2 owns AutoML and model selection. Person 3 owns deployed inference. Person 4 owns monitoring and corrupted test experiments. This contribution includes no test-set model score.
