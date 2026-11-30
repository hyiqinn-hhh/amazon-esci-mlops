# Prepared datasets

Download the actual files from the [processed-v1 release](https://github.com/hyiqinn-hhh/amazon-esci-mlops/releases/tag/processed-v1) and place them in this folder:

- [train.parquet](https://github.com/hyiqinn-hhh/amazon-esci-mlops/releases/download/processed-v1/train.parquet) — model fitting and monitoring reference.
- [validation.parquet](https://github.com/hyiqinn-hhh/amazon-esci-mlops/releases/download/processed-v1/validation.parquet) — model and text-representation selection.
- [test.parquet](https://github.com/hyiqinn-hhh/amazon-esci-mlops/releases/download/processed-v1/test.parquet) — final deployed-model experiments.

Each file contains original metadata, cleaned metadata, enriched product text, IDs, labels, and split assignments. Large binary files are stored as release assets. To reproduce them, run the notebook through Section 7.1.
