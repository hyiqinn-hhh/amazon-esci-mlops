# Prepared datasets

The actual `train.parquet`, `validation.parquet`, and `test.parquet` files are tracked in this folder using Git LFS. Run `git lfs pull` after cloning to download their contents.

- `train.parquet`: 335,658 pairs; model fitting and monitoring reference.
- `validation.parquet`: 83,995 pairs; model and text-representation selection.
- `test.parquet`: 181,701 pairs; final deployed-model experiments.

Each file has 46 columns, including original metadata, cleaned fields, enriched product text, IDs, labels, and split assignments. Run the notebook through Section 7.1 to reproduce them.
