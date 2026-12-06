"""Create a complete changed test copy without changing labels or candidates.

Only original product_title and product_description are perturbed. All derived
text fields are rebuilt using Person 3's serving preparation (verified against
Person 1's saved inputs). No model, labels or evaluation results select changes.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.serving.preprocess import PRODUCT_FIELDS, SPACE, clean_product_text, prepare_candidates

KEY = ["query_id", "product_id", "product_locale"]
PRODUCT_KEY = ["product_locale", "product_id"]
RAW_COLUMNS = [*KEY, "query", *PRODUCT_FIELDS, "esci_label"]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rebuild_fields(raw):
    """Rebuild both legacy notebook fields and the serving input fields."""
    result = raw.copy()
    for name in ["query", *PRODUCT_FIELDS]:
        result[f"{name}_missing"] = raw[name].fillna("").str.strip().eq("")
    for name in ["query", "product_title", "product_description"]:
        text = raw[name].fillna("").str.replace(SPACE, " ", regex=True).str.strip()
        result[f"{name}_text"] = text
        result[f"{name}_length"] = text.str.len()
    prepared = prepare_candidates(raw)
    for column in prepared:
        result[column] = prepared[column]
    result["product_text_source"] = np.select(
        [prepared.product_description_clean.ne(""), prepared.product_bullet_point_clean.ne(""),
         prepared.product_brand_clean.ne("") | prepared.product_color_clean.ne("")],
        ["description", "bullet_points", "metadata_only"], default="title_only",
    )
    return result


def validate_pair(clean, changed):
    """Validate the full identity, untouched raw fields and rebuilt metadata."""
    for frame in [clean, changed]:
        if frame.empty or frame[KEY + ["query", "esci_label"]].isna().any().any():
            raise ValueError("Missing keys/query/labels or empty dataset")
        if frame.duplicated(KEY).any() or not frame.esci_label.isin(["E", "S", "C", "I"]).all():
            raise ValueError("Duplicate candidates or invalid labels")
    left = clean.sort_values(KEY).reset_index(drop=True)
    right = changed.sort_values(KEY).reset_index(drop=True)
    immutable = [*KEY, "query", "esci_label", "product_bullet_point", "product_brand", "product_color"]
    immutable += [c for c in ["example_id", "split", "project_split", "gain", "small_version", "large_version"] if c in clean]
    pd.testing.assert_frame_equal(left[immutable], right[immutable])
    rebuilt = rebuild_fields(right)
    derived = [c for c in rebuilt if c not in RAW_COLUMNS and c not in immutable]
    pd.testing.assert_frame_equal(right[derived], rebuilt[derived])
    counts = {}
    for field in ["product_title", "product_description"]:
        before = left[field].map(clean_product_text)
        after = right[field].map(clean_product_text)
        counts[field] = {
            "raw_changed_pairs": int(left[field].fillna("").ne(right[field].fillna("")).sum()),
            "clean_changed_pairs": int(before.ne(after).sum()),
        }
        if not counts[field]["clean_changed_pairs"]:
            raise ValueError(f"No effective change to {field}")
    return counts


def corrupt(frame, seed=42, title_fraction=0.30, description_fraction=0.50):
    """Sample sorted unique products; choose different cleaned title donors.

Fractions have different denominators: all unique products for title changes,
products with nonempty cleaned descriptions for description removal. Selection
uses independent RNG streams, is invariant to input row order, and applies to
all occurrences of the selected product. Counts use floor(fraction * eligible).
"""
    for value in [title_fraction, description_fraction]:
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError("Fractions must be in (0, 1]")
    if frame[KEY].isna().any().any() or frame.duplicated(KEY).any():
        raise ValueError("Missing or duplicate candidate keys")
    products = frame[PRODUCT_KEY + list(PRODUCT_FIELDS)].drop_duplicates()
    if products.duplicated(PRODUCT_KEY).any():
        raise ValueError("A product has inconsistent raw metadata across queries")
    products = products.sort_values(PRODUCT_KEY).reset_index(drop=True)
    titles = products.product_title.map(clean_product_text)
    descriptions = products.product_description.map(clean_product_text)
    if titles.eq("").any():
        raise ValueError("Expected nonempty original cleaned titles")
    donors = products.assign(clean_title=titles).drop_duplicates("clean_title").sort_values("clean_title")
    if len(donors) < 2:
        raise ValueError("Need at least two distinct cleaned titles")
    title_rng, desc_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    title_n = int(len(products) * title_fraction)
    eligible = np.flatnonzero(descriptions.ne("").to_numpy())
    desc_n = int(len(eligible) * description_fraction)
    if min(title_n, desc_n) == 0:
        raise ValueError("Too few eligible products for the configured fractions")
    title_indices = np.sort(title_rng.choice(len(products), title_n, replace=False))
    desc_indices = np.sort(desc_rng.choice(eligible, desc_n, replace=False))
    donor_lookup = {text: i for i, text in enumerate(donors.clean_title)}
    own = np.array([donor_lookup[titles.iloc[i]] for i in title_indices])
    donor_indices = title_rng.integers(0, len(donors) - 1, size=title_n)
    donor_indices += donor_indices >= own  # skip the original cleaned title
    modified = products.copy()
    modified.loc[title_indices, "product_title"] = donors.iloc[donor_indices].product_title.to_numpy()
    modified.loc[desc_indices, "product_description"] = ""
    audit = products[PRODUCT_KEY].copy()
    audit["title_changed"] = False
    audit["description_removed"] = False
    audit.loc[title_indices, "title_changed"] = True
    audit.loc[desc_indices, "description_removed"] = True
    audit["original_title"] = products.product_title
    audit["changed_title"] = modified.product_title
    audit["description_clean_length_before"] = descriptions.str.len()
    audit = audit.loc[audit.title_changed | audit.description_removed].reset_index(drop=True)
    result = frame.drop(columns=["product_title", "product_description"]).merge(
        modified[PRODUCT_KEY + ["product_title", "product_description"]],
        on=PRODUCT_KEY, how="left", validate="many_to_one", sort=False,
    )
    result = rebuild_fields(result).loc[:, frame.columns].sort_values(KEY).reset_index(drop=True)
    counts = validate_pair(frame, result)
    metadata = {
        "seed": seed, "title_fraction_of_unique_products": title_fraction,
        "description_fraction_of_nonempty_products": description_fraction,
        "unique_products": len(products), "description_eligible_products": len(eligible),
        "title_changed_products": title_n, "description_removed_products": desc_n,
        "both_changed_products": int((audit.title_changed & audit.description_removed).sum()),
        "pairs": len(result), "queries": result.query_id.nunique(), "changes": counts,
        "rules": {"product_title": "Replace with a distinct cleaned title from the same input product catalog",
                  "product_description": "Empty string on sampled products with nonempty cleaned descriptions"},
        "selection_unit": "product_locale + product_id, applied consistently across queries",
        "interpretation": "Input metadata corruption with original relevance labels; not a concept-drift claim",
    }
    return result, audit, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/test_changed.parquet"))
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/person4/dataset_manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--title-fraction", type=float, default=0.30)
    parser.add_argument("--description-fraction", type=float, default=0.50)
    args = parser.parse_args()
    audit_path = args.output.with_name(args.output.stem + "_audit.parquet")
    if args.output.exists() or args.manifest.exists() or audit_path.exists():
        raise FileExistsError("Use new output/manifest paths; existing results are never overwritten")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Input and output must differ")
    frame = pd.read_parquet(args.input)
    changed, audit, metadata = corrupt(frame, args.seed, args.title_fraction, args.description_fraction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".parquet.part")
    changed.to_parquet(temporary, index=False, compression="zstd", row_group_size=10000)
    pd.testing.assert_frame_equal(changed, pd.read_parquet(temporary))
    temporary.replace(args.output)
    audit.to_parquet(audit_path, index=False, compression="zstd")
    metadata.update(input=str(args.input), output=str(args.output), audit=str(audit_path),
                    input_sha256=sha256(args.input), output_sha256=sha256(args.output),
                    audit_sha256=sha256(audit_path))
    metadata["implementation_sha256"] = {str(p): sha256(p) for p in [
        Path("src/monitoring/dataset.py"), Path("src/serving/preprocess.py")]}
    args.manifest.write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
