"""Generate input-only Evidently reports from full, paired datasets.

No labels, model fitting or predictions are used. Numeric normalized Wasserstein
distance and categorical Jensen-Shannon distance use a fixed 0.1 threshold;
these are descriptive engineering defaults, not calibrated production alerts.
"""

import argparse
import html
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.monitoring.dataset import rebuild_fields, sha256
from src.serving.preprocess import PRODUCT_FIELDS
from src.training.features import tokenize

NUMERIC = ["query_length", "product_title_clean_length", "product_description_clean_length",
           "product_text_length", "query_term_coverage", "jaccard", "all_query_terms_matched"]
CATEGORICAL = ["title_missing", "description_missing", "product_text_source"]
THRESHOLD = 0.1


def monitoring_features(raw):
    """Recompute from raw text; never trust possibly stale derived fields."""
    prepared = rebuild_fields(raw)
    lexical = []
    for query, product in zip(prepared.query_text, prepared.product_text):
        q, p = set(tokenize(query)), set(tokenize(product))
        shared = len(q & p)
        lexical.append((shared / len(q) if q else 0.0,
                        shared / len(q | p) if q | p else 0.0,
                        float(bool(q) and shared == len(q))))
    result = prepared[NUMERIC[:4]].astype(float).copy()
    result[NUMERIC[4:]] = np.asarray(lexical, dtype=float).reshape(-1, 3)
    result["title_missing"] = np.where(prepared.product_title_clean_missing, "missing", "present")
    result["description_missing"] = np.where(prepared.product_description_clean_missing, "missing", "present")
    result["product_text_source"] = prepared.product_text_source
    if not np.isfinite(result[NUMERIC].to_numpy()).all():
        raise ValueError("Nonfinite monitoring features")
    return result


def read_features(path):
    """Bound raw-text memory while retaining all candidate pairs in reports."""
    batches = pq.ParquetFile(path).iter_batches(batch_size=10000, columns=["query", *PRODUCT_FIELDS])
    frames = [monitoring_features(batch.to_pandas()) for batch in batches]
    if not frames:
        raise ValueError(f"Empty input: {path}")
    return pd.concat(frames, ignore_index=True)


def profile(frame):
    return {
        "pairs": len(frame),
        "title_missing_rate": float(frame.title_missing.eq("missing").mean()),
        "description_missing_rate": float(frame.description_missing.eq("missing").mean()),
        "numeric": {c: {"mean": float(frame[c].mean()), "median": float(frame[c].median()),
                        "p95": float(frame[c].quantile(.95))} for c in NUMERIC},
        "text_source_share": {str(k): float(v) for k, v in frame.product_text_source.value_counts(normalize=True).items()},
    }


def compare_features(reference, current, threshold=THRESHOLD):
    """Compute Evidently distances without exporting presentation artifacts."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    definition = DataDefinition(numerical_columns=NUMERIC, categorical_columns=CATEGORICAL)
    snapshot = Report([DataDriftPreset(
        num_method="wasserstein", num_threshold=threshold,
        cat_method="jensenshannon", cat_threshold=threshold, drift_share=0.5,
    )]).run(
        current_data=Dataset.from_pandas(current, data_definition=definition),
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
    )
    payload = json.loads(snapshot.json())
    rows = []
    for metric in payload["metrics"]:
        config = metric["config"]
        if config["type"].endswith(":ValueDrift"):
            rows.append({"feature": config["column"], "method": config["method"],
                         "distance": float(metric["value"]), "threshold": threshold,
                         "drift_detected": bool(metric["value"] >= threshold)})
    if {r["feature"] for r in rows} != set(NUMERIC + CATEGORICAL):
        raise ValueError("Evidently omitted monitoring features")
    return snapshot, payload, rows


def run_comparison(reference, current, stem):
    snapshot, payload, rows = compare_features(reference, current)
    snapshot.save_html(str(stem.with_suffix(".html")))
    stem.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    return rows


def write_overview(summary, out):
    profiles = summary["profiles"]
    headline = []
    for name, p in profiles.items():
        headline.append({"Dataset": name, "Candidate pairs": p["pairs"],
                         "Description missing (%)": round(p["description_missing_rate"] * 100, 2),
                         "Mean query coverage": round(p["numeric"]["query_term_coverage"]["mean"], 4),
                         "Bullet fallback (%)": round(p["text_source_share"].get("bullet_points", 0) * 100, 2)})
    headline = pd.DataFrame(headline)
    headline.to_csv(out / "input_summary.csv", index=False)
    sections = []
    for name, rows in summary["comparisons"].items():
        table = pd.DataFrame(rows)
        table.to_csv(out / f"{name}.csv", index=False)
        detected = table.loc[table.drift_detected, "feature"].tolist()
        sections.append(f'<h2>{html.escape(name.replace("_", " "))}</h2>'
                        f'<p>{len(detected)} / {len(table)} monitored features exceed the fixed distance threshold. '
                        f'<a href="{name}.html">Open Evidently report</a></p>' + table.to_html(index=False, float_format=lambda v: f"{v:.4f}"))
    page = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>ESCI input monitoring</title>
<style>body{font:16px/1.6 system-ui,sans-serif;max-width:1100px;margin:48px auto;padding:0 24px;color:#17263b;background:#f8fafc}h1{font-size:36px}h2{margin-top:40px}table{border-collapse:collapse;width:100%;background:white;font-size:14px}td,th{padding:10px 12px;border-bottom:1px solid #dce3ed;text-align:left}th{background:#edf2f8}a{color:#175bbc}.note{padding:18px;background:#e9f0fc;border-left:4px solid #3469b4}</style>
<h1>Amazon ESCI · Input monitoring</h1>
<p>Person 4 · Reproducible title corruption and description removal · Configuration recorded in the dataset manifest</p>
<div class="note">Input-only evidence. API prediction scores, NDCG@10 and request latency are pending Person 3's paired replays. No model-performance claim is made here.</div>
<h2>Full dataset profiles</h2>""" + headline.to_html(index=False) + """
<p>All candidate pairs are included; repeated products are weighted by their occurrences. The changed set preserves queries, candidates and original labels. Title donor selection uses no labels. Description removal may fall back to bullet points.</p>
<p>Numeric: normalized Wasserstein distance; categorical: Jensen–Shannon distance. Both flag at ≥ 0.1, fixed before test reporting. These are distance thresholds, not p-values or production-calibrated alerts. Correlated features are not independent evidence; inspect each feature rather than only a global drift flag.</p>
""" + "".join(sections) + """
<h2>Interpretation limits</h2><p>Clean test data can naturally differ from training. Use the paired clean-versus-changed comparison to isolate the added input perturbation. Unchanged marginal distributions do not prove unchanged query-product relevance. Synthetic metadata corruption does not demonstrate concept drift, and detection does not establish an NDCG decrease.</p></html>"""
    (out / "index.html").write_text(page)


def archive_reports(out):
    """Bundle complete HTML/JSON/CSV evidence for teammates without Evidently."""
    destination = out.with_suffix(".zip")
    if destination.exists():
        raise FileExistsError(destination)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(out.iterdir()):
            if path.is_file():
                archive.write(path, arcname=f"reports/{path.name}")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.parquet"))
    parser.add_argument("--clean", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--changed", type=Path, default=Path("data/processed/test_changed.parquet"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/person4/reports"))
    args = parser.parse_args()
    if args.out.exists() or args.out.with_suffix(".zip").exists():
        raise FileExistsError("Use a new report directory to retain previous evidence")
    # Recheck paired identities and raw changes before accepting an external copy.
    from src.serving.replay import read_input, check_changed
    check_changed(read_input(args.clean), read_input(args.changed))
    args.out.mkdir(parents=True)
    paths = {"train": args.reference, "clean": args.clean, "changed": args.changed}
    frames = {}
    for name, path in paths.items():
        frames[name] = read_features(path)
        print(f"Prepared {name}: {len(frames[name]):,} pairs", flush=True)
    summary = {
        "scope": "input-only; API predictions, ranking metrics and request latency pending",
        "threshold": THRESHOLD, "threshold_policy": "fixed engineering defaults, not tuned on test results",
        "unit": "candidate pair, full datasets without subsampling",
        "inputs": {name: {"path": str(path), "sha256": sha256(path)} for name, path in paths.items()},
        "profiles": {name: profile(frame) for name, frame in frames.items()}, "comparisons": {},
    }
    for reference, current in [("train", "clean"), ("train", "changed"), ("clean", "changed")]:
        name = f"{reference}_vs_{current}"
        summary["comparisons"][name] = run_comparison(frames[reference], frames[current], args.out / name)
        print(f"Saved {name}", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    write_overview(summary, args.out)
    print(f"Shareable archive: {archive_reports(args.out)}")
    print(f"Open {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
