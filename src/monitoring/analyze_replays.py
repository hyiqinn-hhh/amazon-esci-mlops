r"""Validate clean/changed API evidence and export JSON/CSV calculations.

Example (from repository root, after Person 3 supplies both replay directories):
    python -m src.monitoring.analyze_replays \
        --clean artifacts/person3/clean --changed artifacts/person3/changed \
        --out artifacts/person4/replay_analysis

Default input references are the original and changed test Parquet files in
data/processed. Use --clean-input and --changed-input to analyze other complete
datasets. Missing evidence is an error; no synthetic fallback is generated.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.monitoring.outcome_metrics import compare_replays
from src.monitoring.replay_inputs import load_replay


def analyze(clean, changed, clean_input, changed_input, out):
    """Publish a result directory only after all validation and writes succeed."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Output already exists; choose a new directory: {out}")
    before = load_replay(clean, "clean", clean_input)
    after = load_replay(changed, "changed", changed_input)
    summary, tables = compare_replays(before, after)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temporary:
        stage = Path(temporary) / "result"
        stage.mkdir()
        (stage / "analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for name, table in tables.items():
            table.to_csv(stage / name, index=False)
        if out.exists():
            raise FileExistsError(f"Output appeared during analysis: {out}")
        stage.rename(out)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--changed", type=Path, required=True)
    parser.add_argument("--clean-input", type=Path, default=Path("data/processed/test.parquet"))
    parser.add_argument("--changed-input", type=Path, default=Path("data/processed/test_changed.parquet"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = analyze(args.clean, args.changed, args.clean_input, args.changed_input, args.out)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Replay analysis failed: {exc}\n")
    print(json.dumps({"validation_status": summary["validation_status"], "output": str(args.out),
                      "queries": summary["ranking"]["queries"], "pairs": summary["runs"]["clean"]["summary"]["pairs"]}))


if __name__ == "__main__":
    main()
