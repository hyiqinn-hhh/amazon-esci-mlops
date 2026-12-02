"""Read pipeline results back out of MLflow and plot them for the deck.

The notebook that produces presentation figures stays thin by importing these
functions: loading and plotting live in version-controlled, reviewable code,
and the notebook holds narrative plus a handful of calls. Figures are rebuilt
from logged MLflow artifacts rather than by retraining, so regenerating the
deck costs seconds instead of the pipeline's full runtime.

Colour follows one rule per job. Magnitude comparisons (leaderboard RMSE,
variable importance) use a single blue ramp, light to dark. Where series have
*identity* rather than magnitude -- our model against its baselines, or the
two product-text representations -- the first three slots of a
colourblind-safe categorical palette are used in fixed order; they clear the
all-pairs CVD and normal-vision separation gates. Several of those hues sit
below 3:1 against a white surface, so every mark carries a visible value
label rather than relying on colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Categorical slots 1-3, validated all-pairs in light mode.
BLUE = "#257de0"
ORANGE = "#f47230"
AQUA = "#00b894"
CATEGORICAL = (BLUE, ORANGE, AQUA)

# Single-hue sequential ramp for magnitude, light to dark.
SEQUENTIAL = ("#9dc8f7", "#6aabf1", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac")

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e4e4e4"
NEUTRAL = "#9c9c9c"

SEARCH_ARTIFACTS = (
    "leaderboard.csv",
    "ndcg_ranking.csv",
    "baselines.csv",
    "variable_importance.csv",
)


def apply_style() -> None:
    """Recessive axes and grid, so the marks carry the chart."""
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 140,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlecolor": TEXT_PRIMARY,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "font.size": 10,
        }
    )


# -- loading ---------------------------------------------------------------


def load_search_results(
    experiment: str = "esci-relevance-ranking",
    tracking_uri: str = "sqlite:///mlflow.db",
) -> dict[str, dict[str, pd.DataFrame]]:
    """Return ``{text_field: {artifact_stem: DataFrame}}`` for each search run.

    Reads the CSVs the pipeline logged, so figures never depend on a live H2O
    cluster or on retraining.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        raise ValueError(f"No MLflow experiment named {experiment!r}")

    runs = client.search_runs(
        [exp.experiment_id],
        filter_string="tags.stage = 'automl-search'",
        order_by=["attributes.start_time ASC"],
    )
    if not runs:
        raise ValueError(f"No automl-search runs in experiment {experiment!r}")

    out: dict[str, dict[str, pd.DataFrame]] = {}
    for run in runs:
        text_field = run.data.tags.get("text_field", run.info.run_id)
        tables: dict[str, pd.DataFrame] = {}
        for filename in SEARCH_ARTIFACTS:
            try:
                local = mlflow.artifacts.download_artifacts(
                    run_id=run.info.run_id, artifact_path=filename
                )
            except Exception:  # noqa: BLE001 - varimp is absent for some families
                continue
            tables[Path(filename).stem] = pd.read_csv(local)
        tables["_metrics"] = pd.DataFrame([run.data.metrics])
        out[text_field] = tables
    return out


# -- figures ---------------------------------------------------------------


def _label_bars(ax, bars, values, fmt="{:.4f}", pad=0.004) -> None:
    """Direct value labels. Required: some palette hues are under 3:1."""
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_width() + pad,
            bar.get_y() + bar.get_height() / 2,
            fmt.format(value),
            va="center",
            ha="left",
            fontsize=8.5,
            color=TEXT_SECONDARY,
        )


def plot_leaderboard(leaderboard: pd.DataFrame, ax=None, top_n: int = 12):
    """AutoML leaderboard by RMSE.

    A dot plot, not bars. RMSE spans a few thousandths across the whole
    leaderboard, so bars would either start at zero and be indistinguishable
    or start partway and exaggerate the gaps. Dots encode position, for which
    a truncated axis is honest. Identity comes from the axis labels, so a
    single hue is enough.
    """
    from src.training.automl import model_family

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 0.38 * min(top_n, len(leaderboard)) + 1.4))

    table = leaderboard.head(top_n).reset_index(drop=True)
    labels = [f"{rank}.  {model_family(m)}"
              for rank, m in enumerate(table.model_id, start=1)]
    positions = list(range(len(table)))[::-1]

    ax.hlines(positions, table.rmse.min(), table.rmse, color=GRID, linewidth=1.4,
              zorder=1)
    ax.scatter(table.rmse, positions, s=70, color=BLUE, zorder=3,
               edgecolor="white", linewidth=1.2)
    for pos, value in zip(positions, table.rmse):
        ax.text(value, pos + 0.32, f"{value:.4f}", ha="center", va="bottom",
                fontsize=8, color=TEXT_SECONDARY)

    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel("RMSE on gain (lower is better)")
    ax.set_title("H2O AutoML leaderboard")
    span = table.rmse.max() - table.rmse.min()
    ax.set_xlim(table.rmse.min() - span * 0.18, table.rmse.max() + span * 0.18)
    ax.set_ylim(-0.9, len(table) - 0.2)
    ax.grid(axis="x", alpha=0.7)
    ax.set_axisbelow(True)
    return ax


def plot_rank_comparison(ndcg_table: pd.DataFrame, ax=None):
    """Do RMSE order and NDCG@10 order agree?

    A slope chart, because the question is about *rank movement* between two
    orderings, not about the magnitude of either metric.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.8, 0.45 * len(ndcg_table) + 1.5))

    # Every top model here is usually the same family, so the family name
    # alone cannot identify a line. Tag each with its H2O model id suffix.
    def short(row) -> str:
        suffix = str(row.get("model_id", "")).replace("_AutoML", "")
        tail = suffix.split("_")[1] if "_" in suffix else ""
        return f"{row['family']}_{tail}" if tail else str(row["family"])

    for _, row in ndcg_table.iterrows():
        moved = row["rmse_rank"] != row["ndcg_rank"]
        ax.plot(
            [0, 1],
            [-row["rmse_rank"], -row["ndcg_rank"]],
            color=ORANGE if moved else NEUTRAL,
            linewidth=2.2 if moved else 1.4,
            marker="o",
            markersize=8,
            zorder=3 if moved else 2,
        )
        ax.text(-0.04, -row["rmse_rank"], short(row), ha="right",
                va="center", fontsize=9, color=TEXT_PRIMARY)
        ax.text(1.04, -row["ndcg_rank"], f"{short(row)}   {row['ndcg@10']:.4f}",
                ha="left", va="center", fontsize=9, color=TEXT_PRIMARY)

    ax.set_xlim(-0.75, 2.05)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["ranked by RMSE\n(AutoML leaderboard)",
                        "ranked by NDCG@10\n(project metric)"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Does the AutoML ordering survive the real metric?")
    return ax


def plot_vs_baselines(
    ndcg_table: pd.DataFrame, baselines: pd.DataFrame, ax=None
):
    """Selected model against every reference point, with the random floor.

    Quoting NDCG@10 without the random floor overstates the result: candidate
    lists are pre-filtered, so a random ranking already scores well above zero.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 3.2))

    best = ndcg_table.iloc[0]
    rows = [(f"AutoML winner ({best['family']})", float(best["ndcg@10"]), True)]
    rows += [
        (str(r["name"]), float(r["ndcg@10"]), False) for _, r in baselines.iterrows()
    ]
    rows.sort(key=lambda r: r[1])

    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    colors = [BLUE if r[2] else NEUTRAL for r in rows]

    bars = ax.barh(labels, values, color=colors, height=0.62)
    _label_bars(ax, bars, values)

    floor = next((v for n, v, _ in rows if n == "random"), None)
    if floor is not None:
        ax.axvline(floor, color=ORANGE, linewidth=1.5, linestyle="--", zorder=1)
        ax.text(floor, -0.75, "random floor", color=ORANGE, fontsize=8.5,
                ha="center", va="top")

    ax.set_xlabel("Query-averaged NDCG@10 (higher is better)")
    ax.set_title("Selected model against its reference points")
    ax.set_xlim(0, max(values) * 1.16)
    ax.set_ylim(-1.1, len(rows) - 0.4)
    ax.grid(axis="x", alpha=0.7)
    ax.set_axisbelow(True)
    return ax


def plot_variable_importance(varimp: pd.DataFrame, ax=None, top_n: int = 15):
    """Which features the winner leans on -- magnitude, so one hue.

    The drift experiment is only meaningful if query-product text similarity
    dominates; this figure is the evidence, not an assumption.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 0.33 * top_n + 1.3))

    table = varimp.head(top_n).iloc[::-1].reset_index(drop=True)
    column = "percentage" if "percentage" in table.columns else "scaled_importance"
    shades = [SEQUENTIAL[min(i * len(SEQUENTIAL) // len(table), len(SEQUENTIAL) - 1)]
              for i in range(len(table))]

    bars = ax.barh(table.variable, table[column], color=shades, height=0.7)
    _label_bars(ax, bars, table[column].tolist(), fmt="{:.1%}"
                if column == "percentage" else "{:.3f}",
                pad=table[column].max() * 0.015)
    if column == "percentage":
        ax.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"{v:.0%}")
        )
        ax.set_xlabel("Share of total importance")
    else:
        ax.set_xlabel("Relative importance")
    ax.set_title("What the selected model actually uses")
    ax.set_xlim(0, table[column].max() * 1.18)
    ax.grid(axis="x", alpha=0.7)
    ax.set_axisbelow(True)
    return ax


def plot_accuracy_latency(baselines: pd.DataFrame, ndcg_table: pd.DataFrame, ax=None):
    """Accuracy against scoring cost -- the trade-off the proposal commits to.

    Colour follows the entity, not its rank: the registered model is blue, the
    pretrained cross-encoder it is measured against is orange, and the two
    trivial controls stay neutral. Cycling a categorical palette across all
    four would put the winner and the random control in the same hue.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7.6, 4.4))

    best = ndcg_table.iloc[0]
    points = [
        (f"AutoML winner ({best['family']})", float(best["ms_per_1k_rows"]),
         float(best["ndcg@10"]), BLUE),
    ]
    for _, row in baselines.iterrows():
        name = str(row["name"])
        color = ORANGE if name.startswith("cross_encoder") else NEUTRAL
        points.append(
            (name, float(row["ms_per_1k_rows"]), float(row["ndcg@10"]), color)
        )

    # A log axis cannot show zero, and the trivial scorers round to it. Park
    # them on a visible floor and say so on the axis label.
    floor = 0.05
    costs = [max(c, floor) for _, c, _, _ in points]
    right = max(costs)

    for (label, cost, score, color), x in zip(points, costs):
        ax.scatter(x, score, s=130, color=color, zorder=3,
                   edgecolor="white", linewidth=1.5)
        # Flip the label inward near the right edge so it cannot overflow.
        near_edge = x > right / 12
        ax.annotate(
            label,
            (x, score),
            textcoords="offset points",
            xytext=(-12, 8) if near_edge else (12, 8),
            ha="right" if near_edge else "left",
            fontsize=8.5,
            color=TEXT_PRIMARY,
        )
        ax.annotate(
            f"{score:.4f}  ·  {cost:,.0f} ms/1k" if cost >= 1 else f"{score:.4f}  ·  <1 ms/1k",
            (x, score),
            textcoords="offset points",
            xytext=(-12, -16) if near_edge else (12, -16),
            ha="right" if near_edge else "left",
            fontsize=7.5,
            color=TEXT_SECONDARY,
        )

    ax.set_xscale("log")
    ax.set_xlim(floor * 0.5, right * 4)
    scores = [s for _, _, s, _ in points]
    pad = (max(scores) - min(scores)) * 0.18 or 0.01
    ax.set_ylim(min(scores) - pad, max(scores) + pad * 0.8)
    ax.set_xlabel("Scoring cost, ms per 1,000 candidates "
                  "(log scale; sub-millisecond scorers shown at the left edge)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("Accuracy against inference cost")
    ax.grid(alpha=0.7)
    ax.set_axisbelow(True)
    return ax


def representation_table(results: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    """One row per product-text representation, for the selection decision."""
    rows = []
    for text_field, tables in results.items():
        ndcg = tables.get("ndcg_ranking")
        if ndcg is None or ndcg.empty:
            continue
        best = ndcg.iloc[0]
        rows.append(
            {
                "text_field": text_field,
                "best_family": best["family"],
                "ndcg@10": float(best["ndcg@10"]),
                "rmse_rank_of_winner": int(best["rmse_rank"]),
                "models_compared": len(tables.get("leaderboard", [])),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("ndcg@10", ascending=False)
        .reset_index(drop=True)
    )
