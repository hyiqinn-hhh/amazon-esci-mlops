"""Prefect flow: preprocess, search, evaluate, register.

Run the whole training pipeline with one command::

    python -m src.training.flow                      # full run
    python -m src.training.flow --sample-queries 500 # quick smoke run

The flow compares the two product-text representations Person 1 asks us to
choose between, runs an H2O AutoML search for each, re-ranks the resulting
leaderboards by the project metric, logs everything to MLflow, and registers
the winner under a semantic version.

Prefect earns its place here for three reasons rather than decoration. Each
stage becomes an individually observable unit with its own duration and
status, which is what "reproducible pipeline" means in practice. Reading a
parquet file and starting a JVM are the kinds of operations that fail
transiently, so those tasks retry. And a single ``@flow`` entry point means
the pipeline is one command for a teammate or a grader, not a notebook to be
executed cell by cell in the right order.

The held-out test split is never read here. It belongs to Person 3's
production validation, and selecting on it would invalidate that experiment.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.task_runners import ThreadPoolTaskRunner

from src.training import automl, evaluate, tracking
from src.training.features import TARGET, TEXT_FIELDS, QueryProductFeaturizer

DATA_DIR = Path("data/processed")
TRAIN_PATH = DATA_DIR / "train.parquet"
VALID_PATH = DATA_DIR / "validation.parquet"
HANDOFF_PATH = Path("artifacts/person3_handoff.json")


@task(retries=2, retry_delay_seconds=5)
def load_split(path: Path, sample_queries: int | None = None) -> pd.DataFrame:
    """Read a prepared split, optionally subsampling whole queries.

    Sampling is by ``query_id``, never by row: the evaluator requires a
    query's complete candidate list, and a partial list would both break it
    and distort NDCG@10.
    """
    logger = get_run_logger()
    frame = pd.read_parquet(path)
    if sample_queries is not None and sample_queries < frame.query_id.nunique():
        keep = (
            frame.query_id.drop_duplicates()
            .sample(sample_queries, random_state=42)
        )
        frame = frame[frame.query_id.isin(keep)].reset_index(drop=True)
    logger.info(
        "%s: %d rows, %d queries", path.name, len(frame), frame.query_id.nunique()
    )
    return frame


@task(retries=2, retry_delay_seconds=10)
def start_cluster(max_mem_size: str) -> str:
    """Start the H2O backend and report which JDK it was pinned to."""
    logger = get_run_logger()
    java_home = automl.find_java_home()
    automl.start_h2o(max_mem_size=max_mem_size)
    logger.info("H2O cluster up, java_home=%s", java_home)
    return java_home


@task
def build_features(
    train: pd.DataFrame, valid: pd.DataFrame, text_field: str
) -> tuple[QueryProductFeaturizer, pd.DataFrame, pd.DataFrame]:
    """Fit the featurizer on train only, then transform both splits."""
    logger = get_run_logger()
    featurizer = QueryProductFeaturizer(text_field=text_field).fit(train)
    train_features = featurizer.transform(train)
    valid_features = featurizer.transform(valid)
    logger.info(
        "%s: %d features, vocab=%d",
        text_field,
        train_features.shape[1],
        len(featurizer.word_vectorizer.vocabulary_),
    )
    return featurizer, train_features, valid_features


@task
def search_models(
    train: pd.DataFrame,
    train_features: pd.DataFrame,
    valid: pd.DataFrame,
    valid_features: pd.DataFrame,
    text_field: str,
    max_models: int,
    max_runtime_secs: int,
    seed: int,
):
    """Run one AutoML search against the query-grouped validation split."""
    logger = get_run_logger()
    result = automl.run_automl(
        train_features,
        train[TARGET].to_numpy(),
        valid_features,
        valid[TARGET].to_numpy(),
        text_field=text_field,
        max_models=max_models,
        max_runtime_secs=max_runtime_secs,
        seed=seed,
    )
    logger.info(
        "%s: %d models, RMSE leader %s",
        text_field,
        result.n_models,
        result.leader_id,
    )
    return result


@task
def score_baselines(
    valid: pd.DataFrame,
    valid_features: pd.DataFrame,
    text_field: str,
    *,
    with_cross_encoder: bool,
) -> pd.DataFrame:
    """Score the reference points the AutoML result must be read against."""
    logger = get_run_logger()
    results = [
        evaluate.random_baseline(valid),
        evaluate.bm25_baseline(valid, valid_features),
    ]
    if with_cross_encoder:
        results.append(
            evaluate.cross_encoder_baseline(valid, text_field=text_field)
        )
    table = evaluate.comparison_table(results)
    logger.info("baselines:\n%s", table.to_string(index=False))
    return table


@task
def rank_by_ndcg(
    result, valid: pd.DataFrame, valid_features: pd.DataFrame, top_n: int
) -> pd.DataFrame:
    """Re-score the top leaderboard models with the project metric."""
    logger = get_run_logger()
    table = evaluate.rank_leaderboard_by_ndcg(
        result.leaderboard, valid, valid_features, top_n=top_n
    )
    logger.info(
        "%s NDCG ranking:\n%s",
        result.text_field,
        table[["ndcg_rank", "rmse_rank", "family", "ndcg@10"]].to_string(index=False),
    )
    return table


@task
def record_search(result, ndcg_table: pd.DataFrame, baselines: pd.DataFrame) -> str:
    """Log one search to MLflow and return its run id."""
    return tracking.log_search_run(
        result=result,
        ndcg_table=ndcg_table,
        baselines=baselines,
        run_name=f"automl-{result.text_field}",
        tags={"text_field": result.text_field},
    )


@task
def register_winner(
    featurizer: QueryProductFeaturizer,
    ndcg_table: pd.DataFrame,
    baselines: pd.DataFrame,
    semver: str,
) -> dict:
    """Log and register the best model, and write Person 3's handoff file."""
    logger = get_run_logger()
    best = ndcg_table.iloc[0]
    model = automl.get_model(best["model_id"])

    metrics = {"ndcg@10": float(best["ndcg@10"])}
    for _, row in baselines.iterrows():
        metrics[f"baseline_{row['name']}_ndcg@10"] = float(row["ndcg@10"])

    logged = tracking.log_ranker_model(
        h2o_model=model,
        featurizer=featurizer,
        run_name=f"selected-{best['family']}-{featurizer.text_field}",
        metrics=metrics,
        params={
            "h2o_model_id": best["model_id"],
            "text_field": featurizer.text_field,
            "family": best["family"],
            "selected_by": "validation ndcg@10",
            "rmse_rank": int(best["rmse_rank"]),
        },
    )
    version, alias = tracking.register_semver(
        logged,
        semver=semver,
        extra_tags={"family": best["family"], "selected_by": "validation ndcg@10"},
    )
    tracking.write_deployment_handoff(logged, semver, alias, HANDOFF_PATH)
    logger.info(
        "registered %s version %s alias %s (NDCG@10 %.4f)",
        tracking.REGISTERED_MODEL_NAME,
        version.version,
        alias,
        logged.ndcg10,
    )
    return {
        "registry_version": version.version,
        "alias": alias,
        "semver": semver,
        "ndcg@10": logged.ndcg10,
        "family": best["family"],
        "text_field": featurizer.text_field,
        "handoff": str(HANDOFF_PATH),
    }


@flow(
    name="esci-training",
    description="Featurize, AutoML-search, evaluate and register the ESCI ranker.",
    task_runner=ThreadPoolTaskRunner(max_workers=1),
)
def training_pipeline(
    *,
    sample_queries: int | None = None,
    max_models: int = 12,
    max_runtime_secs: int = 900,
    top_n: int = 5,
    seed: int = 42,
    semver: str = "1.0.0",
    max_mem_size: str = "8G",
    with_cross_encoder: bool = True,
    experiment: str = tracking.DEFAULT_EXPERIMENT,
) -> dict:
    """Compare text representations, search models, register the winner.

    Tasks run on a single worker: H2O serializes work on one local cluster
    anyway, and concurrent searches would contend for the same JVM heap.
    """
    logger = get_run_logger()
    logger.info("MLflow tracking at %s", tracking.setup_mlflow(experiment))

    train = load_split(TRAIN_PATH, sample_queries)
    valid = load_split(VALID_PATH, sample_queries)
    start_cluster(max_mem_size)

    try:
        attempts = []
        for text_field in TEXT_FIELDS:
            featurizer, train_features, valid_features = build_features(
                train, valid, text_field
            )
            result = search_models(
                train,
                train_features,
                valid,
                valid_features,
                text_field,
                max_models,
                max_runtime_secs,
                seed,
            )
            baselines = score_baselines(
                valid,
                valid_features,
                text_field,
                with_cross_encoder=with_cross_encoder,
            )
            ndcg_table = rank_by_ndcg(result, valid, valid_features, top_n)
            record_search(result, ndcg_table, baselines)
            attempts.append((featurizer, ndcg_table, baselines))

        # Person 1's instruction: pick the representation on validation
        # NDCG@10, then use it consistently in training and serving.
        featurizer, ndcg_table, baselines = max(
            attempts, key=lambda a: float(a[1].iloc[0]["ndcg@10"])
        )
        logger.info("selected representation: %s", featurizer.text_field)
        return register_winner(featurizer, ndcg_table, baselines, semver)
    finally:
        automl.shutdown_h2o()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sample-queries",
        type=int,
        default=None,
        help="Subsample this many whole queries from each split (dev runs).",
    )
    parser.add_argument("--max-models", type=int, default=12)
    parser.add_argument("--max-runtime-secs", type=int, default=900)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--semver", default="1.0.0")
    parser.add_argument("--max-mem-size", default="8G")
    parser.add_argument("--experiment", default=tracking.DEFAULT_EXPERIMENT)
    parser.add_argument(
        "--no-cross-encoder",
        action="store_true",
        help="Skip the pretrained cross-encoder baseline (the slow one).",
    )
    args = parser.parse_args()

    summary = training_pipeline(
        sample_queries=args.sample_queries,
        max_models=args.max_models,
        max_runtime_secs=args.max_runtime_secs,
        top_n=args.top_n,
        seed=args.seed,
        semver=args.semver,
        max_mem_size=args.max_mem_size,
        with_cross_encoder=not args.no_cross_encoder,
        experiment=args.experiment,
    )
    print("\n=== pipeline summary ===")
    for key, value in summary.items():
        print(f"{key:18s} {value}")


if __name__ == "__main__":
    main()
