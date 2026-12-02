"""MLflow experiment tracking and Model Registry handling.

The registered artifact bundles the fitted featurizer together with the H2O
model chosen by AutoML. Person 3's service therefore posts raw candidate rows
-- query text, cleaned product fields, Person 1's length and missingness
columns -- and receives relevance scores, without reimplementing feature
engineering on the serving side. Reimplementing it is the classic source of
training-serving skew, and here it would also silently corrupt Person 4's
drift experiment, because corrupted inputs would be featurized by different
code than the model was trained on.

The H2O model travels as a binary H2O model, not a MOJO. MOJOs would be the
portable choice, but h2o 3.46 gates MOJO and POJO export behind an
H2O-3 Secure licence, so OSS users cannot export one. Binary models can only
be loaded by the exact H2O version that wrote them, which makes the
``h2o==3.46.0.12`` pin a correctness requirement rather than a preference;
the pin is embedded in the logged model's own dependency list so the serving
image inherits it. Loading still needs a JVM, so the serving image also needs
a Java 17 runtime, and both requirements are recorded in the registered
model's description.

Versioning follows the syllabus requirement for semantic versioning. MLflow's
own registry versions are bare integers, so each registered version also
carries a ``semver`` tag and a matching registry alias (for example
``v1-0-0``), which is what deployment should pin to.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

DEFAULT_EXPERIMENT = "esci-relevance-ranking"
# A database backend, not ./mlruns: MLflow 3 put the filesystem store into
# maintenance mode and refuses it outright, and the Model Registry needs a
# database anyway. SQLite keeps this a single local file with no server.
DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
REGISTERED_MODEL_NAME = "esci-relevance-ranker"

# Registry tag holding the selection metric. MLflow forbids "@" in tag and
# metric names, so ndcg@10 is spelled out wherever MLflow stores the name.
NDCG_TAG = "validation_ndcg_at_10"

# Repository root, so that code_paths can ship src/ inside the model.
REPO_ROOT = Path(__file__).resolve().parents[2]


def setup_mlflow(
    experiment: str = DEFAULT_EXPERIMENT, tracking_uri: str | None = None
) -> str:
    """Point MLflow at a tracking backend and select the experiment.

    Defaults to a local SQLite file so the pipeline runs with no server,
    while honouring ``MLFLOW_TRACKING_URI`` when a team member has a shared
    server running. Point ``mlflow ui`` at the same URI to browse results.
    """
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return uri


class ESCIRankerModel(mlflow.pyfunc.PythonModel):
    """Featurizer plus H2O model, exposed as a single score(raw rows) callable."""

    def load_context(self, context) -> None:  # noqa: ANN001 - MLflow signature
        import cloudpickle
        import h2o

        from src.training.automl import start_h2o

        with open(context.artifacts["featurizer"], "rb") as handle:
            self.featurizer = cloudpickle.load(handle)

        # A local single-node cluster inside the serving process. Started once
        # per container, not per request.
        start_h2o(max_mem_size=os.environ.get("H2O_MAX_MEM", "2G"), nthreads=-1)
        self.model = h2o.load_model(context.artifacts["h2o_model"])
        self._h2o = h2o

    def predict(self, context, model_input, params=None):  # noqa: ANN001
        """Return one relevance score per input row, in input order."""
        frame = pd.DataFrame(model_input)
        features = self.featurizer.transform(frame)
        predicted = self.model.predict(self._h2o.H2OFrame(features)).as_data_frame()
        scores = predicted.iloc[:, 0].to_numpy(dtype=np.float64)
        if not np.isfinite(scores).all():
            raise ValueError("Model produced non-finite scores")
        return scores


def serving_signature(featurizer) -> ModelSignature:  # noqa: ANN001
    """Declare the raw columns the deployed model expects, and its output.

    Making the contract explicit lets MLflow reject malformed requests at the
    boundary instead of failing deep inside feature code, and it tells
    Person 3 exactly which fields the API must collect.
    """
    from src.training.features import PASSTHROUGH_BOOL, PASSTHROUGH_NUMERIC

    inputs = [
        ColSpec("string", "query_text"),
        ColSpec("string", featurizer.text_field),
        ColSpec("string", "product_brand_clean"),
        ColSpec("string", "product_color_clean"),
    ]
    # The featurizer reads title and brand/colour text for both
    # representations, so include the title column even when the enriched
    # product_text representation is the one being compared against.
    if featurizer.text_field != "product_title_clean":
        inputs.insert(2, ColSpec("string", "product_title_clean"))
    inputs += [ColSpec("long", name) for name in PASSTHROUGH_NUMERIC]
    inputs += [ColSpec("boolean", name) for name in PASSTHROUGH_BOOL]

    return ModelSignature(
        inputs=Schema(inputs),
        outputs=Schema([ColSpec("double", "score")]),
    )


@dataclass
class LoggedModel:
    """Where a logged model landed, for later registration."""

    run_id: str
    model_uri: str
    text_field: str
    model_id: str
    ndcg10: float


def log_search_run(
    *,
    result,  # AutoMLResult
    ndcg_table: pd.DataFrame,
    baselines: pd.DataFrame,
    run_name: str,
    tags: dict | None = None,
) -> str:
    """Log one AutoML search: settings, leaderboard, metrics and artifacts."""
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags({"stage": "automl-search", "owner": "person2", **(tags or {})})
        mlflow.log_params(
            {f"automl_{k}": v for k, v in result.settings.items()}
        )
        mlflow.log_param("models_trained", result.n_models)
        mlflow.log_param("rmse_leader", result.leader_id)

        best = ndcg_table.iloc[0]
        mlflow.log_metrics(
            _safe_metrics(
                {
                    "best_ndcg@10": best["ndcg@10"],
                    "rmse_leader_ndcg@10": ndcg_table.loc[
                        ndcg_table.rmse_rank == 1, "ndcg@10"
                    ].iloc[0],
                    "n_models": result.n_models,
                }
            )
        )
        for _, row in baselines.iterrows():
            mlflow.log_metric(
                _metric_key(f"baseline_{row['name']}_ndcg@10"), float(row["ndcg@10"])
            )

        _log_table(result.leaderboard, "leaderboard.csv")
        _log_table(ndcg_table, "ndcg_ranking.csv")
        _log_table(baselines, "baselines.csv")
        if not result.variable_importance.empty:
            _log_table(result.variable_importance, "variable_importance.csv")

        return run.info.run_id


def _metric_key(name: str) -> str:
    """Coerce a label into MLflow's permitted metric-name character set.

    MLflow rejects "@", so the metric this project is judged on is stored as
    ``ndcg_at_10`` even though every table and report column keeps the
    conventional ``ndcg@10`` spelling.
    """
    return "".join(
        c if c.isalnum() or c in "_-./: " else "_" for c in name.replace("@", "_at_")
    )


def _safe_metrics(metrics: dict) -> dict:
    """Rename every key in a metric dict through :func:`_metric_key`."""
    return {_metric_key(k): float(v) for k, v in metrics.items()}


def _log_table(table: pd.DataFrame, filename: str) -> None:
    directory = Path(tempfile.mkdtemp())
    try:
        path = directory / filename
        table.to_csv(path, index=False)
        mlflow.log_artifact(str(path))
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def log_ranker_model(
    *,
    h2o_model,  # noqa: ANN001
    featurizer,  # noqa: ANN001
    run_name: str,
    metrics: dict,
    params: dict,
    artifact_path: str = "model",
) -> LoggedModel:
    """Log the deployable featurizer + MOJO bundle as an MLflow pyfunc model."""
    import cloudpickle

    staging = Path(tempfile.mkdtemp())
    try:
        import h2o

        # save_model, not download_mojo: MOJO export needs an H2O-3 Secure
        # licence, which the OSS build this project pins does not have.
        model_path = Path(h2o.save_model(h2o_model, path=str(staging), force=True))
        featurizer_path = staging / "featurizer.pkl"
        with open(featurizer_path, "wb") as handle:
            cloudpickle.dump(featurizer, handle)

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags({"stage": "candidate-model", "owner": "person2"})
            mlflow.log_params(params)
            mlflow.log_metrics(_safe_metrics(metrics))
            mlflow.pyfunc.log_model(
                name=artifact_path,
                python_model=ESCIRankerModel(),
                artifacts={
                    "h2o_model": str(model_path),
                    "featurizer": str(featurizer_path),
                },
                signature=serving_signature(featurizer),
                # Ship src/ so the featurizer unpickles and start_h2o is
                # importable inside the serving container.
                code_paths=[str(REPO_ROOT / "src")],
                pip_requirements=[
                    f"h2o=={_version('h2o')}",
                    f"pandas=={_version('pandas')}",
                    f"numpy=={_version('numpy')}",
                    f"scikit-learn=={_version('sklearn')}",
                    f"scipy=={_version('scipy')}",
                    f"cloudpickle=={_version('cloudpickle')}",
                ],
            )
            return LoggedModel(
                run_id=run.info.run_id,
                model_uri=f"runs:/{run.info.run_id}/{artifact_path}",
                text_field=featurizer.text_field,
                model_id=str(params.get("h2o_model_id", "")),
                ndcg10=float(metrics.get("ndcg@10", float("nan"))),
            )
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _version(module_name: str) -> str:
    import importlib

    return importlib.import_module(module_name).__version__


def register_semver(
    logged: LoggedModel,
    *,
    semver: str = "1.0.0",
    name: str = REGISTERED_MODEL_NAME,
    description: str | None = None,
    extra_tags: dict | None = None,
):
    """Register a logged model and tag it with a semantic version.

    MLflow's registry numbers versions with bare integers, so the semantic
    version lives in a ``semver`` tag plus an alias such as ``v1-0-0``;
    deployment should pin the alias, not the integer.
    """
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    version = mlflow.register_model(logged.model_uri, name)

    alias = "v" + semver.replace(".", "-")
    client.set_model_version_tag(name, version.version, "semver", semver)
    client.set_model_version_tag(name, version.version, "text_field", logged.text_field)
    client.set_model_version_tag(name, version.version, "h2o_model_id", logged.model_id)
    # MLflow applies the same character restriction to tag names as to metric
    # names, so the "@" in ndcg@10 is spelled out here too.
    client.set_model_version_tag(
        name, version.version, NDCG_TAG, f"{logged.ndcg10:.6f}"
    )
    for key, value in (extra_tags or {}).items():
        client.set_model_version_tag(
            name, version.version, _metric_key(key), str(value)
        )
    client.set_registered_model_alias(name, alias, version.version)

    client.update_model_version(
        name,
        version.version,
        description=description
        or (
            f"ESCI relevance ranker {semver}. Featurizer "
            f"({logged.text_field}) + H2O model {logged.model_id}. "
            f"Validation NDCG@10 {logged.ndcg10:.4f}. "
            "Serving requires a Java 17 runtime and exactly h2o==3.46.0.12, "
            "because the binary H2O model is not version-portable."
        ),
    )
    return version, alias


def summarize_registry(name: str = REGISTERED_MODEL_NAME) -> pd.DataFrame:
    """List registered versions with their semantic versions and metrics."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    try:
        # search_model_versions does not populate per-version aliases, so the
        # alias -> version mapping is read from the registered model itself.
        registered = client.get_registered_model(name)
    except Exception:  # noqa: BLE001 - nothing registered yet
        return pd.DataFrame()
    aliases: dict[str, list[str]] = {}
    for alias, version in (registered.aliases or {}).items():
        aliases.setdefault(str(version), []).append(alias)

    rows = []
    for mv in client.search_model_versions(f"name='{name}'"):
        rows.append(
            {
                "version": int(mv.version),
                "semver": mv.tags.get("semver", ""),
                "aliases": ",".join(sorted(aliases.get(str(mv.version), []))),
                "text_field": mv.tags.get("text_field", ""),
                "h2o_model_id": mv.tags.get("h2o_model_id", ""),
                "validation_ndcg@10": mv.tags.get(NDCG_TAG, ""),
                "run_id": mv.run_id,
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("version").reset_index(drop=True)


def write_deployment_handoff(
    logged: LoggedModel,
    semver: str,
    alias: str,
    path: Path | str,
    name: str = REGISTERED_MODEL_NAME,
) -> Path:
    """Write the details Person 3 needs to load the model, as JSON."""
    payload = {
        "registered_model": name,
        "semver": semver,
        "alias": alias,
        "load_uri": f"models:/{name}@{alias}",
        "run_id": logged.run_id,
        "text_field": logged.text_field,
        "h2o_model_id": logged.model_id,
        "validation_ndcg@10": logged.ndcg10,
        "runtime_requirements": [
            "Java 17 runtime on PATH for the embedded H2O model",
            "h2o==3.46.0.12 exactly: binary H2O models are not version-portable",
            "mlflow.pyfunc.load_model returns a callable taking raw candidate rows",
        ],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
