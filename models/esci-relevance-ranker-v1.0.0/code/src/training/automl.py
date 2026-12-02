"""H2O AutoML search over tabular regressors for query-product relevance.

AutoML satisfies the course requirement to "use AutoML to refine the category
of algorithms": H2O trains GBMs, Distributed Random Forests, Extremely
Randomised Trees, GLMs and Deep Learning models in one call and ranks them on
a leaderboard, so the choice of algorithm family is an experimental result
rather than an assumption.

Two decisions here are deliberate and worth stating.

Cross-validation is disabled (``nfolds=0``). H2O AutoML defaults to 5-fold CV,
but ESCI rows are query-product *candidates*: roughly twenty rows share a
query. Random folds would place candidates of the same query on both sides of
the split, letting a model see part of a query's candidate list while scoring
the rest. Person 1 built a query-grouped validation split precisely to avoid
this, so that split is passed as an explicit ``validation_frame`` and
``leaderboard_frame`` instead. Stacked ensembles require either CV or a
blending frame and are therefore absent from the leaderboard; individual model
families are what the requirement asks us to compare.

The leaderboard ranks by RMSE on the regression target, which is *not* the
project metric. RMSE on ``gain`` is only a proxy; ``evaluate.py`` re-scores the
top leaderboard models with Person 1's query-averaged NDCG@10, and that is
what selects the model we register. The two orderings usually agree but are
not guaranteed to, which is itself a useful finding to report.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Java versions H2O 3.46 supports.
SUPPORTED_JAVA_MAJORS = (8, 11, 17, 21)

# Searched before PATH. On macOS, /usr/bin/java is a stub that is not a JVM:
# it exits non-zero and opens a GUI dialog, but H2O finds it first and then
# fails with an unrelated-looking H2OConnectionError. Probing candidates and
# pinning H2O_JAVA_HOME avoids that entirely.
JAVA_CANDIDATES = (
    "/opt/homebrew/opt/openjdk@17/bin/java",
    "/opt/homebrew/opt/openjdk@21/bin/java",
    "/opt/homebrew/opt/openjdk@11/bin/java",
    "/opt/homebrew/opt/openjdk/bin/java",
    "/usr/local/opt/openjdk@17/bin/java",
    "/usr/local/opt/openjdk/bin/java",
    "/Library/Java/JavaVirtualMachines/openjdk-17.jdk/Contents/Home/bin/java",
)


def _java_version(path: str) -> str | None:
    """Return the version banner if ``path`` is a working JVM, else None."""
    try:
        result = subprocess.run(
            [path, "-version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    # A real JVM exits 0; the macOS stub exits 1.
    if result.returncode != 0:
        return None
    return result.stdout.decode("utf-8", errors="ignore").strip()


def _major_version(banner: str) -> int | None:
    for token in banner.split('"')[1::2]:
        parts = token.split(".")
        try:
            major = int(parts[0])
        except (ValueError, IndexError):
            continue
        # Java 8 reports itself as "1.8.0_x".
        if major == 1 and len(parts) > 1:
            try:
                return int(parts[1])
            except ValueError:
                continue
        return major
    return None


def find_java_home() -> str:
    """Locate a usable JDK and return its home directory.

    Honours ``H2O_JAVA_HOME`` / ``JAVA_HOME`` first, then well-known Homebrew
    and system locations, then whatever ``java`` is on PATH.
    """
    probes: list[str] = []
    for env_var in ("H2O_JAVA_HOME", "JAVA_HOME"):
        home = os.environ.get(env_var)
        if home:
            probes.append(str(Path(home) / "bin" / "java"))
    probes.extend(JAVA_CANDIDATES)
    on_path = shutil.which("java")
    if on_path:
        probes.append(on_path)

    checked: list[str] = []
    for candidate in probes:
        if not Path(candidate).exists():
            continue
        banner = _java_version(candidate)
        if banner is None:
            checked.append(f"{candidate}: not a working JVM")
            continue
        major = _major_version(banner)
        if major is not None and major not in SUPPORTED_JAVA_MAJORS:
            checked.append(f"{candidate}: Java {major} unsupported")
            continue
        # .../<home>/bin/java -> <home>
        return str(Path(candidate).resolve().parent.parent)

    hint = (
        "brew install openjdk@17"
        if platform.system() == "Darwin"
        else "install a Java 17 JDK"
    )
    detail = "\n  ".join(checked) or "no candidates found"
    raise RuntimeError(
        f"No working Java {SUPPORTED_JAVA_MAJORS} JDK found. Run: {hint}\n"
        f"Probed:\n  {detail}"
    )


def start_h2o(max_mem_size: str = "8G", nthreads: int = -1):
    """Start a local H2O cluster, pinning it to a verified JDK."""
    import h2o

    java_home = find_java_home()
    os.environ["H2O_JAVA_HOME"] = java_home
    os.environ["JAVA_HOME"] = java_home
    os.environ["PATH"] = f"{java_home}/bin{os.pathsep}{os.environ.get('PATH', '')}"

    h2o.init(nthreads=nthreads, max_mem_size=max_mem_size, verbose=False)
    return h2o.cluster()


def shutdown_h2o() -> None:
    """Stop the local cluster, ignoring an already-stopped one."""
    import h2o

    try:
        h2o.cluster().shutdown()
    except Exception:  # noqa: BLE001 - shutdown must never mask a real error
        pass


@dataclass
class AutoMLResult:
    """Everything a caller needs from one AutoML search."""

    text_field: str
    leaderboard: pd.DataFrame
    model_ids: list[str]
    leader_id: str
    variable_importance: pd.DataFrame
    n_models: int
    settings: dict[str, object]


def _to_frame(features: pd.DataFrame, target: np.ndarray, target_name: str):
    """Build an H2OFrame of features plus the regression target."""
    import h2o

    table = features.copy()
    table[target_name] = np.asarray(target, dtype=np.float64)
    frame = h2o.H2OFrame(table)
    # Force regression: an H2O column of few distinct values can otherwise be
    # inferred as an enum, silently turning this into a classification run.
    frame[target_name] = frame[target_name].asnumeric()
    return frame


def run_automl(
    train_features: pd.DataFrame,
    train_target: np.ndarray,
    valid_features: pd.DataFrame,
    valid_target: np.ndarray,
    *,
    text_field: str,
    target_name: str = "gain",
    max_models: int = 12,
    max_runtime_secs: int = 900,
    seed: int = 42,
    sort_metric: str = "RMSE",
) -> AutoMLResult:
    """Search model families on ``train``, rank them on the validation split.

    ``valid_features`` must come from Person 1's query-grouped validation
    split so that no query straddles the training and ranking sets.
    """
    import h2o
    from h2o.automl import H2OAutoML

    if list(train_features.columns) != list(valid_features.columns):
        raise ValueError("Train and validation feature columns must match")

    train_frame = _to_frame(train_features, train_target, target_name)
    valid_frame = _to_frame(valid_features, valid_target, target_name)
    predictors = list(train_features.columns)

    aml = H2OAutoML(
        max_models=max_models,
        max_runtime_secs=max_runtime_secs,
        seed=seed,
        sort_metric=sort_metric,
        # See module docstring: random folds would leak across a query's
        # candidate list, so ranking uses the query-grouped split instead.
        nfolds=0,
        verbosity="warn",
    )
    aml.train(
        x=predictors,
        y=target_name,
        training_frame=train_frame,
        validation_frame=valid_frame,
        leaderboard_frame=valid_frame,
    )

    leaderboard = aml.leaderboard.as_data_frame()
    model_ids = leaderboard["model_id"].tolist()

    return AutoMLResult(
        text_field=text_field,
        leaderboard=leaderboard,
        model_ids=model_ids,
        leader_id=model_ids[0],
        variable_importance=variable_importance(aml.leader),
        n_models=len(model_ids),
        settings={
            "max_models": max_models,
            "max_runtime_secs": max_runtime_secs,
            "seed": seed,
            "sort_metric": sort_metric,
            "nfolds": 0,
            "n_predictors": len(predictors),
            "text_field": text_field,
        },
    )


def variable_importance(model) -> pd.DataFrame:
    """Return a model's variable importance, or an empty frame if it has none.

    GLM and Deep Learning leaders do not expose tree-style importances; an
    empty frame keeps callers from having to special-case the model family.
    """
    try:
        table = model.varimp(use_pandas=True)
    except Exception:  # noqa: BLE001 - absence of varimp is not an error
        return pd.DataFrame()
    if table is None:
        return pd.DataFrame()
    return table


def model_family(model_id: str) -> str:
    """Collapse an H2O model id such as ``GBM_4_AutoML_1_...`` to ``GBM``."""
    head = model_id.split("_", 1)[0]
    return "StackedEnsemble" if head == "StackedEnsemble" else head


def predict_scores(model, features: pd.DataFrame) -> np.ndarray:
    """Score rows with a trained H2O model and return a 1-D float array.

    Row order is preserved, so the result can be attached directly to the
    identifier columns that ``evaluate_predictions`` requires.
    """
    import h2o

    frame = h2o.H2OFrame(features)
    predicted = model.predict(frame).as_data_frame()
    scores = predicted.iloc[:, 0].to_numpy(dtype=np.float64)
    if scores.shape[0] != len(features):
        raise ValueError("H2O returned a different number of rows than it was given")
    if not np.isfinite(scores).all():
        raise ValueError("H2O produced non-finite predictions")
    return scores


def get_model(model_id: str):
    """Fetch a trained model from the running cluster by id."""
    import h2o

    return h2o.get_model(model_id)
