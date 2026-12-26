"""MLflow experiment tracking and model registry.

All MLflow code lives here, so the data and modelling code stays independent of it.

One pipeline run is logged as:
- a parent run holding the final XGBoost model: chosen params, validation and test
  metrics, data provenance tags, feature importance and the packaged (pyfunc) model;
- child runs, one per tuning combination and one for the baseline, for comparison.

The model is then registered as a new version and the ``champion`` alias is moved to it.
"""

from __future__ import annotations

import json
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

import house_price
from house_price.config import (
    CHAMPION_ALIAS,
    MLFLOW_ARTIFACT_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
)
from house_price.features import MODEL_INPUT_COLUMNS
from house_price.models import pyfunc_entry
from house_price.models.pyfunc import MODEL_DIR_ARTIFACT
from house_price.pipeline import FinalEvaluation

logger = logging.getLogger(__name__)

MODEL_ARTIFACT_NAME = "model"
INPUT_EXAMPLE_ROWS = 5


@dataclass(frozen=True)
class LoggedRun:
    run_id: str
    model_uri: str
    registered_version: str | None


def configure_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment: str = MLFLOW_EXPERIMENT,
    artifact_dir: Path = MLFLOW_ARTIFACT_DIR,
) -> str:
    """Point MLflow at the tracking store and select the experiment. Returns its id.

    The experiment is created with an explicit artifact folder, because MLflow's default
    artifact location depends on the current working directory.
    """
    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment)
    if existing is None:
        experiment_id = mlflow.create_experiment(
            experiment, artifact_location=artifact_dir.as_uri()
        )
    else:
        experiment_id = existing.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def flatten_metrics(by_type: dict[str, dict[str, float]], prefix: str) -> dict[str, float]:
    """{"overall": {"mape": ..}, "F": {..}} -> {"test_mape": .., "test_mape_F": ..}."""
    out: dict[str, float] = {}
    for group, metrics in by_type.items():
        suffix = "" if group == "overall" else f"_{group}"
        for name in ("mae", "mape", "median_ape"):
            out[f"{prefix}_{name}{suffix}"] = float(metrics[name])
    out[f"{prefix}_rows"] = float(by_type["overall"]["n"])
    return out


def _pip_requirements() -> list[str]:
    """Exact versions the packaged model needs. Listed explicitly so MLflow does not try
    to infer them (it would pick up this project's own package, which is not on PyPI)."""
    return [
        f"mlflow=={mlflow.__version__}",
        f"xgboost=={xgb.__version__}",
        f"pandas=={pd.__version__}",
        f"numpy=={np.__version__}",
    ]


def log_pipeline_run(
    evaluation: FinalEvaluation,
    input_example: pd.DataFrame,
    tags: dict[str, str],
    artifacts: dict[str, Path] | None = None,
    register: bool = True,
    model_name: str = REGISTERED_MODEL_NAME,
) -> LoggedRun:
    """Log one pipeline run (parent + child runs), the packaged model, and register it."""
    summary = evaluation.summary
    xgb_info = summary["xgboost"]
    example = input_example[MODEL_INPUT_COLUMNS].head(INPUT_EXAMPLE_ROWS).reset_index(drop=True)

    with mlflow.start_run(run_name="pipeline") as parent:
        mlflow.set_tags({**tags, "role": "final", "model_type": "xgboost"})
        mlflow.log_params(
            {
                **xgb_info["params"],
                "num_boost_round": xgb_info["num_boost_round"],
                "device": xgb_info["device"],
                "train_rows": summary["split"]["train"]["rows"],
                "valid_rows": summary["split"]["valid"]["rows"],
                "refit_rows": summary["refit_rows"],
            }
        )
        mlflow.log_metric("valid_mape", xgb_info["validation_mape"])
        mlflow.log_metrics(flatten_metrics(summary["test"]["xgboost"], "test"))
        mlflow.log_dict(xgb_info["feature_importance"], "feature_importance.json")
        mlflow.log_dict(summary["split"], "split.json")
        for name, path in (artifacts or {}).items():
            mlflow.log_artifact(str(path), artifact_path=name)

        _log_tuning_children(evaluation)
        _log_baseline_child(summary, tags)

        model_info = _log_model(evaluation, example)
        run_id = parent.info.run_id

    version = (
        register_champion(model_info.model_uri, run_id, summary, model_name) if register else None
    )
    return LoggedRun(run_id=run_id, model_uri=model_info.model_uri, registered_version=version)


def _log_tuning_children(evaluation: FinalEvaluation) -> None:
    grid_keys = list(evaluation.tuning.best_params)
    for i, row in evaluation.tuning.results.iterrows():
        params = {key: row[key] for key in grid_keys}
        with mlflow.start_run(run_name=f"tuning-{i:02d}", nested=True):
            mlflow.set_tags({"role": "tuning", "model_type": "xgboost"})
            mlflow.log_params({**params, "num_boost_round": int(row["num_boost_round"])})
            mlflow.log_metrics(
                {
                    "valid_mae": float(row["mae"]),
                    "valid_mape": float(row["mape"]),
                    "valid_median_ape": float(row["median_ape"]),
                }
            )


def _log_baseline_child(summary: dict[str, Any], tags: dict[str, str]) -> None:
    with mlflow.start_run(run_name="baseline", nested=True):
        mlflow.set_tags({**tags, "role": "baseline", "model_type": "median_baseline"})
        mlflow.log_params(
            {"levels": "postcode_district+type > borough+type > borough", "min_group_size": 20}
        )
        mlflow.log_metrics(flatten_metrics(summary["test"]["baseline"], "test"))


def _log_model(evaluation: FinalEvaluation, example: pd.DataFrame) -> Any:
    """Log the XGBoost model packaged with its preprocessing as an MLflow pyfunc model."""
    with tempfile.TemporaryDirectory() as tmp:
        model_dir = Path(tmp) / "xgb_price_model"
        evaluation.xgb_model.save(model_dir)
        signature = infer_signature(example, evaluation.xgb_model.predict(example))
        return mlflow.pyfunc.log_model(
            name=MODEL_ARTIFACT_NAME,
            # "Models from code": a file path, not a pickled object.
            python_model=str(Path(pyfunc_entry.__file__)),
            artifacts={MODEL_DIR_ARTIFACT: str(model_dir)},
            # Ship the feature code with the model, so it can be loaded without
            # installing this project, and always uses the code it was trained with.
            code_paths=[str(Path(house_price.__file__).parent)],
            signature=signature,
            input_example=example,
            pip_requirements=_pip_requirements(),
        )


def register_champion(
    model_uri: str, run_id: str, summary: dict[str, Any], model_name: str = REGISTERED_MODEL_NAME
) -> str:
    """Register ``model_uri`` as a new version and move the champion alias to it.

    Phase 2 simplification: every pipeline run becomes champion. Phase 5 adds the
    promotion gate (only promote if it beats the current champion on recent data).
    """
    version = mlflow.register_model(model_uri, model_name)
    client = MlflowClient()
    test = summary["test"]["xgboost"]["overall"]
    client.set_model_version_tag(model_name, version.version, "test_mape", f"{test['mape']:.2f}")
    client.set_model_version_tag(model_name, version.version, "run_id", run_id)
    client.set_registered_model_alias(model_name, CHAMPION_ALIAS, version.version)
    logger.info("Registered %s version %s as %s", model_name, version.version, CHAMPION_ALIAS)
    return str(version.version)


def load_champion(model_name: str = REGISTERED_MODEL_NAME) -> mlflow.pyfunc.PyFuncModel:
    """Load the model version currently holding the champion alias."""
    return mlflow.pyfunc.load_model(f"models:/{model_name}@{CHAMPION_ALIAS}")


def provenance_tags(manifest: dict[str, Any], processed_sha256: str) -> dict[str, str]:
    """Tags that tie a run to the exact data it used."""
    tags = {
        "area": manifest["area"]["name"],
        "processed_sha256": processed_sha256,
        "source_files": json.dumps({s["file"]: s["sha256"][:16] for s in manifest["sources"]}),
    }
    return tags
