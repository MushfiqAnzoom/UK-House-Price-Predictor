"""Tests for MLflow tracking and registry, against a throwaway local tracking store."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from house_price.data.split import split_by_time
from house_price.pipeline import FinalEvaluation, final_evaluation
from house_price.tracking import (
    configure_mlflow,
    flatten_metrics,
    load_champion,
    log_pipeline_run,
    provenance_tags,
)

MakeSales = Callable[..., pd.DataFrame]
MODEL_NAME = "test-price-model"


@pytest.fixture(scope="module")
def evaluation_and_split(make_sales: MakeSales):
    df = pd.concat(
        [
            make_sales(500, seed=1, start="2018-01-01", end="2023-12-31"),
            make_sales(150, seed=2, start="2024-01-01", end="2024-12-31"),
            make_sales(150, seed=3, start="2025-01-01", end="2025-12-31"),
        ],
        ignore_index=True,
    )
    split = split_by_time(df, date(2024, 1, 1), date(2025, 1, 1))
    grid = {"max_depth": [2, 3], "learning_rate": [0.2]}
    evaluation = final_evaluation(split, grid=grid, max_rounds=100, early_stopping_rounds=10)
    return evaluation, split


@pytest.fixture
def tracking_store(tmp_path: Path) -> Iterator[str]:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    previous = mlflow.get_tracking_uri()
    experiment_id = configure_mlflow(uri, "test-experiment", tmp_path / "artifacts")
    yield experiment_id
    mlflow.set_tracking_uri(previous)


def test_flatten_metrics_names() -> None:
    by_type = {
        "overall": {"mae": 1.0, "mape": 2.0, "median_ape": 3.0, "n": 10.0},
        "F": {"mae": 4.0, "mape": 5.0, "median_ape": 6.0, "n": 4.0},
    }
    assert flatten_metrics(by_type, "test") == {
        "test_mae": 1.0,
        "test_mape": 2.0,
        "test_median_ape": 3.0,
        "test_mae_F": 4.0,
        "test_mape_F": 5.0,
        "test_median_ape_F": 6.0,
        "test_rows": 10.0,
    }


def test_provenance_tags() -> None:
    manifest = {
        "area": {"name": "east_london"},
        "sources": [{"file": "pp-2024.csv", "sha256": "a" * 64}],
    }
    tags = provenance_tags(manifest, "b" * 64)
    assert tags["area"] == "east_london"
    assert tags["processed_sha256"] == "b" * 64
    assert "pp-2024.csv" in tags["source_files"]


def test_configure_mlflow_is_idempotent(tmp_path: Path) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    first = configure_mlflow(uri, "exp", tmp_path / "artifacts")
    second = configure_mlflow(uri, "exp", tmp_path / "artifacts")
    assert first == second


def test_log_pipeline_run_logs_runs_and_registers_champion(
    tracking_store: str, evaluation_and_split
) -> None:
    evaluation, split = evaluation_and_split
    evaluation: FinalEvaluation

    logged = log_pipeline_run(
        evaluation,
        input_example=split.test,
        tags={"area": "test_area"},
        model_name=MODEL_NAME,
    )

    # Parent run: final model params, metrics and tags.
    parent = mlflow.get_run(logged.run_id)
    assert parent.data.tags["role"] == "final"
    assert parent.data.params["max_depth"] == str(evaluation.tuning.best_params["max_depth"])
    expected_mape = evaluation.summary["test"]["xgboost"]["overall"]["mape"]
    assert parent.data.metrics["test_mape"] == pytest.approx(expected_mape)
    assert "valid_mape" in parent.data.metrics

    # Children: one per tuning combination plus the baseline.
    children = mlflow.search_runs(
        experiment_ids=[tracking_store],
        filter_string=f"tags.mlflow.parentRunId = '{logged.run_id}'",
    )
    assert sorted(children["tags.role"]) == ["baseline", "tuning", "tuning"]

    # Registry: version 1 holds the champion alias.
    assert logged.registered_version == "1"
    client = MlflowClient()
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    assert str(champion.version) == "1"
    assert champion.tags["run_id"] == logged.run_id


def test_champion_loads_and_matches_trained_model(
    tracking_store: str, evaluation_and_split
) -> None:
    evaluation, split = evaluation_and_split
    log_pipeline_run(evaluation, split.test, tags={}, model_name=MODEL_NAME)

    champion = load_champion(MODEL_NAME)
    sample = split.test.head(20)
    # Only raw input columns go in; preprocessing happens inside the packaged model.
    served = champion.predict(
        sample[["date", "postcode", "property_type", "old_new", "duration", "district"]]
    )

    np.testing.assert_allclose(np.asarray(served), evaluation.xgb_model.predict(sample), rtol=1e-6)


def test_second_run_moves_champion_to_new_version(
    tracking_store: str, evaluation_and_split
) -> None:
    evaluation, split = evaluation_and_split
    log_pipeline_run(evaluation, split.test, tags={}, model_name=MODEL_NAME)
    second = log_pipeline_run(evaluation, split.test, tags={}, model_name=MODEL_NAME)

    assert second.registered_version == "2"
    champion = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion")
    assert str(champion.version) == "2"
