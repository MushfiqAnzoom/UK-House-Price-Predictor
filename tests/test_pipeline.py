"""Tests for the shared pipeline steps. Synthetic data, no network."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from house_price.config import EAST_LONDON
from house_price.data.download import read_area
from house_price.data.split import split_by_time
from house_price.pipeline import final_evaluation, run_clean

FIXTURE = Path(__file__).parent / "fixtures" / "pp_sample.csv"
MakeSales = Callable[..., pd.DataFrame]


def test_run_clean_writes_parquet_and_report(tmp_path: Path) -> None:
    in_path = tmp_path / "interim.parquet"
    read_area(FIXTURE, EAST_LONDON).to_parquet(in_path, index=False)

    out = run_clean(in_path, tmp_path / "processed", "test_area")

    cleaned = pd.read_parquet(out)
    assert len(cleaned) == 3  # 4 East London rows, one is category B
    report = json.loads((tmp_path / "processed" / "ppd_test_area.cleaning_report.json").read_text())
    assert report["input_rows"] == 4
    assert report["output_rows"] == 3


def test_run_clean_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="download step"):
        run_clean(tmp_path / "nope.parquet", tmp_path, "x")


@pytest.fixture
def split(make_sales: MakeSales):
    df = pd.concat(
        [
            make_sales(600, seed=1, start="2018-01-01", end="2023-12-31"),
            make_sales(200, seed=2, start="2024-01-01", end="2024-12-31"),
            make_sales(200, seed=3, start="2025-01-01", end="2025-12-31"),
        ],
        ignore_index=True,
    )
    return split_by_time(df, date(2024, 1, 1), date(2025, 1, 1))


def test_final_evaluation_reports_test_metrics_for_both_models(split) -> None:
    grid = {"max_depth": [3], "learning_rate": [0.2]}
    results = final_evaluation(split, grid=grid, max_rounds=200, early_stopping_rounds=20).summary

    assert results["refit_rows"] == len(split.train) + len(split.valid)
    assert results["split"]["test"]["rows"] == len(split.test)
    assert results["xgboost"]["params"] == {"max_depth": 3, "learning_rate": 0.2}
    for model in ("baseline", "xgboost"):
        overall = results["test"][model]["overall"]
        assert overall["n"] == len(split.test)
        assert {"F", "T", "S", "D"} <= set(results["test"][model])
    # The synthetic price follows the features closely, so XGBoost should win clearly.
    assert (
        results["test"]["xgboost"]["overall"]["mape"]
        < results["test"]["baseline"]["overall"]["mape"]
    )


def test_final_evaluation_result_is_json_serialisable(split) -> None:
    grid = {"max_depth": [3], "learning_rate": [0.2]}
    results = final_evaluation(split, grid=grid, max_rounds=50, early_stopping_rounds=10).summary
    json.dumps(results)
