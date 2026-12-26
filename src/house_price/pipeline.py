"""Pipeline steps shared by the scripts: cleaning and the final evaluation.

The final evaluation is the only code that touches the test period, and it does so once:
1. tune XGBoost on train, choosing settings on validation;
2. refit the baseline and XGBoost on train + validation;
3. score both on the test period.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from house_price.data.clean import clean
from house_price.data.split import TimeSplit
from house_price.evaluation import regression_metrics
from house_price.models.baseline import MedianPriceBaseline
from house_price.models.tuning import PARAM_GRID, TuningResult, tune_xgboost
from house_price.models.xgboost_model import XGBPriceModel

logger = logging.getLogger(__name__)

PROPERTY_TYPES = ("F", "T", "S", "D")


def run_clean(in_path: Path, out_dir: Path, name: str) -> Path:
    """Clean the raw area extract at ``in_path``; write parquet + cleaning report to ``out_dir``.

    Returns the path of the cleaned parquet file.
    """
    if not in_path.exists():
        raise FileNotFoundError(f"{in_path} not found. Run the download step first.")

    raw = pd.read_parquet(in_path)
    cleaned, report = clean(raw)
    for step in report.steps:
        logger.info(
            "%-45s removed %6d -> %6d rows", step["step"], step["removed"], step["rows_after"]
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"ppd_{name}.parquet"
    cleaned.to_parquet(out_path, index=False)
    report_path = out_dir / f"ppd_{name}.cleaning_report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    logger.info("Wrote %d of %d rows to %s", len(cleaned), len(raw), out_path)
    return out_path


def metrics_by_type(df: pd.DataFrame, pred: Any) -> dict[str, dict[str, float]]:
    """Overall metrics plus one entry per property type present in ``df``."""
    y = df["price"].to_numpy()
    out = {"overall": regression_metrics(y, pred)}
    types = df["property_type"].to_numpy()
    for ptype in PROPERTY_TYPES:
        mask = types == ptype
        if mask.any():
            out[ptype] = regression_metrics(y[mask], pred[mask])
    return out


@dataclass(frozen=True)
class FinalEvaluation:
    """Everything the final evaluation produced: a JSON-safe summary plus the fitted models
    and tuning table, so callers can log or save them."""

    summary: dict[str, Any]
    tuning: TuningResult
    baseline: MedianPriceBaseline
    xgb_model: XGBPriceModel


def final_evaluation(
    split: TimeSplit,
    device: str = "cpu",
    grid: dict[str, list[Any]] = PARAM_GRID,
    **tune_kwargs: Any,
) -> FinalEvaluation:
    """Tune on validation, refit on train + validation, and score both models on test."""
    logger.info(
        "Tuning XGBoost: train %d rows, validation %d rows", len(split.train), len(split.valid)
    )
    tuning = tune_xgboost(split.train, split.valid, grid=grid, device=device, **tune_kwargs)
    best_valid = tuning.results.iloc[0]
    logger.info("Best settings %s, %d trees", tuning.best_params, tuning.best_num_boost_round)

    full = split.train_and_valid()
    logger.info(
        "Refitting both models on %d rows; scoring on %d test rows", len(full), len(split.test)
    )
    baseline = MedianPriceBaseline().fit(full)
    xgb_model = XGBPriceModel(
        tuning.best_params, num_boost_round=tuning.best_num_boost_round, device=device
    ).fit(full)

    test_metrics = {
        "baseline": metrics_by_type(split.test, baseline.predict(split.test)),
        "xgboost": metrics_by_type(split.test, xgb_model.predict(split.test)),
    }
    summary = {
        "split": split.summary(),
        "refit_rows": len(full),
        "xgboost": {
            "params": tuning.best_params,
            "num_boost_round": tuning.best_num_boost_round,
            "device": device,
            "validation_mape": float(best_valid["mape"]),
            "feature_importance": xgb_model.feature_importance().round(4).to_dict(),
        },
        "test": test_metrics,
    }
    return FinalEvaluation(summary=summary, tuning=tuning, baseline=baseline, xgb_model=xgb_model)
