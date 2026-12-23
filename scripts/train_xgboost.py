"""Tune XGBoost on the validation period (2024) and compare it with the baseline.

Test-period (2025) scores are produced later by the final evaluation step.

Usage (PowerShell, with the venv active):
    python scripts/train_xgboost.py
    python scripts/train_xgboost.py --device cuda   # use an NVIDIA GPU
"""

import argparse
import logging

import pandas as pd

from house_price.config import DEFAULT_AREA, PROCESSED_DATA_DIR, TEST_START, VALID_START
from house_price.data.split import split_by_time
from house_price.evaluation import regression_metrics
from house_price.models.baseline import MedianPriceBaseline
from house_price.models.tuning import PARAM_GRID, param_combinations, tune_xgboost
from house_price.models.xgboost_model import DEVICES, XGBPriceModel

logger = logging.getLogger("train_xgboost")


def fmt(metrics: dict[str, float]) -> str:
    return (
        f"MAE £{metrics['mae']:9,.0f}  MAPE {metrics['mape']:5.1f}%  "
        f"median APE {metrics['median_ape']:5.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune XGBoost on the 2024 validation period")
    parser.add_argument("--device", choices=DEVICES, default="cpu")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    in_path = PROCESSED_DATA_DIR / f"ppd_{DEFAULT_AREA.name}.parquet"
    if not in_path.exists():
        raise SystemExit(f"{in_path} not found. Run scripts/clean_data.py first.")
    split = split_by_time(pd.read_parquet(in_path), VALID_START, TEST_START)
    y_valid = split.valid["price"].to_numpy()

    n_combos = len(param_combinations(PARAM_GRID))
    logger.info(
        "Tuning %d combinations on %s (train 2018-2023, validate 2024)", n_combos, args.device
    )
    result = tune_xgboost(split.train, split.valid, device=args.device)

    cols = [*PARAM_GRID, "num_boost_round", "mape", "median_ape", "mae"]
    logger.info("Top 5 combinations:\n%s", result.results[cols].head().to_string(index=False))
    logger.info("Best: %s, %d trees", result.best_params, result.best_num_boost_round)

    baseline = MedianPriceBaseline().fit(split.train)
    best = XGBPriceModel(
        result.best_params, num_boost_round=result.best_num_boost_round, device=args.device
    ).fit(split.train)
    xgb_pred = best.predict(split.valid)

    logger.info(
        "Validation 2024 baseline: %s",
        fmt(regression_metrics(y_valid, baseline.predict(split.valid))),
    )
    logger.info("Validation 2024 XGBoost:  %s", fmt(regression_metrics(y_valid, xgb_pred)))
    for ptype in ["F", "T", "S", "D"]:
        mask = (split.valid["property_type"] == ptype).to_numpy()
        logger.info(
            "  XGBoost type %s (n=%5d): %s",
            ptype,
            mask.sum(),
            fmt(regression_metrics(y_valid[mask], xgb_pred[mask])),
        )

    importance = best.feature_importance()
    logger.info("Feature importance (share of total gain):\n%s", importance.round(3).to_string())


if __name__ == "__main__":
    main()
