"""Fit the median-price baseline on the training period and score it on validation.

Test-period (2025) scores are produced later by the final evaluation step, so the test
set stays untouched while models are being developed.

Usage (PowerShell, with the venv active):
    python scripts/train_baseline.py
"""

import logging

import pandas as pd

from house_price.config import DEFAULT_AREA, PROCESSED_DATA_DIR, TEST_START, VALID_START
from house_price.data.split import split_by_time
from house_price.evaluation import regression_metrics
from house_price.models.baseline import MedianPriceBaseline

logger = logging.getLogger("train_baseline")


def log_metrics(label: str, metrics: dict[str, float]) -> None:
    logger.info(
        f"{label:<12} n={metrics['n']:6.0f}  MAE £{metrics['mae']:9,.0f}  "
        f"MAPE {metrics['mape']:5.1f}%  median APE {metrics['median_ape']:5.1f}%"
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    in_path = PROCESSED_DATA_DIR / f"ppd_{DEFAULT_AREA.name}.parquet"
    if not in_path.exists():
        raise SystemExit(f"{in_path} not found. Run scripts/clean_data.py first.")

    split = split_by_time(pd.read_parquet(in_path), VALID_START, TEST_START)
    model = MedianPriceBaseline().fit(split.train)
    pred, source = model.predict_with_source(split.valid)
    y = split.valid["price"].to_numpy()

    logger.info("Baseline fitted on %d train rows, scored on validation (2024)", len(split.train))
    log_metrics("overall", regression_metrics(y, pred))
    for ptype in ["F", "T", "S", "D"]:
        mask = (split.valid["property_type"] == ptype).to_numpy()
        if mask.any():
            log_metrics(f"type {ptype}", regression_metrics(y[mask], pred[mask]))

    shares = source.value_counts(normalize=True)
    for level, share in shares.items():
        logger.info("predictions from %-32s %5.1f%%", level, share * 100)


if __name__ == "__main__":
    main()
