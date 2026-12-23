"""Baseline model: median training price of similar sales.

For each sale, predict the median training price of the most specific group that has
enough training sales, falling back to broader groups:

1. postcode district + property type   e.g. flats in E6
2. borough + property type             e.g. flats in Newham
3. borough                             e.g. anything in Newham
4. overall training median

This is the bar XGBoost has to beat. It ignores time, so it cannot follow price drift.
"""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd

from house_price.features import add_postcode_district

FALLBACK_LEVELS: tuple[tuple[str, ...], ...] = (
    ("postcode_district", "property_type"),
    ("district", "property_type"),
    ("district",),
)
GLOBAL_LEVEL = "global"


class MedianPriceBaseline:
    """Predict the median price of the most specific group with enough training sales."""

    def __init__(self, min_group_size: int = 20) -> None:
        if min_group_size < 1:
            raise ValueError("min_group_size must be at least 1")
        self.min_group_size = min_group_size
        self.medians_: list[pd.DataFrame] | None = None
        self.global_median_: float | None = None

    def fit(self, df: pd.DataFrame) -> Self:
        """Learn group medians from ``df`` (needs postcode, property_type, district, price)."""
        if df.empty:
            raise ValueError("cannot fit on an empty DataFrame")
        data = add_postcode_district(df)
        self.global_median_ = float(data["price"].median())
        self.medians_ = []
        for keys in FALLBACK_LEVELS:
            stats = data.groupby(list(keys), observed=True)["price"].agg(["median", "size"])
            stats = stats[stats["size"] >= self.min_group_size]
            self.medians_.append(stats[["median"]].reset_index())
        return self

    def predict_with_source(self, df: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
        """Predict prices and report which fallback level produced each prediction."""
        if self.medians_ is None or self.global_median_ is None:
            raise RuntimeError("model is not fitted; call fit() first")

        data = add_postcode_district(df).reset_index(drop=True)
        pred = pd.Series(np.nan, index=data.index, dtype=float)
        source = pd.Series(GLOBAL_LEVEL, index=data.index, dtype=object)

        for keys, medians in zip(FALLBACK_LEVELS, self.medians_, strict=True):
            missing = pred.isna()
            if not missing.any():
                break
            # A left merge keeps the row order of the left side.
            looked_up = data.loc[missing, list(keys)].merge(medians, on=list(keys), how="left")
            found = looked_up["median"].to_numpy()
            idx = data.index[missing]
            pred.loc[idx] = found
            source.loc[idx[~np.isnan(found)]] = "+".join(keys)

        pred = pred.fillna(self.global_median_)
        return pred.to_numpy(), source

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict a price for each row of ``df``."""
        pred, _ = self.predict_with_source(df)
        return pred
