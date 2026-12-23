"""Time-based train / validation / test split.

House prices drift over time, so a random split would let the model learn from sales that
happened after the ones it is tested on. Splitting by date mimics production: train on the
past, predict the future.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    """Three non-overlapping periods of the same dataset, in date order."""

    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame

    def train_and_valid(self) -> pd.DataFrame:
        """Train + validation combined, for refitting the final model after tuning."""
        return pd.concat([self.train, self.valid], ignore_index=True)

    def summary(self) -> dict[str, dict[str, object]]:
        """Row counts and date range of each period."""
        return {
            name: {
                "rows": len(part),
                "start": part["date"].min().date().isoformat(),
                "end": part["date"].max().date().isoformat(),
            }
            for name, part in [("train", self.train), ("valid", self.valid), ("test", self.test)]
        }


def split_by_time(
    df: pd.DataFrame,
    valid_start: date,
    test_start: date,
    date_col: str = "date",
) -> TimeSplit:
    """Split ``df`` into train (< valid_start), valid ([valid_start, test_start)) and
    test (>= test_start).

    Raises ValueError if the boundaries are out of order or any period is empty.
    """
    if valid_start >= test_start:
        raise ValueError(f"valid_start {valid_start} must be before test_start {test_start}")
    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        raise ValueError(f"column {date_col!r} must be datetime, got {df[date_col].dtype}")
    if df[date_col].isna().any():
        raise ValueError(f"column {date_col!r} has missing dates")

    dates = df[date_col]
    valid_ts, test_ts = pd.Timestamp(valid_start), pd.Timestamp(test_start)
    is_train = dates < valid_ts
    is_test = dates >= test_ts
    is_valid = ~is_train & ~is_test

    parts = {}
    for name, mask in [("train", is_train), ("valid", is_valid), ("test", is_test)]:
        part = df[mask].sort_values(date_col, kind="stable").reset_index(drop=True)
        if part.empty:
            raise ValueError(f"{name} period is empty for boundaries {valid_start}, {test_start}")
        parts[name] = part

    return TimeSplit(**parts)
