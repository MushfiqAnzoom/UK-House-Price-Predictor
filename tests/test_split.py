"""Tests for the time-based train / validation / test split."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from house_price.data.split import split_by_time

VALID_START = date(2024, 1, 1)
TEST_START = date(2025, 1, 1)


def frame(*dates: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"date": pd.to_datetime(list(dates)), "price": range(100_000, 100_000 + len(dates))}
    )


@pytest.fixture
def sales() -> pd.DataFrame:
    # Deliberately unsorted, with sales exactly on both boundaries.
    return frame(
        "2024-06-01",
        "2019-03-10",
        "2025-01-01",  # first day of test
        "2023-12-31",  # last day of train
        "2024-01-01",  # first day of validation
        "2024-12-31",  # last day of validation
        "2025-11-30",
    )


def test_periods_follow_the_boundaries(sales: pd.DataFrame) -> None:
    split = split_by_time(sales, VALID_START, TEST_START)

    assert split.train["date"].max() < pd.Timestamp(VALID_START)
    assert split.valid["date"].min() >= pd.Timestamp(VALID_START)
    assert split.valid["date"].max() < pd.Timestamp(TEST_START)
    assert split.test["date"].min() >= pd.Timestamp(TEST_START)


def test_boundary_days_land_in_the_later_period(sales: pd.DataFrame) -> None:
    split = split_by_time(sales, VALID_START, TEST_START)

    assert pd.Timestamp("2023-12-31") in set(split.train["date"])
    assert pd.Timestamp("2024-01-01") in set(split.valid["date"])
    assert pd.Timestamp("2024-12-31") in set(split.valid["date"])
    assert pd.Timestamp("2025-01-01") in set(split.test["date"])


def test_every_row_in_exactly_one_period(sales: pd.DataFrame) -> None:
    split = split_by_time(sales, VALID_START, TEST_START)
    combined = pd.concat([split.train, split.valid, split.test])

    assert len(combined) == len(sales)
    assert sorted(combined["price"]) == sorted(sales["price"])


def test_each_period_sorted_by_date(sales: pd.DataFrame) -> None:
    split = split_by_time(sales, VALID_START, TEST_START)
    for part in (split.train, split.valid, split.test):
        assert part["date"].is_monotonic_increasing


def test_train_and_valid_combines_both_in_order(sales: pd.DataFrame) -> None:
    split = split_by_time(sales, VALID_START, TEST_START)
    full = split.train_and_valid()

    assert len(full) == len(split.train) + len(split.valid)
    assert full["date"].max() < pd.Timestamp(TEST_START)
    assert full["date"].is_monotonic_increasing


def test_summary_reports_counts_and_ranges(sales: pd.DataFrame) -> None:
    summary = split_by_time(sales, VALID_START, TEST_START).summary()

    assert summary["train"] == {"rows": 2, "start": "2019-03-10", "end": "2023-12-31"}
    assert summary["valid"]["rows"] == 3
    assert summary["test"] == {"rows": 2, "start": "2025-01-01", "end": "2025-11-30"}


def test_does_not_modify_input(sales: pd.DataFrame) -> None:
    before = sales.copy()
    split_by_time(sales, VALID_START, TEST_START)
    pd.testing.assert_frame_equal(sales, before)


def test_rejects_boundaries_out_of_order(sales: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="must be before"):
        split_by_time(sales, TEST_START, VALID_START)


@pytest.mark.parametrize(
    ("dates", "empty"),
    [
        (["2024-05-01", "2025-05-01"], "train"),
        (["2020-05-01", "2025-05-01"], "valid"),
        (["2020-05-01", "2024-05-01"], "test"),
    ],
)
def test_rejects_empty_period(dates: list[str], empty: str) -> None:
    with pytest.raises(ValueError, match=f"{empty} period is empty"):
        split_by_time(frame(*dates), VALID_START, TEST_START)


def test_rejects_non_datetime_column() -> None:
    df = pd.DataFrame({"date": ["2020-01-01", "2024-06-01", "2025-06-01"]})
    with pytest.raises(ValueError, match="must be datetime"):
        split_by_time(df, VALID_START, TEST_START)


def test_rejects_missing_dates() -> None:
    df = frame("2020-01-01", "2024-06-01", "2025-06-01")
    df.loc[1, "date"] = pd.NaT
    with pytest.raises(ValueError, match="missing dates"):
        split_by_time(df, VALID_START, TEST_START)
