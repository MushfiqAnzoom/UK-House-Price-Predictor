"""Tests for the median-price baseline."""

from __future__ import annotations

import pandas as pd
import pytest

from house_price.models.baseline import GLOBAL_LEVEL, MedianPriceBaseline


def sales(rows: list[tuple[str, str, str, int]]) -> pd.DataFrame:
    """Build sales from (postcode, property_type, district, price) tuples."""
    return pd.DataFrame(rows, columns=["postcode", "property_type", "district", "price"])


def repeat(postcode: str, ptype: str, district: str, prices: list[int]) -> list[tuple]:
    return [(postcode, ptype, district, p) for p in prices]


@pytest.fixture
def train() -> pd.DataFrame:
    rows = (
        repeat("E6 1AA", "F", "NEWHAM", [300_000, 310_000, 320_000])  # E6 flats
        + repeat("E6 2BB", "T", "NEWHAM", [450_000, 470_000, 490_000])  # E6 terraces
        + repeat("E13 3CC", "F", "NEWHAM", [280_000])  # one E13 flat: too few alone
        + repeat("IG1 4DD", "S", "REDBRIDGE", [600_000, 620_000, 640_000])
    )
    return sales(rows)


def test_uses_postcode_district_and_type_when_group_is_big_enough(train: pd.DataFrame) -> None:
    model = MedianPriceBaseline(min_group_size=3).fit(train)
    pred, source = model.predict_with_source(
        sales([("E6 9ZZ", "F", "NEWHAM", 0), ("E6 9ZZ", "T", "NEWHAM", 0)])
    )

    assert pred.tolist() == [310_000, 470_000]  # medians of E6 flats and E6 terraces
    assert source.tolist() == ["postcode_district+property_type"] * 2


def test_falls_back_to_borough_and_type(train: pd.DataFrame) -> None:
    # E13 has one flat (below min size), so use all Newham flats: 280k, 300k, 310k, 320k.
    model = MedianPriceBaseline(min_group_size=3).fit(train)
    pred, source = model.predict_with_source(sales([("E13 5EE", "F", "NEWHAM", 0)]))

    assert pred.tolist() == [305_000]
    assert source.tolist() == ["district+property_type"]


def test_falls_back_to_borough(train: pd.DataFrame) -> None:
    # No detached houses anywhere in Newham: use the median of all Newham sales.
    model = MedianPriceBaseline(min_group_size=3).fit(train)
    pred, source = model.predict_with_source(sales([("E6 1AA", "D", "NEWHAM", 0)]))

    newham = train.loc[train["district"] == "NEWHAM", "price"].median()
    assert pred.tolist() == [newham]
    assert source.tolist() == ["district"]


def test_falls_back_to_global_median_for_unseen_borough(train: pd.DataFrame) -> None:
    model = MedianPriceBaseline(min_group_size=3).fit(train)
    pred, source = model.predict_with_source(sales([("SW1 1AA", "F", "WESTMINSTER", 0)]))

    assert pred.tolist() == [train["price"].median()]
    assert source.tolist() == [GLOBAL_LEVEL]


def test_predictions_keep_input_order_with_mixed_levels(train: pd.DataFrame) -> None:
    model = MedianPriceBaseline(min_group_size=3).fit(train)
    query = sales(
        [
            ("SW1 1AA", "F", "WESTMINSTER", 0),  # global
            ("E6 1AA", "F", "NEWHAM", 0),  # postcode district + type
            ("E13 5EE", "F", "NEWHAM", 0),  # borough + type
            ("E6 1AA", "T", "NEWHAM", 0),  # postcode district + type
        ]
    )
    query.index = [40, 10, 30, 20]  # a non-default index must not scramble the order

    pred = model.predict(query)

    assert pred.tolist() == [train["price"].median(), 310_000, 305_000, 470_000]


def test_min_group_size_one_uses_every_group(train: pd.DataFrame) -> None:
    model = MedianPriceBaseline(min_group_size=1).fit(train)
    pred = model.predict(sales([("E13 5EE", "F", "NEWHAM", 0)]))
    assert pred.tolist() == [280_000]


def test_fit_does_not_modify_input(train: pd.DataFrame) -> None:
    before = train.copy()
    MedianPriceBaseline().fit(train)
    pd.testing.assert_frame_equal(train, before)


def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        MedianPriceBaseline().predict(sales([("E6 1AA", "F", "NEWHAM", 0)]))


def test_fit_on_empty_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        MedianPriceBaseline().fit(sales([]))


def test_invalid_min_group_size_raises() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        MedianPriceBaseline(min_group_size=0)
