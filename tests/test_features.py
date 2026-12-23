"""Tests for derived features."""

import pandas as pd
import pytest

from house_price.features import (
    FEATURE_COLUMNS,
    add_postcode_district,
    build_features,
    postcode_district,
    postcode_sector,
)


def test_postcode_district_takes_outward_code() -> None:
    postcodes = pd.Series(["E6 1AA", "IG11 7BB", "E14 2CC", "RM10 8DD"])
    assert postcode_district(postcodes).tolist() == ["E6", "IG11", "E14", "RM10"]


def test_postcode_sector_keeps_first_inward_digit() -> None:
    postcodes = pd.Series(["E6 1AA", "IG11 7BB", "E1W 2CC"])
    assert postcode_sector(postcodes).tolist() == ["E6 1", "IG11 7", "E1W 2"]


def test_add_postcode_district_returns_copy() -> None:
    df = pd.DataFrame({"postcode": ["E6 1AA"]})
    out = add_postcode_district(df)

    assert out["postcode_district"].tolist() == ["E6"]
    assert "postcode_district" not in df.columns


def test_build_features_values() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2018-01-01", "2020-07-02"]),
            "postcode": ["E6 1AA", "IG1 4BB"],
            "property_type": ["F", "S"],
            "old_new": ["Y", "N"],
            "duration": ["L", "F"],
            "district": ["NEWHAM", "REDBRIDGE"],
            "price": [300_000, 500_000],
        },
        index=[7, 3],
    )
    features = build_features(df)

    assert list(features.columns) == FEATURE_COLUMNS
    assert features.index.tolist() == [7, 3]
    assert features["postcode_sector"].tolist() == ["E6 1", "IG1 4"]
    assert features["is_new_build"].tolist() == [1, 0]
    assert features["is_leasehold"].tolist() == [1, 0]
    assert features["month"].tolist() == [1, 7]
    assert features["years_since_2018"].iloc[0] == 0.0
    assert features["years_since_2018"].iloc[1] == pytest.approx(2.5, abs=0.01)
    assert "price" not in features.columns  # the target never leaks into the features
