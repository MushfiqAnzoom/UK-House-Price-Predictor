"""Tests for derived features."""

import pandas as pd

from house_price.features import add_postcode_district, postcode_district


def test_postcode_district_takes_outward_code() -> None:
    postcodes = pd.Series(["E6 1AA", "IG11 7BB", "E14 2CC", "RM10 8DD"])
    assert postcode_district(postcodes).tolist() == ["E6", "IG11", "E14", "RM10"]


def test_add_postcode_district_returns_copy() -> None:
    df = pd.DataFrame({"postcode": ["E6 1AA"]})
    out = add_postcode_district(df)

    assert out["postcode_district"].tolist() == ["E6"]
    assert "postcode_district" not in df.columns
