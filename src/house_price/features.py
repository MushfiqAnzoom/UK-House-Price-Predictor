"""Features derived from the cleaned Price Paid Data."""

from __future__ import annotations

import pandas as pd


def postcode_district(postcodes: pd.Series) -> pd.Series:
    """Return the outward code of each postcode, e.g. "E6 1AA" -> "E6".

    Assumes cleaned postcodes in the standard "OUTWARD INWARD" format.
    """
    return postcodes.str.split(" ", n=1).str[0]


def add_postcode_district(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``postcode_district`` column added."""
    return df.assign(postcode_district=postcode_district(df["postcode"]))
