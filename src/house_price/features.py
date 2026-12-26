"""Features derived from the cleaned Price Paid Data.

Every feature here is a fixed transformation of a single row, so nothing is learned from
data and there is no risk of leaking the validation or test period into training.
"""

from __future__ import annotations

import pandas as pd

# Fixed reference date for the time feature. Trees are unaffected by the choice; it only
# makes the values readable (0.0 = start of 2018).
TIME_ORIGIN = pd.Timestamp("2018-01-01")

CATEGORICAL_FEATURES: list[str] = [
    "postcode_district",
    "postcode_sector",
    "property_type",
    "district",
]
NUMERIC_FEATURES: list[str] = [
    "is_new_build",
    "is_leasehold",
    "years_since_2018",
    "month",
]
FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# The raw sale fields a model needs as input (before feature building). This is the
# contract between training and serving.
MODEL_INPUT_COLUMNS: list[str] = [
    "date",
    "postcode",
    "property_type",
    "old_new",
    "duration",
    "district",
]


def postcode_district(postcodes: pd.Series) -> pd.Series:
    """Return the outward code of each postcode, e.g. "E6 1AA" -> "E6".

    Assumes cleaned postcodes in the standard "OUTWARD INWARD" format.
    """
    return postcodes.str.split(" ", n=1).str[0]


def postcode_sector(postcodes: pd.Series) -> pd.Series:
    """Return the postcode sector, e.g. "E6 1AA" -> "E6 1". More local than the district."""
    return postcodes.str[:-2]


def add_postcode_district(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``postcode_district`` column added."""
    return df.assign(postcode_district=postcode_district(df["postcode"]))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cleaned sales into model features (columns in ``FEATURE_COLUMNS`` order).

    Categorical columns are returned as plain strings; the model decides how to encode them.
    """
    days = (df["date"] - TIME_ORIGIN).dt.days
    features = pd.DataFrame(
        {
            "postcode_district": postcode_district(df["postcode"]),
            "postcode_sector": postcode_sector(df["postcode"]),
            "property_type": df["property_type"],
            "district": df["district"],
            "is_new_build": (df["old_new"] == "Y").astype("int8"),
            "is_leasehold": (df["duration"] == "L").astype("int8"),
            "years_since_2018": days / 365.25,
            "month": df["date"].dt.month.astype("int8"),
        },
        index=df.index,
    )
    return features[FEATURE_COLUMNS]
