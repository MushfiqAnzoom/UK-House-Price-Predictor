"""Shared test helpers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

SECTORS = {
    # postcode sector: (borough, price multiplier)
    "E6 1": ("NEWHAM", 1.0),
    "E6 2": ("NEWHAM", 1.1),
    "E14 3": ("TOWER HAMLETS", 1.4),
    "IG1 4": ("REDBRIDGE", 1.2),
}
BASE_PRICE = {"F": 300_000, "T": 450_000, "S": 550_000, "D": 750_000}


def synthetic_sales(n: int, seed: int, start: str = "2018-01-01", end: str = "2023-12-31"):
    """Clean-format sales whose price follows type, location, new-build and time, plus noise."""
    rng = np.random.default_rng(seed)
    sectors = rng.choice(list(SECTORS), size=n)
    ptypes = rng.choice(list(BASE_PRICE), size=n, p=[0.5, 0.3, 0.15, 0.05])
    new_build = rng.random(n) < 0.2
    dates = pd.to_datetime(
        rng.integers(pd.Timestamp(start).value // 10**9, pd.Timestamp(end).value // 10**9, n),
        unit="s",
    ).normalize()
    years = (dates - pd.Timestamp("2018-01-01")).days.to_numpy() / 365.25

    price = (
        np.array([BASE_PRICE[t] for t in ptypes])
        * np.array([SECTORS[s][1] for s in sectors])
        * np.where(new_build, 1.15, 1.0)
        * (1 + 0.03 * years)
        * rng.lognormal(0, 0.05, n)
    )
    return pd.DataFrame(
        {
            "transaction_id": [f"T{seed}-{i}" for i in range(n)],
            "date": dates,
            "price": price.round().astype("int64"),
            "postcode": [f"{s}AA" for s in sectors],
            "property_type": ptypes,
            "old_new": np.where(new_build, "Y", "N"),
            "duration": np.where(ptypes == "F", "L", "F"),
            "district": [SECTORS[s][0] for s in sectors],
        }
    )


@pytest.fixture(scope="session")
def make_sales() -> Callable[..., pd.DataFrame]:
    return synthetic_sales
