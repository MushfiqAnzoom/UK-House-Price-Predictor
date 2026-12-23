"""Project settings, defined once so scripts and tests agree on paths, sources and area."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"  # source files exactly as downloaded
INTERIM_DATA_DIR: Path = DATA_DIR / "interim"  # area extract, not yet cleaned
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"  # cleaned, ready for modelling

# HM Land Registry Price Paid Data. Yearly files are revised monthly by the publisher.
PPD_BASE_URL: str = "https://price-paid-data.publicdata.landregistry.gov.uk"


@dataclass(frozen=True)
class Area:
    """A geographic filter on the Price Paid Data ``county`` and ``district`` fields.

    An empty ``districts`` tuple means every district in the county.
    """

    name: str
    county: str
    districts: tuple[str, ...] = ()


# Newham (East Ham) and its neighbouring boroughs: similar markets, ~15k sales a year.
EAST_LONDON = Area(
    name="east_london",
    county="GREATER LONDON",
    districts=(
        "NEWHAM",
        "TOWER HAMLETS",
        "WALTHAM FOREST",
        "REDBRIDGE",
        "BARKING AND DAGENHAM",
    ),
)

DEFAULT_AREA: Area = EAST_LONDON
DEFAULT_START_YEAR: int = 2018
DEFAULT_END_YEAR: int = 2025  # last full year; the current year is partial
