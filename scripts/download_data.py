"""Download HM Land Registry Price Paid Data and extract the configured area.

Usage (PowerShell, with the venv active):
    python scripts/download_data.py
    python scripts/download_data.py --start-year 2021 --end-year 2025
    python scripts/download_data.py --force   # re-download files already on disk
"""

import argparse
import logging

from house_price.config import (
    DEFAULT_AREA,
    DEFAULT_END_YEAR,
    DEFAULT_START_YEAR,
    INTERIM_DATA_DIR,
    RAW_DATA_DIR,
)
from house_price.data.download import build_area_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start-year", type=int, default=DEFAULT_START_YEAR)
    parser.add_argument("--end-year", type=int, default=DEFAULT_END_YEAR)
    parser.add_argument(
        "--force", action="store_true", help="re-download yearly files even if present"
    )
    args = parser.parse_args()
    if args.start_year > args.end_year:
        parser.error("--start-year must not be after --end-year")
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    build_area_dataset(
        years=range(args.start_year, args.end_year + 1),
        area=DEFAULT_AREA,
        raw_dir=RAW_DATA_DIR,
        interim_dir=INTERIM_DATA_DIR,
        force=args.force,
    )


if __name__ == "__main__":
    main()
