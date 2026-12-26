"""Clean and validate the area extract written by download_data.py.

Usage (PowerShell, with the venv active):
    python scripts/clean_data.py
"""

import logging

from house_price.config import DEFAULT_AREA, INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from house_price.pipeline import run_clean


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    in_path = INTERIM_DATA_DIR / f"ppd_{DEFAULT_AREA.name}.parquet"
    try:
        run_clean(in_path, PROCESSED_DATA_DIR, DEFAULT_AREA.name)
    except FileNotFoundError as exc:
        raise SystemExit(f"{exc} (scripts/download_data.py)") from exc


if __name__ == "__main__":
    main()
