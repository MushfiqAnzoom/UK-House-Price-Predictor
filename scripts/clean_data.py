"""Clean and validate the area extract written by download_data.py.

Usage (PowerShell, with the venv active):
    python scripts/clean_data.py
"""

import json
import logging

import pandas as pd

from house_price.config import DEFAULT_AREA, INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from house_price.data.clean import clean

logger = logging.getLogger("clean_data")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    in_path = INTERIM_DATA_DIR / f"ppd_{DEFAULT_AREA.name}.parquet"
    if not in_path.exists():
        raise SystemExit(f"{in_path} not found. Run scripts/download_data.py first.")

    raw = pd.read_parquet(in_path)
    cleaned, report = clean(raw)

    for step in report.steps:
        logger.info(
            "%-45s removed %6d -> %6d rows", step["step"], step["removed"], step["rows_after"]
        )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DATA_DIR / f"ppd_{DEFAULT_AREA.name}.parquet"
    cleaned.to_parquet(out_path, index=False)
    report_path = PROCESSED_DATA_DIR / f"ppd_{DEFAULT_AREA.name}.cleaning_report.json"
    report_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    logger.info("Wrote %d of %d rows to %s", len(cleaned), len(raw), out_path)


if __name__ == "__main__":
    main()
