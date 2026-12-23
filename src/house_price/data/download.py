"""Download HM Land Registry Price Paid Data and extract one area.

Pipeline:
1. Download each national yearly CSV into ``data/raw/ppd/`` (skipped if already there).
2. Keep only rows in the configured area, without changing any values.
3. Write ``data/interim/ppd_<area>.parquet`` plus a JSON manifest recording the SHA-256
   of every source file, because the publisher revises yearly files each month.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from house_price.config import PPD_BASE_URL, Area
from house_price.data.schema import PPD_COLUMNS

logger = logging.getLogger(__name__)

CHUNK_BYTES = 1024 * 1024  # 1 MiB per write while streaming
READ_CHUNK_ROWS = 200_000  # rows per pandas chunk when filtering a yearly file


def yearly_url(year: int, base_url: str = PPD_BASE_URL) -> str:
    """Return the download URL of the national Price Paid Data file for ``year``."""
    return f"{base_url}/pp-{year}.csv"


def make_session() -> requests.Session:
    """Create an HTTP session that retries transient server errors with backoff."""
    retry = Retry(
        total=3,
        backoff_factor=2,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "house-price-predictor/0.1 (python-requests)"
    return session


def download_file(
    url: str,
    dest: Path,
    *,
    session: requests.Session,
    force: bool = False,
) -> bool:
    """Stream ``url`` to ``dest``. Return True if downloaded, False if it already existed.

    Data is written to ``dest.part`` and renamed only once complete, so an interrupted
    download never leaves a truncated file that looks finished.
    """
    if dest.exists() and not force:
        logger.info("Already downloaded, skipping: %s", dest.name)
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    logger.info("Downloading %s", url)

    try:
        with session.get(url, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            expected = response.headers.get("Content-Length")
            written = 0
            with part.open("wb") as fh:
                for chunk in response.iter_content(chunk_size=CHUNK_BYTES):
                    fh.write(chunk)
                    written += len(chunk)
        if expected is not None and written != int(expected):
            raise OSError(f"Incomplete download of {url}: got {written} of {expected} bytes")
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)

    logger.info("Saved %s (%.1f MB)", dest.name, written / 1e6)
    return True


def sha256sum(path: Path) -> str:
    """Return the SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def read_area(csv_path: Path, area: Area, chunksize: int = READ_CHUNK_ROWS) -> pd.DataFrame:
    """Read a Price Paid Data CSV and keep only rows inside ``area``.

    All columns are kept as strings (empty fields stay ""), so this step only selects
    rows and never reinterprets values. Type conversion belongs to the cleaning step.
    """
    kept: list[pd.DataFrame] = []
    reader = pd.read_csv(
        csv_path,
        header=None,
        dtype=str,
        keep_default_na=False,
        chunksize=chunksize,
    )
    for chunk in reader:
        if chunk.shape[1] != len(PPD_COLUMNS):
            raise ValueError(
                f"{csv_path.name}: expected {len(PPD_COLUMNS)} columns, got {chunk.shape[1]}"
            )
        chunk.columns = PPD_COLUMNS
        mask = chunk["county"] == area.county
        if area.districts:
            mask &= chunk["district"].isin(area.districts)
        kept.append(chunk[mask])

    if not kept:
        return pd.DataFrame(columns=PPD_COLUMNS, dtype=str)
    return pd.concat(kept, ignore_index=True)


def build_area_dataset(
    years: Iterable[int],
    area: Area,
    raw_dir: Path,
    interim_dir: Path,
    *,
    session: requests.Session | None = None,
    force: bool = False,
    base_url: str = PPD_BASE_URL,
) -> Path:
    """Download the yearly files, extract ``area`` and write a Parquet file plus manifest.

    Returns the path of the Parquet file.
    """
    session = session or make_session()
    ppd_dir = raw_dir / "ppd"
    frames: list[pd.DataFrame] = []
    sources: list[dict[str, Any]] = []

    for year in years:
        url = yearly_url(year, base_url)
        csv_path = ppd_dir / f"pp-{year}.csv"
        download_file(url, csv_path, session=session, force=force)

        df = read_area(csv_path, area)
        logger.info("%d: %d rows in %s", year, len(df), area.name)
        frames.append(df)
        sources.append(
            {
                "year": year,
                "url": url,
                "file": csv_path.name,
                "size_bytes": csv_path.stat().st_size,
                "sha256": sha256sum(csv_path),
                "downloaded_at": datetime.fromtimestamp(
                    csv_path.stat().st_mtime, tz=timezone.utc
                ).isoformat(timespec="seconds"),
                "area_rows": len(df),
            }
        )

    if not frames:
        raise ValueError("No years given")
    combined = pd.concat(frames, ignore_index=True)

    interim_dir.mkdir(parents=True, exist_ok=True)
    out_path = interim_dir / f"ppd_{area.name}.parquet"
    combined.to_parquet(out_path, index=False)

    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "area": {"name": area.name, "county": area.county, "districts": list(area.districts)},
        "rows": len(combined),
        "output": out_path.name,
        "sources": sources,
    }
    manifest_path = interim_dir / f"ppd_{area.name}.manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    logger.info("Wrote %d rows to %s", len(combined), out_path)
    return out_path
