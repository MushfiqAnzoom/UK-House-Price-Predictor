"""Tests for the Price Paid Data download and area extraction. No network access."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
import pytest
import requests

from house_price.config import EAST_LONDON, Area
from house_price.data.download import (
    build_area_dataset,
    download_file,
    read_area,
    sha256sum,
    yearly_url,
)
from house_price.data.schema import PPD_COLUMNS

FIXTURE = Path(__file__).parent / "fixtures" / "pp_sample.csv"


class FakeResponse:
    """Minimal stand-in for a streamed ``requests.Response``."""

    def __init__(self, body: bytes, status: int = 200, content_length: int | None = None):
        self._body = body
        self.status_code = status
        length = len(body) if content_length is None else content_length
        self.headers = {"Content-Length": str(length)}

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int) -> Iterator[bytes]:
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]


class FakeSession:
    """Serves the same response for every URL and records what was requested."""

    def __init__(self, response: FakeResponse):
        self.response = response
        self.requested: list[str] = []

    def get(self, url: str, **kwargs: object) -> FakeResponse:
        self.requested.append(url)
        return self.response


def test_yearly_url() -> None:
    assert yearly_url(2024, "https://example.test") == "https://example.test/pp-2024.csv"


# ---- read_area -------------------------------------------------------------------------


def test_read_area_keeps_only_configured_districts() -> None:
    df = read_area(FIXTURE, EAST_LONDON)

    assert list(df.columns) == PPD_COLUMNS
    assert sorted(df["district"]) == ["NEWHAM", "NEWHAM", "REDBRIDGE", "TOWER HAMLETS"]
    assert (df["county"] == "GREATER LONDON").all()


def test_read_area_keeps_values_as_raw_strings() -> None:
    df = read_area(FIXTURE, EAST_LONDON).set_index("transaction_id")
    row = df.loc["{00000000-0000-0000-0000-000000000003}"]

    assert row["price"] == "275000"  # not converted to a number
    assert row["saon"] == "FLAT 2, BLOCK A"  # comma inside quotes parsed correctly
    assert row["locality"] == "EAST HAM"
    assert df.loc["{00000000-0000-0000-0000-000000000001}", "saon"] == ""  # not NaN


def test_read_area_without_districts_keeps_whole_county() -> None:
    df = read_area(FIXTURE, Area(name="london", county="GREATER LONDON"))
    assert len(df) == 5


def test_read_area_small_chunks_give_same_result() -> None:
    expected = read_area(FIXTURE, EAST_LONDON)
    chunked = read_area(FIXTURE, EAST_LONDON, chunksize=2)
    pd.testing.assert_frame_equal(chunked, expected)


def test_read_area_rejects_unexpected_column_count(tmp_path: Path) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text('"a","b","c"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected 16 columns"):
        read_area(bad, EAST_LONDON)


# ---- download_file ---------------------------------------------------------------------


def test_download_file_writes_file_atomically(tmp_path: Path) -> None:
    dest = tmp_path / "sub" / "pp-2024.csv"
    session = FakeSession(FakeResponse(b"x" * 3_000_000))

    assert download_file("https://example.test/f", dest, session=session) is True
    assert dest.read_bytes() == b"x" * 3_000_000
    assert not (tmp_path / "sub" / "pp-2024.csv.part").exists()


def test_download_file_skips_existing_unless_forced(tmp_path: Path) -> None:
    dest = tmp_path / "pp-2024.csv"
    dest.write_bytes(b"old")
    session = FakeSession(FakeResponse(b"new"))

    assert download_file("https://example.test/f", dest, session=session) is False
    assert dest.read_bytes() == b"old"
    assert session.requested == []

    assert download_file("https://example.test/f", dest, session=session, force=True) is True
    assert dest.read_bytes() == b"new"


def test_download_file_truncated_leaves_no_file(tmp_path: Path) -> None:
    dest = tmp_path / "pp-2024.csv"
    session = FakeSession(FakeResponse(b"short", content_length=999))

    with pytest.raises(OSError, match="Incomplete download"):
        download_file("https://example.test/f", dest, session=session)
    assert list(tmp_path.iterdir()) == []


def test_download_file_http_error_leaves_no_file(tmp_path: Path) -> None:
    dest = tmp_path / "pp-2024.csv"
    session = FakeSession(FakeResponse(b"not found", status=404))

    with pytest.raises(requests.HTTPError):
        download_file("https://example.test/f", dest, session=session)
    assert list(tmp_path.iterdir()) == []


# ---- build_area_dataset ----------------------------------------------------------------


def test_build_area_dataset_writes_parquet_and_manifest(tmp_path: Path) -> None:
    session = FakeSession(FakeResponse(FIXTURE.read_bytes()))

    out = build_area_dataset(
        years=[2023, 2024],
        area=EAST_LONDON,
        raw_dir=tmp_path / "raw",
        interim_dir=tmp_path / "interim",
        session=session,
        base_url="https://example.test",
    )

    assert session.requested == [
        "https://example.test/pp-2023.csv",
        "https://example.test/pp-2024.csv",
    ]
    df = pd.read_parquet(out)
    assert len(df) == 8  # 4 matching rows per year x 2 years
    assert list(df.columns) == PPD_COLUMNS

    manifest = json.loads((tmp_path / "interim" / "ppd_east_london.manifest.json").read_text())
    assert manifest["rows"] == 8
    assert manifest["area"]["districts"] == list(EAST_LONDON.districts)
    assert [s["year"] for s in manifest["sources"]] == [2023, 2024]
    raw_2024 = tmp_path / "raw" / "ppd" / "pp-2024.csv"
    assert manifest["sources"][1]["sha256"] == sha256sum(raw_2024)
