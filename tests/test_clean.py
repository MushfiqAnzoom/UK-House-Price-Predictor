"""Tests for cleaning and validation of the Price Paid Data extract."""

from __future__ import annotations

import pandas as pd
import pytest

from house_price.data.clean import (
    CLEAN_COLUMNS,
    PRICE_MAX,
    PRICE_MIN,
    DataValidationError,
    clean,
    validate,
)
from house_price.data.schema import PPD_COLUMNS

_counter = iter(range(1, 1_000_000))


def raw_row(**overrides: str) -> dict[str, str]:
    """A valid raw row (all strings, as in the extract). Override any field."""
    n = next(_counter)
    row = {
        "transaction_id": f"{{00000000-0000-0000-0000-{n:012d}}}",
        "price": "400000",
        "date_of_transfer": "2024-03-15 00:00",
        "postcode": "E6 1AA",
        "property_type": "T",
        "old_new": "N",
        "duration": "F",
        "paon": str(n),  # distinct address per row unless overridden
        "saon": "",
        "street": "EXAMPLE ROAD",
        "locality": "",
        "town_city": "LONDON",
        "district": "NEWHAM",
        "county": "GREATER LONDON",
        "ppd_category_type": "A",
        "record_status": "A",
    }
    row.update(overrides)
    return row


def raw_frame(*rows: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=PPD_COLUMNS)


def removed_by(report_steps: list[dict], prefix: str) -> int:
    (step,) = [s for s in report_steps if str(s["step"]).startswith(prefix)]
    return int(step["removed"])


def test_valid_rows_pass_through_with_types() -> None:
    out, report = clean(raw_frame(raw_row(), raw_row(price="250000", property_type="F")))

    assert list(out.columns) == CLEAN_COLUMNS
    assert len(out) == 2
    assert out["price"].dtype == "int64"
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
    assert out.loc[0, "date"] == pd.Timestamp("2024-03-15")
    assert report.input_rows == report.output_rows == 2


def test_drops_category_b() -> None:
    out, report = clean(raw_frame(raw_row(), raw_row(ppd_category_type="B")))
    assert len(out) == 1
    assert removed_by(report.steps, "standard sales only") == 1


def test_drops_deleted_records() -> None:
    out, _ = clean(raw_frame(raw_row(), raw_row(record_status="D")))
    assert len(out) == 1


@pytest.mark.parametrize("postcode", ["", "NOT A POSTCODE", "E6"])
def test_drops_missing_or_invalid_postcode(postcode: str) -> None:
    out, _ = clean(raw_frame(raw_row(), raw_row(postcode=postcode)))
    assert len(out) == 1


def test_normalises_postcode_case_and_whitespace() -> None:
    out, _ = clean(raw_frame(raw_row(postcode="  e6 1aa ")))
    assert out.loc[0, "postcode"] == "E6 1AA"


def test_drops_other_property_type_and_unknown_tenure() -> None:
    out, _ = clean(raw_frame(raw_row(), raw_row(property_type="O"), raw_row(duration="U")))
    assert len(out) == 1


def test_drops_duplicate_sale_keeping_first() -> None:
    first = raw_row(paon="10")
    repeat = raw_row(paon="10")  # same address, date and price; different transaction_id
    out, report = clean(raw_frame(first, repeat))

    assert out["transaction_id"].tolist() == [first["transaction_id"]]
    assert removed_by(report.steps, "drop duplicate sales") == 1


def test_same_address_different_date_is_not_a_duplicate() -> None:
    out, _ = clean(
        raw_frame(raw_row(paon="10"), raw_row(paon="10", date_of_transfer="2025-01-10 00:00"))
    )
    assert len(out) == 2


@pytest.mark.parametrize(
    ("price", "kept"),
    [
        (str(PRICE_MIN - 1), False),
        (str(PRICE_MIN), True),
        (str(PRICE_MAX), True),
        (str(PRICE_MAX + 1), False),
    ],
)
def test_price_bounds_are_inclusive(price: str, kept: bool) -> None:
    out, _ = clean(raw_frame(raw_row(), raw_row(price=price)))
    assert len(out) == (2 if kept else 1)


def test_malformed_price_raises_instead_of_dropping() -> None:
    with pytest.raises(ValueError):
        clean(raw_frame(raw_row(price="four hundred")))


def test_malformed_date_raises_instead_of_dropping() -> None:
    with pytest.raises(ValueError):
        clean(raw_frame(raw_row(date_of_transfer="15/03/2024")))


def test_output_sorted_by_date() -> None:
    out, _ = clean(
        raw_frame(
            raw_row(date_of_transfer="2025-06-01 00:00"),
            raw_row(date_of_transfer="2019-01-01 00:00"),
        )
    )
    assert out["date"].is_monotonic_increasing


def test_report_counts_add_up() -> None:
    rows = [raw_row(), raw_row(ppd_category_type="B"), raw_row(postcode=""), raw_row(price="1")]
    out, report = clean(raw_frame(*rows))

    assert report.input_rows == 4
    assert report.output_rows == len(out) == 1
    assert sum(int(s["removed"]) for s in report.steps) == 3
    assert report.to_dict()["output_rows"] == 1


# ---- validate --------------------------------------------------------------------------


def valid_clean_frame() -> pd.DataFrame:
    out, _ = clean(raw_frame(raw_row(), raw_row(property_type="F", duration="L")))
    return out


def test_validate_accepts_clean_output() -> None:
    validate(valid_clean_frame())


def test_validate_reports_every_problem() -> None:
    df = valid_clean_frame()
    df.loc[0, "price"] = 1
    df.loc[1, "old_new"] = "X"
    df.loc[1, "transaction_id"] = df.loc[0, "transaction_id"]

    with pytest.raises(DataValidationError) as exc:
        validate(df)
    message = str(exc.value)
    assert "prices outside" in message
    assert "old_new has unexpected values ['X']" in message
    assert "duplicate transaction_id" in message


def test_validate_rejects_wrong_columns() -> None:
    with pytest.raises(DataValidationError, match="columns"):
        validate(valid_clean_frame().drop(columns=["district"]))


def test_validate_rejects_empty_frame() -> None:
    with pytest.raises(DataValidationError, match="no rows"):
        validate(valid_clean_frame().iloc[0:0])
