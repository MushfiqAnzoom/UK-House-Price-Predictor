"""Clean and validate the Price Paid Data area extract.

Input: the raw area extract (all columns strings, exactly as published).
Output: one row per standard residential sale, with typed columns ready for modelling.

Every rule records how many rows it removed, so the cleaning is auditable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

# Fixed bounds rather than quantiles: quantiles computed on the full dataset would leak
# information from the future test period into the cleaning of training data.
PRICE_MIN = 50_000
PRICE_MAX = 5_000_000

POSTCODE_PATTERN = r"[A-Z]{1,2}[0-9][A-Z0-9]? [0-9][A-Z]{2}"
PROPERTY_TYPES = frozenset({"D", "S", "T", "F"})  # "O" (other) is excluded
OLD_NEW_CODES = frozenset({"Y", "N"})
DURATION_CODES = frozenset({"F", "L"})
DATE_FORMAT = "%Y-%m-%d %H:%M"

# The same address, date and price appearing twice is one sale registered twice.
DUPLICATE_SALE_KEY = ["postcode", "paon", "saon", "street", "date_of_transfer", "price"]

CLEAN_COLUMNS = [
    "transaction_id",
    "date",
    "price",
    "postcode",
    "property_type",
    "old_new",
    "duration",
    "district",
]


class DataValidationError(ValueError):
    """Raised when cleaned data breaks one or more expectations."""


@dataclass
class CleaningReport:
    """Row counts before and after each cleaning rule."""

    input_rows: int
    steps: list[dict[str, int | str]] = field(default_factory=list)

    @property
    def output_rows(self) -> int:
        return int(self.steps[-1]["rows_after"]) if self.steps else self.input_rows

    def record(self, step: str, before: int, after: int) -> None:
        self.steps.append(
            {"step": step, "rows_before": before, "rows_after": after, "removed": before - after}
        )

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "output_rows": self.output_rows}


def clean(
    df: pd.DataFrame,
    price_min: int = PRICE_MIN,
    price_max: int = PRICE_MAX,
) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply the cleaning rules to a raw extract. Returns the clean data and a report.

    Malformed prices or dates raise an error instead of being dropped: they mean the
    source format changed, which should stop the pipeline rather than shrink the data.
    """
    report = CleaningReport(input_rows=len(df))
    df = df.copy()

    def keep(mask: pd.Series, step: str) -> None:
        nonlocal df
        before = len(df)
        df = df[mask]
        report.record(step, before, len(df))

    keep(df["ppd_category_type"] == "A", "standard sales only (drop category B)")
    keep(df["record_status"] != "D", "drop deleted records")

    df["postcode"] = df["postcode"].str.strip().str.upper()
    keep(df["postcode"].str.fullmatch(POSTCODE_PATTERN), "drop missing or invalid postcode")
    keep(df["property_type"].isin(PROPERTY_TYPES), "drop property type other")
    keep(df["duration"].isin(DURATION_CODES), "drop unknown tenure")
    keep(~df.duplicated(DUPLICATE_SALE_KEY), "drop duplicate sales")

    df["price"] = pd.to_numeric(df["price"], errors="raise").astype("int64")
    df["date"] = pd.to_datetime(df["date_of_transfer"], format=DATE_FORMAT, errors="raise")
    keep(df["price"].between(price_min, price_max), f"price between {price_min} and {price_max}")

    out = df[CLEAN_COLUMNS].sort_values(["date", "transaction_id"]).reset_index(drop=True)
    validate(out, price_min=price_min, price_max=price_max)
    return out, report


def validate(df: pd.DataFrame, price_min: int = PRICE_MIN, price_max: int = PRICE_MAX) -> None:
    """Check cleaned data against expectations. Raises listing every failure found."""
    errors: list[str] = []

    if list(df.columns) != CLEAN_COLUMNS:
        raise DataValidationError(f"columns {list(df.columns)} != expected {CLEAN_COLUMNS}")

    if df.empty:
        errors.append("no rows")
    if df.isna().any().any():
        errors.append(f"missing values in {df.columns[df.isna().any()].tolist()}")
    if not pd.api.types.is_integer_dtype(df["price"]):
        errors.append(f"price dtype is {df['price'].dtype}, expected integer")
    elif not df["price"].between(price_min, price_max).all():
        errors.append(f"prices outside [{price_min}, {price_max}]")
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        errors.append(f"date dtype is {df['date'].dtype}, expected datetime")
    if df["transaction_id"].duplicated().any():
        errors.append(f"{df['transaction_id'].duplicated().sum()} duplicate transaction_id")

    for col, allowed in [
        ("property_type", PROPERTY_TYPES),
        ("old_new", OLD_NEW_CODES),
        ("duration", DURATION_CODES),
    ]:
        unexpected = set(df[col].dropna().unique()) - allowed
        if unexpected:
            errors.append(f"{col} has unexpected values {sorted(unexpected)}")

    bad_postcodes = ~df["postcode"].astype(str).str.fullmatch(POSTCODE_PATTERN)
    if bad_postcodes.any():
        errors.append(f"{bad_postcodes.sum()} postcodes do not match the UK format")
    if (df["district"].astype(str).str.strip() == "").any():
        errors.append("empty district values")

    if errors:
        raise DataValidationError("; ".join(errors))
