"""Column layout of the HM Land Registry Price Paid Data CSV files.

The files have no header row. Verified against pp-2025.csv: every row has 16 fields
(the published guidance lists record_status as monthly-only, but yearly files include it).
"""

PPD_COLUMNS: list[str] = [
    "transaction_id",  # unique reference for the sale
    "price",  # sale price on the transfer deed, GBP
    "date_of_transfer",  # completion date, "YYYY-MM-DD 00:00"
    "postcode",
    "property_type",  # D detached, S semi, T terraced, F flat/maisonette, O other
    "old_new",  # Y new build, N established
    "duration",  # F freehold, L leasehold
    "paon",  # primary address (house number or name)
    "saon",  # secondary address (flat number)
    "street",
    "locality",
    "town_city",
    "district",
    "county",
    "ppd_category_type",  # A standard sale, B additional (repossessions, buy-to-let, ...)
    "record_status",  # A addition, C change, D delete
]
