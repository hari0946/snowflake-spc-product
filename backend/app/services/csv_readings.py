"""Parse and validate a readings CSV. Pure apart from reading the given file/bytes.

CSV columns (header required, any case): MACHINE_ID, TAG, TS, VALUE, QUALITY, and optionally PRODUCT_ID
  TS      ISO-8601, e.g. 2026-01-01T08:00:00Z or 2026-01-01 08:00:00 (no zone = UTC)
  VALUE   number; blank = NULL
  QUALITY integer quality code
  PRODUCT_ID optional column; blank (or no column) = NULL. Routes that filter by product only see rows that have one.
Errors name spreadsheet row numbers (header = row 1).
"""
import io
from typing import BinaryIO

import pandas as pd

from app.errors import InvalidInput

REQUIRED = ["MACHINE_ID", "TAG", "TS", "VALUE", "QUALITY"]
OPTIONAL = ["PRODUCT_ID"]


class CsvError(InvalidInput):
    pass


def parse_readings_csv(source: str | bytes | BinaryIO | io.StringIO, max_rows: int | None = None) -> pd.DataFrame:
    """Returns MACHINE_ID, TAG (str), TS (naive UTC), VALUE (float64, NaN for blank), QUALITY (int64) and
    PRODUCT_ID (str or None)."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    try:
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise CsvError(f"the file is not a readable CSV: {e}") from None
    df.columns = [str(c).strip().upper() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise CsvError(f"missing column(s) {missing}; found {list(df.columns)}")
    df = df[REQUIRED + [c for c in OPTIONAL if c in df.columns]].copy()
    for c in df.columns:
        df[c] = df[c].str.strip()
    if df.empty:
        raise CsvError("the file has no data rows")
    if max_rows is not None and len(df) > max_rows:
        raise CsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")

    problems = []

    def rows(mask) -> list[int]:
        return [int(i) + 2 for i in df.index[mask][:5]]

    for col in ("MACHINE_ID", "TAG"):
        bad = rows(df[col] == "")
        if bad:
            problems.append(f"{col} is blank on row(s) {bad}")
    ts = pd.to_datetime(df["TS"], utc=True, errors="coerce", format="mixed")
    bad = rows(ts.isna())
    if bad:
        problems.append(f"TS cannot be parsed on row(s) {bad}")
    value = pd.to_numeric(df["VALUE"].replace("", None), errors="coerce")
    bad = rows((df["VALUE"] != "") & value.isna())
    if bad:
        problems.append(f"VALUE is not a number on row(s) {bad}")
    quality = pd.to_numeric(df["QUALITY"].replace("", None), errors="coerce")
    bad = rows(quality.isna() | (quality % 1 != 0))
    if bad:
        problems.append(f"QUALITY must be an integer on row(s) {bad}")
    if problems:
        raise CsvError("; ".join(problems))

    out = df[["MACHINE_ID", "TAG"]].copy()
    out["TS"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    out["VALUE"] = value.astype("float64")
    out["QUALITY"] = quality.astype("int64")
    products = [None if v == "" else v for v in df["PRODUCT_ID"]] if "PRODUCT_ID" in df.columns else [None] * len(df)
    out["PRODUCT_ID"] = pd.Series(products, index=out.index, dtype=object)   # object dtype keeps real None
    return out
