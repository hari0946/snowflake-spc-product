"""Parse and validate a readings CSV. Pure apart from reading the given file/bytes.

CSV columns (header required, any case): MACHINE_ID, TAG, TS, VALUE, QUALITY, and optionally PRODUCT_ID
  TS      ISO-8601, e.g. 2026-01-01T08:00:00Z or 2026-01-01 08:00:00 (no zone = UTC)
  VALUE   number; blank = NULL
  QUALITY integer quality code
  PRODUCT_ID optional column; blank (or no column) = NULL. Routes that filter by product only see rows that have one.
  LOT_ID  optional column: the control lot of a reading (needed for the Levey-Jennings chart); blank = NULL
  LSL, USL, TARGET  optional columns: the specification limits and target of the measurement (MACHINE_ID + TAG). They are saved only for a NEW measurement, must be the
          same on every row of that measurement (blank rows are ignored), and LSL must be below USL.
Errors name spreadsheet row numbers (header = row 1).
"""
import io
from typing import BinaryIO

import numpy as np
import pandas as pd

from app.errors import InvalidInput

REQUIRED = ["MACHINE_ID", "TAG", "TS", "VALUE", "QUALITY"]
OPTIONAL = ["PRODUCT_ID", "LOT_ID", "LSL", "USL", "TARGET"]
LIMIT_COLUMNS = ["LSL", "USL", "TARGET"]


class CsvError(InvalidInput):
    pass


def parse_readings_csv(source: str | bytes | BinaryIO | io.StringIO, max_rows: int | None = None, lsl: float | None = None, usl: float | None = None) -> pd.DataFrame:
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
    for col, given_value in (("LSL", lsl), ("USL", usl)):          # limits typed on the upload page apply to a file that has no such column
        if given_value is not None and col not in df.columns:
            df[col] = repr(float(given_value))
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
    limits = {}
    for col in LIMIT_COLUMNS:
        if col not in df.columns:
            continue
        number = pd.to_numeric(df[col].replace("", None), errors="coerce")
        bad = rows((df[col] != "") & (number.isna() | ~np.isfinite(number.fillna(0))))
        if bad:
            problems.append(f"{col} is not a number on row(s) {bad}")
        limits[col] = number
    if limits and not problems:
        keyed = df[["MACHINE_ID", "TAG"]].assign(**{c: v for c, v in limits.items()})
        for col in limits:
            many = keyed.groupby(["MACHINE_ID", "TAG"])[col].nunique()
            if (many > 1).any():
                problems.append(f"{col} has different values for the same measurement: " + ", ".join(f"{m} / {t}" for (m, t), n in many.items() if n > 1)[:200])
        if "LSL" in limits and "USL" in limits:
            both = keyed.dropna(subset=["LSL", "USL"])
            wrong = rows(df.index.isin(both.index[both["LSL"] >= both["USL"]]))
            if wrong:
                problems.append(f"LSL must be below USL on row(s) {wrong}")
    if problems:
        raise CsvError("; ".join(problems))

    out = df[["MACHINE_ID", "TAG"]].copy()
    out["TS"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    out["VALUE"] = value.astype("float64")
    out["QUALITY"] = quality.astype("int64")
    products = [None if v == "" else v for v in df["PRODUCT_ID"]] if "PRODUCT_ID" in df.columns else [None] * len(df)
    out["PRODUCT_ID"] = pd.Series(products, index=out.index, dtype=object)   # object dtype keeps real None
    if "LOT_ID" in df.columns:
        out["LOT_ID"] = pd.Series([None if v == "" else v for v in df["LOT_ID"]], index=out.index, dtype=object)
    for col, number in limits.items():
        out[col] = number.astype("float64")
    return out
