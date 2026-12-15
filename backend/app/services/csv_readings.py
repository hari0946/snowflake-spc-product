# A note at the top: this file reads and checks a readings CSV file, and explains its columns.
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
# Import io, the tool for treating text and bytes like a file.
import io
# Import BinaryIO, a type name for files opened as bytes.
from typing import BinaryIO

# Import numpy, the number tool, under the short name np.
import numpy as np
# Import pandas, the table tool, under the short name pd.
import pandas as pd

# Import the error used for bad input.
from app.errors import InvalidInput

# The columns the file must have.
REQUIRED = ["MACHINE_ID", "TAG", "TS", "VALUE", "QUALITY"]
# The columns the file may have.
OPTIONAL = ["PRODUCT_ID", "LOT_ID", "LSL", "USL", "TARGET"]
# The limit columns of the file.
LIMIT_COLUMNS = ["LSL", "USL", "TARGET"]


# Define the error used when this file is wrong.
class CsvError(InvalidInput):
    # It needs no extra code, only its own name.
    pass


# Define the function that reads and checks the readings file.
def parse_readings_csv(source: str | bytes | BinaryIO | io.StringIO, max_rows: int | None = None, lsl: float | None = None, usl: float | None = None) -> pd.DataFrame:
    # A description of the table it returns.
    """Returns MACHINE_ID, TAG (str), TS (naive UTC), VALUE (float64, NaN for blank), QUALITY (int64) and
    PRODUCT_ID (str or None)."""
    # If the source is raw bytes, do the next line.
    if isinstance(source, bytes):
        # Wrap the bytes so they can be read like a file.
        source = io.BytesIO(source)
    # Try to read the file.
    try:
        # Read the CSV into a table, keeping every cell as text.
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    # If the file cannot be read, do the next line.
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        # Raise an error saying the file is not a readable CSV.
        raise CsvError(f"the file is not a readable CSV: {e}") from None
    # Make every column name capital letters without extra spaces.
    df.columns = [str(c).strip().upper() for c in df.columns]
    # List the required columns that are missing.
    missing = [c for c in REQUIRED if c not in df.columns]
    # If any is missing, do the next line.
    if missing:
        # Raise an error listing the missing columns and the ones found.
        raise CsvError(f"missing column(s) {missing}; found {list(df.columns)}")
    # Keep the required columns and the optional ones that exist.
    df = df[REQUIRED + [c for c in OPTIONAL if c in df.columns]].copy()
    # For the lower and upper limits typed on the page, do the next lines.
    for col, given_value in (("LSL", lsl), ("USL", usl)):          # limits typed on the upload page apply to a file that has no such column
        # If a limit was typed and the file has no such column, do the next line.
        if given_value is not None and col not in df.columns:
            # Add the column with the typed limit.
            df[col] = repr(float(given_value))
    # Go through each column.
    for c in df.columns:
        # Remove the extra spaces around every value.
        df[c] = df[c].str.strip()
    # If the table has no rows, do the next line.
    if df.empty:
        # Raise an error saying there are no data rows.
        raise CsvError("the file has no data rows")
    # If there is a row limit and the file has more rows, do the next line.
    if max_rows is not None and len(df) > max_rows:
        # Raise an error saying how many rows there are and the limit.
        raise CsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")

    # Start a list of problems found.
    problems = []

    # Define a helper that lists the spreadsheet rows where a test is true.
    def rows(mask) -> list[int]:
        # Return up to five row numbers, counting the header as row 1.
        return [int(i) + 2 for i in df.index[mask][:5]]

    # Go through the machine and tag columns.
    for col in ("MACHINE_ID", "TAG"):
        # Find the rows where the column is blank.
        bad = rows(df[col] == "")
        # If there are some, do the next line.
        if bad:
            # Add a problem naming the column and rows.
            problems.append(f"{col} is blank on row(s) {bad}")
    # Turn the TS column into dates and times in UTC.
    ts = pd.to_datetime(df["TS"], utc=True, errors="coerce", format="mixed")
    # Find the rows where the date cannot be read.
    bad = rows(ts.isna())
    # If there are some, do the next line.
    if bad:
        # Add a problem about the TS column.
        problems.append(f"TS cannot be parsed on row(s) {bad}")
    # Turn the values into numbers, blank stays empty.
    value = pd.to_numeric(df["VALUE"].replace("", None), errors="coerce")
    # Find the rows where a value was written but is not a number.
    bad = rows((df["VALUE"] != "") & value.isna())
    # If there are some, do the next line.
    if bad:
        # Add a problem about the VALUE column.
        problems.append(f"VALUE is not a number on row(s) {bad}")
    # Turn the quality codes into numbers.
    quality = pd.to_numeric(df["QUALITY"].replace("", None), errors="coerce")
    # Find the rows where the quality is not a whole number.
    bad = rows(quality.isna() | (quality % 1 != 0))
    # If there are some, do the next line.
    if bad:
        # Add a problem about the QUALITY column.
        problems.append(f"QUALITY must be an integer on row(s) {bad}")
    # Start a table for the limits.
    limits = {}
    # Go through the limit columns.
    for col in LIMIT_COLUMNS:
        # If the file does not have the column, do the next line.
        if col not in df.columns:
            # Skip it.
            continue
        # Turn the column into numbers.
        number = pd.to_numeric(df[col].replace("", None), errors="coerce")
        # Find the rows where a limit was written but is not a number.
        bad = rows((df[col] != "") & (number.isna() | ~np.isfinite(number.fillna(0))))
        # If there are some, do the next line.
        if bad:
            # Add a problem about the column.
            problems.append(f"{col} is not a number on row(s) {bad}")
        # Keep the numbers.
        limits[col] = number
    # If there are limits and no problems so far, check them.
    if limits and not problems:
        # Pair the limits with their machine and tag.
        keyed = df[["MACHINE_ID", "TAG"]].assign(**{c: v for c, v in limits.items()})
        # Go through each limit column.
        for col in limits:
            # Count the different values of the limit for each measurement.
            many = keyed.groupby(["MACHINE_ID", "TAG"])[col].nunique()
            # If some measurement has more than one value, do the next line.
            if (many > 1).any():
                # Add a problem naming those measurements.
                problems.append(f"{col} has different values for the same measurement: " + ", ".join(f"{m} / {t}" for (m, t), n in many.items() if n > 1)[:200])
        # If both lower and upper limits exist, do the next lines.
        if "LSL" in limits and "USL" in limits:
            # Take the rows that have both limits.
            both = keyed.dropna(subset=["LSL", "USL"])
            # Find the rows where the lower limit is not below the upper limit.
            wrong = rows(df.index.isin(both.index[both["LSL"] >= both["USL"]]))
            # If there are some, do the next line.
            if wrong:
                # Add a problem naming the rows.
                problems.append(f"LSL must be below USL on row(s) {wrong}")
    # If any problems were found, do the next line.
    if problems:
        # Raise one error that lists all the problems.
        raise CsvError("; ".join(problems))

    # Start the final table with the machine and the tag.
    out = df[["MACHINE_ID", "TAG"]].copy()
    # Add the time as UTC without a time zone.
    out["TS"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    # Add the value as a decimal number.
    out["VALUE"] = value.astype("float64")
    # Add the quality as a whole number.
    out["QUALITY"] = quality.astype("int64")
    # Take the products, using nothing for blank ones or when there is no column.
    products = [None if v == "" else v for v in df["PRODUCT_ID"]] if "PRODUCT_ID" in df.columns else [None] * len(df)
    # Add the products, keeping real empty values.
    out["PRODUCT_ID"] = pd.Series(products, index=out.index, dtype=object)   # object dtype keeps real None
    # If the file has a LOT_ID column, do the next line.
    if "LOT_ID" in df.columns:
        # Add the lots, with nothing for blank ones.
        out["LOT_ID"] = pd.Series([None if v == "" else v for v in df["LOT_ID"]], index=out.index, dtype=object)
    # Go through the limits.
    for col, number in limits.items():
        # Add each limit as a decimal number.
        out[col] = number.astype("float64")
    # Return the final table.
    return out
