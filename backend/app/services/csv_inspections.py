# A note at the top: this file reads and checks a CSV file of inspection counts, and explains its columns.
"""Parse and validate an inspection counts CSV (the records behind the P, NP, C, U, Laney, Z and exact-limits charts). Pure apart from reading the file.

CSV columns (header required, any case): MACHINE_ID, TAG, TS, SAMPLE_SIZE, and at least one of DEFECTIVES (items found bad) and DEFECTS (defects found);
OPPORTUNITIES (defect opportunities per item) is optional.
  TS           ISO-8601, e.g. 2026-01-01T08:00:00Z or 2026-01-01 08:00:00 (no zone = UTC)
  SAMPLE_SIZE  whole number, at least 1: how many items were inspected
  DEFECTIVES   whole number, 0 to SAMPLE_SIZE; blank = not recorded
  DEFECTS      whole number, 0 or more; blank = not recorded
  OPPORTUNITIES whole number, at least 1; blank = not recorded
Errors name spreadsheet row numbers (header = row 1). Nothing is made up: a blank stays blank.
"""
# Import io, the tool for treating text and bytes like a file.
import io
# Import BinaryIO, a type name for files opened as bytes.
from typing import BinaryIO

# Import pandas, the table tool, under the short name pd.
import pandas as pd

# Import the error used for bad input.
from app.errors import InvalidInput

# The columns the file must have.
REQUIRED = ["MACHINE_ID", "TAG", "TS", "SAMPLE_SIZE"]
# The count columns; at least one is needed.
COUNTS = ["DEFECTIVES", "DEFECTS"]
# The optional column.
OPTIONAL = ["OPPORTUNITIES"]


# Define the error used when this file is wrong.
class InspectionCsvError(InvalidInput):
    # It needs no extra code, only its own name.
    pass


# Define the function that reads and checks the inspections file.
def parse_inspections_csv(source: str | bytes | BinaryIO | io.StringIO | None, max_rows: int | None = None, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    # A description of the table it returns.
    """Returns MACHINE_ID, TAG (str), TS (naive UTC) and SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES (float64, NaN for blank)."""
    # If rows of a combined file were given, do the next line.
    if frame is not None:                       # rows of a combined file, with their spreadsheet row numbers kept in the index
        # Use a copy of them.
        df = frame.copy()
    # Otherwise read the file.
    else:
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
            raise InspectionCsvError(f"the file is not a readable CSV: {e}") from None
        # Make every column name capital letters without extra spaces.
        df.columns = [str(c).strip().upper() for c in df.columns]
    # List the required columns that are missing.
    missing = [c for c in REQUIRED if c not in df.columns]
    # If any is missing, do the next line.
    if missing:
        # Raise an error listing the missing columns and the ones found.
        raise InspectionCsvError(f"missing column(s) {missing}; found {list(df.columns)}")
    # If neither count column exists, do the next line.
    if not any(c in df.columns for c in COUNTS):
        # Raise an error asking for DEFECTIVES, DEFECTS or both.
        raise InspectionCsvError("the file needs a DEFECTIVES column (bad items) or a DEFECTS column (defects), or both")
    # List the columns to keep.
    keep = REQUIRED + [c for c in COUNTS + OPTIONAL if c in df.columns]
    # Keep only those columns.
    df = df[keep].copy()
    # Go through each column.
    for c in df.columns:
        # Remove the extra spaces around every value.
        df[c] = df[c].str.strip()
    # If the table has no rows, do the next line.
    if df.empty:
        # Raise an error saying there are no data rows.
        raise InspectionCsvError("the file has no data rows")
    # If there is a row limit and the file has more rows, do the next line.
    if max_rows is not None and len(df) > max_rows:
        # Raise an error saying how many rows there are and the limit.
        raise InspectionCsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")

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

    # Define a helper that checks a column of whole numbers.
    def number(col: str, minimum: float, required: bool) -> pd.Series:
        # If the column does not exist, do the next line.
        if col not in df.columns:
            # Return a column of empty numbers.
            return pd.Series(float("nan"), index=df.index, dtype="float64")
        # Turn the column into numbers.
        values = pd.to_numeric(df[col].replace("", None), errors="coerce")
        # Find the blank cells.
        blank = df[col] == ""
        # Find the cells that are not whole numbers or are too small.
        wrong = ~blank & (values.isna() | (values % 1 != 0) | (values < minimum))
        # If the column is required, do the next line.
        if required:
            # Count blank cells as wrong too.
            wrong = wrong | blank
        # List the rows that are wrong.
        bad_rows = rows(wrong)
        # If there are some, do the next line.
        if bad_rows:
            # Add a problem naming the column, the minimum and the rows.
            problems.append(f"{col} must be a whole number of {int(minimum)} or more{'' if required else ' (or blank)'} on row(s) {bad_rows}")
        # Return the numbers as decimals.
        return values.astype("float64")

    # Check and read the sample sizes.
    size = number("SAMPLE_SIZE", 1, True)
    # Check and read the defectives.
    defectives = number("DEFECTIVES", 0, False)
    # Check and read the defects.
    defects = number("DEFECTS", 0, False)
    # Check and read the opportunities.
    opportunities = number("OPPORTUNITIES", 1, False)
    # Find the rows where defectives are more than the sample size.
    over = rows(defectives > size)
    # If there are some, do the next line.
    if over:
        # Add a problem naming the rows.
        problems.append(f"DEFECTIVES is larger than SAMPLE_SIZE on row(s) {over}")
    # Find the rows where both counts are blank.
    neither = rows(defectives.isna() & defects.isna())
    # If there are some, do the next line.
    if neither:
        # Add a problem naming the rows.
        problems.append(f"both DEFECTIVES and DEFECTS are blank on row(s) {neither}")
    # If any problems were found, do the next line.
    if problems:
        # Raise one error that lists all the problems.
        raise InspectionCsvError("; ".join(problems))

    # Start the final table with the machine and the tag.
    out = df[["MACHINE_ID", "TAG"]].copy()
    # Add the time as UTC without a time zone.
    out["TS"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    # Add the sample size, defectives, defects and opportunities.
    out["SAMPLE_SIZE"], out["DEFECTIVES"], out["DEFECTS"], out["OPPORTUNITIES"] = size, defectives, defects, opportunities
    # Return the final table.
    return out
