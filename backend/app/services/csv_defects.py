# A note at the top: this file reads and checks a CSV file of defect classes and counts, and explains its columns.
"""Parse and validate a defect classes and counts CSV (the records behind the Demerit and Pareto charts). Pure apart from reading the file.

CSV columns (header required, any case): MACHINE_ID, TAG, TS, DEFECT_CLASS, DEFECT_COUNT, WEIGHT.
  MACHINE_ID, TAG, TS  name the inspection (an inspection counts file must already have been uploaded with the same three values)
  DEFECT_CLASS         the name of the kind of defect, such as SCRATCH or DENT
  DEFECT_COUNT         whole number, 0 or more: how many defects of that class were found in that inspection
  WEIGHT               the demerit weight of the class (a number above 0); a class must have the same weight on every row
Errors name spreadsheet row numbers (header = row 1).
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
REQUIRED = ["MACHINE_ID", "TAG", "TS", "DEFECT_CLASS", "DEFECT_COUNT", "WEIGHT"]


# Define the error used when this file is wrong.
class DefectCsvError(InvalidInput):
    # It needs no extra code, only its own name.
    pass


# Define the function that reads and checks the defects file.
def parse_defects_csv(source: str | bytes | BinaryIO | io.StringIO | None, max_rows: int | None = None, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    # A description of the table it returns.
    """Returns MACHINE_ID, TAG, DEFECT_CLASS (str), TS (naive UTC), DEFECT_COUNT (int64) and WEIGHT (float64)."""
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
            raise DefectCsvError(f"the file is not a readable CSV: {e}") from None
        # Make every column name capital letters without extra spaces.
        df.columns = [str(c).strip().upper() for c in df.columns]
    # List the required columns that are missing.
    missing = [c for c in REQUIRED if c not in df.columns]
    # If any is missing, do the next line.
    if missing:
        # Raise an error listing the missing columns and the ones found.
        raise DefectCsvError(f"missing column(s) {missing}; found {list(df.columns)}")
    # Keep only the required columns.
    df = df[REQUIRED].copy()
    # Go through each column.
    for c in df.columns:
        # Remove the extra spaces around every value.
        df[c] = df[c].str.strip()
    # If the table has no rows, do the next line.
    if df.empty:
        # Raise an error saying there are no data rows.
        raise DefectCsvError("the file has no data rows")
    # If there is a row limit and the file has more rows, do the next line.
    if max_rows is not None and len(df) > max_rows:
        # Raise an error saying how many rows there are and the limit.
        raise DefectCsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")

    # Start a list of problems found.
    problems = []

    # Define a helper that lists the spreadsheet rows where a test is true.
    def rows(mask) -> list[int]:
        # Return up to five row numbers, counting the header as row 1.
        return [int(i) + 2 for i in df.index[mask][:5]]

    # Go through the machine, tag and defect class columns.
    for col in ("MACHINE_ID", "TAG", "DEFECT_CLASS"):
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
    # Turn the defect counts into numbers.
    count = pd.to_numeric(df["DEFECT_COUNT"].replace("", None), errors="coerce")
    # Find the rows where the count is not a whole number of 0 or more.
    bad = rows(count.isna() | (count % 1 != 0) | (count < 0))
    # If there are some, do the next line.
    if bad:
        # Add a problem about the DEFECT_COUNT column.
        problems.append(f"DEFECT_COUNT must be a whole number of 0 or more on row(s) {bad}")
    # Turn the weights into numbers.
    weight = pd.to_numeric(df["WEIGHT"].replace("", None), errors="coerce")
    # Find the rows where the weight is not above 0.
    bad = rows(weight.isna() | ~(weight > 0))
    # If there are some, do the next line.
    if bad:
        # Add a problem about the WEIGHT column.
        problems.append(f"WEIGHT must be a number above 0 on row(s) {bad}")
    # Add the weight and the time to a working copy of the table.
    keyed = df.assign(_w=weight, _s=ts)
    # Count how many different weights each defect class has.
    mixed = keyed.groupby(["MACHINE_ID", "TAG", "DEFECT_CLASS"])["_w"].nunique()
    # If any class has more than one weight, do the next line.
    if (mixed > 1).any():
        # Add a problem that names those classes.
        problems.append("a defect class has different WEIGHT values: " + ", ".join(f"{m} / {t} / {c}" for (m, t, c), n in mixed.items() if n > 1)[:200])
    # Find the rows where the same inspection and defect class appear again.
    twice = rows(keyed.duplicated(["MACHINE_ID", "TAG", "DEFECT_CLASS", "_s"], keep="first"))
    # If there are some, do the next line.
    if twice:
        # Add a problem naming the rows.
        problems.append(f"the same inspection and defect class appear again on row(s) {twice}")
    # If any problems were found, do the next line.
    if problems:
        # Raise one error that lists all the problems.
        raise DefectCsvError("; ".join(problems))

    # Start the final table with the machine, tag and class.
    out = df[["MACHINE_ID", "TAG", "DEFECT_CLASS"]].copy()
    # Add the time as UTC without a time zone.
    out["TS"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    # Add the count as a whole number.
    out["DEFECT_COUNT"] = count.astype("int64")
    # Add the weight as a decimal number.
    out["WEIGHT"] = weight.astype("float64")
    # Return the final table.
    return out
