# A note at the top: this file reads and checks a CSV file of event records, and explains its columns.
"""Parse and validate an event records CSV (the records behind the G, T and CCC charts, and the resets of EWMA / CUSUM charts). Pure apart from reading the file.

CSV columns (header required, any case): MACHINE_ID, EVENT_TYPE, STARTED_AT, and optionally ENDED_AT and NOTE.
  STARTED_AT / ENDED_AT  ISO-8601, e.g. 2026-01-01T08:00:00Z or 2026-01-01 08:00:00 (no zone = UTC); ENDED_AT blank = the event has no end
  EVENT_TYPE             a name such as BREAKDOWN or DEFECT_FOUND; it is kept exactly as written (spaces at the ends removed)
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
REQUIRED = ["MACHINE_ID", "EVENT_TYPE", "STARTED_AT"]
# The columns the file may have.
OPTIONAL = ["ENDED_AT", "NOTE"]


# Define the error used when this file is wrong.
class EventCsvError(InvalidInput):
    # It needs no extra code, only its own name.
    pass


# Define the function that reads and checks the events file.
def parse_events_csv(source: str | bytes | BinaryIO | io.StringIO | None, max_rows: int | None = None, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    # A description of the table it returns.
    """Returns MACHINE_ID, EVENT_TYPE (str), STARTED_AT (naive UTC), ENDED_AT (naive UTC or NaT) and NOTE (str or None)."""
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
            raise EventCsvError(f"the file is not a readable CSV: {e}") from None
        # Make every column name capital letters without extra spaces.
        df.columns = [str(c).strip().upper() for c in df.columns]
    # List the required columns that are missing.
    missing = [c for c in REQUIRED if c not in df.columns]
    # If any is missing, do the next line.
    if missing:
        # Raise an error listing the missing columns and the ones found.
        raise EventCsvError(f"missing column(s) {missing}; found {list(df.columns)}")
    # Keep the required columns and the optional ones that exist.
    df = df[REQUIRED + [c for c in OPTIONAL if c in df.columns]].copy()
    # Go through each column.
    for c in df.columns:
        # Remove the extra spaces around every value.
        df[c] = df[c].str.strip()
    # If the table has no rows, do the next line.
    if df.empty:
        # Raise an error saying there are no data rows.
        raise EventCsvError("the file has no data rows")
    # If there is a row limit and the file has more rows, do the next line.
    if max_rows is not None and len(df) > max_rows:
        # Raise an error saying how many rows there are and the limit.
        raise EventCsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")

    # Start a list of problems found.
    problems = []

    # Define a helper that lists the spreadsheet rows where a test is true.
    def rows(mask) -> list[int]:
        # Return up to five row numbers, counting the header as row 1.
        return [int(i) + 2 for i in df.index[mask][:5]]

    # Go through the machine and event type columns.
    for col in ("MACHINE_ID", "EVENT_TYPE"):
        # Find the rows where the column is blank.
        bad = rows(df[col] == "")
        # If there are some, do the next line.
        if bad:
            # Add a problem naming the column and rows.
            problems.append(f"{col} is blank on row(s) {bad}")
    # Turn the start times into dates and times in UTC.
    started = pd.to_datetime(df["STARTED_AT"], utc=True, errors="coerce", format="mixed")
    # Find the rows where the start cannot be read.
    bad = rows(started.isna())
    # If there are some, do the next line.
    if bad:
        # Add a problem about the STARTED_AT column.
        problems.append(f"STARTED_AT cannot be parsed on row(s) {bad}")
    # If the file has an ENDED_AT column, do the next lines.
    if "ENDED_AT" in df.columns:
        # Turn the end times into dates and times in UTC.
        ended = pd.to_datetime(df["ENDED_AT"].replace("", None), utc=True, errors="coerce", format="mixed")
        # Find the rows where an end was written but cannot be read.
        bad = rows((df["ENDED_AT"] != "") & ended.isna())
        # If there are some, do the next line.
        if bad:
            # Add a problem about the ENDED_AT column.
            problems.append(f"ENDED_AT cannot be parsed on row(s) {bad}")
        # Find the rows where the end is before the start.
        early = rows(ended.notna() & started.notna() & (ended < started))
        # If there are some, do the next line.
        if early:
            # Add a problem naming the rows.
            problems.append(f"ENDED_AT is before STARTED_AT on row(s) {early}")
    # If there is no ENDED_AT column, do the next lines.
    else:
        # Make a column of empty end times.
        ended = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    # Find the rows where the same machine, type and start appear again.
    twice = rows(df.assign(_s=started).duplicated(["MACHINE_ID", "EVENT_TYPE", "_s"], keep="first"))
    # If there are some, do the next line.
    if twice:
        # Add a problem naming the rows.
        problems.append(f"the same machine, event type and start time appear again on row(s) {twice}")
    # If any problems were found, do the next line.
    if problems:
        # Raise one error that lists all the problems.
        raise EventCsvError("; ".join(problems))

    # Start the final table with the machine and the event type.
    out = df[["MACHINE_ID", "EVENT_TYPE"]].copy()
    # Add the start as UTC without a time zone.
    out["STARTED_AT"] = started.dt.tz_convert("UTC").dt.tz_localize(None)
    # Add the end as UTC without a time zone.
    out["ENDED_AT"] = ended.dt.tz_convert("UTC").dt.tz_localize(None)
    # Take the notes, using nothing for blank ones or when there is no NOTE column.
    notes = [None if v == "" else v for v in df["NOTE"]] if "NOTE" in df.columns else [None] * len(df)
    # Add the notes as a column.
    out["NOTE"] = pd.Series(notes, index=out.index, dtype=object)
    # Return the final table.
    return out
