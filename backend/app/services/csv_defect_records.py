# A note at the top: this file reads one CSV file that holds three kinds of defect records, told apart by the RECORD_TYPE column.
"""Parse and validate the defect file: ONE CSV that holds the three kinds of defect records, told apart by the column RECORD_TYPE. Pure apart from reading the file.

RECORD_TYPE = INSPECTION   MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES and / or DEFECTS, optional OPPORTUNITIES   (see csv_inspections)
RECORD_TYPE = EVENT        MACHINE_ID, EVENT_TYPE, STARTED_AT, optional ENDED_AT and NOTE                          (see csv_events)
RECORD_TYPE = DEFECT       MACHINE_ID, TAG, TS, DEFECT_CLASS, DEFECT_COUNT, WEIGHT: the defects of one class found in the inspection at TS (see csv_defects)
Cells a kind does not use stay empty. Errors name the spreadsheet row of the whole file (header = row 1).
"""
# Import io, the tool for treating text and bytes like a file.
import io
# Import BinaryIO, a type name for files opened as bytes.
from typing import BinaryIO

# Import pandas, the table tool, under the short name pd.
import pandas as pd

# Import the error used for bad input.
from app.errors import InvalidInput
# Import the function that reads defect rows.
from app.services.csv_defects import parse_defects_csv
# Import the function that reads event rows.
from app.services.csv_events import parse_events_csv
# Import the function that reads inspection rows.
from app.services.csv_inspections import parse_inspections_csv

# The three kinds of record that the file may hold.
KINDS = ("INSPECTION", "EVENT", "DEFECT")


# Define the error used when this file is wrong, based on the usual bad-input error.
class DefectRecordsCsvError(InvalidInput):
    # It needs no extra code, only its own name.
    pass


# Define the function that reads the file and splits it into the three kinds.
def parse_defect_records_csv(source: str | bytes | BinaryIO | io.StringIO, max_rows: int | None = None) -> dict[str, pd.DataFrame | None]:
    # A note on what the function returns: a table for each kind, or nothing if the file has none of that kind.
    """Returns {'inspections', 'events', 'defects'}: the parsed frame of each kind, or None when the file has none of that kind."""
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
        raise DefectRecordsCsvError(f"the file is not a readable CSV: {e}") from None
    # Make every column name capital letters without extra spaces.
    df.columns = [str(c).strip().upper() for c in df.columns]
    # If there is no RECORD_TYPE column, do the next line.
    if "RECORD_TYPE" not in df.columns:
        # Raise an error listing the columns that were found.
        raise DefectRecordsCsvError(f"missing column RECORD_TYPE (INSPECTION, EVENT or DEFECT); found {list(df.columns)}")
    # If the table has no rows, do the next line.
    if df.empty:
        # Raise an error saying there are no data rows.
        raise DefectRecordsCsvError("the file has no data rows")
    # If there is a row limit and the file has more rows, do the next line.
    if max_rows is not None and len(df) > max_rows:
        # Raise an error saying how many rows there are and what the limit is.
        raise DefectRecordsCsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")
    # Take the record type of every row, in capital letters.
    kind = df["RECORD_TYPE"].str.strip().str.upper()
    # List the row numbers (as in a spreadsheet) of the first five rows with an unknown type.
    unknown = [int(i) + 2 for i in df.index[~kind.isin(KINDS)][:5]]
    # If there are unknown types, do the next line.
    if unknown:
        # Raise an error naming those rows.
        raise DefectRecordsCsvError(f"RECORD_TYPE must be INSPECTION, EVENT or DEFECT on row(s) {unknown}")
    # Make an empty place for the three tables.
    parts = {}
    # Go through each kind with its label and the function that reads it.
    for name, label, parser in (("inspections", "INSPECTION", parse_inspections_csv), ("events", "EVENT", parse_events_csv), ("defects", "DEFECT", parse_defects_csv)):
        # Take the rows of this kind and remove the RECORD_TYPE column.
        rows = df[kind == label].drop(columns=["RECORD_TYPE"])
        # Read them with the right function, or use nothing if there are none.
        parts[name] = parser(None, max_rows, frame=rows) if len(rows) else None
    # Return the three tables.
    return parts
