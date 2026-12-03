"""Parse and validate the defect file: ONE CSV that holds the three kinds of defect records, told apart by the column RECORD_TYPE. Pure apart from reading the file.

RECORD_TYPE = INSPECTION   MACHINE_ID, TAG, TS, SAMPLE_SIZE, DEFECTIVES and / or DEFECTS, optional OPPORTUNITIES   (see csv_inspections)
RECORD_TYPE = EVENT        MACHINE_ID, EVENT_TYPE, STARTED_AT, optional ENDED_AT and NOTE                          (see csv_events)
RECORD_TYPE = DEFECT       MACHINE_ID, TAG, TS, DEFECT_CLASS, DEFECT_COUNT, WEIGHT: the defects of one class found in the inspection at TS (see csv_defects)
Cells a kind does not use stay empty. Errors name the spreadsheet row of the whole file (header = row 1).
"""
import io
from typing import BinaryIO

import pandas as pd

from app.errors import InvalidInput
from app.services.csv_defects import parse_defects_csv
from app.services.csv_events import parse_events_csv
from app.services.csv_inspections import parse_inspections_csv

KINDS = ("INSPECTION", "EVENT", "DEFECT")


class DefectRecordsCsvError(InvalidInput):
    pass


def parse_defect_records_csv(source: str | bytes | BinaryIO | io.StringIO, max_rows: int | None = None) -> dict[str, pd.DataFrame | None]:
    """Returns {'inspections', 'events', 'defects'}: the parsed frame of each kind, or None when the file has none of that kind."""
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    try:
        df = pd.read_csv(source, dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
        raise DefectRecordsCsvError(f"the file is not a readable CSV: {e}") from None
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "RECORD_TYPE" not in df.columns:
        raise DefectRecordsCsvError(f"missing column RECORD_TYPE (INSPECTION, EVENT or DEFECT); found {list(df.columns)}")
    if df.empty:
        raise DefectRecordsCsvError("the file has no data rows")
    if max_rows is not None and len(df) > max_rows:
        raise DefectRecordsCsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")
    kind = df["RECORD_TYPE"].str.strip().str.upper()
    unknown = [int(i) + 2 for i in df.index[~kind.isin(KINDS)][:5]]
    if unknown:
        raise DefectRecordsCsvError(f"RECORD_TYPE must be INSPECTION, EVENT or DEFECT on row(s) {unknown}")
    parts = {}
    for name, label, parser in (("inspections", "INSPECTION", parse_inspections_csv), ("events", "EVENT", parse_events_csv), ("defects", "DEFECT", parse_defects_csv)):
        rows = df[kind == label].drop(columns=["RECORD_TYPE"])
        parts[name] = parser(None, max_rows, frame=rows) if len(rows) else None
    return parts
