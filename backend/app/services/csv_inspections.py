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
import io
from typing import BinaryIO

import pandas as pd

from app.errors import InvalidInput

REQUIRED = ["MACHINE_ID", "TAG", "TS", "SAMPLE_SIZE"]
COUNTS = ["DEFECTIVES", "DEFECTS"]
OPTIONAL = ["OPPORTUNITIES"]


class InspectionCsvError(InvalidInput):
    pass


def parse_inspections_csv(source: str | bytes | BinaryIO | io.StringIO | None, max_rows: int | None = None, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Returns MACHINE_ID, TAG (str), TS (naive UTC) and SAMPLE_SIZE, DEFECTIVES, DEFECTS, OPPORTUNITIES (float64, NaN for blank)."""
    if frame is not None:                       # rows of a combined file, with their spreadsheet row numbers kept in the index
        df = frame.copy()
    else:
        if isinstance(source, bytes):
            source = io.BytesIO(source)
        try:
            df = pd.read_csv(source, dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
            raise InspectionCsvError(f"the file is not a readable CSV: {e}") from None
        df.columns = [str(c).strip().upper() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise InspectionCsvError(f"missing column(s) {missing}; found {list(df.columns)}")
    if not any(c in df.columns for c in COUNTS):
        raise InspectionCsvError("the file needs a DEFECTIVES column (bad items) or a DEFECTS column (defects), or both")
    keep = REQUIRED + [c for c in COUNTS + OPTIONAL if c in df.columns]
    df = df[keep].copy()
    for c in df.columns:
        df[c] = df[c].str.strip()
    if df.empty:
        raise InspectionCsvError("the file has no data rows")
    if max_rows is not None and len(df) > max_rows:
        raise InspectionCsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")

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

    def number(col: str, minimum: float, required: bool) -> pd.Series:
        if col not in df.columns:
            return pd.Series(float("nan"), index=df.index, dtype="float64")
        values = pd.to_numeric(df[col].replace("", None), errors="coerce")
        blank = df[col] == ""
        wrong = ~blank & (values.isna() | (values % 1 != 0) | (values < minimum))
        if required:
            wrong = wrong | blank
        bad_rows = rows(wrong)
        if bad_rows:
            problems.append(f"{col} must be a whole number of {int(minimum)} or more{'' if required else ' (or blank)'} on row(s) {bad_rows}")
        return values.astype("float64")

    size = number("SAMPLE_SIZE", 1, True)
    defectives = number("DEFECTIVES", 0, False)
    defects = number("DEFECTS", 0, False)
    opportunities = number("OPPORTUNITIES", 1, False)
    over = rows(defectives > size)
    if over:
        problems.append(f"DEFECTIVES is larger than SAMPLE_SIZE on row(s) {over}")
    neither = rows(defectives.isna() & defects.isna())
    if neither:
        problems.append(f"both DEFECTIVES and DEFECTS are blank on row(s) {neither}")
    if problems:
        raise InspectionCsvError("; ".join(problems))

    out = df[["MACHINE_ID", "TAG"]].copy()
    out["TS"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    out["SAMPLE_SIZE"], out["DEFECTIVES"], out["DEFECTS"], out["OPPORTUNITIES"] = size, defectives, defects, opportunities
    return out
