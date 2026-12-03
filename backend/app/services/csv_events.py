"""Parse and validate an event records CSV (the records behind the G, T and CCC charts, and the resets of EWMA / CUSUM charts). Pure apart from reading the file.

CSV columns (header required, any case): MACHINE_ID, EVENT_TYPE, STARTED_AT, and optionally ENDED_AT and NOTE.
  STARTED_AT / ENDED_AT  ISO-8601, e.g. 2026-01-01T08:00:00Z or 2026-01-01 08:00:00 (no zone = UTC); ENDED_AT blank = the event has no end
  EVENT_TYPE             a name such as BREAKDOWN or DEFECT_FOUND; it is kept exactly as written (spaces at the ends removed)
Errors name spreadsheet row numbers (header = row 1). Nothing is made up: a blank stays blank.
"""
import io
from typing import BinaryIO

import pandas as pd

from app.errors import InvalidInput

REQUIRED = ["MACHINE_ID", "EVENT_TYPE", "STARTED_AT"]
OPTIONAL = ["ENDED_AT", "NOTE"]


class EventCsvError(InvalidInput):
    pass


def parse_events_csv(source: str | bytes | BinaryIO | io.StringIO | None, max_rows: int | None = None, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Returns MACHINE_ID, EVENT_TYPE (str), STARTED_AT (naive UTC), ENDED_AT (naive UTC or NaT) and NOTE (str or None)."""
    if frame is not None:                       # rows of a combined file, with their spreadsheet row numbers kept in the index
        df = frame.copy()
    else:
        if isinstance(source, bytes):
            source = io.BytesIO(source)
        try:
            df = pd.read_csv(source, dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
            raise EventCsvError(f"the file is not a readable CSV: {e}") from None
        df.columns = [str(c).strip().upper() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise EventCsvError(f"missing column(s) {missing}; found {list(df.columns)}")
    df = df[REQUIRED + [c for c in OPTIONAL if c in df.columns]].copy()
    for c in df.columns:
        df[c] = df[c].str.strip()
    if df.empty:
        raise EventCsvError("the file has no data rows")
    if max_rows is not None and len(df) > max_rows:
        raise EventCsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")

    problems = []

    def rows(mask) -> list[int]:
        return [int(i) + 2 for i in df.index[mask][:5]]

    for col in ("MACHINE_ID", "EVENT_TYPE"):
        bad = rows(df[col] == "")
        if bad:
            problems.append(f"{col} is blank on row(s) {bad}")
    started = pd.to_datetime(df["STARTED_AT"], utc=True, errors="coerce", format="mixed")
    bad = rows(started.isna())
    if bad:
        problems.append(f"STARTED_AT cannot be parsed on row(s) {bad}")
    if "ENDED_AT" in df.columns:
        ended = pd.to_datetime(df["ENDED_AT"].replace("", None), utc=True, errors="coerce", format="mixed")
        bad = rows((df["ENDED_AT"] != "") & ended.isna())
        if bad:
            problems.append(f"ENDED_AT cannot be parsed on row(s) {bad}")
        early = rows(ended.notna() & started.notna() & (ended < started))
        if early:
            problems.append(f"ENDED_AT is before STARTED_AT on row(s) {early}")
    else:
        ended = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
    twice = rows(df.assign(_s=started).duplicated(["MACHINE_ID", "EVENT_TYPE", "_s"], keep="first"))
    if twice:
        problems.append(f"the same machine, event type and start time appear again on row(s) {twice}")
    if problems:
        raise EventCsvError("; ".join(problems))

    out = df[["MACHINE_ID", "EVENT_TYPE"]].copy()
    out["STARTED_AT"] = started.dt.tz_convert("UTC").dt.tz_localize(None)
    out["ENDED_AT"] = ended.dt.tz_convert("UTC").dt.tz_localize(None)
    notes = [None if v == "" else v for v in df["NOTE"]] if "NOTE" in df.columns else [None] * len(df)
    out["NOTE"] = pd.Series(notes, index=out.index, dtype=object)
    return out
