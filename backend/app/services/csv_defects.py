"""Parse and validate a defect classes and counts CSV (the records behind the Demerit and Pareto charts). Pure apart from reading the file.

CSV columns (header required, any case): MACHINE_ID, TAG, TS, DEFECT_CLASS, DEFECT_COUNT, WEIGHT.
  MACHINE_ID, TAG, TS  name the inspection (an inspection counts file must already have been uploaded with the same three values)
  DEFECT_CLASS         the name of the kind of defect, such as SCRATCH or DENT
  DEFECT_COUNT         whole number, 0 or more: how many defects of that class were found in that inspection
  WEIGHT               the demerit weight of the class (a number above 0); a class must have the same weight on every row
Errors name spreadsheet row numbers (header = row 1).
"""
import io
from typing import BinaryIO

import pandas as pd

from app.errors import InvalidInput

REQUIRED = ["MACHINE_ID", "TAG", "TS", "DEFECT_CLASS", "DEFECT_COUNT", "WEIGHT"]


class DefectCsvError(InvalidInput):
    pass


def parse_defects_csv(source: str | bytes | BinaryIO | io.StringIO | None, max_rows: int | None = None, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """Returns MACHINE_ID, TAG, DEFECT_CLASS (str), TS (naive UTC), DEFECT_COUNT (int64) and WEIGHT (float64)."""
    if frame is not None:                       # rows of a combined file, with their spreadsheet row numbers kept in the index
        df = frame.copy()
    else:
        if isinstance(source, bytes):
            source = io.BytesIO(source)
        try:
            df = pd.read_csv(source, dtype=str, keep_default_na=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as e:
            raise DefectCsvError(f"the file is not a readable CSV: {e}") from None
        df.columns = [str(c).strip().upper() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DefectCsvError(f"missing column(s) {missing}; found {list(df.columns)}")
    df = df[REQUIRED].copy()
    for c in df.columns:
        df[c] = df[c].str.strip()
    if df.empty:
        raise DefectCsvError("the file has no data rows")
    if max_rows is not None and len(df) > max_rows:
        raise DefectCsvError(f"the file has {len(df)} rows, more than the limit of {max_rows}")

    problems = []

    def rows(mask) -> list[int]:
        return [int(i) + 2 for i in df.index[mask][:5]]

    for col in ("MACHINE_ID", "TAG", "DEFECT_CLASS"):
        bad = rows(df[col] == "")
        if bad:
            problems.append(f"{col} is blank on row(s) {bad}")
    ts = pd.to_datetime(df["TS"], utc=True, errors="coerce", format="mixed")
    bad = rows(ts.isna())
    if bad:
        problems.append(f"TS cannot be parsed on row(s) {bad}")
    count = pd.to_numeric(df["DEFECT_COUNT"].replace("", None), errors="coerce")
    bad = rows(count.isna() | (count % 1 != 0) | (count < 0))
    if bad:
        problems.append(f"DEFECT_COUNT must be a whole number of 0 or more on row(s) {bad}")
    weight = pd.to_numeric(df["WEIGHT"].replace("", None), errors="coerce")
    bad = rows(weight.isna() | ~(weight > 0))
    if bad:
        problems.append(f"WEIGHT must be a number above 0 on row(s) {bad}")
    keyed = df.assign(_w=weight, _s=ts)
    mixed = keyed.groupby(["MACHINE_ID", "TAG", "DEFECT_CLASS"])["_w"].nunique()
    if (mixed > 1).any():
        problems.append("a defect class has different WEIGHT values: " + ", ".join(f"{m} / {t} / {c}" for (m, t, c), n in mixed.items() if n > 1)[:200])
    twice = rows(keyed.duplicated(["MACHINE_ID", "TAG", "DEFECT_CLASS", "_s"], keep="first"))
    if twice:
        problems.append(f"the same inspection and defect class appear again on row(s) {twice}")
    if problems:
        raise DefectCsvError("; ".join(problems))

    out = df[["MACHINE_ID", "TAG", "DEFECT_CLASS"]].copy()
    out["TS"] = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    out["DEFECT_COUNT"] = count.astype("int64")
    out["WEIGHT"] = weight.astype("float64")
    return out
