"""Measurement preparation: drop rows, then build subgroups. Pure, synchronous, no I/O.

Order of drops (each row is counted once, at its first match):
  1. QUALITY not in good_quality_codes (a NULL QUALITY is "not in" the list), or MEASUREMENT_ID
     present in CTRL_EXCLUSION            -> n_excluded
  2. VALUE is NULL/NaN                    -> n_null
Subgroups are built only for rows whose SUBGROUP_ID is NULL, per (MACHINE_ID, PRODUCT_ID), after
cleaning, in (MEASURED_AT, MEASUREMENT_ID) order:
  'size'   consecutive chunks of `size` rows; a short last chunk is kept and flagged incomplete
  'time'   fixed buckets of `seconds`, aligned to the Unix epoch (UTC)
  'column' no building: rows with NULL SUBGROUP_ID stay unassigned (counted in n_unassigned)
Output adds SUBGROUP_KEY (str or NA), SEQ_IN_SUBGROUP (Int64, 1-based for built subgroups; the view's
value is kept for existing subgroups) and SUBGROUP_INCOMPLETE (bool).
"""
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

MODES = ("column", "size", "time")
_GROUP = ["MACHINE_ID", "PRODUCT_ID"]


@dataclass(frozen=True)
class PrepareCounts:
    n_fetched: int
    n_excluded: int
    n_null: int
    n_used: int
    n_unassigned: int
    n_incomplete_subgroups: int


@dataclass(frozen=True)
class Prepared:
    frame: pd.DataFrame
    counts: PrepareCounts


def _label(s: pd.Series) -> pd.Series:
    return s.astype(object).where(s.notna(), "").astype(str)


from app.errors import InvalidInput as _InvalidInput


class InvalidInput(_InvalidInput, ValueError):
    """400, and still a ValueError for callers that already catch that."""


def _validate(mode: str, size, seconds) -> None:
    if mode not in MODES:
        raise InvalidInput(f"SUBGROUP_MODE must be one of {MODES}, got {mode!r}")
    if mode == "size" and (size is None or int(size) != size or size < 1):
        raise InvalidInput("SUBGROUP_SIZE must be an integer >= 1 for mode 'size'")
    if mode == "time" and (seconds is None or not np.isfinite(seconds) or seconds <= 0):
        raise InvalidInput("SUBGROUP_SECONDS must be > 0 for mode 'time'")


def _epoch_seconds(ts: pd.Series) -> pd.Series:
    if ts.dt.tz is not None:
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return (ts - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)


def prepare_measurements(
    frame: pd.DataFrame,
    good_quality_codes: Iterable[float],
    excluded_ids: Iterable,
    mode: str,
    size: int | None = None,
    seconds: float | None = None,
) -> Prepared:
    _validate(mode, size, seconds)
    df = frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable").reset_index(drop=True)
    n_fetched = len(df)

    drop = ~df["QUALITY"].isin(list(good_quality_codes)) | df["MEASUREMENT_ID"].isin(list(excluded_ids))
    n_excluded = int(drop.sum())
    df = df.loc[~drop]

    null = df["VALUE"].isna() | ~np.isfinite(pd.to_numeric(df["VALUE"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan))   # NaN, NULL and +/-Inf are dropped and counted
    n_null = int(null.sum())
    df = df.loc[~null].copy().reset_index(drop=True)
    df["VALUE"] = df["VALUE"].astype("float64")

    has = df["SUBGROUP_ID"].notna()
    key = pd.Series(pd.NA, index=df.index, dtype="object")
    key[has] = df.loc[has, "SUBGROUP_ID"].astype(str)
    seq = pd.to_numeric(df["SEQ_IN_SUBGROUP"], errors="coerce").astype("Int64")
    incomplete = pd.Series(False, index=df.index)

    need = ~has
    if need.any() and mode in ("size", "time"):
        w = df.loc[need]
        gkeys = [w["MACHINE_ID"], w["PRODUCT_ID"]]
        base = "auto:" + _label(w["MACHINE_ID"]) + "|" + _label(w["PRODUCT_ID"]) + "|"
        if mode == "size":
            pos = w.groupby(_GROUP, dropna=False).cumcount()
            chunk = pos // int(size) + 1
            new_key = base + mode + ":" + chunk.astype(str)
            new_seq = pos % int(size) + 1
            counts = chunk.groupby([*gkeys, chunk], dropna=False).transform("size")
            incomplete.loc[w.index] = (counts < int(size)).to_numpy()
        else:
            bucket = np.floor(_epoch_seconds(w["MEASURED_AT"]) / float(seconds)).astype("int64")
            new_key = base + mode + ":" + bucket.astype(str)
            new_seq = new_key.groupby([*gkeys, bucket], dropna=False).cumcount() + 1
        key.loc[w.index] = new_key.to_numpy()
        seq.loc[w.index] = new_seq.astype("int64").to_numpy()

    df["SUBGROUP_KEY"] = key
    df["SEQ_IN_SUBGROUP"] = seq
    df["SUBGROUP_INCOMPLETE"] = incomplete
    n_incomplete = int(df.loc[incomplete, "SUBGROUP_KEY"].nunique())
    return Prepared(
        df,
        PrepareCounts(
            n_fetched=n_fetched,
            n_excluded=n_excluded,
            n_null=n_null,
            n_used=len(df),
            n_unassigned=int(key.isna().sum()),
            n_incomplete_subgroups=n_incomplete,
        ),
    )
