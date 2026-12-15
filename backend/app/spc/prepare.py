# A note at the top: this file cleans readings (drops rows) and then builds subgroups; it only calculates and does not read or write anything outside.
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
# Import dataclass, a shortcut to make a simple class that holds data.
from dataclasses import dataclass
# Import Iterable, a type name for anything you can loop over.
from typing import Iterable

# Import numpy, the number tool, under the short name np.
import numpy as np
# Import pandas, the table tool, under the short name pd.
import pandas as pd

# The three ways to build subgroups: from a column, by size or by time.
MODES = ("column", "size", "time")
# The columns that identify one stream of readings.
_GROUP = ["MACHINE_ID", "PRODUCT_ID"]


# Make the next class a dataclass that cannot be changed after it is created.
@dataclass(frozen=True)
# Define the counts that describe what happened while cleaning.
class PrepareCounts:
    # How many readings were fetched.
    n_fetched: int
    # How many were excluded.
    n_excluded: int
    # How many were empty.
    n_null: int
    # How many were used.
    n_used: int
    # How many have no subgroup.
    n_unassigned: int
    # How many subgroups are incomplete.
    n_incomplete_subgroups: int


# Make the next class a dataclass that cannot be changed after it is created.
@dataclass(frozen=True)
# Define the result of the cleaning.
class Prepared:
    # The table of cleaned readings.
    frame: pd.DataFrame
    # The counts.
    counts: PrepareCounts


# Define a helper that turns a column into text, using an empty text for missing values.
def _label(s: pd.Series) -> pd.Series:
    # Return the text column.
    return s.astype(object).where(s.notna(), "").astype(str)


# Import the usual bad-input error under another name.
from app.errors import InvalidInput as _InvalidInput


# Define a bad-input error that is also a ValueError.
class InvalidInput(_InvalidInput, ValueError):
    # A description of that error.
    """400, and still a ValueError for callers that already catch that."""


# Define the helper that checks the subgroup settings.
def _validate(mode: str, size, seconds) -> None:
    # If the mode is not one of the three, do the next line.
    if mode not in MODES:
        # Raise an error listing the allowed modes.
        raise InvalidInput(f"SUBGROUP_MODE must be one of {MODES}, got {mode!r}")
    # If the mode is "size" and the size is not a whole number of 1 or more, do the next line.
    if mode == "size" and (size is None or int(size) != size or size < 1):
        # Raise an error about the size.
        raise InvalidInput("SUBGROUP_SIZE must be an integer >= 1 for mode 'size'")
    # If the mode is "time" and the seconds are not above 0, do the next line.
    if mode == "time" and (seconds is None or not np.isfinite(seconds) or seconds <= 0):
        # Raise an error about the seconds.
        raise InvalidInput("SUBGROUP_SECONDS must be > 0 for mode 'time'")


# Define the helper that turns times into seconds since 1970.
def _epoch_seconds(ts: pd.Series) -> pd.Series:
    # If the times have a time zone, do the next line.
    if ts.dt.tz is not None:
        # Convert them to UTC and remove the time zone.
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    # Return the seconds since 1970.
    return (ts - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)


# Define the function that cleans the readings and builds the subgroups.
def prepare_measurements(
    # The table of readings.
    frame: pd.DataFrame,
    # The quality codes that count as good.
    good_quality_codes: Iterable[float],
    # The ids of excluded readings.
    excluded_ids: Iterable,
    # The mode for building subgroups.
    mode: str,
    # The subgroup size.
    size: int | None = None,
    # The subgroup length in seconds.
    seconds: float | None = None,
# The function returns the cleaned readings and the counts.
) -> Prepared:
    # Check the settings.
    _validate(mode, size, seconds)
    # Sort the readings by time and id, and number the rows again.
    df = frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable").reset_index(drop=True)
    # Count the readings fetched.
    n_fetched = len(df)

    # Mark the readings with a quality that is not good or that are excluded.
    drop = ~df["QUALITY"].isin(list(good_quality_codes)) | df["MEASUREMENT_ID"].isin(list(excluded_ids))
    # Count them.
    n_excluded = int(drop.sum())
    # Remove them.
    df = df.loc[~drop]

    # Mark the readings with an empty or infinite value.
    null = df["VALUE"].isna() | ~np.isfinite(pd.to_numeric(df["VALUE"], errors="coerce").to_numpy(dtype="float64", na_value=np.nan))   # NaN, NULL and +/-Inf are dropped and counted
    # Count them.
    n_null = int(null.sum())
    # Remove them and number the rows again.
    df = df.loc[~null].copy().reset_index(drop=True)
    # Make the values decimal numbers.
    df["VALUE"] = df["VALUE"].astype("float64")

    # Find the readings that already have a subgroup.
    has = df["SUBGROUP_ID"].notna()
    # Make an empty column for the subgroup keys.
    key = pd.Series(pd.NA, index=df.index, dtype="object")
    # Fill it with the existing subgroup ids.
    key[has] = df.loc[has, "SUBGROUP_ID"].astype(str)
    # Take the position of each reading in its subgroup.
    seq = pd.to_numeric(df["SEQ_IN_SUBGROUP"], errors="coerce").astype("Int64")
    # Make a column that says whether a subgroup is incomplete.
    incomplete = pd.Series(False, index=df.index)

    # Find the readings that need a subgroup.
    need = ~has
    # If there are some and the mode builds subgroups, do the next lines.
    if need.any() and mode in ("size", "time"):
        # Take those readings.
        w = df.loc[need]
        # List the columns that group them.
        gkeys = [w["MACHINE_ID"], w["PRODUCT_ID"]]
        # Build the start of the key from the machine and product.
        base = "auto:" + _label(w["MACHINE_ID"]) + "|" + _label(w["PRODUCT_ID"]) + "|"
        # If the mode is "size", do the next lines.
        if mode == "size":
            # Number the readings in each stream.
            pos = w.groupby(_GROUP, dropna=False).cumcount()
            # Work out the chunk number of each reading.
            chunk = pos // int(size) + 1
            # Build the key from the chunk number.
            new_key = base + mode + ":" + chunk.astype(str)
            # Work out the position inside the chunk.
            new_seq = pos % int(size) + 1
            # Count the readings of each chunk.
            counts = chunk.groupby([*gkeys, chunk], dropna=False).transform("size")
            # Mark readings in a chunk that is too short as incomplete.
            incomplete.loc[w.index] = (counts < int(size)).to_numpy()
        # Otherwise the mode is "time", so do the next lines.
        else:
            # Work out the time bucket of each reading.
            bucket = np.floor(_epoch_seconds(w["MEASURED_AT"]) / float(seconds)).astype("int64")
            # Build the key from the bucket.
            new_key = base + mode + ":" + bucket.astype(str)
            # Number the readings inside each bucket.
            new_seq = new_key.groupby([*gkeys, bucket], dropna=False).cumcount() + 1
        # Save the new keys.
        key.loc[w.index] = new_key.to_numpy()
        # Save the new positions.
        seq.loc[w.index] = new_seq.astype("int64").to_numpy()

    # Add the subgroup keys to the table.
    df["SUBGROUP_KEY"] = key
    # Add the positions to the table.
    df["SEQ_IN_SUBGROUP"] = seq
    # Add the incomplete flags to the table.
    df["SUBGROUP_INCOMPLETE"] = incomplete
    # Count the incomplete subgroups.
    n_incomplete = int(df.loc[incomplete, "SUBGROUP_KEY"].nunique())
    # Return the cleaned table with its counts.
    return Prepared(
        # The table.
        df,
        # Build the counts.
        PrepareCounts(
            # Readings fetched.
            n_fetched=n_fetched,
            # Readings excluded.
            n_excluded=n_excluded,
            # Readings empty.
            n_null=n_null,
            # Readings used.
            n_used=len(df),
            # Readings without a subgroup.
            n_unassigned=int(key.isna().sum()),
            # Incomplete subgroups.
            n_incomplete_subgroups=n_incomplete,
        ),
    )
