# A note at the top: this file judges the health of a machine from its stored history; it is read only and saves nothing.
"""Health of a machine from its stored HISTORY (an uploaded file, say). READ ONLY: nothing is saved, no signal is raised.

The person chooses two periods. For each measurement (and product), the good readings of the NEW period are compared with mean +/- 3 s of the good
readings of the BASE period (the individuals chart with overall limits). Every measurement is healthy or unhealthy:
  - a new reading outside those lines -> unhealthy;
  - base readings that never vary: healthy while the new ones have the same value, unhealthy when one differs;
  - no readings in one of the periods -> unhealthy, with that reason (missing data is never passed as good).
It is NOT the live health check and these are not approved control limits. Without periods, the new period is the last 2 hours of the data and the
base period the 7 days before it: starting values that the developer chose."""
# Allow the type hints to be written without being checked at once.
from __future__ import annotations

# Import math, used for the square root.
import math
# Import datetime and timedelta, the tools for dates and time spans.
from datetime import datetime, timedelta

# Import numpy, the number tool, under the short name np.
import numpy as np

# Import the app settings.
from app import appconfig
# Import the database helper functions.
from app.db import repo
# Import the error used for bad input.
from app.errors import InvalidInput

# The default length of the new period (2 hours).
DEFAULT_NEW = timedelta(hours=2)
# The default length of the base period (7 days).
DEFAULT_BASE = timedelta(days=7)
# The longest allowed new period (31 days).
MAX_NEW = timedelta(days=31)


# Define the function that judges one measurement.
def judge(base: dict | None, latest) -> dict:
    # A description of what goes in and what comes out.
    """`base` {n, mean, lo, hi, ss (sum of squared deviations)} or None; `latest` the new readings. {health, reason, outside, cl, ucl, lcl, n_baseline, n_new}."""
    # Count the readings of the base period and of the new period.
    n_base, n_new = (0 if base is None else int(base["n"])), len(latest)
    # Start the answer as "unhealthy", with empty lines and the counts.
    out = {"health": "unhealthy", "outside": 0, "cl": None, "ucl": None, "lcl": None, "n_baseline": n_base, "n_new": n_new}
    # If there are no new readings, do the next line.
    if n_new == 0:
        # Return the answer with the reason "No readings in the new period".
        return {**out, "reason": "No readings in the new period."}
    # If there are no base readings, do the next line.
    if n_base == 0:
        # Return the answer with the reason "No readings in the base period".
        return {**out, "reason": "No readings in the base period to compare with."}
    # Turn the new readings into numbers.
    latest = np.asarray(latest, dtype="float64")
    # If the base readings never changed, do the next lines.
    if base["lo"] == base["hi"]:
        # Take that fixed value.
        value = float(base["lo"])
        # Count the new readings that differ from it.
        outside = int((~np.isclose(latest, value, rtol=1e-12, atol=1e-12)).sum())
        # Build the reason text, saying how many differ.
        reason = (f"The base readings stayed at {value:.4g}; {outside} of {n_new} new readings differ." if outside
                  # The reason when nothing differs.
                  else f"Unchanged at {value:.4g} in both periods.")
        # Return the answer: unhealthy if any differ, otherwise healthy.
        return {**out, "health": "unhealthy" if outside else "healthy", "reason": reason, "outside": outside, "cl": value, "ucl": value, "lcl": value}
    # Take the average of the base readings.
    cl = float(base["mean"])
    # Work out the spread of the base readings.
    s = math.sqrt(float(base["ss"]) / (n_base - 1))
    # Set the upper and lower lines at three standard deviations.
    ucl, lcl = cl + 3 * s, cl - 3 * s
    # Count the new readings outside the lines.
    outside = int(((latest > ucl) | (latest < lcl)).sum())
    # Build the reason text, saying how many are outside.
    reason = (f"{outside} of {n_new} new readings outside {lcl:.4g} to {ucl:.4g}." if outside
              # The reason when all are inside.
              else f"All {n_new} new readings inside {lcl:.4g} to {ucl:.4g}.")
    # Return the answer: unhealthy if any are outside, otherwise healthy.
    return {**out, "health": "unhealthy" if outside else "healthy", "reason": reason, "outside": outside, "cl": cl, "ucl": ucl, "lcl": lcl}


# Define the function that checks the health of a machine from its history.
async def history_check(line_id: str, base_from: datetime | None, base_to: datetime | None,
                        # It takes the two periods.
                        new_from: datetime | None, new_to: datetime | None) -> tuple[dict, str]:
    # A description: a line is a machine, times are UTC and both ends are included.
    """A line is a MACHINE_ID. Times are naive UTC; both ends of a period are included."""
    # Take the quality codes that count as good readings.
    codes = appconfig.get_app_config().good_quality_codes
    # Ask the database for the parameters of the machine and their last reading.
    params = await repo.fetch_parameters_and_last_reading(line_id)
    # Make a table that gives the tag of each parameter.
    tags = {int(r.PARAM_ID): str(r.TAG) for r in params.frame.itertuples()}
    # Take the times of the last readings.
    last = params.frame["LAST_AT"].dropna()
    # Start the answer for a machine with nothing to check.
    empty = {"line_id": line_id, "health": "not_checked", "latest_reading_at": None, "base_from": None, "base_to": None,
             # Fill in the empty periods and measurements.
             "new_from": None, "new_to": None, "measurements": []}
    # If there are no readings at all, do the next line.
    if last.empty:
        # Return the empty answer.
        return empty, params.query_id
    # Find the time of the newest reading.
    latest_at = np.datetime64(last.max()).astype("datetime64[us]").astype(datetime)
    # If no end of the new period was given, use that time.
    new_to = new_to or latest_at
    # If no start of the new period was given, go back by the default length.
    new_from = new_from or new_to - DEFAULT_NEW
    # If no end of the base period was given, end it just before the new period.
    base_to = base_to or new_from - timedelta(seconds=1)
    # If no start of the base period was given, go back by the default length.
    base_from = base_from or new_from - DEFAULT_BASE
    # If a period starts after it ends, do the next line.
    if not base_from < base_to or not new_from <= new_to:
        # Raise an error saying each period must start before it ends.
        raise InvalidInput("each period must start before it ends")
    # If the new period is too long, do the next line.
    if new_to - new_from > MAX_NEW:
        # Raise an error giving the longest allowed length.
        raise InvalidInput(f"the new period may be at most {MAX_NEW.days} days")

    # Ask the database for statistics of the base period.
    stats = await repo.fetch_base_statistics_of_machine(line_id, base_from, base_to, codes)
    # Make a table of the statistics for each measurement and product.
    base = {(int(r.PARAM_ID), r.PRODUCT_KEY or ""): {"n": r.N, "mean": r.MEAN, "lo": r.LO, "hi": r.HI, "ss": r.SS} for r in stats.frame.itertuples()}
    # Ask the database for the readings of the new period.
    readings = await repo.fetch_readings_of_machine(line_id, new_from, new_to, codes)
    # Make a table of the new readings for each measurement and product.
    new = {(int(k[0]), k[1] or ""): g["VALUE"].to_numpy(dtype="float64") for k, g in readings.frame.groupby(["PARAM_ID", "PRODUCT_KEY"], sort=False)}

    # Collect every measurement and product found.
    streams = set(base) | set(new)
    # Add the measurements that have no readings in either period, so they are still listed.
    streams |= {(p, "") for p in tags if not any(p == q for q, _ in streams)}      # a measurement with nothing in either period is still listed
    # Judge each measurement and build its answer.
    measurements = [{"param_id": p, "tag": tags[p], "product_id": k or None, **judge(base.get((p, k)), new.get((p, k), []))} for p, k in streams if p in tags]
    # Sort the measurements, those with most readings outside first.
    measurements.sort(key=lambda m: (-m["outside"], m["tag"]))
    # Return the answer for the machine: unhealthy if any measurement is unhealthy.
    return {"line_id": line_id, "health": "unhealthy" if any(m["health"] == "unhealthy" for m in measurements) else "healthy",
            # Add the latest reading time and the two periods.
            "latest_reading_at": latest_at, "base_from": base_from, "base_to": base_to, "new_from": new_from, "new_to": new_to,
            # Add the measurements, and the query id.
            "measurements": measurements}, readings.query_id
