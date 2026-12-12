"""Health of a machine from its stored HISTORY (an uploaded file, say). READ ONLY: nothing is saved, no signal is raised.

The person chooses two periods. For each measurement (and product), the good readings of the NEW period are compared with mean +/- 3 s of the good
readings of the BASE period (the individuals chart with overall limits). Every measurement is healthy or unhealthy:
  - a new reading outside those lines -> unhealthy;
  - base readings that never vary: healthy while the new ones have the same value, unhealthy when one differs;
  - no readings in one of the periods -> unhealthy, with that reason (missing data is never passed as good).
It is NOT the live health check and these are not approved control limits. Without periods, the new period is the last 2 hours of the data and the
base period the 7 days before it: starting values that the developer chose."""
from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np

from app import appconfig
from app.db import repo
from app.errors import InvalidInput

DEFAULT_NEW = timedelta(hours=2)
DEFAULT_BASE = timedelta(days=7)
MAX_NEW = timedelta(days=31)


def judge(base: dict | None, latest) -> dict:
    """`base` {n, mean, lo, hi, ss (sum of squared deviations)} or None; `latest` the new readings. {health, reason, outside, cl, ucl, lcl, n_baseline, n_new}."""
    n_base, n_new = (0 if base is None else int(base["n"])), len(latest)
    out = {"health": "unhealthy", "outside": 0, "cl": None, "ucl": None, "lcl": None, "n_baseline": n_base, "n_new": n_new}
    if n_new == 0:
        return {**out, "reason": "No readings in the new period."}
    if n_base == 0:
        return {**out, "reason": "No readings in the base period to compare with."}
    latest = np.asarray(latest, dtype="float64")
    if base["lo"] == base["hi"]:
        value = float(base["lo"])
        outside = int((~np.isclose(latest, value, rtol=1e-12, atol=1e-12)).sum())
        reason = (f"The base readings stayed at {value:.4g}; {outside} of {n_new} new readings differ." if outside
                  else f"Unchanged at {value:.4g} in both periods.")
        return {**out, "health": "unhealthy" if outside else "healthy", "reason": reason, "outside": outside, "cl": value, "ucl": value, "lcl": value}
    cl = float(base["mean"])
    s = math.sqrt(float(base["ss"]) / (n_base - 1))
    ucl, lcl = cl + 3 * s, cl - 3 * s
    outside = int(((latest > ucl) | (latest < lcl)).sum())
    reason = (f"{outside} of {n_new} new readings outside {lcl:.4g} to {ucl:.4g}." if outside
              else f"All {n_new} new readings inside {lcl:.4g} to {ucl:.4g}.")
    return {**out, "health": "unhealthy" if outside else "healthy", "reason": reason, "outside": outside, "cl": cl, "ucl": ucl, "lcl": lcl}


async def history_check(line_id: str, base_from: datetime | None, base_to: datetime | None,
                        new_from: datetime | None, new_to: datetime | None) -> tuple[dict, str]:
    """A line is a MACHINE_ID. Times are naive UTC; both ends of a period are included."""
    codes = appconfig.get_app_config().good_quality_codes
    params = await repo.fetch_parameters_and_last_reading(line_id)
    tags = {int(r.PARAM_ID): str(r.TAG) for r in params.frame.itertuples()}
    last = params.frame["LAST_AT"].dropna()
    empty = {"line_id": line_id, "health": "not_checked", "latest_reading_at": None, "base_from": None, "base_to": None,
             "new_from": None, "new_to": None, "measurements": []}
    if last.empty:
        return empty, params.query_id
    latest_at = np.datetime64(last.max()).astype("datetime64[us]").astype(datetime)
    new_to = new_to or latest_at
    new_from = new_from or new_to - DEFAULT_NEW
    base_to = base_to or new_from - timedelta(seconds=1)
    base_from = base_from or new_from - DEFAULT_BASE
    if not base_from < base_to or not new_from <= new_to:
        raise InvalidInput("each period must start before it ends")
    if new_to - new_from > MAX_NEW:
        raise InvalidInput(f"the new period may be at most {MAX_NEW.days} days")

    stats = await repo.fetch_base_statistics_of_machine(line_id, base_from, base_to, codes)
    base = {(int(r.PARAM_ID), r.PRODUCT_KEY or ""): {"n": r.N, "mean": r.MEAN, "lo": r.LO, "hi": r.HI, "ss": r.SS} for r in stats.frame.itertuples()}
    readings = await repo.fetch_readings_of_machine(line_id, new_from, new_to, codes)
    new = {(int(k[0]), k[1] or ""): g["VALUE"].to_numpy(dtype="float64") for k, g in readings.frame.groupby(["PARAM_ID", "PRODUCT_KEY"], sort=False)}

    streams = set(base) | set(new)
    streams |= {(p, "") for p in tags if not any(p == q for q, _ in streams)}      # a measurement with nothing in either period is still listed
    measurements = [{"param_id": p, "tag": tags[p], "product_id": k or None, **judge(base.get((p, k)), new.get((p, k), []))} for p, k in streams if p in tags]
    measurements.sort(key=lambda m: (-m["outside"], m["tag"]))
    return {"line_id": line_id, "health": "unhealthy" if any(m["health"] == "unhealthy" for m in measurements) else "healthy",
            "latest_reading_at": latest_at, "base_from": base_from, "base_to": base_to, "new_from": new_from, "new_to": new_to,
            "measurements": measurements}, readings.query_id
