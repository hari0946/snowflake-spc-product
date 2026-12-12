"""Chart PREVIEW only (widen_drift). For readings that drift, the lines of a panel are drawn from the spread of all its plotted points: centre +/- 3 s.
These are NOT standard control limits: they show only unusually high or low points. Saved charts, frozen limits and signals never use this."""
from __future__ import annotations

import numpy as np

# CUSUM is not here: its line is the trip point of a running total, not a limit around the plotted values. MODIFIED draws specification-based limits.
WIDE_CHARTS = frozenset({"I_MR", "I_OVERALL", "XBAR_R", "XBAR_S", "XBAR_S_VARIABLE", "XBAR_BETWEEN", "XBAR_Z", "MEDIAN_XR", "MIDRANGE", "THREE_WAY",
                         "S2", "MAMR", "TREND", "ZMR", "ZONE", "EWMA", "EWMA_PRED"})
WARNING = "WIDE_LIMITS_FOR_DRIFT"


def _field(chart_type: str, panel: str, view: str) -> str:
    """The point field that is plotted."""
    if panel == "main" and chart_type in ("EWMA", "ZMR"):
        return "z"
    if panel == "main" and chart_type == "EWMA_PRED" and view != "moving_cl":
        return "error"
    return "value"


def widen(data: dict, chart_type: str, panel: str = "main", view: str = "standard") -> bool:
    """Replace the lines of one series answer in place. False (nothing changed) when there are no limits or no spread to use."""
    field = _field(chart_type, panel, view)
    used = [p for p in data["points"] if p.get(field) is not None and p.get("cl") is not None and not p.get("is_excluded")]
    if len(used) < 2:
        return False
    y = np.array([p[field] for p in used], dtype="float64")
    c = np.array([p["cl"] for p in used], dtype="float64")
    level = bool(np.ptp(c) <= 1e-9 * max(1.0, float(np.abs(c).max())))     # one centre line; a trend or forecast line is kept as it is
    centre = float(y.mean()) if level else None
    s = float(np.std(y if level else y - c, ddof=1))
    if not s > 0:
        return False
    never_negative = chart_type == "S2" or panel != "main"                   # ranges, standard deviations, variances

    def lines(mid, old_ucl, old_lcl):
        """The wide lines; a line only ever moves outwards from where the standard one was."""
        high, low = mid + 3 * s, mid - 3 * s
        low = max(0.0, low) if never_negative else low
        return (high if old_ucl is None else max(high, old_ucl)), (low if old_lcl is None else min(low, old_lcl))

    for p in data["points"]:
        if p.get("cl") is None:
            continue
        mid = centre if level else p["cl"]
        p["ucl"], p["lcl"] = lines(mid, p.get("ucl"), p.get("lcl"))
        p["cl"] = mid
        p["signals"] = []
        if p.get("score") is not None:                                       # zone scores belong to the narrow zones
            p["score"] = None
    for row in data.get("limits") or []:
        row["cl"] = centre
        row["ucl"], row["lcl"] = (None, None) if centre is None else lines(centre, row.get("ucl"), row.get("lcl"))
        row["sigma"], row["sigma_method"], row["zones"] = s, "overall", None
    data["warnings"] = [*(data.get("warnings") or []), WARNING]
    return True


def widen_gauge(data: dict) -> bool:
    """The gauge-stability drawing of drifting readings, with wide lines. It is then NOT a gauge check: no bias, nothing can be frozen from it, and a
    point is marked only when it is beyond the wide lines."""
    y = np.array([p["value"] for p in data["points"]], dtype="float64")
    if len(y) < 2 or not float(np.std(y, ddof=1)) > 0:
        return False
    cl, s = float(y.mean()), float(np.std(y, ddof=1))
    limits = data["limits"]
    ucl, lcl = max(cl + 3 * s, limits["ucl"]), min(cl - 3 * s, limits["lcl"])
    limits.update(cl=cl, ucl=ucl, lcl=lcl, sigma=s)
    for p in data["points"]:
        p["signals"] = ["beyond_limit"] if p["value"] > ucl or p["value"] < lcl else []
    data.update(bias_estimate=None, can_freeze=False, wide=True, status="signal" if any(p["signals"] for p in data["points"]) else "stable")
    return True
