# A note at the top: this file widens the lines of a chart preview for drifting readings; they are not standard control limits and saved charts never use them.
"""Chart PREVIEW only (widen_drift). For readings that drift, the lines of a panel are drawn from the spread of all its plotted points: centre +/- 3 s.
These are NOT standard control limits: they show only unusually high or low points. Saved charts, frozen limits and signals never use this."""
# Allow the type hints to be written without being checked at once.
from __future__ import annotations

# Import numpy, the number tool, under the short name np.
import numpy as np

# CUSUM is not here: its line is the trip point of a running total, not a limit around the plotted values. MODIFIED draws specification-based limits.
# The chart types that can get wide lines.
WIDE_CHARTS = frozenset({"I_MR", "I_OVERALL", "XBAR_R", "XBAR_S", "XBAR_S_VARIABLE", "XBAR_BETWEEN", "XBAR_Z", "MEDIAN_XR", "MIDRANGE", "THREE_WAY",
                         # The rest of the chart types that can get wide lines.
                         "S2", "MAMR", "TREND", "ZMR", "ZONE", "EWMA", "EWMA_PRED"})
# The warning code added to an answer when wide lines were used.
WARNING = "WIDE_LIMITS_FOR_DRIFT"


# Define a helper that says which field of a point is plotted.
def _field(chart_type: str, panel: str, view: str) -> str:
    # A description of the helper.
    """The point field that is plotted."""
    # For EWMA and Z charts the plotted field is z.
    if panel == "main" and chart_type in ("EWMA", "ZMR"):
        # Return "z".
        return "z"
    # For the EWMA prediction chart in its normal view it is the error.
    if panel == "main" and chart_type == "EWMA_PRED" and view != "moving_cl":
        # Return "error".
        return "error"
    # Otherwise it is the value.
    return "value"


# Define the function that widens the lines of an answer.
def widen(data: dict, chart_type: str, panel: str = "main", view: str = "standard") -> bool:
    # A description: it changes the answer in place and says if it changed anything.
    """Replace the lines of one series answer in place. False (nothing changed) when there are no limits or no spread to use."""
    # Find the field that is plotted.
    field = _field(chart_type, panel, view)
    # Take the points that have the field, a centre line and are not excluded.
    used = [p for p in data["points"] if p.get(field) is not None and p.get("cl") is not None and not p.get("is_excluded")]
    # If there are fewer than two such points, do the next line.
    if len(used) < 2:
        # Change nothing and return False.
        return False
    # Collect the plotted values.
    y = np.array([p[field] for p in used], dtype="float64")
    # Collect the centre line values.
    c = np.array([p["cl"] for p in used], dtype="float64")
    # Check whether there is only one centre line (a level one).
    level = bool(np.ptp(c) <= 1e-9 * max(1.0, float(np.abs(c).max())))     # one centre line; a trend or forecast line is kept as it is
    # If the centre line is level, use the average of the values as the centre.
    centre = float(y.mean()) if level else None
    # Work out the spread of the values, or of their distance from the line.
    s = float(np.std(y if level else y - c, ddof=1))
    # If there is no spread, do the next line.
    if not s > 0:
        # Change nothing and return False.
        return False
    # Decide whether the lines may not go below zero (ranges, standard deviations, variances).
    never_negative = chart_type == "S2" or panel != "main"                   # ranges, standard deviations, variances

    # Define a helper that works out the upper and lower line.
    def lines(mid, old_ucl, old_lcl):
        # A description: a line only ever moves outwards from the standard one.
        """The wide lines; a line only ever moves outwards from where the standard one was."""
        # Set the upper and lower line at three standard deviations from the middle.
        high, low = mid + 3 * s, mid - 3 * s
        # If the lines may not be negative, keep the lower line at zero or above.
        low = max(0.0, low) if never_negative else low
        # Return the wider of the new and old lines.
        return (high if old_ucl is None else max(high, old_ucl)), (low if old_lcl is None else min(low, old_lcl))

    # Go through each point.
    for p in data["points"]:
        # If the point has no centre line, do the next line.
        if p.get("cl") is None:
            # Skip it.
            continue
        # Choose the middle: the one centre line or the point's own.
        mid = centre if level else p["cl"]
        # Set the new upper and lower lines of the point.
        p["ucl"], p["lcl"] = lines(mid, p.get("ucl"), p.get("lcl"))
        # Set the centre line of the point.
        p["cl"] = mid
        # Remove the signals of the point, since the lines changed.
        p["signals"] = []
        # If the point has a zone score, do the next line.
        if p.get("score") is not None:                                       # zone scores belong to the narrow zones
            # Remove the score, because it belongs to the narrow zones.
            p["score"] = None
    # Go through the limit rows of the answer.
    for row in data.get("limits") or []:
        # Set the centre of the row.
        row["cl"] = centre
        # Set the upper and lower line of the row.
        row["ucl"], row["lcl"] = (None, None) if centre is None else lines(centre, row.get("ucl"), row.get("lcl"))
        # Record the sigma, the method name and remove the zones.
        row["sigma"], row["sigma_method"], row["zones"] = s, "overall", None
    # Add the wide-limits warning to the answer.
    data["warnings"] = [*(data.get("warnings") or []), WARNING]
    # Return True because lines were changed.
    return True


# Define the function that widens the gauge stability drawing.
def widen_gauge(data: dict) -> bool:
    # A description: the drawing is no longer a gauge check, because bias is not shown and nothing can be frozen.
    """The gauge-stability drawing of drifting readings, with wide lines. It is then NOT a gauge check: no bias, nothing can be frozen from it, and a
    point is marked only when it is beyond the wide lines."""
    # Collect the values of the points.
    y = np.array([p["value"] for p in data["points"]], dtype="float64")
    # If there are fewer than two values or no spread, do the next line.
    if len(y) < 2 or not float(np.std(y, ddof=1)) > 0:
        # Change nothing and return False.
        return False
    # Work out the average and the spread.
    cl, s = float(y.mean()), float(np.std(y, ddof=1))
    # Take the limits of the answer.
    limits = data["limits"]
    # Set the upper and lower lines, never narrower than the old ones.
    ucl, lcl = max(cl + 3 * s, limits["ucl"]), min(cl - 3 * s, limits["lcl"])
    # Save the new limits in the answer.
    limits.update(cl=cl, ucl=ucl, lcl=lcl, sigma=s)
    # Go through each point.
    for p in data["points"]:
        # Mark the point as beyond the limit if it is outside the lines.
        p["signals"] = ["beyond_limit"] if p["value"] > ucl or p["value"] < lcl else []
    # Remove the bias, block freezing, mark the answer as wide and set the status.
    data.update(bias_estimate=None, can_freeze=False, wide=True, status="signal" if any(p["signals"] for p in data["points"]) else "stable")
    # Return True because lines were changed.
    return True
