# Describe this file: it builds the list of plotted points, matches each point to its limits and runs the warning rules.
"""Assemble the plotted series: assign limit rows to points, compute z, run the rule engine per limit
segment (so a pattern never spans a limit change). Pure, synchronous, no I/O, no clock."""
# Import dataclass so the limit row can be a simple value holder.
from dataclasses import dataclass
# Import the type-hint helpers used to describe the inputs and outputs.
from typing import Any, Mapping, Sequence

# Import numpy for fast number-array work.
import numpy as np
# Import pandas for working with dates and times.
import pandas as pd

# Import the rules module, which checks the warning rules.
from app.spc import rules
# Import a helper that turns a number into None when it is not a finite number.
from app.spc.numeric import finite_or_none


# Make the next class a plain data holder (its values may be changed).
@dataclass
# Define a class that stores one row of control limits and how it was worked out.
class SeriesLimit:
    # The id of this limit row in the database, or None if it is not saved.
    limit_id: int | None
    # The centre line.
    cl: float
    # The upper control limit.
    ucl: float
    # The lower control limit.
    lcl: float
    # The sigma used for the limits.
    sigma: float
    # The method used to work out the sigma.
    sigma_method: str | None
    # Whether the limits are only trial limits (not frozen).
    is_trial: bool
    # The time from which these limits apply.
    valid_from: pd.Timestamp | None
    # The time until which these limits apply.
    valid_to: pd.Timestamp | None
    # Where these limits came from.
    source: str | None = None   # CTRL_LIMITS.LIMIT_SOURCE
    # Whether the baseline had fewer subgroups than the chart type needs.
    baseline_is_trial: bool = False   # frozen from fewer baseline subgroups than the chart type requires
    # Whether the limits and z values depend on each point's subgroup size.
    per_point_n: bool = False   # limits and z depend on each point's subgroup size n
    # The subgroup size the stored sigma refers to.
    n_ref: int | None = None    # with per_point_n: sigma is sigma_xbar at this n, so within sigma = sigma * sqrt(n_ref)
    # The average range, when it is stored directly.
    rbar: float | None = None   # explicit R_bar (rows that do not store it: baseline value)
    # How the average range is worked out from the stored sigma.
    range_basis: str = "xbar"    # R_bar from the stored sigma: sigma_xbar d2 sqrt(n) ('xbar') or 3 sigma / A2~(n) ('median')
    # For the NP chart, whether the lower limit was cut at 0.
    lcl_is_clamped: bool | None = None   # NP chart: the computed LCL was below 0
    # For the G chart, the median line.
    median: float | None = None  # G chart: median line
    # For the G chart, the chance of an event per unit.
    p_hat: float | None = None   # G chart: 1 / (g_bar + 1)
    # For the G chart, the style of limits used.
    limit_form: str | None = None   # G chart: 'probability' | 'three_sigma'
    # For the NP chart, the constant sample size.
    n: int | None = None        # NP chart: the constant sample size
    # For the S-squared chart, the false-alarm level.
    alpha: float | None = None  # S^2 chart: probability-limit alpha
    # For the S-squared chart, the degrees of freedom.
    df: float | None = None     # S^2 chart: degrees of freedom of the limits shown
    # For the moving-average chart, the number of readings averaged.
    span: int | None = None     # MAMR chart: the moving-average span w
    # For the T chart, the centre line converted back to time.
    cl_time: float | None = None   # T chart: limits back-transformed (y ** 3.6)
    # For the T chart, the upper limit converted back to time.
    ucl_time: float | None = None
    # For the T chart, the lower limit converted back to time.
    lcl_time: float | None = None
    # The transformation used, if any.
    transform: str | None = None
    # For the CCC chart, the assumed fraction defective.
    p0: float | None = None        # CCC chart
    # For the CCC chart, the median line.
    median_ccc: float | None = None
    # For the CCC chart, whether a single low point can signal.
    low_signal_possible: bool | None = None
    # The real chance of going above the upper limit (exact limits).
    achieved_alpha_upper: float | None = None
    # The real chance of going below the lower limit (exact limits).
    achieved_alpha_lower: float | None = None
    # The ordinary three-sigma upper limit, for comparison.
    three_sigma_ucl: float | None = None
    # For the demerit chart, the sum used to work out the spread.
    var_sum: float | None = None   # D chart: sum_j w_j^2 u_j
    # For the demerit chart, the weight of each defect class.
    weights: dict | None = None    # D chart: class weights


# Define a function that gives the average range behind a frozen X-bar/R or median row.
def rbar_of(lim: "SeriesLimit", n: int) -> float:
    # Explain what it returns.
    """The mean range behind a frozen X-bar/R or median row."""
    # Import the shared SPC constants inside the function.
    from app.spc import constants
    # Import the median-chart constant inside the function.
    from app.spc.charts_variables import A2_MEDIAN
    # Check whether the average range is stored directly.
    if lim.rbar is not None:
        # If so, return it.
        return lim.rbar
    # Check whether the limits use the midrange method.
    if lim.range_basis == "midrange":                    # sigma = e_M(n) R_bar / d2(n)
        # If so, work out the average range from sigma and the midrange factor.
        return lim.sigma * constants.d2(n) / constants.midrange_sd(n)
    # Otherwise, check whether the limits use the median method.
    if lim.range_basis == "median":
        # If so, work out the average range from sigma and the median factor.
        return 3.0 * lim.sigma / constants.A2_median(n)
    # Otherwise, work out the average range from the stored sigma and the subgroup size.
    return lim.sigma * constants.d2(n) * float(np.sqrt(n))


# Define a function that gives the sigma of a single reading.
def within_sigma(lim: "SeriesLimit") -> float:
    # Explain that it is the stored sigma, or the X-bar sigma scaled up by the subgroup size.
    """The sigma of one reading: the stored sigma, or sigma_xbar * sqrt(n_ref) when it was stored as sigma_xbar."""
    # Return sigma times the square root of the subgroup size if one is stored, otherwise the stored sigma.
    return lim.sigma * float(np.sqrt(lim.n_ref)) if lim.n_ref else lim.sigma


# Define a helper that finds which limit row applies to each point.
def _owners(t: pd.Series, limits: Sequence[SeriesLimit]) -> np.ndarray:
    # Explain that -1 means none and later rows override earlier ones.
    """Index of the limit row that applies to each point (-1 = none); later rows override earlier ones."""
    # Start with -1 (no row) for every point.
    owner = np.full(len(t), -1, dtype="int64")
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Start by marking every point as covered.
        mask = np.ones(len(t), dtype=bool)
        # Check whether the row has a start time.
        if lim.valid_from is not None:
            # If so, keep only points at or after the start.
            mask &= (t >= lim.valid_from).to_numpy()
        # Check whether the row has an end time.
        if lim.valid_to is not None:
            # If so, keep only points before the end.
            mask &= (t < lim.valid_to).to_numpy()
        # Give the covered points the number of this row.
        owner[mask] = k
    # Return the owner of every point.
    return owner


# Define a helper that says whether limits must be scaled by each point's subgroup size.
def _uses_n(lim: SeriesLimit, sizes_seg) -> bool:
    # Explain that no scaling is needed when every point has the baseline's size.
    """Scale by each point's n? Not when every point of an sbar row has the baseline's n: the stored sigma_xbar and the
    stored UCL/LCL then apply as they are, with no rounding noise at the limit."""
    # Check whether the limits do not depend on subgroup size, or no sizes were given.
    if not lim.per_point_n or sizes_seg is None:
        # If so, return false.
        return False
    # Return true unless every point has the same size as the baseline.
    return not (lim.n_ref is not None and bool(np.all(np.asarray(sizes_seg) == lim.n_ref)))


# Define a helper that runs the rules over one segment.
def _evaluate(x, lim, n, rule_set, chart_type, custom_rules, limit_comparison):
    # Explain that with different subgroup sizes the rules run on standardised values.
    """rules.evaluate over one segment. With per-point subgroup sizes the rules run on z = (xbar - cl) / (sigma / sqrt(n))
    against CL 0, sigma 1 and limits +/-3, never on the raw means with one sigma."""
    # Check whether no subgroup sizes are used.
    if n is None:
        # If so, run the rules on the raw values with the row's centre, sigma and limits.
        return rules.evaluate(x, lim.cl, lim.sigma, rule_set, lim.ucl, lim.lcl, chart_type=chart_type,
                              # Pass the chart type, custom rules and comparison style along.
                              custom_rules=custom_rules, limit_comparison=limit_comparison)
    # Otherwise, work out the standardised distance of each point from the centre.
    z = (x - lim.cl) / (within_sigma(lim) / np.sqrt(np.asarray(n, dtype="float64")))
    # Run the rules on those values, with centre 0, sigma 1 and limits of plus and minus 3.
    return rules.evaluate(z, 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type, custom_rules=custom_rules,
                          # Pass the chart type, custom rules and comparison style along.
                          limit_comparison=limit_comparison)


# Define a function that turns the rule results into a flat list of signal records.
def signal_records(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The name of the rule set to use.
    rule_set: str,
    # The chart type, if known.
    chart_type: str | None = None,
    # Custom rules, if any.
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    # How limits are compared, strict by default.
    limit_comparison: str = "strict",
    # The subgroup sizes, if used.
    n: np.ndarray | None = None,
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain that one evaluation is done per limit row that is not a trial.
    """Flat signals from rules.evaluate(), one evaluation per non-trial limit row (a pattern never spans
    a limit change). Each record: point_id, rule_code, side, severity, pattern_point_ids, limit_id."""
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Start an empty list of records.
    out: list[dict[str, Any]] = []
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row is a trial, has no points, has a bad sigma, or its limits do not surround the centre.
        if lim.is_trial or len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0)                 or not (lim.lcl < lim.cl < lim.ucl):
            # If so, skip this row.
            continue
        # Loop over the signals the rules give for this row's points, scaling by subgroup size if needed.
        for s in _evaluate(values[idx], lim, n[idx] if (n is not None and _uses_n(lim, n[idx])) else None, rule_set, chart_type, custom_rules,
                           # Finish the call by passing the comparison style.
                           limit_comparison):
            # Add a record for each signal, built from the lines below.
            out.append({
                # Give the point id, the rule code and the side.
                "point_id": int(point_ids[idx[s["point_index"]]]), "rule_code": s["rule_code"], "side": s["side"],
                # Give the severity and the id of the limit row.
                "severity": s["severity"], "limit_id": lim.limit_id,
                # Give the ids of all points in the pattern.
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in s["pattern_indices"]],
            })
    # Return the list of records.
    return out


# Define the main function that builds the plotted series with z values and signals.
def assemble_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The name of the rule set to use.
    rule_set: str,
    # The chart type, if known.
    chart_type: str | None = None,
    # Custom rules, if any.
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    # How limits are compared, strict by default.
    limit_comparison: str = "strict",
    # Which points are excluded, if any.
    excluded: Sequence[bool] | None = None,
    # The subgroup sizes, if used.
    sizes: np.ndarray | None = None,
    # The subgroup ids, if used.
    subgroup_ids: np.ndarray | None = None,
    # The subgroup standard deviations, if used.
    sds: np.ndarray | None = None,
# Finish the definition: it returns a list of dictionaries, one per point.
) -> list[dict[str, Any]]:
    # Describe the fields of each returned point.
    """Returns one dict per point: point_id, t, value, z, z_reason_code, signals, is_excluded, limit_id, cl, ucl, lcl.
    Excluded points (excluded[i]) keep z and their limit row but are not evaluated and do not take part in any
    rule pattern.
    Trial limits (is_trial=True) give z but never signals. A point covered by several limit rows uses
    the latest one (ordered by valid_from, limit_id); a point covered by none gets z=None/NO_LIMITS."""
    # Count the points.
    n = len(values)
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Find which limit row owns each point.
    owner = _owners(t, limits)

    # Start every point with no z value.
    z: list[float | None] = [None] * n
    # Start every point with the reason "NO_LIMITS".
    reason: list[str | None] = ["NO_LIMITS"] * n
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    # Work out which points to skip: none, or the excluded ones.
    skip = np.zeros(n, dtype=bool) if excluded is None else np.asarray(excluded, dtype=bool)

    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row has no points.
        if len(idx) == 0:
            # If so, skip it.
            continue
        # Take the values of those points.
        x = values[idx]
        # Check whether the row's sigma is missing, not finite or not above zero.
        if lim.sigma is None or not np.isfinite(lim.sigma) or lim.sigma <= 0:
            # If so, loop over its points.
            for i in idx:
                # Mark them with the reason "ZERO_SIGMA".
                reason[i] = "ZERO_SIGMA"
            # Skip to the next row.
            continue
        # Decide whether limits must be scaled by subgroup size.
        use_n = sizes is not None and _uses_n(lim, sizes[idx])
        # Work out the divisor: sigma, or the scaled sigma for each subgroup size.
        denom = lim.sigma if not use_n else within_sigma(lim) / np.sqrt(sizes[idx].astype("float64"))
        # Loop over the points with their z values.
        for i, zi in zip(idx, (x - lim.cl) / denom):
            # Save each z value, or None with a reason if it is not a finite number.
            z[i], reason[i] = finite_or_none(float(zi), "Z_NOT_FINITE")
        # Check whether the row is a trial or its limits do not surround the centre.
        if lim.is_trial or not (lim.lcl < lim.cl < lim.ucl):
            # If so, skip rule checking for this row.
            continue
        # Pick the points that are not excluded.
        ev = idx[~skip[idx]]
        # Loop over the signals the rules give for these points.
        for sig in _evaluate(values[ev], lim, sizes[ev] if use_n else None, rule_set, chart_type, custom_rules,
                             # Finish the call by passing the comparison style.
                             limit_comparison):
            # Add the signal to its point.
            signals[ev[sig["point_index"]]].append({
                # Give the rule code, the side and the severity.
                "rule_code": sig["rule_code"], "side": sig["side"], "severity": sig["severity"],
                # Give the ids of all points in the pattern.
                "pattern_point_ids": [int(point_ids[ev[j]]) for j in sig["pattern_indices"]],
            })

    # Define a small helper that returns the centre and limits for one point.
    def band(i: int) -> tuple[float | None, float | None, float | None]:
        # Check whether the point has no limit row.
        if owner[i] < 0:
            # If so, return no values.
            return None, None, None
        # Get the limit row of this point.
        lim = limits[owner[i]]
        # Check whether the limits do not need scaling by subgroup size.
        if (sizes is None or not lim.per_point_n or lim.sigma is None or not np.isfinite(lim.sigma)
                # Also cover the case where the point has the baseline subgroup size.
                or (lim.n_ref is not None and sizes[i] == lim.n_ref)):
            # If so, return the stored centre and limits.
            return lim.cl, lim.ucl, lim.lcl
        # Otherwise, work out the half-width of the limits for this subgroup size.
        half = 3.0 * within_sigma(lim) / float(np.sqrt(sizes[i]))
        # Return the centre and the scaled limits.
        return lim.cl, lim.cl + half, lim.cl - half

    # Return one dictionary for every point.
    return [
        # Give the point id, time, value and z value.
        {"point_id": int(point_ids[i]), "t": t.iloc[i], "value": float(values[i]), "z": z[i],
         # Give the reason for the z value, the signals and whether the point is excluded.
         "z_reason_code": reason[i], "signals": signals[i], "is_excluded": bool(skip[i]),
         # Give the id of the limit row, or None if there is none.
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         # Give the centre and the two limits.
         "cl": band(i)[0], "ucl": band(i)[1], "lcl": band(i)[2],
         # Give the subgroup id, if used.
         "subgroup_id": None if subgroup_ids is None else int(subgroup_ids[i]),
         # Give the subgroup size, if used.
         "n": None if sizes is None else int(sizes[i]),
         # Give the subgroup mean, if used.
         "xbar": None if sizes is None else float(values[i])}
        # Do this for every point.
        for i in range(n)
    ]


# Define a function that checks the spread chart (range or standard deviation) before the centre chart is read.
def spread_gate(times: pd.Series, spread: np.ndarray, sizes: np.ndarray, limits: Sequence[SeriesLimit],
                # Finish the list of inputs with the comparison style and the kind of spread chart.
                comparison: str = "strict", kind: str = "range") -> tuple[bool, list[int]]:
    # Explain what the check does.
    """Spread-chart gate of the X-bar charts. For each frozen limit row and each point of size n:
      kind 'range': R_bar = sigma_xbar d2(n) sqrt(n) (sigma stored as R_bar / (d2 sqrt(n))); limits D3 R_bar, D4 R_bar;
      kind 's':     S_bar = c4(n) * within sigma;  limits B3(n) S_bar, B4(n) S_bar (B3 = 0 is a floor, not a limit).
    spread is the subgroup range / standard deviation (NaN for n = 1: skipped). Returns (in_control, indices beyond)."""
    # Import the shared SPC constants inside the function.
    from app.spc import constants
    # Import the helpers for chart factors and the limit check.
    from app.spc.subgroups import b3_and_b4, c4_n, d3_and_d4, fixed_limits_phase_ii
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Start an empty list of points beyond their limits.
    bad: list[int] = []
    # Loop over the points that have a limit row.
    for i in np.flatnonzero(owner >= 0):
        # Get the limit row of this point.
        lim = limits[owner[i]]
        # Check whether the row is a trial, has a bad sigma, or the spread is not a finite number.
        if lim.is_trial or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0) or not np.isfinite(spread[i]):
            # If so, skip this point.
            continue
        # Get the subgroup size.
        n = int(sizes[i])
        # Check whether this is a range chart.
        if kind == "range":
            # If so, work out the average range for this size.
            centre = rbar_of(lim, n)
            # Get the range chart factors for this size.
            lo, hi, clamped = d3_and_d4(n)
        # Otherwise (a standard-deviation chart).
        else:
            # Work out the average standard deviation for this size.
            centre = c4_n(n) * within_sigma(lim)
            # Get the standard-deviation chart factors for this size.
            lo, hi, clamped = b3_and_b4(n)
        # Check the spread against the upper limit and the lower limit (none if the lower limit is only a floor).
        side = fixed_limits_phase_ii([spread[i]], hi * centre, -np.inf if clamped else lo * centre, comparison)[0]
        # Check whether the point is beyond a limit.
        if side is not None:
            # If so, add it to the list.
            bad.append(int(i))
    # Return whether the spread is in control, and the list of points beyond the limits.
    return (not bad), bad


# Define a function that builds the spread panel of an X-bar chart.
def assemble_spread_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The ids of the subgroups.
    subgroup_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The ranges (or standard deviations).
    ranges: np.ndarray,
    # The subgroup sizes.
    sizes: np.ndarray,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # How limits are compared, strict by default.
    comparison: str = "strict",
    # The kind of spread chart, "range" or "s".
    kind: str = "range",
# Finish the definition: it returns the points, the limit rows and whether the spread is in control.
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    # Explain what the spread panel is.
    """The spread panel of an X-bar chart: kind 'range' = R chart (XBAR_R), 's' = S chart (XBAR_S), whose fixed sigma hat is
    the row's within sigma (S_bar / c4, or pooled), each point CL_i = c4(n_i) sigma hat, UCL_i = B4 CL_i, LCL_i = B3 CL_i.
    The R chart panel of an X-bar/R chart. The frozen row stores sigma_xbar = R_bar / (d2 sqrt(n)), so the fixed sigma hat
    is sigma_xbar * sqrt(n); each point then has CL = d2(n) sigma hat, UCL = D4 CL, LCL = D3 CL (charts_variables.r_chart).
    Only 'beyond_limit' is evaluated, and a clamped LCL (D3 = 0) never signals low. Trial limits give no signals.
    Returns (points, limit rows, in_control)."""
    # Import the shared SPC constants inside the function.
    from app.spc import constants
    # Import the range chart and standard-deviation chart functions.
    from app.spc.charts_variables import r_chart, s_chart
    # Choose the range chart function or the standard-deviation chart function.
    chart_fn = r_chart if kind == "range" else s_chart
    # Import the helper that checks values against fixed limits.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Count the points.
    n_pts = len(ranges)
    # Start the centre and the two limits as empty (not-a-number) lists.
    cl = np.full(n_pts, np.nan); ucl = np.full(n_pts, np.nan); lcl = np.full(n_pts, np.nan)
    # Start the flags for cut lower limits as false.
    clamped = np.zeros(n_pts, dtype=bool)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n_pts)]
    # Start an empty list of limit rows.
    rows: list[dict[str, Any]] = []
    # Assume the spread is in control.
    in_control = True
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row's sigma is usable.
        ok = bool(lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0)
        # Get the reference subgroup size, from the first point or the first size.
        ref = int(sizes[idx[0]]) if len(idx) else (int(sizes[0]) if n_pts else None)
        # Check whether the sigma is not usable or the size is missing or below 2.
        if not ok or ref is None or ref < 2:
            # If so, skip this row.
            continue
        # Work out the fixed sigma from the stored value, by the chart kind.
        sigma_hat = rbar_of(lim, ref) / constants.d2(ref) if kind == "range" else within_sigma(lim)
        # Check whether this row has points.
        if len(idx):
            # If so, work out the spread chart for them.
            res = chart_fn(ranges[idx], sizes[idx], sigma_hat)
            # Save the centre and limits for those points.
            cl[idx], ucl[idx], lcl[idx] = res.cl, res.ucl, res.lcl
            # Save whether the lower limit was cut.
            clamped[idx] = res.lcl_is_clamped
            # Check whether the row is not a trial.
            if not lim.is_trial:
                # If so, ignore the lower limit where it was cut.
                lo = np.where(res.lcl_is_clamped, -np.inf, res.lcl)
                # Loop over the points with their side of any limit they are beyond.
                for pos, side in zip(idx, fixed_limits_phase_ii(ranges[idx], res.ucl, lo, comparison)):
                    # Check whether the point is beyond a limit and the spread is a real number.
                    if side is not None and np.isfinite(ranges[pos]):
                        # If so, add a signal with the rule code and the side.
                        signals[pos].append({"rule_code": "beyond_limit", "side": "UPPER" if side == "high" else "LOWER",
                                             # Give the severity and the point id.
                                             "severity": "high", "pattern_point_ids": [int(point_ids[pos])]})
                        # Mark the spread as out of control.
                        in_control = False
        # Work out one example of the chart for the reference size, to get the row's limits.
        one = chart_fn([0.0, 0.0], [ref, ref], sigma_hat)
        # Add a row for this limit row with its ids and dates.
        rows.append({"limit_id": lim.limit_id, "valid_from": lim.valid_from, "valid_to": lim.valid_to,
                     # Give the centre, upper limit, lower limit and sigma.
                     "cl": one.cl[0], "ucl": one.ucl[0], "lcl": one.lcl[0], "sigma": sigma_hat,
                     # Give whether the lower limit was cut and whether the row is a trial.
                     "lcl_is_clamped": one.lcl_is_clamped[0], "is_trial": lim.is_trial or lim.baseline_is_trial})
    # Build the list of plotted points.
    points = [
        # Give the subgroup id, point id, time and size.
        {"subgroup_id": int(subgroup_ids[i]), "point_id": int(point_ids[i]), "t": t.iloc[i], "n": int(sizes[i]),
         # Give the value (or None) and the signals.
         "value": None if not np.isfinite(ranges[i]) else float(ranges[i]), "signals": signals[i],
         # Give the centre and the upper limit (or None).
         "cl": None if np.isnan(cl[i]) else float(cl[i]), "ucl": None if np.isnan(ucl[i]) else float(ucl[i]),
         # Give the lower limit (or None) and whether it was cut.
         "lcl": None if np.isnan(lcl[i]) else float(lcl[i]), "lcl_is_clamped": bool(clamped[i])}
        # Do this for every point that has a real spread.
        for i in range(n_pts) if np.isfinite(ranges[i])
    ]
    # Return the points, the limit rows and whether the spread is in control.
    return points, rows, in_control


# Define a function that builds the points of the variance chart.
def assemble_s2_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The ids of the subgroups.
    subgroup_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The variances.
    variances: np.ndarray,
    # The subgroup sizes.
    sizes: np.ndarray,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # How limits are compared, strict by default.
    comparison: str = "strict",
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain how the limits are taken from the pooled variance and each point's size.
    """Points of the S^2 chart. The frozen row stores CL = pooled variance; each point's limits come from its own df = n - 1
    (s2_variance_chart). Probability limits: no z, no zone rules; only 'beyond_limit' runs (a point below the positive LCL
    is a low-side signal). Trial limits give no signals. One dict per point, shaped like assemble_series."""
    # Import the variance chart function.
    from app.spc.charts_variables import s2_variance_chart
    # Import the helper that checks values against fixed limits.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Count the points.
    n_pts = len(variances)
    # Start the centre and the two limits as empty (not-a-number) lists.
    cl = np.full(n_pts, np.nan); ucl = np.full(n_pts, np.nan); lcl = np.full(n_pts, np.nan)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n_pts)]
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row has no points or no usable centre.
        if len(idx) == 0 or not (lim.cl and np.isfinite(lim.cl) and lim.cl > 0):
            # If so, skip it.
            continue
        # Work out the limits for each point, using the frozen pooled variance as the centre.
        res = s2_variance_chart(np.full(len(idx), lim.cl), sizes[idx])    # pooled variance = the frozen CL
        # Save the centre and each point's limits.
        cl[idx], ucl[idx], lcl[idx] = res.cl, res.point_ucl, res.point_lcl
        # Check whether the row is a trial.
        if lim.is_trial:
            # If so, give no signals.
            continue
        # Loop over the points with their side of any limit they are beyond.
        for pos, side in zip(idx, fixed_limits_phase_ii(variances[idx], ucl[idx], lcl[idx], comparison)):
            # Check whether the point is beyond a limit.
            if side is not None:
                # If so, add a signal with the rule code and the side.
                signals[pos].append({"rule_code": "beyond_limit", "side": "UPPER" if side == "high" else "LOWER",
                                     # Give the severity and the point id.
                                     "severity": "high", "pattern_point_ids": [int(point_ids[pos])]})
    # Return one dictionary for every point.
    return [
        # Give the point id, time, value and no z value.
        {"point_id": int(point_ids[i]), "t": t.iloc[i], "value": float(variances[i]), "z": None,
         # Give the z reason and the signals.
         "z_reason_code": "NOT_APPLICABLE" if not np.isnan(cl[i]) else "NO_LIMITS", "signals": signals[i],
         # Give whether it is excluded and the id of the limit row.
         "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         # Give the centre and the upper limit (or None).
         "cl": None if np.isnan(cl[i]) else float(cl[i]), "ucl": None if np.isnan(ucl[i]) else float(ucl[i]),
         # Give the lower limit, the subgroup id and the size.
         "lcl": None if np.isnan(lcl[i]) else float(lcl[i]), "subgroup_id": int(subgroup_ids[i]), "n": int(sizes[i]),
         # Give no subgroup mean.
         "xbar": None}
        # Do this for every point.
        for i in range(n_pts)
    ]


# Define a function that builds the moving-range chart of an individuals chart.
def assemble_mr_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The average moving range of each limit row.
    mrbars: Sequence[float | None],
    # How limits are compared, strict by default.
    comparison: str = "strict",
    # Positions where a moving range must not be counted (for example a tool change).
    breaks: Sequence = (),
# Finish the definition: it returns the points, the limit rows and whether the chart is in control.
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    # Explain how each moving range, centre and limit is worked out.
    """The moving-range chart of an individuals chart: point i >= 2 plots MR_i = |x_i - x_(i-1)| at the time of x_i. Each limit
    row has CL = its MR_bar (mrbars, aligned with limits), UCL = D4(2) MR_bar, LCL = 0 (a clamp: never a low signal). Only
    'beyond_limit' (above the UCL) runs; trial limits give no signals. Returns (points, limit rows, in_control)."""
    # Import the moving-range chart function.
    from app.spc.charts_variables import moving_range_mr_chart
    # Import the helper that checks values against fixed limits.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Work out the moving ranges: the size of the step between each reading and the next.
    mr = np.abs(np.diff(x))
    # Take the ids and times that belong to each moving range.
    ids, mt = point_ids[1:], t.iloc[1:].reset_index(drop=True)
    # Start by keeping every moving range.
    keep = np.ones(len(mr), dtype=bool)
    # Take the earlier time of each pair.
    tp = t.iloc[:-1].reset_index(drop=True)
    # Loop over the break times.
    for b in breaks:                                    # an MR never spans a changeover / tool change
        # Turn the break into a time stamp.
        b = pd.Timestamp(b)
        # Drop any moving range that spans the break.
        keep &= ~((tp < b) & (b <= mt)).to_numpy()
    # Find which limit row owns each moving range.
    owner = _owners(mt, limits)
    # Start the centre and the upper limit as empty (not-a-number) lists.
    cl = np.full(len(mr), np.nan); ucl = np.full(len(mr), np.nan)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(len(mr))]
    # Start an empty list of limit rows.
    rows: list[dict[str, Any]] = []
    # Assume the chart is in control.
    in_control = True
    # Loop over each limit row with its average moving range.
    for k, (lim, mbar) in enumerate(zip(limits, mrbars)):
        # Check whether the average moving range is not usable.
        if not (mbar and np.isfinite(mbar) and mbar > 0):
            # If so, skip this row.
            continue
        # Work out the moving-range chart limits for this average.
        res = moving_range_mr_chart([0.0, mbar], mbar)
        # Add a row with its ids, dates and centre.
        rows.append({"limit_id": lim.limit_id, "valid_from": lim.valid_from, "valid_to": lim.valid_to, "cl": res.cl,
                     # Give the upper limit, a lower limit of 0, the sigma and that the lower limit is cut.
                     "ucl": res.ucl, "lcl": 0.0, "sigma": res.sigma, "lcl_is_clamped": True,
                     # Give whether the row is a trial.
                     "is_trial": lim.is_trial or lim.baseline_is_trial})
        # Find the moving ranges that belong to this row and are kept.
        idx = np.flatnonzero((owner == k) & keep)
        # Save the centre and upper limit for those points.
        cl[idx], ucl[idx] = res.cl, res.ucl
        # Check whether the row is a trial.
        if lim.is_trial:
            # If so, give no signals.
            continue
        # Loop over the points with their side of any limit they are beyond.
        for pos, side in zip(idx, fixed_limits_phase_ii(mr[idx], res.ucl, -np.inf, comparison)):
            # Check whether the point is beyond the upper limit.
            if side is not None:
                # If so, add a signal with the rule code, side UPPER and severity high.
                signals[pos].append({"rule_code": "beyond_limit", "side": "UPPER", "severity": "high",
                                     # Give the id of the point.
                                     "pattern_point_ids": [int(ids[pos])]})
                # Mark the chart as out of control.
                in_control = False
    # Build the list of plotted points.
    points = [
        # Give the ids, the size fields and the time.
        {"subgroup_id": None, "n": None, "measurement_id": int(ids[i]), "point_id": int(ids[i]), "t": mt.iloc[i],
         # Give the value, the signals and the centre (or None).
         "value": float(mr[i]), "signals": signals[i], "cl": None if np.isnan(cl[i]) else float(cl[i]),
         # Give the upper limit, the lower limit (0) and that it is cut.
         "ucl": None if np.isnan(ucl[i]) else float(ucl[i]), "lcl": None if np.isnan(cl[i]) else 0.0, "lcl_is_clamped": True}
        # Do this for every moving range that is kept.
        for i in range(len(mr)) if keep[i]
    ]
    # Return the points, the limit rows and whether the chart is in control.
    return points, rows, in_control


# Define a function that builds the moving-average chart.
def assemble_mamr_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The number of readings in each average.
    w: int,
    # The gap size (in typical steps) after which the average is restarted.
    gap_multiple: float = 3.0,
    # How limits are compared, strict by default.
    comparison: str = "strict",
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain how the averages, limits and z values are worked out.
    """Points of the moving average (MAMR) chart. Each limit row stores CL and sigma = MR_bar / d2(2) of single readings; point i
    has MA_i (w_eff readings), limits CL +/- 3 sigma / sqrt(w_eff), z = (MA - CL) / (sigma / sqrt(w_eff)). Successive averages
    share readings, so only 'beyond_limit' runs; trial limits give no signals."""
    # Import the moving-average chart function.
    from app.spc.charts_variables import moving_average_chart_mamr
    # Import the helper that checks values against fixed limits.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Work out the moving averages.
    res = moving_average_chart_mamr(x, t, w, gap_multiple)
    # Take the averages and the number of readings used in each.
    ma, weff = np.asarray(res.ma, dtype="float64"), np.asarray(res.w_eff, dtype="float64")
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Count the points.
    n = len(x)
    # Start the centre, limits and z values as empty (not-a-number) lists.
    cl = np.full(n, np.nan); ucl = np.full(n, np.nan); lcl = np.full(n, np.nan); z = np.full(n, np.nan)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row has no points or a bad sigma.
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            # If so, skip it.
            continue
        # Work out the half-width of the limits for each point.
        half = 3.0 * lim.sigma / np.sqrt(weff[idx])
        # Save the centre and the two limits.
        cl[idx], ucl[idx], lcl[idx] = lim.cl, lim.cl + half, lim.cl - half
        # Work out the z value of each average.
        z[idx] = (ma[idx] - lim.cl) / (lim.sigma / np.sqrt(weff[idx]))
        # Check whether the row is a trial.
        if lim.is_trial:
            # If so, give no signals.
            continue
        # Loop over the points with their side of any limit they are beyond.
        for pos, side in zip(idx, fixed_limits_phase_ii(ma[idx], ucl[idx], lcl[idx], comparison)):
            # Check whether the point is beyond a limit.
            if side is not None:
                # If so, add a signal with the rule code and the side.
                signals[pos].append({"rule_code": "beyond_limit", "side": "UPPER" if side == "high" else "LOWER",
                                     # Give the severity and the point id.
                                     "severity": "high", "pattern_point_ids": [int(point_ids[pos])]})
    # Return one dictionary for every point.
    return [
        # Give the ids, the time and the average.
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(ma[i]),
         # Give the raw reading, the number of readings and the z value (or None).
         "raw": float(x[i]), "w_eff": int(weff[i]), "z": None if np.isnan(z[i]) else float(z[i]),
         # Give the z reason, the signals and that it is not excluded.
         "z_reason_code": None if not np.isnan(z[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         # Give the id of the limit row.
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         # Give the centre and the upper limit (or None).
         "cl": None if np.isnan(cl[i]) else float(cl[i]), "ucl": None if np.isnan(ucl[i]) else float(ucl[i]),
         # Give the lower limit and the empty subgroup fields.
         "lcl": None if np.isnan(lcl[i]) else float(lcl[i]), "subgroup_id": None, "n": None, "xbar": None}
        # Do this for every point.
        for i in range(n)
    ]


# Define a function that builds the trend (regression) chart.
def assemble_trend_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The time index of each point.
    t_index: Sequence[int],
    # The intercept of the fitted line.
    intercept: float,
    # The slope of the fitted line.
    slope: float,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The name of the rule set to use.
    rule_set: str,
    # The chart type, if known.
    chart_type: str | None = None,
    # Custom rules, if any.
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    # How limits are compared, strict by default.
    limit_comparison: str = "strict",
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain the fitted line, the residuals and the sloped limits.
    """Points of the trend (regression) chart: fitted = a + b t_index, residual = value - fitted, sloped limits
    fitted +/- 3 sigma (sigma of the limit row valid at the point). Rules run on the standardised residuals
    (CL 0, sigma 1, limits +/-3) per limit row; trial limits give no signals. One dict per point."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the time index into an array of decimal numbers.
    ti = np.asarray(t_index, dtype="float64")
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Work out the fitted value at each point.
    fitted = intercept + slope * ti
    # Work out each point's residual: the value minus the fitted value.
    resid = x - fitted
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Count the points.
    n = len(x)
    # Start the sigma of every point as empty (not-a-number).
    sig = np.full(n, np.nan)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row has no points or a bad sigma.
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            # If so, skip it.
            continue
        # Save this row's sigma for its points.
        sig[idx] = lim.sigma
        # Check whether the row is a trial.
        if lim.is_trial:
            # If so, give no signals.
            continue
        # Run the rules on the standardised residuals of this row.
        for sg in rules.evaluate(resid[idx] / lim.sigma, 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type,
                                 # Pass the custom rules and the comparison style.
                                 custom_rules=custom_rules, limit_comparison=limit_comparison):
            # Add each signal to its point.
            signals[idx[sg["point_index"]]].append({
                # Give the rule code, the side and the severity.
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                # Give the ids of all points in the pattern.
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    # Return one dictionary for every point.
    return [
        # Give the id, the time and the time index.
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "t_index": int(ti[i]),
         # Give the value, the fitted value and the residual.
         "value": float(x[i]), "fitted": float(fitted[i]), "residual": float(resid[i]),
         # Give the z value (or None).
         "z": None if np.isnan(sig[i]) else float(resid[i] / sig[i]),
         # Give the z reason, the signals and that it is not excluded.
         "z_reason_code": None if not np.isnan(sig[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         # Give the id of the limit row.
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         # Give the centre (the fitted value) and the upper limit.
         "cl": float(fitted[i]), "ucl": None if np.isnan(sig[i]) else float(fitted[i] + 3.0 * sig[i]),
         # Give the lower limit.
         "lcl": None if np.isnan(sig[i]) else float(fitted[i] - 3.0 * sig[i]),
         # Give the empty subgroup fields.
         "subgroup_id": None, "n": None, "xbar": None}
        # Do this for every point.
        for i in range(n)
    ]


# Define a function that builds the residual chart (the error of a one-step-ahead prediction).
def assemble_residual_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The prediction slope (how much each reading depends on the one before).
    phi: float,
    # The prediction constant.
    c: float,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The name of the rule set to use.
    rule_set: str,
    # The chart type, if known.
    chart_type: str | None = None,
    # Custom rules, if any.
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    # How limits are compared, strict by default.
    limit_comparison: str = "strict",
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain the prediction, the residual and the limits.
    """Points of the residual chart: predicted_t = c + phi x_(t-1), residual_t = x_t - predicted_t (the first reading has
    neither). Limits CL 0, +/- 3 sigma_e of the limit row valid at the point. Rules run on the standardised residuals per limit
    row; trial limits give no signals."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Count the points.
    n = len(x)
    # Start every prediction as empty (not-a-number).
    pred = np.full(n, np.nan)
    # Predict each reading from the one before it.
    pred[1:] = c + phi * x[:-1]
    # Work out each residual: the value minus the prediction.
    resid = x - pred
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Start the sigma of every point as empty (not-a-number).
    sig = np.full(n, np.nan)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row and have a residual.
        idx = np.flatnonzero((owner == k) & ~np.isnan(resid))
        # Check whether the row has no points or a bad sigma.
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            # If so, skip it.
            continue
        # Save this row's sigma for its points.
        sig[idx] = lim.sigma
        # Check whether the row is a trial.
        if lim.is_trial:
            # If so, give no signals.
            continue
        # Run the rules on the standardised residuals of this row.
        for sg in rules.evaluate(resid[idx] / lim.sigma, 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type,
                                 # Pass the custom rules and the comparison style.
                                 custom_rules=custom_rules, limit_comparison=limit_comparison):
            # Add each signal to its point.
            signals[idx[sg["point_index"]]].append({
                # Give the rule code, the side and the severity.
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                # Give the ids of all points in the pattern.
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    # Define a small helper that turns a number into None if it is not a number.
    nn = lambda v: None if np.isnan(v) else float(v)
    # Return one dictionary for every point.
    return [
        # Give the id, the time and the value.
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
         # Give the prediction, the residual and the z value (or None).
         "predicted": nn(pred[i]), "residual": nn(resid[i]), "z": None if np.isnan(sig[i]) else float(resid[i] / sig[i]),
         # Give the z reason, the signals and that it is not excluded.
         "z_reason_code": None if not np.isnan(sig[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         # Give the id of the limit row and the centre (0 when there is a residual).
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": 0.0 if not np.isnan(resid[i]) else None,
         # Give the upper and lower limits.
         "ucl": None if np.isnan(sig[i]) else float(3.0 * sig[i]), "lcl": None if np.isnan(sig[i]) else float(-3.0 * sig[i]),
         # Give the empty subgroup fields.
         "subgroup_id": None, "n": None, "xbar": None}
        # Do this for every point.
        for i in range(n)
    ]


# Define a function that builds the short-run Z-MR chart (several products on one chart).
def assemble_zmr_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The product of each point.
    products: Sequence[Any],
    # The result of the Z-MR calculation.
    zr: Any,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The name of the rule set to use.
    rule_set: str,
    # The chart type, if known.
    chart_type: str | None = None,
    # Custom rules, if any.
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    # How limits are compared, strict by default.
    limit_comparison: str = "strict",
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain which points are checked and which are only shown.
    """Points of the short-run Z-MR chart (zr: charts_variables.ZmrResult). Evaluated points have Z against the fixed limits
    CL 0, +/-3; the rules run on the evaluated Z in time order per limit row; trial limits give no signals. Points of a product
    without a usable baseline (or sigma_p = 0) are shown but not evaluated (evaluated False)."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Count the points.
    n = len(x)
    # Mark which points were evaluated.
    ev = np.asarray(zr.evaluated, dtype=bool)
    # Turn the z values into an array, with empty ones as not-a-number.
    z = np.array([np.nan if v is None else v for v in zr.z], dtype="float64")
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the evaluated points that belong to this row.
        idx = np.flatnonzero((owner == k) & ev)
        # Check whether the row is a trial or has no points.
        if lim.is_trial or len(idx) == 0:
            # If so, skip it.
            continue
        # Run the rules on the z values of this row, with centre 0 and limits of plus and minus 3.
        for sg in rules.evaluate(z[idx], 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type, custom_rules=custom_rules,
                                 # Pass the comparison style.
                                 limit_comparison=limit_comparison):
            # Add each signal to its point.
            signals[idx[sg["point_index"]]].append({
                # Give the rule code, the side and the severity.
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                # Give the ids of all points in the pattern.
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    # Turn each product into text, or None if it is missing.
    prod = [None if p is None or (isinstance(p, float) and np.isnan(p)) or p is pd.NA else str(p) for p in products]
    # Return one dictionary for every point.
    return [
        # Give the id, the time and the value.
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
         # Give the product, the target, the product sigma, the z value and the moving-range z value.
         "product_id": prod[i], "target": zr.target[i], "sigma_p": zr.sigma_p[i], "z": zr.z[i], "mr_z": zr.mr_z[i],
         # Give the z reason, whether it was evaluated, the signals and that it is not excluded.
         "z_reason_code": zr.reason[i], "evaluated": bool(ev[i]), "signals": signals[i], "is_excluded": False,
         # Give the id of the limit row.
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         # Give the fixed centre and limits, only when the point was evaluated.
         "cl": 0.0 if ev[i] else None, "ucl": 3.0 if ev[i] else None, "lcl": -3.0 if ev[i] else None,
         # Give the empty subgroup fields.
         "subgroup_id": None, "n": None, "xbar": None}
        # Do this for every point.
        for i in range(n)
    ]


# Define a function that builds the zone chart (a score for how far each point is from the centre).
def assemble_zone_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The weight given to each zone.
    weights: Sequence[int],
    # The score at which a signal is raised.
    threshold: int,
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain that the score restarts at the first point of each limit row.
    """Points of the zone chart: per limit row (CL, sigma) the Jaehn score restarts at the row's first point. Points before the
    first row have no zone. Signals ('ZONE_SCORE', side by the run's side) are listed for frozen rows only."""
    # Import the zone chart function.
    from app.spc.charts_variables import zone_chart
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Count the points.
    n = len(x)
    # Start every point with no zone result.
    zp: list[Any] = [None] * n
    # Start every point's score start at 0.
    start: list[int] = [0] * n
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row has no points.
        if len(idx) == 0:
            # If so, skip it.
            continue
        # Loop over the points with their zone results for this row.
        for pos, zr in zip(idx, zone_chart(x[idx], lim.cl, lim.sigma, weights, threshold)):
            # Save the zone result for the point.
            zp[pos] = zr
            # Save where the score run started.
            start[pos] = int(idx[zr.start])
    # Start an empty list for the result.
    out = []
    # Loop over every point.
    for i in range(n):
        # Get its zone result.
        zr = zp[i]
        # Start an empty list of signals.
        sigs = []
        # Check whether there is a signal and the limits are not a trial.
        if zr is not None and zr.signal and not limits[owner[i]].is_trial:
            # If so, add a signal with the rule code ZONE_SCORE, the side and severity high.
            sigs.append({"rule_code": "ZONE_SCORE", "side": "UPPER" if zr.side == "above" else "LOWER", "severity": "high",
                         # Give the ids of the points in the run that are in the same limit row.
                         "pattern_point_ids": [int(point_ids[j]) for j in range(start[i], i + 1)
                                               # Finish the list of ids.
                                               if owner[j] == owner[i]]})
        # Add the point's dictionary to the result.
        out.append({
            # Give the id, the time and the value.
            "point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
            # Give the z value and the reason.
            "z": None if zr is None else zr.z, "z_reason_code": None if zr is not None else "NO_LIMITS",
            # Give the zone and the side.
            "zone": None if zr is None else zr.zone, "side": None if zr is None else zr.side,
            # Give the weight and the score.
            "weight": None if zr is None else zr.weight, "score": None if zr is None else zr.score,
            # Give the signal flag, the signals and that it is not excluded.
            "signal": None if zr is None else zr.signal, "signals": sigs, "is_excluded": False,
            # Give the id of the limit row.
            "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
            # Give the centre line.
            "cl": None if owner[i] < 0 else limits[owner[i]].cl,
            # Give the upper and lower limits.
            "ucl": None if owner[i] < 0 else limits[owner[i]].ucl, "lcl": None if owner[i] < 0 else limits[owner[i]].lcl,
            # Give the empty subgroup fields.
            "subgroup_id": None, "n": None, "xbar": None})
    # Return the list of points.
    return out


# Define a function that builds the Levey-Jennings chart (a lab quality-control chart).
def assemble_lj_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The control level of each point.
    levels: Sequence[Any],
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # How limits are compared, strict by default.
    comparison: str = "strict",
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain that each limit row is a control lot and the rules run only within a lot.
    """Points of the Levey-Jennings chart. Each limit row is a control lot (CL = mean, sigma = s); the rules 1_3s (reject) and
    1_2s_warning (warning) run on z = (x - mean) / s within the row only, so nothing carries across a lot change. Trial rows
    (no frozen lot) give no signals."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Count the points.
    n = len(x)
    # Start every z value as empty (not-a-number).
    z = np.full(n, np.nan)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    # Set the two rules used: the 1-3s reject rule and the 1-2s warning rule.
    plan = [{"rule_code": "1_3s", "enabled": True, "params": None}, {"rule_code": "1_2s_warning", "enabled": True, "params": None}]
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row has no points or a bad sigma.
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            # If so, skip it.
            continue
        # Work out the z value of each point in this row.
        z[idx] = (x[idx] - lim.cl) / lim.sigma
        # Check whether the row is a trial.
        if lim.is_trial:
            # If so, give no signals.
            continue
        # Run the two rules on the points of this row.
        for sg in rules.evaluate(x[idx], lim.cl, lim.sigma, rules.CUSTOM, lim.cl + 3 * lim.sigma, lim.cl - 3 * lim.sigma,
                                 # Pass the rules and the comparison style.
                                 custom_rules=plan, limit_comparison=comparison):
            # Add each signal to its point.
            signals[idx[sg["point_index"]]].append({
                # Give the rule code, the side and the severity.
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                # Give the ids of all points in the pattern.
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    # Turn each level into text, or None if it is missing.
    lv = [None if l is None or (isinstance(l, float) and np.isnan(l)) or l is pd.NA else str(l) for l in levels]
    # Return one dictionary for every point.
    return [
        # Give the id, the time and the value.
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
         # Give no run id, the level and the z value (or None).
         "run_id": None, "level": lv[i], "z": None if np.isnan(z[i]) else float(z[i]),
         # Give the z reason, the signals and that it is not excluded.
         "z_reason_code": None if not np.isnan(z[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         # Give the id of the limit row.
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         # Give the centre and the upper limit (or None).
         "cl": None if owner[i] < 0 else limits[owner[i]].cl, "ucl": None if owner[i] < 0 else limits[owner[i]].ucl,
         # Give the lower limit and the empty subgroup fields.
         "lcl": None if owner[i] < 0 else limits[owner[i]].lcl, "subgroup_id": None, "n": None, "xbar": None}
        # Do this for every point.
        for i in range(n)
    ]


# Define a function that builds the EWMA prediction chart (the forecast error of each reading).
def assemble_ewma_pred_series(
    # The ids of the points.
    point_ids: np.ndarray,
    # The times of the points.
    times: pd.Series,
    # The plotted values.
    values: np.ndarray,
    # The forecast of each reading.
    forecast: Sequence[float],
    # The forecast error of each reading.
    error: Sequence[float],
    # The limit rows.
    limits: Sequence[SeriesLimit],
    # The name of the rule set to use.
    rule_set: str,
    # The chart type, if known.
    chart_type: str | None = None,
    # Custom rules, if any.
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    # How limits are compared, strict by default.
    limit_comparison: str = "strict",
# Finish the definition: it returns a list of dictionaries.
) -> list[dict[str, Any]]:
    # Explain that the plotted value is the forecast error, with limits of plus and minus 3 sigma.
    """Points of the EWMA prediction chart: the plotted statistic is the forecast error e_t = x_t - z_(t-1) with CL 0 and limits
    +/- 3 sigma_e of the limit row valid at the point. Rules run on the standardised errors per limit row; trial limits give no signals."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the forecast errors into an array of decimal numbers.
    e = np.asarray(error, dtype="float64")
    # Turn the times into a clean list of date-times.
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    # Find which limit row owns each point.
    owner = _owners(t, limits)
    # Count the points.
    n = len(x)
    # Start the sigma of every point as empty (not-a-number).
    sig = np.full(n, np.nan)
    # Start every point with no signals.
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    # Loop over each limit row with its position.
    for k, lim in enumerate(limits):
        # Find the points that belong to this row.
        idx = np.flatnonzero(owner == k)
        # Check whether the row has no points or a bad sigma.
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            # If so, skip it.
            continue
        # Save this row's sigma for its points.
        sig[idx] = lim.sigma
        # Check whether the row is a trial.
        if lim.is_trial:
            # If so, give no signals.
            continue
        # Run the rules on the standardised errors of this row.
        for sg in rules.evaluate(e[idx] / lim.sigma, 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type,
                                 # Pass the custom rules and the comparison style.
                                 custom_rules=custom_rules, limit_comparison=limit_comparison):
            # Add each signal to its point.
            signals[idx[sg["point_index"]]].append({
                # Give the rule code, the side and the severity.
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                # Give the ids of all points in the pattern.
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    # Return one dictionary for every point.
    return [
        # Give the id, the time and the value.
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
         # Give the forecast, the error and the z value (or None).
         "forecast": float(forecast[i]), "error": float(e[i]), "z": None if np.isnan(sig[i]) else float(e[i] / sig[i]),
         # Give the z reason, the signals and that it is not excluded.
         "z_reason_code": None if not np.isnan(sig[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         # Give the id of the limit row and the centre (0).
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": 0.0,
         # Give the upper and lower limits.
         "ucl": None if np.isnan(sig[i]) else float(3.0 * sig[i]), "lcl": None if np.isnan(sig[i]) else float(-3.0 * sig[i]),
         # Give the empty subgroup fields.
         "subgroup_id": None, "n": None, "xbar": None}
        # Do this for every point.
        for i in range(n)
    ]
