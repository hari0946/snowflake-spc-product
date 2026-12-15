# Start of the file description: run length calculations such as ARL0, ARL1, X-bar power and average time to signal.
"""Run-length maths (float64, no I/O): ARL0 / ARL1 of Shewhart charts, X-bar power, average time to signal, subgroup size for a shift, and the
combined in-control ARL of several run rules by an exact Markov chain (with a seeded simulation to cross-check)."""
# Allow type hints to be written as plain text, so they are looked at later.
from __future__ import annotations

# Import functools, used to remember results that were already calculated.
import functools
# Import math, for square roots and logs.
import math

# Import numpy, a library for number calculations.
import numpy as np
# Import the sparse matrix tools and the statistics tools from scipy.
from scipy import sparse, stats
# Import the solver for sparse equations.
from scipy.sparse.linalg import spsolve

# Import the errors used when an argument is wrong.
from app.errors import BadArgument, InvalidInterval
# Import the SPC constants under a private name.
from app.spc import constants as _constants

# The usual false alarm rate of 3 sigma limits, rounded to 0.0027.
ALPHA_3SIGMA_ROUNDED = 0.0027


# Define a helper that checks the limit width L.
def _L(L: float) -> float:
    # If L is not a finite number above zero, do the next line.
    if isinstance(L, bool) or not isinstance(L, (int, float)) or not (math.isfinite(L) and L > 0):
        # Refuse with a clear message.
        raise BadArgument("L must be a finite number above 0")
    # Return L as a decimal number.
    return float(L)


# ------------------------------------------------------------------ 93 ARL0

# Define the function that calculates the in-control average run length.
def average_run_length_in_control(L: float = 3.0, alpha: float | None = None, sides: int = 2) -> dict:
    # Description text: how the ARL, its spread and its median are worked out from the false alarm chance.
    """Independent points signalling with probability alpha (default 2 Phi(-L)): ARL0 = 1/alpha, SDRL = sqrt(1 - alpha)/alpha, median run length
    ln(0.5)/ln(1 - alpha). sides = 1 gives a one-sided chart (alpha = Phi(-L), ARL0 about twice as long). L <= 0 -> ValueError. alpha given directly must be in (0, 1)."""
    # If the number of sides is not 1 or 2, do the next line.
    if sides not in (1, 2):
        # Refuse with a clear message.
        raise BadArgument("sides must be 1 (one-sided chart) or 2")
    # If no false alarm chance was given, do the next lines.
    if alpha is None:
        # Check the limit width.
        L = _L(L)
        # Work out the false alarm chance from the normal curve.
        alpha = float(sides * stats.norm.sf(L))
    # Otherwise, if the given chance is not a number from 0 up to but not including 1, do the next line.
    elif not (isinstance(alpha, (int, float)) and math.isfinite(alpha) and 0 <= alpha < 1):
        # Refuse with a clear message.
        raise BadArgument("alpha must be in [0, 1)")
    # If the chance is zero, there are no false alarms at all.
    if alpha == 0:                                   # no false alarms at all: the ARL is infinite, reported as null with a reason, never Infinity
        # Return empty values and a reason code, because the run length would be infinite.
        return {"false_alarm_prob_per_point": 0.0, "arl": None, "sdrl": None, "median_run_length": None, "method": "closed_form",
                # Add the reason code.
                "reason_code": "ALPHA_ZERO_ARL_INFINITE"}
    # Return the chance, the ARL, its standard deviation and the median run length.
    return {"false_alarm_prob_per_point": alpha, "arl": 1 / alpha, "sdrl": math.sqrt(1 - alpha) / alpha,
            # Add the median run length, the method and an empty reason code.
            "median_run_length": math.log(0.5) / math.log(1 - alpha), "method": "closed_form", "reason_code": None}


# ------------------------------------------------------------------ 94 / 95 ARL1 and X-bar power

# Define the function that calculates the power of an X-bar chart.
def xbar_power(delta: float, n: int = 1, L: float = 3.0) -> float:
    # Description text: the chance that one subgroup signals for a shift of delta sigmas.
    """P(one subgroup signals) = 1 - [Phi(L - |d| sqrt(n)) - Phi(-L - |d| sqrt(n))] (two-sided; delta in sigmas of individual readings)."""
    # If the subgroup size is not a whole number of at least 1, do the next line.
    if isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or int(n) != n or n < 1:
        # Refuse with a clear message.
        raise BadArgument("n must be an integer >= 1")
    # If the shift is not a finite number, do the next line.
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
        # Refuse with a clear message.
        raise BadArgument("the shift must be a finite number")
    # Check the limit width.
    L = _L(L)
    # Work out the shift of the subgroup mean in sigma units.
    s = abs(delta) * math.sqrt(n)
    # complementary form keeps the far tail exact: 1 - Phi(L - s) + Phi(-L - s)
    # Return the chance of a signal, using the form that keeps the far tail exact.
    return float(stats.norm.sf(L - s) + stats.norm.cdf(-L - s))


# Define the function that calculates the run length after a shift.
def average_run_length_after_a_shift(delta: float, n: int = 1, L: float = 3.0, m_values=(1, 5, 10, 20)) -> dict:
    # Description text: ARL1, its spread and the chance of detecting within m points.
    """ARL1 = 1/(1 - beta), SDRL = sqrt(beta)/(1 - beta), detection within m points 1 - beta^m. delta = 0 returns the in-control values."""
    # Calculate the chance of a signal per point.
    p = xbar_power(delta, n, L)
    # Calculate the chance of no signal.
    beta = 1 - p
    # If nothing can signal, do the next lines.
    if p <= 0:                                        # a limit so wide that nothing signals: the ARL is infinite -> null with a reason
        # Return empty run lengths, because they are infinite.
        return {"shift": delta, "n": n, "detect_prob_per_point": 0.0, "arl": None, "sdrl": None, "median_run_length": None,
                # Add the zero detection chances, the method and the reason code.
                "detect_within": {int(m): 0.0 for m in m_values}, "method": "closed_form", "reason_code": "NO_SIGNAL_PROBABILITY_ARL_INFINITE"}
    # Return the run length, its spread and the detection chance.
    return {"shift": delta, "n": n, "detect_prob_per_point": p, "arl": 1 / p, "sdrl": math.sqrt(beta) / p, "reason_code": None,
            # Add the median run length.
            "median_run_length": math.log(0.5) / math.log(beta) if 0 < beta < 1 else 1.0,
            # Add the chance of detecting within each number of points, and the method.
            "detect_within": {int(m): float(1 - beta ** m) for m in m_values}, "method": "closed_form"}


# Define the function that calculates the power curve of an X-bar chart.
def chance_an_x_bar_chart_detects_a_shift(n: int, delta: float, L: float = 3.0, curve_max: float = 3.0, curve_points: int = 31) -> dict:
    # Description text: the power, ARL1 and the curve over the shift.
    """Power (one subgroup), ARL1 and the power curve over delta in [0, curve_max]. delta < 0 uses |delta|; delta = 0 gives alpha (0.0027), not 0."""
    # Calculate the power for the shift.
    p = xbar_power(delta, n, L)
    # Make a list of shifts from zero up to the largest one.
    ds = np.linspace(0.0, curve_max, curve_points)
    # Return the subgroup size, the shift, the power, the ARL1 and the power curve.
    return {"n": n, "delta": abs(delta), "power": p, "arl1": None if p <= 0 else 1 / p, "curve": [{"delta": float(d), "power": xbar_power(d, n, L)} for d in ds]}


# ------------------------------------------------------------------ 96 ATS

# Define the function that calculates the average time to signal.
def average_time_to_signal(arl: float, interval_seconds: float, rate_per_hour: float | None = None, fraction_nonconforming: float | None = None,
                             # It also takes the operating fraction, a share of the clock the process runs.
                             operating_fraction: float | None = None) -> dict:
    # Description text: the formula and how units at risk are worked out.
    """ATS = ARL h; with the shift at a random moment inside an interval the delay is (ARL - 0.5) h. units_at_risk = ATS x rate (x fraction
    nonconforming for nonconforming_at_risk). interval <= 0 -> ValueError (422 at the route)."""
    # If the interval is missing, not a number or not above zero, do the next line.
    if interval_seconds is None or isinstance(interval_seconds, bool) or not (isinstance(interval_seconds, (int, float)) and math.isfinite(interval_seconds) and interval_seconds > 0):
        # Refuse because the interval is invalid.
        raise InvalidInterval("the sampling interval is missing, zero or negative: the average time to signal cannot be formed")
    # Set a flag saying clock time was used if no operating fraction was given.
    flag = "DIM_SHIFT_CALENDAR_MISSING_CLOCK_TIME_USED" if operating_fraction is None else None
    # If the ARL is empty or not a finite number, do the next lines.
    if arl is None or not (isinstance(arl, (int, float)) and math.isfinite(arl)):
        # Return empty results with the interval.
        return {"ats_seconds": None, "ats_mid_interval_seconds": None, "ats_human": None, "interval_seconds": interval_seconds, "units_at_risk": None,
                # Add the reason code that the ARL is undefined or infinite.
                "nonconforming_at_risk": None, "ats_clock_seconds": None, "reason_code": "ARL_UNDEFINED_OR_INFINITE", "time_basis": "clock", "calendar_flag": flag}
    # If the ARL is not above zero, do the next line.
    if not arl > 0:
        # Refuse with a clear message.
        raise BadArgument("arl must be above 0")
    # Calculate the average time to signal, in seconds.
    ats = arl * interval_seconds
    # Calculate the time from the middle of an interval.
    mid = max(0.0, arl - 0.5) * interval_seconds
    # Build the answer with the times and the readable time.
    out = {"ats_seconds": ats, "ats_mid_interval_seconds": mid, "ats_human": human_duration(ats), "interval_seconds": interval_seconds,
           # Add empty fields for the units at risk.
           "units_at_risk": None, "nonconforming_at_risk": None, "ats_clock_seconds": None, "reason_code": None,
           # Add the time basis and the calendar flag.
           "time_basis": "clock" if operating_fraction is None else "operating", "calendar_flag": flag}
    # If an operating fraction was given, do the next lines.
    if operating_fraction is not None:                      # share of the clock the process runs; the interval is counted in operating time
        # If it is not between 0 and 1, do the next line.
        if not 0 < operating_fraction <= 1:
            # Refuse with a clear message.
            raise ValueError("operating_fraction must be in (0, 1]")
        # Calculate the elapsed clock time, including planned downtime.
        out["ats_clock_seconds"] = ats / operating_fraction        # elapsed time including planned downtime; ats_seconds excludes it
    # If a production rate was given, do the next lines.
    if rate_per_hour is not None:
        # Calculate how many units are made before a signal.
        out["units_at_risk"] = ats / 3600.0 * rate_per_hour
        # If a fraction of bad units was given, do the next line.
        if fraction_nonconforming is not None:
            # Calculate how many bad units are made before a signal.
            out["nonconforming_at_risk"] = out["units_at_risk"] * fraction_nonconforming
    # Return the answer.
    return out


# Define the function that writes a time in seconds in readable words.
def human_duration(seconds: float) -> str:
    # If it is under 90 seconds, do the next line.
    if seconds < 90:
        # Return it in seconds.
        return f"{seconds:.0f} s"
    # If it is under 90 minutes, do the next line.
    if seconds < 5400:
        # Return it in minutes.
        return f"{seconds / 60:.1f} min"
    # If it is under 48 hours, do the next line.
    if seconds < 172800:
        # Return it in hours.
        return f"{seconds / 3600:.1f} h"
    # Return it in days.
    return f"{seconds / 86400:.1f} days"


# ------------------------------------------------------------------ 97 sample size

# Define the function that finds the subgroup size needed to detect a shift.
def sample_size_to_detect_a_shift(delta: float, power: float = 0.5, L: float = 3.0, within_m: int = 1, table_width: int = 3) -> dict:
    # Description text: the smallest size with enough power, checked against the exact power.
    """Smallest n with single-subgroup power >= target: n = ceil(((L + z_power)/delta)^2), then verified (and increased) against the exact power.
    within_m > 1 targets detection within m subgroups: 1 - beta^m >= power. delta = 0, power outside [0.0027, 1) or within_m < 1 -> ValueError."""
    # Check the limit width.
    L = _L(L)
    # If the shift is not a finite number, do the next line.
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
        # Refuse with a clear message.
        raise BadArgument("delta must be a finite number")
    # If the shift is zero, do the next line.
    if delta == 0:
        # Refuse because a zero shift cannot be detected.
        raise BadArgument("delta must be non-zero")
    # If the power is not a number from 0.0027 up to but not including 1, do the next line.
    if not (isinstance(power, (int, float)) and math.isfinite(power) and 0.0027 <= power < 1):
        # Refuse with a clear message.
        raise BadArgument("power must be at least 0.0027 and below 1")
    # If the number of subgroups is not a whole number of at least 1, do the next line.
    if isinstance(within_m, bool) or int(within_m) != within_m or within_m < 1:
        # Refuse with a clear message.
        raise BadArgument("within_m must be a whole number of at least 1")
    # Use the size of the shift without its sign.
    d = abs(delta)
    # Work out the power needed for one subgroup.
    p1 = 1 - (1 - power) ** (1 / within_m)
    # Work out a first estimate of the size.
    n = max(1, math.ceil(((L + stats.norm.ppf(p1)) / d) ** 2 - 1e-12))
    # While the power is still too small, do the next line.
    while xbar_power(d, n, L) < p1 - 1e-12:
        # Make the size one larger.
        n += 1
    # While a smaller size would still be enough, do the next line.
    while n > 1 and xbar_power(d, n - 1, L) >= p1 - 1e-12:
        # Make the size one smaller.
        n -= 1
    # Calculate the power reached.
    ach = xbar_power(d, n, L)
    # Find the first size of the table.
    lo = max(1, n - table_width)
    # Return the size needed, the power reached and the power within the given number of subgroups.
    return {"n_required": n, "achieved_power": ach, "achieved_power_within_m": 1 - (1 - ach) ** within_m, "arl1": 1 / ach,
            # Add the table of sizes with their power and ARL1.
            "table": [{"n": k, "power": xbar_power(d, k, L), "arl1": 1 / xbar_power(d, k, L)} for k in range(lo, n + table_width + 1)],
            # Add advice to use EWMA or CUSUM when the size is above 25.
            "advice": "n above 25: consider an EWMA or CUSUM chart instead of larger subgroups" if n > 25 else None}


# ------------------------------------------------------------------ EWMA / CUSUM ARL with a shift

# Define the function that calculates the EWMA run length.
def ewma_arl(lam: float, L: float, shift: float = 0.0, states: int = 201) -> float:
    # Return the result of the cached calculation, using the size of the shift without its sign.
    return _ewma_arl(lam, L, abs(float(shift)), states)


# Remember up to 512 results of the next function.
@functools.lru_cache(maxsize=512)
# Define the cached EWMA calculation.
def _ewma_arl(lam: float, L: float, shift: float, states: int) -> float:
    # Description text: the Markov chain method for a two-sided EWMA.
    """ARL of the two-sided steady-state EWMA when the mean of the (unit-variance) points is `shift` (Brook-Evans chain, start at the centre)."""
    # Import the design check here, where it is needed.
    from app.spc.charts_time_weighted import validate_design
    # Check the weight and the limit width.
    validate_design(lam, L)
    # Work out the limit H in sigma units.
    H = L * math.sqrt(lam / (2.0 - lam))
    # Work out the width of each state.
    w = 2.0 * H / states
    # Work out the edges of the states.
    edges = -H + w * np.arange(states + 1)
    # Work out the middle of each state.
    mids = 0.5 * (edges[:-1] + edges[1:])
    # Work out where each state moves to on average.
    base = (1.0 - lam) * mids[:, None] + lam * shift
    # Work out the chance of moving from each state to each other state.
    R = stats.norm.cdf((edges[None, 1:] - base) / lam) - stats.norm.cdf((edges[None, :-1] - base) / lam)
    # Solve the equations and return the run length from the centre state.
    return float(np.linalg.solve(np.eye(states) - R, np.ones(states))[states // 2])


# Define the function that calculates the CUSUM run length.
def cusum_arl(k: float, h: float, shift: float = 0.0, states: int = 200) -> float:
    # Return the result of the cached calculation, using the size of the shift without its sign.
    return _cusum_arl(k, h, abs(float(shift)), states)


# Remember up to 512 results of the next function.
@functools.lru_cache(maxsize=512)
# Define the cached CUSUM calculation.
def _cusum_arl(k: float, h: float, shift: float, states: int) -> float:
    # Description text: the two-sided CUSUM run length from the two one-sided lengths.
    """Two-sided tabular CUSUM ARL for mean `shift`: 1/ARL = 1/ARL+ + 1/ARL- with ARL+ at +shift and ARL- at -shift."""
    # Import the design check here, where it is needed.
    from app.spc.charts_time_weighted import validate_cusum
    # Check the reference value and the decision limit.
    validate_cusum(k, h)

    # Define the one-sided calculation.
    def one(delta):
        # Work out the width of each state.
        d = h / (2 * states - 1)
        # Work out the middle value of each state.
        reps = 2.0 * d * np.arange(states)
        # Work out the upper edge of each state.
        up = (2 * np.arange(states) + 1) * d
        # Work out the lower edge of each state.
        lo = np.concatenate([[-np.inf], (2 * np.arange(1, states) - 1) * d])
        # Work out the chance of moving from each state to each other state.
        R = stats.norm.cdf(up[None, :] - reps[:, None] + k - delta) - stats.norm.cdf(lo[None, :] - reps[:, None] + k - delta)
        # Solve the equations and return the run length from the first state.
        return float(np.linalg.solve(np.eye(states) - R, np.ones(states))[0])
    # Combine the upper and lower run lengths into the two-sided run length.
    return 1.0 / (1.0 / one(shift) + 1.0 / one(-shift))


# ------------------------------------------------------------------ 98 combined rules

# rule code -> (k points beyond threshold t (in sigma) within the last m points, all on the same side)
# The rules: how many points beyond how many sigma within how many points, on the same side.
RULES: dict[str, tuple[int, int, float]] = {
    # The Western Electric rules WE1 to WE4.
    "WE1": (1, 1, 3.0), "WE2": (2, 3, 2.0), "WE3": (4, 5, 1.0), "WE4": (8, 8, 0.0),
    # The Nelson rules.
    "N1": (1, 1, 3.0), "N2": (9, 9, 0.0), "N5": (2, 3, 2.0), "N6": (4, 5, 1.0),
    # The AIAG rule and the Westgard rules.
    "A7": (7, 7, 0.0), "WG22": (2, 2, 2.0), "WG41": (4, 4, 1.0), "WG10": (10, 10, 0.0),
}
# engine rule code -> key of RULES above (rules that are not "k of m beyond t sigma" patterns have no exact Markov chain here)
# A lookup from engine rule names to the rule keys above.
ENGINE_TO_ARL = {"beyond_limit": "WE1", "R1_BEYOND_3S": "WE1", "WG_1_3S": "WE1", "R2_2OF3_2S": "WE2", "R3_4OF5_1S": "WE3", "R4_RUN_8": "WE4",
                 # Add the remaining engine rule names.
                 "R5_RUN_9": "N2", "AIAG_RUN_7": "A7", "WG_2_2S": "WG22", "WG_4_1S": "WG41", "WG_10_X": "WG10"}
# The edges of the eight zones of the normal curve.
_EDGES = np.array([-np.inf, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, np.inf])      # eight zones 0..7
# The lower edge of each zone.
_ZONE_LO = _EDGES[:-1]
# The upper edge of each zone.
_ZONE_HI = _EDGES[1:]


# Define a helper that says whether a whole zone lies beyond t sigma on one side.
def _indicator(zone: int, t: float, side: int) -> bool:
    # Description text: t = 0 means simply on that side of the centre.
    """Is every value of the zone beyond `t` sigma on `side` (+1 above, -1 below)? t = 0 means simply on that side of the centre."""
    # Return True if the zone lies beyond t on the chosen side.
    return bool(_ZONE_LO[zone] >= t) if side > 0 else bool(_ZONE_HI[zone] <= -t)


# Define a helper that checks the list of rules and returns their definitions.
def _spec(rules: list[str]):
    # Find the rules that are not supported.
    bad = [r for r in rules if r not in RULES]
    # If there are any, do the next line.
    if bad:
        # Refuse and list the supported rules.
        raise BadArgument(f"unsupported rule(s) {bad}; supported: {sorted(RULES)}")
    # If no rule was given, do the next line.
    if not rules:
        # Refuse because at least one rule is needed.
        raise BadArgument("give at least one rule")
    # Return each distinct rule with its definition.
    return [(r, *RULES[r]) for r in dict.fromkeys(rules)]


# Define a helper that merges zones that no rule can tell apart.
def _canon(zone: int, lag: int, specs) -> int:
    # Description text: it gives the representative zone for a point that was seen some places back.
    """Representative zone for a point `lag` places back: zones that no rule still on its window can tell apart are merged."""
    # Collect the thresholds and sides that rules still use at this distance.
    ts = {(t, s) for (_, k, m, t) in specs if m > lag for s in (1, -1)}
    # Work out which of them the zone is beyond.
    key = tuple(_indicator(zone, t, s) for t, s in sorted(ts))
    # Go through each zone.
    for z in range(8):
        # If the zone behaves the same way, do the next line.
        if tuple(_indicator(z, t, s) for t, s in sorted(ts)) == key:
            # Return that zone as the representative.
            return z
    # Return the zone itself if none matched.
    return zone


# Define a helper that calculates the combined run length of several rules.
def _combined(rules_key: tuple, shift: float):
    # Description text: it is remembered by rule set, shift and constants version.
    """Cached by rule set, shift and constants version (a new constants version never serves an old result)."""
    # Return the cached result.
    return _combined_cached(rules_key, shift, _constants.CONSTANTS_VERSION)


# Remember up to 64 results of the next function.
@functools.lru_cache(maxsize=64)
# Define the cached calculation with a Markov chain.
def _combined_cached(rules_key: tuple, shift: float, constants_version):
    # Check the rules and get their definitions.
    specs = _spec(list(rules_key))
    # Find the longest window among the rules.
    M = max(m for (_, _, m, _) in specs)
    # Work out the chance of each zone for the given shift.
    p = stats.norm.cdf(_ZONE_HI - shift) - stats.norm.cdf(_ZONE_LO - shift)
    # Set any undefined chance to zero.
    p[np.isnan(p)] = 0.0
    # Work out the representative zone for each zone and distance.
    canon = {(z, lag): _canon(z, lag, specs) for z in range(8) for lag in range(0, M + 1)}

    # Define a helper that says whether the history plus a new point makes a signal.
    def signals(hist: tuple, z: int) -> bool:
        # Put the newest point first.
        win = (z,) + hist                                        # most recent first
        # Go through each rule.
        for (_, k, m, t) in specs:
            # Go through each side.
            for s in (1, -1):
                # If enough points in the window are beyond the threshold, do the next line.
                if sum(_indicator(w, t, s) for w in win[:m]) >= k:
                    # Return True, because the rules signal.
                    return True
        # Return False, because nothing signals.
        return False

    # Start the list of states with the empty history.
    index: dict[tuple, int] = {(): 0}
    # Start the order of the states.
    order = [()]
    # Start empty lists for the sparse matrix.
    rows, cols, vals = [], [], []
    # Start at the first state.
    i = 0
    # While there are states left to process, do the next lines.
    while i < len(order):
        # Take the history of the current state.
        hist = order[i]
        # Go through each zone of the next point.
        for z in range(8):
            # If the zone is impossible or the point would signal, do the next line.
            if p[z] <= 0 or signals(hist, z):
                # Skip it.
                continue
            # Build the new history, merging zones that cannot be told apart.
            nh = tuple(canon[(w, j + 1)] for j, w in enumerate(((z,) + hist)[: M - 1]))
            # If this history is new, do the next lines.
            if nh not in index:
                # Give it the next index.
                index[nh] = len(order)
                # Add it to the order.
                order.append(nh)
            # Remember the row of the move.
            rows.append(i)
            # Remember the column of the move.
            cols.append(index[nh])
            # Remember the chance of the move.
            vals.append(p[z])
        # Go to the next state.
        i += 1
    # Count the states.
    n = len(order)
    # Build the matrix of chances.
    Q = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    # Build the matrix to solve.
    A = (sparse.identity(n, format="csc") - Q).tocsc()
    # Solve for the average number of steps.
    x = spsolve(A, np.ones(n))
    # Solve for the second moment.
    m2 = 2 * spsolve(A, x) - x
    # Return the run length, its spread and the number of states.
    return float(x[0]), float(math.sqrt(max(0.0, m2[0] - x[0] ** 2))), n


# Define the function that calculates the run length of several rules together.
def combined_false_alarm_rate_of_several_rules(rules: list[str], shift: float = 0.0) -> dict:
    # Description text: the exact Markov chain method; some rule codes are not supported.
    """Exact ARL of the enabled rules for independent normal points (mean `shift` in sigma units), from the Markov chain over the (merged)
    recent-zone history: each rule is 'k of the last m points beyond t sigma on one side'. Supported codes: WE1-WE4 and N1, N2, N5, N6; others ->
    ValueError. se is 0 (exact); use simulate_arl() for the seeded cross-check."""
    # Check the rules and get their definitions.
    spec = _spec(rules)
    # Collect the names of the rules.
    names = tuple(r for r, *_ in spec)
    # Calculate the run length, its spread and the number of states.
    arl, sd, n = _combined(names, float(shift))
    # Calculate the run length of rule 1 alone, for comparison.
    base = _combined(("WE1",), float(shift))[0]
    # Return the rules, the shift, the run length and its spread.
    return {"rules": list(names), "shift": shift, "arl": arl, "arl0": arl if shift == 0 else None, "sdrl": sd, "se": 0.0, "method": "markov", "states": n,
            # Add the false alarms per 1000 points and the comparison with rule 1 alone.
            "false_alarms_per_1000_points": 1000.0 / arl if shift == 0 else None, "vs_rule1_only": base / arl}


# The largest number of simulation runs allowed.
MAX_SIM_RUNS = 1_000_000
# The fixed random seed, so a simulation gives the same result every time.
SIM_SEED = 12345


# Define the function that simulates the run length of several rules.
def simulate_arl(rules: list[str], shift: float = 0.0, n_runs: int = 200000, seed: int = SIM_SEED, max_steps: int = 20000) -> dict:
    # Description text: Monte Carlo run lengths with a fixed seed; the number of runs is limited.
    """Monte-Carlo run lengths (vectorised over runs, fixed seed) for the same rules; returns the mean and its standard error. n_runs is capped at
    MAX_SIM_RUNS (BadArgument above)."""
    # If the number of runs is not a whole number in the allowed range, do the next line.
    if isinstance(n_runs, bool) or int(n_runs) != n_runs or not 2 <= n_runs <= MAX_SIM_RUNS:
        # Refuse with a clear message.
        raise BadArgument(f"n_runs must be a whole number between 2 and {MAX_SIM_RUNS}")
    # Check the rules and get their definitions.
    specs = _spec(rules)
    # Find the longest window among the rules.
    M = max(m for (_, _, m, _) in specs)
    # Make a random number generator with the fixed seed.
    rng = np.random.default_rng(seed)
    # Start the history of each run as empty.
    hist = np.full((n_runs, M), np.nan)                       # most recent first, NaN = no point yet; only runs still alive are kept
    # Start the length of each run at zero.
    length = np.zeros(n_runs)
    # Number the runs that are still alive.
    ids = np.arange(n_runs)
    # Start at step zero.
    step = 0
    # While there are runs alive and the step limit is not reached, do the next lines.
    while len(ids) and step < max_steps:
        # Go to the next step.
        step += 1
        # Draw a new point for each run, using the shift.
        z = rng.standard_normal(len(ids)) + shift
        # Move the history back by one place.
        hist[:, 1:] = hist[:, :-1]
        # Put the new point first.
        hist[:, 0] = z
        # Start with no signals.
        sig = np.zeros(len(ids), bool)
        # Go through each rule.
        for (_, k, m, t) in specs:
            # Take the window of the rule.
            w = hist[:, :m]
            # Find the points above and below the threshold.
            up, dn = ((w > 0), (w < 0)) if t == 0.0 else ((w > t), (w < -t))
            # Mark the runs where enough points are beyond the threshold.
            sig |= (up.sum(axis=1) >= k) | (dn.sum(axis=1) >= k)
        # Remember the length of the runs that signalled.
        length[ids[sig]] = step
        # Keep only the runs that did not signal.
        keep = ~sig
        # Keep the history of those runs only.
        ids, hist = ids[keep], hist[keep]
    # Give the runs that never signalled the largest length.
    length[ids] = max_steps
    # Remember the runs that never signalled.
    alive = ids
    # Return the mean run length, its standard error, the number of runs, the seed and the number of runs that were cut off.
    return {"arl": float(length.mean()), "se": float(length.std(ddof=1) / math.sqrt(n_runs)), "n_runs": n_runs, "seed": seed, "censored": int(len(alive))}
