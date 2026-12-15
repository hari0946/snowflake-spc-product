# Describe this file: the one place where all control-chart warning rules are checked, with no database or clock use.
"""The only rule engine. Pure, synchronous, float64, no I/O, no clock.

RULES is the single registry {rule_code: function}; each rule row prompt adds ONE function with
@register("CODE"). A rule function has the signature

    fn(ctx: RuleContext, params: Mapping | None = None) -> list[Signal]

`evaluate` runs the rules of a rule set over ONE segment of one chart: the caller splits the chart at
every limit change and chart restart (so a pattern can never span one), calls evaluate per segment
and maps point_index back to the chart. Excluded rows are already removed from `points`.

Signal = {point_index, rule_code, side, severity, pattern_indices}
  indices are 0-based positions in `points`; pattern_indices are sorted and include point_index;
  side is 'UPPER' | 'LOWER' | None; severity is 'high' | 'medium' | 'low', defined by the rule.

z = (x - CL) / sigma. Zone boundaries j = 1..3, per point:
  with UCL/LCL: CL + j (UCL - CL) / 3 above and CL - j (CL - LCL) / 3 below  (asymmetric / per-point limits)
  without:      CL +/- j sigma
"""
# Import dataclass so the rule context can be a simple read-only value holder.
from dataclasses import dataclass
# Import the type-hint helpers used to describe rule functions and their inputs.
from typing import Any, Callable, Mapping, Sequence, TypedDict

# Import numpy for fast number-array work.
import numpy as np

# Import the error types this file raises for bad input or a rule that does not fit a chart.
from app.errors import BadArgument, InvalidInput, RuleNotApplicable

# The chart_type string of a Levey-Jennings chart: the WESTGARD rule set and the Westgard rule codes are restricted to it.
# Store the chart type name of a Levey-Jennings chart, the only chart the Westgard rules may be used on.
LEVEY_JENNINGS_CHART_TYPE: str | None = "LEVEY_JENNINGS"

# List the allowed sides of a signal: above the upper limit, below the lower limit, or neither.
SIDES = ("UPPER", "LOWER", None)
# List the allowed severities of a signal.
SEVERITIES = ("high", "medium", "low")

# rule_code -> display name; each rule row prompt adds its entry. Unlisted codes display as the code.
# Create an empty table that maps each rule code to its display name; it is filled in near the end of the file.
RULE_NAMES: dict[str, str] = {}


# Define a function that returns the display name of a rule.
def rule_name(rule_code: str) -> str:
    # Return the stored name, or the code itself if there is no name.
    return RULE_NAMES.get(rule_code, rule_code)


# Define the shape of a signal: a dictionary with fixed keys.
class Signal(TypedDict):
    # The position of the point that raised the signal.
    point_index: int
    # The code of the rule that raised it.
    rule_code: str
    # The side: above, below or none.
    side: str | None
    # The severity: high, medium or low.
    severity: str
    # The positions of all points that make up the pattern.
    pattern_indices: list[int]


# Make the next class a frozen value holder, so its values cannot be changed later.
@dataclass(frozen=True)
# Define the bundle of numbers every rule receives about one segment of a chart.
class RuleContext:
    # The plotted values.
    x: np.ndarray            # plotted statistics, float64, shape (N,)
    # The distance of each value from the centre line, measured in sigmas.
    z: np.ndarray            # (x - cl) / sigma
    # The centre line.
    cl: float
    # The sigma, the size of one standard step.
    sigma: float
    # The upper control limit for each point.
    ucl: np.ndarray          # per-point; CL + 3 sigma when no limits were given
    # The lower control limit for each point.
    lcl: np.ndarray          # per-point; CL - 3 sigma when no limits were given
    # The three upper zone boundaries for each point.
    zone_upper: np.ndarray   # shape (3, N): zone_upper[j-1] = upper boundary j
    # The three lower zone boundaries for each point.
    zone_lower: np.ndarray   # shape (3, N): zone_lower[j-1] = lower boundary j
    # How limits are compared, "strict" or "inclusive", read from the app settings.
    comparison: str = "strict"  # APP_CONFIG LIMIT_COMPARISON: 'strict' | 'inclusive'


# Describe what a rule function looks like: it takes the context and options and returns a list of signals.
RuleFn = Callable[[RuleContext, Mapping[str, Any] | None], list[Signal]]

# Create the empty table of all rules, keyed by rule code.
RULES: dict[str, RuleFn] = {}

# rule_set -> ordered rule codes. Filled in by the rule row prompts (each says which sets it joins).
# Create the table of rule sets; every set starts with the "beyond limit" rule.
RULE_SETS: dict[str, tuple[str, ...]] = {k: ("beyond_limit",) for k in ("WE", "NELSON", "AIAG", "WESTGARD")}
# Name the user-defined rule set "CUSTOM".
CUSTOM = "CUSTOM"
# Build the list of all rule set names, with CUSTOM last.
RULE_SET_NAMES = (*RULE_SETS, CUSTOM)


# Define a function that registers a rule under a code (used as a decorator).
def register(rule_code: str) -> Callable[[RuleFn], RuleFn]:
    # Define the inner function that does the registering for one rule function.
    def deco(fn: RuleFn) -> RuleFn:
        # Check whether the code is already registered.
        if rule_code in RULES:
            # If so, stop with an error, because every code must be unique.
            raise ValueError(f"rule {rule_code!r} is already registered")
        # Store the rule function in the table under its code.
        RULES[rule_code] = fn
        # Return the function unchanged, so it can still be called directly.
        return fn

    # Return the inner function so Python can apply it.
    return deco


# Define a function that builds a signal and checks it is valid.
def make_signal(point_index: int, rule_code: str, side: str | None, severity: str,
                # Finish the list of inputs with the list of pattern positions.
                pattern_indices: Sequence[int]) -> Signal:
    # Explain that rule functions use this to create their signals.
    """Build a validated signal (use this inside rule functions)."""
    # Check whether the side is not one of the allowed values.
    if side not in SIDES:
        # If so, stop with an error.
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    # Check whether the severity is not one of the allowed values.
    if severity not in SEVERITIES:
        # If so, stop with an error.
        raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")
    # Build the sorted list of pattern positions, always including the signal's own point.
    pattern = sorted({int(i) for i in pattern_indices} | {int(point_index)})
    # Return the signal as a dictionary with its point, rule code and side.
    return {"point_index": int(point_index), "rule_code": rule_code, "side": side,
            # Finish the signal with its severity and pattern positions.
            "severity": severity, "pattern_indices": pattern}


# Define a helper that turns a single number or a list into one value per point.
def _per_point(value, n: int, name: str) -> np.ndarray:
    # Turn the value into an array of decimal numbers.
    a = np.asarray(value, dtype="float64")
    # Check whether it is a single number.
    if a.ndim == 0:
        # If so, repeat it once for every point.
        a = np.full(n, float(a))
    # Check whether the array does not have exactly one value per point.
    if a.shape != (n,):
        # If so, stop with an error naming the input.
        raise ValueError(f"{name} must be a scalar or have one value per point ({n})")
    # Check whether any value is not a finite number.
    if not np.all(np.isfinite(a)):
        # If so, stop with an error.
        raise ValueError(f"{name} must be finite")
    # Return the array.
    return a


# Define a function that builds the context (the bundle of numbers) that the rules need.
def build_context(points, cl: float, sigma: float, ucl=None, lcl=None, comparison: str = "strict") -> RuleContext:
    # Turn the points into an array of decimal numbers.
    x = np.asarray(points, dtype="float64")
    # Check whether the points are not a one-dimensional list.
    if x.ndim != 1:
        # If so, stop with an error.
        raise ValueError("points must be 1-D")
    # Check whether any point is not a finite number.
    if not np.all(np.isfinite(x)):
        # If so, stop with an error asking for empty rows to be removed first.
        raise ValueError("points must be finite (remove NULL/NaN rows first)")
    # Check whether the centre line is not a finite number.
    if not np.isfinite(cl):
        # If so, stop with an error.
        raise ValueError("cl must be finite")
    # Check whether sigma is not a finite number above 0.
    if not (np.isfinite(sigma) and sigma > 0):
        # If so, stop with an error.
        raise ValueError("sigma must be finite and > 0")
    # Count the points.
    n = len(x)
    # Check whether only one of the two limits was given.
    if (ucl is None) != (lcl is None):
        # If so, stop with an error, because both or neither are needed.
        raise ValueError("give both ucl and lcl, or neither")
    # Build the zone numbers 1, 2 and 3 as a column.
    j = np.arange(1, 4, dtype="float64")[:, None]
    # Check whether no limits were given.
    if ucl is None:
        # If so, make the upper limit three sigmas above the centre for every point.
        u = np.full(n, cl + 3.0 * sigma)
        # Make the lower limit three sigmas below the centre for every point.
        l = np.full(n, cl - 3.0 * sigma)
        # Make the upper zone boundaries at 1, 2 and 3 sigmas above the centre.
        up = cl + j * sigma * np.ones(n)
        # Make the lower zone boundaries at 1, 2 and 3 sigmas below the centre.
        lo = cl - j * sigma * np.ones(n)
    # Otherwise (limits were given).
    else:
        # Turn each limit into one value per point.
        u, l = _per_point(ucl, n, "ucl"), _per_point(lcl, n, "lcl")
        # Check whether any upper limit is not above the centre or any lower limit is not below it.
        if np.any(u <= cl) or np.any(l >= cl):
            # If so, stop with an error, because the limits must surround the centre.
            raise ValueError("need lcl < cl < ucl")
        # Make the upper zone boundaries at one, two and three thirds of the way to the upper limit.
        up = cl + j * (u - cl) / 3.0
        # Make the lower zone boundaries at one, two and three thirds of the way to the lower limit.
        lo = cl - j * (cl - l) / 3.0
    # Return the context object with the points, their sigma distances, the limits and the zone boundaries.
    return RuleContext(x, (x - cl) / sigma, float(cl), float(sigma), u, l, up, lo, comparison)


# Register the next function as the rule "beyond_limit".
@register("beyond_limit")
# Define the rule that flags a point beyond the frozen limits.
def _beyond_limit(ctx: RuleContext, params: Mapping[str, Any] | None = None) -> list[Signal]:
    # Explain that a point above the upper limit or below the lower limit is a high-severity signal.
    """Phase II: a point above the UCL (side UPPER) or below the LCL (side LOWER) of the frozen limits;
    app.spc.subgroups.fixed_limits_phase_ii decides, with ctx.comparison ('strict' or 'inclusive'). Severity 'high'."""
    # Import the helper that compares points with fixed limits, here inside the function.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Find out which points are beyond a limit, and on which side.
    sides = fixed_limits_phase_ii(ctx.x, ctx.ucl, ctx.lcl, ctx.comparison)
    # Return a signal for every point that is beyond a limit, with side UPPER for high and LOWER for low.
    return [make_signal(i, "beyond_limit", "UPPER" if s == "high" else "LOWER", "high", [i])
            # Loop over each point and its side, keeping only the points that are beyond a limit.
            for i, s in enumerate(sides) if s is not None]


# Register the next function as the rule "1_3s".
@register("1_3s")
# Define the Westgard rule that flags a result beyond the 3-sigma lines.
def _one_three_s(ctx: RuleContext, params: Mapping[str, Any] | None = None) -> list[Signal]:
    # Explain that this is the "reject" rule beyond the upper or lower limit.
    """Levey-Jennings / Westgard 1_3s (reject): a result beyond the mean +/- 3s lines (UCL / LCL of the chart)."""
    # Import the helper that compares points with fixed limits, here inside the function.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Find out which points are beyond a limit, and on which side.
    sides = fixed_limits_phase_ii(ctx.x, ctx.ucl, ctx.lcl, ctx.comparison)
    # Return a high-severity signal for every point that is beyond a limit.
    return [make_signal(i, "1_3s", "UPPER" if sd == "high" else "LOWER", "high", [i]) for i, sd in enumerate(sides) if sd]


# Register the next function as the rule "1_2s_warning".
@register("1_2s_warning")
# Define the Westgard rule that warns about a result beyond the 2-sigma lines.
def _one_two_s_warning(ctx: RuleContext, params: Mapping[str, Any] | None = None) -> list[Signal]:
    # Explain that a result beyond 3 sigma is a reject, not a warning.
    """Westgard 1_2s (warning): a result beyond the mean +/- 2s lines but not beyond +/- 3s (a 1_3s result is a reject, not a
    warning). The 2s lines are CL +/- 2 (UCL - CL) / 3, i.e. zone boundary j = 2."""
    # Import the helper that compares points with fixed limits, here inside the function.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Find the points beyond the 2-sigma lines.
    two = fixed_limits_phase_ii(ctx.x, ctx.zone_upper[1], ctx.zone_lower[1], ctx.comparison)
    # Find the points beyond the 3-sigma lines.
    three = fixed_limits_phase_ii(ctx.x, ctx.ucl, ctx.lcl, ctx.comparison)
    # Return a medium-severity signal for each point beyond 2 sigma that is not also beyond 3 sigma.
    return [make_signal(i, "1_2s_warning", "UPPER" if sd == "high" else "LOWER", "medium", [i])
            # Loop over both lists together, keeping only points beyond 2 sigma but not 3 sigma.
            for i, (sd, rj) in enumerate(zip(two, three)) if sd and not rj]


# ----------------------------------------------------------------------------------------------------------------------------------
# Run rules (Western Electric, Nelson, AIAG, Westgard). All comparisons against zone lines and the centre line are strict: a point exactly on a
# line is not counted. z is rounded to 9 decimals only by the callers that compare against limits (beyond_limit); zone arrays carry the
# per-point boundaries, so asymmetric or per-point limits work.

# Define a helper that reads one rule option, or returns a default.
def _p(params, key, default):
    # Return the default if there are no options or the option is missing, otherwise the option's value.
    return default if not params or params.get(key) is None else params[key]


# Define a helper that finds the points above a zone line.
def _above(ctx: RuleContext, j: int) -> np.ndarray:
    # Explain that zone 0 means the centre line.
    """x strictly above zone boundary j (j = 0: the centre line)."""
    # Return true for every point strictly above the chosen line.
    return ctx.x > (ctx.cl if j == 0 else ctx.zone_upper[j - 1])


# Define a helper that finds the points below a zone line.
def _below(ctx: RuleContext, j: int) -> np.ndarray:
    # Return true for every point strictly below the chosen line.
    return ctx.x < (ctx.cl if j == 0 else ctx.zone_lower[j - 1])


# Define a helper for the "k of the last m points beyond a zone line" rules.
def _k_of_m(ctx: RuleContext, code: str, k: int, m: int, j: int, severity: str) -> list[Signal]:
    # Explain that the current point must be one of the k points.
    """At least k of the last m points beyond zone line j on the same side, the current point being one of them."""
    # Start with an empty list of signals.
    out: list[Signal] = []
    # Count the points.
    n = len(ctx.x)
    # Check whether there are fewer points than the rule needs.
    if n < k:                                               # fewer points than the rule counts: not evaluable (see not_evaluable); eval NEL-20
        # If so, return no signals.
        return out
    # Loop over both sides, with the flags of points beyond the zone line on that side.
    for side, flags in (("UPPER", _above(ctx, j)), ("LOWER", _below(ctx, j))):
        # Loop over every point.
        for i in range(n):                                  # a window at the start of the segment holds the points available so far
            # Check whether this point is not beyond the line.
            if not flags[i]:
                # If so, skip it.
                continue
            # Find the start of the window of the last m points.
            lo = max(0, i - m + 1)
            # Find the positions of the flagged points in that window.
            w = np.flatnonzero(flags[lo:i + 1]) + lo
            # Check whether at least k points are flagged.
            if len(w) >= k:
                # If so, add a signal for the current point with all the flagged points as its pattern.
                out.append(make_signal(i, code, side, severity, w.tolist()))
    # Return the signals.
    return out


# Set the share of points on the centre line above which the measurement resolution counts as too coarse.
ON_CENTRE_COARSE_SHARE = 0.10   # more than this share of the points exactly on the centre line points to coarse measurement resolution


# Define a function that measures how many points lie exactly on the centre line.
def on_centre_share(points, cl: float) -> dict:
    # Explain why such points matter: they belong to neither side and end a run.
    """Share of the plotted points exactly on the centre line. Such a point belongs to neither side, so it ends a one-sided run; a large share
    (above ON_CENTRE_COARSE_SHARE) means the measurement resolution is too coarse for run rules."""
    # Turn the points into an array of decimal numbers.
    x = np.asarray(points, dtype="float64")
    # Count the points exactly on the centre line.
    n_on = int(np.sum(x == cl))
    # Work out their share of all points, or 0 if there are no points.
    share = n_on / len(x) if len(x) else 0.0
    # Return the counts, the share and whether the share is high enough to call the resolution coarse.
    return {"n_points": int(len(x)), "n_on_centre": n_on, "share": share, "coarse_resolution": bool(share > ON_CENTRE_COARSE_SHARE)}


# Define a helper for the "run of points on one side of the centre line" rules.
def _run_one_side(ctx: RuleContext, code: str, length: int, severity: str) -> list[Signal]:
    # Start with an empty list of signals.
    out: list[Signal] = []
    # Loop over both sides, with the flags of points on that side of the centre line.
    for side, flags in (("UPPER", _above(ctx, 0)), ("LOWER", _below(ctx, 0))):
        # Start the run length at zero.
        run = 0
        # Loop over every point and its flag.
        for i, f in enumerate(flags):
            # Add one to the run if this point is on the side, otherwise reset it to zero.
            run = run + 1 if f else 0
            # Check whether the run has reached the required length.
            if run >= length:
                # If so, add a signal for this point with the whole run as its pattern.
                out.append(make_signal(i, code, side, severity, range(i - length + 1, i + 1)))
    # Return the signals.
    return out


# Define a helper for the "points steadily rising or falling" rules.
def _trend(ctx: RuleContext, code: str, length: int, severity: str, allow_equal: bool = False) -> list[Signal]:
    # Take the plotted values and start an empty list of signals.
    x, out = ctx.x, []
    # Work out the step from each point to the next.
    d = np.diff(x)
    # Loop over both directions, marking which steps rise or fall (equal steps count too if allowed).
    for side, ok in (("UPPER", d >= 0 if allow_equal else d > 0), ("LOWER", d <= 0 if allow_equal else d < 0)):
        # Start counting consecutive steps in the same direction.
        run = 0                                                 # consecutive qualifying steps
        # Loop over every point from the second one.
        for i in range(1, len(x)):
            # Add one to the count if the step goes the right way, otherwise reset it to zero.
            run = run + 1 if ok[i - 1] else 0
            # Check whether enough steps in a row have been counted.
            if run >= length - 1:
                # If so, take the values of the whole stretch.
                w = x[i - length + 1:i + 1]
                # Check whether equal steps are allowed and the whole stretch is flat.
                if allow_equal and np.all(w == w[0]):
                    # If so, skip it, because a flat stretch is not a trend.
                    continue                                    # a flat stretch is not a trend
                # Add a signal for this point with the whole stretch as its pattern.
                out.append(make_signal(i, code, side, severity, range(i - length + 1, i + 1)))
    # Return the signals.
    return out


# Name the closing outcome used when limits are re-set after a confirmed improvement.
REBASELINE_OUTCOME = "rebaseline_after_confirmed_improvement"
# List the usual outcomes offered when a signal is closed.
SIGNAL_OUTCOMES = ("cause_found_and_corrected", "no_cause_found", "false_alarm")


# Define a function that lists the outcomes offered when a signal of a given rule is closed.
def signal_outcomes(rule_code: str) -> tuple[str, ...]:
    # Explain that the stratification rule also offers the re-baseline outcome.
    """Outcomes offered when a signal is closed. A stratification signal (15 points within 1 sigma) can mean the variation really fell, so it also
    offers the re-baseline outcome (new limits after a confirmed improvement)."""
    # Return the usual outcomes, plus the re-baseline outcome for the 15-point stratification rule.
    return SIGNAL_OUTCOMES + ((REBASELINE_OUTCOME,) if rule_code == "R8_STRATIFICATION_15" else ())


# Define a function that counts trends that a tie (two equal values) prevented.
def trend_near_misses_by_ties(points, length: int = 6) -> dict:
    # Explain what a near miss is.
    """How many trend signals a tie prevented: points where a window of `length` non-strictly rising (or falling) values, with at least one tie
    and not all equal, exists but the strict trend rule (every step moves) does not fire. Reported next to the trend rule."""
    # Turn the points into an array of decimal numbers.
    x = np.asarray(points, dtype="float64")
    # Build the context from the points' own mean and spread, or none if there are no points.
    ctx = build_context(x, float(np.mean(x)), float(np.std(x) or 1.0)) if len(x) else None
    # Check whether there is no context.
    if ctx is None:
        # If so, return zero near misses.
        return {"length": length, "n_broken_by_ties": 0, "point_indices": []}
    # Find the points that give a signal under the strict trend rule.
    strict = {s["point_index"] for s in _trend(ctx, "T", length, "medium")}
    # Find the points that give a signal when equal steps are allowed.
    loose = {s["point_index"] for s in _trend(ctx, "T", length, "medium", allow_equal=True)}
    # Keep the points that only the loose rule finds, in order.
    idx = sorted(loose - strict)
    # Return the length, how many near misses there were, and where they are.
    return {"length": length, "n_broken_by_ties": len(idx), "point_indices": idx}


# Define a helper that finds points beyond their own limits, using rounding to avoid tiny number errors.
def _beyond_rounded(ctx: RuleContext, code: str, severity: str = "high") -> list[Signal]:
    # Explain the 9-decimal rounding and the strict or inclusive comparison.
    """A point beyond its own (per-point) limits: the distance to the limit is rounded to 9 decimals before comparing, so 3.0000000000000004 sigma is
    on the limit, not beyond it. Strict unless ctx.comparison is 'inclusive'."""
    # Work out how far each point is above its upper limit, rounded to 9 decimals.
    hi = np.round(ctx.x - ctx.ucl, 9)
    # Work out how far each point is below its lower limit, rounded to 9 decimals.
    lo = np.round(ctx.lcl - ctx.x, 9)
    # Note whether the comparison is inclusive.
    inc = ctx.comparison == "inclusive"
    # Start an empty list of signals.
    out = []
    # Loop over every point.
    for i in range(len(ctx.x)):
        # Check whether the point is beyond the upper limit (on the limit counts only if inclusive).
        if (hi[i] >= 0) if inc else (hi[i] > 0):
            # If so, add an UPPER signal.
            out.append(make_signal(i, code, "UPPER", severity, [i]))
        # Otherwise, check whether it is beyond the lower limit.
        elif (lo[i] >= 0) if inc else (lo[i] > 0):
            # If so, add a LOWER signal.
            out.append(make_signal(i, code, "LOWER", severity, [i]))
    # Return the signals.
    return out


# Register the next function as rule R1_BEYOND_3S.
@register("R1_BEYOND_3S")
# Define Western Electric rule 1: one point beyond the 3-sigma limits.
def _r1(ctx, params=None):
    # Explain that a limit at its floor is passed on by the caller, so readings cannot fall below it.
    """WE1 / Nelson N1: one point beyond the 3-sigma limits themselves (per-point UCL / LCL), strict unless LIMIT_COMPARISON = inclusive.
    A clamped LCL (a limit at its floor) is passed as such by the caller, so a reading cannot fall below it."""
    # Return the signals from the shared beyond-the-limits helper.
    return _beyond_rounded(ctx, "R1_BEYOND_3S")


# Register the next function as rule R2_2OF3_2S.
@register("R2_2OF3_2S")
# Define Western Electric rule 2: 2 of 3 points beyond 2 sigma.
def _r2(ctx, params=None):
    # Explain that the points must be on the same side and include the current point.
    """WE2 / Nelson N5: 2 of 3 consecutive points beyond 2 sigma on the same side; the current point is one of them."""
    # Return the signals from the shared k-of-m helper, for 2 of 3 points beyond the 2-sigma line.
    return _k_of_m(ctx, "R2_2OF3_2S", 2, 3, 2, "medium")


# Register the next function as rule R3_4OF5_1S.
@register("R3_4OF5_1S")
# Define Western Electric rule 3: 4 of 5 points beyond 1 sigma.
def _r3(ctx, params=None):
    # Explain that the points must be on the same side and include the current point.
    """WE3 / Nelson N6: 4 of 5 consecutive points beyond 1 sigma on the same side; the current point is one of them."""
    # Return the signals from the shared k-of-m helper, for 4 of 5 points beyond the 1-sigma line.
    return _k_of_m(ctx, "R3_4OF5_1S", 4, 5, 1, "medium")


# Register the next function as rule R4_RUN_8.
@register("R4_RUN_8")
# Define Western Electric rule 4: 8 points in a row on one side.
def _r4(ctx, params=None):
    # Explain that the run length can be changed with an option.
    """WE4: 8 consecutive points strictly on one side of the frozen centre line (params.length overrides 8)."""
    # Return the signals from the shared run helper, using the length option or 8.
    return _run_one_side(ctx, "R4_RUN_8", int(_p(params, "length", 8)), "medium")


# Register the next function as rule R5_RUN_9.
@register("R5_RUN_9")
# Define Nelson rule 2: 9 points in a row on one side.
def _r5(ctx, params=None):
    # Explain what the rule checks.
    """Nelson N2: 9 consecutive points strictly on one side of the centre line."""
    # Return the signals from the shared run helper, using the length option or 9.
    return _run_one_side(ctx, "R5_RUN_9", int(_p(params, "length", 9)), "medium")


# Register the next function as rule AIAG_RUN_7.
@register("AIAG_RUN_7")
# Define the AIAG rule: 7 points in a row on one side.
def _aiag_run(ctx, params=None):
    # Explain what the rule checks.
    """AIAG: 7 consecutive points strictly on one side of the centre line."""
    # Return the signals from the shared run helper, using the length option or 7.
    return _run_one_side(ctx, "AIAG_RUN_7", int(_p(params, "length", 7)), "medium")


# Register the next function as rule R6_TREND_6.
@register("R6_TREND_6")
# Define Nelson rule 3: 6 points steadily rising or falling.
def _r6(ctx, params=None):
    # Explain that a tie breaks the trend and the centre line is not used.
    """Nelson N3: 6 consecutive points steadily rising or falling (a tie breaks the trend); centre line and sigma are not used."""
    # Return the signals from the shared trend helper, using the length option or 6.
    return _trend(ctx, "R6_TREND_6", int(_p(params, "length", 6)), "medium")


# Register the next function as rule AIAG_TREND_7.
@register("AIAG_TREND_7")
# Define the AIAG rule: 7 points steadily rising or falling.
def _aiag_trend(ctx, params=None):
    # Explain the option that lets equal values continue a trend.
    """AIAG: 7 consecutive points steadily rising or falling; params.allow_equal (default false) lets equal consecutive values continue a trend."""
    # Return the signals from the shared trend helper, using the length option or 7 and the allow-equal option.
    return _trend(ctx, "AIAG_TREND_7", int(_p(params, "length", 7)), "medium", bool(_p(params, "allow_equal", False)))


# Register the next function as rule R7_ALTERNATING_14.
@register("R7_ALTERNATING_14")
# Define Nelson rule 4: 14 points alternating up and down.
def _r7(ctx, params=None):
    # Explain what the rule checks.
    """Nelson N4: 14 consecutive points alternating up and down (13 non-zero differences, each opposite in sign to the one before)."""
    # Read the required length from the options, or use 14.
    L = int(_p(params, "length", 14))
    # Work out whether each step goes up (+1), down (-1) or stays equal (0).
    sg = np.sign(np.diff(ctx.x))
    # Start an empty list of signals and a run count of alternating steps.
    out, run = [], 0                                            # run = alternating differences ending at i
    # Loop over every point from the second one.
    for i in range(1, len(ctx.x)):
        # Check whether this step is flat.
        if sg[i - 1] == 0:
            # If so, reset the run.
            run = 0
        # Otherwise, check whether this step goes the opposite way from the one before.
        elif i >= 2 and sg[i - 2] != 0 and sg[i - 1] == -sg[i - 2]:
            # If so, add one to the run.
            run += 1
        # Otherwise.
        else:
            # Start a new run of one step.
            run = 1
        # Check whether the run is long enough.
        if run >= L - 1:
            # If so, add a low-severity signal for this point with the whole stretch as its pattern.
            out.append(make_signal(i, "R7_ALTERNATING_14", None, "low", range(i - L + 1, i + 1)))
    # Return the signals.
    return out


# Register the next function as rule R8_STRATIFICATION_15.
@register("R8_STRATIFICATION_15")
# Define Nelson rule 7: 15 points in a row within 1 sigma of the centre line.
def _r8(ctx, params=None):
    # Explain that a point exactly on the 1-sigma line counts as within.
    """Nelson N7: 15 consecutive points within 1 sigma of the centre line; a point exactly on 1 sigma counts as within (eval NEL-29).
    The distance to the line is rounded to 9 decimals, as for the 3-sigma limits."""
    # Read the required length from the options, or use 15.
    L = int(_p(params, "length", 15))
    # Check whether the distances above and below the centre are not equal.
    if not np.allclose(ctx.ucl - ctx.cl, ctx.cl - ctx.lcl, rtol=1e-9, atol=1e-12):
        # If so, return no signals, because "within 1 sigma" has no single meaning then.
        return []                                               # the rule needs symmetric zones: with unequal half-widths "within 1 sigma" has no single meaning
    # Mark each point that lies within the 1-sigma zones, after rounding away tiny errors.
    inside = (np.round(ctx.x - ctx.zone_upper[0], 9) <= 0) & (np.round(ctx.zone_lower[0] - ctx.x, 9) <= 0)
    # Start an empty list of signals and a run count of zero.
    out, run = [], 0
    # Loop over every point and its flag.
    for i, f in enumerate(inside):
        # Add one to the run if the point is within 1 sigma, otherwise reset it.
        run = run + 1 if f else 0
        # Check whether the run is long enough.
        if run >= L:
            # If so, add a low-severity signal for this point with the whole run as its pattern.
            out.append(make_signal(i, "R8_STRATIFICATION_15", None, "low", range(i - L + 1, i + 1)))
    # Return the signals.
    return out


# Register the next function as rule R9_MIXTURE_8.
@register("R9_MIXTURE_8")
# Define Nelson rule 8: 8 points in a row, none within 1 sigma of the centre line.
def _r9(ctx, params=None):
    # Explain that, by default, there must be points on both sides.
    """Nelson N8: 8 consecutive points all more than 1 sigma from the centre line; with require_both_sides (default true) at least one above
    and one below."""
    # Read the required length from the options, or use 8.
    L = int(_p(params, "length", 8))
    # Read whether points on both sides are required, or use true.
    both = bool(_p(params, "require_both_sides", True))
    # Find the points beyond 1 sigma above and beyond 1 sigma below.
    up, lo = _above(ctx, 1), _below(ctx, 1)
    # Mark the points beyond 1 sigma on either side.
    beyond = up | lo
    # Start an empty list of signals and a run count of zero.
    out, run = [], 0
    # Loop over every point and its flag.
    for i, f in enumerate(beyond):
        # Add one to the run if the point is beyond 1 sigma, otherwise reset it.
        run = run + 1 if f else 0
        # Check whether the run is long enough.
        if run >= L:
            # If so, take the positions of the run.
            w = range(i - L + 1, i + 1)
            # Check whether both sides are required but the run has points on only one side.
            if both and not (up[list(w)].any() and lo[list(w)].any()):
                # If so, skip it.
                continue
            # Add a low-severity signal for this point with the whole run as its pattern.
            out.append(make_signal(i, "R9_MIXTURE_8", None, "low", w))
    # Return the signals.
    return out


# --- Westgard (Levey-Jennings charts only) ---

# Define a helper that picks the severity of a Westgard rule from the rule-set option.
def _wg_sev(params) -> str:
    # Return "medium" when the policy is "warning", otherwise "high".
    return "medium" if _p(params, "policy", "reject") == "warning" else "high"


# Define a function that returns the wording of a Westgard rule.
def rule_wording(params=None) -> str:
    # Explain that the wording follows the rule-set setting, "reject" by default.
    """'reject' or 'warning': the wording of a Westgard rule follows the rule set configuration (params.policy, default reject)."""
    # Return "warning" or "reject", following the policy option.
    return "warning" if _p(params, "policy", "reject") == "warning" else "reject"


# Register the next function as rule WG_1_3S.
@register("WG_1_3S")
# Define the Westgard rule 1-3s.
def _wg13(ctx, params=None):
    # Explain that it flags one result beyond 3 sigma.
    """Westgard 1-3s: one result beyond mean +/- 3 s (strict)."""
    # Return the signals from the shared beyond-the-limits helper, with severity from the policy.
    return _beyond_rounded(ctx, "WG_1_3S", _wg_sev(params))


# Register the next function as rule WG_2_2S.
@register("WG_2_2S")
# Define the Westgard rule 2-2s.
def _wg22(ctx, params=None):
    # Explain that it flags two results in a row beyond the same 2-sigma line.
    """Westgard 2-2s: two consecutive results both beyond the same 2 s line (strict)."""
    # Return the signals from the shared k-of-m helper, for 2 of 2 points beyond the 2-sigma line.
    return _k_of_m(ctx, "WG_2_2S", 2, 2, 2, "high")


# Register the next function as rule WG_R_4S.
@register("WG_R_4S")
# Define the Westgard rule R-4s.
def _wgr4(ctx, params=None):
    # Explain that it flags one result above +2 sigma and another below -2 sigma within one run.
    """Westgard R-4s: one result above +2 s and another below -2 s (either order) within one run. params.run_ids (one id per point) defines the
    runs; without it, or with params.across_runs true, two consecutive results on opposite sides count (the across-run form)."""
    # Find the points beyond 2 sigma above and beyond 2 sigma below.
    up, lo = _above(ctx, 2), _below(ctx, 2)
    # Read the list of run ids from the options, if any.
    ids = _p(params, "run_ids", None)
    # Read whether the "across runs" form was asked for, or use false.
    across = bool(_p(params, "across_runs", False))
    # Check whether there are no run ids and the across-runs form was not chosen.
    if ids is None and not across:
        # If so, stop with an error telling the user what to give.
        raise BadArgument("R-4s is judged within one run: give run_ids (one run id per point), or across_runs = true for the across-run form")
    # Check whether run ids were given but do not match the points, or any is missing.
    if ids is not None and (len(ids) != len(ctx.x) or any(i is None for i in ids)):
        # If so, stop with an error.
        raise BadArgument("run_ids needs one run id for every point (a missing run id is refused)")
    # Start an empty list of signals.
    out = []
    # Loop over every point from the second one.
    for i in range(1, len(ctx.x)):
        # Choose which earlier points to compare: the one before (across runs) or all earlier points in the same run.
        pairs = [i - 1] if across else [j for j in range(i) if ids[j] == ids[i]]
        # Loop over the earlier points chosen.
        for j in pairs:
            # Check whether one point is above +2 sigma and the other below -2 sigma, in either order.
            if (up[i] and lo[j]) or (lo[i] and up[j]):
                # If so, add a high-severity signal for this point and the earlier one.
                out.append(make_signal(i, "WG_R_4S", None, "high", [j, i]))
                # Stop looking at more earlier points for this point.
                break
    # Return the signals.
    return out


# Register the next function as rule WG_4_1S.
@register("WG_4_1S")
# Define the Westgard rule 4-1s.
def _wg41(ctx, params=None):
    # Explain that it flags four results in a row beyond the same 1-sigma line.
    """Westgard 4-1s: four consecutive results beyond the same 1 s line (policy reject or warning is recorded as the severity)."""
    # Return the signals from the shared k-of-m helper, for 4 of 4 points beyond the 1-sigma line.
    return _k_of_m(ctx, "WG_4_1S", 4, 4, 1, _wg_sev(params))


# Register the next function as rule WG_10_X.
@register("WG_10_X")
# Define the Westgard rule 10-x.
def _wg10x(ctx, params=None):
    # Explain that it flags ten results in a row on one side of the mean.
    """Westgard 10-x: ten consecutive results strictly on one side of the mean."""
    # Return the signals from the shared run helper, using the length option or 10.
    return _run_one_side(ctx, "WG_10_X", int(_p(params, "length", 10)), "medium")


# --- chart-level and time-weighted signals ---

# Define a function that runs the runs-about-the-median test.
def runs_about_the_median_runs_test(values, min_n: int = 20) -> dict:
    # Explain what the test does.
    """Wald-Wolfowitz runs about the median (readings on the median dropped): runs, E[R], Var, z, exact / normal p (see distribution_checks.runs_test).
    Fewer than `min_n` readings: statistics shown, verdict None. Not attributed to a single point."""
    # Import the runs test, here inside the function.
    from app.spc.distribution_checks import runs_test
    # Run the test on the values.
    r = runs_test(values)
    # Add a verdict: none if there are too few readings or the test is not valid, otherwise "reject" or "ok".
    r["verdict"] = None if len(values) < min_n or not r["valid"] else ("reject" if r["reject"] else "ok")
    # Return the test result.
    return r


# Register the next function as rule RUNS_MEDIAN.
@register("RUNS_MEDIAN")
# Define the rule that checks run charts for randomness.
def _runs_median(ctx, params=None):
    # Explain that it gives one signal on the last point when the test rejects.
    """Chart-level randomness check for run charts: one signal on the last point (side None, severity low) when the runs test rejects (needs 20+
    readings; undefined when all points are on one side of the median)."""
    # Count the points.
    n = len(ctx.x)
    # Check whether there are fewer points than the minimum needed.
    if n < int(_p(params, "min_n", 20)):
        # If so, return no signals.
        return []
    # Run the runs-about-the-median test on the points.
    r = runs_about_the_median_runs_test(ctx.x.tolist(), int(_p(params, "min_n", 20)))
    # Return one low-severity signal on the last point if the test rejected, otherwise none.
    return [make_signal(n - 1, "RUNS_MEDIAN", None, "low", range(n))] if r["verdict"] == "reject" else []


# Define a function that calculates a tabular CUSUM (a running total of small shifts from the target).
def cusum_signal_cusum_chart(x, mu0: float, sigma: float, k: float, h: float, restarts=()) -> dict:
    # Explain the two sums, the allowance K, the limit H and when a signal happens.
    """Tabular CUSUM: C+ = max(0, x - (mu0 + K) + C+_prev), C- = max(0, (mu0 - K) - x + C-_prev), K = k sigma, H = h sigma; signal when C > H (strict).
    N+ / N- count the points since the sum left zero; shift estimate mu0 +/- (K + C/N). `restarts` are indices at which both sums reset to 0.
    sigma <= 0 -> ValueError. After a signal the sums keep accumulating."""
    # Check whether sigma or h is not above 0, or k is negative.
    if not (sigma > 0 and k >= 0 and h > 0):
        # If so, stop with an error.
        raise ValueError("sigma and h must be above 0 and k >= 0")
    # Work out the allowance K and the limit H in the units of the data.
    K, H = k * sigma, h * sigma
    # Start both running sums at zero.
    cp = cm = 0.0
    # Start both point counters at zero.
    npl = nmi = 0
    # Turn the restart positions into a set of whole numbers.
    rs = {int(r) for r in restarts}
    # Create empty lists for the results of every point.
    cps, cms, nps, nms, sigs, est = [], [], [], [], [], []
    # Loop over every point with its position.
    for i, v in enumerate(np.asarray(x, dtype="float64")):
        # Check whether this position is a restart.
        if i in rs:
            # If so, reset both sums to zero.
            cp = cm = 0.0
            # Reset both counters to zero.
            npl = nmi = 0
        # Update the upper sum: add the distance above the target plus allowance, never below zero.
        cp = max(0.0, v - (mu0 + K) + cp)
        # Update the lower sum: add the distance below the target minus allowance, never below zero.
        cm = max(0.0, (mu0 - K) - v + cm)
        # Count the points since the upper sum left zero.
        npl = npl + 1 if cp > 0 else 0
        # Count the points since the lower sum left zero.
        nmi = nmi + 1 if cm > 0 else 0
        # Save both sums and both counts for this point.
        cps.append(cp); cms.append(cm); nps.append(npl); nms.append(nmi)
        # Decide the signal side: UPPER if the upper sum is above H, LOWER if the lower sum is, otherwise none.
        side = "UPPER" if cp > H else "LOWER" if cm > H else None
        # Save the signal side for this point.
        sigs.append(side)
        # Estimate the new process level when a signal happens, otherwise none.
        est.append(mu0 + K + cp / npl if side == "UPPER" else mu0 - K - cm / nmi if side == "LOWER" else None)
    # Return all the saved lists together with K and H.
    return {"c_plus": cps, "c_minus": cms, "n_plus": nps, "n_minus": nms, "signal": sigs, "shift_estimate": est, "K": K, "H": H}


# Register the next function as rule CUSUM_SIGNAL.
@register("CUSUM_SIGNAL")
# Define the rule that raises an alarm on a CUSUM chart.
def _cusum(ctx, params=None):
    # Explain that an alarm happens when a sum is strictly above H.
    """CUSUM chart alarm (params k, h; centre = mu0, sigma = ctx.sigma): C+ or C- strictly above H = h sigma."""
    # Run the CUSUM calculation with the options k and h (or the defaults) and any restarts.
    r = cusum_signal_cusum_chart(ctx.x, ctx.cl, ctx.sigma, float(_p(params, "k", 0.5)), float(_p(params, "h", 5.0)), _p(params, "restarts", ()))
    # Return a high-severity signal for every point that has an alarm side.
    return [make_signal(i, "CUSUM_SIGNAL", s, "high", [i]) for i, s in enumerate(r["signal"]) if s]


# Define a function that calculates an EWMA (a weighted average that remembers recent points more).
def ewma_signal_ewma_chart(x, mu0: float, sigma: float, lam: float, L: float, restarts=()) -> dict:
    # Explain the formula, the limits and what a restart does.
    """z_i = lam x_i + (1 - lam) z_{i-1}, z_0 = mu0; signal when z_i is strictly beyond mu0 +/- L sigma sqrt(lam/(2 - lam) [1 - (1 - lam)^(2i)]), i counted from the
    last restart (a restart resets z to mu0). sigma <= 0 or lam outside (0, 1] -> ValueError."""
    # Check whether sigma or L is not above 0, or lambda is outside 0 to 1.
    if not (sigma > 0 and 0 < lam <= 1 and L > 0):
        # If so, stop with an error.
        raise ValueError("sigma and L must be above 0 and lambda in (0, 1]")
    # Start the average at the target and the restart position at zero.
    z, i0 = mu0, 0
    # Turn the restart positions into a set of whole numbers.
    rs = {int(r) for r in restarts}
    # Create empty lists for the averages, limit widths and signals.
    zs, hw, sg = [], [], []
    # Loop over every point with its position.
    for i, v in enumerate(np.asarray(x, dtype="float64")):
        # Check whether this position is a restart.
        if i in rs:
            # If so, reset the average to the target and remember this position.
            z, i0 = mu0, i
        # Update the average: a mix of this point and the previous average.
        z = lam * v + (1 - lam) * z
        # Work out the half-width of the limits for this position.
        w = L * sigma * float(np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * (i - i0 + 1)))))
        # Save the average and the half-width.
        zs.append(z); hw.append(w)
        # Save the signal side: UPPER above the limit, LOWER below it, otherwise none.
        sg.append("UPPER" if z > mu0 + w else "LOWER" if z < mu0 - w else None)
    # Return the averages, half-widths and signals.
    return {"z": zs, "half_width": hw, "signal": sg}


# Register the next function as rule EWMA_SIGNAL.
@register("EWMA_SIGNAL")
# Define the rule that raises an alarm on an EWMA chart.
def _ewma(ctx, params=None):
    # Explain what options it reads.
    """EWMA chart alarm (params lambda, L; centre = mu0, sigma = ctx.sigma)."""
    # Run the EWMA calculation with the options lambda and L (or the defaults) and any restarts.
    r = ewma_signal_ewma_chart(ctx.x, ctx.cl, ctx.sigma, float(_p(params, "lambda", 0.2)), float(_p(params, "L", 3.0)), _p(params, "restarts", ()))
    # Return a high-severity signal for every point that has an alarm side.
    return [make_signal(i, "EWMA_SIGNAL", s, "high", [i]) for i, s in enumerate(r["signal"]) if s]


# Fill in the display names of all rules.
RULE_NAMES.update({
    # Add the names of the beyond-limit rules.
    "beyond_limit": "One point beyond the control limits", "R1_BEYOND_3S": "WE1 / N1: one point beyond 3 sigma",
    # Add the names of the 2-of-3 and 4-of-5 rules and the 8-in-a-row rule.
    "R2_2OF3_2S": "WE2 / N5: 2 of 3 beyond 2 sigma", "R3_4OF5_1S": "WE3 / N6: 4 of 5 beyond 1 sigma", "R4_RUN_8": "WE4: 8 in a row on one side",
    # Add the names of the 9-in-a-row, trend and alternating rules.
    "R5_RUN_9": "N2: 9 in a row on one side", "R6_TREND_6": "N3: 6 in a row rising or falling", "R7_ALTERNATING_14": "N4: 14 in a row alternating",
    # Add the names of the stratification and mixture rules.
    "R8_STRATIFICATION_15": "N7: 15 in a row within 1 sigma", "R9_MIXTURE_8": "N8: 8 in a row beyond 1 sigma, none within",
    # Add the names of the AIAG rules and the Westgard 1-3s rule.
    "AIAG_RUN_7": "AIAG: 7 in a row on one side", "AIAG_TREND_7": "AIAG: 7 in a row rising or falling", "WG_1_3S": "Westgard 1-3s",
    # Add the names of the Westgard 2-2s, R-4s, 4-1s and 10-x rules and the runs rule.
    "WG_2_2S": "Westgard 2-2s", "WG_R_4S": "Westgard R-4s", "WG_4_1S": "Westgard 4-1s", "WG_10_X": "Westgard 10-x", "RUNS_MEDIAN": "Runs about the median",
    # Add the names of the CUSUM, EWMA and Levey-Jennings rules, and close the table.
    "CUSUM_SIGNAL": "CUSUM signal", "EWMA_SIGNAL": "EWMA signal", "1_3s": "Westgard 1-3s (Levey-Jennings)", "1_2s_warning": "Westgard 1-2s warning"})

# Rule sets (ordered). 'beyond_limit' is the engine's one-point-beyond-limits rule (same condition as R1_BEYOND_3S).
# Fill in which rules belong to each named rule set.
RULE_SETS.update({
    # The Western Electric set.
    "WE": ("beyond_limit", "R2_2OF3_2S", "R3_4OF5_1S", "R4_RUN_8"),
    # The Nelson set.
    "NELSON": ("beyond_limit", "R5_RUN_9", "R6_TREND_6", "R7_ALTERNATING_14", "R2_2OF3_2S", "R3_4OF5_1S", "R8_STRATIFICATION_15", "R9_MIXTURE_8"),
    # The AIAG set.
    "AIAG": ("beyond_limit", "AIAG_RUN_7", "AIAG_TREND_7"),
    # The Westgard set.
    "WESTGARD": ("WG_1_3S", "WG_2_2S", "WG_R_4S", "WG_4_1S", "WG_10_X"),
})

# rule_code -> (family, probability that one window of in-control normal independent points shows the pattern), as given with each rule
# Create the table of rule information: the rule family and the false-alarm chance of one pattern in in-control data.
RULE_INFO: dict[str, tuple[str, float | None]] = {
    # Add the limit and zone rules.
    "beyond_limit": ("limit", 0.0026998), "R1_BEYOND_3S": ("limit", 0.0026998), "R2_2OF3_2S": ("zone", 0.003058), "R3_4OF5_1S": ("zone", 0.005532),
    # Add the run, trend and alternating rules.
    "R4_RUN_8": ("run", 0.0078125), "R5_RUN_9": ("run", 0.00390625), "R6_TREND_6": ("trend", 0.002778), "R7_ALTERNATING_14": ("alternating", 0.004574),
    # Add the stratification, mixture and AIAG rules.
    "R8_STRATIFICATION_15": ("zone", 0.003261), "R9_MIXTURE_8": ("zone", 0.0001028), "AIAG_RUN_7": ("run", 0.015625), "AIAG_TREND_7": ("trend", 0.000397),
    # Add the Westgard rules.
    "WG_1_3S": ("westgard", 0.0027), "WG_2_2S": ("westgard", 0.001035), "WG_R_4S": ("westgard", 0.001035), "WG_4_1S": ("westgard", 0.001267),
    # Add the Westgard 10-x rule, the runs rule, CUSUM and EWMA.
    "WG_10_X": ("westgard", 0.001953), "RUNS_MEDIAN": ("chart", None), "CUSUM_SIGNAL": ("cusum", None), "EWMA_SIGNAL": ("ewma", None),
    # Add the Levey-Jennings rules and close the table.
    "1_3s": ("westgard", 0.0027), "1_2s_warning": ("westgard", None)}

# --- which rules may be used on which charts ---
# List the Westgard rule codes.
WESTGARD_CODES = frozenset({"WG_1_3S", "WG_2_2S", "WG_R_4S", "WG_4_1S", "WG_10_X"})
# List the AIAG rule codes.
AIAG_RULE_CODES = frozenset({"AIAG_RUN_7", "AIAG_TREND_7"})
# Set the default AIAG manual edition name that is recorded with AIAG rules.
DEFAULT_AIAG_EDITION = "AIAG SPC Reference Manual, 2nd edition"


# Define a function that returns the AIAG edition a rule follows.
def rule_edition(rule_code: str, configured: str | None = None) -> str | None:
    # Explain that the edition comes from the app settings.
    """The AIAG edition a rule follows (recorded with the rule); `configured` is APP_CONFIG.AIAG_EDITION. None for rules of other families."""
    # Check whether this is not an AIAG rule.
    if rule_code not in AIAG_RULE_CODES:
        # If so, return None.
        return None
    # Return the configured edition, or the default one.
    return configured or DEFAULT_AIAG_EDITION


# Define a function that returns the average run length of one rule on its own.
def rule_arl(rule_code: str) -> float | None:
    # Explain that it is one divided by the chance of the pattern.
    """In-control ARL of one rule on its own: 1 / (probability of the pattern in one window of independent normal points). None for rules without one."""
    # Look up the chance of the pattern, or None if the rule has none.
    prob = RULE_INFO.get(rule_code, (None, None))[1]
    # Return None if there is no chance, otherwise one divided by it.
    return None if not prob else 1.0 / prob


# List the pattern rules, which cannot be used on cumulative or smoothed charts.
PATTERN_CODES = frozenset({"R2_2OF3_2S", "R3_4OF5_1S", "R4_RUN_8", "R5_RUN_9", "R6_TREND_6", "R7_ALTERNATING_14", "R8_STRATIFICATION_15", "R9_MIXTURE_8",
                           # Finish the list with the AIAG pattern rules.
                           "AIAG_RUN_7", "AIAG_TREND_7"})
# List the run-length variants, of which only one may be used on a chart.
RUN_LENGTH_VARIANTS = frozenset({"R4_RUN_8", "R5_RUN_9", "AIAG_RUN_7"})          # one run-length variant per chart
# List the trend variants, of which only one may be used on a chart.
TREND_VARIANTS = frozenset({"R6_TREND_6", "AIAG_TREND_7"})                        # one trend-length variant per chart


# Name the chart type of a run chart.
RUN_CHART_TYPE = "RUN_CHART"          # the chart type of a run chart: points about the median, no control limits


# Define an error for a rule that is not allowed on this chart.
class RuleNotAllowed(InvalidInput):
    # Set its error code.
    code = "RULE_NOT_ALLOWED_FOR_CHART_TYPE"


# Define an error for two clashing rule variants.
class RuleConflict(InvalidInput):
    # Explain that it gives status 409.
    """409: two run-length (or two trend) variants enabled on one chart."""
    # Set its HTTP status code to 409.
    status_code = 409
    # Set its error code.
    code = "RULE_CONFLICT"


# Define a function that checks the chosen rules fit the chart type.
def check_rules_for_chart(codes, chart_type: str | None) -> None:
    # Explain the cases that are refused.
    """400 RULE_NOT_ALLOWED_FOR_CHART_TYPE when a rule does not fit the chart (Westgard codes on a non-Levey-Jennings chart, pattern rules on
    CUSUM / EWMA / smoothed charts, CUSUM_SIGNAL / EWMA_SIGNAL off their own chart); 400 RULE_CONFLICT when two run-length or two trend variants are
    enabled together."""
    # Turn the rule codes into a list.
    codes = list(codes)
    # Check whether more than one run-length rule is chosen.
    if len([c for c in codes if c in RUN_LENGTH_VARIANTS]) > 1:
        # If so, stop with a conflict error.
        raise RuleConflict("only one run-length rule (R4_RUN_8, R5_RUN_9, AIAG_RUN_7) can be enabled on a chart")
    # Check whether more than one trend rule is chosen.
    if len([c for c in codes if c in TREND_VARIANTS]) > 1:
        # If so, stop with a conflict error.
        raise RuleConflict("only one trend rule (R6_TREND_6, AIAG_TREND_7) can be enabled on a chart")
    # Check whether no chart type was given.
    if chart_type is None:
        # If so, stop checking and return.
        return
    # Import the table of chart types, here inside the function.
    from app.spc.charts import CHART_TYPES
    # Look up this chart type.
    ct = CHART_TYPES.get(chart_type)
    # Decide whether it is a smoothed or cumulative chart (EWMA, CUSUM, moving average).
    smoothed = bool(ct and (ct.ewma or ct.cusum or ct.ewma_pred or ct.uses_span))
    # Loop over each chosen rule code.
    for c in codes:
        # Start with no problem found.
        bad = None
        # Check whether the chart is a modified-limits chart and the rule is not "beyond_limit".
        if ct is not None and ct.modified and c != "beyond_limit":
            # If so, stop with an error, because only the beyond-limit rule applies there.
            raise RuleNotApplicable(f"rule {c} is not applicable on a modified-limits chart: the limits are set by the specification, so only beyond_limit is used")
        # Check whether it is a Westgard rule on a chart that is not a Levey-Jennings chart.
        if c in WESTGARD_CODES and chart_type != LEVEY_JENNINGS_CHART_TYPE:
            # If so, note that Westgard rules apply only to Levey-Jennings charts.
            bad = "applies only to Levey-Jennings charts"
        # Otherwise, check whether it is a pattern rule on a smoothed chart.
        elif c in PATTERN_CODES and smoothed:
            # If so, stop with an error, because pattern rules do not suit smoothed values.
            raise RuleNotApplicable(f"rule {c} is not valid on cumulative or smoothed statistics (EWMA, CUSUM, moving average)")
        # Otherwise, check whether it is the runs rule on a chart that is not a run chart.
        elif c == "RUNS_MEDIAN" and chart_type != RUN_CHART_TYPE:
            # If so, note that this rule applies only to run charts.
            bad = "applies only to run charts (charts without control limits)"
        # Otherwise, check whether it is the CUSUM rule on a chart that is not a CUSUM chart.
        elif c == "CUSUM_SIGNAL" and not (ct and ct.cusum):
            # If so, note that this rule applies only to CUSUM charts.
            bad = "applies only to CUSUM charts"
        # Otherwise, check whether it is the EWMA rule on a chart that is not an EWMA chart.
        elif c == "EWMA_SIGNAL" and not (ct and ct.ewma):
            # If so, note that this rule applies only to EWMA charts.
            bad = "applies only to EWMA charts"
        # Check whether a problem was noted.
        if bad:
            # If so, stop with an error naming the rule and the problem.
            raise RuleNotAllowed(f"rule {c} {bad}")


# Set the number of points each rule needs before it can be checked.
MIN_POINTS = {"beyond_limit": 1, "R1_BEYOND_3S": 1, "R2_2OF3_2S": 2, "R3_4OF5_1S": 4, "R4_RUN_8": 8, "R5_RUN_9": 9, "AIAG_RUN_7": 7, "R6_TREND_6": 6, "AIAG_TREND_7": 7,
              # Continue the table with the next rules.
              "R7_ALTERNATING_14": 14, "R8_STRATIFICATION_15": 15, "R9_MIXTURE_8": 8, "WG_1_3S": 1, "WG_2_2S": 2, "WG_R_4S": 2, "WG_4_1S": 4, "WG_10_X": 10,
              # Finish the table.
              "RUNS_MEDIAN": 20, "CUSUM_SIGNAL": 1, "EWMA_SIGNAL": 1, "1_3s": 1, "1_2s_warning": 1}
# List the rules whose length can be changed, with their standard lengths.
LENGTH_PARAM_RULES = {"R4_RUN_8": 8, "R5_RUN_9": 9, "AIAG_RUN_7": 7, "WG_10_X": 10}
# Set the allowed range for a run length, 5 to 15.
RUN_LENGTH_RANGE = (5, 15)
# List the options that must be true or false.
BOOL_PARAMS = ("require_both_sides", "allow_equal", "across_runs")
# every option some rule reads; anything else is a typing mistake that would otherwise be ignored without a word (eval NEL-45)
# List every option that some rule reads; anything else is treated as a typing mistake.
KNOWN_PARAMS = frozenset(BOOL_PARAMS) | {"length", "policy", "run_ids", "min_n", "k", "h", "restarts", "lambda", "L"}
# Create the table of hints shown with some rules.
RULE_HINTS = {
    # Add the hint for the alternating rule.
    "R7_ALTERNATING_14": "alternation is a known sign of over-stratified data (two streams mixed, or alternating by design): check the subgrouping",
    # Add the hint for the stratification rule.
    "R8_STRATIFICATION_15": "too-wide limits (an inflated sigma estimate) make this rule fire: check the sigma estimate and the subgrouping",
}


# Define a function that returns how many points a rule needs.
def min_points(code: str, params: Mapping[str, Any] | None = None) -> int:
    # Explain that a length option overrides the default window.
    """The number of points a rule needs before it can be evaluated (a length parameter overrides the default window)."""
    # Look up the default number of points for the rule.
    base = MIN_POINTS.get(code, 1)
    # Check whether this rule has a length option and it was given.
    if code in LENGTH_PARAM_RULES and params and params.get("length") is not None:
        # If so, return that length.
        return int(params["length"])
    # Check whether this is a trend, alternating, stratification or mixture rule with a length option.
    if code in ("R6_TREND_6", "AIAG_TREND_7", "R7_ALTERNATING_14", "R8_STRATIFICATION_15", "R9_MIXTURE_8") and params and params.get("length") is not None:
        # If so, return that length.
        return int(params["length"])
    # Otherwise, return the default.
    return base


# Define a function that lists the rules that cannot be checked because there are too few points.
def not_evaluable(codes_with_params, n_points: int) -> list[dict]:
    # Explain what each item in the list contains.
    """Rules that cannot be evaluated because the limit period holds fewer points than their window: [{rule_code, min_points, n_points, reason_code}]."""
    # Start an empty list.
    out = []
    # Loop over each rule code with its options.
    for c, p in codes_with_params:
        # Work out how many points this rule needs.
        need = min_points(c, p)
        # Check whether there are fewer points than that.
        if n_points < need:
            # If so, add an item saying the rule needs more points.
            out.append({"rule_code": c, "min_points": need, "n_points": int(n_points), "reason_code": "TOO_FEW_POINTS"})
    # Return the list.
    return out


# Define a function that checks the options of the chosen rules.
def check_rule_params(plan) -> None:
    # Explain the rules: run lengths 5 to 15, true/false flags and a valid policy.
    """Rule options are validated: run lengths are whole numbers from 5 to 15, flags are booleans, a Westgard policy is 'reject' or 'warning'."""
    # Loop over each rule with its options.
    for code, params in plan:
        # Check whether there are no options.
        if not params:
            # If so, move on to the next rule.
            continue
        # Check whether the options are not a dictionary-like object.
        if not isinstance(params, Mapping):
            # If so, stop with an error.
            raise BadArgument(f"rule {code}: params must be an object")
        # List the option names that no rule reads (shortened to 20 characters).
        unknown = sorted(str(k)[:20] for k in params if k not in KNOWN_PARAMS)
        # Check whether there are any unknown options.
        if unknown:
            # If so, stop with an error naming the first few.
            raise BadArgument(f"rule {code}: unknown option {', '.join(unknown[:5])}")
        # Loop over the options that must be true or false.
        for k in BOOL_PARAMS:
            # Check whether one was given with a different kind of value.
            if k in params and not isinstance(params[k], bool):
                # If so, stop with an error.
                raise BadArgument(f"rule {code}: {k} must be true or false (got {str(params[k])[:20]})")
        # Check whether the policy option is given but is not "reject" or "warning".
        if "policy" in params and params["policy"] not in ("reject", "warning"):
            # If so, stop with an error.
            raise BadArgument(f"rule {code}: policy must be reject or warning (got {str(params['policy'])[:20]})")
        # Check whether a length option was given.
        if "length" in params:
            # Read the length.
            v = params["length"]
            # Read the allowed range.
            lo, hi = RUN_LENGTH_RANGE
            # Check whether the length is not a whole number inside the range.
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                # Check whether this rule is one that has a length option.
                if code in LENGTH_PARAM_RULES or code in ("R6_TREND_6", "AIAG_TREND_7", "R7_ALTERNATING_14", "R8_STRATIFICATION_15", "R9_MIXTURE_8"):
                    # If so, stop with an error that gives the allowed range.
                    raise BadArgument(f"rule {code}: length must be a whole number from {lo} to {hi} (got {str(v)[:20]})")


# Define a helper that checks a signal returned by a rule is valid.
def _check_signal(s: Signal, n: int, code: str) -> None:
    # Read the positions that make up the pattern.
    idx = s["pattern_indices"]
    # Check that the rule code matches and the side and severity are allowed.
    ok = (s["rule_code"] == code and s["side"] in SIDES and s["severity"] in SEVERITIES
          # Check that the point is a valid position and the pattern is sorted, has no repeats and includes the point.
          and 0 <= s["point_index"] < n and idx == sorted(set(idx)) and s["point_index"] in idx
          # Check that every position in the pattern is valid.
          and all(0 <= i < n for i in idx))
    # Check whether the signal is not valid.
    if not ok:
        # If so, stop with an error describing the bad signal.
        raise ValueError(f"rule {code!r} returned an invalid signal: {s!r}")


# Define a helper that builds the list of rules to run for a rule set.
def _plan(rule_set: str, custom_rules: Sequence[Mapping[str, Any]] | None, chart_type: str | None
          # Finish the definition with its return type, a list of rule codes with options.
          ) -> list[tuple[str, Mapping[str, Any] | None]]:
    # Check whether the rule set is the custom one.
    if rule_set == CUSTOM:
        # Build the plan from the enabled custom rules with their options.
        plan = [(r["rule_code"], r.get("params")) for r in (custom_rules or []) if r.get("enabled", True)]
        # Check the options of those rules.
        check_rule_params(plan)
    # Otherwise, check whether it is one of the named rule sets.
    elif rule_set in RULE_SETS:
        # Check whether it is the Westgard set and the chart type is known.
        if (rule_set == "WESTGARD" and LEVEY_JENNINGS_CHART_TYPE is not None
                # Also check that the chart is not a Levey-Jennings chart.
                and chart_type != LEVEY_JENNINGS_CHART_TYPE):
            # If so, stop with an error, because Westgard applies only to Levey-Jennings charts.
            raise InvalidInput("rule set WESTGARD applies only to Levey-Jennings charts")
        # the named rule set has no run column to read: R-4s uses the across-run form (two neighbouring results on opposite sides)
        # Build the plan from the set's rules, giving R-4s the across-runs option.
        plan = [(code, {"across_runs": True} if code == "WG_R_4S" else None) for code in RULE_SETS[rule_set]]
    # Otherwise (the rule set is unknown).
    else:
        # Stop with an error that lists the known rule sets.
        raise InvalidInput(f"unknown rule_set {rule_set!r}; expected one of {RULE_SET_NAMES}")
    # Loop over every rule in the plan.
    for code, _ in plan:
        # Check whether the rule code is not registered.
        if code not in RULES:
            # If so, stop with an error.
            raise InvalidInput(f"unknown rule_code {code!r}")
    # Check whether this is a custom rule set.
    if rule_set == CUSTOM:
        # If so, check that every chosen rule fits the chart type.
        check_rules_for_chart([c for c, _ in plan], chart_type)
    # Otherwise, a named set quietly drops rules that do not fit the chart.
    else:                                                        # a named set quietly skips the rules that do not fit this chart type
        # Define a small helper that says whether a rule fits the chart.
        def fits(code):
            # Try the check.
            try:
                # Run the check for this one rule.
                check_rules_for_chart([code], chart_type)
                # If it passes, return true.
                return True
            # If the rule is not allowed or not applicable, handle the error.
            except (RuleNotAllowed, RuleNotApplicable):
                # Return false.
                return False
        # Keep only the rules that fit, except in the Westgard set where all stay.
        plan = [(c, p) for c, p in plan if fits(c)] if rule_set != "WESTGARD" else plan
    # Return the plan.
    return plan


# Define the main function that runs a rule set over one segment of a chart.
def evaluate(points, cl: float, sigma: float, rule_set: str, ucl=None, lcl=None, *,
             # Add the optional chart type.
             chart_type: str | None = None,
             # Add the optional custom rules.
             custom_rules: Sequence[Mapping[str, Any]] | None = None,
             # Add the comparison style, strict by default, and the return type.
             limit_comparison: str = "strict") -> list[Signal]:
    # Explain the inputs and that custom rules are used only for the CUSTOM set.
    """Run the rule set over one segment. ucl/lcl: scalar or one value per point, both or neither.
    custom_rules ({rule_code, enabled, params}, as in CTRL_CHART_RULE) is used only for 'CUSTOM'."""
    # Build the plan of rules to run.
    plan = _plan(rule_set, custom_rules, chart_type)
    # Build the context the rules need.
    ctx = build_context(points, cl, sigma, ucl, lcl, limit_comparison)
    # Count the points.
    n = len(ctx.x)
    # Start an empty list of signals.
    out: list[Signal] = []
    # Check whether there are any points.
    if n:
        # Loop over each rule in the plan with its options.
        for code, params in plan:
            # Run the rule and loop over the signals it returns.
            for s in RULES[code](ctx, params):
                # Check that the signal is valid.
                _check_signal(s, n, code)
                # Add the signal to the list.
                out.append(s)
    # Sort the signals by point, then rule code, then side.
    out.sort(key=lambda s: (s["point_index"], s["rule_code"], s["side"] or ""))
    # Return the signals.
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# The rules sheet names the rule functions; each is the registered rule under its own name (rule_code in the comment).
# Give the rule 1 function a second, sheet-style name.
rule_1_one_point_beyond_3_sigma = _r1                      # R1_BEYOND_3S
# Give the rule 2 function a second, sheet-style name.
rule_2_2_of_3_beyond_2_sigma = _r2                         # R2_2OF3_2S
# Give the rule 3 function a second, sheet-style name.
rule_3_4_of_5_beyond_1_sigma = _r3                         # R3_4OF5_1S
# Give the rule 4 function a second, sheet-style name.
rule_4_8_in_a_row_on_one_side = _r4                        # R4_RUN_8
# Give the rule 5 function a second, sheet-style name.
rule_5_9_in_a_row_on_one_side = _r5                        # R5_RUN_9
# Give the trend rule function a second, sheet-style name.
rule_6_6_in_a_row_rising_or_falling = _r6                  # R6_TREND_6
# Give the alternating rule function a second, sheet-style name.
rule_7_14_in_a_row_alternating = _r7                       # R7_ALTERNATING_14
# Give the stratification rule function a second, sheet-style name.
rule_8_15_in_a_row_within_1_sigma = _r8                    # R8_STRATIFICATION_15
# Give the mixture rule function a second, sheet-style name.
rule_9_8_in_a_row_beyond_1_sigma_none_within = _r9         # R9_MIXTURE_8
# Give the AIAG run rule function a second, sheet-style name.
rule_7_in_a_row_on_one_side = _aiag_run                    # AIAG_RUN_7
# Give the AIAG trend rule function a second, sheet-style name.
rule_7_in_a_row_rising_or_falling = _aiag_trend            # AIAG_TREND_7
# Give the Westgard 1-3s function a second, sheet-style name.
rule_1_3s = _wg13                                          # WG_1_3S
# Give the Westgard 2-2s function a second, sheet-style name.
rule_2_2s = _wg22                                          # WG_2_2S
# Give the Westgard R-4s function a second, sheet-style name.
rule_r_4s = _wgr4                                          # WG_R_4S
# Give the Westgard 4-1s function a second, sheet-style name.
rule_4_1s = _wg41                                          # WG_4_1S
# Give the Westgard 10-x function a second, sheet-style name.
rule_10_x = _wg10x                                         # WG_10_X
# Give the runs-about-the-median statistics function a second, sheet-style name.
runs_about_the_median = runs_about_the_median_runs_test    # RUNS_MEDIAN (statistics); the registered rule is _runs_median
# Give the CUSUM function a second, sheet-style name.
cusum_signal = _cusum                                      # CUSUM_SIGNAL
# Give the EWMA function a second, sheet-style name.
ewma_signal = _ewma                                        # EWMA_SIGNAL
