# Describe this file: basic descriptive statistics, with no database use, no clock and no web code.
"""Basic descriptive statistics. Pure, synchronous, float64, no I/O, no clock."""
# Import re, to match text patterns such as unit names.
import re
# Import time, to measure how long a calculation takes.
import time
# Import dataclass, to make simple result classes that only hold values.
from dataclasses import dataclass
# Import Decimal, for exact decimal arithmetic when float numbers are not exact enough.
from decimal import Decimal

# Import numpy for fast number-array work.
import numpy as np
# Import pandas for grouping readings by key.
import pandas as pd
# Import optimize and stats from scipy for root finding and statistical distributions.
from scipy import optimize, stats
# Import ndtr, the fast normal distribution function.
from scipy.special import ndtr

# Import the two error types this file raises for too little or bad data.
from app.errors import InsufficientData, InvalidInput
# Import the SPC constants such as c4 and d2.
from app.spc import constants
# Import the autocorrelation and normality helpers from the advisor module.
from app.spc.advisor import AUTOCORR_MIN_POINTS, lag1_autocorr, normality_p


# Define a function that works out the mean (average) of the readings.
def mean(values) -> float:
    # Describe the function, its formula and its error.
    """Arithmetic mean x_bar = (sum x_i) / n of the included, non-null readings. No weighting.
    Computed in float64 at full precision (display rounding is separate).
    n = 0 raises InsufficientData(0, 1)."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Check whether the data is not a flat list.
    if x.ndim != 1:
        # If so, stop with an error.
        raise ValueError("values must be 1-D")
    # Check whether any value is not a real number.
    if not np.all(np.isfinite(x)):
        # If so, stop with an error that asks to drop missing readings first.
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    # Check whether there are no values.
    if len(x) == 0:
        # If so, stop because at least one value is needed.
        raise InsufficientData(0, 1)
    # Return the sum divided by the count.
    return float(np.sum(x)) / len(x)


# Define a helper that turns readings into a clean array of decimal numbers.
def _numeric_1d(values) -> np.ndarray:
    # Describe the helper and its error.
    """float64 copy of the readings; a non-numeric entry raises InvalidInput (400) naming the first bad index."""
    # Check whether the input is not a numeric array.
    if not isinstance(values, np.ndarray) or values.dtype == object:
        # If so, loop over the entries with their position.
        for i, v in enumerate(values):
            # Check whether the entry is itself a list.
            if isinstance(v, (list, tuple, np.ndarray)):
                # If so, skip it, because the shape check reports it later.
                continue                                                            # shape errors are reported by the 1-D check
            # Check whether the entry is missing, text, a boolean or not a number.
            if v is None or isinstance(v, (bool, str, bytes)) or not isinstance(v, (int, float, np.integer, np.floating)):
                # If so, stop with an error that names the position of the bad entry.
                raise InvalidInput(f"value at index {i} is not a number", index=i)
    # Start a block to catch errors.
    try:
        # Return a copy of the values as decimal numbers, so the caller's data is never changed.
        return np.array(values, dtype="float64")                                    # a copy: the caller's data is never touched
    # If the conversion fails, handle the error.
    except (TypeError, ValueError):
        # Loop over the entries again to find the first bad one.
        for i, v in enumerate(values):
            # Check whether the entry is a boolean or not a number.
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                # If so, stop with an error that names its position.
                raise InvalidInput(f"value at index {i} is not a number", index=i)
        # If none was found, stop with a general error.
        raise InvalidInput("values are not numeric")


# Define a function that says whether the median is a made-up midpoint.
def median_is_interpolated(values) -> bool:
    # Describe what "interpolated" means here.
    """True when the median is the midpoint of two different middle readings (a value never measured)."""
    # Sort a copy of the values.
    s = np.sort(np.array(values, dtype="float64"))
    # Count the values.
    n = len(s)
    # Return true when the count is even and the two middle values differ.
    return n % 2 == 0 and n > 0 and bool(s[n // 2 - 1] != s[n // 2])


# Define a function that works out the median (the middle value).
def median(values) -> float:
    # Describe the formula for odd and even counts.
    """Median of the n readings: sort ascending; odd n -> x_((n+1)/2); even n -> (x_(n/2) + x_(n/2+1)) / 2.
    Equals the 50th percentile with linear interpolation (Hyndman-Fan type 7). float64, not rounded.
    n = 0 raises InsufficientData(0, 1). Non-numeric entries raise InvalidInput naming the first bad index."""
    # Turn the values into a clean array of numbers.
    x = _numeric_1d(values)
    # Check whether the data is not a flat list.
    if x.ndim != 1:
        # If so, stop with an error.
        raise ValueError("values must be 1-D")
    # Check whether any value is not a real number.
    if not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    # Count the values.
    n = len(x)
    # Check whether there are none.
    if n == 0:
        # If so, stop because at least one value is needed.
        raise InsufficientData(0, 1)
    # Sort the copy of the values.
    s = np.sort(x)                                                                  # sorts the copy, never the caller's array
    # Find the middle position.
    mid = n // 2                        # 0-based index of x_(n/2 + 1) for even n, x_((n+1)/2) for odd n
    # Take the middle value for an odd count, or the average of the two middle values for an even count.
    value = float(s[mid]) if n % 2 == 1 else (float(s[mid - 1]) + float(s[mid])) / 2.0
    # Return the median.
    return value


# Name the rule used when several values tie for the mode: take the smallest.
TIE_RULE = "smallest"


# Make the next class a simple frozen (unchangeable) data holder.
@dataclass(frozen=True)
# Define the result of the mode calculation.
class ModeResult:
    # Store the number of readings.
    n: int
    # Store every value that occurs most often.
    modes: list[float]          # every value with the maximum count, ascending; [] when every value occurs once
    # Store how many times the most common value occurs.
    mode_count: int             # 0 when there is no mode
    # Store the share of readings that are the mode.
    mode_share: float           # mode_count / n; 0.0 when there is no mode
    # Store the number of distinct values.
    n_distinct: int
    # Store whether there are several modes.
    is_multimodal: bool
    # Store the value to display, the smallest of the tied values.
    display_mode: float | None  # product convention: the smallest tied value (TIE_RULE); null when no mode
    # Store whether rounding to the resolution was used.
    resolution_applied: bool    # False when RESOLUTION was null / not positive: exact values were grouped
    # Store whether the list of tied values was cut short.
    ties_truncated: bool = False  # True when more than MODE_TIE_CAP values tie and `modes` was cut to the first MODE_TIE_CAP


# Define a helper that rounds readings to the nearest multiple of the resolution.
def _round_to_resolution(x: np.ndarray, resolution: float) -> np.ndarray:
    # Describe the rounding rule and why it avoids tiny float errors.
    """Round each reading to the nearest multiple of `resolution`, exact halves away from zero (half up).
    Steps are rounded to 9 decimals first so 0.15 / 0.1 (= 1.4999999999999998) counts as the half it is, and the
    result is cleaned to the resolution's decimals so 0.30000000000000004 groups with 0.3."""
    # Work out how many resolution steps each reading is, rounded to 9 decimals.
    steps = np.round(x / resolution, 9)
    # Round halves away from zero.
    rounded = np.sign(steps) * np.floor(np.abs(steps) + 0.5)
    # Count how many decimals the resolution has.
    decimals = max(0, -Decimal(repr(float(resolution))).as_tuple().exponent)
    # Turn the steps back into values, rounded to those decimals, and turn -0.0 into 0.0.
    return np.round(rounded * resolution, decimals) + 0.0      # + 0.0 turns -0.0 into 0.0


# Set the largest number of tied modes that will be returned.
MODE_TIE_CAP = 50


# Define a function that finds the most frequent value or values.
def mode(values, resolution: float | None = None) -> ModeResult:
    # Describe how readings are grouped and what the result contains.
    """Most frequent value(s). Readings are grouped after rounding to `resolution` (DIM_PARAMETER.RESOLUTION);
    a null or non-positive resolution means exact values are grouped. mode = every value with the maximum count,
    sorted ascending. If every value occurs once there is no mode (modes = [], not an error).
    More than MODE_TIE_CAP tied values are cut to the first MODE_TIE_CAP with ties_truncated = True.
    n = 0 raises InsufficientData(0, 1); non-numeric entries raise InvalidInput (400) naming the first bad index."""
    # Turn the values into a clean array of numbers.
    x = _numeric_1d(values)
    # Check whether the data is not a flat list.
    if x.ndim != 1:
        # If so, stop with an error.
        raise ValueError("values must be 1-D")
    # Check whether any value is not a real number.
    if not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    # Count the values.
    n = len(x)
    # Check whether there are none.
    if n == 0:
        # If so, stop because at least one value is needed.
        raise InsufficientData(0, 1)
    # Work out whether a usable resolution was given.
    applied = resolution is not None and bool(np.isfinite(resolution)) and resolution > 0
    # Round the readings to the resolution if it applies, otherwise use them as they are.
    grouped = _round_to_resolution(x, float(resolution)) if applied else x + 0.0
    # Find the distinct values and how often each occurs.
    distinct, counts = np.unique(grouped, return_counts=True)
    # Find the highest count.
    top = int(counts.max())
    # Check whether every value occurs only once.
    if top == 1:
        # If so, return a result with no mode.
        return ModeResult(n, [], 0, 0.0, len(distinct), False, None, applied)
    # Find the values that reach the highest count.
    tied = distinct[counts == top]
    # Keep at most the allowed number of tied values.
    modes = [float(v) for v in tied[:MODE_TIE_CAP]]
    # Return the full mode result.
    return ModeResult(n, modes, top, top / n, len(distinct), len(tied) > 1, modes[0], applied, len(tied) > MODE_TIE_CAP)


# Set the largest subgroup size for which the range is recommended.
RANGE_MAX_SUBGROUP = 10     # above this a subgroup range is flagged range_not_recommended (use S)
# Set the hint text used when the resolution is too coarse.
COARSE_RANGE_HINT = "resolution too coarse"
# Set the share of zero ranges above which that hint is given.
COARSE_RANGE_SHARE = 0.25   # hint when MORE than this share of the subgroup ranges is exactly 0


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the range result of one subgroup.
class RangeGroup:
    # Store the subgroup id.
    subgroup_id: int | None
    # Store the number of readings in the subgroup.
    n: int
    # Store the range, the largest minus the smallest value.
    range: float
    # Store the smallest value.
    min: float
    # Store the largest value.
    max: float


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the range results of all subgroups.
class RangeResult:
    # Store the list of subgroup results.
    groups: list[RangeGroup]
    # Store how many subgroups were skipped for having a single reading.
    n_skipped: int          # subgroups with a single reading: they have no range and are left out
    # Store the hint, if any.
    hint: str | None


# Define a helper that checks the values are finite numbers in a flat list.
def _finite_1d(values) -> np.ndarray:
    # Turn the values into decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Check whether the data is not a flat list.
    if x.ndim != 1:
        # If so, stop with an error.
        raise ValueError("values must be 1-D")
    # Check whether any value is not a real number.
    if not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    # Return the checked array.
    return x


# Define a helper that works out the range of one subgroup.
def _group(x: np.ndarray, subgroup_id: int | None) -> tuple[RangeGroup, bool]:
    # Describe what it returns.
    """(group, range_is_exactly_zero). min, max and range are not rounded."""
    # Find the smallest and largest values.
    lo, hi = float(x.min()), float(x.max())
    # Return the subgroup result and whether its range is exactly zero.
    return RangeGroup(subgroup_id, len(x), hi - lo, lo, hi), hi == lo


# Define a function that works out the range of one set of readings.
def range_stat(values) -> RangeGroup:
    # Describe the formula and the requirement of at least two values.
    """R = x_max - x_min of one set of readings (R >= 0). Needs n >= 2, else InsufficientData(n, 2).
    For a subgroup the result is meaningful for n between 2 and about 10; above that use S."""
    # Check the values.
    x = _finite_1d(values)
    # Check whether there are fewer than 2.
    if len(x) < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 2)
    # Return the range result.
    return _group(x, None)[0]


# Define a function that works out the range of every subgroup.
def ranges_by_subgroup(values, keys) -> RangeResult:
    # Describe how subgroups are numbered and what is skipped.
    """Range of every subgroup, in order of first appearance (subgroup_id = 1-based position of the subgroup,
    skipped subgroups keep their number). Subgroups with one reading are omitted and counted in n_skipped.
    Readings whose key is missing are not part of any subgroup. hint = 'resolution too coarse' when more than 25 %
    of the reported subgroup ranges are exactly 0."""
    # Check the values.
    x = _finite_1d(values)
    # Turn the keys into a pandas series.
    k = pd.Series(list(keys), dtype=object)
    # Check whether the number of keys differs from the number of values.
    if len(k) != len(x):
        # If so, stop with an error.
        raise ValueError("keys must have one entry per value")
    # Start an empty list of subgroup results.
    groups: list[RangeGroup] = []
    # Start the counters of zero ranges and skipped subgroups.
    zeros = skipped = 0
    # Loop over the subgroups in order of first appearance, numbering them from 1.
    for i, (_, idx) in enumerate(pd.Series(range(len(x))).groupby(k, sort=False).groups.items(), start=1):
        # Take the readings of this subgroup.
        part = x[np.asarray(idx)]
        # Check whether it has fewer than 2 readings.
        if len(part) < 2:
            # If so, count it as skipped.
            skipped += 1
            # Move on to the next subgroup.
            continue
        # Work out the range of this subgroup.
        g, is_zero = _group(part, i)
        # Add it to the list.
        groups.append(g)
        # Count it if its range is zero.
        zeros += is_zero
    # Give the "too coarse" hint if many ranges are zero.
    hint = COARSE_RANGE_HINT if groups and zeros / len(groups) > COARSE_RANGE_SHARE else None
    # Return the ranges, the skipped count and the hint.
    return RangeResult(groups, skipped, hint)


# Define a function that works out the sample variance.
def sample_variance(values) -> float:
    # Describe the formula and the precision.
    """s^2 = sum (x_i - x_bar)^2 / (n - 1), n - 1 degrees of freedom. Units: the square of the parameter's unit.
    The data are centred first and numpy.var(ddof=1) is used on float64, so a large offset with a tiny spread
    does not lose precision the way a naive sum of squares does. Not rounded. n < 2 raises InsufficientData(n, 2)."""
    # Check the values.
    x = _finite_1d(values)
    # Check whether there are fewer than 2.
    if len(x) < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 2)
    # Return the variance.
    return _variance(x)


# Define a helper that works out the variance accurately.
def _variance(x: np.ndarray) -> float:
    # Describe how very tight data is handled exactly.
    """Centred numpy variance (ddof=1). When the spread is tiny against the level (relative spread < 1e-6, where float64
    inputs alone carry a relative error in the deviations), the shortest decimal form of each reading is taken as the
    true value and the sum of squares is done exactly with Decimal."""
    # Ignore overflow warnings, because a huge square gives infinity instead of a crash.
    with np.errstate(over="ignore", invalid="ignore"):                              # an overflowing square gives inf, not a crash
        # Work out the mean.
        m = float(np.mean(x))
        # Work out the variance of the centred values.
        v = float(np.var(x - m, ddof=1))
    # Check whether the variance is not finite.
    if not np.isfinite(v):
        # If so, return infinity.
        return float("inf")
    # Check whether the spread is tiny compared with the level.
    if m != 0.0 and len(x) <= 100_000 and np.sqrt(v) / abs(m) < 1e-6:
        # If so, turn each value into an exact decimal.
        d = [Decimal(repr(float(t))) for t in x]
        # Work out the exact mean.
        mu = sum(d) / len(d)
        # Return the exact sum of squares divided by n - 1.
        return float(sum((t - mu) ** 2 for t in d) / (len(d) - 1))
    # Otherwise, return the normal variance.
    return v


# Define the pattern for a simple unit such as mm or %.
_SIMPLE_UNIT = re.compile(r"^[A-Za-z%°µμΩΩ]+$")


# Define a function that gives the text of a squared unit.
def square_unit(uom: str | None) -> str:
    # Describe how simple and compound units are written.
    """Text for the squared unit: 'mm' -> 'mm²', anything compound is bracketed ('m/s' -> '(m/s)²').
    Purely mechanical (no unit algebra). Empty or missing unit -> ''."""
    # Clean the unit text.
    u = (uom or "").strip()
    # Check whether it is empty.
    if not u:
        # If so, return empty text.
        return ""
    # Return the unit squared, with brackets for compound units.
    return f"{u}²" if _SIMPLE_UNIT.match(u) else f"({u})²"


# Set the number of readings below which confidence is flagged as low.
LOW_CONFIDENCE_N = 30   # n below this -> low_confidence


# Define a function that works out the sample standard deviation.
def sample_standard_deviation(values) -> float:
    # Describe the formula and the rule not to divide by c4.
    """s = sqrt( sum (x_i - x_bar)^2 / (n - 1) ). NOT divided by c4: the product convention is that overall sigma
    is the plain s (AIAG Pp/Ppk). Centred first, float64, not rounded. n < 2 raises InsufficientData(n, 2)."""
    # Check the values.
    x = _finite_1d(values)
    # Check whether there are fewer than 2.
    if len(x) < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 2)
    # Return the square root of the variance.
    return float(np.sqrt(_variance(x)))


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the standard deviation summary.
class StdDevResult:
    # Store the number of readings.
    n: int
    # Store the standard deviation.
    s: float
    # Store six times the standard deviation.
    six_s: float
    # Store the tolerance width, if it can be worked out.
    tolerance: float | None
    # Store the reason when the tolerance is missing.
    tolerance_reason_code: str | None          # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS
    # Store the ratio of six sigma to the tolerance.
    six_s_over_tolerance: float | None
    # Store the reason when that ratio is missing.
    six_s_over_tolerance_reason_code: str | None
    # Store whether there are too few readings to trust the result.
    low_confidence: bool
    # Store the unbiased standard deviation.
    unbiased: float                            # s / c4(n), exact c4 formula (any n >= 2)


# Define a function that summarises the standard deviation against the specification.
def standard_deviation_summary(values, lsl: float | None, usl: float | None, is_one_sided: bool | None) -> StdDevResult:
    # Describe the numbers and when they are missing.
    """s, 6s, the specification width USL - LSL and 6s / (USL - LSL). The tolerance and the ratio are null (with a
    reason) for a one-sided specification, a missing limit, or USL <= LSL. s = 0 gives six_s = 0 and a null ratio with reason ZERO_VARIANCE."""
    # Work out the standard deviation.
    s = sample_standard_deviation(values)
    # Count the readings.
    n = len(np.asarray(values))
    # Start with no tolerance and no reason.
    tol, reason = None, None
    # Check whether the specification is one-sided.
    if is_one_sided:
        # If so, set the reason to one-sided.
        reason = "ONE_SIDED_SPEC"
    # Otherwise, check whether either limit is missing.
    elif lsl is None or usl is None:
        # If so, set the reason to limits missing.
        reason = "SPEC_LIMITS_MISSING"
    # Otherwise, check whether the limits are not valid.
    elif not (np.isfinite(lsl) and np.isfinite(usl)) or usl <= lsl:
        # If so, set the reason to invalid limits.
        reason = "INVALID_SPEC_LIMITS"
    # Otherwise, the limits are fine.
    else:
        # Work out the tolerance as the upper limit minus the lower limit.
        tol = float(usl) - float(lsl)
    # Work out six times the standard deviation.
    six_s = 6.0 * s
    # Work out the ratio of six sigma to the tolerance, if there is a tolerance.
    ratio, ratio_reason = (None if tol is None else six_s / tol), reason
    # Check whether there is no spread at all.
    if s == 0.0:                                                     # every dependent ratio is null, never 0, Infinity or a division error
        # If so, leave the ratio empty with the reason zero variance.
        ratio, ratio_reason = None, "ZERO_VARIANCE"
    # Return the full summary.
    return StdDevResult(n, s, six_s, tol, reason, ratio, ratio_reason, n < LOW_CONFIDENCE_N, s / constants.c4_exact(n))


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the population variance calculation.
class PopulationResult:
    # Store the number of readings.
    n: int
    # Store the population variance.
    variance_pop: float
    # Store the population standard deviation.
    stddev_pop: float
    # Store the sample variance, empty when there is only one reading.
    variance_sample: float | None      # s^2; undefined (None) for n = 1
    # Store the reason when the sample variance is missing.
    variance_sample_reason_code: str | None
    # Store the label saying this is the population value.
    basis: str = "population"          # always 'population': a client can never mistake it for the sample value
    # Store a hint for a single reading.
    hint: str | None = None            # 'single reading' when N = 1


# Define a function that works out the population variance and standard deviation.
def population_variance_and_standard_deviation(values) -> PopulationResult:
    # Describe the formula and the warning not to use it for control limits.
    """sigma^2 = sum (x_i - mu)^2 / N and sigma = sqrt(sigma^2), mu = mean of all N items (divisor N).
    Relation to the sample form: sigma^2 = s^2 (N - 1) / N. N = 1 gives 0. Centred first, float64, not rounded.
    N = 0 raises InsufficientData(0, 1).
    NEVER use stddev_pop for control limits or capability: estimate_sigma() has no 'population' method by design."""
    # Check the values.
    x = _finite_1d(values)
    # Count the values.
    n = len(x)
    # Check whether there are none.
    if n == 0:
        # If so, stop because at least one value is needed.
        raise InsufficientData(0, 1)
    # Subtract the mean from each value.
    centred = x - np.mean(x)
    # Work out the population variance, dividing by n.
    var_pop = float(np.var(centred, ddof=0))
    # Work out the sample variance, dividing by n - 1, if there are at least two values.
    var_sample = float(np.var(centred, ddof=1)) if n >= 2 else None
    # Return the result with the variances and the reason code.
    return PopulationResult(n, var_pop, float(np.sqrt(var_pop)), var_sample, None if n >= 2 else "N_TOO_SMALL",
                            # Add the label "population" and the single-reading hint.
                            "population", "single reading" if n == 1 else None)


# Set the limit above which the lag-1 correlation shows dependence.
INDEPENDENCE_R1_LIMIT = 0.5
# Set the smallest number of readings for which that correlation is reported.
INDEPENDENCE_MIN_N = 10   # smallest n for which the lag-1 autocorrelation is reported
# Set the number of readings from which a negative correlation also warns.
INDEPENDENCE_TWO_SIDED_N = AUTOCORR_MIN_POINTS   # from here |r1| > 0.5 warns; between the two only r1 > 0.5 (a trend) warns


# Define a helper that says whether readings look dependent on each other.
def _independence_warning(n: int, r1: float | None, limit: float = INDEPENDENCE_R1_LIMIT) -> bool:
    # Check whether the correlation is missing or there are too few readings.
    if r1 is None or n < INDEPENDENCE_MIN_N:
        # If so, return false.
        return False
    # Return true if the correlation is beyond the limit.
    return abs(r1) > limit if n >= INDEPENDENCE_TWO_SIDED_N else r1 > limit


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the standard error of the mean.
class SemResult:
    # Store the number of readings.
    n: int
    # Store the standard deviation.
    s: float
    # Store the standard error of the mean.
    sem: float
    # Store the lag-1 autocorrelation.
    r1: float | None
    # Store the reason when it is missing.
    r1_reason_code: str | None       # AUTOCORR_NOT_ASSESSED (n < 3) | N_TOO_SMALL (n < 10) | ZERO_VARIANCE
    # Store whether the readings look dependent.
    independence_warning: bool
    # Store a hint for zero spread.
    hint: str | None = None          # 'zero spread' when s = 0


# Define a function that works out the standard error of the mean.
def standard_error_of_the_mean(values, r1_limit: float = INDEPENDENCE_R1_LIMIT) -> SemResult:
    # Describe the formula, the independence warning and the errors.
    """SEM = s / sqrt(n), s = sample standard deviation (divisor n - 1). Valid as stated only for independent
    readings: r1 (lag-1 autocorrelation, time-ordered readings, only for n >= 30) is reported and
    independence_warning = n >= 30 and |r1| > 0.5. The SEM is never inflated for autocorrelation.
    r1_limit is the warning threshold (APP_CONFIG.AUTOCORR_R1_LIMIT, passed in by the service); it never changes the SEM.
    n < 2 raises InsufficientData(n, 2); n < 3 skips the autocorrelation with reason AUTOCORR_NOT_ASSESSED. Not rounded."""
    # Check the values.
    x = _finite_1d(values)
    # Work out the standard deviation.
    s = sample_standard_deviation(x)                 # n < 2 -> InsufficientData(n, 2)
    # Count the readings.
    n = len(x)
    # Check whether there are fewer than 3.
    if n < 3:
        # If so, skip the autocorrelation with a "not assessed" reason.
        r1, reason = None, "AUTOCORR_NOT_ASSESSED"
    # Otherwise, check whether there are too few for a reliable value.
    elif n < INDEPENDENCE_MIN_N:
        # If so, skip it with a "too small" reason.
        r1, reason = None, "N_TOO_SMALL"
    # Otherwise.
    else:
        # Work out the lag-1 autocorrelation.
        r1 = lag1_autocorr(x)
        # Set the reason to zero variance if it could not be worked out.
        reason = None if r1 is not None else "ZERO_VARIANCE"
    # Decide whether to warn about dependence.
    warning = _independence_warning(n, r1, r1_limit)
    # Return the result with the standard deviation divided by the square root of n.
    return SemResult(n, s, s / float(np.sqrt(n)), r1, reason, bool(warning), "zero spread" if s == 0.0 else None)


# Units of interval-scale quantities (no true zero): a coefficient of variation is meaningless for them.
# List the units that have no true zero, where a coefficient of variation is meaningless.
INTERVAL_SCALE_UNITS = frozenset({"\u00b0c", "\u00b0f", "degc", "degf", "deg c", "deg f", "celsius", "fahrenheit"})
# Set the smallest mean for which a coefficient of variation is allowed.
CV_MEAN_FLOOR = 1e-12
# Set the hint used when the scale type is not known.
SCALE_UNKNOWN_HINT = "scale type unknown"


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the coefficient of variation.
class CvResult:
    # Store the number of readings.
    n: int
    # Store the mean.
    mean: float
    # Store the standard deviation.
    s: float
    # Store the coefficient of variation as a ratio.
    cv: float | None
    # Store it as a percentage.
    cv_pct: float | None
    # Store the reason when it is missing.
    reason_code: str | None      # NOT_RATIO_SCALE | MEAN_NEAR_ZERO | NON_POSITIVE_DATA
    # Store the hint.
    hint: str | None = None      # 'scale type unknown' when the parameter has no unit


# Define a function that works out the coefficient of variation.
def coefficient_of_variation(values, resolution: float | None = None, uom: str | None = None) -> CvResult:
    # Describe the formula and the reasons it can be missing.
    """CV = s / |x_bar| as a ratio and as a percentage (x100). Only defined for ratio-scale, strictly positive data.
    cv and cv_pct are null (never a huge number) with the first reason that applies, checked in this order:
      NOT_RATIO_SCALE   the unit is an interval-scale unit (INTERVAL_SCALE_UNITS, e.g. degC)
      MEAN_NEAR_ZERO    |x_bar| < 1e-12, or |x_bar| < RESOLUTION when a positive RESOLUTION is given
      NON_POSITIVE_DATA any reading <= 0
    s = 0 gives CV 0. Not rounded. n < 2 raises InsufficientData(n, 2)."""
    # Check the values.
    x = _finite_1d(values)
    # Work out the standard deviation.
    s = sample_standard_deviation(x)                      # n < 2 -> InsufficientData(n, 2)
    # Work out the mean.
    mean_value = float(np.mean(x))
    # Start with no reason.
    reason = None
    # Check whether the unit is on an interval scale.
    if (uom or "").strip().casefold() in INTERVAL_SCALE_UNITS:
        # If so, set the reason to "not a ratio scale".
        reason = "NOT_RATIO_SCALE"
    # Otherwise, check whether the mean is close to zero.
    elif abs(mean_value) <= CV_MEAN_FLOOR or (resolution is not None and resolution > 0 and abs(mean_value) < resolution):
        # If so, set the reason to "mean near zero".
        reason = "MEAN_NEAR_ZERO"
    # Otherwise, check whether any reading is zero or negative.
    elif bool(np.any(x <= 0)):
        # If so, set the reason to "non-positive data".
        reason = "NON_POSITIVE_DATA"
    # Set a hint if there is no unit.
    hint = SCALE_UNKNOWN_HINT if not (uom or "").strip() else None
    # Check whether there is a reason.
    if reason is not None:
        # If so, return the result with no coefficient.
        return CvResult(len(x), mean_value, s, None, None, reason, hint)
    # Work out the coefficient of variation.
    cv = s / abs(mean_value)
    # Return it as a ratio and as a percentage.
    return CvResult(len(x), mean_value, s, cv, cv * 100.0, None, hint)


# Set the number of readings needed to judge the shape.
SKEW_MIN_N_FOR_JUDGEMENT = 30
# Set the hint used when there are too few readings.
SKEW_HINT = "too few readings to judge shape"


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the skewness calculation.
class SkewResult:
    # Store the number of readings.
    n: int
    # Store the skewness.
    skewness: float | None             # G1; null when s = 0
    # Store its standard error.
    std_error: float | None            # approximate SE of G1; null together with skewness
    # Store the classification.
    classification: str | None         # 'symmetric' | 'moderate' | 'strong'; null when n < 30 or skewness is null
    # Store the hint.
    hint: str | None                   # SKEW_HINT when n < 30
    # Store the reason when the skewness is missing.
    reason_code: str | None            # ZERO_VARIANCE when skewness is null
    # Store the largest distance of a reading from the mean, in standard deviations.
    max_abs_z: float | None = None     # max |x_i - x_bar| / s: one gross outlier dominates the cubed term


# Define a function that classifies the skewness.
def classify_skewness(g1: float) -> str:
    # Describe the three classes.
    """|G1| < 0.5 symmetric; 0.5 <= |G1| <= 1 moderate; |G1| > 1 strong."""
    # Take the size of the skewness.
    a = abs(g1)
    # Return "symmetric", "moderate" or "strong".
    return "symmetric" if a < 0.5 else "moderate" if a <= 1.0 else "strong"


# Define a function that works out the skewness (how lopsided the data is).
def skewness(values) -> SkewResult:
    # Describe the formula, the standard error and the classes.
    """Adjusted Fisher-Pearson sample skewness (Excel SKEW, Minitab):
        G1 = n / ((n - 1)(n - 2)) * sum ((x_i - x_bar) / s)^3,  s = sample standard deviation (divisor n - 1)
    with the approximate standard error SE = sqrt(6 n (n - 1) / ((n - 2)(n + 1)(n + 3))).
    Classification (n >= 30 only): |G1| < 0.5 symmetric, 0.5 <= |G1| <= 1 moderate, |G1| > 1 strong.
    n < 3 raises InsufficientData(n, 3). s = 0 gives skewness null with reason ZERO_VARIANCE. Not rounded."""
    # Check the values.
    x = _finite_1d(values)
    # Count the readings.
    n = len(x)
    # Check whether there are fewer than 3.
    if n < 3:
        # If so, stop because there is too little data.
        raise InsufficientData(n, 3)
    # Set a hint if there are too few readings to judge.
    hint = SKEW_HINT if n < SKEW_MIN_N_FOR_JUDGEMENT else None
    # Work out the standard deviation.
    s = sample_standard_deviation(x)
    # Check whether it is not finite.
    if not np.isfinite(s):
        # If so, return a result with an overflow reason.
        return SkewResult(n, None, None, None, hint, "OVERFLOW")
    # Check whether there is no spread.
    if s == 0.0:
        # If so, return a result with a zero-variance reason.
        return SkewResult(n, None, None, None, hint, "ZERO_VARIANCE")
    # Work out how many standard deviations each reading is from the mean.
    z = (x - np.mean(x)) / s                                # s: the sample s (divisor n - 1), never the population s
    # Work out the skewness from the cubes of those distances.
    g1 = n / ((n - 1) * (n - 2)) * float(np.sum(z ** 3)) + 0.0
    # Work out the standard error of the skewness.
    se = float(np.sqrt(6.0 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3))))
    # Classify the skewness if there are enough readings.
    classification = classify_skewness(g1) if n >= SKEW_MIN_N_FOR_JUDGEMENT else None
    # Return the result with the largest distance.
    return SkewResult(n, g1, se, classification, hint, None, float(np.max(np.abs(z))))


# Set the number of readings needed to judge the kurtosis.
KURT_MIN_N_FOR_JUDGEMENT = SKEW_MIN_N_FOR_JUDGEMENT   # the same n < 30 rule as skewness
# Reuse the same hint text as for the skewness.
KURT_HINT = SKEW_HINT


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the kurtosis calculation.
class KurtResult:
    # Store the number of readings.
    n: int
    # Store the excess kurtosis.
    excess_kurtosis: float | None     # G2; null when s = 0
    # Store the classification.
    classification: str | None        # 'light' | 'normal' | 'heavy'; null when n < 50 or G2 is null
    # Store the largest distance of a reading from the mean, in standard deviations.
    max_abs_z: float | None           # max |x_i - x_bar| / s: one gross outlier dominates the fourth power
    # Store the reason when it is missing.
    reason_code: str | None           # ZERO_VARIANCE | OVERFLOW when excess_kurtosis is null
    # Store the hint.
    hint: str | None = None           # 'too few readings to judge shape' when n < 30


# Define a function that classifies the kurtosis.
def classify_kurtosis(g2: float) -> str:
    # Describe the three classes.
    """heavy when G2 > 1, light when G2 < -1, otherwise normal."""
    # Return "heavy", "light" or "normal".
    return "heavy" if g2 > 1.0 else "light" if g2 < -1.0 else "normal"


# Define a function that works out the excess kurtosis (how heavy the tails are).
def excess_kurtosis(values) -> KurtResult:
    # Describe the formula and the special cases.
    """Sample excess kurtosis (Excel KURT, Minitab):
        G2 = n(n + 1) / ((n - 1)(n - 2)(n - 3)) * sum ((x_i - x_bar) / s)^4  -  3 (n - 1)^2 / ((n - 2)(n - 3))
    with s the sample standard deviation (divisor n - 1). Normal data give 0.
    n < 4 raises InsufficientData(n, 4). s = 0 gives null with reason ZERO_VARIANCE; readings so large that the squares or
    the fourth power overflow give null with reason OVERFLOW. Classification only for n >= 30 (hint below that).
    max_abs_z is returned beside G2. Not rounded."""
    # Check the values.
    x = _finite_1d(values)
    # Count the readings.
    n = len(x)
    # Check whether there are fewer than 4.
    if n < 4:
        # If so, stop because there is too little data.
        raise InsufficientData(n, 4)
    # Set a hint if there are too few readings to judge.
    hint = KURT_HINT if n < KURT_MIN_N_FOR_JUDGEMENT else None
    # Work out the standard deviation.
    s = sample_standard_deviation(x)
    # Check whether it is not finite.
    if not np.isfinite(s):
        # If so, return a result with an overflow reason.
        return KurtResult(n, None, None, None, "OVERFLOW", hint)
    # Check whether there is no spread.
    if s == 0.0:
        # If so, return a result with a zero-variance reason.
        return KurtResult(n, None, None, None, "ZERO_VARIANCE", hint)
    # Ignore overflow warnings in the next lines.
    with np.errstate(over="ignore", invalid="ignore"):
        # Work out how many standard deviations each reading is from the mean.
        z = (x - np.mean(x)) / s
        # Work out the first part of the formula from the fourth powers.
        g2 = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * float(np.sum(z ** 4))
              # Subtract the correction term and turn -0.0 into 0.0.
              - 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))) + 0.0
    # Check whether the result is not finite.
    if not np.isfinite(g2):
        # If so, return a result with an overflow reason.
        return KurtResult(n, None, None, None, "OVERFLOW", hint)
    # Classify the kurtosis if there are enough readings.
    classification = classify_kurtosis(g2) if n >= KURT_MIN_N_FOR_JUDGEMENT else None
    # Return the result with the largest distance.
    return KurtResult(n, g2, classification, float(np.max(np.abs(z))), None, hint)


# Name the method used for percentiles.
PERCENTILE_METHOD = "linear_type7"


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define one percentile result.
class PercentilePoint:
    # Store the percentage asked for.
    p: float
    # Store the percentile value.
    value: float
    # Store whether the percentile lies near the edge, where it is less reliable.
    is_extrapolation_risk: bool


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the percentile calculation.
class PercentileResult:
    # Store the number of readings.
    n: int
    # Store the method name.
    method: str
    # Store the list of percentile results.
    values: list[PercentilePoint]      # in the order the p values were given


# Define a function that works out percentiles.
def percentile(values, ps) -> PercentileResult:
    # Describe the method, the formula and the errors.
    """Percentiles by linear interpolation, Hyndman-Fan type 7 (Excel PERCENTILE.INC, numpy 'linear'): the product-wide
    method. For p in [0, 100] and sorted readings x_(1) <= ... <= x_(n):
        h = (n - 1) p / 100 + 1;   P = x_(floor h) + (h - floor h) (x_(floor h + 1) - x_(floor h)).
    p = 0 is the minimum, p = 100 the maximum. is_extrapolation_risk = p < 100/(n - 1) or p > 100 - 100/(n - 1):
    the percentile lies between the two lowest (or highest) readings only.
    n < 2 raises InsufficientData(n, 2); p outside [0, 100] (or not finite) raises ValueError. Not rounded."""
    # Check the values and sort them.
    x = np.sort(_finite_1d(values))
    # Count the readings.
    n = len(x)
    # Check whether there are fewer than 2.
    if n < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(n, 2)
    # Turn the percentages into a list of decimal numbers.
    p_list = [float(p) for p in (ps if np.ndim(ps) else [ps])]
    # Check whether the list is empty.
    if not p_list:
        # If so, stop with an error.
        raise ValueError("at least one percentile is required")
    # Check whether any percentage is not finite or outside 0 to 100.
    if any((not np.isfinite(p)) or p < 0.0 or p > 100.0 for p in p_list):
        # If so, stop with an error.
        raise ValueError("p must be a finite number in [0, 100]")
    # Work out the size of the edge zone.
    edge = 100.0 / (n - 1)
    # Start an empty list of results.
    points = []
    # Loop over each percentage.
    for p in p_list:
        # Work out its position in the sorted list.
        h = (n - 1) * p / 100.0 + 1.0           # 1-based position
        # Work out the lower of the two readings it lies between.
        lo = min(int(np.floor(h)), n)             # x_(floor h); p = 100 gives h = n
        # Work out how far it is between them.
        frac = h - lo
        # Work out the value by interpolation.
        value = float(x[lo - 1]) if lo >= n else float(x[lo - 1]) + frac * (float(x[lo]) - float(x[lo - 1]))
        # Add the percentile with its edge flag.
        points.append(PercentilePoint(p, value, bool(p < edge or p > 100.0 - edge)))
    # Return all percentile results.
    return PercentileResult(n, PERCENTILE_METHOD, points)


# Set the factor that turns the interquartile range into a standard deviation for normal data.
IQR_TO_SIGMA = 1.349   # for normal data sigma ~ IQR / 1.349


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the quartile calculation.
class QuartileResult:
    # Store the number of readings.
    n: int
    # Store the first quartile.
    q1: float
    # Store the median.
    median: float
    # Store the third quartile.
    q3: float
    # Store the interquartile range.
    iqr: float
    # Store the standard deviation estimated from the range.
    robust_sigma_iqr: float | None     # IQR / 1.349; null when the IQR is 0 (never reported as 0)
    # Store the method name.
    method: str
    # Store whether the range is zero.
    iqr_zero: bool = False             # callers (fences, bin width) must fall back instead of dividing by the IQR
    # Store the reason when the estimate is missing.
    robust_sigma_reason_code: str | None = None   # IQR_ZERO when robust_sigma_iqr is null


# Define a function that works out the quartiles and the interquartile range.
def quartiles_and_iqr(values) -> QuartileResult:
    # Describe the formulas and the zero case.
    """Q1 = 25th and Q3 = 75th percentile by linear interpolation (Hyndman-Fan type 7, position (n - 1)p/100 + 1),
    the median is the 50th; IQR = Q3 - Q1 >= 0; robust sigma = IQR / 1.349 (normal data). IQR = 0 is valid (more than
    half the readings identical): robust sigma is then null with reason IQR_ZERO and iqr_zero is true. n < 4 raises InsufficientData(n, 4). Not rounded."""
    # Check the values.
    x = _finite_1d(values)
    # Check whether there are fewer than 4.
    if len(x) < 4:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 4)
    # Work out the 25th, 50th and 75th percentiles.
    q1, med, q3 = (pt.value for pt in percentile(x, [25.0, 50.0, 75.0]).values)
    # Work out the interquartile range.
    iqr = q3 - q1
    # Check whether it is zero.
    if iqr == 0.0:
        # If so, return a result that marks it and has no robust sigma.
        return QuartileResult(len(x), q1, med, q3, 0.0, None, PERCENTILE_METHOD, True, "IQR_ZERO")
    # Return the result with the robust sigma.
    return QuartileResult(len(x), q1, med, q3, iqr, iqr / IQR_TO_SIGMA, PERCENTILE_METHOD)


# Set the factor that turns a median absolute deviation into a standard deviation.
MAD_TO_SIGMA = 1.0 / float(stats.norm.ppf(0.75))   # 1 / Phi^-1(0.75) = 1.482602...: consistent for normal data


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the median absolute deviation.
class MadResult:
    # Store the number of readings.
    n: int
    # Store the median.
    median: float
    # Store the median absolute deviation.
    mad: float
    # Store the robust standard deviation.
    robust_sigma: float
    # Store the ordinary standard deviation.
    s: float
    # Store the ratio of the two.
    ratio_s_to_robust: float | None      # s / robust_sigma; null when MAD = 0
    # Store the reason when the ratio is missing.
    reason_code: str | None = None       # MAD_ZERO when the ratio is null


# Define a helper that works out a median with the midpoint rule.
def _midpoint_median(x: np.ndarray) -> float:
    # Describe the helper.
    """Median with the midpoint rule for even n, unrounded."""
    # Sort the values.
    sx = np.sort(x)
    # Count them.
    n = len(sx)
    # Return the middle value, or the average of the two middle values.
    return float(sx[n // 2]) if n % 2 == 1 else (float(sx[n // 2 - 1]) + float(sx[n // 2])) / 2.0


# Define a function that works out the median absolute deviation.
def median_absolute_deviation_mad(values) -> MadResult:
    # Describe the formula and the special cases.
    """MAD = median(|x_i - median(x)|) and robust sigma = 1.4826 x MAD; both medians use the midpoint rule for even n.
    ratio_s_to_robust = s / robust sigma. MAD = 0 (at least half the readings equal the median) gives robust sigma 0
    and a null ratio; the modified z-score then has to use its mean-absolute-deviation form (that function's job).
    n < 4 raises InsufficientData(n, 4). Not rounded."""
    # Check the values.
    x = _finite_1d(values)
    # Check whether there are fewer than 4.
    if len(x) < 4:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 4)
    # Work out the median.
    med = _midpoint_median(x)
    # Work out the median of the distances from it.
    mad = _midpoint_median(np.abs(x - med))
    # Turn it into a robust standard deviation.
    robust = MAD_TO_SIGMA * mad
    # Work out the ordinary standard deviation.
    s = sample_standard_deviation(x)
    # Check whether the deviation is zero.
    if mad == 0.0:
        # If so, return a result with no ratio.
        return MadResult(len(x), med, mad, robust, s, None, "MAD_ZERO")
    # Return the full result.
    return MadResult(len(x), med, mad, robust, s, s / robust)


# Define a function that works out z-scores.
def z_score(x, mean: float, sigma: float):
    # Describe the formula and the warning about which mean and sigma to use.
    """z = (x - mean) / sigma for one reading (float) or many (list). The mean and sigma must come from a declared
    reference set: 'baseline' (frozen limits: the only mode allowed for judging new readings) or 'descriptive'
    (mean and s of the same window, the reading itself included: never use it to test for outliers, a reading cannot
    exceed (n - 1) / sqrt(n) standard deviations of its own sample, 2.846 for n = 10).
    sigma = 0 gives None (ZERO_VARIANCE), never an infinity. Not rounded."""
    # Turn sigma into a decimal number.
    sigma = float(sigma)
    # Check whether the reading is text, a boolean or missing.
    if isinstance(x, (str, bytes, bool)) or x is None:
        # If so, stop with an error.
        raise InvalidInput("the reading is not a number", index=0)
    # Turn the reading or readings into an array.
    arr = _numeric_1d(x) if np.ndim(x) else np.asarray(_numeric_1d([x])[0])             # a string / None reading -> 400 naming its index
    # Check whether any value is not finite or sigma is negative.
    if not np.all(np.isfinite(arr)) or not np.isfinite(mean) or not np.isfinite(sigma) or sigma < 0:
        # If so, stop with an error.
        raise ValueError("x, mean and sigma must be finite and sigma >= 0")
    # Check whether sigma is zero.
    if sigma == 0.0:
        # If so, return nothing, since it cannot be divided.
        return None if arr.ndim == 0 else [None] * arr.size
    # Work out how far each reading is from the mean, in sigmas.
    z = (arr - float(mean)) / sigma + 0.0
    # Return one number or a list of numbers.
    return float(z) if arr.ndim == 0 else [float(v) for v in z]


# Define a function that gives the mean and standard deviation of the window itself.
def descriptive_reference(values) -> tuple[float, float]:
    # Describe the function.
    """(mean, s) of the window itself, for 'descriptive' z-scores. n < 2 raises InsufficientData(n, 2)."""
    # Check the values.
    x = _finite_1d(values)
    # Work out the standard deviation.
    s = sample_standard_deviation(x)
    # Return the mean and the standard deviation.
    return float(np.mean(x)), s


# Set the share of zero moving ranges above which a hint is given.
MR_COARSE_SHARE = 0.5   # hint when MORE than this share of the moving ranges is exactly 0


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the moving range calculation.
class MovingRangeResult:
    # Store the number of readings.
    n: int
    # Store the number of moving ranges.
    n_mr: int                    # n - 1
    # Store the moving range of each reading.
    mr: list[float | None]       # one entry per reading, in the given order; the first reading has no moving range
    # Store the average moving range.
    mr_bar: float
    # Store the sigma estimated from it.
    sigma_mr: float              # MR_bar / d2(2), d2(2) = 2 / sqrt(pi) = 1.128379
    # Store the hint.
    hint: str | None             # 'resolution too coarse' when more than half the MRs are 0
    # Store the number of gaps where no moving range was formed.
    n_gaps: int = 0              # consecutive pairs that straddle a break event: no MR is formed across them


# Define a function that works out the moving ranges of readings in order.
def moving_range(values, segments=None) -> MovingRangeResult:
    # Describe the formulas and the segment rule.
    """Moving ranges of consecutive individual readings, in the order given (span 2):
        MR_i = |x_i - x_(i-1)| for i = 2..n;   MR_bar = sum MR_i / (n - 1);   sigma_hat = MR_bar / d2(2).
    The caller passes ONE stream in time order (ties broken by MEASUREMENT_ID); streams are never mixed in one diff.
    `segments` (one label per reading, e.g. the number of break events before it): an MR is formed only between readings
    of the same segment, never across a changeover / tool change; those pairs are counted in n_gaps and plotted as None.
    n < 2 (or no pair left inside a segment) raises InsufficientData. Not rounded."""
    # Check the values.
    x = _finite_1d(values)
    # Check whether there are fewer than 2.
    if len(x) < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 2)
    # Work out the size of each difference between neighbouring readings.
    diffs = np.abs(np.diff(x))
    # Check whether no segments were given.
    if segments is None:
        # If so, treat every pair as valid.
        valid = np.ones(len(diffs), dtype=bool)
    # Otherwise, segments were given.
    else:
        # Turn the segments into an array.
        seg = np.asarray(list(segments))
        # Check whether the number of segments differs from the number of values.
        if len(seg) != len(x):
            # If so, stop with an error.
            raise ValueError("segments must have one entry per value")
        # A pair is valid only if both readings are in the same segment.
        valid = seg[1:] == seg[:-1]
    # Count the valid pairs.
    n_valid = int(valid.sum())
    # Check whether there are none.
    if n_valid == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(1, 2)
    # Keep the valid moving ranges.
    mrs = diffs[valid]
    # Work out their average.
    mr_bar = float(np.sum(mrs)) / n_valid
    # Count how many are exactly zero.
    zeros = int(np.sum(mrs == 0.0))
    # Give the "too coarse" hint if more than half are zero.
    hint = COARSE_RANGE_HINT if zeros / n_valid > MR_COARSE_SHARE else None
    # Build the list with an empty first entry and one entry for each later reading.
    points = [None] + [float(d) if ok else None for d, ok in zip(diffs, valid)]
    # Return the result, with sigma worked out from the average moving range.
    return MovingRangeResult(len(x), n_valid, points, mr_bar, mr_bar / constants.d2(2), hint, int((~valid).sum()))


# Define a function that splits readings into groups by key.
def split_by_key(values, keys) -> list[np.ndarray]:
    # Describe the function.
    """Group readings by subgroup key, in order of first appearance. Readings with a missing key are left out."""
    # Check the values.
    x = _finite_1d(values)
    # Turn the keys into a pandas series.
    k = pd.Series(list(keys), dtype=object)
    # Check whether the number of keys differs from the number of values.
    if len(k) != len(x):
        # If so, stop with an error.
        raise ValueError("keys must have one entry per value")
    # Return one array of readings for each key.
    return [x[np.asarray(idx)] for idx in pd.Series(range(len(x))).groupby(k, sort=False).groups.values()]


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the pooled standard deviation.
class PooledResult:
    # Store the number of subgroups that count.
    k: int                    # subgroups that contribute (n_i >= 2)
    # Store the degrees of freedom.
    df: int                   # nu = sum (n_i - 1)
    # Store the pooled standard deviation.
    s_pooled: float
    # Store the c4 constant.
    c4: float                 # c4(nu + 1), exact formula for any nu
    # Store the unbiased sigma.
    sigma_unbiased: float     # s_p / c4(nu + 1)
    # Store the number of subgroups skipped.
    n_subgroups_skipped: int  # subgroups of size 1: they contribute nothing
    # Store the reason when every subgroup has no spread.
    reason_code: str | None = None   # ZERO_VARIANCE when every subgroup variance is 0 (s_p = sigma-hat = 0)


# Define a function that works out the pooled standard deviation of subgroups.
def pooled_standard_deviation(subgroups) -> PooledResult:
    # Describe the formula and the errors.
    """s_p = sqrt( sum (n_i - 1) s_i^2 / sum (n_i - 1) ), sums over subgroups with n_i >= 2 (the s_i are never averaged
    directly). Degrees of freedom nu = sum (n_i - 1); unbiased sigma = s_p / c4(nu + 1). Subgroups of size 1 are skipped
    and counted. nu = 0 raises InsufficientData(largest subgroup size, 2). Not rounded."""
    # Check the values of each subgroup.
    groups = [_finite_1d(g) for g in subgroups]
    # Keep the subgroups with at least two readings.
    usable = [g for g in groups if len(g) >= 2]
    # Work out the degrees of freedom.
    nu = sum(len(g) - 1 for g in usable)
    # Check whether there are none.
    if nu == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(max((len(g) for g in groups), default=0), 2)
    # (n_i - 1) s_i^2 = sum of squared deviations within the subgroup: computed on centred data
    # Work out the sum of squared distances inside each subgroup.
    ss = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in usable)
    # Work out the pooled standard deviation.
    s_p = float(np.sqrt(ss / nu))
    # Work out the c4 constant.
    c4 = constants.c4_exact(nu + 1)
    # Return the result.
    return PooledResult(len(usable), nu, s_p, c4, s_p / c4, len(groups) - len(usable), "ZERO_VARIANCE" if ss == 0.0 else None)


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the grand mean calculation.
class GrandMeanResult:
    # Store the number of subgroups.
    k: int                          # subgroups, subgroups of size 1 included
    # Store the total number of readings.
    n_total: int                    # readings in all included subgroups
    # Store the weighted grand mean.
    grand_mean: float               # sum n_i x_bar_i / sum n_i
    # Store the plain mean of the subgroup means.
    unweighted_mean_of_means: float # mean of the x_bar_i, shown for contrast
    # Store the number of subgroups dropped.
    n_subgroups_dropped: int = 0    # subgroups left out because their mean was NaN / Inf (their weight goes with them)


# Define a function that works out the grand mean from subgroup means and sizes.
def weighted_grand_mean_of_summaries(means, sizes) -> GrandMeanResult:
    # Describe the formula and the errors.
    """x_double_bar = sum n_i x_bar_i / sum n_i from subgroup means and sizes (a payload of summaries).
    A size that is not a whole number >= 1 raises InvalidInput (400) naming its index: never a zero division or a
    negative weight. A subgroup whose mean is NaN / Inf is dropped together with its weight and counted.
    No subgroup left raises InsufficientData(0, 1). Not rounded."""
    # Turn the means into a list.
    m = list(means)
    # Turn the sizes into a list.
    n = list(sizes)
    # Check whether the lists differ in length.
    if len(m) != len(n):
        # If so, stop with an error.
        raise InvalidInput("means and sizes must have one entry each")
    # Loop over the sizes with their position.
    for i, size in enumerate(n):
        # Check that the size is a whole number of at least 1.
        ok = (not isinstance(size, (bool, str)) and size is not None and np.isfinite(size) and float(size) >= 1
              # Add the check that it has no fractional part.
              and float(size) == int(size))
        # Check whether the size is not valid.
        if not ok:
            # If so, stop with an error that names its position.
            raise InvalidInput(f"subgroup size at index {i} must be a whole number >= 1", index=i)
    # Turn the means into an array.
    mv = np.array(_numeric_1d(m)) if len(m) else np.array([], dtype="float64")
    # Turn the sizes into an array.
    sv = np.array([int(v) for v in n], dtype="float64")
    # Find the means that are finite.
    keep = np.isfinite(mv)
    # Count how many were dropped.
    dropped = int((~keep).sum())
    # Keep only the finite means and their sizes.
    mv, sv = mv[keep], sv[keep]
    # Check whether none are left.
    if len(mv) == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Return the weighted grand mean with the other numbers.
    return GrandMeanResult(len(mv), int(sv.sum()), float(np.sum(sv * mv)) / float(sv.sum()), float(np.mean(mv)), dropped)


# Define a function that works out the grand mean from the subgroups themselves.
def weighted_grand_mean(subgroups) -> GrandMeanResult:
    # Describe the formula.
    """x_double_bar = sum n_i x_bar_i / sum n_i for subgroups of unequal size; identical to the mean of all the individual
    readings in the included subgroups. Subgroups of size 1 are included. Also returns the unweighted mean of the subgroup
    means. n_total = 0 raises InsufficientData(0, 1). Not rounded."""
    # Check the values of each subgroup.
    groups = [_finite_1d(g) for g in subgroups]
    # Drop the empty subgroups.
    groups = [g for g in groups if len(g) > 0]
    # Count all the readings.
    n_total = sum(len(g) for g in groups)
    # Check whether there are none.
    if n_total == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Collect the sizes of the subgroups.
    sizes = np.array([len(g) for g in groups], dtype="float64")
    # Collect the means of the subgroups.
    means = np.array([float(np.mean(g)) for g in groups], dtype="float64")
    # Return the weighted grand mean with the other numbers.
    return GrandMeanResult(len(groups), n_total, float(np.sum(sizes * means)) / n_total, float(np.mean(means)))


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the confidence interval for the mean.
class MeanCiResult:
    # Store the number of readings.
    n: int
    # Store the degrees of freedom.
    df: int
    # Store the mean.
    mean: float
    # Store the standard deviation.
    s: float
    # Store the t critical value.
    t_crit: float | None
    # Store the half-width of the interval.
    half_width: float | None
    # Store the lower end.
    lower: float | None
    # Store the upper end.
    upper: float | None
    # Store the target.
    target: float | None
    # Store whether the target lies inside the interval.
    target_inside: bool | None        # lower <= target <= upper; null without a target
    # Store whether the readings look dependent.
    independence_warning: bool        # n >= 30 and |r1| > 0.5: the interval is too narrow for autocorrelated data
    # Store a note for zero spread.
    note: str | None = None           # 'zero spread: zero-width interval' when s = 0
    # Store the reason when the interval is missing.
    reason_code: str | None = None    # QUANTILE_UNDEFINED when the t quantile is NaN / infinite (the interval is then null)


# Set the note used when there is zero spread.
CI_ZERO_SPREAD_NOTE = "zero spread: the interval has zero width"


# Define a function that works out the confidence interval for the mean.
def confidence_interval_for_the_mean(values, confidence: float = 0.95, target: float | None = None,
                                     # Finish the list of inputs with the independence limit and the return type.
                                     r1_limit: float = INDEPENDENCE_R1_LIMIT) -> MeanCiResult:
    # Describe the formula and the independence warning.
    """Two-sided t interval x_bar +/- t(1 - alpha/2; n - 1) * s / sqrt(n), confidence 1 - alpha, s with divisor n - 1,
    t from scipy.stats.t.ppf(1 - alpha/2, df = n - 1). Valid for independent readings: independence_warning uses the
    same rule as the SEM (n >= 30 and |lag-1 autocorrelation| > 0.5); the interval is never widened.
    s = 0 gives a zero-width interval. n < 2 raises InsufficientData(n, 2); confidence must lie strictly in (0, 1)."""
    # Check whether the confidence is not strictly between 0 and 1.
    if not (0.0 < confidence < 1.0) or not np.isfinite(confidence):
        # If so, stop with an error.
        raise ValueError("confidence must be strictly between 0 and 1")
    # Check the values.
    x = _finite_1d(values)
    # Work out the standard deviation.
    s = sample_standard_deviation(x)                      # n < 2 -> InsufficientData(n, 2)
    # Count the readings.
    n = len(x)
    # Work out the degrees of freedom.
    df = n - 1
    # Work out the mean.
    mean_value = float(np.mean(x))
    # Look up the t critical value.
    t_crit = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df))
    # Work out the lag-1 correlation if there are enough readings.
    r1 = lag1_autocorr(x) if n >= INDEPENDENCE_MIN_N else None
    # Decide whether to warn about dependence.
    warning = bool(_independence_warning(n, r1, r1_limit))
    # Check whether the t value is not finite.
    if not np.isfinite(t_crit):                                        # a NaN / infinite quantile never reaches the client
        # If so, return a result with no interval and a reason.
        return MeanCiResult(n, df, mean_value, s, None, None, None, None, target, None, warning, None, "QUANTILE_UNDEFINED")
    # Work out the half-width of the interval.
    half = t_crit * s / float(np.sqrt(n))
    # Work out the lower and upper ends.
    lower, upper = mean_value - half, mean_value + half
    # Check whether the target is inside, if there is one.
    inside = None if target is None else bool(lower <= target <= upper)
    # Return the result with the interval.
    return MeanCiResult(n, df, mean_value, s, t_crit, half, lower, upper, target, inside, warning,
                        # Add the zero-spread note when there is no spread.
                        CI_ZERO_SPREAD_NOTE if s == 0.0 else None)


# Set the significance level for the normality check.
NORMALITY_ALPHA = 0.05   # Shapiro-Wilk p below this = the normality check fails


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the confidence interval for the standard deviation.
class SigmaCiResult:
    # Store the number of readings.
    n: int
    # Store the degrees of freedom.
    df: int
    # Store the standard deviation.
    s: float
    # Store the upper chi-square value.
    chi2_upper: float                 # chi2(1 - alpha/2; n - 1), lower-tail quantile
    # Store the lower chi-square value.
    chi2_lower: float                 # chi2(alpha/2; n - 1)
    # Store the lower end of the interval.
    lower: float | None
    # Store the upper end of the interval.
    upper: float | None               # null with reason QUANTILE_UNDEFINED when the chi-square quantile is 0 / not finite
    # Store the ratio of the upper to the lower end.
    upper_over_lower: float | None    # null when lower = 0
    # Store whether the normality check failed.
    normality_warning: bool           # Shapiro-Wilk p < 0.05: this interval is sensitive to non-normality
    # Store the reason when the interval is missing.
    reason_code: str | None           # ZERO_VARIANCE when s = 0 | QUANTILE_UNDEFINED
    # Store a note for zero spread.
    note: str | None = None           # 'zero variance: the interval is [0, 0]' when s = 0


# Define a function that works out the confidence interval for the standard deviation.
def confidence_interval_for_the_standard_deviation(values, confidence: float = 0.95) -> SigmaCiResult:
    # Describe the formula and the special cases.
    """Chi-square interval for sigma: lower = sqrt((n-1) s^2 / chi2(1 - alpha/2; n-1)), upper = sqrt((n-1) s^2 /
    chi2(alpha/2; n-1)), chi2(q; v) = scipy.stats.chi2.ppf(q, df = v). Not symmetric about s. s = 0 gives 0 to 0 with
    reason ZERO_VARIANCE. normality_warning = Shapiro-Wilk p < 0.05 (never raised when the test cannot run: n < 3 or no
    spread). n < 2 raises InsufficientData(n, 2); confidence must lie strictly in (0, 1). Not rounded."""
    # Check whether the confidence is not strictly between 0 and 1.
    if not (0.0 < confidence < 1.0) or not np.isfinite(confidence):
        # If so, stop with an error.
        raise ValueError("confidence must be strictly between 0 and 1")
    # Check the values.
    x = _finite_1d(values)
    # Work out the standard deviation.
    s = sample_standard_deviation(x)                       # n < 2 -> InsufficientData(n, 2)
    # Count the readings.
    n = len(x)
    # Work out the degrees of freedom.
    df = n - 1
    # Work out the significance level.
    alpha = 1.0 - confidence
    # Look up the upper chi-square value.
    chi2_upper = float(stats.chi2.ppf(1.0 - alpha / 2.0, df))
    # Look up the lower chi-square value.
    chi2_lower = float(stats.chi2.ppf(alpha / 2.0, df))
    # Check whether there is no spread.
    if s == 0.0:
        # If so, return a zero-width interval with a reason.
        return SigmaCiResult(n, df, 0.0, chi2_upper, chi2_lower, 0.0, 0.0, None, False, "ZERO_VARIANCE",
                             # Add the note explaining it.
                             "zero variance: the interval is [0, 0]")
    # Work out the sum of squared distances from the mean.
    ss = float(np.sum((x - np.mean(x)) ** 2))              # (n - 1) s^2
    # Work out the normality p-value if there are at least 3 readings.
    p = normality_p(x) if n >= 3 else None
    # Warn if the p-value is below the significance level.
    warn = bool(p is not None and p < NORMALITY_ALPHA)
    # Check whether the chi-square values are not usable.
    if not (np.isfinite(chi2_upper) and np.isfinite(chi2_lower) and chi2_upper > 0.0 and chi2_lower > 0.0):
        # If so, return a result with no interval and a reason.
        return SigmaCiResult(n, df, s, None, None, None, None, None, warn, "QUANTILE_UNDEFINED")   # never an infinity
    # Ignore overflow and divide warnings in the next lines.
    with np.errstate(over="ignore", divide="ignore"):
        # Work out the lower end of the interval.
        lower = float(np.sqrt(ss / chi2_upper))
        # Work out the upper end of the interval.
        upper = float(np.sqrt(ss / chi2_lower))
    # Check whether either end is not finite.
    if not (np.isfinite(lower) and np.isfinite(upper)):
        # If so, return a result with no interval and a reason.
        return SigmaCiResult(n, df, s, chi2_upper, chi2_lower, None, None, None, warn, "QUANTILE_UNDEFINED")
    # Return the result with the interval.
    return SigmaCiResult(n, df, s, chi2_upper, chi2_lower, lower, upper, upper / lower, warn, None)


# Set the number of readings below which the exact tolerance factor is used.
TOL_EXACT_BELOW_N = 30             # method 'auto': exact factor below this n, Howe from here on
# Set the smallest number of readings for a tolerance interval.
TOL_MIN_N = 5
# Name the Howe method.
K_METHOD_HOWE = "howe"
# Name the exact method.
K_METHOD_EXACT = "exact_iso16269_6"
# Prepare the points and weights for the numerical integration.
_GL_X, _GL_W = np.polynomial.legendre.leggauss(400)


# Define a function that works out Howe's approximate tolerance factor.
def tolerance_factor_howe(n: int, coverage: float, confidence: float) -> float:
    # Describe the formula.
    """Howe's approximation: k = z_((1+P)/2) * sqrt( nu (1 + 1/n) / chi2(1 - gamma; nu) ), nu = n - 1."""
    # Work out the degrees of freedom.
    nu = n - 1
    # Return the factor from the normal and chi-square values.
    return float(stats.norm.ppf((1.0 + coverage) / 2.0) * np.sqrt(nu * (1.0 + 1.0 / n) / stats.chi2.ppf(1.0 - confidence, nu)))


# Set the time limit, in seconds, for the exact calculation.
EXACT_FACTOR_BUDGET_SECONDS = 20.0   # wall-clock cap on the numerical integration; beyond it the caller falls back to Howe
# Name the one-sided method.
K_METHOD_ONE_SIDED = "one_sided_noncentral_t"
# Name the distribution-free method.
K_METHOD_DISTRIBUTION_FREE = "distribution_free"


# Define a function that works out the one-sided tolerance factor.
def tolerance_factor_one_sided(n: int, coverage: float, confidence: float) -> float:
    # Describe the formula.
    """One-sided normal tolerance factor: k1 = nct.ppf(gamma; df = n - 1, nc = z_P sqrt(n)) / sqrt(n). Never the two-sided factor."""
    # Return the factor from the non-central t distribution.
    return float(stats.nct.ppf(confidence, n - 1, stats.norm.ppf(coverage) * np.sqrt(n)) / np.sqrt(n))


# Define a function that works out the exact two-sided tolerance factor.
def tolerance_factor_exact(n: int, coverage: float, confidence: float, budget_seconds: float | None = None) -> float:
    # Describe the method.
    """Exact two-sided normal tolerance factor (ISO 16269-6): the k for which x_bar +/- k s contains at least the
    proportion P of the population with probability gamma:
        P_{Z,S}[ Phi(Z/sqrt(n) + k S) - Phi(Z/sqrt(n) - k S) >= P ] = gamma,   Z ~ N(0,1),  (n-1) S^2 ~ chi2(n-1).
    For each z the smallest S reaching coverage P is found by vectorised bisection, the z-integral is a 400-point
    Gauss-Legendre rule on [-8, 8], and k comes from a root find on the monotone confidence function (at most 100
    iterations). `budget_seconds` caps the wall-clock time: beyond it TimeoutError is raised (the caller falls back to Howe)."""
    # Work out the time by which the calculation must finish, if there is a limit.
    deadline = None if budget_seconds is None else time.monotonic() + budget_seconds
    # Work out the degrees of freedom.
    nu = n - 1
    # Work out the points of the integration.
    z = 8.0 * _GL_X
    # Work out the weights of the integration.
    w = 8.0 * _GL_W * stats.norm.pdf(z)
    # Work out the shift at each point.
    c = z / np.sqrt(n)

    # Define a helper that works out the confidence reached by a given factor.
    def confidence_of(k: float) -> float:
        # Check whether the time limit has passed.
        if deadline is not None and time.monotonic() > deadline:
            # If so, stop with a timeout error.
            raise TimeoutError("exact tolerance factor exceeded its time budget")
        # Start the lower search bound at zero.
        lo = np.zeros_like(c)
        # Start the upper search bound.
        hi = (np.abs(c) + 10.0) / k
        # Repeat the search 100 times.
        for _ in range(100):
            # Take the middle of the bounds.
            mid = 0.5 * (lo + hi)
            # Check whether the middle reaches the wanted coverage.
            reached = (ndtr(c + k * mid) - ndtr(c - k * mid)) >= coverage
            # If so, lower the upper bound.
            hi = np.where(reached, mid, hi)
            # Otherwise, raise the lower bound.
            lo = np.where(reached, lo, mid)
        # Take the final value.
        s0 = 0.5 * (lo + hi)
        # Return the weighted sum that gives the confidence.
        return float(np.sum(w * stats.chi2.sf(nu * s0 ** 2, nu)))

    # Find the factor that gives the wanted confidence.
    return float(optimize.brentq(lambda k: confidence_of(k) - confidence, 0.05, 500.0, xtol=1e-12, maxiter=100))


# Define a function that works out the smallest sample for a distribution-free interval.
def distribution_free_min_n(coverage: float, confidence: float) -> int | None:
    # Describe the formula.
    """Smallest n for which (min, max) contains the proportion P with confidence gamma:
    n P^(n-1) - (n-1) P^n <= 1 - gamma (473 for P = 0.99, gamma = 0.95). None if it exceeds 2 million."""
    # Make a list of sample sizes to try.
    n = np.arange(2, 2_000_000, dtype="float64")
    # Check which sizes reach the wanted confidence.
    ok = (n * coverage ** (n - 1) - (n - 1) * coverage ** n) <= (1.0 - confidence)
    # Return the first one that does, or none.
    return int(n[np.argmax(ok)]) if ok.any() else None


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the tolerance interval.
class ToleranceResult:
    # Store the number of readings.
    n: int
    # Store the mean.
    mean: float
    # Store the standard deviation.
    s: float
    # Store the factor used.
    k: float | None                       # the factor used for lower and upper (null for the distribution-free interval)
    # Store the name of the method.
    k_method: str                         # 'howe' | 'exact_iso16269_6' | 'one_sided_noncentral_t' | 'distribution_free'
    # Store Howe's factor.
    k_howe: float
    # Store the exact factor.
    k_exact: float | None                 # null when the exact computation failed (method_fallback)
    # Store the lower end.
    lower: float | None                   # one-sided specification: only the side that has a limit
    # Store the upper end.
    upper: float | None
    # Store the lower specification limit.
    lsl: float | None
    # Store the upper specification limit.
    usl: float | None
    # Store whether the interval is inside the specification.
    inside_spec: bool | None              # lower >= LSL and upper <= USL; null without usable two-sided limits
    # Store the reason when that is not known.
    reason_code: str | None               # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS when inside_spec is null
    # Store whether the normality check failed.
    normality_warning: bool               # Shapiro-Wilk p < 0.05
    # Store whether a distribution-free interval is possible.
    distribution_free_available: bool     # normality_warning and n >= the distribution-free minimum for P and gamma
    # Store whether Howe's value was used instead of the exact one.
    method_fallback: bool = False         # True when the exact factor failed or timed out and Howe's value was used
    # Store the sample size needed for the distribution-free interval.
    distribution_free_min_n: int | None = None   # n needed for the distribution-free interval at this P and gamma


# Define a function that works out a tolerance interval.
def tolerance_interval(values, coverage: float = 0.99, confidence: float = 0.95, method: str = "auto",
                       # Add the specification limits to the inputs.
                       lsl: float | None = None, usl: float | None = None,
                       # Add the one-sided flag, the time limit and the return type.
                       is_one_sided: bool | None = None, budget_seconds: float | None = EXACT_FACTOR_BUDGET_SECONDS) -> ToleranceResult:
    # Describe the interval, the methods and the errors.
    """Normal tolerance interval: a range containing the proportion `coverage` of the population with probability
    `confidence`. Two-sided x_bar +/- k s with both Howe's approximation and the exact (ISO 16269-6) factor returned;
    method 'auto' uses the exact one for n < 30 and Howe's from n = 30, 'howe' / 'exact' force one. If the exact
    integration fails or exceeds `budget_seconds`, Howe's factor is used and method_fallback is True.
    A one-sided specification (exactly one of LSL / USL, is_one_sided) uses the one-sided noncentral-t factor and gives
    only the bound on that side. method 'distribution_free' returns (min, max) and needs n >= distribution_free_min_n
    (473 for P = 0.99, gamma = 0.95), otherwise InsufficientData(n, that n).
    n < 5 raises InsufficientData(n, 5); coverage and confidence must lie strictly in (0, 1). Not rounded."""
    # Loop over the coverage and the confidence.
    for name, v in (("coverage", coverage), ("confidence", confidence)):
        # Check whether the value is not strictly between 0 and 1.
        if not (np.isfinite(v) and 0.0 < v < 1.0):
            # If so, stop with an error.
            raise ValueError(f"{name} must be strictly between 0 and 1")
    # Check whether the method is not one of the allowed ones.
    if method not in ("auto", "howe", "exact", "distribution_free"):
        # If so, stop with an error.
        raise ValueError("method must be 'auto', 'howe', 'exact' or 'distribution_free'")
    # Check the values.
    x = _finite_1d(values)
    # Count the readings.
    n = len(x)
    # Check whether there are too few.
    if n < TOL_MIN_N:
        # If so, stop because there is too little data.
        raise InsufficientData(n, TOL_MIN_N)
    # Work out the standard deviation.
    s = sample_standard_deviation(x)
    # Work out the mean.
    mean_value = float(np.mean(x))
    # Work out Howe's factor.
    k_howe = tolerance_factor_howe(n, coverage, confidence)
    # Work out the smallest sample for a distribution-free interval.
    df_min = distribution_free_min_n(coverage, confidence)
    # Work out the normality p-value.
    p = normality_p(x)                                   # n >= 5 here; None when there is no spread
    # Warn if the p-value is below the significance level.
    warning = bool(p is not None and p < NORMALITY_ALPHA)
    # Check whether the distribution-free interval is available.
    df_available = bool(warning and df_min is not None and n >= df_min)

    # Start with no verdict and no reason.
    inside, reason = None, None
    # Check whether the specification is one-sided.
    if is_one_sided:
        # If so, set the reason to one-sided.
        reason = "ONE_SIDED_SPEC"
    # Otherwise, check whether a limit is missing.
    elif lsl is None or usl is None:
        # If so, set the reason to limits missing.
        reason = "SPEC_LIMITS_MISSING"
    # Otherwise, check whether the limits are not valid.
    elif not (np.isfinite(lsl) and np.isfinite(usl)) or usl <= lsl:
        # If so, set the reason to invalid limits.
        reason = "INVALID_SPEC_LIMITS"

    # Check whether the distribution-free method was asked for.
    if method == "distribution_free":
        # Check whether there are too few readings for it.
        if df_min is None or n < df_min:
            # If so, stop because there is too little data.
            raise InsufficientData(n, df_min if df_min is not None else 2_000_000)
        # Use the smallest and largest readings as the interval.
        lower, upper = float(x.min()), float(x.max())
        # Check whether the specification is usable.
        if reason is None:
            # If so, check whether the interval is inside it.
            inside = bool(lower >= lsl and upper <= usl)
        # Return the result of the distribution-free interval.
        return ToleranceResult(n, mean_value, s, None, K_METHOD_DISTRIBUTION_FREE, k_howe, None, lower, upper, lsl, usl, inside,
                               # Add the rest of the values.
                               reason, warning, df_available, False, df_min)

    # Check whether the specification is one-sided with exactly one limit.
    if is_one_sided and ((lsl is None) != (usl is None)):        # the one-sided factor function, never the two-sided one
        # If so, work out the one-sided factor.
        k1 = tolerance_factor_one_sided(n, coverage, confidence)
        # Work out the lower end, if there is a lower limit.
        lower = mean_value - k1 * s if lsl is not None else None
        # Work out the upper end, if there is an upper limit.
        upper = mean_value + k1 * s if usl is not None else None
        # Return the one-sided result.
        return ToleranceResult(n, mean_value, s, k1, K_METHOD_ONE_SIDED, k_howe, None, lower, upper, lsl, usl, None,
                               # Add the reason and the rest of the values.
                               "ONE_SIDED_SPEC", warning, df_available, False, df_min)

    # Start with no fallback to Howe's value.
    fallback = False
    # Start with no exact factor.
    k_exact: float | None = None
    # Work out whether the exact factor is wanted.
    need_exact = method == "exact" or (method == "auto" and n < TOL_EXACT_BELOW_N)
    # Start a block to catch errors.
    try:
        # Work out the exact factor.
        k_exact = tolerance_factor_exact(n, coverage, confidence, budget_seconds)
        # Check whether it is not finite.
        if not np.isfinite(k_exact):
            # If so, stop with an error.
            raise ValueError("non-finite exact factor")
    # If the calculation fails or times out, handle the error.
    except (TimeoutError, RuntimeError, ValueError, FloatingPointError, OverflowError):
        # Forget the exact factor.
        k_exact = None
        # Remember that Howe's value is used instead.
        fallback = need_exact                                      # Howe's value is used instead and the response says so
    # Decide whether to use the exact factor.
    use_exact = need_exact and k_exact is not None
    # Choose the exact or Howe's factor and its name.
    k, k_method = (k_exact, K_METHOD_EXACT) if use_exact else (k_howe, K_METHOD_HOWE)
    # Work out the lower and upper ends.
    lower, upper = mean_value - k * s, mean_value + k * s
    # Check whether the specification is usable.
    if reason is None:
        # If so, check whether the interval is inside it.
        inside = bool(lower >= lsl and upper <= usl)
    # Return the full result.
    return ToleranceResult(n, mean_value, s, k, k_method, k_howe, k_exact, lower, upper, lsl, usl, inside, reason,
                           # Add the warning, the availability and the fallback.
                           warning, df_available, fallback, df_min)


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the prediction interval.
class PredictionResult:
    # Store the number of readings.
    n: int
    # Store the degrees of freedom.
    df: int
    # Store the mean.
    mean: float
    # Store the standard deviation.
    s: float
    # Store the t critical value.
    t_crit: float | None
    # Store the half-width.
    half_width: float | None
    # Store the lower end.
    lower: float | None
    # Store the upper end.
    upper: float | None
    # Store whether the interval is inside the specification.
    inside_spec: bool | None          # lower >= LSL and upper <= USL; null for a one-sided or incomplete specification
    # Store the reason when that is not known.
    reason_code: str | None           # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS | QUANTILE_UNDEFINED when inside_spec is null
    # Store whether the normality check failed.
    normality_warning: bool           # Shapiro-Wilk p < 0.05
    # Store the stability status filled in later.
    stability_gate: str | None        # 'stable' | 'unstable' | 'unknown' (filled by the service from the stability gate)
    # Store the label saying the interval is for one future reading.
    label: str = "single future observation"   # what the band is: one next reading, never a share of product


# Define a function that works out the prediction interval for the next reading.
def prediction_interval(values, confidence: float = 0.95, lsl: float | None = None, usl: float | None = None,
                        # Finish the list of inputs with the one-sided flag and the return type.
                        is_one_sided: bool | None = None) -> PredictionResult:
    # Describe the formula and the warnings.
    """Interval for the NEXT single reading: x_bar +/- t(1 - alpha/2; n - 1) * s * sqrt(1 + 1/n), t from
    scipy.stats.t.ppf(1 - alpha/2, n - 1). It covers one future observation with confidence 1 - alpha; it is not a
    tolerance interval and must not be used to claim a proportion of all future product. s = 0 gives a zero-width band.
    normality_warning = Shapiro-Wilk p < 0.05 (single-observation intervals depend directly on the distribution shape).
    n < 2 raises InsufficientData(n, 2); confidence must lie strictly in (0, 1). Not rounded."""
    # Check whether the confidence is not strictly between 0 and 1.
    if not (np.isfinite(confidence) and 0.0 < confidence < 1.0):
        # If so, stop with an error.
        raise ValueError("confidence must be strictly between 0 and 1")
    # Check the values.
    x = _finite_1d(values)
    # Work out the standard deviation.
    s = sample_standard_deviation(x)                        # n < 2 -> InsufficientData(n, 2)
    # Count the readings.
    n = len(x)
    # Work out the degrees of freedom.
    df = n - 1
    # Work out the mean.
    mean_value = float(np.mean(x))
    # Look up the t critical value.
    t_crit = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df))
    # Work out the normality p-value if there are at least 3 readings.
    p = normality_p(x) if n >= 3 else None
    # Warn if the p-value is below the significance level.
    warning = bool(p is not None and p < NORMALITY_ALPHA)
    # Check whether the t value is not finite.
    if not np.isfinite(t_crit):                                  # a NaN / infinite quantile never reaches the client
        # If so, return a result with no interval and a reason.
        return PredictionResult(n, df, mean_value, s, None, None, None, None, None, "QUANTILE_UNDEFINED", warning, None)
    # Work out the half-width of the interval.
    half = t_crit * s * float(np.sqrt(1.0 + 1.0 / n))
    # Work out the lower and upper ends.
    lower, upper = mean_value - half, mean_value + half

    # Start with no verdict and no reason.
    inside, reason = None, None
    # Check whether the specification is one-sided.
    if is_one_sided:
        # If so, set the reason to one-sided.
        reason = "ONE_SIDED_SPEC"
    # Otherwise, check whether a limit is missing.
    elif lsl is None or usl is None:
        # If so, set the reason to limits missing.
        reason = "SPEC_LIMITS_MISSING"
    # Otherwise, check whether the limits are not valid.
    elif not (np.isfinite(lsl) and np.isfinite(usl)) or usl <= lsl:
        # If so, set the reason to invalid limits.
        reason = "INVALID_SPEC_LIMITS"
    # Otherwise, the limits are usable.
    else:
        # Check whether the interval is inside the specification.
        inside = bool(lower >= lsl and upper <= usl)
    # Return the result.
    return PredictionResult(n, df, mean_value, s, t_crit, half, lower, upper, inside, reason, warning, None)
