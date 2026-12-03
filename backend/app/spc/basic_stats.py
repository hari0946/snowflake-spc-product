"""Basic descriptive statistics. Pure, synchronous, float64, no I/O, no clock."""
import re
import time
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import ndtr

from app.errors import InsufficientData, InvalidInput
from app.spc import constants
from app.spc.advisor import AUTOCORR_MIN_POINTS, lag1_autocorr, normality_p


def mean(values) -> float:
    """Arithmetic mean x_bar = (sum x_i) / n of the included, non-null readings. No weighting.
    Computed in float64 at full precision (display rounding is separate).
    n = 0 raises InsufficientData(0, 1)."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1:
        raise ValueError("values must be 1-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    if len(x) == 0:
        raise InsufficientData(0, 1)
    return float(np.sum(x)) / len(x)


def _numeric_1d(values) -> np.ndarray:
    """float64 copy of the readings; a non-numeric entry raises InvalidInput (400) naming the first bad index."""
    if not isinstance(values, np.ndarray) or values.dtype == object:
        for i, v in enumerate(values):
            if isinstance(v, (list, tuple, np.ndarray)):
                continue                                                            # shape errors are reported by the 1-D check
            if v is None or isinstance(v, (bool, str, bytes)) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise InvalidInput(f"value at index {i} is not a number", index=i)
    try:
        return np.array(values, dtype="float64")                                    # a copy: the caller's data is never touched
    except (TypeError, ValueError):
        for i, v in enumerate(values):
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise InvalidInput(f"value at index {i} is not a number", index=i)
        raise InvalidInput("values are not numeric")


def median_is_interpolated(values) -> bool:
    """True when the median is the midpoint of two different middle readings (a value never measured)."""
    s = np.sort(np.array(values, dtype="float64"))
    n = len(s)
    return n % 2 == 0 and n > 0 and bool(s[n // 2 - 1] != s[n // 2])


def median(values) -> float:
    """Median of the n readings: sort ascending; odd n -> x_((n+1)/2); even n -> (x_(n/2) + x_(n/2+1)) / 2.
    Equals the 50th percentile with linear interpolation (Hyndman-Fan type 7). float64, not rounded.
    n = 0 raises InsufficientData(0, 1). Non-numeric entries raise InvalidInput naming the first bad index."""
    x = _numeric_1d(values)
    if x.ndim != 1:
        raise ValueError("values must be 1-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    n = len(x)
    if n == 0:
        raise InsufficientData(0, 1)
    s = np.sort(x)                                                                  # sorts the copy, never the caller's array
    mid = n // 2                        # 0-based index of x_(n/2 + 1) for even n, x_((n+1)/2) for odd n
    value = float(s[mid]) if n % 2 == 1 else (float(s[mid - 1]) + float(s[mid])) / 2.0
    return value


TIE_RULE = "smallest"


@dataclass(frozen=True)
class ModeResult:
    n: int
    modes: list[float]          # every value with the maximum count, ascending; [] when every value occurs once
    mode_count: int             # 0 when there is no mode
    mode_share: float           # mode_count / n; 0.0 when there is no mode
    n_distinct: int
    is_multimodal: bool
    display_mode: float | None  # product convention: the smallest tied value (TIE_RULE); null when no mode
    resolution_applied: bool    # False when RESOLUTION was null / not positive: exact values were grouped
    ties_truncated: bool = False  # True when more than MODE_TIE_CAP values tie and `modes` was cut to the first MODE_TIE_CAP


def _round_to_resolution(x: np.ndarray, resolution: float) -> np.ndarray:
    """Round each reading to the nearest multiple of `resolution`, exact halves away from zero (half up).
    Steps are rounded to 9 decimals first so 0.15 / 0.1 (= 1.4999999999999998) counts as the half it is, and the
    result is cleaned to the resolution's decimals so 0.30000000000000004 groups with 0.3."""
    steps = np.round(x / resolution, 9)
    rounded = np.sign(steps) * np.floor(np.abs(steps) + 0.5)
    decimals = max(0, -Decimal(repr(float(resolution))).as_tuple().exponent)
    return np.round(rounded * resolution, decimals) + 0.0      # + 0.0 turns -0.0 into 0.0


MODE_TIE_CAP = 50


def mode(values, resolution: float | None = None) -> ModeResult:
    """Most frequent value(s). Readings are grouped after rounding to `resolution` (DIM_PARAMETER.RESOLUTION);
    a null or non-positive resolution means exact values are grouped. mode = every value with the maximum count,
    sorted ascending. If every value occurs once there is no mode (modes = [], not an error).
    More than MODE_TIE_CAP tied values are cut to the first MODE_TIE_CAP with ties_truncated = True.
    n = 0 raises InsufficientData(0, 1); non-numeric entries raise InvalidInput (400) naming the first bad index."""
    x = _numeric_1d(values)
    if x.ndim != 1:
        raise ValueError("values must be 1-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    n = len(x)
    if n == 0:
        raise InsufficientData(0, 1)
    applied = resolution is not None and bool(np.isfinite(resolution)) and resolution > 0
    grouped = _round_to_resolution(x, float(resolution)) if applied else x + 0.0
    distinct, counts = np.unique(grouped, return_counts=True)
    top = int(counts.max())
    if top == 1:
        return ModeResult(n, [], 0, 0.0, len(distinct), False, None, applied)
    tied = distinct[counts == top]
    modes = [float(v) for v in tied[:MODE_TIE_CAP]]
    return ModeResult(n, modes, top, top / n, len(distinct), len(tied) > 1, modes[0], applied, len(tied) > MODE_TIE_CAP)


RANGE_MAX_SUBGROUP = 10     # above this a subgroup range is flagged range_not_recommended (use S)
COARSE_RANGE_HINT = "resolution too coarse"
COARSE_RANGE_SHARE = 0.25   # hint when MORE than this share of the subgroup ranges is exactly 0


@dataclass(frozen=True)
class RangeGroup:
    subgroup_id: int | None
    n: int
    range: float
    min: float
    max: float


@dataclass(frozen=True)
class RangeResult:
    groups: list[RangeGroup]
    n_skipped: int          # subgroups with a single reading: they have no range and are left out
    hint: str | None


def _finite_1d(values) -> np.ndarray:
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1:
        raise ValueError("values must be 1-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    return x


def _group(x: np.ndarray, subgroup_id: int | None) -> tuple[RangeGroup, bool]:
    """(group, range_is_exactly_zero). min, max and range are not rounded."""
    lo, hi = float(x.min()), float(x.max())
    return RangeGroup(subgroup_id, len(x), hi - lo, lo, hi), hi == lo


def range_stat(values) -> RangeGroup:
    """R = x_max - x_min of one set of readings (R >= 0). Needs n >= 2, else InsufficientData(n, 2).
    For a subgroup the result is meaningful for n between 2 and about 10; above that use S."""
    x = _finite_1d(values)
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    return _group(x, None)[0]


def ranges_by_subgroup(values, keys) -> RangeResult:
    """Range of every subgroup, in order of first appearance (subgroup_id = 1-based position of the subgroup,
    skipped subgroups keep their number). Subgroups with one reading are omitted and counted in n_skipped.
    Readings whose key is missing are not part of any subgroup. hint = 'resolution too coarse' when more than 25 %
    of the reported subgroup ranges are exactly 0."""
    x = _finite_1d(values)
    k = pd.Series(list(keys), dtype=object)
    if len(k) != len(x):
        raise ValueError("keys must have one entry per value")
    groups: list[RangeGroup] = []
    zeros = skipped = 0
    for i, (_, idx) in enumerate(pd.Series(range(len(x))).groupby(k, sort=False).groups.items(), start=1):
        part = x[np.asarray(idx)]
        if len(part) < 2:
            skipped += 1
            continue
        g, is_zero = _group(part, i)
        groups.append(g)
        zeros += is_zero
    hint = COARSE_RANGE_HINT if groups and zeros / len(groups) > COARSE_RANGE_SHARE else None
    return RangeResult(groups, skipped, hint)


def sample_variance(values) -> float:
    """s^2 = sum (x_i - x_bar)^2 / (n - 1), n - 1 degrees of freedom. Units: the square of the parameter's unit.
    The data are centred first and numpy.var(ddof=1) is used on float64, so a large offset with a tiny spread
    does not lose precision the way a naive sum of squares does. Not rounded. n < 2 raises InsufficientData(n, 2)."""
    x = _finite_1d(values)
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    return _variance(x)


def _variance(x: np.ndarray) -> float:
    """Centred numpy variance (ddof=1). When the spread is tiny against the level (relative spread < 1e-6, where float64
    inputs alone carry a relative error in the deviations), the shortest decimal form of each reading is taken as the
    true value and the sum of squares is done exactly with Decimal."""
    with np.errstate(over="ignore", invalid="ignore"):                              # an overflowing square gives inf, not a crash
        m = float(np.mean(x))
        v = float(np.var(x - m, ddof=1))
    if not np.isfinite(v):
        return float("inf")
    if m != 0.0 and len(x) <= 100_000 and np.sqrt(v) / abs(m) < 1e-6:
        d = [Decimal(repr(float(t))) for t in x]
        mu = sum(d) / len(d)
        return float(sum((t - mu) ** 2 for t in d) / (len(d) - 1))
    return v


_SIMPLE_UNIT = re.compile(r"^[A-Za-z%°µμΩΩ]+$")


def square_unit(uom: str | None) -> str:
    """Text for the squared unit: 'mm' -> 'mm²', anything compound is bracketed ('m/s' -> '(m/s)²').
    Purely mechanical (no unit algebra). Empty or missing unit -> ''."""
    u = (uom or "").strip()
    if not u:
        return ""
    return f"{u}²" if _SIMPLE_UNIT.match(u) else f"({u})²"


LOW_CONFIDENCE_N = 30   # n below this -> low_confidence


def sample_standard_deviation(values) -> float:
    """s = sqrt( sum (x_i - x_bar)^2 / (n - 1) ). NOT divided by c4: the product convention is that overall sigma
    is the plain s (AIAG Pp/Ppk). Centred first, float64, not rounded. n < 2 raises InsufficientData(n, 2)."""
    x = _finite_1d(values)
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    return float(np.sqrt(_variance(x)))


@dataclass(frozen=True)
class StdDevResult:
    n: int
    s: float
    six_s: float
    tolerance: float | None
    tolerance_reason_code: str | None          # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS
    six_s_over_tolerance: float | None
    six_s_over_tolerance_reason_code: str | None
    low_confidence: bool
    unbiased: float                            # s / c4(n), exact c4 formula (any n >= 2)


def standard_deviation_summary(values, lsl: float | None, usl: float | None, is_one_sided: bool | None) -> StdDevResult:
    """s, 6s, the specification width USL - LSL and 6s / (USL - LSL). The tolerance and the ratio are null (with a
    reason) for a one-sided specification, a missing limit, or USL <= LSL. s = 0 gives six_s = 0 and a null ratio with reason ZERO_VARIANCE."""
    s = sample_standard_deviation(values)
    n = len(np.asarray(values))
    tol, reason = None, None
    if is_one_sided:
        reason = "ONE_SIDED_SPEC"
    elif lsl is None or usl is None:
        reason = "SPEC_LIMITS_MISSING"
    elif not (np.isfinite(lsl) and np.isfinite(usl)) or usl <= lsl:
        reason = "INVALID_SPEC_LIMITS"
    else:
        tol = float(usl) - float(lsl)
    six_s = 6.0 * s
    ratio, ratio_reason = (None if tol is None else six_s / tol), reason
    if s == 0.0:                                                     # every dependent ratio is null, never 0, Infinity or a division error
        ratio, ratio_reason = None, "ZERO_VARIANCE"
    return StdDevResult(n, s, six_s, tol, reason, ratio, ratio_reason, n < LOW_CONFIDENCE_N, s / constants.c4_exact(n))


@dataclass(frozen=True)
class PopulationResult:
    n: int
    variance_pop: float
    stddev_pop: float
    variance_sample: float | None      # s^2; undefined (None) for n = 1
    variance_sample_reason_code: str | None
    basis: str = "population"          # always 'population': a client can never mistake it for the sample value
    hint: str | None = None            # 'single reading' when N = 1


def population_variance_and_standard_deviation(values) -> PopulationResult:
    """sigma^2 = sum (x_i - mu)^2 / N and sigma = sqrt(sigma^2), mu = mean of all N items (divisor N).
    Relation to the sample form: sigma^2 = s^2 (N - 1) / N. N = 1 gives 0. Centred first, float64, not rounded.
    N = 0 raises InsufficientData(0, 1).
    NEVER use stddev_pop for control limits or capability: estimate_sigma() has no 'population' method by design."""
    x = _finite_1d(values)
    n = len(x)
    if n == 0:
        raise InsufficientData(0, 1)
    centred = x - np.mean(x)
    var_pop = float(np.var(centred, ddof=0))
    var_sample = float(np.var(centred, ddof=1)) if n >= 2 else None
    return PopulationResult(n, var_pop, float(np.sqrt(var_pop)), var_sample, None if n >= 2 else "N_TOO_SMALL",
                            "population", "single reading" if n == 1 else None)


INDEPENDENCE_R1_LIMIT = 0.5
INDEPENDENCE_MIN_N = 10   # smallest n for which the lag-1 autocorrelation is reported
INDEPENDENCE_TWO_SIDED_N = AUTOCORR_MIN_POINTS   # from here |r1| > 0.5 warns; between the two only r1 > 0.5 (a trend) warns


def _independence_warning(n: int, r1: float | None, limit: float = INDEPENDENCE_R1_LIMIT) -> bool:
    if r1 is None or n < INDEPENDENCE_MIN_N:
        return False
    return abs(r1) > limit if n >= INDEPENDENCE_TWO_SIDED_N else r1 > limit


@dataclass(frozen=True)
class SemResult:
    n: int
    s: float
    sem: float
    r1: float | None
    r1_reason_code: str | None       # AUTOCORR_NOT_ASSESSED (n < 3) | N_TOO_SMALL (n < 10) | ZERO_VARIANCE
    independence_warning: bool
    hint: str | None = None          # 'zero spread' when s = 0


def standard_error_of_the_mean(values, r1_limit: float = INDEPENDENCE_R1_LIMIT) -> SemResult:
    """SEM = s / sqrt(n), s = sample standard deviation (divisor n - 1). Valid as stated only for independent
    readings: r1 (lag-1 autocorrelation, time-ordered readings, only for n >= 30) is reported and
    independence_warning = n >= 30 and |r1| > 0.5. The SEM is never inflated for autocorrelation.
    r1_limit is the warning threshold (APP_CONFIG.AUTOCORR_R1_LIMIT, passed in by the service); it never changes the SEM.
    n < 2 raises InsufficientData(n, 2); n < 3 skips the autocorrelation with reason AUTOCORR_NOT_ASSESSED. Not rounded."""
    x = _finite_1d(values)
    s = sample_standard_deviation(x)                 # n < 2 -> InsufficientData(n, 2)
    n = len(x)
    if n < 3:
        r1, reason = None, "AUTOCORR_NOT_ASSESSED"
    elif n < INDEPENDENCE_MIN_N:
        r1, reason = None, "N_TOO_SMALL"
    else:
        r1 = lag1_autocorr(x)
        reason = None if r1 is not None else "ZERO_VARIANCE"
    warning = _independence_warning(n, r1, r1_limit)
    return SemResult(n, s, s / float(np.sqrt(n)), r1, reason, bool(warning), "zero spread" if s == 0.0 else None)


# Units of interval-scale quantities (no true zero): a coefficient of variation is meaningless for them.
INTERVAL_SCALE_UNITS = frozenset({"\u00b0c", "\u00b0f", "degc", "degf", "deg c", "deg f", "celsius", "fahrenheit"})
CV_MEAN_FLOOR = 1e-12
SCALE_UNKNOWN_HINT = "scale type unknown"


@dataclass(frozen=True)
class CvResult:
    n: int
    mean: float
    s: float
    cv: float | None
    cv_pct: float | None
    reason_code: str | None      # NOT_RATIO_SCALE | MEAN_NEAR_ZERO | NON_POSITIVE_DATA
    hint: str | None = None      # 'scale type unknown' when the parameter has no unit


def coefficient_of_variation(values, resolution: float | None = None, uom: str | None = None) -> CvResult:
    """CV = s / |x_bar| as a ratio and as a percentage (x100). Only defined for ratio-scale, strictly positive data.
    cv and cv_pct are null (never a huge number) with the first reason that applies, checked in this order:
      NOT_RATIO_SCALE   the unit is an interval-scale unit (INTERVAL_SCALE_UNITS, e.g. degC)
      MEAN_NEAR_ZERO    |x_bar| < 1e-12, or |x_bar| < RESOLUTION when a positive RESOLUTION is given
      NON_POSITIVE_DATA any reading <= 0
    s = 0 gives CV 0. Not rounded. n < 2 raises InsufficientData(n, 2)."""
    x = _finite_1d(values)
    s = sample_standard_deviation(x)                      # n < 2 -> InsufficientData(n, 2)
    mean_value = float(np.mean(x))
    reason = None
    if (uom or "").strip().casefold() in INTERVAL_SCALE_UNITS:
        reason = "NOT_RATIO_SCALE"
    elif abs(mean_value) <= CV_MEAN_FLOOR or (resolution is not None and resolution > 0 and abs(mean_value) < resolution):
        reason = "MEAN_NEAR_ZERO"
    elif bool(np.any(x <= 0)):
        reason = "NON_POSITIVE_DATA"
    hint = SCALE_UNKNOWN_HINT if not (uom or "").strip() else None
    if reason is not None:
        return CvResult(len(x), mean_value, s, None, None, reason, hint)
    cv = s / abs(mean_value)
    return CvResult(len(x), mean_value, s, cv, cv * 100.0, None, hint)


SKEW_MIN_N_FOR_JUDGEMENT = 30
SKEW_HINT = "too few readings to judge shape"


@dataclass(frozen=True)
class SkewResult:
    n: int
    skewness: float | None             # G1; null when s = 0
    std_error: float | None            # approximate SE of G1; null together with skewness
    classification: str | None         # 'symmetric' | 'moderate' | 'strong'; null when n < 30 or skewness is null
    hint: str | None                   # SKEW_HINT when n < 30
    reason_code: str | None            # ZERO_VARIANCE when skewness is null
    max_abs_z: float | None = None     # max |x_i - x_bar| / s: one gross outlier dominates the cubed term


def classify_skewness(g1: float) -> str:
    """|G1| < 0.5 symmetric; 0.5 <= |G1| <= 1 moderate; |G1| > 1 strong."""
    a = abs(g1)
    return "symmetric" if a < 0.5 else "moderate" if a <= 1.0 else "strong"


def skewness(values) -> SkewResult:
    """Adjusted Fisher-Pearson sample skewness (Excel SKEW, Minitab):
        G1 = n / ((n - 1)(n - 2)) * sum ((x_i - x_bar) / s)^3,  s = sample standard deviation (divisor n - 1)
    with the approximate standard error SE = sqrt(6 n (n - 1) / ((n - 2)(n + 1)(n + 3))).
    Classification (n >= 30 only): |G1| < 0.5 symmetric, 0.5 <= |G1| <= 1 moderate, |G1| > 1 strong.
    n < 3 raises InsufficientData(n, 3). s = 0 gives skewness null with reason ZERO_VARIANCE. Not rounded."""
    x = _finite_1d(values)
    n = len(x)
    if n < 3:
        raise InsufficientData(n, 3)
    hint = SKEW_HINT if n < SKEW_MIN_N_FOR_JUDGEMENT else None
    s = sample_standard_deviation(x)
    if not np.isfinite(s):
        return SkewResult(n, None, None, None, hint, "OVERFLOW")
    if s == 0.0:
        return SkewResult(n, None, None, None, hint, "ZERO_VARIANCE")
    z = (x - np.mean(x)) / s                                # s: the sample s (divisor n - 1), never the population s
    g1 = n / ((n - 1) * (n - 2)) * float(np.sum(z ** 3)) + 0.0
    se = float(np.sqrt(6.0 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3))))
    classification = classify_skewness(g1) if n >= SKEW_MIN_N_FOR_JUDGEMENT else None
    return SkewResult(n, g1, se, classification, hint, None, float(np.max(np.abs(z))))


KURT_MIN_N_FOR_JUDGEMENT = SKEW_MIN_N_FOR_JUDGEMENT   # the same n < 30 rule as skewness
KURT_HINT = SKEW_HINT


@dataclass(frozen=True)
class KurtResult:
    n: int
    excess_kurtosis: float | None     # G2; null when s = 0
    classification: str | None        # 'light' | 'normal' | 'heavy'; null when n < 50 or G2 is null
    max_abs_z: float | None           # max |x_i - x_bar| / s: one gross outlier dominates the fourth power
    reason_code: str | None           # ZERO_VARIANCE | OVERFLOW when excess_kurtosis is null
    hint: str | None = None           # 'too few readings to judge shape' when n < 30


def classify_kurtosis(g2: float) -> str:
    """heavy when G2 > 1, light when G2 < -1, otherwise normal."""
    return "heavy" if g2 > 1.0 else "light" if g2 < -1.0 else "normal"


def excess_kurtosis(values) -> KurtResult:
    """Sample excess kurtosis (Excel KURT, Minitab):
        G2 = n(n + 1) / ((n - 1)(n - 2)(n - 3)) * sum ((x_i - x_bar) / s)^4  -  3 (n - 1)^2 / ((n - 2)(n - 3))
    with s the sample standard deviation (divisor n - 1). Normal data give 0.
    n < 4 raises InsufficientData(n, 4). s = 0 gives null with reason ZERO_VARIANCE; readings so large that the squares or
    the fourth power overflow give null with reason OVERFLOW. Classification only for n >= 30 (hint below that).
    max_abs_z is returned beside G2. Not rounded."""
    x = _finite_1d(values)
    n = len(x)
    if n < 4:
        raise InsufficientData(n, 4)
    hint = KURT_HINT if n < KURT_MIN_N_FOR_JUDGEMENT else None
    s = sample_standard_deviation(x)
    if not np.isfinite(s):
        return KurtResult(n, None, None, None, "OVERFLOW", hint)
    if s == 0.0:
        return KurtResult(n, None, None, None, "ZERO_VARIANCE", hint)
    with np.errstate(over="ignore", invalid="ignore"):
        z = (x - np.mean(x)) / s
        g2 = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * float(np.sum(z ** 4))
              - 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))) + 0.0
    if not np.isfinite(g2):
        return KurtResult(n, None, None, None, "OVERFLOW", hint)
    classification = classify_kurtosis(g2) if n >= KURT_MIN_N_FOR_JUDGEMENT else None
    return KurtResult(n, g2, classification, float(np.max(np.abs(z))), None, hint)


PERCENTILE_METHOD = "linear_type7"


@dataclass(frozen=True)
class PercentilePoint:
    p: float
    value: float
    is_extrapolation_risk: bool


@dataclass(frozen=True)
class PercentileResult:
    n: int
    method: str
    values: list[PercentilePoint]      # in the order the p values were given


def percentile(values, ps) -> PercentileResult:
    """Percentiles by linear interpolation, Hyndman-Fan type 7 (Excel PERCENTILE.INC, numpy 'linear'): the product-wide
    method. For p in [0, 100] and sorted readings x_(1) <= ... <= x_(n):
        h = (n - 1) p / 100 + 1;   P = x_(floor h) + (h - floor h) (x_(floor h + 1) - x_(floor h)).
    p = 0 is the minimum, p = 100 the maximum. is_extrapolation_risk = p < 100/(n - 1) or p > 100 - 100/(n - 1):
    the percentile lies between the two lowest (or highest) readings only.
    n < 2 raises InsufficientData(n, 2); p outside [0, 100] (or not finite) raises ValueError. Not rounded."""
    x = np.sort(_finite_1d(values))
    n = len(x)
    if n < 2:
        raise InsufficientData(n, 2)
    p_list = [float(p) for p in (ps if np.ndim(ps) else [ps])]
    if not p_list:
        raise ValueError("at least one percentile is required")
    if any((not np.isfinite(p)) or p < 0.0 or p > 100.0 for p in p_list):
        raise ValueError("p must be a finite number in [0, 100]")
    edge = 100.0 / (n - 1)
    points = []
    for p in p_list:
        h = (n - 1) * p / 100.0 + 1.0           # 1-based position
        lo = min(int(np.floor(h)), n)             # x_(floor h); p = 100 gives h = n
        frac = h - lo
        value = float(x[lo - 1]) if lo >= n else float(x[lo - 1]) + frac * (float(x[lo]) - float(x[lo - 1]))
        points.append(PercentilePoint(p, value, bool(p < edge or p > 100.0 - edge)))
    return PercentileResult(n, PERCENTILE_METHOD, points)


IQR_TO_SIGMA = 1.349   # for normal data sigma ~ IQR / 1.349


@dataclass(frozen=True)
class QuartileResult:
    n: int
    q1: float
    median: float
    q3: float
    iqr: float
    robust_sigma_iqr: float | None     # IQR / 1.349; null when the IQR is 0 (never reported as 0)
    method: str
    iqr_zero: bool = False             # callers (fences, bin width) must fall back instead of dividing by the IQR
    robust_sigma_reason_code: str | None = None   # IQR_ZERO when robust_sigma_iqr is null


def quartiles_and_iqr(values) -> QuartileResult:
    """Q1 = 25th and Q3 = 75th percentile by linear interpolation (Hyndman-Fan type 7, position (n - 1)p/100 + 1),
    the median is the 50th; IQR = Q3 - Q1 >= 0; robust sigma = IQR / 1.349 (normal data). IQR = 0 is valid (more than
    half the readings identical): robust sigma is then null with reason IQR_ZERO and iqr_zero is true. n < 4 raises InsufficientData(n, 4). Not rounded."""
    x = _finite_1d(values)
    if len(x) < 4:
        raise InsufficientData(len(x), 4)
    q1, med, q3 = (pt.value for pt in percentile(x, [25.0, 50.0, 75.0]).values)
    iqr = q3 - q1
    if iqr == 0.0:
        return QuartileResult(len(x), q1, med, q3, 0.0, None, PERCENTILE_METHOD, True, "IQR_ZERO")
    return QuartileResult(len(x), q1, med, q3, iqr, iqr / IQR_TO_SIGMA, PERCENTILE_METHOD)


MAD_TO_SIGMA = 1.0 / float(stats.norm.ppf(0.75))   # 1 / Phi^-1(0.75) = 1.482602...: consistent for normal data


@dataclass(frozen=True)
class MadResult:
    n: int
    median: float
    mad: float
    robust_sigma: float
    s: float
    ratio_s_to_robust: float | None      # s / robust_sigma; null when MAD = 0
    reason_code: str | None = None       # MAD_ZERO when the ratio is null


def _midpoint_median(x: np.ndarray) -> float:
    """Median with the midpoint rule for even n, unrounded."""
    sx = np.sort(x)
    n = len(sx)
    return float(sx[n // 2]) if n % 2 == 1 else (float(sx[n // 2 - 1]) + float(sx[n // 2])) / 2.0


def median_absolute_deviation_mad(values) -> MadResult:
    """MAD = median(|x_i - median(x)|) and robust sigma = 1.4826 x MAD; both medians use the midpoint rule for even n.
    ratio_s_to_robust = s / robust sigma. MAD = 0 (at least half the readings equal the median) gives robust sigma 0
    and a null ratio; the modified z-score then has to use its mean-absolute-deviation form (that function's job).
    n < 4 raises InsufficientData(n, 4). Not rounded."""
    x = _finite_1d(values)
    if len(x) < 4:
        raise InsufficientData(len(x), 4)
    med = _midpoint_median(x)
    mad = _midpoint_median(np.abs(x - med))
    robust = MAD_TO_SIGMA * mad
    s = sample_standard_deviation(x)
    if mad == 0.0:
        return MadResult(len(x), med, mad, robust, s, None, "MAD_ZERO")
    return MadResult(len(x), med, mad, robust, s, s / robust)


def z_score(x, mean: float, sigma: float):
    """z = (x - mean) / sigma for one reading (float) or many (list). The mean and sigma must come from a declared
    reference set: 'baseline' (frozen limits: the only mode allowed for judging new readings) or 'descriptive'
    (mean and s of the same window, the reading itself included: never use it to test for outliers, a reading cannot
    exceed (n - 1) / sqrt(n) standard deviations of its own sample, 2.846 for n = 10).
    sigma = 0 gives None (ZERO_VARIANCE), never an infinity. Not rounded."""
    sigma = float(sigma)
    if isinstance(x, (str, bytes, bool)) or x is None:
        raise InvalidInput("the reading is not a number", index=0)
    arr = _numeric_1d(x) if np.ndim(x) else np.asarray(_numeric_1d([x])[0])             # a string / None reading -> 400 naming its index
    if not np.all(np.isfinite(arr)) or not np.isfinite(mean) or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("x, mean and sigma must be finite and sigma >= 0")
    if sigma == 0.0:
        return None if arr.ndim == 0 else [None] * arr.size
    z = (arr - float(mean)) / sigma + 0.0
    return float(z) if arr.ndim == 0 else [float(v) for v in z]


def descriptive_reference(values) -> tuple[float, float]:
    """(mean, s) of the window itself, for 'descriptive' z-scores. n < 2 raises InsufficientData(n, 2)."""
    x = _finite_1d(values)
    s = sample_standard_deviation(x)
    return float(np.mean(x)), s


MR_COARSE_SHARE = 0.5   # hint when MORE than this share of the moving ranges is exactly 0


@dataclass(frozen=True)
class MovingRangeResult:
    n: int
    n_mr: int                    # n - 1
    mr: list[float | None]       # one entry per reading, in the given order; the first reading has no moving range
    mr_bar: float
    sigma_mr: float              # MR_bar / d2(2), d2(2) = 2 / sqrt(pi) = 1.128379
    hint: str | None             # 'resolution too coarse' when more than half the MRs are 0
    n_gaps: int = 0              # consecutive pairs that straddle a break event: no MR is formed across them


def moving_range(values, segments=None) -> MovingRangeResult:
    """Moving ranges of consecutive individual readings, in the order given (span 2):
        MR_i = |x_i - x_(i-1)| for i = 2..n;   MR_bar = sum MR_i / (n - 1);   sigma_hat = MR_bar / d2(2).
    The caller passes ONE stream in time order (ties broken by MEASUREMENT_ID); streams are never mixed in one diff.
    `segments` (one label per reading, e.g. the number of break events before it): an MR is formed only between readings
    of the same segment, never across a changeover / tool change; those pairs are counted in n_gaps and plotted as None.
    n < 2 (or no pair left inside a segment) raises InsufficientData. Not rounded."""
    x = _finite_1d(values)
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    diffs = np.abs(np.diff(x))
    if segments is None:
        valid = np.ones(len(diffs), dtype=bool)
    else:
        seg = np.asarray(list(segments))
        if len(seg) != len(x):
            raise ValueError("segments must have one entry per value")
        valid = seg[1:] == seg[:-1]
    n_valid = int(valid.sum())
    if n_valid == 0:
        raise InsufficientData(1, 2)
    mrs = diffs[valid]
    mr_bar = float(np.sum(mrs)) / n_valid
    zeros = int(np.sum(mrs == 0.0))
    hint = COARSE_RANGE_HINT if zeros / n_valid > MR_COARSE_SHARE else None
    points = [None] + [float(d) if ok else None for d, ok in zip(diffs, valid)]
    return MovingRangeResult(len(x), n_valid, points, mr_bar, mr_bar / constants.d2(2), hint, int((~valid).sum()))


def split_by_key(values, keys) -> list[np.ndarray]:
    """Group readings by subgroup key, in order of first appearance. Readings with a missing key are left out."""
    x = _finite_1d(values)
    k = pd.Series(list(keys), dtype=object)
    if len(k) != len(x):
        raise ValueError("keys must have one entry per value")
    return [x[np.asarray(idx)] for idx in pd.Series(range(len(x))).groupby(k, sort=False).groups.values()]


@dataclass(frozen=True)
class PooledResult:
    k: int                    # subgroups that contribute (n_i >= 2)
    df: int                   # nu = sum (n_i - 1)
    s_pooled: float
    c4: float                 # c4(nu + 1), exact formula for any nu
    sigma_unbiased: float     # s_p / c4(nu + 1)
    n_subgroups_skipped: int  # subgroups of size 1: they contribute nothing
    reason_code: str | None = None   # ZERO_VARIANCE when every subgroup variance is 0 (s_p = sigma-hat = 0)


def pooled_standard_deviation(subgroups) -> PooledResult:
    """s_p = sqrt( sum (n_i - 1) s_i^2 / sum (n_i - 1) ), sums over subgroups with n_i >= 2 (the s_i are never averaged
    directly). Degrees of freedom nu = sum (n_i - 1); unbiased sigma = s_p / c4(nu + 1). Subgroups of size 1 are skipped
    and counted. nu = 0 raises InsufficientData(largest subgroup size, 2). Not rounded."""
    groups = [_finite_1d(g) for g in subgroups]
    usable = [g for g in groups if len(g) >= 2]
    nu = sum(len(g) - 1 for g in usable)
    if nu == 0:
        raise InsufficientData(max((len(g) for g in groups), default=0), 2)
    # (n_i - 1) s_i^2 = sum of squared deviations within the subgroup: computed on centred data
    ss = sum(float(np.sum((g - np.mean(g)) ** 2)) for g in usable)
    s_p = float(np.sqrt(ss / nu))
    c4 = constants.c4_exact(nu + 1)
    return PooledResult(len(usable), nu, s_p, c4, s_p / c4, len(groups) - len(usable), "ZERO_VARIANCE" if ss == 0.0 else None)


@dataclass(frozen=True)
class GrandMeanResult:
    k: int                          # subgroups, subgroups of size 1 included
    n_total: int                    # readings in all included subgroups
    grand_mean: float               # sum n_i x_bar_i / sum n_i
    unweighted_mean_of_means: float # mean of the x_bar_i, shown for contrast
    n_subgroups_dropped: int = 0    # subgroups left out because their mean was NaN / Inf (their weight goes with them)


def weighted_grand_mean_of_summaries(means, sizes) -> GrandMeanResult:
    """x_double_bar = sum n_i x_bar_i / sum n_i from subgroup means and sizes (a payload of summaries).
    A size that is not a whole number >= 1 raises InvalidInput (400) naming its index: never a zero division or a
    negative weight. A subgroup whose mean is NaN / Inf is dropped together with its weight and counted.
    No subgroup left raises InsufficientData(0, 1). Not rounded."""
    m = list(means)
    n = list(sizes)
    if len(m) != len(n):
        raise InvalidInput("means and sizes must have one entry each")
    for i, size in enumerate(n):
        ok = (not isinstance(size, (bool, str)) and size is not None and np.isfinite(size) and float(size) >= 1
              and float(size) == int(size))
        if not ok:
            raise InvalidInput(f"subgroup size at index {i} must be a whole number >= 1", index=i)
    mv = np.array(_numeric_1d(m)) if len(m) else np.array([], dtype="float64")
    sv = np.array([int(v) for v in n], dtype="float64")
    keep = np.isfinite(mv)
    dropped = int((~keep).sum())
    mv, sv = mv[keep], sv[keep]
    if len(mv) == 0:
        raise InsufficientData(0, 1)
    return GrandMeanResult(len(mv), int(sv.sum()), float(np.sum(sv * mv)) / float(sv.sum()), float(np.mean(mv)), dropped)


def weighted_grand_mean(subgroups) -> GrandMeanResult:
    """x_double_bar = sum n_i x_bar_i / sum n_i for subgroups of unequal size; identical to the mean of all the individual
    readings in the included subgroups. Subgroups of size 1 are included. Also returns the unweighted mean of the subgroup
    means. n_total = 0 raises InsufficientData(0, 1). Not rounded."""
    groups = [_finite_1d(g) for g in subgroups]
    groups = [g for g in groups if len(g) > 0]
    n_total = sum(len(g) for g in groups)
    if n_total == 0:
        raise InsufficientData(0, 1)
    sizes = np.array([len(g) for g in groups], dtype="float64")
    means = np.array([float(np.mean(g)) for g in groups], dtype="float64")
    return GrandMeanResult(len(groups), n_total, float(np.sum(sizes * means)) / n_total, float(np.mean(means)))


@dataclass(frozen=True)
class MeanCiResult:
    n: int
    df: int
    mean: float
    s: float
    t_crit: float | None
    half_width: float | None
    lower: float | None
    upper: float | None
    target: float | None
    target_inside: bool | None        # lower <= target <= upper; null without a target
    independence_warning: bool        # n >= 30 and |r1| > 0.5: the interval is too narrow for autocorrelated data
    note: str | None = None           # 'zero spread: zero-width interval' when s = 0
    reason_code: str | None = None    # QUANTILE_UNDEFINED when the t quantile is NaN / infinite (the interval is then null)


CI_ZERO_SPREAD_NOTE = "zero spread: the interval has zero width"


def confidence_interval_for_the_mean(values, confidence: float = 0.95, target: float | None = None,
                                     r1_limit: float = INDEPENDENCE_R1_LIMIT) -> MeanCiResult:
    """Two-sided t interval x_bar +/- t(1 - alpha/2; n - 1) * s / sqrt(n), confidence 1 - alpha, s with divisor n - 1,
    t from scipy.stats.t.ppf(1 - alpha/2, df = n - 1). Valid for independent readings: independence_warning uses the
    same rule as the SEM (n >= 30 and |lag-1 autocorrelation| > 0.5); the interval is never widened.
    s = 0 gives a zero-width interval. n < 2 raises InsufficientData(n, 2); confidence must lie strictly in (0, 1)."""
    if not (0.0 < confidence < 1.0) or not np.isfinite(confidence):
        raise ValueError("confidence must be strictly between 0 and 1")
    x = _finite_1d(values)
    s = sample_standard_deviation(x)                      # n < 2 -> InsufficientData(n, 2)
    n = len(x)
    df = n - 1
    mean_value = float(np.mean(x))
    t_crit = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df))
    r1 = lag1_autocorr(x) if n >= INDEPENDENCE_MIN_N else None
    warning = bool(_independence_warning(n, r1, r1_limit))
    if not np.isfinite(t_crit):                                        # a NaN / infinite quantile never reaches the client
        return MeanCiResult(n, df, mean_value, s, None, None, None, None, target, None, warning, None, "QUANTILE_UNDEFINED")
    half = t_crit * s / float(np.sqrt(n))
    lower, upper = mean_value - half, mean_value + half
    inside = None if target is None else bool(lower <= target <= upper)
    return MeanCiResult(n, df, mean_value, s, t_crit, half, lower, upper, target, inside, warning,
                        CI_ZERO_SPREAD_NOTE if s == 0.0 else None)


NORMALITY_ALPHA = 0.05   # Shapiro-Wilk p below this = the normality check fails


@dataclass(frozen=True)
class SigmaCiResult:
    n: int
    df: int
    s: float
    chi2_upper: float                 # chi2(1 - alpha/2; n - 1), lower-tail quantile
    chi2_lower: float                 # chi2(alpha/2; n - 1)
    lower: float | None
    upper: float | None               # null with reason QUANTILE_UNDEFINED when the chi-square quantile is 0 / not finite
    upper_over_lower: float | None    # null when lower = 0
    normality_warning: bool           # Shapiro-Wilk p < 0.05: this interval is sensitive to non-normality
    reason_code: str | None           # ZERO_VARIANCE when s = 0 | QUANTILE_UNDEFINED
    note: str | None = None           # 'zero variance: the interval is [0, 0]' when s = 0


def confidence_interval_for_the_standard_deviation(values, confidence: float = 0.95) -> SigmaCiResult:
    """Chi-square interval for sigma: lower = sqrt((n-1) s^2 / chi2(1 - alpha/2; n-1)), upper = sqrt((n-1) s^2 /
    chi2(alpha/2; n-1)), chi2(q; v) = scipy.stats.chi2.ppf(q, df = v). Not symmetric about s. s = 0 gives 0 to 0 with
    reason ZERO_VARIANCE. normality_warning = Shapiro-Wilk p < 0.05 (never raised when the test cannot run: n < 3 or no
    spread). n < 2 raises InsufficientData(n, 2); confidence must lie strictly in (0, 1). Not rounded."""
    if not (0.0 < confidence < 1.0) or not np.isfinite(confidence):
        raise ValueError("confidence must be strictly between 0 and 1")
    x = _finite_1d(values)
    s = sample_standard_deviation(x)                       # n < 2 -> InsufficientData(n, 2)
    n = len(x)
    df = n - 1
    alpha = 1.0 - confidence
    chi2_upper = float(stats.chi2.ppf(1.0 - alpha / 2.0, df))
    chi2_lower = float(stats.chi2.ppf(alpha / 2.0, df))
    if s == 0.0:
        return SigmaCiResult(n, df, 0.0, chi2_upper, chi2_lower, 0.0, 0.0, None, False, "ZERO_VARIANCE",
                             "zero variance: the interval is [0, 0]")
    ss = float(np.sum((x - np.mean(x)) ** 2))              # (n - 1) s^2
    p = normality_p(x) if n >= 3 else None
    warn = bool(p is not None and p < NORMALITY_ALPHA)
    if not (np.isfinite(chi2_upper) and np.isfinite(chi2_lower) and chi2_upper > 0.0 and chi2_lower > 0.0):
        return SigmaCiResult(n, df, s, None, None, None, None, None, warn, "QUANTILE_UNDEFINED")   # never an infinity
    with np.errstate(over="ignore", divide="ignore"):
        lower = float(np.sqrt(ss / chi2_upper))
        upper = float(np.sqrt(ss / chi2_lower))
    if not (np.isfinite(lower) and np.isfinite(upper)):
        return SigmaCiResult(n, df, s, chi2_upper, chi2_lower, None, None, None, warn, "QUANTILE_UNDEFINED")
    return SigmaCiResult(n, df, s, chi2_upper, chi2_lower, lower, upper, upper / lower, warn, None)


TOL_EXACT_BELOW_N = 30             # method 'auto': exact factor below this n, Howe from here on
TOL_MIN_N = 5
K_METHOD_HOWE = "howe"
K_METHOD_EXACT = "exact_iso16269_6"
_GL_X, _GL_W = np.polynomial.legendre.leggauss(400)


def tolerance_factor_howe(n: int, coverage: float, confidence: float) -> float:
    """Howe's approximation: k = z_((1+P)/2) * sqrt( nu (1 + 1/n) / chi2(1 - gamma; nu) ), nu = n - 1."""
    nu = n - 1
    return float(stats.norm.ppf((1.0 + coverage) / 2.0) * np.sqrt(nu * (1.0 + 1.0 / n) / stats.chi2.ppf(1.0 - confidence, nu)))


EXACT_FACTOR_BUDGET_SECONDS = 20.0   # wall-clock cap on the numerical integration; beyond it the caller falls back to Howe
K_METHOD_ONE_SIDED = "one_sided_noncentral_t"
K_METHOD_DISTRIBUTION_FREE = "distribution_free"


def tolerance_factor_one_sided(n: int, coverage: float, confidence: float) -> float:
    """One-sided normal tolerance factor: k1 = nct.ppf(gamma; df = n - 1, nc = z_P sqrt(n)) / sqrt(n). Never the two-sided factor."""
    return float(stats.nct.ppf(confidence, n - 1, stats.norm.ppf(coverage) * np.sqrt(n)) / np.sqrt(n))


def tolerance_factor_exact(n: int, coverage: float, confidence: float, budget_seconds: float | None = None) -> float:
    """Exact two-sided normal tolerance factor (ISO 16269-6): the k for which x_bar +/- k s contains at least the
    proportion P of the population with probability gamma:
        P_{Z,S}[ Phi(Z/sqrt(n) + k S) - Phi(Z/sqrt(n) - k S) >= P ] = gamma,   Z ~ N(0,1),  (n-1) S^2 ~ chi2(n-1).
    For each z the smallest S reaching coverage P is found by vectorised bisection, the z-integral is a 400-point
    Gauss-Legendre rule on [-8, 8], and k comes from a root find on the monotone confidence function (at most 100
    iterations). `budget_seconds` caps the wall-clock time: beyond it TimeoutError is raised (the caller falls back to Howe)."""
    deadline = None if budget_seconds is None else time.monotonic() + budget_seconds
    nu = n - 1
    z = 8.0 * _GL_X
    w = 8.0 * _GL_W * stats.norm.pdf(z)
    c = z / np.sqrt(n)

    def confidence_of(k: float) -> float:
        if deadline is not None and time.monotonic() > deadline:
            raise TimeoutError("exact tolerance factor exceeded its time budget")
        lo = np.zeros_like(c)
        hi = (np.abs(c) + 10.0) / k
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            reached = (ndtr(c + k * mid) - ndtr(c - k * mid)) >= coverage
            hi = np.where(reached, mid, hi)
            lo = np.where(reached, lo, mid)
        s0 = 0.5 * (lo + hi)
        return float(np.sum(w * stats.chi2.sf(nu * s0 ** 2, nu)))

    return float(optimize.brentq(lambda k: confidence_of(k) - confidence, 0.05, 500.0, xtol=1e-12, maxiter=100))


def distribution_free_min_n(coverage: float, confidence: float) -> int | None:
    """Smallest n for which (min, max) contains the proportion P with confidence gamma:
    n P^(n-1) - (n-1) P^n <= 1 - gamma (473 for P = 0.99, gamma = 0.95). None if it exceeds 2 million."""
    n = np.arange(2, 2_000_000, dtype="float64")
    ok = (n * coverage ** (n - 1) - (n - 1) * coverage ** n) <= (1.0 - confidence)
    return int(n[np.argmax(ok)]) if ok.any() else None


@dataclass(frozen=True)
class ToleranceResult:
    n: int
    mean: float
    s: float
    k: float | None                       # the factor used for lower and upper (null for the distribution-free interval)
    k_method: str                         # 'howe' | 'exact_iso16269_6' | 'one_sided_noncentral_t' | 'distribution_free'
    k_howe: float
    k_exact: float | None                 # null when the exact computation failed (method_fallback)
    lower: float | None                   # one-sided specification: only the side that has a limit
    upper: float | None
    lsl: float | None
    usl: float | None
    inside_spec: bool | None              # lower >= LSL and upper <= USL; null without usable two-sided limits
    reason_code: str | None               # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS when inside_spec is null
    normality_warning: bool               # Shapiro-Wilk p < 0.05
    distribution_free_available: bool     # normality_warning and n >= the distribution-free minimum for P and gamma
    method_fallback: bool = False         # True when the exact factor failed or timed out and Howe's value was used
    distribution_free_min_n: int | None = None   # n needed for the distribution-free interval at this P and gamma


def tolerance_interval(values, coverage: float = 0.99, confidence: float = 0.95, method: str = "auto",
                       lsl: float | None = None, usl: float | None = None,
                       is_one_sided: bool | None = None, budget_seconds: float | None = EXACT_FACTOR_BUDGET_SECONDS) -> ToleranceResult:
    """Normal tolerance interval: a range containing the proportion `coverage` of the population with probability
    `confidence`. Two-sided x_bar +/- k s with both Howe's approximation and the exact (ISO 16269-6) factor returned;
    method 'auto' uses the exact one for n < 30 and Howe's from n = 30, 'howe' / 'exact' force one. If the exact
    integration fails or exceeds `budget_seconds`, Howe's factor is used and method_fallback is True.
    A one-sided specification (exactly one of LSL / USL, is_one_sided) uses the one-sided noncentral-t factor and gives
    only the bound on that side. method 'distribution_free' returns (min, max) and needs n >= distribution_free_min_n
    (473 for P = 0.99, gamma = 0.95), otherwise InsufficientData(n, that n).
    n < 5 raises InsufficientData(n, 5); coverage and confidence must lie strictly in (0, 1). Not rounded."""
    for name, v in (("coverage", coverage), ("confidence", confidence)):
        if not (np.isfinite(v) and 0.0 < v < 1.0):
            raise ValueError(f"{name} must be strictly between 0 and 1")
    if method not in ("auto", "howe", "exact", "distribution_free"):
        raise ValueError("method must be 'auto', 'howe', 'exact' or 'distribution_free'")
    x = _finite_1d(values)
    n = len(x)
    if n < TOL_MIN_N:
        raise InsufficientData(n, TOL_MIN_N)
    s = sample_standard_deviation(x)
    mean_value = float(np.mean(x))
    k_howe = tolerance_factor_howe(n, coverage, confidence)
    df_min = distribution_free_min_n(coverage, confidence)
    p = normality_p(x)                                   # n >= 5 here; None when there is no spread
    warning = bool(p is not None and p < NORMALITY_ALPHA)
    df_available = bool(warning and df_min is not None and n >= df_min)

    inside, reason = None, None
    if is_one_sided:
        reason = "ONE_SIDED_SPEC"
    elif lsl is None or usl is None:
        reason = "SPEC_LIMITS_MISSING"
    elif not (np.isfinite(lsl) and np.isfinite(usl)) or usl <= lsl:
        reason = "INVALID_SPEC_LIMITS"

    if method == "distribution_free":
        if df_min is None or n < df_min:
            raise InsufficientData(n, df_min if df_min is not None else 2_000_000)
        lower, upper = float(x.min()), float(x.max())
        if reason is None:
            inside = bool(lower >= lsl and upper <= usl)
        return ToleranceResult(n, mean_value, s, None, K_METHOD_DISTRIBUTION_FREE, k_howe, None, lower, upper, lsl, usl, inside,
                               reason, warning, df_available, False, df_min)

    if is_one_sided and ((lsl is None) != (usl is None)):        # the one-sided factor function, never the two-sided one
        k1 = tolerance_factor_one_sided(n, coverage, confidence)
        lower = mean_value - k1 * s if lsl is not None else None
        upper = mean_value + k1 * s if usl is not None else None
        return ToleranceResult(n, mean_value, s, k1, K_METHOD_ONE_SIDED, k_howe, None, lower, upper, lsl, usl, None,
                               "ONE_SIDED_SPEC", warning, df_available, False, df_min)

    fallback = False
    k_exact: float | None = None
    need_exact = method == "exact" or (method == "auto" and n < TOL_EXACT_BELOW_N)
    try:
        k_exact = tolerance_factor_exact(n, coverage, confidence, budget_seconds)
        if not np.isfinite(k_exact):
            raise ValueError("non-finite exact factor")
    except (TimeoutError, RuntimeError, ValueError, FloatingPointError, OverflowError):
        k_exact = None
        fallback = need_exact                                      # Howe's value is used instead and the response says so
    use_exact = need_exact and k_exact is not None
    k, k_method = (k_exact, K_METHOD_EXACT) if use_exact else (k_howe, K_METHOD_HOWE)
    lower, upper = mean_value - k * s, mean_value + k * s
    if reason is None:
        inside = bool(lower >= lsl and upper <= usl)
    return ToleranceResult(n, mean_value, s, k, k_method, k_howe, k_exact, lower, upper, lsl, usl, inside, reason,
                           warning, df_available, fallback, df_min)


@dataclass(frozen=True)
class PredictionResult:
    n: int
    df: int
    mean: float
    s: float
    t_crit: float | None
    half_width: float | None
    lower: float | None
    upper: float | None
    inside_spec: bool | None          # lower >= LSL and upper <= USL; null for a one-sided or incomplete specification
    reason_code: str | None           # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS | QUANTILE_UNDEFINED when inside_spec is null
    normality_warning: bool           # Shapiro-Wilk p < 0.05
    stability_gate: str | None        # 'stable' | 'unstable' | 'unknown' (filled by the service from the stability gate)
    label: str = "single future observation"   # what the band is: one next reading, never a share of product


def prediction_interval(values, confidence: float = 0.95, lsl: float | None = None, usl: float | None = None,
                        is_one_sided: bool | None = None) -> PredictionResult:
    """Interval for the NEXT single reading: x_bar +/- t(1 - alpha/2; n - 1) * s * sqrt(1 + 1/n), t from
    scipy.stats.t.ppf(1 - alpha/2, n - 1). It covers one future observation with confidence 1 - alpha; it is not a
    tolerance interval and must not be used to claim a proportion of all future product. s = 0 gives a zero-width band.
    normality_warning = Shapiro-Wilk p < 0.05 (single-observation intervals depend directly on the distribution shape).
    n < 2 raises InsufficientData(n, 2); confidence must lie strictly in (0, 1). Not rounded."""
    if not (np.isfinite(confidence) and 0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1")
    x = _finite_1d(values)
    s = sample_standard_deviation(x)                        # n < 2 -> InsufficientData(n, 2)
    n = len(x)
    df = n - 1
    mean_value = float(np.mean(x))
    t_crit = float(stats.t.ppf(1.0 - (1.0 - confidence) / 2.0, df))
    p = normality_p(x) if n >= 3 else None
    warning = bool(p is not None and p < NORMALITY_ALPHA)
    if not np.isfinite(t_crit):                                  # a NaN / infinite quantile never reaches the client
        return PredictionResult(n, df, mean_value, s, None, None, None, None, None, "QUANTILE_UNDEFINED", warning, None)
    half = t_crit * s * float(np.sqrt(1.0 + 1.0 / n))
    lower, upper = mean_value - half, mean_value + half

    inside, reason = None, None
    if is_one_sided:
        reason = "ONE_SIDED_SPEC"
    elif lsl is None or usl is None:
        reason = "SPEC_LIMITS_MISSING"
    elif not (np.isfinite(lsl) and np.isfinite(usl)) or usl <= lsl:
        reason = "INVALID_SPEC_LIMITS"
    else:
        inside = bool(lower >= lsl and upper <= usl)
    return PredictionResult(n, df, mean_value, s, t_crit, half, lower, upper, inside, reason, warning, None)
