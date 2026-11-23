"""Basic descriptive statistics. Pure, synchronous, float64, no I/O, no clock."""
import re
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import ndtr

from app.errors import InsufficientData
from app.spc import constants
from app.spc.advisor import AUTOCORR_MIN_POINTS, lag1_autocorr, normality_p


def mean(values) -> float:
    """Arithmetic mean x_bar = (sum x_i) / n of the included, non-null readings. No weighting.
    Computed in float64 and rounded to 6 decimals (display rounding is separate).
    n = 0 raises InsufficientData(0, 1)."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1:
        raise ValueError("values must be 1-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    if len(x) == 0:
        raise InsufficientData(0, 1)
    return round(float(np.sum(x)) / len(x), 6)


def median(values) -> float:
    """Median of the n readings: sort ascending; odd n -> x_((n+1)/2); even n -> (x_(n/2) + x_(n/2+1)) / 2.
    Equals the 50th percentile with linear interpolation (Hyndman-Fan type 7). float64, rounded to 6 decimals.
    n = 0 raises InsufficientData(0, 1)."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1:
        raise ValueError("values must be 1-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    n = len(x)
    if n == 0:
        raise InsufficientData(0, 1)
    s = np.sort(x)
    mid = n // 2                        # 0-based index of x_(n/2 + 1) for even n, x_((n+1)/2) for odd n
    value = float(s[mid]) if n % 2 == 1 else (float(s[mid - 1]) + float(s[mid])) / 2.0
    return round(value, 6)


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


def _round_to_resolution(x: np.ndarray, resolution: float) -> np.ndarray:
    """Round each reading to the nearest multiple of `resolution`, exact halves away from zero (half up).
    Steps are rounded to 9 decimals first so 0.15 / 0.1 (= 1.4999999999999998) counts as the half it is, and the
    result is cleaned to the resolution's decimals so 0.30000000000000004 groups with 0.3."""
    steps = np.round(x / resolution, 9)
    rounded = np.sign(steps) * np.floor(np.abs(steps) + 0.5)
    decimals = max(0, -Decimal(repr(float(resolution))).as_tuple().exponent)
    return np.round(rounded * resolution, decimals) + 0.0      # + 0.0 turns -0.0 into 0.0


def mode(values, resolution: float | None = None) -> ModeResult:
    """Most frequent value(s). Readings are grouped after rounding to `resolution` (DIM_PARAMETER.RESOLUTION);
    a null or non-positive resolution means exact values are grouped. mode = every value with the maximum count,
    sorted ascending. If every value occurs once there is no mode (modes = [], not an error).
    n = 0 raises InsufficientData(0, 1)."""
    x = np.asarray(values, dtype="float64")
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
    modes = [float(v) for v in distinct[counts == top]]
    return ModeResult(n, modes, top, top / n, len(distinct), len(modes) > 1, modes[0], applied)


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
    """(group, range_is_exactly_zero). min, max and range are rounded to 6 decimals."""
    lo, hi = float(x.min()), float(x.max())
    return RangeGroup(subgroup_id, len(x), round(hi - lo, 6), round(lo, 6), round(hi, 6)), hi == lo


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
    return float(np.var(x - np.mean(x), ddof=1))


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
    return float(np.sqrt(np.var(x - np.mean(x), ddof=1)))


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
    reason) for a one-sided specification, a missing limit, or USL <= LSL. s = 0 gives six_s = 0 and ratio 0.0."""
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
    ratio = None if tol is None else six_s / tol
    return StdDevResult(n, s, six_s, tol, reason, ratio, reason, n < LOW_CONFIDENCE_N, s / constants.c4_exact(n))


@dataclass(frozen=True)
class PopulationResult:
    n: int
    variance_pop: float
    stddev_pop: float
    variance_sample: float | None      # s^2; undefined (None) for n = 1
    variance_sample_reason_code: str | None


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
    return PopulationResult(n, var_pop, float(np.sqrt(var_pop)), var_sample, None if n >= 2 else "N_TOO_SMALL")


INDEPENDENCE_R1_LIMIT = 0.5


@dataclass(frozen=True)
class SemResult:
    n: int
    s: float
    sem: float
    r1: float | None
    r1_reason_code: str | None       # N_TOO_SMALL (n < 30) | ZERO_VARIANCE
    independence_warning: bool


def standard_error_of_the_mean(values) -> SemResult:
    """SEM = s / sqrt(n), s = sample standard deviation (divisor n - 1). Valid as stated only for independent
    readings: r1 (lag-1 autocorrelation, time-ordered readings, only for n >= 30) is reported and
    independence_warning = n >= 30 and |r1| > 0.5. The SEM is never inflated for autocorrelation.
    n < 2 raises InsufficientData(n, 2). Not rounded."""
    x = _finite_1d(values)
    s = sample_standard_deviation(x)                 # n < 2 -> InsufficientData(n, 2)
    n = len(x)
    if n < AUTOCORR_MIN_POINTS:
        r1, reason = None, "N_TOO_SMALL"
    else:
        r1 = lag1_autocorr(x)
        reason = None if r1 is not None else "ZERO_VARIANCE"
    warning = r1 is not None and n >= AUTOCORR_MIN_POINTS and abs(r1) > INDEPENDENCE_R1_LIMIT
    return SemResult(n, s, s / float(np.sqrt(n)), r1, reason, bool(warning))


# Units of interval-scale quantities (no true zero): a coefficient of variation is meaningless for them.
INTERVAL_SCALE_UNITS = frozenset({"\u00b0c", "\u00b0f", "degc", "degf", "deg c", "deg f", "celsius", "fahrenheit"})
CV_MEAN_FLOOR = 1e-12


@dataclass(frozen=True)
class CvResult:
    n: int
    mean: float
    s: float
    cv: float | None
    cv_pct: float | None
    reason_code: str | None      # NOT_RATIO_SCALE | MEAN_NEAR_ZERO | NON_POSITIVE_DATA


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
    elif abs(mean_value) < CV_MEAN_FLOOR or (resolution is not None and resolution > 0 and abs(mean_value) < resolution):
        reason = "MEAN_NEAR_ZERO"
    elif bool(np.any(x <= 0)):
        reason = "NON_POSITIVE_DATA"
    if reason is not None:
        return CvResult(len(x), mean_value, s, None, None, reason)
    cv = s / abs(mean_value)
    return CvResult(len(x), mean_value, s, cv, cv * 100.0, None)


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
    if s == 0.0:
        return SkewResult(n, None, None, None, hint, "ZERO_VARIANCE")
    g1 = n / ((n - 1) * (n - 2)) * float(np.sum(((x - np.mean(x)) / s) ** 3)) + 0.0
    se = float(np.sqrt(6.0 * n * (n - 1) / ((n - 2) * (n + 1) * (n + 3))))
    classification = classify_skewness(g1) if n >= SKEW_MIN_N_FOR_JUDGEMENT else None
    return SkewResult(n, g1, se, classification, hint, None)


KURT_MIN_N_FOR_JUDGEMENT = 50


@dataclass(frozen=True)
class KurtResult:
    n: int
    excess_kurtosis: float | None     # G2; null when s = 0
    classification: str | None        # 'light' | 'normal' | 'heavy'; null when n < 50 or G2 is null
    max_abs_z: float | None           # max |x_i - x_bar| / s: one gross outlier dominates the fourth power
    reason_code: str | None           # ZERO_VARIANCE when excess_kurtosis is null


def classify_kurtosis(g2: float) -> str:
    """heavy when G2 > 1, light when G2 < -1, otherwise normal."""
    return "heavy" if g2 > 1.0 else "light" if g2 < -1.0 else "normal"


def excess_kurtosis(values) -> KurtResult:
    """Sample excess kurtosis (Excel KURT, Minitab):
        G2 = n(n + 1) / ((n - 1)(n - 2)(n - 3)) * sum ((x_i - x_bar) / s)^4  -  3 (n - 1)^2 / ((n - 2)(n - 3))
    with s the sample standard deviation (divisor n - 1). Normal data give 0.
    n < 4 raises InsufficientData(n, 4). s = 0 gives null with reason ZERO_VARIANCE. Classification only for n >= 50.
    max_abs_z is returned beside G2. Not rounded."""
    x = _finite_1d(values)
    n = len(x)
    if n < 4:
        raise InsufficientData(n, 4)
    s = sample_standard_deviation(x)
    if s == 0.0:
        return KurtResult(n, None, None, None, "ZERO_VARIANCE")
    z = (x - np.mean(x)) / s
    g2 = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3)) * float(np.sum(z ** 4))
          - 3.0 * (n - 1) ** 2 / ((n - 2) * (n - 3))) + 0.0
    classification = classify_kurtosis(g2) if n >= KURT_MIN_N_FOR_JUDGEMENT else None
    return KurtResult(n, g2, classification, float(np.max(np.abs(z))), None)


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
    robust_sigma_iqr: float
    method: str


def quartiles_and_iqr(values) -> QuartileResult:
    """Q1 = 25th and Q3 = 75th percentile by linear interpolation (Hyndman-Fan type 7, position (n - 1)p/100 + 1),
    the median is the 50th; IQR = Q3 - Q1 >= 0; robust sigma = IQR / 1.349 (normal data). IQR = 0 is valid (more than
    half the readings identical). n < 4 raises InsufficientData(n, 4). Not rounded."""
    x = _finite_1d(values)
    if len(x) < 4:
        raise InsufficientData(len(x), 4)
    q1, med, q3 = (pt.value for pt in percentile(x, [25.0, 50.0, 75.0]).values)
    iqr = q3 - q1
    return QuartileResult(len(x), q1, med, q3, iqr, iqr / IQR_TO_SIGMA, PERCENTILE_METHOD)


MAD_TO_SIGMA = 1.4826   # 1 / Phi^-1(0.75) = 1 / 0.67449: consistent for normal data


@dataclass(frozen=True)
class MadResult:
    n: int
    median: float
    mad: float
    robust_sigma: float
    s: float
    ratio_s_to_robust: float | None      # s / robust_sigma; null when MAD = 0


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
    return MadResult(len(x), med, mad, robust, s, None if mad == 0.0 else s / robust)


def z_score(x, mean: float, sigma: float):
    """z = (x - mean) / sigma for one reading (float) or many (list). The mean and sigma must come from a declared
    reference set: 'baseline' (frozen limits: the only mode allowed for judging new readings) or 'descriptive'
    (mean and s of the same window, the reading itself included: never use it to test for outliers, a reading cannot
    exceed (n - 1) / sqrt(n) standard deviations of its own sample, 2.846 for n = 10).
    sigma = 0 gives None (ZERO_VARIANCE), never an infinity. Not rounded."""
    sigma = float(sigma)
    arr = np.asarray(x, dtype="float64")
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


def moving_range(values) -> MovingRangeResult:
    """Moving ranges of consecutive individual readings, in the order given (span 2):
        MR_i = |x_i - x_(i-1)| for i = 2..n;   MR_bar = sum MR_i / (n - 1);   sigma_hat = MR_bar / d2(2).
    The caller passes ONE stream in time order (ties broken by MEASUREMENT_ID); streams are never mixed in one diff.
    n < 2 raises InsufficientData(n, 2). Not rounded."""
    x = _finite_1d(values)
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    mrs = np.abs(np.diff(x))
    mr_bar = float(np.sum(mrs)) / len(mrs)
    zeros = int(np.sum(mrs == 0.0))
    hint = COARSE_RANGE_HINT if zeros / len(mrs) > MR_COARSE_SHARE else None
    return MovingRangeResult(len(x), len(mrs), [None] + [float(v) for v in mrs], mr_bar,
                             mr_bar / constants.d2(2), hint)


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
    return PooledResult(len(usable), nu, s_p, c4, s_p / c4, len(groups) - len(usable))


@dataclass(frozen=True)
class GrandMeanResult:
    k: int                          # subgroups, subgroups of size 1 included
    n_total: int                    # readings in all included subgroups
    grand_mean: float               # sum n_i x_bar_i / sum n_i
    unweighted_mean_of_means: float # mean of the x_bar_i, shown for contrast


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
    t_crit: float
    half_width: float
    lower: float
    upper: float
    target: float | None
    target_inside: bool | None        # lower <= target <= upper; null without a target
    independence_warning: bool        # n >= 30 and |r1| > 0.5: the interval is too narrow for autocorrelated data


def confidence_interval_for_the_mean(values, confidence: float = 0.95, target: float | None = None) -> MeanCiResult:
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
    half = t_crit * s / float(np.sqrt(n))
    lower, upper = mean_value - half, mean_value + half
    r1 = lag1_autocorr(x) if n >= AUTOCORR_MIN_POINTS else None
    warning = r1 is not None and abs(r1) > INDEPENDENCE_R1_LIMIT
    inside = None if target is None else bool(lower <= target <= upper)
    return MeanCiResult(n, df, mean_value, s, t_crit, half, lower, upper, target, inside, bool(warning))


NORMALITY_ALPHA = 0.05   # Shapiro-Wilk p below this = the normality check fails


@dataclass(frozen=True)
class SigmaCiResult:
    n: int
    df: int
    s: float
    chi2_upper: float                 # chi2(1 - alpha/2; n - 1), lower-tail quantile
    chi2_lower: float                 # chi2(alpha/2; n - 1)
    lower: float
    upper: float
    upper_over_lower: float | None    # null when lower = 0
    normality_warning: bool           # Shapiro-Wilk p < 0.05: this interval is sensitive to non-normality
    reason_code: str | None           # ZERO_VARIANCE when s = 0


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
        return SigmaCiResult(n, df, 0.0, chi2_upper, chi2_lower, 0.0, 0.0, None, False, "ZERO_VARIANCE")
    ss = float(np.sum((x - np.mean(x)) ** 2))              # (n - 1) s^2
    lower = float(np.sqrt(ss / chi2_upper))
    upper = float(np.sqrt(ss / chi2_lower))
    p = normality_p(x) if n >= 3 else None
    return SigmaCiResult(n, df, s, chi2_upper, chi2_lower, lower, upper, upper / lower,
                         bool(p is not None and p < NORMALITY_ALPHA), None)


TOL_EXACT_BELOW_N = 30             # method 'auto': exact factor below this n, Howe from here on
TOL_MIN_N = 5
K_METHOD_HOWE = "howe"
K_METHOD_EXACT = "exact_iso16269_6"
_GL_X, _GL_W = np.polynomial.legendre.leggauss(400)


def tolerance_factor_howe(n: int, coverage: float, confidence: float) -> float:
    """Howe's approximation: k = z_((1+P)/2) * sqrt( nu (1 + 1/n) / chi2(1 - gamma; nu) ), nu = n - 1."""
    nu = n - 1
    return float(stats.norm.ppf((1.0 + coverage) / 2.0) * np.sqrt(nu * (1.0 + 1.0 / n) / stats.chi2.ppf(1.0 - confidence, nu)))


def tolerance_factor_exact(n: int, coverage: float, confidence: float) -> float:
    """Exact two-sided normal tolerance factor (ISO 16269-6): the k for which x_bar +/- k s contains at least the
    proportion P of the population with probability gamma:
        P_{Z,S}[ Phi(Z/sqrt(n) + k S) - Phi(Z/sqrt(n) - k S) >= P ] = gamma,   Z ~ N(0,1),  (n-1) S^2 ~ chi2(n-1).
    For each z the smallest S reaching coverage P is found by vectorised bisection, the z-integral is a 400-point
    Gauss-Legendre rule on [-8, 8], and k comes from a root find on the monotone confidence function."""
    nu = n - 1
    z = 8.0 * _GL_X
    w = 8.0 * _GL_W * stats.norm.pdf(z)
    c = z / np.sqrt(n)

    def confidence_of(k: float) -> float:
        lo = np.zeros_like(c)
        hi = (np.abs(c) + 10.0) / k
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            reached = (ndtr(c + k * mid) - ndtr(c - k * mid)) >= coverage
            hi = np.where(reached, mid, hi)
            lo = np.where(reached, lo, mid)
        s0 = 0.5 * (lo + hi)
        return float(np.sum(w * stats.chi2.sf(nu * s0 ** 2, nu)))

    return float(optimize.brentq(lambda k: confidence_of(k) - confidence, 0.05, 500.0, xtol=1e-12))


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
    k: float                              # the factor used for lower and upper
    k_method: str                         # 'howe' | 'exact_iso16269_6'
    k_howe: float
    k_exact: float
    lower: float
    upper: float
    lsl: float | None
    usl: float | None
    inside_spec: bool | None              # lower >= LSL and upper <= USL; null without usable two-sided limits
    reason_code: str | None               # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS when inside_spec is null
    normality_warning: bool               # Shapiro-Wilk p < 0.05
    distribution_free_available: bool     # normality_warning and n >= the distribution-free minimum for P and gamma


def tolerance_interval(values, coverage: float = 0.99, confidence: float = 0.95, method: str = "auto",
                       lsl: float | None = None, usl: float | None = None,
                       is_one_sided: bool | None = None) -> ToleranceResult:
    """Two-sided normal tolerance interval x_bar +/- k s: a range containing the proportion `coverage` of the population
    with probability `confidence`. Both factors are returned: Howe's approximation and the exact (ISO 16269-6) value;
    method 'auto' uses the exact one for n < 30 and Howe's from n = 30, 'howe' / 'exact' force one. inside_spec compares
    the interval with the specification (null for a one-sided specification, whose one-sided factor is another function).
    n < 5 raises InsufficientData(n, 5); coverage and confidence must lie strictly in (0, 1). Not rounded."""
    for name, v in (("coverage", coverage), ("confidence", confidence)):
        if not (np.isfinite(v) and 0.0 < v < 1.0):
            raise ValueError(f"{name} must be strictly between 0 and 1")
    if method not in ("auto", "howe", "exact"):
        raise ValueError("method must be 'auto', 'howe' or 'exact'")
    x = _finite_1d(values)
    n = len(x)
    if n < TOL_MIN_N:
        raise InsufficientData(n, TOL_MIN_N)
    s = sample_standard_deviation(x)
    mean_value = float(np.mean(x))
    k_howe = tolerance_factor_howe(n, coverage, confidence)
    k_exact = tolerance_factor_exact(n, coverage, confidence)
    use_exact = method == "exact" or (method == "auto" and n < TOL_EXACT_BELOW_N)
    k, k_method = (k_exact, K_METHOD_EXACT) if use_exact else (k_howe, K_METHOD_HOWE)
    lower, upper = mean_value - k * s, mean_value + k * s

    inside, reason = None, None
    if is_one_sided:
        reason = "ONE_SIDED_SPEC"
    elif lsl is None or usl is None:
        reason = "SPEC_LIMITS_MISSING"
    elif not (np.isfinite(lsl) and np.isfinite(usl)) or usl <= lsl:
        reason = "INVALID_SPEC_LIMITS"
    else:
        inside = bool(lower >= lsl and upper <= usl)

    p = normality_p(x)                                   # n >= 5 here; None when there is no spread
    warning = bool(p is not None and p < NORMALITY_ALPHA)
    df_min = distribution_free_min_n(coverage, confidence) if warning else None
    return ToleranceResult(n, mean_value, s, k, k_method, k_howe, k_exact, lower, upper, lsl, usl, inside, reason,
                           warning, bool(warning and df_min is not None and n >= df_min))


@dataclass(frozen=True)
class PredictionResult:
    n: int
    df: int
    mean: float
    s: float
    t_crit: float
    half_width: float
    lower: float
    upper: float
    inside_spec: bool | None          # lower >= LSL and upper <= USL; null for a one-sided or incomplete specification
    reason_code: str | None           # ONE_SIDED_SPEC | SPEC_LIMITS_MISSING | INVALID_SPEC_LIMITS when inside_spec is null
    normality_warning: bool           # Shapiro-Wilk p < 0.05
    stability_gate: str | None        # reserved: filled when the stability-gate row defines the test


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
    p = normality_p(x) if n >= 3 else None
    return PredictionResult(n, df, mean_value, s, t_crit, half, lower, upper, inside, reason,
                            bool(p is not None and p < NORMALITY_ALPHA), None)
