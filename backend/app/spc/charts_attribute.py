"""Attribute control charts. Pure, synchronous, float64, no I/O, no clock.

P chart (proportion defective, sample size may vary), binomial model:
  p_i = d_i / n_i;  centre p_bar = sum d_i / sum n_i over the baseline (not the mean of the p_i)
  UCL_i = min(1, p_bar + 3 sqrt(p_bar (1 - p_bar) / n_i)),  LCL_i = max(0, p_bar - 3 sqrt(p_bar (1 - p_bar) / n_i))
  z_i = (p_i - p_bar) / sqrt(p_bar (1 - p_bar) / n_i): the run rules use z_i, not the raw p.
"""
from dataclasses import dataclass

import math
import numpy as np
from scipy.stats import chi2 as _chi2

from app.errors import BadArgument, InsufficientData, PreconditionFailed, ZeroVariance
from app.spc import constants

DISPERSION_ALPHA = 0.05            # two-sided: chi2 above the 97.5 % point = overdispersed, below the 2.5 % point = underdispersed
MAX_COUNT = 2 ** 31                 # larger counts (or 1e30-style floats) are rejected: they overflow the integer arithmetic and are not real inspections
SMALL_COUNT = 5.0                  # expected count n p_bar or n (1 - p_bar) below this: normal-approximation limits are unreliable


class InvalidCounts(ValueError):
    """A sample with n < 1, d < 0 or d > n (or non-integer / non-finite counts)."""

    def __init__(self, message: str, rows: list[int]) -> None:
        super().__init__(message)
        self.rows = rows


def validate_counts(defectives, sample_sizes) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(defectives, dtype="float64")
    n = np.asarray(sample_sizes, dtype="float64")
    if d.ndim != 1 or d.shape != n.shape:
        raise ValueError("defectives and sample_sizes must be 1-D with the same length")
    bad = ~(np.isfinite(d) & np.isfinite(n)) | (n < 1) | (d < 0) | (d > n) | (d != np.floor(d)) | (n != np.floor(n)) | (n > MAX_COUNT)
    if bad.any():
        raise InvalidCounts(f"each sample needs an integer sample size 1 <= n <= {MAX_COUNT} and 0 <= defectives <= n", np.flatnonzero(bad).tolist())
    return d, n


@dataclass(frozen=True)
class Dispersion:
    chi2: float
    df: int
    sigma_z: float                 # sqrt(chi2 / df)
    verdict: str                   # 'binomial_ok' | 'overdispersed' | 'underdispersed'


@dataclass(frozen=True)
class PChartResult:
    pbar: float
    p: list[float]
    ucl: list[float]
    lcl: list[float]
    z: list[float]
    lcl_is_clamped: list[bool]     # LCL was below 0: no low-side signal possible
    dispersion: Dispersion | None  # None with fewer than 2 samples
    small_count_warning: bool


def pbar_of(defectives, sample_sizes) -> float:
    """p_bar = sum d / sum n (the pooled proportion, not the mean of the p_i)."""
    d, n = validate_counts(defectives, sample_sizes)
    return float(d.sum() / n.sum())


def dispersion_test(defectives, sample_sizes, pbar: float) -> Dispersion | None:
    """X^2 = sum (d_i - n_i p_bar)^2 / (n_i p_bar (1 - p_bar)) with df = k - 1 and sigma_z = sqrt(X^2 / df). Above the 97.5 % point of
    chi-square(df) the samples vary more than the binomial model allows (overdispersed), below the 2.5 % point less (underdispersed)."""
    d, n = validate_counts(defectives, sample_sizes)
    k = len(d)
    if k < 2:
        return None
    x2 = float(np.sum((d - n * pbar) ** 2 / (n * pbar * (1.0 - pbar))))
    df = k - 1
    verdict = ("overdispersed" if x2 > _chi2.ppf(1.0 - DISPERSION_ALPHA / 2.0, df)
               else "underdispersed" if x2 < _chi2.ppf(DISPERSION_ALPHA / 2.0, df) else "binomial_ok")
    return Dispersion(x2, df, float(np.sqrt(x2 / df)), verdict)


def p_chart(defectives, sample_sizes, pbar: float | None = None, baseline=None) -> PChartResult:
    """P chart of the samples (d_i defectives out of n_i). The centre p_bar is the pooled proportion of `baseline` = (d, n) arrays when
    given, else of these samples, unless pbar is given (a frozen value). Limits per sample as in the module docstring, clamped to
    [0, 1]. p_bar = 0 or 1 gives no limits and raises ZeroVariance. n_i < 1, d_i > n_i or fractional counts raise InvalidCounts. The
    dispersion test and small_count_warning (n_i p_bar < 5 or n_i (1 - p_bar) < 5 for any sample) are judged on the samples
    given. Not rounded."""
    d, n = validate_counts(defectives, sample_sizes)
    if len(d) == 0:
        raise InsufficientData(0, 1)
    if pbar is None:
        pbar = pbar_of(*baseline) if baseline is not None else float(d.sum() / n.sum())
    if not (0.0 < pbar < 1.0):
        raise ZeroVariance("p_bar is 0 or 1, so the binomial model has no variation and no limits can be set")
    se = np.sqrt(pbar * (1.0 - pbar) / n)
    raw_lcl = pbar - 3.0 * se
    return PChartResult(
        float(pbar), (d / n).tolist(), np.minimum(1.0, pbar + 3.0 * se).tolist(), np.maximum(0.0, raw_lcl).tolist(),
        ((d / n - pbar) / se).tolist(), (raw_lcl < 0.0).tolist(), dispersion_test(d, n, pbar),
        bool(np.any(n * pbar < SMALL_COUNT) or np.any(n * (1.0 - pbar) < SMALL_COUNT)))


@dataclass(frozen=True)
class NpChartResult:
    pbar: float
    n: int
    cl: float                      # n p_bar
    ucl: float                     # min(n, n p_bar + 3 sqrt(n p_bar (1 - p_bar)))
    lcl: float                     # max(0, n p_bar - 3 sqrt(n p_bar (1 - p_bar)))
    lcl_is_clamped: bool           # the computed LCL was below 0: no low-side signal
    z: list[float]                 # (d_i - n p_bar) / sqrt(n p_bar (1 - p_bar))
    small_count_warning: bool      # n p_bar < 5 or n (1 - p_bar) < 5: exact limits recommended


def constant_size(sample_sizes) -> int:
    """The common sample size, or 409 UNEQUAL_SAMPLE_SIZE when the sizes differ."""
    n = np.asarray(sample_sizes, dtype="float64")
    if len(n) == 0:
        raise InsufficientData(0, 1)
    if np.any(n != n[0]):
        raise PreconditionFailed("UNEQUAL_SAMPLE_SIZE", "The samples do not all have the same size; use the P chart")
    return int(n[0])


def np_chart(defectives, sample_sizes, pbar: float | None = None, baseline=None) -> NpChartResult:
    """NP chart of the defective counts d_i out of a constant sample size n. p_bar = sum d / (k n) over the baseline (or the given frozen
    value); CL = n p_bar, UCL = min(n, n p_bar + 3 sqrt(n p_bar (1 - p_bar))), LCL = max(0, n p_bar - 3 sqrt(...)). A count signals
    when it is above the UCL or below the LCL (strict; counts are integers, so a UCL of 11.54 means 12 signals). Unequal sizes raise
    409 UNEQUAL_SAMPLE_SIZE; n_i < 1, d_i > n_i or fractional counts raise InvalidCounts; p_bar = 0 or 1 raises ZeroVariance. Not rounded."""
    d, nn = validate_counts(defectives, sample_sizes)
    n = constant_size(nn)
    if baseline is not None:
        bd, bn = validate_counts(*baseline)
        constant_size(np.concatenate([bn, nn]))
        pbar = float(bd.sum() / bn.sum())
    elif pbar is None:
        pbar = float(d.sum() / nn.sum())
    if not (0.0 < pbar < 1.0):
        raise ZeroVariance("p_bar is 0 or 1, so the binomial model has no variation and no limits can be set")
    sd = float(np.sqrt(n * pbar * (1.0 - pbar)))
    raw_lcl = n * pbar - 3.0 * sd
    return NpChartResult(float(pbar), n, n * pbar, min(float(n), n * pbar + 3.0 * sd), max(0.0, raw_lcl), bool(raw_lcl < 0.0),
                         ((d - n * pbar) / sd).tolist(), bool(n * pbar < SMALL_COUNT or n * (1.0 - pbar) < SMALL_COUNT))


def validate_defect_counts(counts) -> np.ndarray:
    c = np.asarray(counts, dtype="float64")
    if c.ndim != 1:
        raise ValueError("counts must be 1-D")
    bad = ~np.isfinite(c) | (c < 0) | (c != np.floor(c)) | (c > MAX_COUNT)
    if bad.any():
        raise InvalidCounts(f"defect counts must be non-negative integers not above {MAX_COUNT}", np.flatnonzero(bad).tolist())
    return c


def constant_units(units) -> float:
    """The common inspection size, or 409 UNEQUAL_UNITS when it varies (use the U chart)."""
    u = np.asarray(units, dtype="float64")
    if len(u) == 0:
        raise InsufficientData(0, 1)
    if np.any(u != u[0]):
        raise PreconditionFailed("UNEQUAL_UNITS", "The inspection size varies between samples; use the U chart")
    return float(u[0])


@dataclass(frozen=True)
class CChartResult:
    cbar: float
    cl: float
    ucl: float                     # c_bar + 3 sqrt(c_bar)
    lcl: float                     # max(0, c_bar - 3 sqrt(c_bar))
    lcl_is_clamped: bool           # c_bar < 9
    z: list[float]                 # (c_i - c_bar) / sqrt(c_bar)
    dispersion_ratio: float | None # s^2 / c_bar of the counts: 1 for Poisson data, above 1 clustered defects (overdispersion)
    small_count_warning: bool      # c_bar < 5


def c_chart(counts, units=None, cbar: float | None = None, baseline=None) -> CChartResult:
    """C chart of the defect counts c_i found in inspection units of constant size (Poisson model). c_bar = sum c / k over the baseline (or
    the given frozen value); CL = c_bar, UCL = c_bar + 3 sqrt(c_bar), LCL = max(0, c_bar - 3 sqrt(c_bar)), clamped for c_bar < 9. Strict
    comparison: a count equal to the UCL does not signal. Negative or fractional counts raise InvalidCounts; a varying inspection size raises
    409 UNEQUAL_UNITS; c_bar = 0 raises ZeroVariance. dispersion_ratio = sample variance / c_bar of the baseline counts (None below 2 samples)."""
    c = validate_defect_counts(counts)
    if len(c) == 0:
        raise InsufficientData(0, 1)
    if units is not None:
        constant_units(units)
    ref = validate_defect_counts(baseline[0]) if baseline is not None else c
    if baseline is not None and baseline[1] is not None:
        constant_units(np.concatenate([np.asarray(baseline[1], dtype="float64"), np.asarray(units if units is not None else [], dtype="float64")]))
    if cbar is None:
        cbar = float(ref.mean())
    if not cbar > 0.0:
        raise ZeroVariance("c_bar is 0, so the Poisson model has no variation and no limits can be set")
    se = float(np.sqrt(cbar))
    raw_lcl = cbar - 3.0 * se
    disp = float(np.var(ref, ddof=1) / ref.mean()) if len(ref) >= 2 and ref.mean() > 0 else None
    return CChartResult(float(cbar), float(cbar), cbar + 3.0 * se, max(0.0, raw_lcl), bool(raw_lcl < 0.0), ((c - cbar) / se).tolist(), disp,
                        bool(cbar < SMALL_COUNT))


def validate_units(units, k: int) -> np.ndarray:
    u = np.asarray(units, dtype="float64")
    if u.ndim != 1 or len(u) != k:
        raise ValueError("units must be 1-D with one value per sample")
    bad = ~np.isfinite(u) | (u <= 0) | (u > MAX_COUNT)
    if bad.any():
        raise InvalidCounts(f"the number of inspection units must be above 0 and not above {MAX_COUNT}", np.flatnonzero(bad).tolist())
    return u


@dataclass(frozen=True)
class UChartResult:
    ubar: float
    u: list[float]
    ucl: list[float]               # u_bar + 3 sqrt(u_bar / n_i)
    lcl: list[float]               # max(0, u_bar - 3 sqrt(u_bar / n_i))
    z: list[float]                 # (u_i - u_bar) / sqrt(u_bar / n_i)
    lcl_is_clamped: list[bool]
    dispersion: Dispersion | None


def u_chart(counts, units, ubar: float | None = None, baseline=None) -> UChartResult:
    """U chart of defects per unit when the amount inspected n_i varies (fractional units allowed). u_i = c_i / n_i;
    u_bar = sum c / sum n over the baseline (or the given frozen value). UCL_i = u_bar + 3 sqrt(u_bar / n_i), LCL_i = max(0, ...). Poisson
    model; z_i = (u_i - u_bar) / sqrt(u_bar / n_i) feeds the run rules. dispersion: X^2 = sum z_i^2 with k - 1 df and sigma_z = sqrt(X^2 / df),
    judged two-sided at alpha 0.05 (over: suggest Laney U'). Units <= 0 or bad counts raise InvalidCounts; u_bar = 0 raises ZeroVariance."""
    c = validate_defect_counts(counts)
    n = validate_units(units, len(c))
    if len(c) == 0:
        raise InsufficientData(0, 1)
    if ubar is None:
        if baseline is not None:
            bc, bn = validate_defect_counts(baseline[0]), validate_units(baseline[1], len(baseline[0]))
            ubar = float(bc.sum() / bn.sum())
        else:
            ubar = float(c.sum() / n.sum())
    if not ubar > 0.0:
        raise ZeroVariance("u_bar is 0, so the Poisson model has no variation and no limits can be set")
    se = np.sqrt(ubar / n)
    raw = ubar - 3.0 * se
    z = (c / n - ubar) / se
    disp = None
    if len(c) >= 2:
        x2 = float(np.sum(z ** 2))
        df = len(c) - 1
        verdict = ("overdispersed" if x2 > _chi2.ppf(1.0 - DISPERSION_ALPHA / 2.0, df)
                   else "underdispersed" if x2 < _chi2.ppf(DISPERSION_ALPHA / 2.0, df) else "binomial_ok")
        disp = Dispersion(x2, df, float(np.sqrt(x2 / df)), "poisson_ok" if verdict == "binomial_ok" else verdict)
    return UChartResult(float(ubar), (c / n).tolist(), (ubar + 3.0 * se).tolist(), np.maximum(0.0, raw).tolist(), z.tolist(),
                        (raw < 0.0).tolist(), disp)


LANEY_MIN_SAMPLES = 20


@dataclass(frozen=True)
class LaneyDispersion:
    chi2: float
    df: int
    chi2_low: float                # chi-square(0.05; k - 1)
    chi2_high: float               # chi-square(0.95; k - 1)
    verdict: str                   # 'binomial_ok' | 'poisson_ok' | 'overdispersed' | 'underdispersed'
    recommended_chart: str | None  # 'P' | 'LANEY_P' (U: 'U' | 'LANEY_U'); None below 20 samples
    sigma_z: float


@dataclass(frozen=True)
class LaneyResult:
    family: str
    center: float                  # p_bar or u_bar
    sigma_z: float                 # MR_bar(z) / d2(2)
    value: list[float]             # p_i or u_i
    z: list[float]                 # ordinary standardised values
    ucl: list[float]
    lcl: list[float]
    lcl_is_clamped: list[bool]
    dispersion: LaneyDispersion | None
    is_trial: bool                 # fewer than 20 samples


def _laney_inputs(family: str, counts, sizes):
    if family == "P":
        d, n = validate_counts(counts, sizes)
        return d, n
    c = validate_defect_counts(counts)
    return c, validate_units(sizes, len(c))


def _std_error(family: str, center: float, n: np.ndarray) -> np.ndarray:
    return np.sqrt(center * (1.0 - center) / n) if family == "P" else np.sqrt(center / n)


def laney_pp_and_up(family: str, counts, sizes, center: float | None = None, sigma_z: float | None = None, baseline=None) -> LaneyResult:
    """Laney P' (family 'P') and U' (family 'U') charts. z_i = (value_i - center) / se_i with se_i = sqrt(p_bar (1 - p_bar) / n_i) or
    sqrt(u_bar / n_i); sigma_z = MR_bar(z) / d2(2) (d2(2) = 1.128379) over consecutive z in time order; limits center +/- 3 sigma_z se_i
    (P' clamped to [0, 1], U' lower clamp 0). sigma_z above 1 means overdispersion, below 1 underdispersion, about 1 the ordinary chart.
    Dispersion test: X^2 = sum z^2 with k - 1 df against chi-square(0.05) and chi-square(0.95); P' (U') is recommended when either holds
    and k >= 20, otherwise the ordinary chart; fewer than 20 samples are trial with no recommendation. center / sigma_z default to the
    baseline's (the samples given when no baseline). Fewer than 2 samples raise InsufficientData; sigma_z = 0 or a centre outside (0, 1) /
    equal to 0 raises ZeroVariance. Not rounded."""
    from scipy.stats import chi2 as chi2d
    if family not in ("P", "U"):
        raise ValueError("family must be 'P' or 'U'")
    x, n = _laney_inputs(family, counts, sizes)
    if len(x) == 0:
        raise InsufficientData(0, 1)
    bx, bn = (x, n) if baseline is None else _laney_inputs(family, *baseline)
    if center is None:
        center = float(bx.sum() / bn.sum())
    ok = (0.0 < center < 1.0) if family == "P" else center > 0.0
    if not ok:
        raise ZeroVariance("the centre is 0 (or 1 for P), so the model has no variation and no chart can be drawn")
    base_z = (bx / bn - center) / _std_error(family, center, bn)
    if sigma_z is None:
        if len(base_z) < 2:
            raise InsufficientData(len(base_z), 2)
        sigma_z = float(np.mean(np.abs(np.diff(base_z))) / constants.d2(2))
    if not sigma_z > 0.0:
        raise ZeroVariance("sigma_z is 0 (all standardised values equal), so no limits can be set")
    se = _std_error(family, center, n)
    half = 3.0 * sigma_z * se
    hi = center + half
    lo_raw = center - half
    if family == "P":
        hi = np.minimum(1.0, hi)
    k = len(bx)
    disp = None
    if k >= 2:
        x2 = float(np.sum(base_z ** 2))
        df = k - 1
        low, high = float(chi2d.ppf(0.05, df)), float(chi2d.ppf(0.95, df))
        verdict = "overdispersed" if x2 > high else "underdispersed" if x2 < low else ("binomial_ok" if family == "P" else "poisson_ok")
        rec = None
        if k >= LANEY_MIN_SAMPLES:
            rec = ("LANEY_P" if family == "P" else "LANEY_U") if verdict in ("overdispersed", "underdispersed") else family
        disp = LaneyDispersion(x2, df, low, high, verdict, rec, float(np.sqrt(x2 / df)))
    return LaneyResult(family, float(center), float(sigma_z), (x / n).tolist(), ((x / n - center) / se).tolist(), hi.tolist(),
                       np.maximum(0.0, lo_raw).tolist(), (lo_raw < 0.0).tolist(), disp, k < LANEY_MIN_SAMPLES)


@dataclass(frozen=True)
class StandardizedAttributeResult:
    family: str
    center_raw: float              # p_bar or u_bar
    value: list[float]             # p_i or u_i
    z: list[float]
    expected_count: list[float]    # n_i p_bar (P) or n_i u_bar (U)
    caution: list[bool]            # expected count below 5: z is skewed and discrete, zone rules are not applied
    lcl: float = -3.0
    ucl: float = 3.0


def standardized_p_or_u_chart_z_chart(family: str, counts, sizes, center: float | None = None, baseline=None) -> StandardizedAttributeResult:
    """Standardised attribute chart (Z chart). P: z_i = (p_i - p_bar) / sqrt(p_bar (1 - p_bar) / n_i); U: z_i = (u_i - u_bar) / sqrt(u_bar / n_i),
    with p_bar = sum d / sum n and u_bar = sum c / sum n from the baseline (or the given frozen value). CL = 0, limits +/-3 (strict),
    zones at +/-1, +/-2. expected_count = n_i p_bar (n_i u_bar); below 5 the point is flagged `caution` (the caller applies no zone rules to
    it). p_bar = 0 or 1 (u_bar = 0) raises ZeroVariance; bad counts raise InvalidCounts."""
    if family not in ("P", "U"):
        raise ValueError("family must be 'P' or 'U'")
    x, n = _laney_inputs(family, counts, sizes)
    if len(x) == 0:
        raise InsufficientData(0, 1)
    if center is None:
        bx, bn = (x, n) if baseline is None else _laney_inputs(family, *baseline)
        center = float(bx.sum() / bn.sum())
    if not ((0.0 < center < 1.0) if family == "P" else center > 0.0):
        raise ZeroVariance("the centre is 0 (or 1 for P), so the model has no variation and no chart can be drawn")
    se = _std_error(family, center, n)
    expected = n * center
    return StandardizedAttributeResult(family, float(center), (x / n).tolist(), ((x / n - center) / se).tolist(), expected.tolist(),
                                       (expected < SMALL_COUNT).tolist())


G_ALPHA = 0.0027
G_MIN_EVENTS = 20


@dataclass(frozen=True)
class GChartResult:
    gbar: float
    p_hat: float                   # 1 / (g_bar + 1)
    cl: float                      # g_bar
    median: float                  # ln(0.5) / ln(1 - p_hat) - 1
    ucl: float
    lcl: float
    lcl_is_clamped: bool
    limit_form: str                # 'probability' | 'three_sigma'
    three_sigma_ucl: float         # g_bar + 3 sqrt(g_bar (g_bar + 1))
    p5: int                        # 5th percentile of the geometric distribution (for the 'two consecutive low gaps' rule)
    is_trial: bool                 # fewer than 20 gaps


def g_limits(gbar: float, form: str = "probability", alpha: float = G_ALPHA):
    """(ucl, lcl, median, p_hat, p5, three_sigma_ucl, lcl_is_clamped) for a mean gap g_bar. Probability form (default) from the geometric
    distribution with p_hat = 1 / (g_bar + 1): LCL = ceil(ln(1 - alpha/2) / ln(1 - p_hat)) - 1, UCL = ceil(ln(alpha/2) / ln(1 - p_hat)) - 1;
    3-sigma form (the source's): UCL = g_bar + 3 sqrt(g_bar (g_bar + 1)), LCL = max(0, g_bar - 3 sqrt(g_bar (g_bar + 1))), which is always 0."""
    import math
    if not gbar > 0.0:
        raise ZeroVariance("g_bar is 0 (events on consecutive units), so p_hat = 1 and no limits can be set")
    p_hat = 1.0 / (gbar + 1.0)
    q = lambda prob: math.ceil(math.log(1.0 - prob) / math.log(1.0 - p_hat)) - 1
    sd = math.sqrt(gbar * (gbar + 1.0))
    ts_ucl = gbar + 3.0 * sd
    median = math.log(0.5) / math.log(1.0 - p_hat) - 1.0
    p5 = q(0.05)
    if form == "probability":
        ucl = math.ceil(math.log(alpha / 2.0) / math.log(1.0 - p_hat)) - 1
        lcl_raw = q(alpha / 2.0)                    # ceil(ln(1 - alpha/2) / ln(1 - p_hat)) - 1
        return float(ucl), float(max(0, lcl_raw)), median, p_hat, p5, ts_ucl, lcl_raw < 0
    if form == "three_sigma":
        raw = gbar - 3.0 * sd
        return ts_ucl, max(0.0, raw), median, p_hat, p5, ts_ucl, raw < 0
    raise ValueError("limit_form must be 'probability' or 'three_sigma'")


def g_chart(gaps, form: str = "probability", alpha: float = G_ALPHA, gbar: float | None = None) -> GChartResult:
    """G chart of the number of conforming units (or hours / days) g_i between successive rare events, g_i >= 0 integers (geometric model,
    starting at 0). CL = g_bar (the mean gap of the baseline, or the given frozen value). See g_limits for the two limit forms. Fewer than
    20 gaps are trial. Negative or fractional gaps raise InvalidCounts; g_bar = 0 raises ZeroVariance."""
    g = validate_defect_counts(gaps)
    if len(g) == 0:
        raise InsufficientData(0, 1)
    gb = float(g.mean()) if gbar is None else float(gbar)
    ucl, lcl, med, p_hat, p5, ts, clamped = g_limits(gb, form, alpha)
    return GChartResult(gb, p_hat, gb, med, ucl, lcl, clamped, form, ts, p5, len(g) < G_MIN_EVENTS)


def g_chart_signals(gaps, ucl: float, lcl: float, p5: int) -> list[list[str]]:
    """Per gap: 'high' (g > UCL: events becoming rarer), 'low' (g < LCL), and 'two_low' at the second of two consecutive gaps below the
    5th percentile (g < p5; more frequent events). Strict comparisons."""
    g = np.asarray(gaps, dtype="float64")
    out: list[list[str]] = [[] for _ in range(len(g))]
    for i, v in enumerate(g):
        if v > ucl:
            out[i].append("high")
        if lcl > 0 and v < lcl:
            out[i].append("low")
        if i >= 1 and v < p5 and g[i - 1] < p5:
            out[i].append("two_low")
    return out


T_EXPONENT = 1.0 / 3.6                    # Nelson's transformation y = t^(1/3.6), at full precision (not 0.2777)
T_MIN_INTERVALS = 20


@dataclass(frozen=True)
class TChartResult:
    cl_y: float
    ucl_y: float
    lcl_y: float
    sigma_y: float                        # MR_bar(y) / d2(2)
    cl_time: float                        # y^3.6 back-transforms
    ucl_time: float
    lcl_time: float                       # 0 when LCL_y <= 0
    lcl_is_clamped: bool                  # LCL_y <= 0: no low-side beyond-limit signal
    is_trial: bool                        # fewer than 20 intervals


def t_transform(t) -> np.ndarray:
    x = np.asarray(t, dtype="float64")
    if np.any(~np.isfinite(x)) or np.any(x < 0):
        raise BadArgument("intervals must be finite and >= 0 (a negative time between events is an ordering error)")
    return x ** T_EXPONENT


def exponential_fit_warning(intervals, min_n: int = 8) -> bool | None:
    """True when the intervals fail an Anderson-Darling test for an exponential distribution (5 % level, scale estimated): the T chart's
    transformation then does not give a symmetric statistic. None when the test cannot run (fewer than min_n intervals or no spread)."""
    from scipy import stats
    x = np.asarray(intervals, dtype="float64")
    if len(x) < min_n or np.ptp(x) == 0.0 or np.any(x < 0) or not np.all(np.isfinite(x)):
        return None
    with np.errstate(all="ignore"):
        r = stats.anderson(x, "expon")
    return bool(r.statistic > r.critical_values[2])


def t_back_transform(y) -> np.ndarray:
    """t = y^3.6 (negative y shown as 0). A value that overflows float64 comes back as NaN, never inf: callers null it with reason OVERFLOW."""
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.maximum(np.asarray(y, dtype="float64"), 0.0) ** 3.6
    return np.where(np.isfinite(out), out, np.nan)


def t_chart(intervals, center_y: float | None = None, sigma_y: float | None = None) -> TChartResult:
    """T chart for the time between rare events. y = t^(1/3.6) (Nelson: an exponential variable to that power is close to symmetric), an
    individuals chart on y: CL = y_bar, sigma = MR_bar(y) / d2(2) with d2(2) = 1.128379, limits y_bar +/- 3 sigma; back-transformed for display
    with t = y^3.6, a non-positive LCL_y shown as 0 (and then no low-side beyond-limit signal is possible). center_y / sigma_y are the frozen
    values. t = 0 (two events at the same instant) gives y = 0 and is allowed. Fewer than 2 intervals raise InsufficientData(k, 2);
    sigma = 0 raises ZeroVariance. Not rounded."""
    y = t_transform(intervals)
    if center_y is None or sigma_y is None:
        if len(y) < 2:
            raise InsufficientData(len(y), 2)
        center_y = float(y.mean())
        sigma_y = float(np.mean(np.abs(np.diff(y))) / constants.d2(2))
    if not sigma_y > 0.0:
        raise ZeroVariance("the transformed intervals do not vary, so no limits can be set")
    ucl, lcl = center_y + 3.0 * sigma_y, center_y - 3.0 * sigma_y
    cl_t, ucl_t, lcl_t = (float(t_back_transform(v)) for v in (center_y, ucl, max(lcl, 0.0)))
    return TChartResult(float(center_y), ucl, lcl, float(sigma_y), cl_t, ucl_t, lcl_t, bool(lcl <= 0.0), len(y) < T_MIN_INTERVALS)


@dataclass(frozen=True)
class DemeritResult:
    center: float                      # u_D = sum_j w_j u_j
    var_sum: float                     # sum_j w_j^2 u_j: sigma_i = sqrt(var_sum / n_i)
    class_rates: dict                  # u_j per class (baseline defects per unit)
    weights: dict
    value: np.ndarray                  # D_i / n_i for the sample counts given (empty when none)
    demerits_total: np.ndarray         # D_i = sum_j w_j c_ij
    sigma: np.ndarray                  # sigma_i
    ucl: np.ndarray
    lcl: np.ndarray                    # clamped at 0
    lcl_is_clamped: np.ndarray
    z: np.ndarray                      # (value - center) / sigma_i
    is_trial: bool                     # fewer than 20 baseline samples


def demerit_d_chart(weights: dict, counts: dict, units, baseline_counts: dict | None = None, baseline_units=None,
                    center: float | None = None, var_sum: float | None = None) -> DemeritResult:
    """Demerit (D) chart. Sample i of n_i units with c_ij defects of class j and weights w_j (>= 0, a 0 weight is allowed): the plotted value is
    u_i = sum_j w_j c_ij / n_i; centre u_D = sum_j w_j u_j with u_j = sum_i c_ij / sum_i n_i over the baseline (the samples given when no baseline
    is passed); sigma_i = sqrt(sum_j w_j^2 u_j / n_i); limits u_D +/- 3 sigma_i, lower clamped at 0. Classes are Poisson and independent.
    A class missing from `counts` counts 0; a class in `counts` without a weight raises InvalidCounts (unknown class). center / var_sum are frozen
    values (both given) that replace the baseline estimates. u_D = 0 raises ZeroVariance. Not rounded."""
    w = {str(k): float(v) for k, v in weights.items()}
    if not w or any((not math.isfinite(v)) or v < 0 for v in w.values()):
        raise InvalidCounts("weights must be finite and >= 0, with at least one class", [])
    unknown = [k for k in counts if str(k) not in w]
    if unknown:
        raise InvalidCounts(f"unknown defect class {unknown}", [])
    n = np.asarray(units, dtype="float64")
    if np.any(~(n > 0)) or np.any(~np.isfinite(n)):
        raise InvalidCounts("every sample needs units above 0", np.flatnonzero(~(n > 0)).tolist())
    cmat = {j: np.asarray(counts.get(j, np.zeros(len(n))), dtype="float64") for j in w}
    for j, c in cmat.items():
        if c.shape != n.shape:
            raise ValueError("counts and units must have the same length")
        validate_defect_counts(c)
    if center is None or var_sum is None:
        bc = counts if baseline_counts is None else baseline_counts
        bn = n if baseline_units is None else np.asarray(baseline_units, dtype="float64")
        if len(bn) == 0 or np.any(~(bn > 0)):
            raise InvalidCounts("the baseline needs samples with units above 0", [])
        rates = {}
        for j in w:
            bj = np.asarray(bc.get(j, np.zeros(len(bn))), dtype="float64")
            validate_defect_counts(bj)
            rates[j] = float(bj.sum() / bn.sum())
        center = sum(w[j] * rates[j] for j in w)
        var_sum = sum(w[j] ** 2 * rates[j] for j in w)
        nb = len(bn)
    else:
        rates, nb = {}, T_MIN_INTERVALS                                    # frozen: trial status comes from the stored N_POINTS
    if not center > 0.0 or not var_sum > 0.0:
        raise ZeroVariance("the baseline holds no weighted defects, so no limits can be set")
    total = sum(w[j] * cmat[j] for j in w) if len(n) else np.zeros(0)
    value = total / n if len(n) else np.zeros(0)
    sigma = np.sqrt(var_sum / n) if len(n) else np.zeros(0)
    raw_lcl = center - 3.0 * sigma
    return DemeritResult(float(center), float(var_sum), rates, w, value, total, sigma, center + 3.0 * sigma,
                         np.maximum(raw_lcl, 0.0), raw_lcl < 0.0, (value - center) / sigma if len(n) else np.zeros(0), nb < 20)


CCC_ALPHA = 0.0027


@dataclass(frozen=True)
class CccResult:
    p0: float
    alpha: float
    ucl: float                         # ln(alpha/2) / ln(1 - p0)
    median: float                      # ln(0.5) / ln(1 - p0)
    lcl: float                         # ln(1 - alpha/2) / ln(1 - p0)
    nbar: float | None                 # mean conforming count of the baseline (None when p0 was given)
    low_signal_possible: bool          # LCL >= 1; below 1 no single-point low signal is raised (rely on the run rule)
    is_trial: bool


def ccc_limits(p0: float, alpha: float = CCC_ALPHA) -> tuple[float, float, float]:
    """(ucl, median, lcl) of the cumulative count of conforming chart for an in-control defective fraction p0: P(N >= n) = (1 - p0)^n."""
    if isinstance(p0, bool) or not isinstance(p0, (int, float)) or not (math.isfinite(p0) and 0.0 < p0 < 1.0):
        raise BadArgument(f"p0 must be strictly between 0 and 1, got {p0!r}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 < alpha < 1.0:
        raise BadArgument(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    d = math.log1p(-p0)                               # ln(1 - p0) without cancellation: p0 = 1e-12 must not become ln(1) = 0
    return math.log(alpha / 2.0) / d, math.log(0.5) / d, math.log(1.0 - alpha / 2.0) / d


def cumulative_count_of_conforming_ccc_chart(counts=None, p0: float | None = None, alpha: float = CCC_ALPHA) -> CccResult:
    """CCC chart limits. p0 is given (a configured in-control defective fraction) or estimated from the baseline counts as 1 / (N_bar + 1)
    (N_bar = mean conforming items before a defective). p0 outside (0, 1) raises ValueError (route: 400); a baseline N_bar = 0 gives p0 = 1
    and raises ZeroVariance; with neither input InsufficientData. Limits are not rounded. A count N signals when N > UCL (fewer defectives:
    improvement) or N < LCL (more defectives: deterioration), both strict."""
    nbar = None
    k = 0
    if p0 is None:
        x = np.asarray([] if counts is None else counts, dtype="float64")
        if len(x) == 0:
            raise InsufficientData(0, 1)
        if np.any(~np.isfinite(x)) or np.any(x < 0) or np.any(x != np.floor(x)):
            raise BadArgument("counts must be non-negative integers")
        nbar, k = float(x.mean()), len(x)
        if nbar == 0.0:
            raise ZeroVariance("the baseline has defectives back to back (N_bar = 0), so p0 = 1 and no limits can be set")
        p0 = 1.0 / (nbar + 1.0)
    ucl, med, lcl = ccc_limits(p0, alpha)
    return CccResult(float(p0), alpha, ucl, med, lcl, nbar, lcl >= 1.0, k < 20)


EXACT_ALPHA = 0.0027


@dataclass(frozen=True)
class ExactLimits:
    distribution: str
    ucl: int                           # smallest integer c with P(X <= c) >= 1 - alpha/2; signal when X > ucl
    lcl: int | None                    # largest integer c with P(X < c) <= alpha/2; signal when X < lcl; None when P(X = 0) > alpha/2
    achieved_alpha_upper: float        # P(X > ucl)
    achieved_alpha_lower: float | None # P(X < lcl)
    three_sigma_ucl: float
    p_zero: float                      # P(X = 0)
    lcl_exists: bool = True            # False when P(X = 0) > alpha/2: no lower limit is possible
    approximation: str | None = None   # 'poisson' | 'normal' when n > 1e6 made the exact distribution an approximation (a note, not a silent switch)
    reason_code: str | None = None     # QUANTILE_UNDEFINED when a quantile was not finite


EXACT_APPROX_ABOVE_N = 1_000_000          # above this n the binomial is replaced by an approximation (and the response says so)
EXACT_POISSON_P = 0.1                     # approximation by Poisson(n p) when p <= this, otherwise by the normal


def exact_probability_limits(distribution: str, mean: float, n: int | None = None, alpha: float = EXACT_ALPHA) -> ExactLimits:
    """Exact (probability) limits of a count X from the in-control distribution: Binomial(n, p) with p = mean / n, or Poisson(mean)
    (mean = n p-bar or c-bar). Alpha is split evenly over the tails (alpha/2 each); counts are discrete so the achieved tail probabilities
    are reported and are usually below alpha/2. lcl is None (lcl_exists False) when P(X = 0) > alpha/2. A mean of 0 (p-bar = 0 or c-bar = 0) or a
    binomial p of 1 raises ZeroVariance (no chart). n < 1 or non-integer, a mean outside [0, n], or alpha outside (0, 1) raise BadArgument (400).
    n above 1e6: Poisson(n p) when p <= 0.1, otherwise a normal approximation, with `approximation` naming it. A quantile that is not finite
    gives null limits with reason_code QUANTILE_UNDEFINED."""
    from scipy.stats import binom, norm, poisson
    if distribution not in ("binomial", "poisson"):
        raise BadArgument("distribution must be 'binomial' or 'poisson'")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < alpha < 1.0):
        raise BadArgument(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    if isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(mean) or mean < 0:
        raise BadArgument(f"the mean must be finite and >= 0, got {mean!r}")
    approx = None
    if distribution == "binomial":
        if isinstance(n, bool) or n is None or not isinstance(n, (int, float)) or not math.isfinite(n) or int(n) != n or n < 1:
            raise BadArgument(f"n must be a whole number >= 1, got {n!r}")
        p = mean / n
        if not 0.0 <= p <= 1.0:
            raise BadArgument("the binomial mean must be between 0 and n (p-bar outside [0, 1])")
        if p == 0.0 or p == 1.0:
            raise ZeroVariance("p-bar is 0 or 1, so no probability limits can be set")
        sigma = math.sqrt(n * p * (1.0 - p))
        if n > EXACT_APPROX_ABOVE_N:
            approx = "poisson" if p <= EXACT_POISSON_P else "normal"
            d = poisson(mean) if approx == "poisson" else None
        else:
            d = binom(int(n), p)
    else:
        if mean == 0.0:
            raise ZeroVariance("c-bar is 0, so no probability limits can be set")
        d = poisson(mean)
        sigma = math.sqrt(mean)
    half = alpha / 2.0
    ts_ucl = float(mean + 3.0 * sigma)
    if d is None:                                          # normal approximation (continuity-corrected, integer limits)
        z = float(norm.ppf(1.0 - half))
        ucl = int(math.ceil(mean + z * sigma - 0.5))
        raw_lcl = mean - z * sigma + 0.5
        lcl = int(math.floor(raw_lcl)) if raw_lcl >= 1.0 else None
        p_zero = float(norm.cdf((0.5 - mean) / sigma))
        return ExactLimits(distribution, ucl, lcl, float(norm.sf((ucl + 0.5 - mean) / sigma)),
                           None if lcl is None else float(norm.cdf((lcl - 0.5 - mean) / sigma)), ts_ucl, p_zero, lcl is not None, approx)
    with np.errstate(all="ignore"):
        u, q0 = d.ppf(1.0 - half), d.ppf(half)
    if not (math.isfinite(u) and math.isfinite(q0)):
        return ExactLimits(distribution, None, None, None, None, ts_ucl, float(d.pmf(0)), False, approx, "QUANTILE_UNDEFINED")
    ucl = int(u)
    if d.cdf(ucl) < 1.0 - half:                    # guard against ppf rounding at the boundary
        ucl += 1
    elif ucl > 0 and d.cdf(ucl - 1) >= 1.0 - half:
        ucl -= 1
    k0 = int(q0)
    c = k0 if d.cdf(k0) > half else k0 + 1          # largest c with cdf(c - 1) <= alpha/2
    lcl = c if c >= 1 and d.cdf(c - 1) <= half else None
    return ExactLimits(distribution, ucl, lcl, float(d.sf(ucl)), None if lcl is None else float(d.cdf(lcl - 1)),
                       ts_ucl, float(d.pmf(0)), lcl is not None, approx)
