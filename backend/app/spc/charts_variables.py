"""Variables control charts (plotted statistic is a measurement mean or value). Pure, synchronous, float64, no I/O.

X-bar chart with R (chart type XBAR_R), constant subgroup size n (2 to 8 is the rational range):
  plotted point  xbar_j;   CL = x_dbar = sum xbar_j / k;   R_bar = sum R_j / k over the k baseline subgroups
  UCL = x_dbar + A2(n) R_bar;   LCL = x_dbar - A2(n) R_bar;   A2 = 3 / (d2(n) sqrt(n))
  chart sigma for the zone rules  sigma_xbar = R_bar / (d2(n) sqrt(n))      (so UCL = CL + 3 sigma_xbar)
  within sigma for capability     R_bar / d2(n)
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.errors import BadArgument, InsufficientData, InvalidInput, PreconditionFailed, SlopeUndefined, ZeroVariance
from app.spc import constants
from app.spc.subgroups import a2_and_a3, b3_and_b4, c4_n, d2_n, d3_and_d4, d3_n, limits_for_variable_subgroup_sizes

TRIAL_BELOW_K = 20           # fewer baseline subgroups than this: the limits are trial limits
XBAR_S_ADVICE_ABOVE_N = 10   # above this n the X-bar/S chart is the better choice
MAX_N = 25                   # the constants table ends here


@dataclass(frozen=True)
class XbarRResult:
    n: int
    k: int
    cl: float                # x double-bar
    rbar: float
    a2: float
    ucl: float
    lcl: float
    sigma_xbar: float        # R_bar / (d2 sqrt(n)): the sigma the zone rules use
    sigma_within: float      # R_bar / d2: short-term sigma for capability
    is_trial: bool           # k < 20
    use_xbar_s_advised: bool # n > 10


def check_constant_size(sizes) -> int:
    """The common subgroup size, or raise: unequal sizes -> 409 UNEQUAL_SUBGROUP_SIZE (use the variable-n chart);
    n = 1 -> 400 (an individuals chart needs I-MR); n above 25 -> 400 (no constants; use X-bar/S)."""
    s = np.asarray(sizes, dtype="int64")
    if len(s) == 0:
        raise InsufficientData(0, 1)
    if np.any(s != s[0]):
        raise PreconditionFailed("UNEQUAL_SUBGROUP_SIZE",
                                 "The subgroups do not all have the same size; use the variable-n chart XBAR_S_VARIABLE")
    n = int(s[0])
    if n < 2:
        raise InvalidInput("Subgroups of one reading cannot form an X-bar/R chart; use the individuals chart I_MR")
    if n > MAX_N:
        raise InvalidInput(f"Subgroup size {n} is above {MAX_N}: the range constants end there; use the X-bar/S chart")
    return n


def x_bar_chart_with_r(xbar, r, n) -> XbarRResult:
    """Limits of the X-bar chart with R from the k baseline subgroups: their means xbar_j, ranges R_j and sizes n_j
    (all equal). R_bar = 0 raises ZeroVariance (no limits). Not rounded."""
    x = np.asarray(xbar, dtype="float64")
    rg = np.asarray(r, dtype="float64")
    if x.ndim != 1 or x.shape != rg.shape or np.asarray(n).shape != x.shape:
        raise ValueError("xbar, r and n must be 1-D with the same length")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(rg)) and np.all(rg >= 0)):
        raise ValueError("xbar and r must be finite and r >= 0")
    size = check_constant_size(n)
    k = len(x)
    rbar = float(np.mean(rg))
    if rbar == 0.0:
        raise ZeroVariance("Every subgroup range is 0, so no limits can be set (check the gauge resolution)")
    cl = float(np.mean(x))
    a2 = a2_and_a3(size)[0]
    half = a2 * rbar
    d2 = d2_n(size)
    return XbarRResult(size, k, cl, rbar, a2, cl + half, cl - half, rbar / (d2 * float(np.sqrt(size))), rbar / d2,
                       k < TRIAL_BELOW_K, size > XBAR_S_ADVICE_ABOVE_N)


@dataclass(frozen=True)
class XbarSResult:
    per_point: bool          # unequal sizes: pooled per-point limits
    n: int | None            # common size (None when unequal)
    k: int
    cl: float
    sbar: float | None       # None for the pooled form
    a3: float | None
    ucl: float               # equal n: CL + A3 S_bar; pooled: CL + 3 sigma / sqrt(mean n)
    lcl: float
    sigma: float             # equal n: sigma_xbar = S_bar / (c4 sqrt(n)); pooled: within sigma s_p / c4(d)
    sigma_within: float      # equal n: S_bar / c4(n)
    sigma_method: str        # 'sbar' | 'pooled_s_variable'
    is_trial: bool


def x_bar_chart_with_s(xbar, s, n) -> XbarSResult:
    """Limits of the X-bar chart with S from the k baseline subgroups: means xbar_j, standard deviations s_j, sizes n_j.
    Equal n (>= 2): CL = x_dbar, S_bar = mean s_j, UCL/LCL = CL +/- A3(n) S_bar, A3 = 3 / (c4(n) sqrt(n)),
    sigma_xbar = S_bar / (c4(n) sqrt(n)), within sigma = S_bar / c4(n). Unequal n: the pooled per-point form
    (limits_for_variable_subgroup_sizes): sigma = s_p / c4(d), limits CL +/- 3 sigma / sqrt(n_i). Every subgroup of one
    reading (n = 1) raises InvalidInput; S_bar = 0 raises ZeroVariance. Not rounded."""
    x = np.asarray(xbar, dtype="float64")
    sizes = np.asarray(n, dtype="int64")
    sd = np.asarray([np.nan if v is None else v for v in s], dtype="float64")
    if x.ndim != 1 or not (x.shape == sizes.shape == sd.shape):
        raise ValueError("xbar, s and n must be 1-D with the same length")
    if len(x) == 0:
        raise InsufficientData(0, 1)
    if np.all(sizes == 1):
        raise InvalidInput("Subgroups of one reading cannot form an X-bar/S chart; use the individuals chart I_MR")
    k = len(x)
    if np.any(sizes != sizes[0]):
        v = limits_for_variable_subgroup_sizes(sizes, x, sd)
        half = 3.0 * v.sigma / float(np.sqrt(np.mean(sizes)))
        return XbarSResult(True, None, k, v.cl, None, None, v.cl + half, v.cl - half, v.sigma, v.sigma, "pooled_s_variable",
                           k < TRIAL_BELOW_K)
    size = int(sizes[0])
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(sd)) and np.all(sd >= 0)):
        raise ValueError("xbar and s must be finite and s >= 0")
    sbar = float(np.mean(sd))
    if sbar == 0.0:
        raise ZeroVariance("Every subgroup standard deviation is 0, so no limits can be set (check the gauge resolution)")
    c4 = c4_n(size)
    a3 = a2_and_a3(size)[1] if size <= MAX_N else 3.0 / (c4 * float(np.sqrt(size)))
    cl = float(np.mean(x))
    return XbarSResult(False, size, k, cl, sbar, a3, cl + a3 * sbar, cl - a3 * sbar, sbar / (c4 * float(np.sqrt(size))),
                       sbar / c4, "sbar", k < TRIAL_BELOW_K)


BETWEEN_METHODS = ("mr_of_means", "overall_of_means")   # default first
MIN_BETWEEN_SUBGROUPS = 3
ADEQUATE_BELOW_RATIO = 1.2
METHODS_DIFFER_ABOVE = 0.20


@dataclass(frozen=True)
class BetweenResult:
    k: int
    cl: float                # mean of the subgroup means
    sigma: float             # sigma of the chosen method (sigma of a subgroup mean)
    sigma_method: str        # 'mr_of_means' | 'overall_of_means'
    ucl: float
    lcl: float
    sigma_mr: float          # MR_bar(xbar) / d2(2)
    sigma_overall: float     # s(xbar), sample standard deviation of the subgroup means
    sigma_within_xbar: float | None   # pooled within sigma / sqrt(n): what a subgroup mean varies by within-subgroup noise alone
    ratio_between_to_within: float | None   # sigma_mr / sigma_within_xbar
    standard_limits_adequate: bool          # ratio < 1.2
    methods_differ: bool                    # |sigma_overall - sigma_mr| / sigma_mr > 20 %
    is_trial: bool
    ratio_reason_code: str | None = None    # why the ratio is null: UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA (the limits are still returned)


def x_bar_chart_with_between_subgroup_limits(xbar, s, n, sigma_method: str = "mr_of_means", r=None) -> BetweenResult:
    """X-bar chart limits from the movement BETWEEN subgroups: the baseline subgroup means are treated as individual values.
    'mr_of_means' (default): sigma = MR_bar(xbar) / d2(2), d2(2) = 1.128379.  'overall_of_means': sigma = s(xbar), the sample
    standard deviation of the means (inflated by the very shifts the chart should detect). Limits CL +/- 3 sigma, CL = mean of
    the means. ratio_between_to_within = (MR_bar(xbar)/d2(2)) / (s_p / c4(d) / sqrt(n)), with s_p the pooled within standard
    deviation and d = sum(n_i - 1) + 1. When the subgroup ranges `r` are given and the size is constant between 2 and 8 the within
    sigma is R_bar / d2(n) instead (the product's within-sigma rule); None when there is no within estimate (every n = 1), the sizes are unequal, or it is 0.
    Fewer than 3 subgroups raises InsufficientData(k, 3); all means equal raises ZeroVariance. Not rounded."""
    if sigma_method not in BETWEEN_METHODS:
        raise BadArgument(f"sigma_method must be one of {BETWEEN_METHODS}, got {sigma_method!r}")
    x = np.asarray(xbar, dtype="float64")
    sizes = np.asarray(n, dtype="int64")
    sd = np.asarray([np.nan if v is None else v for v in s], dtype="float64")
    if x.ndim != 1 or not (x.shape == sizes.shape == sd.shape):
        raise ValueError("xbar, s and n must be 1-D with the same length")
    k = len(x)
    if k < MIN_BETWEEN_SUBGROUPS:
        raise InsufficientData(k, MIN_BETWEEN_SUBGROUPS)
    if not np.all(np.isfinite(x)) or np.any(sizes < 1):
        raise ValueError("xbar must be finite and n >= 1")
    sigma_mr = float(np.mean(np.abs(np.diff(x))) / constants.d2(2))
    sigma_overall = float(np.std(x, ddof=1))
    if sigma_mr == 0.0:
        raise ZeroVariance("All subgroup means are equal, so no between-subgroup limits can be set")
    sigma = sigma_mr if sigma_method == "mr_of_means" else sigma_overall
    cl = float(np.mean(x))

    many = sizes >= 2
    dof = int(np.sum(sizes[many] - 1))
    within_xbar = None
    if dof >= 1 and np.all(sizes == sizes[0]) and np.all(np.isfinite(sd[many])):
        s_p = float(np.sqrt(np.sum((sizes[many] - 1) * sd[many] ** 2) / dof))
        within_xbar = s_p / c4_n(dof + 1) / float(np.sqrt(sizes[0]))
    if r is not None and np.all(sizes == sizes[0]) and 2 <= sizes[0] <= 8:
        rr = np.asarray(r, dtype="float64")
        if rr.shape == x.shape and np.all(np.isfinite(rr)) and float(np.mean(rr)) > 0:
            within_xbar = float(np.mean(rr)) / constants.d2(int(sizes[0])) / float(np.sqrt(sizes[0]))
    ratio = sigma_mr / within_xbar if within_xbar else None
    reason = None
    if ratio is None:
        reason = ("UNEQUAL_N" if np.any(sizes != sizes[0]) else "INSUFFICIENT_DATA" if dof < 1
                  else "ZERO_VARIANCE")
    return BetweenResult(k, cl, sigma, sigma_method, cl + 3.0 * sigma, cl - 3.0 * sigma, sigma_mr, sigma_overall,
                         within_xbar, ratio, ratio is not None and ratio < ADEQUATE_BELOW_RATIO,
                         abs(sigma_overall - sigma_mr) / sigma_mr > METHODS_DIFFER_ABOVE, k < TRIAL_BELOW_K, reason)


RESOLUTION_ZERO_SHARE = 0.25
RESOLUTION_MIN_DISTINCT = 4


@dataclass(frozen=True)
class RChartResult:
    k: int                          # subgroups with a range (n >= 2)
    n: int | None                   # common size, None when the sizes differ
    rbar: float | None              # mean range when sigma was estimated from the data, else None
    sigma: float                    # sigma hat = R_bar / d2(n): held fixed for every point
    valid: list[bool]               # per input subgroup: has a range (n >= 2)
    cl: list[float]                 # per input subgroup: d2(n_i) sigma
    ucl: list[float]                # D4(n_i) cl_i
    lcl: list[float]                # D3(n_i) cl_i
    lcl_is_clamped: list[bool]      # D3 = 0 is a floor, not a statistical limit: no low-side signal
    zone_upper: list[list[float]]   # rows c = 1, 2: cl_i + c d3(n_i) cl_i / d2(n_i)
    zone_lower: list[list[float]]
    is_trial: bool


def r_chart(ranges, sizes, sigma_hat: float | None = None) -> RChartResult:
    """R chart limits. Plotted point R_j = max - min. With sigma_hat None the baseline fixes it: constant n required,
    R_bar = mean R_j, sigma hat = R_bar / d2(n); CL = R_bar, UCL = D4(n) R_bar, LCL = D3(n) R_bar (D3 = max(0, 1 - 3 d3/d2): 0
    for n <= 6, so the LCL is a clamped floor). With a given sigma_hat (frozen) each subgroup of size n_i has its own
    CL_i = d2(n_i) sigma_hat, UCL_i = D4(n_i) CL_i, LCL_i = D3(n_i) CL_i, so unequal sizes get per-point limits with sigma fixed.
    Zone lines at CL +/- c d3(n) CL / d2(n), c = 1, 2. A subgroup of one reading has no range and is skipped. All subgroups
    of one reading raise InvalidInput; R_bar = 0 raises ZeroVariance (no limits). Not rounded."""
    r = np.asarray(ranges, dtype="float64")
    sz = np.asarray(sizes, dtype="int64")
    if r.ndim != 1 or r.shape != sz.shape:
        raise ValueError("ranges and sizes must be 1-D with the same length")
    if len(sz) == 0:
        raise InsufficientData(0, 1)
    valid = (sz >= 2) & np.isfinite(r)
    if not valid.any():
        if np.all(sz == 1):
            raise InvalidInput("Subgroups of one reading have no range; use the individuals chart I_MR")
        raise InsufficientData(0, 1)
    if np.any(r[valid] < 0):
        raise ValueError("ranges must be >= 0")
    rbar = None
    if sigma_hat is None:
        n = check_constant_size(sz[valid]) if not np.any(sz == 1) else check_constant_size(sz)
        rbar = float(np.mean(r[valid]))
        if rbar == 0.0:
            raise ZeroVariance("Every subgroup range is 0, so no limits can be set (check the gauge resolution)")
        sigma = rbar / d2_n(n)
    else:
        if not (np.isfinite(sigma_hat) and sigma_hat > 0):
            raise ValueError("sigma_hat must be finite and > 0")
        sigma = float(sigma_hat)
        n = int(sz[valid][0]) if np.all(sz[valid] == sz[valid][0]) else None
    cl, ucl, lcl, clamp = [], [], [], []
    zu, zl = [[], []], [[], []]
    for size, ok in zip(sz.tolist(), valid.tolist()):
        if not ok:
            for lst in (cl, ucl, lcl):
                lst.append(float("nan"))
            clamp.append(False)
            for c in range(2):
                zu[c].append(float("nan")); zl[c].append(float("nan"))
            continue
        c_l = d2_n(size) * sigma
        d3, d4, clamped = d3_and_d4(size)
        cl.append(c_l); ucl.append(d4 * c_l); lcl.append(d3 * c_l); clamp.append(clamped)
        for c in (1, 2):
            half = c * d3_n(size) / d2_n(size) * c_l
            zu[c - 1].append(c_l + half); zl[c - 1].append(c_l - half)
    k = int(valid.sum())
    return RChartResult(k, n, rbar, sigma, valid.tolist(), cl, ucl, lcl, clamp, zu, zl, k < TRIAL_BELOW_K)


def inadequate_resolution(ranges) -> bool:
    """More than 25 % of the subgroup ranges are 0, or fewer than 4 distinct range values: the gauge cannot resolve the
    spread well enough for the R chart."""
    r = np.asarray([v for v in ranges if v is not None and np.isfinite(v)], dtype="float64")
    if len(r) == 0:
        return False
    return bool(np.mean(r == 0.0) > RESOLUTION_ZERO_SHARE or len(np.unique(r)) < RESOLUTION_MIN_DISTINCT)


@dataclass(frozen=True)
class SChartResult:
    k: int                          # subgroups with a standard deviation (n >= 2)
    n: int | None                   # common size, None when the sizes differ
    sbar: float | None              # mean standard deviation (equal n, estimated from the data), else None
    sigma: float                    # sigma hat held fixed: S_bar / c4(n), or the pooled s_p / c4(d) for unequal n
    valid: list[bool]
    cl: list[float]                 # c4(n_i) sigma hat
    ucl: list[float]                # B4(n_i) cl_i = (c4 + 3 sqrt(1 - c4^2)) sigma hat
    lcl: list[float]                # B3(n_i) cl_i
    lcl_is_clamped: list[bool]
    sigma_s: list[float]            # sigma of S for zone lines: cl_i sqrt(1 - c4^2) / c4
    zone_upper: list[list[float]]   # rows c = 1, 2: cl_i + c sigma_s_i
    zone_lower: list[list[float]]
    is_trial: bool


def s_chart(spreads, sizes, sigma_hat: float | None = None) -> SChartResult:
    """S chart limits. Plotted point S_j. Equal n, sigma_hat None: CL = S_bar, UCL = B4(n) S_bar, LCL = B3(n) S_bar,
    B4 = 1 + 3 sqrt(1 - c4^2)/c4, B3 = max(0, 1 - 3 sqrt(1 - c4^2)/c4) (0 for n <= 5: a clamped floor), sigma hat = S_bar/c4.
    Unequal n (or a given sigma_hat): per point CL_i = c4(n_i) sigma hat and limits (c4(n_i) +/- 3 sqrt(1 - c4(n_i)^2)) sigma hat,
    sigma hat pooled s_p / c4(d) from the baseline (or the frozen one). Zone lines at CL_i +/- c sigma_S_i, c = 1, 2. A subgroup
    of one reading has no S and is skipped; all of them raise InvalidInput; S_bar = 0 raises ZeroVariance. Not rounded."""
    sd = np.asarray(spreads, dtype="float64")
    sz = np.asarray(sizes, dtype="int64")
    if sd.ndim != 1 or sd.shape != sz.shape:
        raise ValueError("spreads and sizes must be 1-D with the same length")
    if len(sz) == 0:
        raise InsufficientData(0, 1)
    valid = (sz >= 2) & np.isfinite(sd)
    if not valid.any():
        if np.all(sz == 1):
            raise InvalidInput("Subgroups of one reading have no standard deviation; use the individuals chart I_MR")
        raise InsufficientData(0, 1)
    if np.any(sd[valid] < 0):
        raise ValueError("standard deviations must be >= 0")
    sbar = None
    if sigma_hat is None:
        vs = sz[valid]
        if np.all(vs == vs[0]):
            n = int(vs[0])
            sbar = float(np.mean(sd[valid]))
            if sbar == 0.0:
                raise ZeroVariance("Every subgroup standard deviation is 0, so no limits can be set (check the resolution)")
            sigma = sbar / c4_n(n)
        else:
            n = None
            sigma = limits_for_variable_subgroup_sizes(vs, np.zeros(len(vs)), sd[valid]).sigma     # pooled; ZeroVariance if 0
    else:
        if not (np.isfinite(sigma_hat) and sigma_hat > 0):
            raise ValueError("sigma_hat must be finite and > 0")
        sigma = float(sigma_hat)
        n = int(sz[valid][0]) if np.all(sz[valid] == sz[valid][0]) else None
    nan = float("nan")
    cl, ucl, lcl, clamp, sig_s = [], [], [], [], []
    zu, zl = [[], []], [[], []]
    for size, ok in zip(sz.tolist(), valid.tolist()):
        if not ok:
            for lst in (cl, ucl, lcl, sig_s):
                lst.append(nan)
            clamp.append(False)
            for c in range(2):
                zu[c].append(nan); zl[c].append(nan)
            continue
        c4 = c4_n(size)
        c_l = c4 * sigma
        b3, b4, clamped = b3_and_b4(size)
        ss = c_l * float(np.sqrt((1.0 - c4) * (1.0 + c4))) / c4
        cl.append(c_l); ucl.append(b4 * c_l); lcl.append(b3 * c_l); clamp.append(clamped); sig_s.append(ss)
        for c in (1, 2):
            zu[c - 1].append(c_l + c * ss); zl[c - 1].append(c_l - c * ss)
    k = int(valid.sum())
    return SChartResult(k, n, sbar, sigma, valid.tolist(), cl, ucl, lcl, clamp, sig_s, zu, zl, k < TRIAL_BELOW_K)


S2_ALPHA = 0.0027


@dataclass(frozen=True)
class S2Result:
    k: int
    n: int | None            # common size, None when the sizes differ
    cl: float                # pooled variance
    alpha: float
    df: float                # n - 1 (mean n - 1 when the sizes differ)
    ucl: float               # limits at that df
    lcl: float
    sigma: float             # sqrt(pooled variance)
    valid: list[bool]
    point_ucl: list[float]   # per subgroup, from its own df = n_i - 1
    point_lcl: list[float]
    is_trial: bool
    reason_code: str | None = None   # QUANTILE_UNDEFINED when a chi-square quantile is not finite: the limits are then null


def s2_variance_chart(variances, sizes, alpha: float | None = None) -> S2Result:
    """S^2 chart with probability limits. Plotted point S_j^2. CL = the pooled variance sum (n_i - 1) s_i^2 / sum (n_i - 1)
    (= the mean of the variances when n is equal). With df = n - 1: UCL = CL chi2(1 - alpha/2; df) / df and
    LCL = CL chi2(alpha/2; df) / df (lower-tail quantiles, scipy.stats.chi2.ppf), alpha = 0.0027. Each subgroup uses its own
    df. The LCL is strictly positive, so low-side signals are possible. A subgroup of one reading has no variance and is
    skipped; all of them raise InvalidInput; CL = 0 raises ZeroVariance. Not rounded."""
    from scipy.stats import chi2
    if alpha is None:
        from app.appconfig import get_s2_alpha
        alpha = get_s2_alpha()                                  # configuration, validated 0 < alpha < 1
    v = np.asarray(variances, dtype="float64")
    sz = np.asarray(sizes, dtype="int64")
    if v.ndim != 1 or v.shape != sz.shape:
        raise ValueError("variances and sizes must be 1-D with the same length")
    if not 0.0 < alpha < 1.0:
        raise BadArgument("alpha must be strictly between 0 and 1")
    if len(sz) == 0:
        raise InsufficientData(0, 1)
    valid = (sz >= 2) & np.isfinite(v)
    if not valid.any():
        if np.all(sz == 1):
            raise InvalidInput("Subgroups of one reading have no variance; use the individuals chart I_MR")
        raise InsufficientData(0, 1)
    if np.any(v[valid] < 0):
        raise ValueError("variances must be >= 0")
    dof_i = (sz[valid] - 1).astype("float64")
    cl = float(np.sum(dof_i * v[valid]) / np.sum(dof_i))
    if cl == 0.0:
        raise ZeroVariance("Every subgroup variance is 0, so no limits can be set (check the gauge resolution)")
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0

    def band(df):
        df = np.asarray(df, dtype="float64")
        return cl * chi2.ppf(hi_q, df) / df, cl * chi2.ppf(lo_q, df) / df

    n = int(sz[valid][0]) if np.all(sz[valid] == sz[valid][0]) else None
    df = float(n - 1) if n is not None else float(np.mean(sz[valid]) - 1.0)
    with np.errstate(all="ignore"):
        ucl, lcl = band(df)
        pu = np.full(len(sz), np.nan); pl = np.full(len(sz), np.nan)
        pu[valid], pl[valid] = band(sz[valid] - 1)
    k = int(valid.sum())
    if not (np.isfinite(ucl) and np.isfinite(lcl)):              # a non-finite quantile never reaches the client
        return S2Result(k, n, cl, alpha, df, None, None, float(np.sqrt(cl)), valid.tolist(), [None] * len(sz), [None] * len(sz),
                        k < TRIAL_BELOW_K, "QUANTILE_UNDEFINED")
    if not (0.0 <= lcl < cl < ucl):                              # post-calculation assertion: a controlled internal error, never odd limits
        from app.errors import LimitsInconsistent
        raise LimitsInconsistent(f"S2 limits broke 0 <= LCL < CL < UCL (LCL {lcl:g}, CL {cl:g}, UCL {ucl:g}); none are returned")
    return S2Result(k, n, cl, alpha, df, float(ucl), float(lcl), float(np.sqrt(cl)), valid.tolist(), pu.tolist(), pl.tolist(),
                    k < TRIAL_BELOW_K)


NORMALITY_P = 0.05


def normality_warning(values, keys) -> bool | None:
    """True when the baseline readings, centred on their subgroup mean, fail the Shapiro-Wilk normality test (p < 0.05); None
    when the test cannot be run (fewer than 3 readings in subgroups of two or more, or no variation). The chi-square limits
    of the S^2 chart are not robust to non-normal data."""
    from scipy.stats import shapiro
    x = np.asarray(values, dtype="float64")
    k = pd.Series(list(keys), dtype=object)
    centred = []
    for _, idx in pd.Series(range(len(x))).groupby(k, sort=False).groups.items():
        g = x[np.asarray(idx)]
        if len(g) >= 2:
            centred.extend((g - g.mean()).tolist())
    c = np.asarray(centred)
    if len(c) < 3 or np.ptp(c) == 0.0:
        return None
    return bool(shapiro(c).pvalue < NORMALITY_P)


I_METHODS = ("mr", "median_mr")        # default first
MEDIAN_MR_DIVISOR = 0.954
AUTOCORR_ABS_R1 = 0.5
AUTOCORR_MIN_N = 30


@dataclass(frozen=True)
class IChartResult:
    n: int
    cl: float                # mean of the baseline readings
    mrbar: float             # mean of the n - 1 span-2 moving ranges
    median_mr: float
    sigma: float             # MR_bar / d2(2), or median(MR) / 0.954
    sigma_method: str
    ucl: float
    lcl: float
    mr: list[float]          # the moving ranges in time order
    is_trial: bool


def i_chart_individuals(values, sigma_method: str = "mr") -> IChartResult:
    """Individuals (I) chart limits from the baseline readings in time order. CL = mean x; moving ranges MR_i = |x_i - x_(i-1)|
    (span 2, n - 1 of them); sigma hat = MR_bar / d2(2) with d2(2) = 2 / sqrt(pi) = 1.128379 at full precision (method 'mr'),
    or median(MR) / 0.954 (method 'median_mr', for baselines contaminated by a few jumps); UCL/LCL = CL +/- 3 sigma hat.
    Fewer than 2 readings raise InsufficientData(n, 2); sigma hat = 0 raises ZeroVariance. Not rounded."""
    if sigma_method not in I_METHODS:
        raise ValueError(f"sigma_method must be one of {I_METHODS}, got {sigma_method!r}")
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    mr = np.abs(np.diff(x))
    mrbar, med = float(np.mean(mr)), float(np.median(mr))
    sigma = mrbar / constants.d2(2) if sigma_method == "mr" else med / MEDIAN_MR_DIVISOR
    if sigma == 0.0:
        raise ZeroVariance("The moving ranges are 0, so no limits can be set (check the gauge resolution)")
    cl = float(np.mean(x))
    return IChartResult(len(x), cl, mrbar, med, sigma, sigma_method, cl + 3.0 * sigma, cl - 3.0 * sigma, mr.tolist(),
                        len(x) < 20)


def lag1_autocorrelation(values) -> float | None:
    """Sample lag-1 autocorrelation r1 = sum_{t=1}^{n-1} (x_t - xbar)(x_(t+1) - xbar) / sum_{t=1}^{n} (x_t - xbar)^2 of the
    readings in time order. None when n < 2 or the readings do not vary."""
    x = np.asarray(values, dtype="float64")
    if len(x) < 2:
        return None
    c = x - x.mean()
    den = float(np.sum(c * c))
    return None if den == 0.0 else float(np.sum(c[:-1] * c[1:]) / den)


def autocorrelation_check(values) -> tuple[float | None, bool]:
    """(r1, warning): warning when |r1| > 0.5 with at least 30 readings."""
    r1 = lag1_autocorrelation(values)
    return r1, bool(r1 is not None and len(values) >= AUTOCORR_MIN_N and abs(r1) > AUTOCORR_ABS_R1)


def readings_normality_warning(values) -> bool | None:
    """True when the readings fail the Shapiro-Wilk test (p < 0.05): an individuals chart has no averaging to protect its
    limits from non-normal data. None with fewer than 3 readings or no variation."""
    from scipy.stats import shapiro
    x = np.asarray(values, dtype="float64")
    if len(x) < 3 or np.ptp(x) == 0.0:
        return None
    return bool(shapiro(x).pvalue < NORMALITY_P)


OVERALL_TRIAL_BELOW_N = 30
OVERALL_RATIO_ADEQUATE_BELOW = 1.2
RUNS_MIN_READINGS = 10
RUNS_Z = 1.96


@dataclass(frozen=True)
class IOverallResult:
    n: int
    cl: float                # mean of the baseline readings
    sigma: float             # s, the sample standard deviation (divisor n - 1), NOT divided by c4
    ucl: float
    lcl: float
    sigma_mr: float          # MR_bar / d2(2), for comparison
    ratio_overall_to_mr: float | None   # s / sigma_mr
    suggest_i_mr: bool       # ratio < 1.2: the standard I-MR chart is adequate
    runs_test_failed: bool | None       # baseline step change / drift (Wald-Wolfowitz about the median); None if not testable
    is_trial: bool           # fewer than 30 baseline readings


def runs_test_median(values) -> tuple[float, bool] | None:
    """Wald-Wolfowitz runs test about the median: readings above / below the median form runs (readings equal to the median
    are dropped). With n1 above, n2 below and R runs: mu = 2 n1 n2 / (n1 + n2) + 1,
    var = 2 n1 n2 (2 n1 n2 - n1 - n2) / ((n1 + n2)^2 (n1 + n2 - 1)), z = (R - mu) / sqrt(var). Fails when |z| > 1.96.
    Returns (z, failed), or None with fewer than 10 readings or when all remaining readings lie on one side."""
    x = np.asarray(values, dtype="float64")
    if len(x) < RUNS_MIN_READINGS:
        return None
    side = x[x != np.median(x)] > np.median(x)
    n1, n2 = int(side.sum()), int((~side).sum())
    if n1 == 0 or n2 == 0 or n1 + n2 < 3:
        return None
    runs = 1 + int(np.sum(side[1:] != side[:-1]))
    mu = 2.0 * n1 * n2 / (n1 + n2) + 1.0
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1.0))
    if var <= 0.0:
        return None
    z = (runs - mu) / float(np.sqrt(var))
    return z, bool(abs(z) > RUNS_Z)


def i_chart_with_overall_limits(values) -> IOverallResult:
    """Individuals chart with overall-sigma limits: CL = mean x, UCL/LCL = CL +/- 3 s, s the sample standard deviation of the
    baseline readings (divisor n - 1, no c4). s contains drift, so this chart cannot see slow drift: pair it with a trend
    check. Fewer than 2 readings raise InsufficientData(n, 2); s = 0 raises ZeroVariance. Trial below 30 readings. Also
    returns sigma_mr = MR_bar / d2(2) and ratio_overall_to_mr = s / sigma_mr (None when sigma_mr = 0). Not rounded."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    s = float(np.std(x, ddof=1))
    if s == 0.0:
        raise ZeroVariance("All baseline readings are equal, so no limits can be set (check the gauge resolution)")
    sigma_mr = float(np.mean(np.abs(np.diff(x))) / constants.d2(2))
    ratio = s / sigma_mr if sigma_mr > 0 else None
    cl = float(np.mean(x))
    rt = runs_test_median(x)
    return IOverallResult(len(x), cl, s, cl + 3.0 * s, cl - 3.0 * s, sigma_mr, ratio,
                          ratio is not None and ratio < OVERALL_RATIO_ADEQUATE_BELOW,
                          None if rt is None else rt[1], len(x) < OVERALL_TRIAL_BELOW_N)


@dataclass(frozen=True)
class MRChartResult:
    n: int                   # readings
    mr: list[float]          # MR_i = |x_i - x_(i-1)|, i >= 2
    cl: float                # MR_bar
    ucl: float               # D4(2) MR_bar, D4(2) = 3.266532 at full precision
    lcl: float               # 0: D3(2) = 0 is a clamp
    lcl_is_clamped: bool
    sigma: float             # MR_bar / d2(2)


def moving_range_mr_chart(values, mrbar: float | None = None) -> MRChartResult:
    """Moving-range (MR) chart. Plotted point MR_i = |x_i - x_(i-1)| (span 2, i >= 2). CL = MR_bar (the mean of the baseline
    moving ranges, or the given frozen MR_bar), UCL = D4(2) MR_bar with D4(2) = 3.266532 (not the rounded 3.267), LCL = 0
    (D3(2) = 0, a clamp: no low-side signal). Successive moving ranges are correlated, so only beyond-UCL applies.
    Fewer than 2 readings raise InsufficientData(n, 2); MR_bar = 0 raises ZeroVariance. Not rounded."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    mr = np.abs(np.diff(x))
    mbar = float(np.mean(mr)) if mrbar is None else float(mrbar)
    if not (np.isfinite(mbar) and mbar >= 0):
        raise ValueError("mrbar must be finite and >= 0")
    if mbar == 0.0:
        raise ZeroVariance("The moving ranges are 0, so no limits can be set (check the gauge resolution)")
    return MRChartResult(len(x), mr.tolist(), mbar, constants.D4(2) * mbar, 0.0, True, mbar / constants.d2(2))


A2_MEDIAN = constants.A2_MEDIAN        # AIAG A2-tilde: the read-only table in constants.py (looked up, never computed)
MEDIAN_MAX_N = 10


@dataclass(frozen=True)
class MedianChartResult:
    n: int
    k: int
    cl: float                # mean of the subgroup medians
    rbar: float
    a2_median: float         # A2-tilde(n)
    ucl: float
    lcl: float
    sigma: float             # A2-tilde R_bar / 3
    is_trial: bool


def median_chart_x_r(medians, ranges, sizes) -> MedianChartResult:
    """Median chart (X~-R). Plotted point X~_j = the subgroup median (the mean of the middle pair for even n). CL = mean of
    the subgroup medians; UCL/LCL = CL +/- A2~(n) R_bar with the AIAG A2~ table for n = 2..10 (1.880, 1.187, 0.796, 0.691,
    0.548, 0.508, 0.433, 0.412, 0.362); sigma = A2~ R_bar / 3. Constant n required (unequal sizes raise 409
    UNEQUAL_SUBGROUP_SIZE); n = 1 or n above 10 raise InvalidInput; R_bar = 0 raises ZeroVariance. Not rounded."""
    med = np.asarray(medians, dtype="float64")
    rg = np.asarray(ranges, dtype="float64")
    if med.ndim != 1 or med.shape != rg.shape or np.asarray(sizes).shape != med.shape:
        raise ValueError("medians, ranges and sizes must be 1-D with the same length")
    if not (np.all(np.isfinite(med)) and np.all(np.isfinite(rg)) and np.all(rg >= 0)):
        raise ValueError("medians and ranges must be finite and ranges >= 0")
    n = check_constant_size(sizes)
    if n > MEDIAN_MAX_N:
        raise InvalidInput(f"Subgroup size {n} is above {MEDIAN_MAX_N}: the median chart is for subgroups of 2 to 10; use X-bar/S")
    rbar = float(np.mean(rg))
    if rbar == 0.0:
        raise ZeroVariance("Every subgroup range is 0, so no limits can be set (check the gauge resolution)")
    cl = float(np.mean(med))
    a = constants.A2_median(n)
    return MedianChartResult(n, len(med), cl, rbar, a, cl + a * rbar, cl - a * rbar, a * rbar / 3.0, len(med) < TRIAL_BELOW_K)


MIDRANGE_METHODS = ("midrange_within", "midrange_between")   # default first
MIDRANGE_MAX_N = 6


@dataclass(frozen=True)
class MidrangeResult:
    n: int
    k: int
    cl: float                # mean of the subgroup midranges
    rbar: float
    sigma_w: float           # within-subgroup sigma R_bar / d2(n)
    e_m: float               # e_M(n): sd of the midrange of n standard normal values
    sigma: float             # sigma of a plotted midrange: e_M sigma_w ('midrange_within') or s(M) ('midrange_between')
    sigma_method: str
    ucl: float
    lcl: float
    is_trial: bool


def midrange_chart(midranges, ranges, sizes, sigma_method: str = "midrange_within") -> MidrangeResult:
    """Midrange chart. Plotted point M_j = (x_max + x_min) / 2; CL = M_bar. Limits come from the within-subgroup sigma, not from
    the scatter of the plotted points: UCL/LCL = M_bar +/- 3 e_M(n) sigma_w with sigma_w = R_bar / d2(n) and e_M(n) the sd of
    the midrange of n standard normal values (CTRL_CONSTANTS.MIDRANGE_SD, here constants.midrange_sd). The source's form
    M_bar +/- 3 s(M) (s the sample standard deviation of the midranges, divisor k - 1) is the labelled 'midrange_between' option
    (needs 2 subgroups). Constant n required (409 otherwise); n = 1 or n above 6 raise InvalidInput; R_bar = 0 (or s(M) = 0)
    raises ZeroVariance. Not rounded."""
    if sigma_method not in MIDRANGE_METHODS:
        raise ValueError(f"sigma_method must be one of {MIDRANGE_METHODS}, got {sigma_method!r}")
    m = np.asarray(midranges, dtype="float64")
    rg = np.asarray(ranges, dtype="float64")
    if m.ndim != 1 or m.shape != rg.shape or np.asarray(sizes).shape != m.shape:
        raise ValueError("midranges, ranges and sizes must be 1-D with the same length")
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(rg)) and np.all(rg >= 0)):
        raise ValueError("midranges and ranges must be finite and ranges >= 0")
    n = check_constant_size(sizes)
    if n > MIDRANGE_MAX_N:
        raise InvalidInput(f"Subgroup size {n} is above {MIDRANGE_MAX_N}: the midrange chart is for subgroups of 2 to 6")
    rbar = float(np.mean(rg))
    if rbar == 0.0:
        raise ZeroVariance("Every subgroup range is 0, so no limits can be set (check the gauge resolution)")
    sigma_w = rbar / d2_n(n)
    e_m = constants.midrange_sd(n)
    if sigma_method == "midrange_within":
        sigma = e_m * sigma_w
    else:
        if len(m) < 2:
            raise InsufficientData(len(m), 2)
        sigma = float(np.std(m, ddof=1))
        if sigma == 0.0:
            raise ZeroVariance("All subgroup midranges are equal, so no between-subgroup limits can be set")
    cl = float(np.mean(m))
    return MidrangeResult(n, len(m), cl, rbar, sigma_w, e_m, sigma, sigma_method, cl + 3.0 * sigma, cl - 3.0 * sigma,
                          len(m) < TRIAL_BELOW_K)


@dataclass(frozen=True)
class MamrResult:
    ma: list[float]          # MA_i = mean of the last w_eff readings ending at i
    w_eff: list[int]         # min(position in the current window run, w)
    restarted: list[bool]    # True where a time gap restarted the window


def moving_average_chart_mamr(values, times, w: int, gap_multiple: float = 3.0) -> MamrResult:
    """Moving averages of individual readings in time order. MA_i = mean of the last min(i, w) readings ending at i: the early
    points use fewer readings (w_eff < w) and are never dropped. A gap between successive readings longer than
    gap_multiple x the median interval of the series restarts the window (that reading has w_eff = 1). The caller leaves
    excluded readings out, so they are skipped, not averaged as zero. Limits at point i: CL +/- 3 sigma / sqrt(w_eff)."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if isinstance(w, bool) or int(w) != w or w < 2:
        raise ValueError("the span w must be an integer >= 2")
    if not gap_multiple > 0:
        raise ValueError("gap_multiple must be > 0")
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    if len(t) != len(x):
        raise ValueError("values and times must have the same length")
    restart = np.zeros(len(x), dtype=bool)
    if len(x) >= 2:
        gaps = t.diff().dt.total_seconds().to_numpy()[1:]
        interval = float(np.median(gaps))
        if interval > 0:
            restart[1:] = gaps > gap_multiple * interval
    ma, weff = [], []
    start = 0
    for i in range(len(x)):
        if restart[i]:
            start = i
        lo = max(start, i - int(w) + 1)
        ma.append(float(np.mean(x[lo:i + 1])))
        weff.append(i - lo + 1)
    return MamrResult(ma, weff, restart.tolist())


THREE_WAY_MIN_SUBGROUPS = 3     # fewer subgroups cannot separate the between from the within component
THREE_WAY_R_MAX_N = 8      # equal n up to 8: R chart / R_bar; above: S chart / S_bar


@dataclass(frozen=True)
class ThreeWayResult:
    k: int
    n: float                    # common size, or the harmonic mean of the sizes when they differ
    equal_n: bool
    within_method: str          # 'rbar' | 'sbar' | 'pooled'
    approximate: bool           # unequal n: harmonic mean of n in the subtraction
    cl: float                   # x double-bar: mean of the subgroup means
    mrbar_of_means: float
    sigma_xbar: float           # MR_bar(xbar) / d2(2): sigma of the subgroup means
    sigma_within: float         # sigma_w
    sigma_between: float        # sigma_b = sqrt(max(0, sigma_xbar^2 - sigma_w^2 / n))
    sigma_bw: float             # sqrt(sigma_b^2 + sigma_w^2)
    pct_between: float          # 100 sigma_b^2 / (sigma_b^2 + sigma_w^2)
    between_clamped: bool       # sigma_xbar^2 < sigma_w^2 / n: no detectable between component, recommend the ordinary X-bar
    rbar: float | None          # when within_method is 'rbar'
    sbar: float | None          # when within_method is 'sbar'
    ucl: float                  # means panel: cl + 3 sigma_xbar
    lcl: float
    is_trial: bool


def three_way_chart_between_and_within(xbar, r, s, sizes) -> ThreeWayResult:
    """Three-way (I-MR-R/S, between / within) chart from the k baseline subgroups: means xbar_j, ranges r_j, standard
    deviations s_j, sizes n_j. sigma_w = R_bar / d2(n) (equal n of 2..8), S_bar / c4(n) (equal n above 8) or the pooled
    s_p / c4(d) (unequal n). sigma_xbar = MR_bar(xbar) / d2(2) from consecutive subgroup means; sigma_b =
    sqrt(max(0, sigma_xbar^2 - sigma_w^2 / n)) with n the harmonic mean for unequal sizes (flagged approximate);
    sigma_BW = sqrt(sigma_b^2 + sigma_w^2); pct_between = 100 sigma_b^2 / (sigma_b^2 + sigma_w^2). Means panel limits
    CL +/- 3 sigma_xbar, MR panel UCL = D4(2) MR_bar(xbar). All means equal gives sigma_xbar = 0, sigma_b = 0 and
    between_clamped. Fewer than 3 subgroups raise InsufficientData(k, 3); every subgroup of one reading raises InvalidInput;
    sigma_w = 0 raises ZeroVariance. Not rounded."""
    x = np.asarray(xbar, dtype="float64")
    sz = np.asarray(sizes, dtype="int64")
    rg = np.asarray([np.nan if v is None else v for v in r], dtype="float64")
    sd = np.asarray([np.nan if v is None else v for v in s], dtype="float64")
    if x.ndim != 1 or not (x.shape == sz.shape == rg.shape == sd.shape):
        raise ValueError("xbar, r, s and sizes must be 1-D with the same length")
    k = len(x)
    if k < THREE_WAY_MIN_SUBGROUPS:
        raise InsufficientData(k, THREE_WAY_MIN_SUBGROUPS)
    if not np.all(np.isfinite(x)) or np.any(sz < 1):
        raise ValueError("xbar must be finite and n >= 1")
    if np.all(sz == 1):
        raise InvalidInput("Subgroups of one reading have no within-subgroup spread; use the individuals chart I_MR")
    equal = bool(np.all(sz == sz[0]))
    rbar = sbar = None
    if equal:
        n = float(sz[0])
        if int(sz[0]) <= THREE_WAY_R_MAX_N:
            method, rbar = "rbar", float(np.mean(rg))
            sigma_w = rbar / d2_n(int(sz[0]))
        else:
            method, sbar = "sbar", float(np.mean(sd))
            sigma_w = sbar / c4_n(int(sz[0]))
        if sigma_w == 0.0:
            raise ZeroVariance("Every subgroup has zero spread, so sigma_within is 0 (check the gauge resolution)")
    else:
        method = "pooled"
        n = float(k / np.sum(1.0 / sz))
        sigma_w = limits_for_variable_subgroup_sizes(sz, x, sd).sigma           # pooled s_p / c4(d)
    mrbar = float(np.mean(np.abs(np.diff(x))))
    sigma_x = mrbar / constants.d2(2)
    excess = sigma_x ** 2 - sigma_w ** 2 / n
    clamped = bool(excess < 0.0)
    var_b = 0.0 if clamped else float(excess)
    total = var_b + sigma_w ** 2
    cl = float(np.mean(x))
    return ThreeWayResult(k, n, equal, method, not equal, cl, mrbar, sigma_x, sigma_w, float(np.sqrt(var_b)),
                          float(np.sqrt(total)), 100.0 * var_b / total, clamped, rbar, sbar, cl + 3.0 * sigma_x,
                          cl - 3.0 * sigma_x, k < TRIAL_BELOW_K)


TREND_MIN_POINTS = 3
TREND_MR_FROM_N = 20
TREND_SLOPE_T = 2.0


@dataclass(frozen=True)
class TrendResult:
    n: int
    intercept: float         # a
    slope: float             # b
    s_e: float               # sqrt(SSE / (n - 2))
    sse: float
    r_squared: float
    se_slope: float          # s_e / sqrt(Sxx)
    slope_significant: bool  # |b| / se(b) >= 2
    sigma: float             # s_e (n < 20), or mean |residual moving range| / d2(2) (n >= 20)
    sigma_method: str        # 'trend_se' | 'trend_mr_residuals'
    residuals: list[float]
    residual_pattern: bool | None   # the median runs test on the residuals failed (non-linear wear); None if not testable
    is_trial: bool


def parts_since_reset(times, reset_times) -> list[int]:
    """t_index of each reading (in time order): the 1-based count of readings since the last reset event (parts since tool
    change). A reset at or before a reading's time starts a new run; the first reading after it has t_index 1."""
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    resets = np.sort(pd.to_datetime(pd.Series(list(reset_times))).to_numpy()) if len(list(reset_times)) else np.array([], dtype="datetime64[ns]")
    out: list[int] = []
    run, count = -1, 0
    for ts in t.to_numpy():
        r = int(np.searchsorted(resets, ts, side="right"))     # resets with time <= ts
        count = count + 1 if r == run else 1
        run = r
        out.append(count)
    return out


def validate_t_index(t) -> None:
    """t_index is the count of readings since the last reset: 1, 2, 3, ... and it may only drop back to 1 (a reset recorded in FACT_EVENT).
    A duplicate, a gap or any other drop (unsorted) raises BadArgument (400) naming the position."""
    tt = np.asarray(t, dtype="float64")
    for i in range(1, len(tt)):
        if tt[i] == 1.0:
            continue                                            # a reset starts a new run
        if tt[i] != tt[i - 1] + 1.0:
            raise BadArgument(f"t_index at position {i} is {tt[i]:g} after {tt[i - 1]:g}: it must count 1, 2, 3, ... and may only restart at 1 after a reset", index=i)


def trend_regression_chart(t, y) -> TrendResult:
    """Trend (regression) chart fit on the baseline: y_hat = a + b t by ordinary least squares, b = sum (t - t_bar)(y - y_bar) /
    sum (t - t_bar)^2, a = y_bar - b t_bar; s_e = sqrt(SSE / (n - 2)) with SSE = sum (y - y_hat)^2. Limits y_hat(t) +/- 3 sigma
    (sloped, parallel), sigma = s_e, or from 20 readings mean(|e_i - e_(i-1)|) / d2(2) of the residuals in time order. Fewer than 3
    points raise InsufficientData(n, 3); all t equal raise SlopeUndefined; a perfect fit (s_e = 0) raises ZeroVariance. Not rounded."""
    tt = np.asarray(t, dtype="float64")
    yy = np.asarray(y, dtype="float64")
    if tt.ndim != 1 or tt.shape != yy.shape or not (np.all(np.isfinite(tt)) and np.all(np.isfinite(yy))):
        raise ValueError("t and y must be finite 1-D sequences of the same length")
    n = len(tt)
    if n < TREND_MIN_POINTS:
        raise InsufficientData(n, TREND_MIN_POINTS)
    if len(tt) and not (np.all(tt == tt[0])):
        validate_t_index(tt)
    tc, yc = tt - tt.mean(), yy - yy.mean()
    sxx = float(np.sum(tc * tc))
    if sxx == 0.0:
        raise SlopeUndefined("All t values are equal, so the slope is undefined")
    b = float(np.sum(tc * yc) / sxx)
    a = float(yy.mean() - b * tt.mean())
    res = yy - (a + b * tt)
    sse, sst = float(np.sum(res * res)), float(np.sum(yc * yc))
    if sse == 0.0 or sse <= 1e-18 * sst:
        raise ZeroVariance("The readings lie on a perfect line (s_e = 0), so no limits can be set")
    s_e = float(np.sqrt(sse / (n - 2)))
    se_b = s_e / float(np.sqrt(sxx))
    if n >= TREND_MR_FROM_N:
        sigma, method = float(np.mean(np.abs(np.diff(res))) / constants.d2(2)), "trend_mr_residuals"
        if sigma == 0.0:
            raise ZeroVariance("The residual moving ranges are 0, so no limits can be set")
    else:
        sigma, method = s_e, "trend_se"
    rt = runs_test_median(res)
    return TrendResult(n, a, b, s_e, sse, 1.0 - sse / sst if sst > 0 else 0.0, se_b, bool(abs(b) / se_b >= TREND_SLOPE_T),
                       sigma, method, res.tolist(), None if rt is None else rt[1], n < TRIAL_BELOW_K)


def projected_spec_crossing(intercept: float, slope: float, lsl: float | None, usl: float | None) -> tuple[int | None, str | None]:
    """First whole t_index >= 1 at which the fitted line reaches the specification limit it is heading for: the USL for a rising
    line, the LSL for a falling one. (None, None) for a flat line or when that limit is not defined."""
    if slope > 0 and usl is not None:
        return max(1, int(np.ceil((usl - intercept) / slope))), "USL"
    if slope < 0 and lsl is not None:
        return max(1, int(np.ceil((lsl - intercept) / slope))), "LSL"
    return None, None


AR1_MIN_N = 30
AR1_MAX_ABS_PHI = 0.95
MK_Z = 1.96
IRREGULAR_FACTOR = 3.0


@dataclass(frozen=True)
class ResidualResult:
    n: int
    phi: float
    c: float
    predicted: list[float | None]    # c + phi x_(t-1); None for the first reading
    residuals: list[float | None]    # e_t = x_t - predicted; None for the first reading
    sigma_e: float                   # MR_bar(e) / d2(2)
    ucl: float                       # + 3 sigma_e   (CL = 0)
    lcl: float                       # - 3 sigma_e
    residual_mean: float             # 0 for the least-squares fit
    residual_r1: float | None        # lag-1 autocorrelation of the residuals
    phi_ok: bool                     # |phi| < 0.95
    mk_z: float                      # Mann-Kendall z of the readings in order
    trend_significant: bool          # |z| > 1.96
    stationary: bool                 # phi_ok and not trend_significant


def mann_kendall_z(values) -> float:
    """Mann-Kendall trend statistic z of the readings in order: S = sum_{i<j} sign(x_j - x_i), var(S) = [n(n-1)(2n+5) -
    sum_t t(t-1)(2t+5)] / 18 over the tie groups, z = (S - sign(S)) / sqrt(var) (0 when S = 0)."""
    x = np.asarray(values, dtype="float64")
    n = len(x)
    if n < 3:
        return 0.0
    s = float(np.sum(np.sign(x[None, :] - x[:, None])[np.triu_indices(n, 1)]))
    _, counts = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - float(np.sum(counts * (counts - 1) * (2 * counts + 5)))) / 18.0
    if s == 0.0 or var <= 0.0:
        return 0.0
    return (s - np.sign(s)) / float(np.sqrt(var))


def residual_chart_for_slow_moving_data(values, min_n: int = AR1_MIN_N) -> ResidualResult:
    """Residual (special-cause) chart for autocorrelated individual readings. Model x_t = c + phi x_(t-1) + e_t, c and phi estimated
    together by least squares of x_t on x_(t-1) over the baseline (conditional least squares: the residuals average zero);
    e_t = x_t - (c + phi x_(t-1)) for t >= 2; sigma_e = MR_bar(e) / d2(2); CL = 0, limits +/- 3 sigma_e. The shortcut phi = r1,
    c = x_bar (1 - r1) is biased toward zero and is not used. stationary needs |phi| < 0.95 and no significant Mann-Kendall
    trend (|z| > 1.96). Fewer than min_n (30) readings raise InsufficientData(n, min_n); constant readings or sigma_e = 0 raise
    ZeroVariance. Not rounded."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    n = len(x)
    if n < max(min_n, 3):
        raise InsufficientData(n, max(min_n, 3))
    prev, cur = x[:-1], x[1:]
    pc = prev - prev.mean()
    sxx = float(np.sum(pc * pc))
    if sxx == 0.0:
        raise ZeroVariance("The readings do not vary, so no limits can be set")
    phi = float(np.sum(pc * (cur - cur.mean())) / sxx)
    c = float(cur.mean() - phi * prev.mean())
    e = cur - (c + phi * prev)
    sigma_e = float(np.mean(np.abs(np.diff(e))) / constants.d2(2))
    if sigma_e == 0.0:
        raise ZeroVariance("The residual moving ranges are 0, so no limits can be set")
    z = mann_kendall_z(x)
    phi_ok, trend = bool(abs(phi) < AR1_MAX_ABS_PHI), bool(abs(z) > MK_Z)
    return ResidualResult(n, phi, c, [None] + (c + phi * prev).tolist(), [None] + e.tolist(), sigma_e, 3.0 * sigma_e,
                          -3.0 * sigma_e, float(e.mean()), lag1_autocorrelation(e), phi_ok, z, trend, phi_ok and not trend)


def irregular_sampling(times) -> bool:
    """True when any gap between successive readings is more than 3 times, or less than a third of, the median gap."""
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    if len(t) < 3:
        return False
    gaps = t.diff().dt.total_seconds().to_numpy()[1:]
    med = float(np.median(gaps))
    if med <= 0:
        return True
    return bool(np.any(gaps > IRREGULAR_FACTOR * med) or np.any(gaps < med / IRREGULAR_FACTOR))


ZMR_MIN_BASELINE = 5


@dataclass(frozen=True)
class ProductEstimate:
    product_id: str | None
    target: float | None         # T_p: the product's baseline mean, or the historical value
    sigma: float | None          # sigma_p: MR_bar within the product / d2(2), or the historical value
    n: int                       # baseline readings of the product
    sigma_source: str | None     # 'by_product' | 'historical'; None when the product cannot be evaluated
    evaluable: bool


def _product_key(p):
    return None if p is None or (isinstance(p, float) and np.isnan(p)) or p is pd.NA else str(p)


def product_estimates(values, products, historical=None, min_n: int = ZMR_MIN_BASELINE) -> dict:
    """Per-product centre and within sigma from the baseline readings in time order: T_p = mean, sigma_p = MR_bar / d2(2)
    ('by_product'). A product with fewer than 5 baseline readings has no estimate (not evaluable) unless the configuration gives
    historical values {product_id: (target, sigma)}, which replace the baseline ones ('historical'). Not rounded."""
    x = np.asarray(values, dtype="float64")
    keys = [_product_key(p) for p in products]
    if len(x) != len(keys):
        raise ValueError("values and products must have the same length")
    out: dict = {}
    for key in dict.fromkeys(keys):
        v = x[[i for i, k in enumerate(keys) if k == key]]
        n = len(v)
        if historical and key in historical:
            t, sg = historical[key]
            out[key] = ProductEstimate(key, float(t), float(sg), n, "historical", True)
        elif n >= min_n:
            out[key] = ProductEstimate(key, float(np.mean(v)), float(np.mean(np.abs(np.diff(v))) / constants.d2(2)), n,
                                       "by_product", True)
        else:
            out[key] = ProductEstimate(key, None, None, n, None, False)
    for key, (t, sg) in (historical or {}).items():
        out.setdefault(key, ProductEstimate(key, float(t), float(sg), 0, "historical", True))
    return out


@dataclass(frozen=True)
class ZmrResult:
    z: list[float | None]
    reason: list[str | None]         # None | 'NO_BASELINE' | 'ZERO_VARIANCE'
    mr_z: list[float | None]         # |Z_i - Z_(i-1)| over successive evaluated points (across products)
    target: list[float | None]
    sigma_p: list[float | None]
    evaluated: list[bool]
    missing_baseline: list[str | None]   # products with readings that cannot be evaluated
    n_no_product: int = 0                # readings with a NULL product_id: rejected (reason NO_PRODUCT) and counted here


def short_run_chart_z_mr(values, products, estimates) -> ZmrResult:
    """Short-run standardised individuals chart: Z_i = (x_i - T_p) / sigma_p for the point's product. A product without an estimate
    (no baseline, or under 5 readings and no historical sigma) is not evaluated (Z null, reason NO_BASELINE); sigma_p = 0 gives Z
    null with reason ZERO_VARIANCE. MR of Z is taken between successive evaluated points, whatever their products. The
    standardised points are then judged against the fixed limits CL 0, UCL +3, LCL -3. Not rounded."""
    x = np.asarray(values, dtype="float64")
    keys = [_product_key(p) for p in products]
    if len(x) != len(keys):
        raise ValueError("values and products must have the same length")
    z, reason, tg, sg, ev = [], [], [], [], []
    n_no_product = 0
    for xi, k in zip(x, keys):
        est = estimates.get(k)
        if k is None:                                     # a reading without a product cannot be standardised: rejected and counted
            z.append(None); reason.append("NO_PRODUCT"); tg.append(None); sg.append(None); ev.append(False)
            n_no_product += 1
        elif est is None or not est.evaluable:
            z.append(None); reason.append("NO_BASELINE"); tg.append(None if est is None else est.target)
            sg.append(None if est is None else est.sigma); ev.append(False)
        elif est.sigma == 0.0:
            z.append(None); reason.append("ZERO_VARIANCE"); tg.append(est.target); sg.append(0.0); ev.append(False)
        else:
            z.append(float((xi - est.target) / est.sigma)); reason.append(None); tg.append(est.target); sg.append(est.sigma)
            ev.append(True)
    mr, prev = [], None
    for zi in z:
        if zi is None:
            mr.append(None)
        else:
            mr.append(None if prev is None else abs(zi - prev))
            prev = zi
    missing = list(dict.fromkeys(k for k, e in zip(keys, ev) if not e and estimates.get(k) is None or
                                 (not e and not estimates[k].evaluable)))
    return ZmrResult(z, reason, mr, tg, sg, ev, missing, n_no_product)


@dataclass(frozen=True)
class StandardizedXbarResult:
    k: int
    mu: float                # baseline centre: the weighted grand mean sum n_i xbar_i / sum n_i
    sigma_within: float      # pooled s_p / c4(sum(n_i - 1) + 1): never the overall standard deviation of all readings
    z: list[float]           # the baseline subgroups' own Z
    mean_n: float
    is_trial: bool


def standardized_z(xbar, n, mu: float, sigma: float) -> list[float]:
    """Z_i = (xbar_i - mu) / (sigma / sqrt(n_i)). A subgroup of one reading (n_i = 1) uses sigma directly. sigma = 0 raises
    ZeroVariance. Not rounded."""
    if not (np.isfinite(sigma) and sigma > 0):
        raise ZeroVariance("sigma is 0, so Z cannot be formed")
    x = np.asarray(xbar, dtype="float64")
    sz = np.asarray(n, dtype="float64")
    if x.shape != sz.shape:
        raise ValueError("xbar and n must have the same length")
    if np.any(sz < 1) or not np.all(np.isfinite(sz)):
        raise BadArgument(f"subgroup size at index {int(np.flatnonzero((sz < 1) | ~np.isfinite(sz))[0])} must be >= 1: Z divides by sqrt(n)")
    return ((x - mu) / (sigma / np.sqrt(sz))).tolist()


def standardized_x_bar_chart(xbar, s, n) -> StandardizedXbarResult:
    """Standardised X-bar chart for subgroups of varying size. Z_i = (xbar_i - mu) / (sigma / sqrt(n_i)) with mu the baseline
    weighted grand mean and sigma the within sigma s_p / c4(sum(n_i - 1) + 1) pooled over the baseline subgroups (a one-reading
    subgroup adds nothing to s_p and uses sigma directly). CL = 0, limits +/-3, zones at +/-1 and +/-2: all Z share one
    distribution, so zone rules are valid. No subgroup with two or more readings raises InsufficientData(0, 1); sigma = 0 raises
    ZeroVariance. Not rounded."""
    v = limits_for_variable_subgroup_sizes(n, xbar, s)          # weighted centre and pooled sigma
    sizes = np.asarray(n, dtype="int64")
    return StandardizedXbarResult(len(sizes), v.cl, v.sigma, standardized_z(xbar, sizes, v.cl, v.sigma),
                                  float(np.mean(sizes)), len(sizes) < TRIAL_BELOW_K)


RUN_MIN_READINGS = 20
RUN_EXACT_MAX_N = 20
RUN_ALPHA = 0.05


@dataclass(frozen=True)
class RunChartResult:
    median: float
    sides: list[int]                 # +1 above the median, -1 below, 0 exactly on it (omitted from run counting)
    n_above: int
    n_below: int
    n_on_median: int
    runs: int
    expected_runs: float
    longest_run: int
    z: float | None
    p_value: float | None            # two-sided
    p_method: str | None             # 'exact' (n1, n2 <= 20) | 'normal'
    verdict: str | None              # 'random' | 'too_few_runs' | 'too_many_runs'
    verdict_reason: str | None       # why the verdict is null
    verdict_reason_code: str | None = None   # ALL_EQUAL | ONE_SIDED | TOO_FEW_READINGS | TEST_UNDEFINED when the verdict is null


def _runs_pmf(n1: int, n2: int) -> dict[int, float]:
    """Exact distribution of the number of runs R in a random arrangement of n1 + n2 two-sign readings."""
    from math import comb
    total = comb(n1 + n2, n1)
    out = {}
    for r in range(2, n1 + n2 + 1):
        if r % 2 == 0:
            k = r // 2
            ways = 2 * comb(n1 - 1, k - 1) * comb(n2 - 1, k - 1)
        else:
            k = (r - 1) // 2
            ways = comb(n1 - 1, k) * comb(n2 - 1, k - 1) + comb(n1 - 1, k - 1) * comb(n2 - 1, k)
        if ways:
            out[r] = ways / total
    return out


def run_chart(values) -> RunChartResult:
    """Run chart: readings in time order around their median, no control limits. Each reading is above (+1), below (-1) or exactly
    on (0) the median; readings on the median are omitted from run counting (and counted). A run is a maximal sequence of
    consecutive same-sign readings. With n1 above and n2 below: E[R] = 2 n1 n2 / (n1 + n2) + 1,
    Var[R] = 2 n1 n2 (2 n1 n2 - n1 - n2) / ((n1 + n2)^2 (n1 + n2 - 1)), z = (R - E[R]) / sqrt(Var[R]). The two-sided p-value is
    exact (twice the smaller tail of the runs distribution) when n1 and n2 are both <= 20, otherwise the normal approximation.
    verdict (alpha 0.05): 'too_few_runs' / 'too_many_runs' when p < alpha, else 'random'; null with fewer than 20 readings, when
    all readings are equal, or when n1 or n2 is 0. No readings raise InsufficientData(0, 1)."""
    from scipy.stats import norm
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if len(x) == 0:
        raise InsufficientData(0, 1)
    med = float(np.median(x))
    sides = np.sign(x - med).astype(int)
    n1, n2, n0 = int((sides > 0).sum()), int((sides < 0).sum()), int((sides == 0).sum())
    signs = sides[sides != 0]
    runs = longest = 0
    prev, cur = 0, 0
    for sg in signs:
        cur = cur + 1 if sg == prev else 1
        runs += int(sg != prev)
        prev = sg
        longest = max(longest, cur)
    if n1 + n2 == 1:                                   # the variance denominator (n1 + n2 - 1) would be zero
        raise InsufficientData(1, 2, "Only one reading lies off the median, so the runs test has no variance")
    if n1 == 0 or n2 == 0:
        reason = "all readings are equal" if n1 + n2 == 0 else "test undefined: all readings lie on one side of the median"
        return RunChartResult(med, sides.tolist(), n1, n2, n0, runs, 0.0 if n1 + n2 == 0 else 1.0, longest, None, None, None,
                              None, reason, "ALL_EQUAL" if n1 + n2 == 0 else "ONE_SIDED")
    expected = 2.0 * n1 * n2 / (n1 + n2) + 1.0
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1.0))
    z = (runs - expected) / float(np.sqrt(var)) if var > 0 else None
    if n1 <= RUN_EXACT_MAX_N and n2 <= RUN_EXACT_MAX_N:
        pmf = _runs_pmf(n1, n2)
        lower = sum(p for r, p in pmf.items() if r <= runs)
        upper = sum(p for r, p in pmf.items() if r >= runs)
        p_value, method = min(1.0, 2.0 * min(lower, upper)), "exact"
    elif z is not None:
        p_value, method = float(2.0 * norm.sf(abs(z))), "normal"
    else:
        p_value, method = None, None
    code = None
    if len(x) < RUN_MIN_READINGS:
        verdict, reason, code = None, "too few readings to judge", "TOO_FEW_READINGS"
    elif p_value is None:
        verdict, reason, code = None, "test undefined", "TEST_UNDEFINED"
    else:
        verdict = "random" if p_value >= RUN_ALPHA else ("too_few_runs" if runs < expected else "too_many_runs")
        reason = None
    return RunChartResult(med, sides.tolist(), n1, n2, n0, runs, expected, longest, z, p_value, method, verdict, reason, code)


ZONE_DEFAULT_WEIGHTS = (1, 2, 4, 8)       # |z| < 1, 1 <= |z| < 2, 2 <= |z| < 3, |z| >= 3   (Jaehn)
ZONE_DEFAULT_THRESHOLD = 8
ZONE_LABELS = ("C", "B", "A", "OUT")


@dataclass(frozen=True)
class ZonePoint:
    z: float
    zone: str                # 'C' | 'B' | 'A' | 'OUT'
    side: str                # 'above' | 'below'
    weight: int
    score: int               # S_i (the value that triggered the signal is kept on the signal point)
    signal: bool
    start: int               # index of the first point of the scoring run this point belongs to


def validate_zone_config(weights, threshold) -> tuple[tuple[int, ...], int]:
    """Weights (four) and threshold must be positive whole numbers: zero, negative, fractional, text or None raise BadArgument (400)."""
    def whole(v, name):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v) or int(v) != v or v < 1:
            raise BadArgument(f"{name} must be a positive whole number, got {v!r}")
        return int(v)
    try:
        w = tuple(weights)
    except TypeError:
        raise BadArgument("weights must be four positive whole numbers [wC, wB, wA, wOUT]") from None
    if len(w) != 4:
        raise BadArgument("weights must be four positive whole numbers [wC, wB, wA, wOUT]")
    return tuple(whole(v, "a weight") for v in w), whole(threshold, "the threshold")


def zone_chart(values, cl: float, sigma: float, weights=ZONE_DEFAULT_WEIGHTS, threshold: int = ZONE_DEFAULT_THRESHOLD) -> list[ZonePoint]:
    """Zone control chart (Jaehn). z = (x - CL) / sigma; weight by zone: |z| < 1 -> wC, 1 <= |z| < 2 -> wB, 2 <= |z| < 3 -> wA,
    |z| >= 3 -> wOUT (default 1-2-4-8; the boundary values 1, 2, 3 belong to the outer zone). The score S_i = S_(i-1) + w_i while
    consecutive points stay on the same side of CL; a point on the other side restarts it at its own weight. A point exactly on
    CL keeps the previous side (the first point counts as 'above') and scores the zone-C weight. Signal when S_i >= threshold
    (default 8); after a signal the score resets to 0, so the next point starts at its own weight. sigma = 0 raises
    ZeroVariance."""
    w, thr = validate_zone_config(weights, threshold)
    if not (np.isfinite(sigma) and sigma > 0):
        raise ZeroVariance("sigma is 0, so no zones can be formed")
    out: list[ZonePoint] = []
    prev_side: str | None = None
    score, start = 0, 0
    for i, x in enumerate(np.asarray(values, dtype="float64")):
        z = float((x - cl) / sigma)
        a = abs(z)
        k = 0 if a < 1.0 else 1 if a < 2.0 else 2 if a < 3.0 else 3
        side = "above" if z > 0 else "below" if z < 0 else (prev_side or "above")
        if prev_side is None or side != prev_side or score == 0:
            score, start = w[k], i
        else:
            score += w[k]
        signal = score >= thr
        out.append(ZonePoint(z, ZONE_LABELS[k], side, w[k], score, signal, start))
        if signal:
            prev_side, score = None, 0
        else:
            prev_side = side
    return out


def zone_chart_arl(weights=ZONE_DEFAULT_WEIGHTS, threshold: int = ZONE_DEFAULT_THRESHOLD) -> float:
    """In-control average run length (readings to the first signal) of the zone chart for independent standard normal readings:
    exact, from the finite Markov chain of states (side, score < threshold). Zone probabilities per side: C = P(0 < z < 1),
    B = P(1 <= z < 2), A = P(2 <= z < 3), OUT = P(z >= 3)."""
    from scipy.stats import norm
    w, thr = validate_zone_config(weights, threshold)
    edges = [0.0, 1.0, 2.0, 3.0, np.inf]
    p = [float(norm.cdf(edges[j + 1]) - norm.cdf(edges[j])) for j in range(4)]       # one side
    states = [(sd, s) for sd in (0, 1) for s in range(1, thr)]
    index = {st: i for i, st in enumerate(states)}
    m = len(states)
    A = np.eye(m)
    b = np.ones(m)
    for (sd, s), i in index.items():
        for sd2 in (0, 1):
            for k in range(4):
                ns = s + w[k] if sd2 == sd else w[k]
                if ns < thr:
                    A[i, index[(sd2, ns)]] -= p[k]
    e = np.linalg.solve(A, b)
    arl = 1.0
    for sd2 in (0, 1):
        for k in range(4):
            if w[k] < thr:
                arl += p[k] * e[index[(sd2, w[k])]]
    return float(arl)


PRECONTROL_QUALIFY_GREENS = 5


@dataclass(frozen=True)
class PreControlResult:
    lsl: float | None
    usl: float | None
    pc_low: float | None             # lower pre-control line (LSL + T/4, or the half-way line of a lower-only specification)
    pc_high: float | None            # upper pre-control line (LSL + 3T/4, ...)
    one_sided: bool
    colours: list[str]               # 'green' | 'yellow' | 'red'
    sides: list[str | None]          # 'low' | 'high' for yellow / red, None for green
    decisions: list[tuple[int, str]] # (index of the reading the decision is made at, decision)


def precontrol_colour(x: float, lsl, usl, pc_low, pc_high) -> tuple[str, str | None]:
    """Boundaries belong to the inner colour: a reading exactly on a pre-control line is green, exactly on a specification
    limit is yellow. Red is strictly outside the specification."""
    if usl is not None and x > usl:
        return "red", "high"
    if lsl is not None and x < lsl:
        return "red", "low"
    if pc_high is not None and x > pc_high:
        return "yellow", "high"
    if pc_low is not None and x < pc_low:
        return "yellow", "low"
    return "green", None


def pre_control_chart(values, lsl, usl, target=None, segments=None) -> PreControlResult:
    """Pre-control (stoplight) chart from the specification limits. Two-sided: T = USL - LSL, green LSL + T/4 <= x <= LSL + 3T/4,
    yellow inside the specification but outside green, red outside the specification. One-sided (one limit, plus the target): a
    single line half-way between the target and the limit; green up to the line, yellow between the line and the limit, red
    beyond it. LSL >= USL raises InvalidInput.
    Decisions: set-up qualification needs 5 consecutive greens ('qualifying' per reading, 'qualified' at the 5th; a yellow
    restarts the streak, a red gives 'stop_red' and restarts it). Once qualified, running takes the next consecutive pairs: any
    red -> 'stop_red' at once; both green or green + yellow -> 'continue'; two yellows on the same side -> 'adjust'; on opposite
    sides -> 'stop_variation'. After adjust / stop the process must qualify again. An unfinished pair gives no decision.
    `segments` (one label per reading, e.g. the count of changeover / tool-change events before it): a pair never spans two segments;
    at a break the pair in progress is dropped without a decision and the process must qualify again."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if lsl is not None and usl is not None:
        if lsl >= usl:
            raise InvalidInput("LSL must be below USL")
        t = usl - lsl
        pc_low, pc_high, one = lsl + t / 4.0, lsl + 3.0 * t / 4.0, False
    elif usl is not None and target is not None:
        pc_low, pc_high, one = None, target + (usl - target) / 2.0, True
    elif lsl is not None and target is not None:
        pc_low, pc_high, one = lsl + (target - lsl) / 2.0, None, True
    else:
        raise ValueError("a two-sided specification, or one limit plus the target, is required")
    colours, sides = [], []
    for v in x:
        c, sd = precontrol_colour(float(v), lsl, usl, pc_low, pc_high)
        colours.append(c); sides.append(sd)
    decisions: list[tuple[int, str]] = []
    qualifying, streak, pair = True, 0, []
    seg = None if segments is None else list(segments)
    if seg is not None and len(seg) != len(colours):
        raise ValueError("segments must have one entry per value")
    for i, c in enumerate(colours):
        if seg is not None and i > 0 and seg[i] != seg[i - 1]:
            qualifying, streak, pair = True, 0, []                  # a break event: nothing carries across it
        if qualifying:
            if c == "green":
                streak += 1
                if streak == PRECONTROL_QUALIFY_GREENS:
                    decisions.append((i, "qualified")); qualifying, pair = False, []
                else:
                    decisions.append((i, "qualifying"))
            elif c == "red":
                decisions.append((i, "stop_red")); streak = 0
            else:
                decisions.append((i, "qualifying")); streak = 0
            continue
        pair.append(i)
        if c == "red" or len(pair) == 2:
            cs = [colours[j] for j in pair]
            if "red" in cs:
                d = "stop_red"
            elif cs == ["yellow", "yellow"]:
                d = "adjust" if sides[pair[0]] == sides[pair[1]] else "stop_variation"
            else:
                d = "continue"
            decisions.append((i, d))
            pair = []
            if d != "continue":
                qualifying, streak = True, 0
    return PreControlResult(lsl, usl, pc_low, pc_high, one, colours, sides, decisions)


LJ_MIN_RESULTS = 20


@dataclass(frozen=True)
class LeveyJenningsResult:
    n: int
    mean: float
    s: float                 # overall sample standard deviation (divisor n - 1), not a moving-range sigma
    lines: dict[str, float]  # minus3, minus2, minus1, plus1, plus2, plus3
    provisional: bool        # fewer than 20 baseline results


def levey_jennings_chart(values) -> LeveyJenningsResult:
    """Levey-Jennings lines from the baseline results of one control level / lot: mean x_bar and sample standard deviation s
    (divisor n - 1; the overall s), lines x_bar +/- k s for k = 1, 2, 3, then fixed. Fewer than 20 results give provisional lines.
    Fewer than 2 results raise InsufficientData(n, 2); s = 0 raises ZeroVariance. Not rounded."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    s = float(np.std(x, ddof=1))
    if s == 0.0:
        raise ZeroVariance("All control results are equal (s = 0), so no lines can be drawn")
    m = float(np.mean(x))
    lines = {"minus3": m - 3 * s, "minus2": m - 2 * s, "minus1": m - s, "plus1": m + s, "plus2": m + 2 * s, "plus3": m + 3 * s}
    return LeveyJenningsResult(len(x), m, s, lines, len(x) < LJ_MIN_RESULTS)


# ---------------------------------------------------------------- modified (acceptance) limits

@dataclass(frozen=True)
class ModifiedLimitsResult:
    n: int
    sigma_within: float
    delta: float                 # largest acceptable fraction nonconforming
    alpha: float                 # type-I error per side
    z_delta: float | None
    z_alpha: float | None
    mu_upper: float | None       # furthest acceptable mean: USL - Z_delta sigma
    mu_lower: float | None       # LSL + Z_delta sigma
    ucl: float | None            # USL - (Z_delta - Z_alpha / sqrt(n)) sigma
    lcl: float | None            # LSL + (Z_delta - Z_alpha / sqrt(n)) sigma
    cp: float | None
    feasible: bool
    reason_code: str | None = None   # QUANTILE_UNDEFINED when Z_delta / Z_alpha is not finite: no limit is returned


def modified_limits_acceptance_control_chart(usl: float | None, lsl: float | None, sigma_within: float, n: int, delta: float = 0.01, alpha: float = 0.00135) -> ModifiedLimitsResult:
    """Modified (acceptance) limits for a highly capable process (Montgomery; ISO 7870-3). Z_delta = Phi^-1(1 - delta), Z_alpha = Phi^-1(1 - alpha) (alpha = 0.00135 gives
    Z_alpha = 3). The furthest acceptable means are mu_U = USL - Z_delta sigma and mu_L = LSL + Z_delta sigma; the limits for subgroup means are
    UCL = USL - (Z_delta - Z_alpha / sqrt(n)) sigma and LCL = LSL + (Z_delta - Z_alpha / sqrt(n)) sigma, sigma the within sigma. A one-sided specification gives only the
    corresponding limit. No specification limit -> 409 SPEC_REQUIRED; UCL <= LCL (two-sided) -> 409 NO_FEASIBLE_LIMITS (never crossed limits); delta, alpha outside (0, 1), n < 1 or sigma <= 0 -> InvalidInput."""
    from scipy import stats
    if usl is None and lsl is None:
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    if usl is not None and lsl is not None and not usl > lsl:
        raise InvalidInput("USL must be above LSL")
    if not (0.0 < delta < 1.0 and 0.0 < alpha < 1.0):
        raise InvalidInput("delta and alpha must lie strictly between 0 and 1")
    if isinstance(n, bool) or int(n) != n or n < 1:
        raise InvalidInput("n must be an integer >= 1")
    if not (np.isfinite(sigma_within) and sigma_within > 0):
        raise InvalidInput("sigma_within must be finite and above 0")
    z_d, z_a = float(stats.norm.ppf(1.0 - delta)), float(stats.norm.ppf(1.0 - alpha))
    if not (np.isfinite(z_d) and np.isfinite(z_a)):                         # a non-finite normal quantile never reaches the client
        return ModifiedLimitsResult(int(n), float(sigma_within), float(delta), float(alpha), None, None, None, None, None, None, None, False, "QUANTILE_UNDEFINED")
    k = (z_d - z_a / float(np.sqrt(n))) * sigma_within
    mu_u = None if usl is None else float(usl) - z_d * sigma_within
    mu_l = None if lsl is None else float(lsl) + z_d * sigma_within
    ucl = None if usl is None else float(usl) - k
    lcl = None if lsl is None else float(lsl) + k
    feasible = bool(ucl is None or lcl is None or ucl > lcl)
    if not feasible:
        raise PreconditionFailed("NO_FEASIBLE_LIMITS", f"The process is too variable for the specification: modified limits would cross: UCL {ucl:.4f} is not above LCL {lcl:.4f}", ucl=ucl, lcl=lcl)
    cp = None if usl is None or lsl is None else (float(usl) - float(lsl)) / (6.0 * sigma_within)
    return ModifiedLimitsResult(int(n), float(sigma_within), float(delta), float(alpha), z_d, z_a, mu_u, mu_l, ucl, lcl, cp, True)
