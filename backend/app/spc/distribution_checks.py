"""Distribution, normality, outlier and independence checks (float64, no I/O). Every test returns plain dicts; a test that cannot be evaluated
returns valid False with a note instead of a number. Outlier flags are display flags only: nothing here ever excludes a reading."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from app.errors import BadArgument, InsufficientData
from app.spc import capability as cap

ALPHA = 0.05


def _x(values, min_n: int = 1) -> np.ndarray:
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise BadArgument("values must be a finite 1-D sequence")
    if len(x) < min_n:
        raise InsufficientData(len(x), min_n)
    return x


# ------------------------------------------------------------------ 44 / 45 histogram

def freedman_diaconis_width(values) -> float:
    """h = 2 IQR / n^(1/3), IQR by linear (type 7) quartiles; 0 when the IQR is 0."""
    x = _x(values, 1)
    q1, q3 = np.quantile(x, [0.25, 0.75])
    return float(2 * (q3 - q1) / len(x) ** (1 / 3))


def sturges_bins(n: int) -> int:
    return math.ceil(math.log2(n)) + 1


def _edges(lo: float, hi: float, h: float):
    origin = math.floor(lo / h + 1e-12) * h
    k = max(1, math.ceil((hi - origin) / h - 1e-12))
    if origin + k * h <= hi:                    # the maximum must fall in the (closed) last bin
        k += 1
    return origin, k


def histogram_bins(values, bins="auto", resolution: float | None = None) -> dict:
    """Freedman-Diaconis width (Sturges when IQR = 0), rounded up to a multiple of `resolution`, edges aligned to multiples of the width, k clamped
    to [5, 50] (halving h while k < 5, but never below the resolution), half-open bins [a, b) with the last bin closed. bins = an integer gives
    that many equal bins over [min, max] (method 'manual'). All readings equal: one bar of width `resolution` (or 1). The returned bin_width is
    the drawn one."""
    x = _x(values, 1)
    lo, hi, n = float(x.min()), float(x.max()), len(x)
    if hi == lo:
        w = resolution or 1.0
        return {"n": n, "method": "freedman_diaconis", "bin_width": w, "origin": lo - w / 2, "clamped": False, "bins": [{"lo": lo - w / 2, "hi": lo + w / 2, "count": n}]}
    if bins != "auto":
        k = int(bins)
        if k < 1:
            raise BadArgument("bins must be a positive integer")
        w = (hi - lo) / k
        edges = [lo + i * w for i in range(k + 1)]
        method, origin = "manual", lo
    else:
        h = freedman_diaconis_width(x)
        method = "freedman_diaconis"
        if h <= 0:
            method, h = "sturges", (hi - lo) / sturges_bins(n)
        if not resolution:
            # no resolution: k = ceil(range / h) equal bins over [min, max] (numpy 'fd'), edge values go to the upper bin except the maximum
            k_raw = max(1, math.ceil((hi - lo) / h - 1e-12))
            k = min(50, k_raw)
            clamped = k_raw > 50
            w = (hi - lo) / k
            edges = [lo + i * w for i in range(k + 1)]
            edges[-1] = hi
            counts = np.zeros(k, dtype=int)
            for i in np.clip(np.searchsorted(edges, x, side="right") - 1, 0, k - 1):
                counts[i] += 1
            return {"n": n, "method": method, "bin_width": float(w), "origin": float(lo), "clamped": clamped,
                    "bins": [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "count": int(counts[i])} for i in range(k)]}
        if resolution:
            h = max(resolution, math.ceil(h / resolution - 1e-12) * resolution)
        origin, k = _edges(lo, hi, h)
        while k < 5 and (resolution is None or h / 2 >= resolution):
            h /= 2
            origin, k = _edges(lo, hi, h)
        clamped = k > 50
        while k > 50:
            h = h * k / 50
            if resolution:
                h = math.ceil(h / resolution - 1e-12) * resolution
            origin, k = _edges(lo, hi, h)
        w = h
        edges = [origin + i * h for i in range(k + 1)]
    counts = np.zeros(len(edges) - 1, dtype=int)
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(counts) - 1)
    for i in idx:
        counts[i] += 1
    return {"n": n, "method": method, "bin_width": float(w), "origin": float(edges[0]), "clamped": bool(locals().get("clamped", False)),
            "bins": [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "count": int(counts[i])} for i in range(len(counts))]}


def normal_curve_on_a_histogram(edges, n: int, mean: float, sigma_overall: float, sigma_within: float | None = None) -> dict | None:
    """Expected counts per bin E = N [Phi((b - mean)/s) - Phi((a - mean)/s)] (exact difference) for overall and within sigma, the expected count
    outside the bins, and the smooth curve on a grid of 201 points over mean +- 4 sigma (midpoint density N w phi(z)/s with w the mean bin
    width). None when n < 10 or sigma_overall = 0."""
    for name, v in (("mean", mean), ("sigma_overall", sigma_overall), ("sigma_within", sigma_within)):
        if v is not None and not math.isfinite(v):
            raise BadArgument(f"{name} must be finite")
    e = np.asarray(edges, dtype="float64")
    if e.ndim != 1 or len(e) < 2 or not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0):
        raise BadArgument("bin edges must be finite and strictly increasing (unsorted or overlapping edges)")
    if n < 10 or not sigma_overall > 0:
        return None
    w = float(np.mean(np.diff(e)))

    def per_bin(s):
        c = stats.norm.cdf((e - mean) / s)
        return (n * np.diff(c)).tolist(), float(n * (c[0] + (1 - c[-1])))

    eo, out_o = per_bin(sigma_overall)
    has_w = sigma_within is not None and sigma_within > 0
    ew, out_w = per_bin(sigma_within) if has_w else (None, None)
    s_max = max(sigma_overall, sigma_within or 0.0)
    grid = np.linspace(mean - 4 * s_max, mean + 4 * s_max, 201)
    curve = lambda s: (n * w * stats.norm.pdf((grid - mean) / s) / s).tolist()
    return {"expected_overall": eo, "expected_within": ew, "expected_outside_bins_overall": out_o, "expected_outside_bins_within": out_w,
            "curve": {"x": grid.tolist(), "y_overall": curve(sigma_overall), "y_within": curve(sigma_within) if has_w else None}}


# ------------------------------------------------------------------ 46 box plot

def box_plot_fences(values, ids=None) -> dict:
    """Q1, median, Q3 (type 7), IQR, Tukey fences Q1 - 1.5 IQR / Q3 + 1.5 IQR, whiskers at the most extreme readings inside the fences, outliers
    beyond the fences ('far' beyond 3 IQR). IQR = 0: no outlier marking (spread_too_small). n < 5: points_only, no fences."""
    x = _x(values, 1)
    n = len(x)
    ids = list(range(n)) if ids is None else list(ids)
    q1, med, q3 = (float(v) for v in np.quantile(x, [0.25, 0.5, 0.75]))
    iqr = q3 - q1
    out = {"n": n, "q1": q1, "median": med, "q3": q3, "iqr": iqr, "lower_fence": None, "upper_fence": None, "whisker_low": float(x.min()),
           "whisker_high": float(x.max()), "outliers": [], "n_outliers_total": 0, "points_only": n < 5, "spread_too_small": False}
    if n < 5:
        return out
    if iqr == 0:
        out["spread_too_small"] = True
        return out
    lf, uf = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inside = x[(x >= lf) & (x <= uf)]
    out.update(lower_fence=lf, upper_fence=uf, whisker_low=float(inside.min()), whisker_high=float(inside.max()))
    out["outliers"] = [{"measurement_id": i, "value": float(v), "far": bool(v < q1 - 3 * iqr or v > q3 + 3 * iqr)}
                       for i, v in zip(ids, x) if v < lf or v > uf]
    out["n_outliers_total"] = len(out["outliers"])
    return out


# ------------------------------------------------------------------ 47-52 normality tests

def _distinct_note(x) -> str | None:
    return "fewer than 10 distinct values: ties lower the statistic" if len(np.unique(x)) < 10 else None


def shapiro_wilk_test(values, alpha: float = ALPHA) -> dict:
    """W and p from scipy.stats.shapiro (Royston). n < 3 -> InsufficientData; n > 5000 or identical values -> valid False."""
    x = _x(values, 3)
    if len(x) > 5000 or np.ptp(x) == 0:
        return {"name": "shapiro_wilk", "statistic": None, "p_value": None, "critical_value": None, "reject": False, "valid": False,
                "note": "n above 5000" if len(x) > 5000 else "all values identical: W undefined"}
    w, p = stats.shapiro(x)
    return {"name": "shapiro_wilk", "statistic": float(w), "p_value": float(p), "critical_value": None, "reject": bool(p < alpha), "valid": True,
            "note": _distinct_note(x), "skewness": float(stats.skew(x)), "excess_kurtosis": float(stats.kurtosis(x))}      # effect size beside p (a large n rejects trivial departures)


def anderson_darling_test(values) -> dict:
    """A2 = -n - (1/n) sum (2i - 1)[ln F(x_i) + ln(1 - F(x_{n+1-i}))] with F the normal cdf at the sample mean / s (divisor n - 1), clipped away from
    0 and 1; A*2 = A2 (1 + 0.75/n + 2.25/n^2); p by D'Agostino & Stephens; reject at 5 % when A*2 > 0.752. n < 8 -> InsufficientData;
    s = 0 -> valid False."""
    x = np.sort(_x(values, 8))
    n = len(x)
    if x.std(ddof=1) == 0:
        return {"name": "anderson_darling", "statistic": None, "statistic_adjusted": None, "p_value": None, "critical_value_5pct": None,
                "critical_value": None, "reject": False, "valid": False, "note": "all values identical"}
    f = np.clip(stats.norm.cdf((x - x.mean()) / x.std(ddof=1)), 1e-300, 1 - 1e-16)
    i = np.arange(1, n + 1)
    a2 = float(-n - np.sum((2 * i - 1) / n * (np.log(f) + np.log1p(-f[::-1]))))
    adj = 1 + 0.75 / n + 2.25 / n ** 2
    a = a2 * adj
    if a >= 0.6:
        b = min(a, 5.709 / (2 * 0.0186))                    # past this turning point (about 153) the fit rises again and overflows; p is about 0 there
        p = math.exp(1.2937 - 5.709 * b + 0.0186 * b ** 2)
    elif a >= 0.34:
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    elif a >= 0.2:
        p = 1 - math.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    else:
        p = 1 - math.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    p = float(min(1.0, max(0.0, p)))
    return {"name": "anderson_darling", "statistic": a2, "statistic_adjusted": a, "p_value": p, "critical_value_5pct": 0.752 / adj,
            "critical_value": 0.752 / adj, "reject": bool(a > 0.752), "valid": True, "note": _distinct_note(x)}


def d_agostino_k2(values, alpha: float = ALPHA) -> dict:
    """Omnibus K2 = Z1^2 + Z2^2 (scipy normaltest on the moment skewness and kurtosis), p = exp(-K2/2). Shown for n >= 8 but valid only for
    n >= 20; zero variance -> invalid. components: z_skew, z_kurt (kurtosis z needs n >= 20, else None)."""
    x = _x(values, 1)
    n = len(x)
    base = {"name": "dagostino_k2", "statistic": None, "p_value": None, "critical_value": None, "components": None, "reject": False, "valid": False,
            "max_abs_z": None}
    if np.ptp(x) == 0:
        return {**base, "note": "zero variance"}
    if n < 8:
        return {**base, "note": "n below 8: not computed"}
    zs = float(stats.skewtest(x).statistic)
    zk = float(stats.kurtosistest(x).statistic) if n >= 20 else None
    zmax = float(np.max(np.abs((x - x.mean()) / x.std(ddof=1))))              # outliers dominate both moments: the largest standardised reading
    if zk is None:
        return {**base, "components": {"z_skew": zs, "z_kurt": None}, "max_abs_z": zmax, "note": "n below 20: invalid (kurtosis z needs n >= 20)"}
    k2, p = stats.normaltest(x)
    return {**base, "statistic": float(k2), "p_value": float(p), "components": {"z_skew": zs, "z_kurt": zk}, "reject": bool(p < alpha), "valid": True,
            "max_abs_z": zmax, "note": f"max |z| = {max(abs(zs), abs(zk)):.3f}"}


def jarque_bera_test(values, alpha: float = ALPHA) -> dict:
    """JB = (n/6)(S^2 + K^2/4) with moment skewness S and excess kurtosis K (divisor n, centred); p = exp(-JB/2) (scipy.stats.jarque_bera).
    n < 30 or m2 = 0 -> valid False; p approximate below n = 2000."""
    x = _x(values, 1)
    n = len(x)
    if np.ptp(x) == 0:
        return {"name": "jarque_bera", "statistic": None, "p_value": None, "critical_value": None, "approximate": False, "reject": False, "valid": False,
                "note": "zero variance"}
    r = stats.jarque_bera(x)
    ok = n >= 30
    return {"name": "jarque_bera", "statistic": float(r.statistic), "p_value": float(r.pvalue), "critical_value": None, "approximate": n < 2000,
            "reject": bool(ok and r.pvalue < alpha), "valid": ok, "note": None if ok else "n below 30: not valid"}


def kolmogorov_smirnov(values, distribution: str, params, params_source: str = "fixed") -> dict:
    """One-sample KS D = max |F_n - F| against a fully specified distribution (scipy name, e.g. 'norm', 'lognorm', 'weibull_min'; params in scipy
    order). Exact p for n <= 100. params_source 'estimated_from_same_data' returns p_value None and points to Lilliefors. sigma <= 0 ->
    ValueError."""
    x = _x(values, 1)
    d = getattr(stats, distribution, None)
    if d is None or not hasattr(d, "cdf"):
        raise BadArgument(f"unknown distribution {distribution!r}")
    try:
        frozen = d(*params)
    except Exception as e:
        raise BadArgument(f"invalid parameters: {e}") from None
    if distribution == "norm" and not (len(params) == 2 and params[1] > 0):
        raise BadArgument("a normal distribution needs a positive sigma")
    r = stats.kstest(x, frozen.cdf, method="exact" if len(x) <= 100 else "auto")
    if params_source == "estimated_from_same_data":
        return {"d": float(r.statistic), "p_value": None, "n": len(x), "valid": False, "conservative": False,
                "note": "parameters were estimated from the same data: the KS p-value is invalid, use Lilliefors"}
    discrete = len(np.unique(x)) < 0.9 * len(x)                                       # ties / heavy rounding: the continuous-distribution p is conservative
    return {"d": float(r.statistic), "p_value": float(r.pvalue), "n": len(x), "valid": True, "conservative": bool(discrete),
            "note": "discrete or heavily rounded data: the p-value is conservative" if discrete else None}


DISTRIBUTION_TABLES_VERSION = "v1"        # the critical-value tables below are constants: read-only, versioned
LILLIEFORS_5 = {4: .381, 5: .337, 6: .319, 7: .300, 8: .285, 9: .271, 10: .258, 11: .249, 12: .242, 13: .234, 14: .227, 15: .220, 16: .213,
                17: .206, 18: .200, 19: .195, 20: .190, 25: .173, 30: .161}
RYAN_JOINER_5 = {10: 0.9180, 20: 0.9503, 30: 0.9639}
import types as _types
LILLIEFORS_5 = _types.MappingProxyType(LILLIEFORS_5)
RYAN_JOINER_5 = _types.MappingProxyType(RYAN_JOINER_5)


def lilliefors_critical_5pct(n: int) -> tuple[float, bool]:
    """(critical D, approximate): table values for n = 4..20, 25, 30; interpolated between table points (approximate); 0.886/sqrt(n) above 30."""
    if n > 30:
        return 0.886 / math.sqrt(n), True
    if n in LILLIEFORS_5:
        return LILLIEFORS_5[n], False
    ks = sorted(LILLIEFORS_5)
    lo = max(k for k in ks if k < n)
    hi = min(k for k in ks if k > n)
    return LILLIEFORS_5[lo] + (LILLIEFORS_5[hi] - LILLIEFORS_5[lo]) * (n - lo) / (hi - lo), True


def lilliefors_test(values) -> dict:
    """D = max |F_n - Phi((x - xbar)/s)| with the sample mean and s; 5 % critical value from the Lilliefors table; p from statsmodels
    (Dallal-Wilkinson). n < 5 -> InsufficientData; s = 0 -> valid False."""
    from statsmodels.stats.diagnostic import lilliefors
    x = _x(values, 5)
    if x.std(ddof=1) == 0:
        return {"name": "lilliefors", "statistic": None, "critical_value": None, "p_value": None, "reject": False, "valid": False, "note": "all values identical"}
    d, p = lilliefors(x, dist="norm", pvalmethod="approx")
    crit, approx = lilliefors_critical_5pct(len(x))
    return {"name": "lilliefors", "statistic": float(d), "critical_value": float(crit), "p_value": float(p), "reject": bool(d > crit), "valid": True,
            "note": "critical value interpolated or large-sample formula" if approx else _distinct_note(x)}


def plotting_positions(n: int, kind: str = "blom") -> np.ndarray:
    """Plotting positions m_i for i = 1..n: 'blom' (i - 3/8) / (n + 1/4); 'filliben' m_1 = 1 - 0.5^(1/n), m_n = 0.5^(1/n), else (i - 0.3175) / (n + 0.365)."""
    i = np.arange(1, n + 1, dtype="float64")
    if kind == "blom":
        return (i - 0.375) / (n + 0.25)
    if kind == "filliben":
        m = (i - 0.3175) / (n + 0.365)
        m[0] = 1.0 - 0.5 ** (1.0 / n)
        m[-1] = 0.5 ** (1.0 / n)
        return m
    raise BadArgument("plotting_position must be 'blom' or 'filliben'")


def ryan_joiner_test(values, plotting_position: str = "blom") -> dict:
    """R = correlation of the sorted readings with the Blom normal scores Phi^-1((i - 3/8)/(n + 1/4)); rejects when R is below the 5 % critical
    value (table for n = 10, 20, 30, else the interpolation / the approximation 1 - 1.73/ (n + ...)... marked approximate). n < 5 -> 422."""
    x = np.sort(_x(values, 5))
    n = len(x)
    if np.ptp(x) == 0:
        return {"name": "ryan_joiner", "statistic": None, "critical_value": None, "reject": False, "valid": False, "plotting_position": plotting_position,
                "note": "all values identical"}
    b = stats.norm.ppf(plotting_positions(n, plotting_position))
    r = float(np.corrcoef(x, b)[0, 1])
    ks = sorted(RYAN_JOINER_5)
    if n in RYAN_JOINER_5:
        crit, approx = RYAN_JOINER_5[n], False
    else:
        crit = float(np.interp(n, ks, [RYAN_JOINER_5[k] for k in ks]))
        approx = True
        if n < ks[0]:                           # below the table: the critical value falls with n; extrapolate flat (conservative) and flag
            crit = RYAN_JOINER_5[ks[0]]
    return {"name": "ryan_joiner", "statistic": r, "critical_value": crit, "reject": bool(r < crit), "valid": True, "plotting_position": plotting_position,
            "note": "critical value interpolated from the table (approximate)" if approx else _distinct_note(x)}


def normality_overall(results: list[dict], n: int, alpha: float = ALPHA) -> dict:
    """Documented rule: Anderson-Darling for n >= 20, Shapiro-Wilk for n < 20, alpha 0.05."""
    name = "anderson_darling" if n >= 20 else "shapiro_wilk"
    r = next((t for t in results if t["name"] == name and t["valid"]), None)
    return {"normality_ok": None if r is None else not r["reject"], "rule": f"{name} at alpha {alpha} (anderson_darling for n >= 20, shapiro_wilk for n < 20)"}


def skew_kurtosis(values) -> dict:
    x = _x(values, 3)
    return {"skewness": float(stats.skew(x)), "excess_kurtosis": float(stats.kurtosis(x))}


# ------------------------------------------------------------------ 53 chi-square GOF

def chi_square_goodness_of_fit(observed, expected=None, expected_proportions=None, n_estimated_params: int = 0, labels=None) -> dict:
    """chi2 = sum (O - E)^2 / E, df = k - 1 - m, p = chi2.sf. Expected counts from `expected` or from `expected_proportions` x total observed.
    E = 0 with O > 0, totals differing by more than rounding, or invalid inputs -> ValueError (400); df <= 0 -> InsufficientData (422).
    valid False (with a merge suggestion) unless every E >= 1 and at least 80 % of the E >= 5."""
    o = np.asarray(observed, dtype="float64")
    if o.ndim != 1 or len(o) < 2 or np.any(o < 0) or np.any(o != np.floor(o)):
        raise BadArgument("observed must be at least two non-negative integer counts")
    if (expected is None) == (expected_proportions is None):
        raise BadArgument("give exactly one of expected or expected_proportions")
    if expected is not None:
        e = np.asarray(expected, dtype="float64")
    else:
        pr = np.asarray(expected_proportions, dtype="float64")
        if len(pr) != len(o) or abs(pr.sum() - 1) > 1e-6 or np.any(pr < 0):
            raise BadArgument("expected_proportions must be non-negative and sum to 1")
        e = pr * o.sum()
    if len(e) != len(o) or np.any(e < 0) or not np.all(np.isfinite(e)):
        raise BadArgument("expected must match observed and be non-negative")
    if expected is not None and abs(e.sum() - o.sum()) > 1e-6 * max(1.0, o.sum()) + 0.5:
        raise BadArgument("observed and expected totals differ")
    if np.any((e == 0) & (o > 0)):
        raise BadArgument("an expected count of 0 with observed > 0 cannot be tested")
    df = len(o) - 1 - n_estimated_params
    if df <= 0:
        raise InsufficientData(len(o), n_estimated_params + 2, f"degrees of freedom {df} <= 0")
    nz = e > 0
    contrib = np.zeros(len(o))
    contrib[nz] = (o[nz] - e[nz]) ** 2 / e[nz]
    chi2 = float(contrib.sum())
    valid = bool(np.all(e >= 1) and np.mean(e >= 5) >= 0.8)
    labs = list(labels) if labels is not None else [str(i + 1) for i in range(len(o))]
    return {"chi2": chi2, "df": df, "p_value": float(stats.chi2.sf(chi2, df)), "valid": valid, "min_expected": float(e.min()),
            "note": None if valid else "expected counts too small: merge adjacent bins or use an exact test",
            "cells": [{"label": labs[i], "observed": int(o[i]), "expected": float(e[i]), "contribution": float(contrib[i])} for i in range(len(o))]}


# ------------------------------------------------------------------ 54 probability plot

NPP_MAX_POINTS = 5000       # plotted points above this are downsampled (and flagged)


def normal_probability_plot(values, dist: str = "norm", min_n: int = 10, plotting_position: str = "filliben") -> dict:
    """Sorted readings against the quantiles of `dist` at the Filliben plotting positions (scipy.stats.probplot), least-squares line (slope ~
    sigma, intercept ~ mu), r, r^2 and the Anderson-Darling statistic / p for the normal. n < min_n -> InsufficientData; s = 0 -> ValueError."""
    x = np.sort(_x(values, min_n))
    if np.ptp(x) == 0:
        return {"n": len(x), "plotting_position": plotting_position, "points": [], "slope": None, "intercept": None, "r": None, "r_squared": None,
                "ad_statistic": None, "ad_p": None, "confidence_band": None, "reason_code": "ZERO_VARIANCE", "downsampled": False}
    if dist == "norm":
        sp = ()
    elif dist in ("lognorm", "weibull_min", "gamma"):
        if x.min() <= 0:
            raise BadArgument(f"{dist} needs positive readings")
        sp = (getattr(stats, dist).fit(x, floc=0)[0],)
    else:
        raise BadArgument("dist must be norm, lognorm, weibull_min or gamma")
    if plotting_position == "filliben":
        (q, v), (slope, intercept, r) = stats.probplot(x, sparams=sp, dist=dist)
    else:
        q = getattr(stats, dist).ppf(plotting_positions(len(x), plotting_position), *sp)
        v = x
        slope, intercept = np.polyfit(q, v, 1)
        r = float(np.corrcoef(q, v)[0, 1])
    ad = anderson_darling_test(x) if len(x) >= 8 else {"statistic": None, "p_value": None}
    pts = [{"q": float(a), "value": float(b)} for a, b in zip(q, v)]
    down = len(pts) > NPP_MAX_POINTS
    if down:                                                                          # payload cap: an evenly spaced subset that keeps both ends
        keep = np.unique(np.linspace(0, len(pts) - 1, NPP_MAX_POINTS).round().astype(int))
        pts = [pts[i] for i in keep]
    return {"n": len(x), "plotting_position": plotting_position, "points": pts,
            "slope": float(slope), "intercept": float(intercept), "r": float(r), "r_squared": float(r * r), "ad_statistic": ad["statistic"],
            "ad_p": ad["p_value"], "confidence_band": None, "reason_code": None, "downsampled": down}


# ------------------------------------------------------------------ 55 AIC / BIC

CANDIDATES = {                  # name -> (scipy name, free parameters, fit kwargs)
    "normal": ("norm", 2, {}), "lognormal": ("lognorm", 2, {"floc": 0}), "weibull": ("weibull_min", 2, {"floc": 0}), "gamma": ("gamma", 2, {"floc": 0}),
    "logistic": ("logistic", 2, {}), "smallest_extreme_value": ("gumbel_l", 2, {}), "largest_extreme_value": ("gumbel_r", 2, {}),
    "exponential": ("expon", 1, {"floc": 0}),
}
INELIGIBLE = {"uniform": "support limits are estimated from the data: AIC regularity conditions fail",
              "weibull_3p": "threshold parameter estimated at the minimum: AIC regularity conditions fail"}


def _ad_stat(x_sorted: np.ndarray, cdf) -> float:
    n = len(x_sorted)
    f = np.clip(cdf(x_sorted), 1e-300, 1 - 1e-16)
    i = np.arange(1, n + 1)
    return float(-n - np.sum((2 * i - 1) / n * (np.log(f) + np.log1p(-f[::-1]))))


AIC_FIT_MAX_SECONDS = 30.0        # wall-clock budget of all candidate fits and bootstraps; a candidate that does not finish is dropped with a reason


def aic_and_bic(values, min_n: int = 50, n_boot: int = 100, seed: int = 12345, max_seconds: float = AIC_FIT_MAX_SECONDS) -> dict:
    """Fit the candidates by maximum likelihood; AIC = 2k - 2 lnL, AICc = AIC + 2k(k + 1)/(n - k - 1), BIC = k ln n - 2 lnL. ad_p = parametric-
    bootstrap p-value (fixed seed, n_boot samples) of the Anderson-Darling statistic of the fitted law (analytic for the normal). A candidate is
    eligible when its fit succeeded, the support fits the data and ad_p >= 0.05; the selection is the minimum AICc among the eligible, with ties
    within 2 resolved to the normal, then the fewest parameters. n < min_n -> InsufficientData."""
    x = _x(values, min_n)
    n = len(x)
    xs = np.sort(x)
    rng = np.random.default_rng(seed)
    cands = []
    import time
    deadline = time.monotonic() + max_seconds
    for name, (sc, k, kw) in CANDIDATES.items():
        row = {"dist": name, "k": k, "loglik": None, "aic": None, "aicc": None, "bic": None, "ad_p": None, "eligible": False, "reason": None}
        if time.monotonic() >= deadline:
            row["reason"] = f"fit skipped: the {max_seconds:g} s budget was used up"
            cands.append(row)
            continue
        d = getattr(stats, sc)
        if sc in ("lognorm", "weibull_min", "gamma", "expon") and x.min() <= 0:
            row["reason"] = "non-positive data: positive-support distribution not possible"
            cands.append(row)
            continue
        try:
            p = d.fit(x, **kw)
            ll = float(np.sum(d.logpdf(x, *p)))
            if not math.isfinite(ll):
                raise FloatingPointError("non-finite log-likelihood")
        except Exception as e:                                           # optimiser failure: dropped with a reason, never a silent NaN
            row["reason"] = f"fit failed: {e}"
            cands.append(row)
            continue
        aic = 2 * k - 2 * ll
        row.update(loglik=ll, aic=aic, aicc=aic + 2 * k * (k + 1) / (n - k - 1), bic=k * math.log(n) - 2 * ll)
        a_obs = _ad_stat(xs, lambda v: d.cdf(v, *p))
        if sc == "norm":
            row["ad_p"] = anderson_darling_test(x)["p_value"]
        else:
            ge = 0
            for _ in range(n_boot):
                if time.monotonic() >= deadline:
                    ge = None
                    break
                s = np.sort(d.rvs(*p, size=n, random_state=rng))
                try:
                    p2 = d.fit(s, **kw)
                    ge += _ad_stat(s, lambda v: d.cdf(v, *p2)) >= a_obs
                except Exception:
                    continue
            row["ad_p"] = None if ge is None else (ge + 1) / (n_boot + 1)
            if ge is None:
                row["reason"] = "goodness of fit not finished: time budget used up"
        row["eligible"] = bool(row["ad_p"] is not None and row["ad_p"] >= 0.05)
        row["reason"] = None if row["eligible"] else (row["reason"] or "goodness of fit rejected (Anderson-Darling p < 0.05)")
        cands.append(row)
    for name, why in INELIGIBLE.items():
        cands.append({"dist": name, "k": 2 if name == "uniform" else 3, "loglik": None, "aic": None, "aicc": None, "bic": None, "ad_p": None,
                      "eligible": False, "reason": why})
    if name_uniform := next((c for c in cands if c["dist"] == "uniform"), None):
        ll = -n * math.log(float(xs[-1] - xs[0])) if xs[-1] > xs[0] else None
        if ll is not None:
            name_uniform.update(loglik=ll, aic=4 - 2 * ll, aicc=4 - 2 * ll + 12 / (n - 3), bic=2 * math.log(n) - 2 * ll)
    el = [c for c in cands if c["eligible"]]
    selected = None
    if el:
        best = min(el, key=lambda c: c["aicc"])
        close = [c for c in el if c["aicc"] - best["aicc"] < 2]
        pick = next((c for c in close if c["dist"] == "normal"), None) or min(close, key=lambda c: (c["k"], c["aicc"]))
        selected = pick["dist"]
    out = {"n": n, "candidates": cands, "selected": selected, "selection_rule": "min_aicc_among_eligible"}
    if selected is None:
        out["warning"] = "no candidate distribution fits: investigate the process (mixed streams, shifts, a measurement problem), not the statistics"
    return out


# ------------------------------------------------------------------ 56-58 outliers

def grubbs_outlier_test(values, alpha: float = ALPHA, ids=None, sides: str = "two") -> dict:
    """G = max |x - xbar| / s; G_crit = (n - 1)/sqrt(n) sqrt(t^2 / (n - 2 + t^2)), t = t(1 - alpha/(2n); n - 2); p = min(1, 2n P(T_{n-2} >
    t_obs)). n < 3 -> InsufficientData; s = 0 -> valid False. Low-power note below n = 7; masking note when the second-largest deviation is also
    large (use ESD). A positive result never excludes a reading. alpha outside (0, 1) or sides not in two / upper / lower -> BadArgument;
    one-sided tests use alpha / n in place of alpha / (2n) and look at the high (upper) or low (lower) end only."""
    if not (isinstance(alpha, (int, float)) and 0.0 < alpha < 1.0):
        raise BadArgument("alpha must be strictly between 0 and 1")
    if sides not in ("two", "upper", "lower"):
        raise BadArgument("sides must be two, upper or lower")
    x = _x(values, 3)
    n = len(x)
    ids = list(range(n)) if ids is None else list(ids)
    s = float(x.std(ddof=1))
    if s == 0:
        return {"n": n, "mean": float(x.mean()), "s": 0.0, "g": None, "g_critical": None, "p_value": None, "suspect": None, "is_outlier": False,
                "valid": False, "note": "all readings identical", "sides": sides, "reason_code": "ZERO_VARIANCE"}
    dev = np.abs(x - x.mean()) if sides == "two" else (x - x.mean()) if sides == "upper" else (x.mean() - x)
    i = int(np.argmax(dev))
    g = float(dev[i] / s)
    tail = 2 * n if sides == "two" else n
    t = stats.t.ppf(1 - alpha / tail, n - 2)
    gc = float((n - 1) / math.sqrt(n) * math.sqrt(t ** 2 / (n - 2 + t ** 2)))
    denom = (n - 1) ** 2 - n * g ** 2
    p = 0.0 if denom <= 0 else float(min(1.0, tail * stats.t.sf(math.sqrt(n * (n - 2) * g ** 2 / denom), n - 2)))
    notes = []
    if n < 7:
        notes.append("low power below n = 7")
    second = np.sort(dev)[-2] / s if n > 2 else 0
    if second > 0.9 * gc or second >= 0.9 * g:      # a second deviation as large as the largest masks the test
        notes.append("a second large deviation may mask this test: consider the generalised ESD procedure")
    return {"n": n, "mean": float(x.mean()), "s": s, "g": g, "g_critical": gc, "p_value": p,
            "suspect": {"id": ids[i], "value": float(x[i]), "index": i}, "is_outlier": bool(g > gc), "valid": True, "note": "; ".join(notes) or None, "sides": sides, "reason_code": None}


DIXON_CRIT_95 = {
    "r10": {3: .970, 4: .829, 5: .710, 6: .625, 7: .568, 8: .526, 9: .493, 10: .466},
    "r11": {8: .554, 9: .512, 10: .477},
    "r21": {11: .576, 12: .546, 13: .521},
    "r22": {14: .546, 15: .525, 16: .507, 17: .490, 18: .475, 19: .462, 20: .450, 21: .440, 22: .430, 23: .421, 24: .413, 25: .406, 26: .399,
            27: .393, 28: .387, 29: .381, 30: .376}}


def _dixon_ratio(s: np.ndarray, rt: str, high: bool) -> float | None:
    n = len(s)
    if not high:
        s = -s[::-1]
    num_i, den_i = {"r10": (1, 0), "r11": (1, 1), "r21": (2, 1), "r22": (2, 2)}[rt]
    den = s[-1] - s[den_i]
    return None if den == 0 else float((s[-1] - s[-1 - num_i]) / den)


def dixon_s_q_test(values, alpha: float = 0.05, ratio_type: str | None = None) -> dict:
    """Dixon's ratio for the largest and the smallest reading; ratio by n (3-7 r10, 8-10 r11, 11-13 r21, 14-30 r22) unless ratio_type is given.
    Critical values: Rorabacher (1991), two-sided 95 % only (other alpha -> ValueError). n outside 3..30 -> ValueError. A zero range -> valid
    False; tied extremes give Q = 0 and a masking note. Returns the larger ratio and its side."""
    x = np.sort(_x(values, 0))
    n = len(x)
    if alpha != 0.05:
        raise BadArgument("only alpha = 0.05 is tabulated")
    if not 3 <= n <= 30:
        raise BadArgument("Dixon's test needs 3 to 30 readings")
    rt = ratio_type or ("r10" if n <= 7 else "r11" if n <= 10 else "r21" if n <= 13 else "r22")
    if n not in DIXON_CRIT_95.get(rt, {}):
        raise BadArgument(f"ratio {rt} is not tabulated for n = {n}")
    if x[-1] == x[0]:
        return {"n": n, "ratio_type": rt, "q_high": None, "q_low": None, "q": None, "q_critical": DIXON_CRIT_95[rt][n], "suspect_value": None,
                "side": None, "is_outlier": False, "valid": False, "note": "range is zero"}
    qh, ql = _dixon_ratio(x, rt, True), _dixon_ratio(x, rt, False)
    high = (qh or 0) >= (ql or 0)
    q = qh if high else ql
    note = "tied extreme values mask the ratio (Q = 0)" if q == 0 else None
    return {"n": n, "ratio_type": rt, "q_high": qh, "q_low": ql, "q": q, "q_critical": DIXON_CRIT_95[rt][n],
            "suspect_value": float(x[-1] if high else x[0]), "side": "high" if high else "low", "is_outlier": bool(q > DIXON_CRIT_95[rt][n]),
            "valid": True, "note": note}


def modified_z_score(values, threshold: float = 3.5, ids=None, min_n: int = 10) -> dict:
    """M_i = 0.6745 (x_i - median) / MAD; flagged when |M| > threshold. MAD = 0 falls back to (x - median) / (1.253314 MeanAD); both 0 -> no
    scores (scale_used None). threshold outside 3..5 -> ValueError; n < min_n -> InsufficientData."""
    if not 3.0 <= threshold <= 5.0:
        raise BadArgument("threshold must be between 3.0 and 5.0")
    x = _x(values, min_n)
    ids = list(range(len(x))) if ids is None else list(ids)
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    if mad > 0:
        m, scale = 0.6745 * (x - med) / mad, "mad"
    else:
        mean_ad = float(np.mean(np.abs(x - med)))
        m, scale = ((x - med) / (1.253314 * mean_ad), "mean_ad") if mean_ad > 0 else (None, None)
    pts = [] if m is None else [{"id": i, "value": float(v), "m": float(s), "flagged": bool(abs(s) > threshold)} for i, v, s in zip(ids, x, m)]
    return {"n": len(x), "median": med, "mad": mad, "scale_used": scale, "points": pts, "n_flagged": sum(p["flagged"] for p in pts),
            "skewness": float(stats.skew(x)) if np.ptp(x) > 0 else 0.0, "reason_code": "ALL_IDENTICAL" if scale is None else None}


# ------------------------------------------------------------------ 59-61 autocorrelation

def _acf(x: np.ndarray, kmax: int) -> np.ndarray:
    d = x - x.mean()
    den = float(np.sum(d ** 2))
    return np.array([float(np.sum(d[:len(d) - k] * d[k:]) / den) for k in range(1, kmax + 1)])


def autocorrelation_function(values, max_lag: int = 20, times=None, min_n: int = 30) -> dict:
    """r_k = sum (x_t - xbar)(x_{t+k} - xbar) / sum (x_t - xbar)^2 for k = 1..K, K = min(max_lag, n // 4); bound +-1.96/sqrt(n). Verdict on lag 1:
    'strong' |r1| > 0.5, 'weak' above the bound, else 'independent'. sampling_regular False when the CV of the time gaps (`times`, datetimes or
    numbers) exceeds 0.5; trend_detected from a significant Mann-Kendall test. n < min_n -> InsufficientData; zero variance -> ValueError."""
    x = _x(values, min_n)
    n = len(x)
    if np.ptp(x) == 0:
        return {"n": n, "mean": float(x[0]), "lags": [], "bound_95": 1.96 / math.sqrt(n), "r1": None, "verdict": None, "sampling_regular": True,
                "trend_detected": False, "ljung_box": None, "valid": False, "reason_code": "ZERO_VARIANCE",
                "note": "all readings identical: autocorrelation is undefined"}
    if max_lag < 1:
        raise BadArgument("max_lag must be at least 1")
    K = max(1, min(max_lag, n // 4))
    r = _acf(x, K)
    bound = 1.96 / math.sqrt(n)
    reg = True
    if times is not None:
        t = np.asarray([float(v) if isinstance(v, (int, float, np.integer, np.floating)) else np.datetime64(v, "s").astype("int64") for v in times],
                       dtype="float64")
        gaps = np.diff(t)
        reg = bool(len(gaps) == 0 or gaps.mean() == 0 or gaps.std() / gaps.mean() <= 0.5)
    mk = mann_kendall_trend_test(x, min_n=3)
    r1 = float(r[0])
    return {"n": n, "mean": float(x.mean()), "lags": [{"k": i + 1, "r": float(v), "significant": bool(abs(v) > bound)} for i, v in enumerate(r)],
            "bound_95": bound, "r1": r1, "verdict": "strong" if abs(r1) > 0.5 else "weak" if abs(r1) > bound else "independent",
            "sampling_regular": reg, "trend_detected": bool(mk["p_value"] < 0.05), "ljung_box": ljung_box_test(x, min(10, n // 5), min_n=min_n) if n >= min_n else None,
            "valid": True, "reason_code": None}


def ljung_box_test(values, h: int | None = None, fitted_params: int = 0, min_n: int = 30, alpha: float = ALPHA) -> dict:
    """Q = n (n + 2) sum_{k<=h} r_k^2 / (n - k), df = h - fitted_params, p = chi2.sf(Q, df); default h = min(10, n // 5). h < 1 or df <= 0 ->
    ValueError; n < min_n -> InsufficientData."""
    x = _x(values, min_n)
    n = len(x)
    h = min(10, n // 5) if h is None else h
    if h < 1 or h >= n:
        raise BadArgument("lags must be at least 1 and below n")
    df = h - fitted_params
    if df <= 0:
        raise BadArgument("degrees of freedom must be positive: lags must exceed fitted_params")
    if np.ptp(x) == 0:
        raise BadArgument("zero variance")
    r = _acf(x, h)
    q = float(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, h + 1))))
    p = float(stats.chi2.sf(q, df))
    trend = bool(n >= 8 and mann_kendall_trend_test(x, min_n=3)["p_value"] < 0.05)
    return {"n": n, "h": h, "df": df, "q": q, "p_value": p, "reject": bool(p < alpha), "r": r.tolist(), "r1": float(r[0]), "trend_detected": trend,
            "note": "a trend or a level shift makes the test reject: remove it before judging independence" if trend and p < alpha else None}


def durbin_watson(residuals, regressors: int = 1, times=None, lagged_dependent: bool = False) -> dict:
    """d = sum (e_t - e_{t-1})^2 / sum e_t^2 (0..4), r1 ~ 1 - d/2. The Durbin-Watson bounds d_L / d_U are not tabulated here (None) so the verdict
    is 'inconclusive' unless d is exactly 2; n < 15 shows the statistic only. sum e^2 = 0 -> valid False (perfect fit). `times` with a gap CV above
    0.5 -> sampling_regular False. lagged_dependent (residuals of a model with a lagged y, e.g. AR residuals) -> statistic and a note, never a verdict
    (d is biased toward 2: use Durbin's h or the Breusch-Godfrey test)."""
    e = _x(residuals, 2)
    den = float(np.sum(e ** 2))
    reg = True
    if times is not None:
        t = np.asarray([float(v) if isinstance(v, (int, float, np.integer, np.floating)) else np.datetime64(v, "s").astype("int64") for v in times], dtype="float64")
        if len(t) != len(e):
            raise BadArgument("times must have one entry per residual")
        gaps = np.diff(t)
        reg = bool(len(gaps) == 0 or gaps.mean() == 0 or gaps.std() / gaps.mean() <= 0.5)
    if den == 0:
        return {"d": None, "r1_approx": None, "d_lower": None, "d_upper": None, "verdict": None, "n": len(e), "valid": False, "reason_code": "PERFECT_FIT",
                "sampling_regular": reg, "note": "residuals are all zero: perfect fit, the statistic is undefined"}
    d = float(np.sum(np.diff(e) ** 2) / den)
    notes = ["Durbin-Watson bounds are not tabulated: compare d with the published d_L / d_U for n and the regressors"]
    verdict = "none" if len(e) >= 15 and d == 2.0 else "inconclusive"
    if len(e) < 15:
        verdict = None
        notes.append("n < 15: statistic only, no verdict")
    if lagged_dependent:
        verdict = None
        notes.append("not valid with a lagged dependent variable: no verdict (use Durbin's h or the Breusch-Godfrey test)")
    if not reg:
        notes.append("irregular spacing: the statistic assumes equally spaced observations")
    return {"d": d, "r1_approx": 1 - d / 2, "d_lower": None, "d_upper": None, "verdict": verdict, "n": len(e), "valid": True, "reason_code": None,
            "sampling_regular": reg, "note": "; ".join(notes)}


# ------------------------------------------------------------------ 62 runs, 63 Mann-Kendall

def _runs_exact_cdf(n1: int, n2: int):
    from math import comb
    total = comb(n1 + n2, n1)

    def pmf(r):
        if r < 2:
            return 0.0
        if r % 2 == 0:
            k = r // 2
            return 2 * comb(n1 - 1, k - 1) * comb(n2 - 1, k - 1) / total
        k = (r - 1) // 2
        a = comb(n1 - 1, k - 1) * comb(n2 - 1, k) if k >= 1 else 0
        b = comb(n1 - 1, k) * comb(n2 - 1, k - 1) if k >= 1 else 0
        return (a + b) / total
    return pmf


def runs_test(values, min_n: int = 10) -> dict:
    """Wald-Wolfowitz runs about the median (readings on the median dropped). E[R] = 2 n1 n2/(n1 + n2) + 1, Var as in the prompt, z, normal two-sided
    p; exact p (twice the smaller tail, capped at 1) when both n1, n2 <= 20. direction 'too_few' (z < 0) / 'too_many' (z > 0). n1 + n2 < min_n
    -> InsufficientData; n1 = 0 or n2 = 0 -> valid False."""
    x = _x(values, 1)
    med = float(np.median(x))
    s = np.sign(x - med)
    on = int(np.sum(s == 0))
    s = s[s != 0]
    n1, n2 = int(np.sum(s > 0)), int(np.sum(s < 0))
    base = {"n": len(x), "n_above": n1, "n_below": n2, "n_on_median": on}
    undefined = {**base, "runs": None, "expected_runs": None, "variance": None, "z": None, "p_value": None, "p_method": None, "direction": None,
                 "reject": False, "valid": False}
    if n1 + n2 == 0 and len(x) >= min_n:                       # every reading on the median: undefined, not a 422
        return {**undefined, "reason_code": "ALL_ON_MEDIAN"}
    if n1 + n2 < min_n:
        raise InsufficientData(n1 + n2, min_n)
    if n1 == 0 or n2 == 0:
        return {**undefined, "reason_code": "ONE_SIDED"}
    runs = int(1 + np.sum(s[1:] != s[:-1]))
    N = n1 + n2
    er = 2 * n1 * n2 / N + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - N) / (N ** 2 * (N - 1))
    z = (runs - er) / math.sqrt(var) if var > 0 else 0.0
    p_norm = float(2 * stats.norm.sf(abs(z)))
    if n1 <= 20 and n2 <= 20:
        pmf = _runs_exact_cdf(n1, n2)
        lo = sum(pmf(r) for r in range(2, runs + 1))
        hi = sum(pmf(r) for r in range(runs, N + 1))
        p, method = min(1.0, 2 * min(lo, hi)), "exact"
        p_one = lo if runs < er else hi
    else:
        p, method, p_one = p_norm, "normal", None
    return {**base, "runs": runs, "expected_runs": er, "variance": var, "z": z, "p_value": float(p), "p_normal": p_norm, "p_one_sided": p_one,
            "p_method": method, "direction": "too_many" if z > 0 else "too_few" if z < 0 else "as_expected", "reject": bool(p < 0.05), "valid": True, "reason_code": None}


def _mk_s_exact_p(s: int, n: int) -> float:
    """Exact two-sided p of Kendall's S for n < 10 without ties: the distribution of the inversion count by dynamic programming."""
    counts = {0: 1}
    for i in range(2, n + 1):
        new: dict[int, int] = {}
        for k, c in counts.items():
            for j in range(i):
                new[k + j] = new.get(k + j, 0) + c
        counts = new
    total = math.factorial(n)
    pairs = n * (n - 1) // 2
    # S = pairs - 2 * inversions
    tail = sum(c for inv, c in counts.items() if abs(pairs - 2 * inv) >= abs(s))
    return min(1.0, tail / total)


MK_EXACT_MAX_N = 5000          # above this the O(n^2) pair matrix is replaced by the O(n log n) S and a sampled Sen slope
MK_SEN_SAMPLE_PAIRS = 200_000
MK_ACF_MAX_LAGS = 1000


def _mk_s_large(x: np.ndarray) -> int:
    """Kendall S of x against time order in O(n log n) (scipy's tau-b: S = tau_b sqrt((n0 - n1)(n0 - n2)), n2 = 0 as time has no ties)."""
    n = len(x)
    n0 = n * (n - 1) / 2
    _, tc = np.unique(x, return_counts=True)
    n1 = float(np.sum(tc * (tc - 1) / 2))
    tau = float(stats.kendalltau(np.arange(n), x, variant="b").statistic)
    return int(round(tau * math.sqrt((n0 - n1) * n0))) if n0 > n1 else 0


def mann_kendall_trend_test(values, days_per_reading: float | None = None, min_n: int = 8, times=None, seasonal: bool = False) -> dict:
    """S = sum_{i<j} sign(x_j - x_i); Var(S) = [n(n-1)(2n+5) - sum t(t-1)(2t+5)]/18; Z = (S -/+ 1)/sqrt(Var), two-sided p; exact p for n < 10
    without ties. tau = S / (n(n-1)/2); Sen's slope = median of (x_j - x_i)/(j - i). When the lag-1 autocorrelation of the detrended ranks is
    significantly positive (n >= 10), Var is multiplied by the Hamed-Rao factor n/n* (autocorrelation_corrected). n < min_n -> InsufficientData;
    all equal -> S = 0, Var = 0, Z = 0, p = 1. seasonal=True -> BadArgument (the seasonal Mann-Kendall test is out of scope: the non-seasonal test is
    never used silently). `times` with a gap CV above 0.5 -> sampling_regular False. Above MK_EXACT_MAX_N readings S comes from an O(n log n)
    algorithm and Sen's slope from a fixed-seed sample of MK_SEN_SAMPLE_PAIRS pairs (sen_approximate True): 200 000 readings take a second or two."""
    if seasonal:
        raise BadArgument("seasonal data are out of scope for this test: use a seasonal Mann-Kendall test or remove the season first")
    x = _x(values, min_n)
    n = len(x)
    reg = True
    if times is not None:
        t = np.asarray([float(v) if isinstance(v, (int, float, np.integer, np.floating)) else np.datetime64(v, "s").astype("int64") for v in times], dtype="float64")
        if len(t) != n:
            raise BadArgument("times must have one entry per reading")
        gaps = np.diff(t)
        reg = bool(len(gaps) == 0 or gaps.mean() == 0 or gaps.std() / gaps.mean() <= 0.5)
    big = n > MK_EXACT_MAX_N
    idx = np.arange(n)
    _, tcounts = np.unique(x, return_counts=True)
    ties = tcounts[tcounts > 1]
    var = (n * (n - 1) * (2 * n + 5) - float(np.sum(ties * (ties - 1) * (2 * ties + 5)))) / 18.0
    if not big:
        diff = x[None, :] - x[:, None]
        iu = np.triu_indices(n, 1)
        s = int(np.sum(np.sign(diff[iu])))
        sen = float(np.median(diff[iu] / (idx[None, :] - idx[:, None])[iu]))
    else:
        s = _mk_s_large(x)
        rng = np.random.default_rng(0)
        a = rng.integers(0, n, MK_SEN_SAMPLE_PAIRS)
        b = rng.integers(0, n, MK_SEN_SAMPLE_PAIRS)
        keep = a != b
        a, b = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])
        sen = float(np.median((x[b] - x[a]) / (b - a)))
    corrected = False
    if var > 0:
        det = x - sen * idx
        r1 = float(_acf(stats.rankdata(det), 1)[0]) if np.ptp(det) > 0 else 0.0
        if r1 > 1.96 / math.sqrt(n) and n >= 10:           # only positive autocorrelation inflates significance
            kmax = min(n - 1, MK_ACF_MAX_LAGS)
            rk = _acf(stats.rankdata(det), kmax)
            sig = np.abs(rk) > 1.96 / math.sqrt(n)
            ks = np.arange(1, kmax + 1)
            fac = 1 + 2 / (n * (n - 1) * (n - 2)) * float(np.sum((n - ks) * (n - ks - 1) * (n - ks - 2) * rk * sig))
            if fac > 1:
                var *= fac
                corrected = True
    if var <= 0 or s == 0:
        z = 0.0
    else:
        z = (s - 1) / math.sqrt(var) if s > 0 else (s + 1) / math.sqrt(var)
    exact = n < 10 and len(ties) == 0
    p = _mk_s_exact_p(s, n) if exact else float(2 * stats.norm.sf(abs(z)))
    if var <= 0:
        p = 1.0
    return {"n": n, "s": s, "var_s": var, "z": z, "p_value": p, "tau": s / (n * (n - 1) / 2), "sen_slope_per_reading": sen,
            "sen_slope_per_day": None if days_per_reading is None or days_per_reading <= 0 else sen / days_per_reading,
            "direction": "none" if p >= 0.05 else "rising" if s > 0 else "falling", "tie_corrected": len(ties) > 0,
            "autocorrelation_corrected": corrected, "p_method": "exact" if exact else "normal", "sampling_regular": reg, "sen_approximate": big,
            "note": None if reg else "irregular sampling intervals: the test assumes equally spaced readings"}


__all__ = [n for n in dir() if not n.startswith("_")]
_ = cap
