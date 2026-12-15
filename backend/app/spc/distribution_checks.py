# Describe this file: tests for the shape of the data (normality, outliers, independence), with no database use.
"""Distribution, normality, outlier and independence checks (float64, no I/O). Every test returns plain dicts; a test that cannot be evaluated
returns valid False with a note instead of a number. Outlier flags are display flags only: nothing here ever excludes a reading."""
# Let type hints be stored as plain text so newer type-hint styles work everywhere.
from __future__ import annotations

# Import math for square roots, logarithms and checking numbers.
import math

# Import numpy for fast number-array work.
import numpy as np
# Import scipy's stats tools for the statistical tests.
from scipy import stats

# Import the error types this file raises for bad input or too little data.
from app.errors import BadArgument, InsufficientData
# Import the capability module, used by a few helper checks.
from app.spc import capability as cap

# Set the usual significance level of 5 % used by the tests.
ALPHA = 0.05


# Define a helper that turns the values into a checked number array.
def _x(values, min_n: int = 1) -> np.ndarray:
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Check whether it is not a one-dimensional list of finite numbers.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise BadArgument("values must be a finite 1-D sequence")
    # Check whether there are fewer values than the minimum.
    if len(x) < min_n:
        # If so, stop with an error for too little data.
        raise InsufficientData(len(x), min_n)
    # Return the checked array.
    return x


# ------------------------------------------------------------------ 44 / 45 histogram

# Define a function that works out the best histogram bin width (Freedman-Diaconis rule).
def freedman_diaconis_width(values) -> float:
    # Explain the formula: twice the interquartile range divided by the cube root of n.
    """h = 2 IQR / n^(1/3), IQR by linear (type 7) quartiles; 0 when the IQR is 0."""
    # Check the values.
    x = _x(values, 1)
    # Work out the first and third quartiles.
    q1, q3 = np.quantile(x, [0.25, 0.75])
    # Return the bin width.
    return float(2 * (q3 - q1) / len(x) ** (1 / 3))


# Define a function that gives the number of bins by Sturges' rule.
def sturges_bins(n: int) -> int:
    # Return the log base 2 of n, rounded up, plus one.
    return math.ceil(math.log2(n)) + 1


# Define a helper that finds the first bin edge and the number of bins for a given width.
def _edges(lo: float, hi: float, h: float):
    # Find the first edge, a whole multiple of the width at or below the smallest value.
    origin = math.floor(lo / h + 1e-12) * h
    # Work out how many bins are needed to reach the largest value.
    k = max(1, math.ceil((hi - origin) / h - 1e-12))
    # Check whether the largest value would fall exactly on the end of the last bin.
    if origin + k * h <= hi:                    # the maximum must fall in the (closed) last bin
        # If so, add one more bin so it falls inside.
        k += 1
    # Return the first edge and the number of bins.
    return origin, k


# Define a function that builds the histogram bins and counts.
def histogram_bins(values, bins="auto", resolution: float | None = None) -> dict:
    # Explain how the width, the edges and the limits on the number of bins are chosen.
    """Freedman-Diaconis width (Sturges when IQR = 0), rounded up to a multiple of `resolution`, edges aligned to multiples of the width, k clamped
    to [5, 50] (halving h while k < 5, but never below the resolution), half-open bins [a, b) with the last bin closed. bins = an integer gives
    that many equal bins over [min, max] (method 'manual'). All readings equal: one bar of width `resolution` (or 1). The returned bin_width is
    the drawn one."""
    # Check the values.
    x = _x(values, 1)
    # Take the smallest value, the largest value and the number of values.
    lo, hi, n = float(x.min()), float(x.max()), len(x)
    # Check whether all values are equal.
    if hi == lo:
        # If so, use the reading resolution (or 1) as the bar width.
        w = resolution or 1.0
        # Return a single bar centred on that value.
        return {"n": n, "method": "freedman_diaconis", "bin_width": w, "origin": lo - w / 2, "clamped": False, "bins": [{"lo": lo - w / 2, "hi": lo + w / 2, "count": n}]}
    # Check whether a fixed number of bins was asked for.
    if bins != "auto":
        # If so, read the number of bins.
        k = int(bins)
        # Check whether it is below 1.
        if k < 1:
            # If so, stop with an error.
            raise BadArgument("bins must be a positive integer")
        # Work out the width of each bin.
        w = (hi - lo) / k
        # Make the bin edges.
        edges = [lo + i * w for i in range(k + 1)]
        # Note that the method is "manual" and the origin is the smallest value.
        method, origin = "manual", lo
    # Otherwise (the bins are chosen automatically).
    else:
        # Work out the Freedman-Diaconis width.
        h = freedman_diaconis_width(x)
        # Name the method.
        method = "freedman_diaconis"
        # Check whether the width is not above zero.
        if h <= 0:
            # If so, use Sturges' rule instead.
            method, h = "sturges", (hi - lo) / sturges_bins(n)
        # Check whether no reading resolution is given.
        if not resolution:
            # no resolution: k = ceil(range / h) equal bins over [min, max] (numpy 'fd'), edge values go to the upper bin except the maximum
            # Work out the number of equal bins needed.
            k_raw = max(1, math.ceil((hi - lo) / h - 1e-12))
            # Cap the number of bins at 50.
            k = min(50, k_raw)
            # Note whether the cap was applied.
            clamped = k_raw > 50
            # Work out the width of each bin.
            w = (hi - lo) / k
            # Make the bin edges.
            edges = [lo + i * w for i in range(k + 1)]
            # Make sure the last edge is exactly the largest value.
            edges[-1] = hi
            # Start the counts of every bin at zero.
            counts = np.zeros(k, dtype=int)
            # Loop over the bin number of every value.
            for i in np.clip(np.searchsorted(edges, x, side="right") - 1, 0, k - 1):
                # Add one to the count of that bin.
                counts[i] += 1
            # Return the number of values, the method, the width, the origin and the clamped flag.
            return {"n": n, "method": method, "bin_width": float(w), "origin": float(lo), "clamped": clamped,
                    # Add the list of bins with their edges and counts.
                    "bins": [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "count": int(counts[i])} for i in range(k)]}
        # Check whether a reading resolution is given.
        if resolution:
            # If so, round the width up to a multiple of the resolution.
            h = max(resolution, math.ceil(h / resolution - 1e-12) * resolution)
        # Work out the first edge and the number of bins.
        origin, k = _edges(lo, hi, h)
        # Repeat while there are fewer than 5 bins and the width can still be halved.
        while k < 5 and (resolution is None or h / 2 >= resolution):
            # Halve the width.
            h /= 2
            # Work out the first edge and the number of bins again.
            origin, k = _edges(lo, hi, h)
        # Note whether there are too many bins.
        clamped = k > 50
        # Repeat while there are more than 50 bins.
        while k > 50:
            # Widen the bins.
            h = h * k / 50
            # Check whether a resolution is given.
            if resolution:
                # If so, round the width up to a multiple of it.
                h = math.ceil(h / resolution - 1e-12) * resolution
            # Work out the first edge and the number of bins again.
            origin, k = _edges(lo, hi, h)
        # Keep the final width.
        w = h
        # Make the bin edges.
        edges = [origin + i * h for i in range(k + 1)]
    # Start the counts of every bin at zero.
    counts = np.zeros(len(edges) - 1, dtype=int)
    # Work out the bin number of every value.
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(counts) - 1)
    # Loop over those bin numbers.
    for i in idx:
        # Add one to the count of that bin.
        counts[i] += 1
    # Return the number of values, the method, the width, the origin and whether the bins were capped.
    return {"n": n, "method": method, "bin_width": float(w), "origin": float(edges[0]), "clamped": bool(locals().get("clamped", False)),
            # Add the list of bins with their edges and counts.
            "bins": [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "count": int(counts[i])} for i in range(len(counts))]}


# Define a function that works out the expected counts of a normal curve for each histogram bin.
def normal_curve_on_a_histogram(edges, n: int, mean: float, sigma_overall: float, sigma_within: float | None = None) -> dict | None:
    # Explain the formula and what is returned.
    """Expected counts per bin E = N [Phi((b - mean)/s) - Phi((a - mean)/s)] (exact difference) for overall and within sigma, the expected count
    outside the bins, and the smooth curve on a grid of 201 points over mean +- 4 sigma (midpoint density N w phi(z)/s with w the mean bin
    width). None when n < 10 or sigma_overall = 0."""
    # Loop over the three numbers that must be finite.
    for name, v in (("mean", mean), ("sigma_overall", sigma_overall), ("sigma_within", sigma_within)):
        # Check whether the number is given but is not finite.
        if v is not None and not math.isfinite(v):
            # If so, stop with an error naming it.
            raise BadArgument(f"{name} must be finite")
    # Turn the bin edges into an array.
    e = np.asarray(edges, dtype="float64")
    # Check whether the edges are not a finite, strictly rising list.
    if e.ndim != 1 or len(e) < 2 or not np.all(np.isfinite(e)) or np.any(np.diff(e) <= 0):
        # If so, stop with an error.
        raise BadArgument("bin edges must be finite and strictly increasing (unsorted or overlapping edges)")
    # Check whether there are fewer than 10 values or the sigma is not above zero.
    if n < 10 or not sigma_overall > 0:
        # If so, return nothing.
        return None
    # Work out the average bin width.
    w = float(np.mean(np.diff(e)))

    # Define a helper that works out the expected counts for one sigma.
    def per_bin(s):
        # Work out the normal cumulative chance at every edge.
        c = stats.norm.cdf((e - mean) / s)
        # Return the expected count in each bin and outside all bins.
        return (n * np.diff(c)).tolist(), float(n * (c[0] + (1 - c[-1])))

    # Work out the expected counts using the overall sigma.
    eo, out_o = per_bin(sigma_overall)
    # Check whether a usable within sigma was given.
    has_w = sigma_within is not None and sigma_within > 0
    # If so, work out the expected counts using it.
    ew, out_w = per_bin(sigma_within) if has_w else (None, None)
    # Take the larger sigma for the width of the curve.
    s_max = max(sigma_overall, sigma_within or 0.0)
    # Make a grid of 201 points from four sigmas below to four above the mean.
    grid = np.linspace(mean - 4 * s_max, mean + 4 * s_max, 201)
    # Define a helper that works out the height of the smooth curve for a sigma.
    curve = lambda s: (n * w * stats.norm.pdf((grid - mean) / s) / s).tolist()
    # Return the expected counts, the counts outside the bins and the curve.
    return {"expected_overall": eo, "expected_within": ew, "expected_outside_bins_overall": out_o, "expected_outside_bins_within": out_w,
            # Add the curve values on the grid for the overall and within sigma.
            "curve": {"x": grid.tolist(), "y_overall": curve(sigma_overall), "y_within": curve(sigma_within) if has_w else None}}


# ------------------------------------------------------------------ 46 box plot

# Define a function that works out the box plot numbers (quartiles, fences and outliers).
def box_plot_fences(values, ids=None) -> dict:
    # Explain the quartiles, the fences, the whiskers and the special cases.
    """Q1, median, Q3 (type 7), IQR, Tukey fences Q1 - 1.5 IQR / Q3 + 1.5 IQR, whiskers at the most extreme readings inside the fences, outliers
    beyond the fences ('far' beyond 3 IQR). IQR = 0: no outlier marking (spread_too_small). n < 5: points_only, no fences."""
    # Check the values.
    x = _x(values, 1)
    # Count them.
    n = len(x)
    # Use the given ids, or the positions.
    ids = list(range(n)) if ids is None else list(ids)
    # Work out the quartiles and the median.
    q1, med, q3 = (float(v) for v in np.quantile(x, [0.25, 0.5, 0.75]))
    # Work out the interquartile range.
    iqr = q3 - q1
    # Start the result with the quartiles and empty fences.
    out = {"n": n, "q1": q1, "median": med, "q3": q3, "iqr": iqr, "lower_fence": None, "upper_fence": None, "whisker_low": float(x.min()),
           # Add the largest value, an empty outlier list and the flags.
           "whisker_high": float(x.max()), "outliers": [], "n_outliers_total": 0, "points_only": n < 5, "spread_too_small": False}
    # Check whether there are fewer than 5 values.
    if n < 5:
        # If so, return the points only, without fences.
        return out
    # Check whether the interquartile range is zero.
    if iqr == 0:
        # If so, flag that the spread is too small to mark outliers.
        out["spread_too_small"] = True
        # Return the result.
        return out
    # Work out the lower and upper fences.
    lf, uf = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    # Take the values inside the fences.
    inside = x[(x >= lf) & (x <= uf)]
    # Save the fences and the whiskers (the most extreme values inside the fences).
    out.update(lower_fence=lf, upper_fence=uf, whisker_low=float(inside.min()), whisker_high=float(inside.max()))
    # List the values outside the fences, marking those far outside.
    out["outliers"] = [{"measurement_id": i, "value": float(v), "far": bool(v < q1 - 3 * iqr or v > q3 + 3 * iqr)}
                       # Loop over each value with its id, keeping only those beyond a fence.
                       for i, v in zip(ids, x) if v < lf or v > uf]
    # Count the outliers.
    out["n_outliers_total"] = len(out["outliers"])
    # Return the result.
    return out


# ------------------------------------------------------------------ 47-52 normality tests

# Define a helper that gives a note when there are few distinct values.
def _distinct_note(x) -> str | None:
    # Return the note if there are fewer than 10 distinct values, otherwise nothing.
    return "fewer than 10 distinct values: ties lower the statistic" if len(np.unique(x)) < 10 else None


# Define a function that runs the Shapiro-Wilk normality test.
def shapiro_wilk_test(values, alpha: float = ALPHA) -> dict:
    # Explain the inputs and the cases where the test is not valid.
    """W and p from scipy.stats.shapiro (Royston). n < 3 -> InsufficientData; n > 5000 or identical values -> valid False."""
    # Check the values (at least 3).
    x = _x(values, 3)
    # Check whether there are more than 5000 values or all are equal.
    if len(x) > 5000 or np.ptp(x) == 0:
        # If so, return a result marked not valid.
        return {"name": "shapiro_wilk", "statistic": None, "p_value": None, "critical_value": None, "reject": False, "valid": False,
                # Add the note that explains why.
                "note": "n above 5000" if len(x) > 5000 else "all values identical: W undefined"}
    # Run the test.
    w, p = stats.shapiro(x)
    # Return the statistic, the p-value and whether normality is rejected.
    return {"name": "shapiro_wilk", "statistic": float(w), "p_value": float(p), "critical_value": None, "reject": bool(p < alpha), "valid": True,
            # Add the note, the skewness and the excess kurtosis.
            "note": _distinct_note(x), "skewness": float(stats.skew(x)), "excess_kurtosis": float(stats.kurtosis(x))}      # effect size beside p (a large n rejects trivial departures)


# Define a function that runs the Anderson-Darling normality test.
def anderson_darling_test(values) -> dict:
    # Explain the formula and the decision rule.
    """A2 = -n - (1/n) sum (2i - 1)[ln F(x_i) + ln(1 - F(x_{n+1-i}))] with F the normal cdf at the sample mean / s (divisor n - 1), clipped away from
    0 and 1; A*2 = A2 (1 + 0.75/n + 2.25/n^2); p by D'Agostino & Stephens; reject at 5 % when A*2 > 0.752. n < 8 -> InsufficientData;
    s = 0 -> valid False."""
    # Check and sort the values (at least 8).
    x = np.sort(_x(values, 8))
    # Count them.
    n = len(x)
    # Check whether all values are equal.
    if x.std(ddof=1) == 0:
        # If so, return a result marked not valid.
        return {"name": "anderson_darling", "statistic": None, "statistic_adjusted": None, "p_value": None, "critical_value_5pct": None,
                # Add the note that all values are identical.
                "critical_value": None, "reject": False, "valid": False, "note": "all values identical"}
    # Work out the normal cumulative chance of each value, kept slightly away from 0 and 1.
    f = np.clip(stats.norm.cdf((x - x.mean()) / x.std(ddof=1)), 1e-300, 1 - 1e-16)
    # Make the numbers 1 to n.
    i = np.arange(1, n + 1)
    # Work out the Anderson-Darling statistic.
    a2 = float(-n - np.sum((2 * i - 1) / n * (np.log(f) + np.log1p(-f[::-1]))))
    # Work out the sample-size adjustment.
    adj = 1 + 0.75 / n + 2.25 / n ** 2
    # Work out the adjusted statistic.
    a = a2 * adj
    # Check whether the statistic is at least 0.6.
    if a >= 0.6:
        # If so, cap it at the point where the formula turns around, to avoid overflow.
        b = min(a, 5.709 / (2 * 0.0186))                    # past this turning point (about 153) the fit rises again and overflows; p is about 0 there
        # Work out the p-value with the formula for large statistics.
        p = math.exp(1.2937 - 5.709 * b + 0.0186 * b ** 2)
    # Otherwise, check whether it is at least 0.34.
    elif a >= 0.34:
        # If so, work out the p-value with the formula for medium statistics.
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    # Otherwise, check whether it is at least 0.2.
    elif a >= 0.2:
        # If so, work out the p-value with the formula for smaller statistics.
        p = 1 - math.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    # Otherwise.
    else:
        # Work out the p-value with the formula for the smallest statistics.
        p = 1 - math.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    # Keep the p-value between 0 and 1.
    p = float(min(1.0, max(0.0, p)))
    # Return the statistics, the p-value and the critical value.
    return {"name": "anderson_darling", "statistic": a2, "statistic_adjusted": a, "p_value": p, "critical_value_5pct": 0.752 / adj,
            # Add whether normality is rejected, that the test is valid and the note.
            "critical_value": 0.752 / adj, "reject": bool(a > 0.752), "valid": True, "note": _distinct_note(x)}


# Define a function that runs the D'Agostino K-squared normality test.
def d_agostino_k2(values, alpha: float = ALPHA) -> dict:
    # Explain the test and the sample sizes it needs.
    """Omnibus K2 = Z1^2 + Z2^2 (scipy normaltest on the moment skewness and kurtosis), p = exp(-K2/2). Shown for n >= 8 but valid only for
    n >= 20; zero variance -> invalid. components: z_skew, z_kurt (kurtosis z needs n >= 20, else None)."""
    # Check the values.
    x = _x(values, 1)
    # Count them.
    n = len(x)
    # Start the result with empty values and the test marked not valid.
    base = {"name": "dagostino_k2", "statistic": None, "p_value": None, "critical_value": None, "components": None, "reject": False, "valid": False,
            # Add the largest standardised value as empty.
            "max_abs_z": None}
    # Check whether all values are equal.
    if np.ptp(x) == 0:
        # If so, return a result with the note "zero variance".
        return {**base, "note": "zero variance"}
    # Check whether there are fewer than 8 values.
    if n < 8:
        # If so, return a result with the note that n is too small.
        return {**base, "note": "n below 8: not computed"}
    # Work out the skewness z value.
    zs = float(stats.skewtest(x).statistic)
    # Work out the kurtosis z value, only for 20 or more values.
    zk = float(stats.kurtosistest(x).statistic) if n >= 20 else None
    # Work out the largest standardised reading, because outliers dominate the statistics.
    zmax = float(np.max(np.abs((x - x.mean()) / x.std(ddof=1))))              # outliers dominate both moments: the largest standardised reading
    # Check whether the kurtosis z value is missing.
    if zk is None:
        # If so, return the skewness part with a note that the test is not valid.
        return {**base, "components": {"z_skew": zs, "z_kurt": None}, "max_abs_z": zmax, "note": "n below 20: invalid (kurtosis z needs n >= 20)"}
    # Run the combined test.
    k2, p = stats.normaltest(x)
    # Return the statistic, the p-value and the parts.
    return {**base, "statistic": float(k2), "p_value": float(p), "components": {"z_skew": zs, "z_kurt": zk}, "reject": bool(p < alpha), "valid": True,
            # Add the largest standardised reading and a note.
            "max_abs_z": zmax, "note": f"max |z| = {max(abs(zs), abs(zk)):.3f}"}


# Define a function that runs the Jarque-Bera normality test.
def jarque_bera_test(values, alpha: float = ALPHA) -> dict:
    # Explain the formula and the cases where it is not valid.
    """JB = (n/6)(S^2 + K^2/4) with moment skewness S and excess kurtosis K (divisor n, centred); p = exp(-JB/2) (scipy.stats.jarque_bera).
    n < 30 or m2 = 0 -> valid False; p approximate below n = 2000."""
    # Check the values.
    x = _x(values, 1)
    # Count them.
    n = len(x)
    # Check whether all values are equal.
    if np.ptp(x) == 0:
        # If so, return a result marked not valid.
        return {"name": "jarque_bera", "statistic": None, "p_value": None, "critical_value": None, "approximate": False, "reject": False, "valid": False,
                # Add the note "zero variance".
                "note": "zero variance"}
    # Run the test.
    r = stats.jarque_bera(x)
    # The test is valid only for 30 or more values.
    ok = n >= 30
    # Return the statistic, the p-value and whether it is only approximate.
    return {"name": "jarque_bera", "statistic": float(r.statistic), "p_value": float(r.pvalue), "critical_value": None, "approximate": n < 2000,
            # Add whether normality is rejected, whether it is valid and a note.
            "reject": bool(ok and r.pvalue < alpha), "valid": ok, "note": None if ok else "n below 30: not valid"}


# Define a function that runs the Kolmogorov-Smirnov test against a named distribution.
def kolmogorov_smirnov(values, distribution: str, params, params_source: str = "fixed") -> dict:
    # Explain the inputs and the cases where the p-value is not valid.
    """One-sample KS D = max |F_n - F| against a fully specified distribution (scipy name, e.g. 'norm', 'lognorm', 'weibull_min'; params in scipy
    order). Exact p for n <= 100. params_source 'estimated_from_same_data' returns p_value None and points to Lilliefors. sigma <= 0 ->
    ValueError."""
    # Check the values.
    x = _x(values, 1)
    # Look up the distribution by name.
    d = getattr(stats, distribution, None)
    # Check whether it is unknown.
    if d is None or not hasattr(d, "cdf"):
        # If so, stop with an error.
        raise BadArgument(f"unknown distribution {distribution!r}")
    # Try to create the distribution with the given parameters.
    try:
        # Create the distribution object.
        frozen = d(*params)
    # If that fails, handle the error.
    except Exception as e:
        # Stop with an error saying the parameters are invalid.
        raise BadArgument(f"invalid parameters: {e}") from None
    # Check whether a normal distribution has no positive sigma.
    if distribution == "norm" and not (len(params) == 2 and params[1] > 0):
        # If so, stop with an error.
        raise BadArgument("a normal distribution needs a positive sigma")
    # Run the test, using the exact method for up to 100 values.
    r = stats.kstest(x, frozen.cdf, method="exact" if len(x) <= 100 else "auto")
    # Check whether the parameters were estimated from the same data.
    if params_source == "estimated_from_same_data":
        # If so, return the statistic but no p-value, because it would be wrong.
        return {"d": float(r.statistic), "p_value": None, "n": len(x), "valid": False, "conservative": False,
                # Add a note that Lilliefors' test should be used instead.
                "note": "parameters were estimated from the same data: the KS p-value is invalid, use Lilliefors"}
    # Check whether the data has many ties (a discrete or rounded scale).
    discrete = len(np.unique(x)) < 0.9 * len(x)                                       # ties / heavy rounding: the continuous-distribution p is conservative
    # Return the statistic and the p-value.
    return {"d": float(r.statistic), "p_value": float(r.pvalue), "n": len(x), "valid": True, "conservative": bool(discrete),
            # Add a note that the p-value is conservative for such data.
            "note": "discrete or heavily rounded data: the p-value is conservative" if discrete else None}


# Set the version name of the critical-value tables below.
DISTRIBUTION_TABLES_VERSION = "v1"        # the critical-value tables below are constants: read-only, versioned
# Store the 5 % critical values of the Lilliefors test.
LILLIEFORS_5 = {4: .381, 5: .337, 6: .319, 7: .300, 8: .285, 9: .271, 10: .258, 11: .249, 12: .242, 13: .234, 14: .227, 15: .220, 16: .213,
                # Continue the table of Lilliefors values.
                17: .206, 18: .200, 19: .195, 20: .190, 25: .173, 30: .161}
# Store the 5 % critical values of the Ryan-Joiner test.
RYAN_JOINER_5 = {10: 0.9180, 20: 0.9503, 30: 0.9639}
# Import the types module under a short name.
import types as _types
# Make the Lilliefors table read-only.
LILLIEFORS_5 = _types.MappingProxyType(LILLIEFORS_5)
# Make the Ryan-Joiner table read-only.
RYAN_JOINER_5 = _types.MappingProxyType(RYAN_JOINER_5)


# Define a function that gives the Lilliefors 5 % critical value for a sample size.
def lilliefors_critical_5pct(n: int) -> tuple[float, bool]:
    # Explain the table values, the interpolation and the large-sample formula.
    """(critical D, approximate): table values for n = 4..20, 25, 30; interpolated between table points (approximate); 0.886/sqrt(n) above 30."""
    # Check whether n is above 30.
    if n > 30:
        # If so, return the large-sample formula, marked approximate.
        return 0.886 / math.sqrt(n), True
    # Check whether n is in the table.
    if n in LILLIEFORS_5:
        # If so, return the table value.
        return LILLIEFORS_5[n], False
    # List the table sizes in order.
    ks = sorted(LILLIEFORS_5)
    # Find the nearest table size below n.
    lo = max(k for k in ks if k < n)
    # Find the nearest table size above n.
    hi = min(k for k in ks if k > n)
    # Return a value interpolated between them, marked approximate.
    return LILLIEFORS_5[lo] + (LILLIEFORS_5[hi] - LILLIEFORS_5[lo]) * (n - lo) / (hi - lo), True


# Define a function that runs the Lilliefors normality test.
def lilliefors_test(values) -> dict:
    # Explain the statistic and where the p-value comes from.
    """D = max |F_n - Phi((x - xbar)/s)| with the sample mean and s; 5 % critical value from the Lilliefors table; p from statsmodels
    (Dallal-Wilkinson). n < 5 -> InsufficientData; s = 0 -> valid False."""
    # Import the Lilliefors test from statsmodels.
    from statsmodels.stats.diagnostic import lilliefors
    # Check the values (at least 5).
    x = _x(values, 5)
    # Check whether all values are equal.
    if x.std(ddof=1) == 0:
        # If so, return a result marked not valid.
        return {"name": "lilliefors", "statistic": None, "critical_value": None, "p_value": None, "reject": False, "valid": False, "note": "all values identical"}
    # Run the test.
    d, p = lilliefors(x, dist="norm", pvalmethod="approx")
    # Look up the critical value for this sample size.
    crit, approx = lilliefors_critical_5pct(len(x))
    # Return the statistic, critical value, p-value and whether normality is rejected.
    return {"name": "lilliefors", "statistic": float(d), "critical_value": float(crit), "p_value": float(p), "reject": bool(d > crit), "valid": True,
            # Add a note about interpolation or about few distinct values.
            "note": "critical value interpolated or large-sample formula" if approx else _distinct_note(x)}


# Define a function that gives the plotting positions for a probability plot.
def plotting_positions(n: int, kind: str = "blom") -> np.ndarray:
    # Explain the Blom and Filliben formulas.
    """Plotting positions m_i for i = 1..n: 'blom' (i - 3/8) / (n + 1/4); 'filliben' m_1 = 1 - 0.5^(1/n), m_n = 0.5^(1/n), else (i - 0.3175) / (n + 0.365)."""
    # Make the numbers 1 to n.
    i = np.arange(1, n + 1, dtype="float64")
    # Check whether the Blom formula was chosen.
    if kind == "blom":
        # If so, return the Blom positions.
        return (i - 0.375) / (n + 0.25)
    # Check whether the Filliben formula was chosen.
    if kind == "filliben":
        # If so, work out the general positions.
        m = (i - 0.3175) / (n + 0.365)
        # Set the first position by the special formula.
        m[0] = 1.0 - 0.5 ** (1.0 / n)
        # Set the last position by the special formula.
        m[-1] = 0.5 ** (1.0 / n)
        # Return the positions.
        return m
    # Stop with an error if the name is neither.
    raise BadArgument("plotting_position must be 'blom' or 'filliben'")


# Define a function that runs the Ryan-Joiner normality test.
def ryan_joiner_test(values, plotting_position: str = "blom") -> dict:
    # Explain the correlation statistic and its critical value.
    """R = correlation of the sorted readings with the Blom normal scores Phi^-1((i - 3/8)/(n + 1/4)); rejects when R is below the 5 % critical
    value (table for n = 10, 20, 30, else the interpolation / the approximation 1 - 1.73/ (n + ...)... marked approximate). n < 5 -> 422."""
    # Check and sort the values (at least 5).
    x = np.sort(_x(values, 5))
    # Count them.
    n = len(x)
    # Check whether all values are equal.
    if np.ptp(x) == 0:
        # If so, return a result marked not valid.
        return {"name": "ryan_joiner", "statistic": None, "critical_value": None, "reject": False, "valid": False, "plotting_position": plotting_position,
                # Add the note that all values are identical.
                "note": "all values identical"}
    # Work out the normal scores for the plotting positions.
    b = stats.norm.ppf(plotting_positions(n, plotting_position))
    # Work out the correlation between the sorted values and the scores.
    r = float(np.corrcoef(x, b)[0, 1])
    # List the table sizes in order.
    ks = sorted(RYAN_JOINER_5)
    # Check whether the sample size is in the table.
    if n in RYAN_JOINER_5:
        # If so, use the table value.
        crit, approx = RYAN_JOINER_5[n], False
    # Otherwise.
    else:
        # Interpolate the critical value between table sizes.
        crit = float(np.interp(n, ks, [RYAN_JOINER_5[k] for k in ks]))
        # Mark it as approximate.
        approx = True
        # Check whether n is below the smallest table size.
        if n < ks[0]:                           # below the table: the critical value falls with n; extrapolate flat (conservative) and flag
            # If so, use the smallest table value.
            crit = RYAN_JOINER_5[ks[0]]
    # Return the statistic, the critical value and whether normality is rejected.
    return {"name": "ryan_joiner", "statistic": r, "critical_value": crit, "reject": bool(r < crit), "valid": True, "plotting_position": plotting_position,
            # Add a note about interpolation or about few distinct values.
            "note": "critical value interpolated from the table (approximate)" if approx else _distinct_note(x)}


# Define a function that gives the one overall normality verdict.
def normality_overall(results: list[dict], n: int, alpha: float = ALPHA) -> dict:
    # Explain the rule: Anderson-Darling for 20 or more values, otherwise Shapiro-Wilk.
    """Documented rule: Anderson-Darling for n >= 20, Shapiro-Wilk for n < 20, alpha 0.05."""
    # Choose the test by the number of values.
    name = "anderson_darling" if n >= 20 else "shapiro_wilk"
    # Find that test among the results, if it was valid.
    r = next((t for t in results if t["name"] == name and t["valid"]), None)
    # Return whether the data look normal (or nothing) with the rule used.
    return {"normality_ok": None if r is None else not r["reject"], "rule": f"{name} at alpha {alpha} (anderson_darling for n >= 20, shapiro_wilk for n < 20)"}


# Define a function that works out skewness and excess kurtosis.
def skew_kurtosis(values) -> dict:
    # Check the values.
    x = _x(values, 3)
    # Return the skewness and the excess kurtosis.
    return {"skewness": float(stats.skew(x)), "excess_kurtosis": float(stats.kurtosis(x))}


# ------------------------------------------------------------------ 53 chi-square GOF

# Define a function that runs a chi-square goodness-of-fit test.
def chi_square_goodness_of_fit(observed, expected=None, expected_proportions=None, n_estimated_params: int = 0, labels=None) -> dict:
    # Explain the formula and the inputs.
    """chi2 = sum (O - E)^2 / E, df = k - 1 - m, p = chi2.sf. Expected counts from `expected` or from `expected_proportions` x total observed.
    E = 0 with O > 0, totals differing by more than rounding, or invalid inputs -> ValueError (400); df <= 0 -> InsufficientData (422).
    valid False (with a merge suggestion) unless every E >= 1 and at least 80 % of the E >= 5."""
    # Turn the observed counts into an array.
    o = np.asarray(observed, dtype="float64")
    # Check whether they are not at least two whole non-negative counts.
    if o.ndim != 1 or len(o) < 2 or np.any(o < 0) or np.any(o != np.floor(o)):
        # If so, stop with an error.
        raise BadArgument("observed must be at least two non-negative integer counts")
    # Check whether neither or both of the two ways of giving expected values were used.
    if (expected is None) == (expected_proportions is None):
        # If so, stop with an error.
        raise BadArgument("give exactly one of expected or expected_proportions")
    # Check whether expected counts were given.
    if expected is not None:
        # If so, turn them into an array.
        e = np.asarray(expected, dtype="float64")
    # Otherwise.
    else:
        # Turn the expected proportions into an array.
        pr = np.asarray(expected_proportions, dtype="float64")
        # Check whether the proportions are the wrong length, do not sum to 1 or are negative.
        if len(pr) != len(o) or abs(pr.sum() - 1) > 1e-6 or np.any(pr < 0):
            # If so, stop with an error.
            raise BadArgument("expected_proportions must be non-negative and sum to 1")
        # Work out the expected counts from the proportions.
        e = pr * o.sum()
    # Check whether the expected counts do not match, are negative or are not finite.
    if len(e) != len(o) or np.any(e < 0) or not np.all(np.isfinite(e)):
        # If so, stop with an error.
        raise BadArgument("expected must match observed and be non-negative")
    # Check whether the totals differ by more than rounding.
    if expected is not None and abs(e.sum() - o.sum()) > 1e-6 * max(1.0, o.sum()) + 0.5:
        # If so, stop with an error.
        raise BadArgument("observed and expected totals differ")
    # Check whether any expected count is zero while a count was observed.
    if np.any((e == 0) & (o > 0)):
        # If so, stop with an error, because it cannot be tested.
        raise BadArgument("an expected count of 0 with observed > 0 cannot be tested")
    # Work out the degrees of freedom.
    df = len(o) - 1 - n_estimated_params
    # Check whether there are no degrees of freedom left.
    if df <= 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(len(o), n_estimated_params + 2, f"degrees of freedom {df} <= 0")
    # Mark the cells with a non-zero expected count.
    nz = e > 0
    # Start each cell's contribution at zero.
    contrib = np.zeros(len(o))
    # Work out each cell's contribution to chi-square.
    contrib[nz] = (o[nz] - e[nz]) ** 2 / e[nz]
    # Add them up to get chi-square.
    chi2 = float(contrib.sum())
    # Decide whether the test is valid: every expected count at least 1 and most at least 5.
    valid = bool(np.all(e >= 1) and np.mean(e >= 5) >= 0.8)
    # Use the given labels, or number the cells.
    labs = list(labels) if labels is not None else [str(i + 1) for i in range(len(o))]
    # Return chi-square, the degrees of freedom, the p-value, validity and the smallest expected count.
    return {"chi2": chi2, "df": df, "p_value": float(stats.chi2.sf(chi2, df)), "valid": valid, "min_expected": float(e.min()),
            # Add a note when the test is not valid.
            "note": None if valid else "expected counts too small: merge adjacent bins or use an exact test",
            # Add the table of cells with their observed counts, expected counts and contributions.
            "cells": [{"label": labs[i], "observed": int(o[i]), "expected": float(e[i]), "contribution": float(contrib[i])} for i in range(len(o))]}


# ------------------------------------------------------------------ 54 probability plot

# Set the most points drawn on a probability plot before it is thinned.
NPP_MAX_POINTS = 5000       # plotted points above this are downsampled (and flagged)


# Define a function that builds the data for a probability plot.
def normal_probability_plot(values, dist: str = "norm", min_n: int = 10, plotting_position: str = "filliben") -> dict:
    # Explain what is plotted and what is returned.
    """Sorted readings against the quantiles of `dist` at the Filliben plotting positions (scipy.stats.probplot), least-squares line (slope ~
    sigma, intercept ~ mu), r, r^2 and the Anderson-Darling statistic / p for the normal. n < min_n -> InsufficientData; s = 0 -> ValueError."""
    # Check and sort the values.
    x = np.sort(_x(values, min_n))
    # Check whether all values are equal.
    if np.ptp(x) == 0:
        # If so, return an empty plot.
        return {"n": len(x), "plotting_position": plotting_position, "points": [], "slope": None, "intercept": None, "r": None, "r_squared": None,
                # Add the reason code ZERO_VARIANCE.
                "ad_statistic": None, "ad_p": None, "confidence_band": None, "reason_code": "ZERO_VARIANCE", "downsampled": False}
    # Check whether the normal distribution was chosen.
    if dist == "norm":
        # If so, it needs no extra shape parameter.
        sp = ()
    # Otherwise, check whether another allowed distribution was chosen.
    elif dist in ("lognorm", "weibull_min", "gamma"):
        # Check whether the data are not all positive.
        if x.min() <= 0:
            # If so, stop with an error.
            raise BadArgument(f"{dist} needs positive readings")
        # Fit the shape parameter of the distribution.
        sp = (getattr(stats, dist).fit(x, floc=0)[0],)
    # Otherwise.
    else:
        # Stop with an error saying which distributions are allowed.
        raise BadArgument("dist must be norm, lognorm, weibull_min or gamma")
    # Check whether the Filliben positions are used.
    if plotting_position == "filliben":
        # If so, let scipy work out the plot points and the line.
        (q, v), (slope, intercept, r) = stats.probplot(x, sparams=sp, dist=dist)
    # Otherwise.
    else:
        # Work out the theoretical values at the chosen plotting positions.
        q = getattr(stats, dist).ppf(plotting_positions(len(x), plotting_position), *sp)
        # Use the sorted values as the other axis.
        v = x
        # Fit a straight line through the points.
        slope, intercept = np.polyfit(q, v, 1)
        # Work out the correlation of the points.
        r = float(np.corrcoef(q, v)[0, 1])
    # Run the Anderson-Darling test if there are enough values.
    ad = anderson_darling_test(x) if len(x) >= 8 else {"statistic": None, "p_value": None}
    # Build the list of plot points.
    pts = [{"q": float(a), "value": float(b)} for a, b in zip(q, v)]
    # Check whether there are too many points.
    down = len(pts) > NPP_MAX_POINTS
    # If so, keep an evenly spaced subset, which also keeps both ends.
    if down:                                                                          # payload cap: an evenly spaced subset that keeps both ends
        # Pick the positions to keep.
        keep = np.unique(np.linspace(0, len(pts) - 1, NPP_MAX_POINTS).round().astype(int))
        # Keep only those points.
        pts = [pts[i] for i in keep]
    # Return the number of values, the plotting position and the points.
    return {"n": len(x), "plotting_position": plotting_position, "points": pts,
            # Add the line's slope and intercept, the correlation and the Anderson-Darling statistic.
            "slope": float(slope), "intercept": float(intercept), "r": float(r), "r_squared": float(r * r), "ad_statistic": ad["statistic"],
            # Add the p-value, the empty fields and whether the points were thinned.
            "ad_p": ad["p_value"], "confidence_band": None, "reason_code": None, "downsampled": down}


# ------------------------------------------------------------------ 55 AIC / BIC

# List the distributions that may be compared, with their scipy names and number of parameters.
CANDIDATES = {                  # name -> (scipy name, free parameters, fit kwargs)
    # Add the normal, lognormal, Weibull and gamma distributions.
    "normal": ("norm", 2, {}), "lognormal": ("lognorm", 2, {"floc": 0}), "weibull": ("weibull_min", 2, {"floc": 0}), "gamma": ("gamma", 2, {"floc": 0}),
    # Add the logistic and the two extreme-value distributions.
    "logistic": ("logistic", 2, {}), "smallest_extreme_value": ("gumbel_l", 2, {}), "largest_extreme_value": ("gumbel_r", 2, {}),
    # Add the exponential distribution.
    "exponential": ("expon", 1, {"floc": 0}),
}
# List distributions that cannot be compared, with the reason for each.
INELIGIBLE = {"uniform": "support limits are estimated from the data: AIC regularity conditions fail",
              # Add the Weibull with three parameters and its reason.
              "weibull_3p": "threshold parameter estimated at the minimum: AIC regularity conditions fail"}


# Define a helper that works out the Anderson-Darling statistic for a distribution.
def _ad_stat(x_sorted: np.ndarray, cdf) -> float:
    # Count the values.
    n = len(x_sorted)
    # Work out the cumulative chances, kept slightly away from 0 and 1.
    f = np.clip(cdf(x_sorted), 1e-300, 1 - 1e-16)
    # Make the numbers 1 to n.
    i = np.arange(1, n + 1)
    # Return the statistic.
    return float(-n - np.sum((2 * i - 1) / n * (np.log(f) + np.log1p(-f[::-1]))))


# Set the time limit, in seconds, for all the fits and the bootstrap runs.
AIC_FIT_MAX_SECONDS = 30.0        # wall-clock budget of all candidate fits and bootstraps; a candidate that does not finish is dropped with a reason


# Define a function that compares candidate distributions with AIC and BIC.
def aic_and_bic(values, min_n: int = 50, n_boot: int = 100, seed: int = 12345, max_seconds: float = AIC_FIT_MAX_SECONDS) -> dict:
    # Explain the scores and how the best distribution is chosen.
    """Fit the candidates by maximum likelihood; AIC = 2k - 2 lnL, AICc = AIC + 2k(k + 1)/(n - k - 1), BIC = k ln n - 2 lnL. ad_p = parametric-
    bootstrap p-value (fixed seed, n_boot samples) of the Anderson-Darling statistic of the fitted law (analytic for the normal). A candidate is
    eligible when its fit succeeded, the support fits the data and ad_p >= 0.05; the selection is the minimum AICc among the eligible, with ties
    within 2 resolved to the normal, then the fewest parameters. n < min_n -> InsufficientData."""
    # Check the values.
    x = _x(values, min_n)
    # Count them.
    n = len(x)
    # Sort the values.
    xs = np.sort(x)
    # Create a random number generator with a fixed seed, so results can be repeated.
    rng = np.random.default_rng(seed)
    # Start an empty list of candidate results.
    cands = []
    # Import the time module.
    import time
    # Work out the time at which the work must stop.
    deadline = time.monotonic() + max_seconds
    # Loop over each candidate distribution.
    for name, (sc, k, kw) in CANDIDATES.items():
        # Start its result row with empty values.
        row = {"dist": name, "k": k, "loglik": None, "aic": None, "aicc": None, "bic": None, "ad_p": None, "eligible": False, "reason": None}
        # Check whether the time limit has passed.
        if time.monotonic() >= deadline:
            # If so, note that this fit was skipped.
            row["reason"] = f"fit skipped: the {max_seconds:g} s budget was used up"
            # Add the row to the list.
            cands.append(row)
            # Move on to the next candidate.
            continue
        # Look up the scipy distribution.
        d = getattr(stats, sc)
        # Check whether it needs positive data and the data are not positive.
        if sc in ("lognorm", "weibull_min", "gamma", "expon") and x.min() <= 0:
            # If so, note that it is not possible.
            row["reason"] = "non-positive data: positive-support distribution not possible"
            # Add the row to the list.
            cands.append(row)
            # Move on to the next candidate.
            continue
        # Try to fit the distribution.
        try:
            # Fit the distribution to the data.
            p = d.fit(x, **kw)
            # Work out the log-likelihood.
            ll = float(np.sum(d.logpdf(x, *p)))
            # Check whether it is not a finite number.
            if not math.isfinite(ll):
                # If so, raise an error.
                raise FloatingPointError("non-finite log-likelihood")
        # If anything went wrong, handle the error.
        except Exception as e:                                           # optimiser failure: dropped with a reason, never a silent NaN
            # Note that the fit failed, with the reason.
            row["reason"] = f"fit failed: {e}"
            # Add the row to the list.
            cands.append(row)
            # Move on to the next candidate.
            continue
        # Work out the AIC score.
        aic = 2 * k - 2 * ll
        # Save the log-likelihood, AIC, corrected AIC and BIC.
        row.update(loglik=ll, aic=aic, aicc=aic + 2 * k * (k + 1) / (n - k - 1), bic=k * math.log(n) - 2 * ll)
        # Work out the Anderson-Darling statistic of the fit.
        a_obs = _ad_stat(xs, lambda v: d.cdf(v, *p))
        # Check whether this is the normal distribution.
        if sc == "norm":
            # If so, use the analytic p-value.
            row["ad_p"] = anderson_darling_test(x)["p_value"]
        # Otherwise, work out the p-value with a bootstrap.
        else:
            # Start the count of bootstrap samples that fit as badly.
            ge = 0
            # Repeat for each bootstrap sample.
            for _ in range(n_boot):
                # Check whether the time limit has passed.
                if time.monotonic() >= deadline:
                    # If so, mark the count as unknown.
                    ge = None
                    # Stop the bootstrap.
                    break
                # Draw a sample from the fitted distribution and sort it.
                s = np.sort(d.rvs(*p, size=n, random_state=rng))
                # Try to refit.
                try:
                    # Fit the distribution to the sample.
                    p2 = d.fit(s, **kw)
                    # Count the sample if its statistic is at least as large as the real one.
                    ge += _ad_stat(s, lambda v: d.cdf(v, *p2)) >= a_obs
                # If the refit fails, handle the error.
                except Exception:
                    # Skip this sample.
                    continue
            # Work out the bootstrap p-value, or none if the time ran out.
            row["ad_p"] = None if ge is None else (ge + 1) / (n_boot + 1)
            # Check whether the time ran out.
            if ge is None:
                # If so, note that the goodness of fit was not finished.
                row["reason"] = "goodness of fit not finished: time budget used up"
        # Mark the candidate as eligible if its p-value is at least 0.05.
        row["eligible"] = bool(row["ad_p"] is not None and row["ad_p"] >= 0.05)
        # Clear the reason if eligible, otherwise keep a reason for the rejection.
        row["reason"] = None if row["eligible"] else (row["reason"] or "goodness of fit rejected (Anderson-Darling p < 0.05)")
        # Add the row to the list.
        cands.append(row)
    # Loop over the distributions that cannot be compared.
    for name, why in INELIGIBLE.items():
        # Add a row for each with empty scores.
        cands.append({"dist": name, "k": 2 if name == "uniform" else 3, "loglik": None, "aic": None, "aicc": None, "bic": None, "ad_p": None,
                      # Add the reason it cannot be compared.
                      "eligible": False, "reason": why})
    # Find the uniform distribution's row, if present.
    if name_uniform := next((c for c in cands if c["dist"] == "uniform"), None):
        # Work out its log-likelihood from the range of the data.
        ll = -n * math.log(float(xs[-1] - xs[0])) if xs[-1] > xs[0] else None
        # Check whether a value was worked out.
        if ll is not None:
            # If so, save the log-likelihood and the scores.
            name_uniform.update(loglik=ll, aic=4 - 2 * ll, aicc=4 - 2 * ll + 12 / (n - 3), bic=2 * math.log(n) - 2 * ll)
    # Collect the eligible candidates.
    el = [c for c in cands if c["eligible"]]
    # Start with no selection.
    selected = None
    # Check whether any are eligible.
    if el:
        # Find the best (smallest corrected AIC).
        best = min(el, key=lambda c: c["aicc"])
        # Collect those within 2 points of the best.
        close = [c for c in el if c["aicc"] - best["aicc"] < 2]
        # Prefer the normal if it is close, otherwise the one with the fewest parameters.
        pick = next((c for c in close if c["dist"] == "normal"), None) or min(close, key=lambda c: (c["k"], c["aicc"]))
        # Save the selected name.
        selected = pick["dist"]
    # Build the result with the candidates, the selection and the rule used.
    out = {"n": n, "candidates": cands, "selected": selected, "selection_rule": "min_aicc_among_eligible"}
    # Check whether nothing was selected.
    if selected is None:
        # If so, add a warning to look at the process, not at the statistics.
        out["warning"] = "no candidate distribution fits: investigate the process (mixed streams, shifts, a measurement problem), not the statistics"
    # Return the result.
    return out


# ------------------------------------------------------------------ 56-58 outliers

# Define a function that runs Grubbs' outlier test.
def grubbs_outlier_test(values, alpha: float = ALPHA, ids=None, sides: str = "two") -> dict:
    # Explain the formula, the notes and the errors.
    """G = max |x - xbar| / s; G_crit = (n - 1)/sqrt(n) sqrt(t^2 / (n - 2 + t^2)), t = t(1 - alpha/(2n); n - 2); p = min(1, 2n P(T_{n-2} >
    t_obs)). n < 3 -> InsufficientData; s = 0 -> valid False. Low-power note below n = 7; masking note when the second-largest deviation is also
    large (use ESD). A positive result never excludes a reading. alpha outside (0, 1) or sides not in two / upper / lower -> BadArgument;
    one-sided tests use alpha / n in place of alpha / (2n) and look at the high (upper) or low (lower) end only."""
    # Check whether alpha is not strictly between 0 and 1.
    if not (isinstance(alpha, (int, float)) and 0.0 < alpha < 1.0):
        # If so, stop with an error.
        raise BadArgument("alpha must be strictly between 0 and 1")
    # Check whether the sides option is not one of the allowed names.
    if sides not in ("two", "upper", "lower"):
        # If so, stop with an error.
        raise BadArgument("sides must be two, upper or lower")
    # Check the values (at least 3).
    x = _x(values, 3)
    # Count them.
    n = len(x)
    # Use the given ids, or the positions.
    ids = list(range(n)) if ids is None else list(ids)
    # Work out the standard deviation.
    s = float(x.std(ddof=1))
    # Check whether it is zero.
    if s == 0:
        # If so, return a result marked not valid.
        return {"n": n, "mean": float(x.mean()), "s": 0.0, "g": None, "g_critical": None, "p_value": None, "suspect": None, "is_outlier": False,
                # Add the note and the reason code.
                "valid": False, "note": "all readings identical", "sides": sides, "reason_code": "ZERO_VARIANCE"}
    # Work out each value's distance from the mean (on the chosen side).
    dev = np.abs(x - x.mean()) if sides == "two" else (x - x.mean()) if sides == "upper" else (x.mean() - x)
    # Find the position of the largest distance.
    i = int(np.argmax(dev))
    # Work out Grubbs' statistic G.
    g = float(dev[i] / s)
    # Work out the tail factor for one-sided or two-sided tests.
    tail = 2 * n if sides == "two" else n
    # Look up the t value for the critical value.
    t = stats.t.ppf(1 - alpha / tail, n - 2)
    # Work out the critical value of G.
    gc = float((n - 1) / math.sqrt(n) * math.sqrt(t ** 2 / (n - 2 + t ** 2)))
    # Work out the denominator of the p-value formula.
    denom = (n - 1) ** 2 - n * g ** 2
    # Work out the p-value.
    p = 0.0 if denom <= 0 else float(min(1.0, tail * stats.t.sf(math.sqrt(n * (n - 2) * g ** 2 / denom), n - 2)))
    # Start an empty list of notes.
    notes = []
    # Check whether there are fewer than 7 values.
    if n < 7:
        # If so, add a note about low power.
        notes.append("low power below n = 7")
    # Work out the second-largest distance in units of the standard deviation.
    second = np.sort(dev)[-2] / s if n > 2 else 0
    # Check whether a second large value could hide the first.
    if second > 0.9 * gc or second >= 0.9 * g:      # a second deviation as large as the largest masks the test
        # If so, add a note recommending the ESD procedure.
        notes.append("a second large deviation may mask this test: consider the generalised ESD procedure")
    # Return the number of values, the mean, G, the critical value and the p-value.
    return {"n": n, "mean": float(x.mean()), "s": s, "g": g, "g_critical": gc, "p_value": p,
            # Add the suspect value, whether it is an outlier, the notes and the sides.
            "suspect": {"id": ids[i], "value": float(x[i]), "index": i}, "is_outlier": bool(g > gc), "valid": True, "note": "; ".join(notes) or None, "sides": sides, "reason_code": None}


# Store the Dixon test's 95 % critical values for each ratio type.
DIXON_CRIT_95 = {
    # Add the values of the first ratio, for 3 to 10 readings.
    "r10": {3: .970, 4: .829, 5: .710, 6: .625, 7: .568, 8: .526, 9: .493, 10: .466},
    # Add the values of the second ratio, for 8 to 10 readings.
    "r11": {8: .554, 9: .512, 10: .477},
    # Add the values of the third ratio, for 11 to 13 readings.
    "r21": {11: .576, 12: .546, 13: .521},
    # Add the values of the fourth ratio, for 14 to 26 readings.
    "r22": {14: .546, 15: .525, 16: .507, 17: .490, 18: .475, 19: .462, 20: .450, 21: .440, 22: .430, 23: .421, 24: .413, 25: .406, 26: .399,
            # Finish the fourth ratio, up to 30 readings.
            27: .393, 28: .387, 29: .381, 30: .376}}


# Define a helper that works out one Dixon ratio.
def _dixon_ratio(s: np.ndarray, rt: str, high: bool) -> float | None:
    # Count the values.
    n = len(s)
    # Check whether the low end is being tested.
    if not high:
        # If so, flip the values so the low end becomes the high end.
        s = -s[::-1]
    # Look up which positions this ratio type uses.
    num_i, den_i = {"r10": (1, 0), "r11": (1, 1), "r21": (2, 1), "r22": (2, 2)}[rt]
    # Work out the denominator (the range used).
    den = s[-1] - s[den_i]
    # Return the ratio, or nothing if the denominator is zero.
    return None if den == 0 else float((s[-1] - s[-1 - num_i]) / den)


# Define a function that runs Dixon's Q test for outliers.
def dixon_s_q_test(values, alpha: float = 0.05, ratio_type: str | None = None) -> dict:
    # Explain the ratios, the critical values and the errors.
    """Dixon's ratio for the largest and the smallest reading; ratio by n (3-7 r10, 8-10 r11, 11-13 r21, 14-30 r22) unless ratio_type is given.
    Critical values: Rorabacher (1991), two-sided 95 % only (other alpha -> ValueError). n outside 3..30 -> ValueError. A zero range -> valid
    False; tied extremes give Q = 0 and a masking note. Returns the larger ratio and its side."""
    # Check and sort the values.
    x = np.sort(_x(values, 0))
    # Count them.
    n = len(x)
    # Check whether alpha is not 0.05.
    if alpha != 0.05:
        # If so, stop with an error.
        raise BadArgument("only alpha = 0.05 is tabulated")
    # Check whether the number of values is outside 3 to 30.
    if not 3 <= n <= 30:
        # If so, stop with an error.
        raise BadArgument("Dixon's test needs 3 to 30 readings")
    # Choose the ratio type by the number of values, unless one was given.
    rt = ratio_type or ("r10" if n <= 7 else "r11" if n <= 10 else "r21" if n <= 13 else "r22")
    # Check whether the ratio is not tabulated for this number of values.
    if n not in DIXON_CRIT_95.get(rt, {}):
        # If so, stop with an error.
        raise BadArgument(f"ratio {rt} is not tabulated for n = {n}")
    # Check whether all values are equal.
    if x[-1] == x[0]:
        # If so, return a result marked not valid.
        return {"n": n, "ratio_type": rt, "q_high": None, "q_low": None, "q": None, "q_critical": DIXON_CRIT_95[rt][n], "suspect_value": None,
                # Add the note that the range is zero.
                "side": None, "is_outlier": False, "valid": False, "note": "range is zero"}
    # Work out the ratio for the high end and for the low end.
    qh, ql = _dixon_ratio(x, rt, True), _dixon_ratio(x, rt, False)
    # Decide whether the high end has the larger ratio.
    high = (qh or 0) >= (ql or 0)
    # Take the larger ratio.
    q = qh if high else ql
    # Add a note if tied extremes make the ratio zero.
    note = "tied extreme values mask the ratio (Q = 0)" if q == 0 else None
    # Return the ratios and the critical value.
    return {"n": n, "ratio_type": rt, "q_high": qh, "q_low": ql, "q": q, "q_critical": DIXON_CRIT_95[rt][n],
            # Add the suspect value, its side and whether it is an outlier.
            "suspect_value": float(x[-1] if high else x[0]), "side": "high" if high else "low", "is_outlier": bool(q > DIXON_CRIT_95[rt][n]),
            # Add that the test is valid and the note.
            "valid": True, "note": note}


# Define a function that scores outliers with the modified z-score.
def modified_z_score(values, threshold: float = 3.5, ids=None, min_n: int = 10) -> dict:
    # Explain the formula, the fallback and the errors.
    """M_i = 0.6745 (x_i - median) / MAD; flagged when |M| > threshold. MAD = 0 falls back to (x - median) / (1.253314 MeanAD); both 0 -> no
    scores (scale_used None). threshold outside 3..5 -> ValueError; n < min_n -> InsufficientData."""
    # Check whether the threshold is outside 3 to 5.
    if not 3.0 <= threshold <= 5.0:
        # If so, stop with an error.
        raise BadArgument("threshold must be between 3.0 and 5.0")
    # Check the values (at least the minimum).
    x = _x(values, min_n)
    # Use the given ids, or the positions.
    ids = list(range(len(x))) if ids is None else list(ids)
    # Work out the median.
    med = float(np.median(x))
    # Work out the median absolute deviation (MAD).
    mad = float(np.median(np.abs(x - med)))
    # Check whether the MAD is above zero.
    if mad > 0:
        # If so, work out the modified z-scores with the MAD.
        m, scale = 0.6745 * (x - med) / mad, "mad"
    # Otherwise.
    else:
        # Work out the mean absolute deviation.
        mean_ad = float(np.mean(np.abs(x - med)))
        # Use it for the scores if it is above zero, otherwise give no scores.
        m, scale = ((x - med) / (1.253314 * mean_ad), "mean_ad") if mean_ad > 0 else (None, None)
    # Build the list of points with their scores and whether each is flagged.
    pts = [] if m is None else [{"id": i, "value": float(v), "m": float(s), "flagged": bool(abs(s) > threshold)} for i, v, s in zip(ids, x, m)]
    # Return the counts, the median, the MAD, the scale used, the points and the number flagged.
    return {"n": len(x), "median": med, "mad": mad, "scale_used": scale, "points": pts, "n_flagged": sum(p["flagged"] for p in pts),
            # Add the skewness and a reason code when all values are identical.
            "skewness": float(stats.skew(x)) if np.ptp(x) > 0 else 0.0, "reason_code": "ALL_IDENTICAL" if scale is None else None}


# ------------------------------------------------------------------ 59-61 autocorrelation

# Define a helper that works out the autocorrelations up to a number of lags.
def _acf(x: np.ndarray, kmax: int) -> np.ndarray:
    # Work out each value's distance from the mean.
    d = x - x.mean()
    # Work out the sum of the squared distances.
    den = float(np.sum(d ** 2))
    # Return the correlation for each lag from 1 to the maximum.
    return np.array([float(np.sum(d[:len(d) - k] * d[k:]) / den) for k in range(1, kmax + 1)])


# Define a function that works out the autocorrelation function of the readings.
def autocorrelation_function(values, max_lag: int = 20, times=None, min_n: int = 30) -> dict:
    # Explain the formula, the verdict and the checks.
    """r_k = sum (x_t - xbar)(x_{t+k} - xbar) / sum (x_t - xbar)^2 for k = 1..K, K = min(max_lag, n // 4); bound +-1.96/sqrt(n). Verdict on lag 1:
    'strong' |r1| > 0.5, 'weak' above the bound, else 'independent'. sampling_regular False when the CV of the time gaps (`times`, datetimes or
    numbers) exceeds 0.5; trend_detected from a significant Mann-Kendall test. n < min_n -> InsufficientData; zero variance -> ValueError."""
    # Check the values (at least the minimum).
    x = _x(values, min_n)
    # Count them.
    n = len(x)
    # Check whether all values are equal.
    if np.ptp(x) == 0:
        # If so, return a result with no correlations.
        return {"n": n, "mean": float(x[0]), "lags": [], "bound_95": 1.96 / math.sqrt(n), "r1": None, "verdict": None, "sampling_regular": True,
                # Add the trend flag, the reason and the validity.
                "trend_detected": False, "ljung_box": None, "valid": False, "reason_code": "ZERO_VARIANCE",
                # Add the note that autocorrelation is undefined.
                "note": "all readings identical: autocorrelation is undefined"}
    # Check whether the maximum lag is below 1.
    if max_lag < 1:
        # If so, stop with an error.
        raise BadArgument("max_lag must be at least 1")
    # Work out how many lags to use.
    K = max(1, min(max_lag, n // 4))
    # Work out the autocorrelations.
    r = _acf(x, K)
    # Work out the 95 % bound for noise.
    bound = 1.96 / math.sqrt(n)
    # Assume the sampling is regular.
    reg = True
    # Check whether times were given.
    if times is not None:
        # If so, turn the times into numbers.
        t = np.asarray([float(v) if isinstance(v, (int, float, np.integer, np.floating)) else np.datetime64(v, "s").astype("int64") for v in times],
                       # Finish that conversion as decimal numbers.
                       dtype="float64")
        # Work out the gaps between the times.
        gaps = np.diff(t)
        # Sampling is regular when the gaps vary by no more than half of their average.
        reg = bool(len(gaps) == 0 or gaps.mean() == 0 or gaps.std() / gaps.mean() <= 0.5)
    # Run the Mann-Kendall trend test.
    mk = mann_kendall_trend_test(x, min_n=3)
    # Read the lag-1 correlation.
    r1 = float(r[0])
    # Return the number of values, the mean and the list of lags with their significance.
    return {"n": n, "mean": float(x.mean()), "lags": [{"k": i + 1, "r": float(v), "significant": bool(abs(v) > bound)} for i, v in enumerate(r)],
            # Add the bound, the lag-1 value and the verdict: strong, weak or independent.
            "bound_95": bound, "r1": r1, "verdict": "strong" if abs(r1) > 0.5 else "weak" if abs(r1) > bound else "independent",
            # Add the regular-sampling flag, the trend flag and the Ljung-Box test.
            "sampling_regular": reg, "trend_detected": bool(mk["p_value"] < 0.05), "ljung_box": ljung_box_test(x, min(10, n // 5), min_n=min_n) if n >= min_n else None,
            # Add that the result is valid and no reason code.
            "valid": True, "reason_code": None}


# Define a function that runs the Ljung-Box test for autocorrelation.
def ljung_box_test(values, h: int | None = None, fitted_params: int = 0, min_n: int = 30, alpha: float = ALPHA) -> dict:
    # Explain the formula and the errors.
    """Q = n (n + 2) sum_{k<=h} r_k^2 / (n - k), df = h - fitted_params, p = chi2.sf(Q, df); default h = min(10, n // 5). h < 1 or df <= 0 ->
    ValueError; n < min_n -> InsufficientData."""
    # Check the values (at least the minimum).
    x = _x(values, min_n)
    # Count them.
    n = len(x)
    # Use the given number of lags, or the default.
    h = min(10, n // 5) if h is None else h
    # Check whether the number of lags is below 1 or not below n.
    if h < 1 or h >= n:
        # If so, stop with an error.
        raise BadArgument("lags must be at least 1 and below n")
    # Work out the degrees of freedom.
    df = h - fitted_params
    # Check whether they are not above zero.
    if df <= 0:
        # If so, stop with an error.
        raise BadArgument("degrees of freedom must be positive: lags must exceed fitted_params")
    # Check whether all values are equal.
    if np.ptp(x) == 0:
        # If so, stop with an error.
        raise BadArgument("zero variance")
    # Work out the autocorrelations.
    r = _acf(x, h)
    # Work out the Q statistic.
    q = float(n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, h + 1))))
    # Work out the p-value.
    p = float(stats.chi2.sf(q, df))
    # Check whether there is a significant trend.
    trend = bool(n >= 8 and mann_kendall_trend_test(x, min_n=3)["p_value"] < 0.05)
    # Return the numbers, the p-value and whether independence is rejected.
    return {"n": n, "h": h, "df": df, "q": q, "p_value": p, "reject": bool(p < alpha), "r": r.tolist(), "r1": float(r[0]), "trend_detected": trend,
            # Add a note when a trend causes the rejection.
            "note": "a trend or a level shift makes the test reject: remove it before judging independence" if trend and p < alpha else None}


# Define a function that works out the Durbin-Watson statistic for residuals.
def durbin_watson(residuals, regressors: int = 1, times=None, lagged_dependent: bool = False) -> dict:
    # Explain the formula, the verdicts and the special cases.
    """d = sum (e_t - e_{t-1})^2 / sum e_t^2 (0..4), r1 ~ 1 - d/2. The Durbin-Watson bounds d_L / d_U are not tabulated here (None) so the verdict
    is 'inconclusive' unless d is exactly 2; n < 15 shows the statistic only. sum e^2 = 0 -> valid False (perfect fit). `times` with a gap CV above
    0.5 -> sampling_regular False. lagged_dependent (residuals of a model with a lagged y, e.g. AR residuals) -> statistic and a note, never a verdict
    (d is biased toward 2: use Durbin's h or the Breusch-Godfrey test)."""
    # Check the residuals (at least 2).
    e = _x(residuals, 2)
    # Work out the sum of the squared residuals.
    den = float(np.sum(e ** 2))
    # Assume the sampling is regular.
    reg = True
    # Check whether times were given.
    if times is not None:
        # If so, turn the times into numbers.
        t = np.asarray([float(v) if isinstance(v, (int, float, np.integer, np.floating)) else np.datetime64(v, "s").astype("int64") for v in times], dtype="float64")
        # Check whether there is not one time per residual.
        if len(t) != len(e):
            # If so, stop with an error.
            raise BadArgument("times must have one entry per residual")
        # Work out the gaps between the times.
        gaps = np.diff(t)
        # Sampling is regular when the gaps vary by no more than half of their average.
        reg = bool(len(gaps) == 0 or gaps.mean() == 0 or gaps.std() / gaps.mean() <= 0.5)
    # Check whether all residuals are zero.
    if den == 0:
        # If so, return a result marked not valid, because the fit is perfect.
        return {"d": None, "r1_approx": None, "d_lower": None, "d_upper": None, "verdict": None, "n": len(e), "valid": False, "reason_code": "PERFECT_FIT",
                # Add the regular-sampling flag and a note.
                "sampling_regular": reg, "note": "residuals are all zero: perfect fit, the statistic is undefined"}
    # Work out the statistic d.
    d = float(np.sum(np.diff(e) ** 2) / den)
    # Start the list of notes with a reminder that the bounds are not tabulated.
    notes = ["Durbin-Watson bounds are not tabulated: compare d with the published d_L / d_U for n and the regressors"]
    # Set the verdict: "none" only if there are enough values and d is exactly 2, otherwise "inconclusive".
    verdict = "none" if len(e) >= 15 and d == 2.0 else "inconclusive"
    # Check whether there are fewer than 15 values.
    if len(e) < 15:
        # If so, give no verdict.
        verdict = None
        # Add a note that only the statistic is shown.
        notes.append("n < 15: statistic only, no verdict")
    # Check whether the model has a lagged dependent variable.
    if lagged_dependent:
        # If so, give no verdict.
        verdict = None
        # Add a note about which tests to use instead.
        notes.append("not valid with a lagged dependent variable: no verdict (use Durbin's h or the Breusch-Godfrey test)")
    # Check whether the sampling is not regular.
    if not reg:
        # Add a note that the statistic assumes equal spacing.
        notes.append("irregular spacing: the statistic assumes equally spaced observations")
    # Return d, the approximate correlation and the verdict.
    return {"d": d, "r1_approx": 1 - d / 2, "d_lower": None, "d_upper": None, "verdict": verdict, "n": len(e), "valid": True, "reason_code": None,
            # Add the regular-sampling flag and the notes joined into one text.
            "sampling_regular": reg, "note": "; ".join(notes)}


# ------------------------------------------------------------------ 62 runs, 63 Mann-Kendall

# Define a helper that builds the exact runs-test probability function.
def _runs_exact_cdf(n1: int, n2: int):
    # Import the combinations function.
    from math import comb
    # Work out the total number of arrangements.
    total = comb(n1 + n2, n1)

    # Define a helper that gives the chance of exactly r runs.
    def pmf(r):
        # Check whether r is below 2.
        if r < 2:
            # If so, the chance is zero.
            return 0.0
        # Check whether r is even.
        if r % 2 == 0:
            # If so, work out the half-count of runs.
            k = r // 2
            # Return the chance for an even number of runs.
            return 2 * comb(n1 - 1, k - 1) * comb(n2 - 1, k - 1) / total
        # Otherwise, work out the half-count of runs.
        k = (r - 1) // 2
        # Work out the first possible arrangement count.
        a = comb(n1 - 1, k - 1) * comb(n2 - 1, k) if k >= 1 else 0
        # Work out the second possible arrangement count.
        b = comb(n1 - 1, k) * comb(n2 - 1, k - 1) if k >= 1 else 0
        # Return the chance for an odd number of runs.
        return (a + b) / total
    # Return the chance function.
    return pmf


# Define a function that runs the runs test about the median.
def runs_test(values, min_n: int = 10) -> dict:
    # Explain the formula and the errors.
    """Wald-Wolfowitz runs about the median (readings on the median dropped). E[R] = 2 n1 n2/(n1 + n2) + 1, Var as in the prompt, z, normal two-sided
    p; exact p (twice the smaller tail, capped at 1) when both n1, n2 <= 20. direction 'too_few' (z < 0) / 'too_many' (z > 0). n1 + n2 < min_n
    -> InsufficientData; n1 = 0 or n2 = 0 -> valid False."""
    # Check the values.
    x = _x(values, 1)
    # Work out the median.
    med = float(np.median(x))
    # Mark each value as above (+1), below (-1) or on (0) the median.
    s = np.sign(x - med)
    # Count the values exactly on the median.
    on = int(np.sum(s == 0))
    # Drop those values.
    s = s[s != 0]
    # Count the values above and below.
    n1, n2 = int(np.sum(s > 0)), int(np.sum(s < 0))
    # Start the result with the counts.
    base = {"n": len(x), "n_above": n1, "n_below": n2, "n_on_median": on}
    # Prepare a result with empty values, marked not valid.
    undefined = {**base, "runs": None, "expected_runs": None, "variance": None, "z": None, "p_value": None, "p_method": None, "direction": None,
                 # Finish that result.
                 "reject": False, "valid": False}
    # Check whether every value is on the median.
    if n1 + n2 == 0 and len(x) >= min_n:                       # every reading on the median: undefined, not a 422
        # If so, return that result with the reason ALL_ON_MEDIAN.
        return {**undefined, "reason_code": "ALL_ON_MEDIAN"}
    # Check whether there are too few values.
    if n1 + n2 < min_n:
        # If so, stop with an error.
        raise InsufficientData(n1 + n2, min_n)
    # Check whether all values are on one side.
    if n1 == 0 or n2 == 0:
        # If so, return the empty result with the reason ONE_SIDED.
        return {**undefined, "reason_code": "ONE_SIDED"}
    # Count the runs.
    runs = int(1 + np.sum(s[1:] != s[:-1]))
    # Count the values used.
    N = n1 + n2
    # Work out the expected number of runs.
    er = 2 * n1 * n2 / N + 1
    # Work out the variance of the number of runs.
    var = 2 * n1 * n2 * (2 * n1 * n2 - N) / (N ** 2 * (N - 1))
    # Work out the z value.
    z = (runs - er) / math.sqrt(var) if var > 0 else 0.0
    # Work out the normal p-value.
    p_norm = float(2 * stats.norm.sf(abs(z)))
    # Check whether both groups are small enough for an exact test.
    if n1 <= 20 and n2 <= 20:
        # If so, build the exact chance function.
        pmf = _runs_exact_cdf(n1, n2)
        # Work out the lower tail chance.
        lo = sum(pmf(r) for r in range(2, runs + 1))
        # Work out the upper tail chance.
        hi = sum(pmf(r) for r in range(runs, N + 1))
        # Work out the exact two-sided p-value.
        p, method = min(1.0, 2 * min(lo, hi)), "exact"
        # Work out the one-sided p-value.
        p_one = lo if runs < er else hi
    # Otherwise.
    else:
        # Use the normal p-value.
        p, method, p_one = p_norm, "normal", None
    # Return the counts, the expected runs, the variance, the z value and the p-values.
    return {**base, "runs": runs, "expected_runs": er, "variance": var, "z": z, "p_value": float(p), "p_normal": p_norm, "p_one_sided": p_one,
            # Add the method, the direction (too many or too few runs), whether to reject and whether valid.
            "p_method": method, "direction": "too_many" if z > 0 else "too_few" if z < 0 else "as_expected", "reject": bool(p < 0.05), "valid": True, "reason_code": None}


# Define a helper that works out the exact p-value of Kendall's S for small samples.
def _mk_s_exact_p(s: int, n: int) -> float:
    # Explain what it does.
    """Exact two-sided p of Kendall's S for n < 10 without ties: the distribution of the inversion count by dynamic programming."""
    # Start the count of arrangements with zero inversions.
    counts = {0: 1}
    # Loop over each new item added.
    for i in range(2, n + 1):
        # Start a new table of counts.
        new: dict[int, int] = {}
        # Loop over the existing counts.
        for k, c in counts.items():
            # Loop over the positions the new item can take.
            for j in range(i):
                # Add the count to the matching inversion total.
                new[k + j] = new.get(k + j, 0) + c
        # Replace the table with the new one.
        counts = new
    # Work out the total number of orderings.
    total = math.factorial(n)
    # Work out the number of pairs.
    pairs = n * (n - 1) // 2
    # S = pairs - 2 * inversions
    # Add up the counts of the outcomes at least as extreme as the observed S.
    tail = sum(c for inv, c in counts.items() if abs(pairs - 2 * inv) >= abs(s))
    # Return the two-sided p-value.
    return min(1.0, tail / total)


# Set the number of readings above which a faster method is used.
MK_EXACT_MAX_N = 5000          # above this the O(n^2) pair matrix is replaced by the O(n log n) S and a sampled Sen slope
# Set the number of pairs sampled for the slope in that case.
MK_SEN_SAMPLE_PAIRS = 200_000
# Set the largest number of lags used for the autocorrelation correction.
MK_ACF_MAX_LAGS = 1000


# Define a helper that works out Kendall's S fast for large samples.
def _mk_s_large(x: np.ndarray) -> int:
    # Explain the method.
    """Kendall S of x against time order in O(n log n) (scipy's tau-b: S = tau_b sqrt((n0 - n1)(n0 - n2)), n2 = 0 as time has no ties)."""
    # Count the values.
    n = len(x)
    # Work out the number of pairs.
    n0 = n * (n - 1) / 2
    # Count how many times each value occurs.
    _, tc = np.unique(x, return_counts=True)
    # Work out the number of tied pairs.
    n1 = float(np.sum(tc * (tc - 1) / 2))
    # Work out Kendall's tau with scipy.
    tau = float(stats.kendalltau(np.arange(n), x, variant="b").statistic)
    # Return S worked out from tau, or 0 if every pair is tied.
    return int(round(tau * math.sqrt((n0 - n1) * n0))) if n0 > n1 else 0


# Define a function that runs the Mann-Kendall trend test.
def mann_kendall_trend_test(values, days_per_reading: float | None = None, min_n: int = 8, times=None, seasonal: bool = False) -> dict:
    # Explain the formulas, the corrections and the cases.
    """S = sum_{i<j} sign(x_j - x_i); Var(S) = [n(n-1)(2n+5) - sum t(t-1)(2t+5)]/18; Z = (S -/+ 1)/sqrt(Var), two-sided p; exact p for n < 10
    without ties. tau = S / (n(n-1)/2); Sen's slope = median of (x_j - x_i)/(j - i). When the lag-1 autocorrelation of the detrended ranks is
    significantly positive (n >= 10), Var is multiplied by the Hamed-Rao factor n/n* (autocorrelation_corrected). n < min_n -> InsufficientData;
    all equal -> S = 0, Var = 0, Z = 0, p = 1. seasonal=True -> BadArgument (the seasonal Mann-Kendall test is out of scope: the non-seasonal test is
    never used silently). `times` with a gap CV above 0.5 -> sampling_regular False. Above MK_EXACT_MAX_N readings S comes from an O(n log n)
    algorithm and Sen's slope from a fixed-seed sample of MK_SEN_SAMPLE_PAIRS pairs (sen_approximate True): 200 000 readings take a second or two."""
    # Check whether seasonal data was asked for.
    if seasonal:
        # If so, stop with an error, because it is out of scope.
        raise BadArgument("seasonal data are out of scope for this test: use a seasonal Mann-Kendall test or remove the season first")
    # Check the values.
    x = _x(values, min_n)
    # Count them.
    n = len(x)
    # Assume the sampling is regular.
    reg = True
    # Check whether times were given.
    if times is not None:
        # If so, turn the times into numbers.
        t = np.asarray([float(v) if isinstance(v, (int, float, np.integer, np.floating)) else np.datetime64(v, "s").astype("int64") for v in times], dtype="float64")
        # Check whether there is not one time per reading.
        if len(t) != n:
            # If so, stop with an error.
            raise BadArgument("times must have one entry per reading")
        # Work out the gaps between the times.
        gaps = np.diff(t)
        # Sampling is regular when the gaps vary by no more than half of their average.
        reg = bool(len(gaps) == 0 or gaps.mean() == 0 or gaps.std() / gaps.mean() <= 0.5)
    # Decide whether the large-sample method is needed.
    big = n > MK_EXACT_MAX_N
    # Make the numbers 0 to n-1.
    idx = np.arange(n)
    # Count how many times each value occurs.
    _, tcounts = np.unique(x, return_counts=True)
    # Keep the counts of tied values.
    ties = tcounts[tcounts > 1]
    # Work out the variance of S, with the tie correction.
    var = (n * (n - 1) * (2 * n + 5) - float(np.sum(ties * (ties - 1) * (2 * ties + 5)))) / 18.0
    # Check whether the sample is not large.
    if not big:
        # If so, work out the difference between every pair.
        diff = x[None, :] - x[:, None]
        # Pick the upper half of the pairs.
        iu = np.triu_indices(n, 1)
        # Work out S as the sum of the signs of the differences.
        s = int(np.sum(np.sign(diff[iu])))
        # Work out Sen's slope as the median slope between pairs.
        sen = float(np.median(diff[iu] / (idx[None, :] - idx[:, None])[iu]))
    # Otherwise.
    else:
        # Work out S with the fast method.
        s = _mk_s_large(x)
        # Create a random generator with a fixed seed.
        rng = np.random.default_rng(0)
        # Draw random first points for the pairs.
        a = rng.integers(0, n, MK_SEN_SAMPLE_PAIRS)
        # Draw random second points for the pairs.
        b = rng.integers(0, n, MK_SEN_SAMPLE_PAIRS)
        # Keep pairs of different points.
        keep = a != b
        # Order each pair so the first point comes earlier.
        a, b = np.minimum(a[keep], b[keep]), np.maximum(a[keep], b[keep])
        # Work out Sen's slope from the sampled pairs.
        sen = float(np.median((x[b] - x[a]) / (b - a)))
    # Start with no autocorrelation correction.
    corrected = False
    # Check whether the variance is above zero.
    if var > 0:
        # If so, remove the slope from the values.
        det = x - sen * idx
        # Work out the lag-1 autocorrelation of the ranks.
        r1 = float(_acf(stats.rankdata(det), 1)[0]) if np.ptp(det) > 0 else 0.0
        # Check whether it is significantly positive with enough values.
        if r1 > 1.96 / math.sqrt(n) and n >= 10:           # only positive autocorrelation inflates significance
            # If so, work out how many lags to use.
            kmax = min(n - 1, MK_ACF_MAX_LAGS)
            # Work out the autocorrelations of the ranks.
            rk = _acf(stats.rankdata(det), kmax)
            # Mark the significant ones.
            sig = np.abs(rk) > 1.96 / math.sqrt(n)
            # Make the lag numbers.
            ks = np.arange(1, kmax + 1)
            # Work out the correction factor.
            fac = 1 + 2 / (n * (n - 1) * (n - 2)) * float(np.sum((n - ks) * (n - ks - 1) * (n - ks - 2) * rk * sig))
            # Check whether the factor is above 1.
            if fac > 1:
                # If so, multiply the variance by it.
                var *= fac
                # Note that a correction was applied.
                corrected = True
    # Check whether the variance is zero or S is zero.
    if var <= 0 or s == 0:
        # If so, the z value is zero.
        z = 0.0
    # Otherwise.
    else:
        # Work out the z value with a continuity correction.
        z = (s - 1) / math.sqrt(var) if s > 0 else (s + 1) / math.sqrt(var)
    # Decide whether the exact test applies (fewer than 10 values and no ties).
    exact = n < 10 and len(ties) == 0
    # Work out the p-value, exact or from the normal curve.
    p = _mk_s_exact_p(s, n) if exact else float(2 * stats.norm.sf(abs(z)))
    # Check whether the variance is zero.
    if var <= 0:
        # If so, the p-value is 1.
        p = 1.0
    # Return the counts, S, its variance, the z value, the p-value and tau.
    return {"n": n, "s": s, "var_s": var, "z": z, "p_value": p, "tau": s / (n * (n - 1) / 2), "sen_slope_per_reading": sen,
            # Add Sen's slope per reading and per day.
            "sen_slope_per_day": None if days_per_reading is None or days_per_reading <= 0 else sen / days_per_reading,
            # Add the direction (none, rising or falling) and whether ties were corrected.
            "direction": "none" if p >= 0.05 else "rising" if s > 0 else "falling", "tie_corrected": len(ties) > 0,
            # Add whether autocorrelation was corrected, the method, the regular-sampling flag and whether Sen's slope is approximate.
            "autocorrelation_corrected": corrected, "p_method": "exact" if exact else "normal", "sampling_regular": reg, "sen_approximate": big,
            # Add a note about irregular sampling.
            "note": None if reg else "irregular sampling intervals: the test assumes equally spaced readings"}


# List every public name in this file as available for import.
__all__ = [n for n in dir() if not n.startswith("_")]
# Keep a reference to the capability module so it counts as used.
_ = cap
