# Describe this file: statistical tests, correlation, regression, power and Pareto maths, with no database use.
"""Statistical inference: tests, correlation, regression, power, variance components, Pareto (float64, no I/O). Tests whose statistic is undefined
(zero spread) return p_value None with a note, never a made-up number."""
# Let type hints be stored as plain text so newer type-hint styles work everywhere.
from __future__ import annotations

# Import itertools to build combinations and permutations.
import itertools
# Import math for square roots, logarithms and checking numbers.
import math

# Import numpy for fast number-array work.
import numpy as np
# Import scipy's stats tools for the tests.
from scipy import stats

# Import time to stop long calculations after a time limit.
import time

# Import the error types this file raises for bad input or missing data.
from app.errors import BadArgument, InsufficientData, PreconditionFailed

# Set the usual significance level of 5 %.
ALPHA = 0.05
# List the allowed test directions.
ALTERNATIVES = ("two-sided", "greater", "less")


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


# Define a helper that checks the test direction.
def _alt(alternative: str) -> str:
    # Check whether the direction is not one of the allowed ones.
    if alternative not in ALTERNATIVES:
        # If so, stop with an error.
        raise BadArgument(f"alternative must be one of {ALTERNATIVES} (got {alternative!r})")
    # Return the direction.
    return alternative


# Define a helper that works out a p-value from a t value.
def _p_from_t(t: float, df: float, alternative: str) -> float:
    # Check whether the test is two-sided.
    if alternative == "two-sided":
        # If so, return twice the tail chance.
        return float(2 * stats.t.sf(abs(t), df))
    # Otherwise, return the upper tail chance for "greater" or the lower tail chance for "less".
    return float(stats.t.sf(t, df) if alternative == "greater" else stats.t.cdf(t, df))


# Define a helper that works out a confidence interval from a t distribution.
def _t_ci(est: float, se: float, df: float, alpha: float, alternative: str):
    # Check whether the test is two-sided.
    if alternative == "two-sided":
        # If so, work out the half-width of the interval.
        h = stats.t.ppf(1 - alpha / 2, df) * se
        # Return the lower and upper ends.
        return est - h, est + h
    # Otherwise, work out the half-width of a one-sided interval.
    h = stats.t.ppf(1 - alpha, df) * se
    # Return only the end that applies to the chosen direction.
    return (est - h, None) if alternative == "greater" else (None, est + h)


# Define a helper that checks the significance level.
def _alpha(a: float) -> float:
    # Check whether it is not between 0 and 1.
    if not 0 < a < 1:
        # If so, stop with an error.
        raise BadArgument("alpha must be in (0, 1)")
    # Return the level.
    return a


# ------------------------------------------------------------------ 64 one-sample t

# Define a function that runs a one-sample t-test (compare the mean with a target).
def one_sample_t_test(values, mu0: float, alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    # Explain the formula and the special case of zero spread.
    """t = (xbar - mu0) / (s / sqrt(n)), df n - 1, CI of the mean, effect size d = (xbar - mu0) / s. n = 1 -> InsufficientData. s = 0: no p; note says
    'no difference' when xbar = mu0, else 'all readings identical and different from target'."""
    # Check whether the target is not a finite number.
    if isinstance(mu0, bool) or not isinstance(mu0, (int, float)) or not math.isfinite(mu0):
        # If so, stop with an error.
        raise BadArgument("mu0 must be a finite number")
    # Check the values (at least 2).
    x = _x(values, 2)
    # Check the direction and the significance level.
    _alt(alternative), _alpha(alpha)
    # Work out the number of values, the mean and the standard deviation.
    n, mean, s = len(x), float(x.mean()), float(x.std(ddof=1))
    # Start the result with those numbers.
    base = {"n": n, "df": n - 1, "mean": mean, "s": s, "mu0": mu0}
    # Check whether the spread is zero.
    if s == 0:
        # Work out whether the mean equals the target.
        same = mean == mu0
        # Return a result with no p-value unless the mean equals the target.
        return {**base, "t": 0.0 if same else None, "p_value": 1.0 if same else None, "ci_lower": mean, "ci_upper": mean, "effect_size_d": None,
                # Add whether to reject and a note.
                "reject": False if same else None, "note": "no difference" if same else "all readings identical and different from target"}
    # Work out the standard error of the mean.
    se = s / math.sqrt(n)
    # Work out the t value.
    t = (mean - mu0) / se
    # Work out the confidence interval.
    lo, hi = _t_ci(mean, se, n - 1, alpha, alternative)
    # Work out the p-value.
    p = _p_from_t(t, n - 1, alternative)
    # Return the t value, the p-value, the interval, the effect size and whether to reject.
    return {**base, "t": float(t), "p_value": p, "ci_lower": lo, "ci_upper": hi, "effect_size_d": float((mean - mu0) / s), "reject": bool(p < alpha), "note": None}


# ------------------------------------------------------------------ 65 / 66 two-sample t

# Define a helper that runs Levene's test for equal variances of two groups.
def _levene_p(a, b) -> float | None:
    # Try to run the test.
    try:
        # Return its p-value.
        return float(stats.levene(a, b, center="median").pvalue)
    # If it fails for any reason, handle the error.
    except Exception:
        # Return nothing.
        return None


# Define a function that runs a two-sample t-test.
def two_sample_t_test(a, b, equal_var: bool = False, alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    # Explain that Welch's version is the default and the pooled version is only used on request.
    """The pooled test is only run on request (equal_var True); when the pooled result is flagged unreliable (unequal variances with unequal sizes) Welch's
    result is attached (`welch`, `welch_promoted` True) and is the one to read. The default is Welch."""
    # Run the core test.
    res = _two_sample_core(a, b, equal_var, alternative, alpha)
    # Check whether a pooled result was asked for but flagged unreliable.
    promoted = bool(equal_var and "POOLED_UNRELIABLE_UNEQUAL_VARIANCES_OR_SIZES" in res["warnings"])
    # Save that flag.
    res["welch_promoted"] = promoted
    # Start with no Welch result attached.
    res["welch"] = None
    # Check whether Welch's result should replace the pooled one.
    if promoted:
        # If so, run Welch's test as well.
        w = _two_sample_core(a, b, False, alternative, alpha)
        # Attach the main numbers of Welch's result.
        res["welch"] = {k: w[k] for k in ("t", "df", "p_value", "ci_lower", "ci_upper", "reject")}
    # Return the result.
    return res


# Define the core of the two-sample t-test.
def _two_sample_core(a, b, equal_var: bool = False, alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    # Explain the pooled and Welch versions.
    """Pooled (equal_var) or Welch two-sample t-test; diff = mean_a - mean_b. Welch df is not rounded. Either group n < 2 -> InsufficientData.
    Both spreads 0: no p (raw difference reported)."""
    # Check the two groups (at least 2 values each).
    x, y = _x(a, 2), _x(b, 2)
    # Check the direction and the significance level.
    _alt(alternative), _alpha(alpha)
    # Count the values in each group.
    n1, n2 = len(x), len(y)
    # Work out the mean and variance of each group.
    m1, m2, v1, v2 = float(x.mean()), float(y.mean()), float(x.var(ddof=1)), float(y.var(ddof=1))
    # Work out the difference of the means.
    diff = m1 - m2
    # Start the result with the method, the counts, the means and the standard deviations.
    out = {"method": "pooled" if equal_var else "welch", "n1": n1, "n2": n2, "mean1": m1, "mean2": m2, "s1": math.sqrt(v1), "s2": math.sqrt(v2),
           # Add the pooled sigma, the difference, Levene's p-value and an empty list of warnings.
           "s_pooled": None, "diff": diff, "levene_p": _levene_p(x, y), "warnings": []}
    # Check whether the pooled version is used.
    if equal_var:
        # If so, work out the degrees of freedom.
        df = n1 + n2 - 2
        # Work out the pooled variance.
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
        # Save the pooled standard deviation.
        out["s_pooled"] = math.sqrt(sp2)
        # Work out the standard error of the difference.
        se = math.sqrt(sp2 * (1 / n1 + 1 / n2))
        # Check whether the group sizes or variances are very different.
        if max(n1, n2) / min(n1, n2) > 1.5 or (out["levene_p"] is not None and out["levene_p"] < alpha):
            # If so, add a warning that the pooled test may be unreliable.
            out["warnings"].append("POOLED_UNRELIABLE_UNEQUAL_VARIANCES_OR_SIZES")
    # Otherwise (Welch's version).
    else:
        # Work out the variance of each mean.
        a_, b_ = v1 / n1, v2 / n2
        # Work out the standard error of the difference.
        se = math.sqrt(a_ + b_)
        # Work out Welch's degrees of freedom.
        df = (a_ + b_) ** 2 / (a_ ** 2 / (n1 - 1) + b_ ** 2 / (n2 - 1)) if se > 0 else float(n1 + n2 - 2)
        # Check whether either group has no spread.
        if v1 == 0 or v2 == 0:
            # If so, adjust the degrees of freedom.
            df = float(n2 - 1 if v1 == 0 else n1 - 1) if (v1 == 0) != (v2 == 0) else df
    # Check whether the standard error is zero.
    if se == 0:
        # If so, work out whether the means are equal.
        same = diff == 0
        # Return a result with no p-value unless the means are equal.
        return {**out, "t": 0.0 if same else None, "df": float(df), "p_value": 1.0 if same else None, "ci_lower": diff, "ci_upper": diff,
                # Add whether to reject and a warning about zero variance.
                "reject": False if same else None, "warnings": out["warnings"] + ["ZERO_VARIANCE_BOTH_GROUPS"]}
    # Work out the t value.
    t = diff / se
    # Work out the confidence interval.
    lo, hi = _t_ci(diff, se, df, alpha, alternative)
    # Work out the p-value.
    p = _p_from_t(t, df, alternative)
    # Return the t value, the degrees of freedom, the p-value, the interval and whether to reject.
    return {**out, "t": float(t), "df": float(df), "p_value": p, "ci_lower": lo, "ci_upper": hi, "reject": bool(p < alpha)}


# Define a shortcut that always runs the pooled test.
def two_sample_t_test_pooled(a, b, alternative="two-sided", alpha=ALPHA) -> dict:
    # Run the two-sample test with pooled variances.
    return two_sample_t_test(a, b, True, alternative, alpha)


# Define a shortcut that always runs Welch's test.
def welch_t_test(a, b, alternative="two-sided", alpha=ALPHA) -> dict:
    # Run the two-sample test without pooled variances.
    return two_sample_t_test(a, b, False, alternative, alpha)


# ------------------------------------------------------------------ 67 paired

# Define a function that runs a paired t-test (before and after on the same items).
def paired_t_test(before, after, alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    # Explain the formula and the special case of zero spread.
    """d_i = a_i - b_i (condition A minus condition B), t = dbar / (s_d / sqrt(n)), df n - 1. Fewer than 2 pairs -> InsufficientData; s_d = 0:
    the common shift is reported without a p-value."""
    # Turn the first list into an array, with missing values as not-a-number.
    a = np.asarray([np.nan if v is None else v for v in before], dtype="float64")
    # Do the same for the second list.
    b = np.asarray([np.nan if v is None else v for v in after], dtype="float64")
    # Check whether the lists differ in length.
    if a.ndim != 1 or len(a) != len(b):
        # If so, stop with an error.
        raise ValueError("paired samples need the same length")
    # Check the direction and the significance level.
    _alt(alternative), _alpha(alpha)
    # Keep only pairs where both values exist.
    keep = np.isfinite(a) & np.isfinite(b)                      # a pair with a missing member is dropped and counted
    # Count the pairs that were dropped.
    n_dropped = int(len(a) - keep.sum())
    # Work out the difference of each pair.
    d = a[keep] - b[keep]
    # Count the pairs.
    n = len(d)
    # Check whether there are fewer than 2 pairs.
    if n < 2:
        # If so, stop with an error for too little data.
        raise InsufficientData(n, 2)
    # Work out the mean and standard deviation of the differences.
    dbar, sd = float(d.mean()), float(d.std(ddof=1))
    # Start the result with the counts and the mean difference.
    base = {"n_pairs": n, "n_pairs_dropped": n_dropped, "mean_diff": dbar, "s_diff": sd, "df": n - 1, "direction": "a_minus_b"}
    # Check whether all differences are equal.
    if sd == 0:
        # If so, return a result with no p-value and a note about the common change.
        return {**base, "t": None, "p_value": None, "ci_lower": dbar, "ci_upper": dbar, "reject": None, "note": f"every pair changed by the same amount ({dbar:g})"}
    # Work out the standard error of the mean difference.
    se = sd / math.sqrt(n)
    # Work out the t value.
    t = dbar / se
    # Work out the confidence interval.
    lo, hi = _t_ci(dbar, se, n - 1, alpha, alternative)
    # Work out the p-value.
    p = _p_from_t(t, n - 1, alternative)
    # Return the t value, the p-value, the interval and whether to reject.
    return {**base, "t": float(t), "p_value": p, "ci_lower": lo, "ci_upper": hi, "reject": bool(p < alpha), "note": None}


# ------------------------------------------------------------------ 68-70 variance tests

# Define a function that runs the F test for two variances.
def f_test_for_two_variances(a, b, alpha: float = ALPHA) -> dict:
    # Explain the formula.
    """F = s1^2 / s2^2, df (n1 - 1, n2 - 1); two-sided p = 2 min(cdf, sf); ratio CI [F / F(1 - a/2), F / F(a/2)]. A zero variance gives no p."""
    # Check the two groups (at least 2 values each).
    x, y = _x(a, 2), _x(b, 2)
    # Check the significance level.
    _alpha(alpha)
    # Work out the variance of each group.
    v1, v2 = float(x.var(ddof=1)), float(y.var(ddof=1))
    # Work out the degrees of freedom of each group.
    d1, d2 = len(x) - 1, len(y) - 1
    # Start the result with the counts, the variances and Levene's p-value.
    out = {"n1": len(x), "n2": len(y), "var1": v1, "var2": v2, "df1": d1, "df2": d2, "levene_p": _levene_p(x, y)}
    # Check whether either group has no variance.
    if v1 == 0 or v2 == 0:
        # If so, return a result with no p-value and a note.
        return {**out, "f": None, "p_value": None, "ratio_ci_lower": None, "ratio_ci_upper": None, "reject": None, "note": "one group has no variation"}
    # Work out the F value, the ratio of the variances.
    f = v1 / v2
    # Work out the two-sided p-value.
    p = float(min(1.0, 2 * min(stats.f.cdf(f, d1, d2), stats.f.sf(f, d1, d2))))
    # Return the F value, the p-value and the interval for the ratio.
    return {**out, "f": f, "p_value": p, "ratio_ci_lower": float(f / stats.f.ppf(1 - alpha / 2, d1, d2)), "ratio_ci_upper": float(f / stats.f.ppf(alpha / 2, d1, d2)),
            # Add whether to reject and no note.
            "reject": bool(p < alpha), "note": None}


# Define a helper that keeps only the groups with enough values.
def _groups(groups: dict, min_n: int):
    # Start the lists of kept and dropped groups.
    kept, dropped = {}, []
    # Loop over each group.
    for k, v in groups.items():
        # Check its values.
        x = _x(v)
        # Check whether it has enough values.
        if len(x) >= min_n:
            # If so, keep it.
            kept[k] = x
        # Otherwise.
        else:
            # Remember that it was dropped.
            dropped.append(k)
    # Return the kept groups and the dropped names.
    return kept, dropped


# Define a function that runs the Levene (Brown-Forsythe) test for equal variances.
def levene_s_test(groups: dict, alpha: float = ALPHA, center: str = "median") -> dict:
    # Explain the method and the special cases.
    """Brown-Forsythe: one-way ANOVA F on Z_ij = |x_ij - median_i|, df (k - 1, N - k). Groups with fewer than 3 readings are excluded and listed;
    fewer than 2 groups left -> InsufficientData; all Z equal -> W undefined."""
    # Check whether the centre option is not allowed.
    if center not in ("median", "mean"):
        # If so, stop with an error.
        raise ValueError("center must be 'median' (Brown-Forsythe, the default) or 'mean' (Levene's original form, on request)")
    # Keep the groups with at least 3 values.
    kept, dropped = _groups(groups, 3)
    # Check whether fewer than 2 groups remain.
    if len(kept) < 2:
        # If so, stop with an error.
        raise InsufficientData(len(kept), 2, "Levene's test needs at least two groups of three or more readings")
    # Choose the median or the mean as the centre.
    mid = np.median if center == "median" else np.mean
    # Work out each value's distance from its group's centre.
    zs = [np.abs(v - mid(v)) for v in kept.values()]
    # Count the groups and the total number of values.
    k, N = len(kept), sum(len(v) for v in kept.values())
    # Collect the numbers of each group for the result.
    info = [{"key": str(key), "n": len(v), "median": float(np.median(v)), "s": float(v.std(ddof=1)), "mean_abs_dev": float(z.mean())}
            # Loop over the groups with their distances.
            for (key, v), z in zip(kept.items(), zs)]
    # Start the result with the counts, the groups and the excluded groups.
    out = {"k": k, "n_total": N, "center": center, "groups": info, "excluded": [str(d) for d in dropped], "df1": k - 1, "df2": N - k,
           # Add a note when some groups are small.
           "note": "groups with fewer than 7 readings make the test conservative" if min(len(v) for v in kept.values()) < 7 else None}
    # Join all the distances.
    allz = np.concatenate(zs)
    # Check whether all distances are equal.
    if np.ptp(allz) == 0:
        # If so, return a result with no statistic.
        return {**out, "w": None, "p_value": None, "reject": None}
    # Run a one-way ANOVA on the distances.
    w = float(stats.f_oneway(*zs).statistic)
    # Treat a not-a-number result as zero.
    w = 0.0 if np.isnan(w) else w
    # Work out the p-value.
    p = float(stats.f.sf(w, k - 1, N - k))
    # Return the statistic, the p-value and whether to reject.
    return {**out, "w": w, "p_value": p, "reject": bool(p < alpha)}


# Define a function that runs Bartlett's test for equal variances.
def bartlett_s_test(groups: dict, alpha: float = ALPHA) -> dict:
    # Explain the formula and the special cases.
    """chi2 = [(N - k) ln s_p^2 - sum (n_i - 1) ln s_i^2] / C, C = 1 + [sum 1/(n_i - 1) - 1/(N - k)] / (3 (k - 1)), df k - 1. Groups of one reading are
    excluded and listed; a group with zero variance makes the test invalid (reason ZERO_VARIANCE_GROUP)."""
    # Keep the groups with at least 2 values.
    kept, dropped = _groups(groups, 2)
    # Check whether fewer than 2 groups remain.
    if len(kept) < 2:
        # If so, stop with an error.
        raise InsufficientData(len(kept), 2)
    # Collect the number of values in each group.
    ns = np.array([len(v) for v in kept.values()], dtype=float)
    # Collect the variance of each group.
    vs = np.array([v.var(ddof=1) for v in kept.values()])
    # Count the groups and the total number of values.
    k, N = len(kept), float(ns.sum())
    # Collect the numbers of each group for the result.
    info = [{"key": str(key), "n": int(n), "variance": float(v)} for key, n, v in zip(kept, ns, vs)]
    # Start the result with the counts and the degrees of freedom.
    out = {"k": k, "n_total": int(N), "groups": info, "excluded": [str(d) for d in dropped], "df": k - 1}
    # Check whether any group has zero variance.
    if np.any(vs == 0):
        # If so, return a result marked not valid.
        return {**out, "pooled_variance": None, "chi2": None, "correction_c": None, "p_value": None, "reject": None, "valid": False,
                # Add the reason code.
                "reason": "ZERO_VARIANCE_GROUP"}
    # Work out the pooled variance.
    sp2 = float(np.sum((ns - 1) * vs) / (N - k))
    # Work out the correction constant.
    c = 1 + (np.sum(1 / (ns - 1)) - 1 / (N - k)) / (3 * (k - 1))
    # Work out the chi-square statistic.
    chi2 = float(((N - k) * math.log(sp2) - np.sum((ns - 1) * np.log(vs))) / c)
    # Make sure it is not negative.
    chi2 = max(chi2, 0.0)
    # Work out the p-value.
    p = float(stats.chi2.sf(chi2, k - 1))
    # Return the pooled variance, the statistic, the p-value and whether to reject.
    return {**out, "pooled_variance": sp2, "correction_c": float(c), "chi2": chi2, "p_value": p, "reject": bool(p < alpha), "valid": True, "reason": None}


# ------------------------------------------------------------------ 71 / 72 ANOVA, Tukey

# Define a function that runs a one-way ANOVA (compares the means of several groups).
def one_way_anova(groups: dict, alpha: float = ALPHA) -> dict:
    # Explain the formulas and the Welch alternative.
    """SSB = sum n_i (xbar_i - xbarbar)^2, SSW = sum (x - xbar_i)^2, F = MSB / MSW with (k - 1, N - k) df, eta^2 = SSB / (SSB + SSW). Welch's ANOVA is
    reported alongside (and `welch_promoted` set) when Levene rejects equal variances. At least 2 groups and N > k are required; MSW = 0 -> F
    undefined."""
    # Check whether there are fewer than 2 groups.
    if len(groups) < 2:
        # If so, stop with an error.
        raise InsufficientData(len(groups), 2)
    # Check the values of each group.
    xs = {k: _x(v, 1) for k, v in groups.items()}
    # Count the groups and the total number of values.
    k, N = len(xs), sum(len(v) for v in xs.values())
    # Check whether there are not more values than groups.
    if N <= k:
        # If so, stop with an error.
        raise InsufficientData(N, k + 1)
    # Work out the grand mean.
    grand = float(np.concatenate(list(xs.values())).mean())
    # Work out the sum of squares between groups.
    ssb = float(sum(len(v) * (v.mean() - grand) ** 2 for v in xs.values()))
    # Work out the sum of squares within groups.
    ssw = float(sum(np.sum((v - v.mean()) ** 2) for v in xs.values()))
    # Work out the degrees of freedom.
    dfb, dfw = k - 1, N - k
    # Work out the mean squares.
    msb, msw = ssb / dfb, ssw / dfw
    # Collect the number, mean and standard deviation of each group.
    info = [{"key": str(key), "n": len(v), "mean": float(v.mean()), "s": float(v.std(ddof=1)) if len(v) > 1 else None} for key, v in xs.items()]
    # Start the result with the counts, groups, sums of squares and mean squares.
    out = {"k": k, "n_total": N, "groups": info, "ssb": ssb, "ssw": ssw, "df_between": dfb, "df_within": dfw, "msb": msb, "msw": msw,
           # Add a warning if a group has only one reading.
           "warnings": ["GROUP_WITH_ONE_READING"] if any(len(v) == 1 for v in xs.values()) else []}
    # Start with no Levene p-value.
    lev = None
    # Try to run Levene's test.
    try:
        # Save its p-value.
        lev = levene_s_test(groups, alpha)["p_value"]
    # If there are too few groups, handle the error.
    except InsufficientData:
        # Ignore it.
        pass
    # Add Levene's p-value to the result.
    out["levene_p"] = lev
    # Check whether the within mean square is zero.
    if msw == 0:
        # If so, return a result with no F value.
        return {**out, "f": None, "p_value": None, "eta_squared": None, "welch": None, "reject": None, "welch_promoted": False}
    # Work out the F value.
    f = msb / msw
    # Work out the p-value.
    p = float(stats.f.sf(f, dfb, dfw))
    # Start with no Welch result.
    welch = None
    # Check whether every group has enough spread for Welch's ANOVA.
    if all(len(v) >= 2 and v.var(ddof=1) > 0 for v in xs.values()):
        # If so, collect the group sizes.
        n_ = np.array([len(v) for v in xs.values()], float)
        # Collect the group means.
        m_ = np.array([v.mean() for v in xs.values()])
        # Collect the group variances.
        s2 = np.array([v.var(ddof=1) for v in xs.values()])
        # Work out the weights.
        w = n_ / s2
        # Add up the weights.
        W = w.sum()
        # Work out the weighted grand mean.
        mt = np.sum(w * m_) / W
        # Work out the correction term.
        lam = np.sum((1 - w / W) ** 2 / (n_ - 1))
        # Work out the numerator.
        num = np.sum(w * (m_ - mt) ** 2) / (k - 1)
        # Work out the denominator.
        den = 1 + 2 * (k - 2) / (k ** 2 - 1) * lam
        # Work out Welch's F value.
        wf = float(num / den)
        # Work out the second degrees of freedom.
        d2 = float((k ** 2 - 1) / (3 * lam))
        # Save the Welch result with its p-value.
        welch = {"f": wf, "df1": k - 1, "df2": d2, "p_value": float(stats.f.sf(wf, k - 1, d2))}
    # Decide whether Welch's result should be used because variances differ.
    promoted = bool(lev is not None and lev < alpha and welch is not None)
    # Decide whether to reject, using Welch's p-value if promoted.
    reject = bool((welch["p_value"] if promoted else p) < alpha)
    # Return the ANOVA numbers, the effect size, Welch's result and whether to reject.
    return {**out, "f": f, "p_value": p, "eta_squared": ssb / (ssb + ssw), "welch": welch, "reject": reject, "welch_promoted": promoted}


# Define a helper that gives compact letters to groups that are not significantly different.
def _letters(names: list[str], means: list[float], sig: set[frozenset]) -> dict[str, str]:
    # Explain the method.
    """Compact letter display: every maximal set of groups with no significant pair among them gets a letter (Bron-Kerbosch on the graph of
    non-significant pairs), letters assigned in order of the highest mean."""
    # Make a range over the group positions.
    idx = range(len(names))
    # Build, for each group, the set of groups it does not differ from.
    adj = {i: {j for j in idx if j != i and frozenset((names[i], names[j])) not in sig} for i in idx}
    # Start an empty list of groups of similar groups.
    cliques: list[set[int]] = []

    # Define a helper that finds all maximal groups of similar groups.
    def bk(r, p, x):
        # Check whether there is nothing left to add or exclude.
        if not p and not x:
            # If so, save the group found.
            cliques.append(set(r))
            # Stop this branch.
            return
        # Loop over the candidates.
        for v in list(p):
            # Search further with this candidate added.
            bk(r | {v}, p & adj[v], x & adj[v])
            # Remove the candidate from the candidates.
            p = p - {v}
            # Add the candidate to the excluded ones.
            x = x | {v}
    # Start the search with nothing chosen.
    bk(set(), set(idx), set())
    # Sort the groups by their highest mean.
    cliques.sort(key=lambda c: (-max(means[i] for i in c), sorted(c)))
    # Start every group with no letters.
    out = {nm: "" for nm in names}
    # Loop over the sorted groups with a counter.
    for li, c in enumerate(cliques):
        # Loop over the members of the group.
        for i in sorted(c):
            # Give each member the next letter.
            out[names[i]] += chr(ord("a") + li)
    # Return the letters.
    return out


# Set the largest number of groups allowed for the Tukey comparison.
TUKEY_MAX_GROUPS = 50


# Define a function that runs the Tukey-Kramer comparison of all pairs of groups.
def tukey_comparison(groups: dict, alpha: float = ALPHA) -> dict:
    # Explain the formula and the result.
    """Tukey-Kramer: q_ij = |diff| / sqrt((MSE/2)(1/n_i + 1/n_j)); significant when q > q(1 - a; k, nu), adjusted p = studentized_range.sf(q).
    Simultaneous CI diff +- q_crit sqrt((MSE/2)(1/n_i + 1/n_j)). Fewer than 3 groups -> ValueError; MSE = 0 -> undefined. `letters` = compact
    letter display."""
    # Check whether there are fewer than 3 groups.
    if len(groups) < 3:
        # If so, stop with an error.
        raise BadArgument("Tukey comparison needs at least 3 groups (use a t-test for 2)")
    # Check whether there are too many groups.
    if len(groups) > TUKEY_MAX_GROUPS:
        # If so, stop with an error.
        raise BadArgument(f"Tukey comparison is capped at {TUKEY_MAX_GROUPS} groups ({len(groups)} given): {len(groups) * (len(groups) - 1) // 2} comparisons")
    # Check the values of each group.
    xs = {str(k): _x(v, 1) for k, v in groups.items()}
    # Count the groups and the total number of values.
    k, N = len(xs), sum(len(v) for v in xs.values())
    # Check whether there are not more values than groups.
    if N <= k:
        # If so, stop with an error.
        raise InsufficientData(N, k + 1)
    # Work out the error degrees of freedom.
    nu = N - k
    # Work out the mean square error.
    mse = float(sum(np.sum((v - v.mean()) ** 2) for v in xs.values()) / nu)
    # Collect the groups that have some spread.
    multi = [v for v in xs.values() if len(v) >= 2 and np.ptp(v) > 0]
    # Assume the group variances are equal.
    gh = False
    # Check whether at least two groups can be compared.
    if len(multi) >= 2:
        # Try Levene's test.
        try:
            # Note whether variances differ.
            gh = bool(stats.levene(*multi, center="median").pvalue < alpha)
        # If it fails, handle the error.
        except Exception:
            # Assume the variances are equal.
            gh = False
    # Start the extra information with the Games-Howell hint.
    extra = {"games_howell_suggested": gh, "max_groups": TUKEY_MAX_GROUPS,
             # Add a note when the variances differ.
             "note": "the group variances differ: Games-Howell is the suitable comparison" if gh else None}
    # Check whether the error is zero.
    if mse == 0:
        # If so, return a result marked not valid.
        return {"k": k, "df_error": nu, "mse": 0.0, "q_critical": None, "pairs": [], "groupings": [], "n_comparisons": k * (k - 1) // 2, "valid": False, **extra}
    # Work out the critical studentised range value.
    qc = float(stats.studentized_range.ppf(1 - alpha, k, nu))
    # List the group names.
    names = list(xs)
    # Start empty lists of pairs and of significant pairs.
    pairs, sig = [], set()
    # Loop over every pair of groups.
    for a, b in itertools.combinations(names, 2):
        # Work out the difference of the means.
        d = float(xs[a].mean() - xs[b].mean())
        # Work out the standard error of the difference.
        se = math.sqrt(mse / 2 * (1 / len(xs[a]) + 1 / len(xs[b])))
        # Work out the test statistic.
        q = abs(d) / se
        # Decide whether the pair is significantly different.
        s = q > qc
        # Check whether it is.
        if s:
            # If so, remember the pair.
            sig.add(frozenset((a, b)))
        # Add the pair with its difference, statistic, adjusted p-value and interval.
        pairs.append({"a": a, "b": b, "diff": d, "q": float(q), "p_adjusted": float(stats.studentized_range.sf(q, k, nu)), "ci_lower": d - qc * se,
                      # Finish the pair with the other end of the interval and whether it is significant.
                      "ci_upper": d + qc * se, "significant": bool(s)})
    # Work out the compact letters.
    letters = _letters(names, [float(xs[n].mean()) for n in names], sig)
    # Return the numbers, the pairs and the groups with their letters.
    return {"k": k, "df_error": nu, "mse": mse, "q_critical": qc, "pairs": pairs, "groupings": [{"key": n, "letters": letters[n]} for n in names],
            # Add the number of comparisons and the extra information.
            "n_comparisons": len(pairs), "valid": True, **extra}


# ------------------------------------------------------------------ 73 / 74 rank tests

# Set the time limit, in seconds, for the permutation test.
KW_MAX_SECONDS = 30.0


# Define a function that runs the Kruskal-Wallis test (a rank-based test for several groups).
def kruskal_wallis(groups: dict, alpha: float = ALPHA, n_perm: int = 10000, seed: int = 12345, method: str = "auto", dunn: str | None = None,
                   # Finish the list of inputs with the time limit.
                   max_seconds: float = KW_MAX_SECONDS) -> dict:
    # Explain the formula, the permutation option and the time limit.
    """H = 12/(N(N+1)) sum R_i^2/n_i - 3(N+1), tie-corrected H_c, chi-square p when every group has >= 5 readings, otherwise a permutation p
    (10 000 permutations, fixed seed). method 'permutation' / 'chi2' forces one of them. dunn = 'bonferroni' or 'holm' adds Dunn's pairwise
    follow-up with adjusted p-values (returned only on request). All readings tied -> undefined. The permutation loop stops after `max_seconds`
    (time_capped True, permutations_run says how many were used); the service runs it in the process pool."""
    # Check whether the method or the follow-up name is not allowed.
    if method not in ("auto", "permutation", "chi2") or dunn not in (None, "bonferroni", "holm"):
        # If so, stop with an error.
        raise BadArgument("method is auto, permutation or chi2; dunn is bonferroni or holm")
    # Check the values of each group.
    xs = {str(k): _x(v, 1) for k, v in groups.items()}
    # Check whether there are fewer than 2 groups.
    if len(xs) < 2:
        # If so, stop with an error.
        raise InsufficientData(len(xs), 2)
    # Join all values.
    allv = np.concatenate(list(xs.values()))
    # Count the values and the groups.
    N, k = len(allv), len(xs)
    # Rank all values.
    ranks = stats.rankdata(allv)
    # Count how many times each value occurs.
    _, tc = np.unique(allv, return_counts=True)
    # Work out the correction for ties.
    corr = 1 - float(np.sum(tc ** 3 - tc)) / (N ** 3 - N)
    # Collect the group sizes.
    sizes = [len(v) for v in xs.values()]
    # Work out where each group starts in the ranked list.
    idx = np.cumsum([0] + sizes)
    # Collect the ranks of each group.
    rs = [ranks[idx[i]:idx[i + 1]] for i in range(k)]
    # Collect the size, median and mean rank of each group.
    info = [{"key": key, "n": len(v), "median": float(np.median(v)), "mean_rank": float(r.mean())} for (key, v), r in zip(xs.items(), rs)]
    # Start the result with the counts, groups and correction.
    out = {"k": k, "n_total": N, "groups": info, "tie_correction": corr, "df": k - 1}
    # Check whether all values are tied.
    if corr <= 0:
        # If so, return a result with no statistic.
        return {**out, "h": None, "h_tie_corrected": None, "p_value": None, "p_method": None, "reject": None}
    # Work out the H statistic.
    h = 12.0 / (N * (N + 1)) * sum(float(np.sum(r)) ** 2 / len(r) for r in rs) - 3 * (N + 1)
    # Correct it for ties.
    hc = h / corr
    # Check whether the chi-square approximation can be used.
    if method == "chi2" or (method == "auto" and min(sizes) >= 5):
        # If so, work out the p-value from the chi-square curve.
        p, method = float(stats.chi2.sf(hc, k - 1)), "chi2"
    # Otherwise.
    else:
        # Create a random generator with a fixed seed.
        rng = np.random.default_rng(seed)
        # Start the counters and the time.
        ge, done, t0, capped = 0, 0, time.monotonic(), False
        # Repeat for each permutation.
        for _ in range(n_perm):
            # Check whether the time limit has passed.
            if time.monotonic() - t0 > max_seconds:
                # If so, note that the run was capped.
                capped = True
                # Stop.
                break
            # Count this permutation.
            done += 1
            # Shuffle the ranks.
            pr = rng.permutation(ranks)
            # Work out H for the shuffled ranks.
            hp = 12.0 / (N * (N + 1)) * sum(float(np.sum(pr[idx[i]:idx[i + 1]])) ** 2 / sizes[i] for i in range(k)) - 3 * (N + 1)
            # Count the shuffles that gave an H at least as large.
            ge += hp / corr >= hc - 1e-12
        # Work out the permutation p-value.
        p, method = (ge + 1) / (done + 1), "permutation"
    # Return the statistics, the p-value, whether to reject and the seed.
    res = {**out, "h": float(h), "h_tie_corrected": float(hc), "p_value": p, "p_method": method, "reject": bool(p < alpha), "seed": seed if method == "permutation" else None,
           # Add the number of permutations and whether the time cap was reached.
           "permutations_run": done if method == "permutation" else None, "time_capped": bool(method == "permutation" and capped)}
    # Check whether Dunn's follow-up test was asked for.
    if dunn:
        # If so, list the group names.
        keys = list(xs)
        # Work out the tie correction for Dunn's test.
        tie = float(np.sum(tc ** 3 - tc)) / (12.0 * (N - 1))
        # Start an empty list of pairs.
        pairs = []
        # Loop over every group.
        for i in range(k):
            # Loop over every later group.
            for j in range(i + 1, k):
                # Work out the standard error of the difference of mean ranks.
                se = math.sqrt((N * (N + 1) / 12.0 - tie) * (1.0 / sizes[i] + 1.0 / sizes[j]))
                # Work out the z value.
                z = float((rs[i].mean() - rs[j].mean()) / se)
                # Add the pair with its z value and p-value.
                pairs.append({"a": keys[i], "b": keys[j], "z": z, "p": float(2 * stats.norm.sf(abs(z)))})
        # Count the pairs.
        m = len(pairs)
        # Check whether the Bonferroni adjustment was chosen.
        if dunn == "bonferroni":
            # If so, loop over the pairs.
            for q in pairs:
                # Multiply each p-value by the number of pairs.
                q["p_adjusted"] = min(1.0, q["p"] * m)
        # Otherwise (the Holm adjustment).
        else:
            # Sort the pairs by p-value.
            order = sorted(range(m), key=lambda t: pairs[t]["p"])
            # Start the running maximum.
            run = 0.0
            # Loop over the pairs in that order.
            for rank, t in enumerate(order):
                # Work out the adjusted p-value so it never decreases.
                run = max(run, (m - rank) * pairs[t]["p"])
                # Save it, capped at 1.
                pairs[t]["p_adjusted"] = min(1.0, run)
        # Add the follow-up results to the main result.
        res["dunn"] = {"adjustment": dunn, "pairs": pairs}
    # Return the result.
    return res


# Define a function that runs the Mann-Whitney test (a rank-based test for two groups).
def mann_whitney(a, b, alternative: str = "two-sided", alpha: float = ALPHA, method: str = "auto", n_perm: int = 10000, seed: int = 12345) -> dict:
    # Explain the formulas and the methods.
    """U1 = R1 - n1(n1+1)/2, U2 = n1 n2 - U1; probability of superiority U1/(n1 n2). method 'auto': exact (scipy) for N <= 50 without ties,
    otherwise normal with continuity correction and tie-corrected variance ('normal_cc'); 'permutation' (seeded) on request. A group
    with fewer than 4 readings -> InsufficientData; all readings tied -> undefined."""
    # Check the two groups.
    x, y = _x(a, 1), _x(b, 1)
    # Check the direction and the significance level.
    _alt(alternative), _alpha(alpha)
    # Check whether either group has fewer than 4 values.
    if min(len(x), len(y)) < 4:
        # If so, stop with an error.
        raise InsufficientData(min(len(x), len(y)), 4)
    # Count the values in each group.
    n1, n2 = len(x), len(y)
    # Join all values.
    allv = np.concatenate([x, y])
    # Work out the total number of values.
    N = n1 + n2
    # Rank all values.
    ranks = stats.rankdata(allv)
    # Add up the ranks of the first group.
    r1 = float(ranks[:n1].sum())
    # Work out the U statistic of the first group.
    u1 = r1 - n1 * (n1 + 1) / 2
    # Work out the U statistic of the second group.
    u2 = n1 * n2 - u1
    # Note whether there are ties.
    ties = len(np.unique(allv)) < N
    # Start the result with the counts, rank sum, U values and probability of superiority.
    out = {"n1": n1, "n2": n2, "rank_sum_1": r1, "u1": float(u1), "u2": float(u2), "prob_superiority": float(u1 / (n1 * n2)),
           # Add the median of each group.
           "median_1": float(np.median(x)), "median_2": float(np.median(y))}
    # Check whether all values are tied.
    if np.ptp(allv) == 0:
        # If so, return a result with no p-value and a note.
        return {**out, "z": None, "p_value": None, "p_method": None, "reject": None, "interpretation": "all readings are tied: the test is undefined"}
    # Check whether the method is chosen automatically.
    if method == "auto":
        # If so, use the exact method for small data without ties, otherwise the normal approximation.
        method = "exact" if (N <= 50 and not ties) else "normal_cc"
    # Check whether the exact method is used.
    if method == "exact":
        # If so, work out the exact p-value.
        p = float(stats.mannwhitneyu(x, y, alternative=alternative, method="exact").pvalue)
    # Otherwise, check whether the permutation method is used.
    elif method == "permutation":
        # If so, work out the p-value by permutation, with a fixed seed.
        res = stats.mannwhitneyu(x, y, alternative=alternative, method=stats.PermutationMethod(n_resamples=n_perm, rng=np.random.default_rng(seed)))
        # Take the p-value.
        p = float(res.pvalue)
    # Otherwise, check whether the normal approximation is used.
    elif method == "normal_cc":
        # If so, work out its p-value with a continuity correction.
        p = float(stats.mannwhitneyu(x, y, alternative=alternative, method="asymptotic", use_continuity=True).pvalue)
    # Otherwise.
    else:
        # Stop with an error, because the method is unknown.
        raise ValueError("method must be auto, exact, permutation or normal_cc")
    # Count how many times each value occurs.
    _, tc = np.unique(allv, return_counts=True)
    # Work out the variance of U with the tie correction.
    var = n1 * n2 / 12 * ((N + 1) - float(np.sum(tc ** 3 - tc)) / (N * (N - 1)))
    # Work out the z value.
    z = (abs(u1 - n1 * n2 / 2) - 0.5) / math.sqrt(var) if var > 0 else None
    # Decide whether the two spreads look similar or different.
    shape = "similar" if min(x.std(ddof=1), y.std(ddof=1)) > 0 and max(x.std(ddof=1), y.std(ddof=1)) / min(x.std(ddof=1), y.std(ddof=1)) < 1.5 else "different"
    # Decide whether to reject.
    reject = bool(p < alpha)
    # Start the plain-words summary.
    interp = ("one group tends to give larger readings than the other (stochastic ordering, probability of superiority "
              # Add the probability of superiority, or say that no ordering was shown.
              f"{u1 / (n1 * n2):.3f})" if reject else "no stochastic ordering shown between the groups")
    # Check whether the spreads differ.
    if shape == "different":
        # If so, add a warning that this is about ordering, not medians.
        interp += "; the spreads differ, so this is a statement about stochastic ordering, not about the medians"
    # Return the z value, the p-value, the method, the decision and the summary.
    return {**out, "z": z, "p_value": p, "p_method": method, "reject": reject, "interpretation": interp, "spreads": shape}


# ------------------------------------------------------------------ 75 proportions, 76 chi-square independence

# Define a function that tests one or two proportions.
def tests_for_proportions(mode: str, d1: int, n1: int, d2: int | None = None, n2: int | None = None, p0: float | None = None,
                          # Finish the list of inputs with the direction and the significance level.
                          alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    # Explain the tests used for one and two proportions.
    """One proportion: z = (p - p0) / sqrt(p0 (1 - p0) / n), exact binomial when n p0 < 10 or n (1 - p0) < 10. Two proportions: pooled z, Fisher's exact
    test when any expected cell is below 5; the difference CI uses the unpooled standard error. d > n, p0 outside (0, 1) -> ValueError."""
    # Check the direction and the significance level.
    _alt(alternative), _alpha(alpha)
    # Loop over the counts.
    for v in (d1, n1, d2, n2):
        # Check whether a count is not a whole number.
        if v is not None and (isinstance(v, bool) or v != int(v)):
            # If so, stop with an error.
            raise BadArgument("counts must be whole numbers")
    # Check whether the first sample size is zero.
    if n1 == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether the first counts are not valid.
    if d1 < 0 or n1 < 1 or d1 > n1:
        # If so, stop with an error.
        raise BadArgument("require 0 <= d <= n and n >= 1")
    # Work out the normal cut-off for the confidence interval.
    z975 = stats.norm.ppf(1 - alpha / 2)
    # Check whether one proportion is tested.
    if mode == "one":
        # Check whether the target proportion is missing or not strictly between 0 and 1.
        if p0 is None or not 0 < p0 < 1:
            # If so, stop with an error.
            raise ValueError("p0 must be strictly between 0 and 1")
        # Work out the proportion.
        p1 = d1 / n1
        # Work out its standard error under the target.
        se0 = math.sqrt(p0 * (1 - p0) / n1)
        # Work out the z value.
        z = (p1 - p0) / se0
        # Decide whether an exact binomial test is needed.
        exact = n1 * p0 < 10 or n1 * (1 - p0) < 10
        # Check whether it is.
        if exact:
            # If so, work out the exact p-value.
            p = float(stats.binomtest(d1, n1, p0, alternative=alternative).pvalue)
        # Otherwise.
        else:
            # Work out the p-value from the normal curve.
            p = float(2 * stats.norm.sf(abs(z)) if alternative == "two-sided" else stats.norm.sf(z) if alternative == "greater" else stats.norm.cdf(z))
        # Work out the standard error for the interval.
        se = math.sqrt(p1 * (1 - p1) / n1)
        # Return the counts, the proportion, the z value and the p-value.
        return {"mode": mode, "d1": d1, "n1": n1, "p1": p1, "d2": None, "n2": None, "p2": None, "p_pooled": None, "z": float(z), "p_value": p,
                # Add the method, the difference and its interval.
                "method": "exact_binomial" if exact else "z", "diff": p1 - p0, "diff_ci_lower": p1 - p0 - z975 * se, "diff_ci_upper": p1 - p0 + z975 * se,
                # Add whether to reject and no note.
                "reject": bool(p < alpha), "note": None}
    # Check whether the mode is not "two".
    if mode != "two":
        # If so, stop with an error.
        raise ValueError("mode must be one or two")
    # Check whether the second sample size is zero.
    if n2 == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether the second counts are missing or not valid.
    if d2 is None or n2 is None or d2 < 0 or n2 < 1 or d2 > n2:
        # If so, stop with an error.
        raise BadArgument("require 0 <= d2 <= n2 and n2 >= 1")
    # Work out both proportions.
    p1, p2 = d1 / n1, d2 / n2
    # Work out the pooled proportion.
    pp = (d1 + d2) / (n1 + n2)
    # Start the result with the counts, proportions and difference.
    base = {"mode": mode, "d1": d1, "n1": n1, "p1": p1, "d2": d2, "n2": n2, "p2": p2, "p_pooled": pp, "diff": p1 - p2}
    # Work out the unpooled standard error.
    se_u = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    # Work out the confidence interval of the difference.
    ci = {"diff_ci_lower": p1 - p2 - z975 * se_u, "diff_ci_upper": p1 - p2 + z975 * se_u}
    # Check whether the pooled proportion is exactly 0 or 1.
    if pp in (0.0, 1.0):
        # If so, return a result with no test and a note.
        return {**base, "z": None, "p_value": None, "method": "z", **ci, "reject": None, "note": "no defects in either group" if pp == 0 else "all units defective in both groups"}
    # Work out the expected counts of the four cells.
    exp = [n1 * pp, n1 * (1 - pp), n2 * pp, n2 * (1 - pp)]
    # Check whether any expected count is below 5.
    if min(exp) < 5:
        # If so, use Fisher's exact test.
        p = float(stats.fisher_exact([[d1, n1 - d1], [d2, n2 - d2]], alternative=alternative).pvalue)
        # Work out the z value.
        z = (p1 - p2) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
        # Return the result from Fisher's test.
        return {**base, "z": float(z), "p_value": p, "method": "fisher", **ci, "reject": bool(p < alpha), "note": None}
    # Otherwise, work out the z value.
    z = (p1 - p2) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    # Work out the p-value from the normal curve.
    p = float(2 * stats.norm.sf(abs(z)) if alternative == "two-sided" else stats.norm.sf(z) if alternative == "greater" else stats.norm.cdf(z))
    # Return the result from the z test.
    return {**base, "z": float(z), "p_value": p, "method": "z", **ci, "reject": bool(p < alpha), "note": None}


# Set the largest table size allowed for the chi-square test.
CHI_MAX_DIM = 20


# Define a function that runs the chi-square test of independence.
def chi_square_test_of_independence(table, yates: bool = False, alpha: float = ALPHA) -> dict:
    # Explain the formula, the effect size and the special cases.
    """E_ij = R_i C_j / N, chi2 = sum (O - E)^2 / E (no Yates correction unless asked), df (r-1)(c-1), Cramer's V = sqrt(chi2 / (N min(r-1, c-1))),
    standardised residuals. Rows / columns with a zero total are dropped and reported. valid False (Fisher suggested for 2x2) unless every
    E >= 1 and 80 % of E >= 5; a 2x2 table with E < 5 is tested with Fisher's exact test."""
    # Turn the table into an array of decimal numbers.
    o = np.asarray(table, dtype="float64")
    # Check whether it is not a table of non-negative whole counts.
    if o.ndim != 2 or not np.all(np.isfinite(o)) or np.any(o < 0) or np.any(o != np.floor(o)):
        # If so, stop with an error.
        raise BadArgument("table must be a 2-D array of non-negative integer counts (units, not percentages)")
    # Check whether the table is too big.
    if o.shape[0] > CHI_MAX_DIM or o.shape[1] > CHI_MAX_DIM:
        # If so, stop with an error.
        raise BadArgument(f"the table is capped at {CHI_MAX_DIM} x {CHI_MAX_DIM} ({o.shape[0]} x {o.shape[1]} given)")
    # Find the rows with some counts.
    rows = [i for i in range(o.shape[0]) if o[i].sum() > 0]
    # Find the columns with some counts.
    cols = [j for j in range(o.shape[1]) if o[:, j].sum() > 0]
    # Remember the rows and columns that were dropped.
    dropped = {"rows": [i for i in range(o.shape[0]) if i not in rows], "cols": [j for j in range(o.shape[1]) if j not in cols]}
    # Keep only the rows and columns with counts.
    o = o[np.ix_(rows, cols)]
    # Read the number of rows and columns.
    r, c = o.shape
    # Check whether fewer than 2 rows or columns remain.
    if r < 2 or c < 2:
        # If so, stop with an error.
        raise InsufficientData(min(r, c), 2, "need at least 2 rows and 2 columns with data")
    # Work out the total count.
    N = o.sum()
    # Work out the expected counts.
    e = np.outer(o.sum(1), o.sum(0)) / N
    # Work out the distance of each cell from its expected count.
    d = np.abs(o - e) - (0.5 if yates else 0.0)
    # Work out the chi-square statistic.
    chi2 = float(np.sum(np.maximum(d, 0) ** 2 / e))
    # Work out the degrees of freedom.
    df = (r - 1) * (c - 1)
    # Work out the p-value.
    p = float(stats.chi2.sf(chi2, df))
    # Decide whether the test is valid: expected counts big enough.
    valid = bool(np.all(e >= 1) and np.mean(e >= 5) >= 0.8)
    # Name the method.
    method = "chi2_yates" if yates else "chi2"
    # Check whether this is a 2x2 table with small expected counts.
    if r == 2 and c == 2 and e.min() < 5:
        # If so, use Fisher's exact test instead.
        p, method = float(stats.fisher_exact(o.astype(int)).pvalue), "fisher"
    # Build the list of cells with their counts and residuals.
    cells = [{"row": rows[i], "col": cols[j], "observed": float(o[i, j]), "expected": float(e[i, j]), "std_residual": float((o[i, j] - e[i, j]) / math.sqrt(e[i, j]))}
             # Finish the list for every row and column.
             for i in range(r) for j in range(c)]
    # Return the size, the statistic, the p-value, the effect size and the method.
    return {"r": r, "c": c, "n": float(N), "chi2": chi2, "df": df, "p_value": p, "cramers_v": float(math.sqrt(chi2 / (N * min(r - 1, c - 1)))), "method": method,
            # Add the cells, whether valid, the smallest expected count and whether to reject.
            "cells": cells, "valid": valid, "min_expected": float(e.min()), "reject": bool(p < alpha), "dropped": dropped,
            # Add a note when the expected counts are too small.
            "note": None if valid else "expected counts too small: merge categories or use Fisher's exact test" + ("; Fisher's exact test used" if method == "fisher" else ""),
            # Add a note that each unit must be counted once.
            "independence_note": "each unit must be counted in one cell only: the same unit in several cells breaks the independence the test assumes"}


# ------------------------------------------------------------------ 77 / 78 correlation

# Define a function that works out the Pearson correlation.
def pearson_correlation(x, y, alpha: float = ALPHA) -> dict:
    # Explain the formula, the interval and the extra checks.
    """r, t = r sqrt((n-2)/(1-r^2)) with n - 2 df, two-sided p and the Fisher-z interval. n < 3 -> InsufficientData; a constant variable -> valid False
    (r undefined, reason ZERO_VARIANCE). |r| = 1 gives a degenerate interval and p = 0. Beside r: Spearman's rho and `high_leverage` (a point whose
    hat value exceeds 4 / n), because one outlying pair can create or hide a correlation."""
    # Check the two lists.
    a, b = _x(x), _x(y)
    # Check whether they differ in length.
    if len(a) != len(b):
        # If so, stop with an error.
        raise BadArgument("x and y need the same length")
    # Count the pairs.
    n = len(a)
    # Check whether there are fewer than 3 pairs.
    if n < 3:
        # If so, stop with an error.
        raise InsufficientData(n, 3)
    # Check whether either list is constant.
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        # If so, return a result marked not valid.
        return {"n_pairs": n, "r": None, "r_squared": None, "t": None, "df": n - 2, "p_value": None, "ci_lower": None, "ci_upper": None, "valid": False,
                # Add the reason code.
                "reason_code": "ZERO_VARIANCE", "spearman_rho": None, "high_leverage": False}
    # Work out the correlation.
    r = float(np.corrcoef(a, b)[0, 1])
    # Keep it between -1 and 1.
    r = max(-1.0, min(1.0, r))
    # Work out the degrees of freedom.
    df = n - 2
    # Work out Spearman's rank correlation too.
    rho = float(np.corrcoef(stats.rankdata(a), stats.rankdata(b))[0, 1])
    # Work out how much each point influences the line.
    lev = 1 / n + (a - a.mean()) ** 2 / float(np.sum((a - a.mean()) ** 2))
    # Add the validity, Spearman's value and whether a point is very influential.
    extra = {"valid": True, "reason_code": None, "spearman_rho": rho, "high_leverage": bool(lev.max() > 4.0 / n)}
    # Check whether the correlation is exactly +1 or -1.
    if abs(r) >= 1 - 1e-15:
        # If so, return a result with a zero p-value.
        return {"n_pairs": n, "r": r, "r_squared": 1.0, "t": None, "df": df, "p_value": 0.0, "ci_lower": r, "ci_upper": r, **extra}
    # Work out the t value.
    t = r * math.sqrt(df / (1 - r * r))
    # Work out Fisher's z value.
    z = math.atanh(r)
    # Work out the half-width of the interval.
    h = stats.norm.ppf(1 - alpha / 2) / math.sqrt(n - 3) if n > 3 else None
    # Return the correlation, the t value, the p-value and the interval.
    return {"n_pairs": n, "r": r, "r_squared": r * r, "t": t, "df": df, "p_value": float(2 * stats.t.sf(abs(t), df)),
            # Add the interval ends and the extra information.
            "ci_lower": None if h is None else math.tanh(z - h), "ci_upper": None if h is None else math.tanh(z + h), **extra}


# Define a function that works out Spearman's rank correlation.
def spearman_correlation(x, y) -> dict:
    # Explain the method and the exact permutation p-value.
    """rho = Pearson correlation of the average ranks (never the 1 - 6 sum d^2 shortcut), t-test p for n >= 10, exact permutation p for n < 10.
    n < 4 -> InsufficientData; a constant variable -> ValueError."""
    # Check the two lists.
    a, b = _x(x), _x(y)
    # Check whether they differ in length.
    if len(a) != len(b):
        # If so, stop with an error.
        raise BadArgument("x and y need the same length")
    # Count the pairs.
    n = len(a)
    # Check whether there are fewer than 4 pairs.
    if n < 4:
        # If so, stop with an error.
        raise InsufficientData(n, 4)
    # Check whether either list is constant.
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        # If so, return a result marked not valid.
        return {"n_pairs": n, "rho": None, "t": None, "df": n - 2, "p_value": None, "p_method": None, "ties_x": 0, "ties_y": 0, "valid": False,
                # Add the reason code.
                "reason_code": "ZERO_VARIANCE"}
    # Rank both lists.
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    # Work out the correlation of the ranks.
    rho = float(np.corrcoef(ra, rb)[0, 1])
    # Count the tied values in each list.
    ties_x, ties_y = n - len(np.unique(a)), n - len(np.unique(b))
    # Work out the degrees of freedom.
    df = n - 2
    # Work out the t value, or none if the correlation is exactly +1 or -1.
    t = None if abs(rho) >= 1 - 1e-15 else rho * math.sqrt(df / (1 - rho ** 2))
    # Check whether there are fewer than 10 pairs.
    if n < 10:
        # If so, list every possible ordering.
        perms = np.array(list(itertools.permutations(range(n))))
        # Rearrange the second ranks by each ordering.
        rbp = rb[perms]
        # Work out how far the first ranks are from their mean.
        rav = ra - ra.mean()
        # Work out the correlation for every ordering.
        cors = (rbp - rb.mean()) @ rav / (np.sqrt(np.sum((rbp - rb.mean()) ** 2, axis=1)) * np.sqrt(np.sum(rav ** 2)))
        # Work out the exact p-value.
        p, method = float(np.mean(np.abs(cors) >= abs(rho) - 1e-12)), "exact"
    # Otherwise.
    else:
        # Check whether the t value is not defined.
        if t is None:                                     # rho = +-1: 1 - rho^2 = 0 in the t form, so the exact permutation value 2 / n! is used
            # If so, work out the exact p-value for a perfect correlation.
            p, method = (2.0 * math.exp(-float(np.sum(np.log(np.arange(2, n + 1))))) if ties_x == 0 and ties_y == 0 else 0.0), "exact"
        # Otherwise.
        else:
            # Work out the p-value from the t distribution.
            p, method = float(2 * stats.t.sf(abs(t), df)), "t"
    # Return the correlation, the t value, the p-value and the number of ties.
    return {"n_pairs": n, "rho": rho, "t": t, "df": df, "p_value": p, "p_method": method, "ties_x": int(ties_x), "ties_y": int(ties_y), "valid": True,
            # Add that the result is valid and no reason code.
            "reason_code": None}


# ------------------------------------------------------------------ 79 / 80 regression

# Store the note about errors in both variables, which pull the slope towards zero.
ATTENUATION_NOTE = ("ordinary least squares assumes x is exact: when both variables carry measurement error (a gauge comparison) the slope is biased "
                    # Finish the note text.
                    "toward zero (attenuation); use a method for errors in both variables")


# Define a function that fits a simple straight-line regression.
def simple_regression(x, y, predict_at=None, alpha: float = ALPHA) -> dict:
    # Explain the formulas and the diagnostics.
    """OLS of y on x: slope b = Sxy/Sxx, intercept, R^2, s_e = sqrt(SSE/(n-2)), se(b), t, p, slope CI, prediction intervals at x0, and diagnostics
    (Durbin-Watson, Shapiro p of the residuals, maximum leverage, x range). Constant x -> InsufficientData-style 422; n < 3 -> 422."""
    # Import the distribution checks module under a short name.
    from app.spc import distribution_checks as dc
    # Check the two lists.
    a, b = _x(x), _x(y)
    # Check whether they differ in length.
    if len(a) != len(b):
        # If so, stop with an error.
        raise BadArgument("x and y need the same length")
    # Count the pairs.
    n = len(a)
    # Check whether there are fewer than 2 pairs.
    if n < 2:
        # If so, stop with an error.
        raise InsufficientData(n, 2)
    # Work out the spread of x.
    sxx = float(np.sum((a - a.mean()) ** 2))
    # Check whether all x values are equal.
    if sxx == 0:
        # If so, stop with an error, because the slope is undefined.
        raise InsufficientData(n, n, "all x values are equal: the slope is undefined")
    # Work out the cross product of x and y.
    sxy = float(np.sum((a - a.mean()) * (b - b.mean())))
    # Work out the slope.
    slope = sxy / sxx
    # Work out the intercept.
    icpt = float(b.mean() - slope * a.mean())
    # Work out the fitted values.
    fit = icpt + slope * a
    # Work out the residuals.
    res = b - fit
    # Work out the error sum of squares and the total sum of squares.
    sse, sst = float(np.sum(res ** 2)), float(np.sum((b - b.mean()) ** 2))
    # Work out the degrees of freedom.
    df = n - 2
    # Check whether there are only two points, which fit exactly.
    if df == 0:                                         # two points fit exactly: no residual degrees of freedom, s_e and every interval are undefined
        # If so, work out the predictions without intervals.
        preds = [{"x0": float(x0), "y_hat": float(icpt + slope * x0), "pi_lower": None, "pi_upper": None,
                  # Mark predictions outside the data range.
                  "extrapolated": bool(x0 < a.min() or x0 > a.max())} for x0 in (predict_at or [])]
        # Return the line, with no standard errors.
        return {"n": n, "slope": slope, "intercept": icpt, "r_squared": 1.0 if sst > 0 else None, "s_e": None, "slope_se": None, "slope_t": None, "slope_p": None,
                # Add the interval, the predictions and a note that the line passes through both points.
                "slope_ci": [None, None], "predictions": preds, "high_leverage": False, "sse": sse, "sst": sst, "note": "n = 2: the line passes through both points, s_e is undefined",
                # Add the note about errors in both variables.
                "attenuation_note": ATTENUATION_NOTE,
                # Add empty diagnostics.
                "diagnostics": {"durbin_watson": None, "residual_normality_p": None, "max_leverage": 1.0, "x_range": [float(a.min()), float(a.max())],
                                # Finish the diagnostics.
                                "leverage_threshold": 4.0 / n, "high_leverage_points": []}}
    # Work out the standard error of the fit.
    se_e = math.sqrt(sse / df)
    # Work out the standard error of the slope.
    se_b = se_e / math.sqrt(sxx)
    # Work out the critical t value.
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    # Work out the t value of the slope.
    t = slope / se_b if se_b > 0 else None
    # Start an empty list of predictions.
    preds = []
    # Loop over the x values to predict.
    for x0 in (predict_at or []):
        # Work out the predicted value.
        yh = icpt + slope * x0
        # Work out the half-width of the prediction interval.
        h = tcrit * se_e * math.sqrt(1 + 1 / n + (x0 - a.mean()) ** 2 / sxx)
        # Add the prediction with its interval and whether it is outside the data range.
        preds.append({"x0": float(x0), "y_hat": float(yh), "pi_lower": float(yh - h), "pi_upper": float(yh + h), "extrapolated": bool(x0 < a.min() or x0 > a.max())})
    # Work out how much each point influences the line.
    lev = 1 / n + (a - a.mean()) ** 2 / sxx
    # Work out the diagnostics: the Durbin-Watson statistic.
    diag = {"durbin_watson": dc.durbin_watson(res)["d"] if np.any(res != 0) else None,
            # Add the normality p-value of the residuals.
            "residual_normality_p": float(stats.shapiro(res).pvalue) if n >= 3 and np.ptp(res) > 0 else None,
            # Add the largest influence and the range of x.
            "max_leverage": float(lev.max()), "x_range": [float(a.min()), float(a.max())],
            # Add the influence threshold and the influential points.
            "leverage_threshold": 4.0 / n, "high_leverage_points": [int(i) for i in np.flatnonzero(lev > 4.0 / n)]}      # hat value above 2 (p + 1) / n
    # Return the line, its fit and the standard errors.
    return {"n": n, "slope": slope, "intercept": icpt, "r_squared": 1 - sse / sst if sst > 0 else None, "s_e": se_e, "slope_se": se_b, "slope_t": t,
            # Add the p-value and the interval of the slope.
            "slope_p": None if t is None else float(2 * stats.t.sf(abs(t), df)), "slope_ci": [slope - tcrit * se_b, slope + tcrit * se_b],
            # Add the predictions, the diagnostics and the other numbers.
            "predictions": preds, "diagnostics": diag, "high_leverage": bool(lev.max() > max(0.5, 3 * 2 / n)), "sse": sse, "sst": sst, "note": None,
            # Add the note about errors in both variables.
            "attenuation_note": ATTENUATION_NOTE}


# Define a function that fits a multiple regression.
def multiple_regression(X, y, names=None, vif_threshold: float = 5.0) -> dict:
    # Explain the method and the errors.
    """OLS y = X b via numpy.linalg.lstsq (never inv(X'X) for the fit). X is n x p (no intercept column: it is added). Rank-deficient design ->
    PreconditionFailed COLLINEAR naming the columns; n <= p + 1 -> InsufficientData. Returns coefficients with se, t, p, VIF, R^2, adjusted R^2, F and
    the condition number of X."""
    # Turn the predictors into an array.
    xm = np.asarray(X, dtype="float64")
    # Check the response values.
    yv = _x(y)
    # Check whether the predictors are not a finite table matching the response.
    if xm.ndim != 2 or len(xm) != len(yv) or not np.all(np.isfinite(xm)):
        # If so, stop with an error.
        raise BadArgument("X must be a finite n x p array matching y")
    # Read the number of rows and predictors.
    n, p = xm.shape
    # Check whether there are too few rows.
    if n <= p + 1:
        # If so, stop with an error.
        raise InsufficientData(n, p + 2)
    # Use the given names, or make x1, x2 and so on.
    names = list(names) if names is not None else [f"x{j + 1}" for j in range(p)]
    # Add a column of ones for the intercept.
    D = np.column_stack([np.ones(n), xm])
    # Check whether the predictors are collinear.
    if np.linalg.matrix_rank(D) < p + 1:
        # If so, list the columns without any spread.
        const = [names[j] for j in range(p) if np.ptp(xm[:, j]) == 0]
        # Stop with an error naming the columns.
        raise PreconditionFailed("COLLINEAR", "The predictors are collinear (rank-deficient design): " + ", ".join(const or names), columns=const or names)
    # Fit the model by least squares.
    beta, *_ = np.linalg.lstsq(D, yv, rcond=None)
    # Work out the residuals.
    res = yv - D @ beta
    # Work out the error sum of squares and the total sum of squares.
    sse, sst = float(res @ res), float(np.sum((yv - yv.mean()) ** 2))
    # Work out the degrees of freedom.
    df = n - p - 1
    # Work out the error variance.
    s2 = sse / df
    # Break the matrix into parts, which avoids inverting it directly.
    q, rmat = np.linalg.qr(D)                           # (D'D)^-1 = R^-1 R^-T from the QR factors: no explicit inversion of D'D
    # Work out the inverse of the triangular part.
    rinv = np.linalg.solve(rmat, np.eye(p + 1))
    # Work out the standard error of each coefficient.
    se = np.sqrt(s2 * np.sum(rinv ** 2, axis=1))
    # Start an empty list of inflation factors.
    vif = []
    # Loop over each predictor.
    for j in range(p):
        # Take the other predictors.
        others = np.delete(xm, j, axis=1)
        # Check whether there is only one predictor.
        if p == 1:
            # If so, its inflation factor is 1.
            vif.append(1.0)
            # Move on to the next predictor.
            continue
        # Build the matrix of the other predictors.
        Dj = np.column_stack([np.ones(n), others])
        # Fit this predictor on the others.
        bj, *_ = np.linalg.lstsq(Dj, xm[:, j], rcond=None)
        # Work out the residuals of that fit.
        rj = xm[:, j] - Dj @ bj
        # Work out how well the others explain it.
        r2 = 1 - float(rj @ rj) / float(np.sum((xm[:, j] - xm[:, j].mean()) ** 2))
        # Add its variance inflation factor.
        vif.append(float(1 / (1 - r2)) if r2 < 1 else math.inf)
    # Start an empty list of coefficients.
    coef = []
    # Loop over the intercept and each predictor.
    for j, term in enumerate(["intercept"] + names):
        # Work out the t value.
        t = beta[j] / se[j] if se[j] > 0 else None
        # Add the term, estimate, standard error and t value.
        coef.append({"term": term, "estimate": float(beta[j]), "std_error": float(se[j]), "t": None if t is None else float(t),
                     # Add the p-value and the inflation factor.
                     "p_value": None if t is None else float(2 * stats.t.sf(abs(t), df)), "vif": None if j == 0 else vif[j - 1]})
    # Work out R squared.
    r2 = 1 - sse / sst if sst > 0 else None
    # Work out the F value.
    f = None if r2 is None or sse == 0 else ((sst - sse) / p) / (sse / df)
    # Return the counts, the coefficients, R squared, adjusted R squared and the error.
    return {"n": n, "p": p, "coefficients": coef, "r_squared": r2, "adj_r_squared": None if r2 is None else 1 - (1 - r2) * (n - 1) / df, "s_e": math.sqrt(s2),
            # Add the F value, its p-value and the condition number.
            "f": f, "f_p_value": None if f is None else float(stats.f.sf(f, p, df)), "condition_number": float(np.linalg.cond(D)),
            # Add a warning when any inflation factor is high.
            "collinearity_warning": bool(any(v > vif_threshold for v in vif)), "vif_threshold": vif_threshold}


# ------------------------------------------------------------------ 81 power and sample size

# Define a helper that works out the power of a t-test.
def _power_t(n: int, sigma: float, delta: float, alpha: float, design: str) -> float:
    # Work out the degrees of freedom.
    df = 2 * n - 2 if design == "two_sample" else n - 1
    # Work out the non-centrality value.
    d = delta / (sigma * math.sqrt(2 / n)) if design == "two_sample" else delta / (sigma / math.sqrt(n))
    # Work out the critical t value.
    tc = stats.t.ppf(1 - alpha / 2, df)
    # Return the chance of rejecting when the difference is real.
    return float(1 - stats.nct.cdf(tc, df, d) + stats.nct.cdf(-tc, df, d))


# Define a function that works out power and sample size.
def power_and_sample_size(design: str, sigma: float, delta: float, alpha: float = ALPHA, power: float = 0.8, n: int | None = None) -> dict:
    # Explain the designs and the method.
    """Two-sample (per group), one-sample and paired (sigma of differences) designs. Normal approximation n = k ((z_a/2 + z_b) sigma / delta)^2 with
    k = 2 (two-sample) or 1, rounded up; the exact size is the smallest n with noncentral-t power >= target (minimum 2). With `n` given, returns
    the power at that n. delta = 0, sigma <= 0 or power <= alpha -> ValueError."""
    # Check whether the design is not one of the allowed ones.
    if design not in ("two_sample", "one_sample", "paired"):
        # If so, stop with an error.
        raise ValueError("design must be two_sample, one_sample or paired")
    # Check whether any number is not finite.
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (sigma, delta, alpha, power)):
        # If so, stop with an error.
        raise BadArgument("sigma, delta, alpha and power must be finite numbers")
    # Check whether sigma, delta or alpha is not allowed.
    if not sigma > 0 or delta == 0 or not 0 < alpha < 1:
        # If so, stop with an error.
        raise BadArgument("sigma must be above 0, delta non-zero and alpha in (0, 1)")
    # Use the size of the difference.
    delta = abs(delta)
    # Check whether a sample size was given.
    if n is not None:
        # Check whether it is below 2.
        if n < 2:
            # If so, stop with an error.
            raise ValueError("n must be at least 2")
        # Return the power at that sample size.
        return {"power": _power_t(int(n), sigma, delta, alpha, design)}
    # Check whether the power is not between alpha and 1.
    if not alpha < power < 1:
        # If so, stop with an error.
        raise ValueError("power must be above alpha and below 1")
    # Choose the factor: 2 for two groups, otherwise 1.
    k = 2 if design == "two_sample" else 1
    # Look up the normal values for alpha and power.
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    # Work out the sample size from the normal approximation.
    raw = k * ((za + zb) * sigma / delta) ** 2
    # Round it up, with a minimum of 2.
    n_norm = max(2, math.ceil(raw - 1e-9))
    # Check whether the size is too large for an exact search.
    if n_norm > 100000:                                  # no exact search at this size: the normal-approximation size is returned with a note
        # If so, return the normal-approximation result.
        return {"n_per_group_raw": raw, "n_per_group_normal": n_norm, "n_per_group_exact": n_norm, "achieved_power": float(power),
                # Add the total size.
                "total_n": n_norm * (2 if design == "two_sample" else 1),
                # Add a note explaining this.
                "note": "above 100 000 per group: the normal-approximation size is reported (no exact search); check delta and sigma"}
    # Start the exact search a little below the approximate size.
    m = max(2, n_norm - 3)
    # Raise the size until the power is enough.
    while _power_t(m, sigma, delta, alpha, design) < power and m < 10 ** 6:
        # Add one.
        m += 1
    # Lower the size while the power is still enough.
    while m > 2 and _power_t(m - 1, sigma, delta, alpha, design) >= power:
        # Remove one.
        m -= 1
    # Return the raw size, the normal size, the exact size and the power reached.
    return {"n_per_group_raw": raw, "n_per_group_normal": n_norm, "n_per_group_exact": m, "achieved_power": _power_t(m, sigma, delta, alpha, design),
            # Add the total size and a note for very large sizes.
            "total_n": m * (2 if design == "two_sample" else 1), "note": "above 100 000" if m > 100000 else None}


# ------------------------------------------------------------------ 82 variance components

# Define a function that splits the variance into components.
def variance_components(levels: list[dict | list]) -> dict:
    # Explain the methods for balanced and unbalanced data.
    """Balanced designs by ANOVA estimators, unbalanced one-way by REML (statsmodels).
    One factor: pass groups as a list of arrays. Two-stage nested: pass {"nested": [[array per part] per lot]}.
    Negative estimates are clamped at 0 and flagged; df < 6 flags an imprecise component."""
    # Check whether a nested design was given.
    if levels and isinstance(levels[0], dict):
        # If so, take the lots.
        lots = levels[0]["nested"]
        # Count the lots and the parts in each.
        a, b = len(lots), len(lots[0])
        # Count the repeats in each part.
        n = len(lots[0][0])
        # Check whether the design is not balanced.
        if any(len(l) != b for l in lots) or any(len(p) != n for l in lots for p in l):
            # If so, stop with an error.
            raise InsufficientData(a, a, "two-stage nested components need a balanced design")
        # Check whether any factor has fewer than 2 levels.
        if a < 2 or b < 2 or n < 2:
            # If so, stop with an error.
            raise InsufficientData(min(a, b, n), 2, "each factor needs at least two levels")
        # Put the data into an array.
        arr = np.array([[np.asarray(p, dtype="float64") for p in l] for l in lots])
        # Work out the grand mean.
        g = arr.mean()
        # Work out the lot means and the part means.
        lm, pm = arr.mean(axis=(1, 2)), arr.mean(axis=2)
        # Work out the mean square between lots.
        ms_a = b * n * np.sum((lm - g) ** 2) / (a - 1)
        # Work out the mean square between parts.
        ms_b = n * np.sum((pm - lm[:, None]) ** 2) / (a * (b - 1))
        # Work out the mean square of the repeats.
        ms_e = np.sum((arr - pm[:, :, None]) ** 2) / (a * b * (n - 1))
        # Work out the raw variance components.
        raw = {"lot": (ms_a - ms_b) / (b * n), "part(lot)": (ms_b - ms_e) / n, "repeat": ms_e}
        # Work out their degrees of freedom.
        dfs = {"lot": a - 1, "part(lot)": a * (b - 1), "repeat": a * b * (n - 1)}
        # Save the mean squares.
        mss = {"lot": ms_a, "part(lot)": ms_b, "repeat": ms_e}
        # Name the method and mark the design as balanced.
        method, balanced = "anova", True
    # Otherwise (a one-factor design).
    else:
        # Check the values of each group.
        gs = [_x(v, 1) for v in levels]
        # Count the groups.
        a = len(gs)
        # Check whether there are fewer than 2 groups.
        if a < 2:
            # If so, stop with an error.
            raise InsufficientData(a, 2)
        # Collect the distinct group sizes.
        sizes = {len(v) for v in gs}
        # Check whether all groups have the same size.
        balanced = len(sizes) == 1
        # Check whether any group has fewer than 2 readings.
        if min(sizes) < 2:
            # If so, stop with an error.
            raise InsufficientData(min(sizes), 2, "each group needs at least two readings to estimate the within component")
        # Check whether the design is balanced.
        if balanced:
            # If so, take the group size.
            n = sizes.pop()
            # Work out the group means.
            m = np.array([v.mean() for v in gs])
            # Work out the grand mean.
            g = m.mean()
            # Work out the mean square between groups.
            ms_b = n * np.sum((m - g) ** 2) / (a - 1)
            # Work out the mean square within groups.
            ms_w = sum(np.sum((v - v.mean()) ** 2) for v in gs) / (a * (n - 1))
            # Work out the raw variance components.
            raw = {"between": (ms_b - ms_w) / n, "within": ms_w}
            # Work out their degrees of freedom.
            dfs = {"between": a - 1, "within": a * (n - 1)}
            # Save the mean squares.
            mss = {"between": ms_b, "within": ms_w}
            # Name the method "anova".
            method = "anova"
        # Otherwise (an unbalanced design).
        else:
            # Import pandas for the data table.
            import pandas as pd
            # Import the statsmodels formula tools.
            import statsmodels.formula.api as smf
            # Build a table of values and groups.
            df_ = pd.DataFrame({"y": np.concatenate(gs), "g": np.repeat(np.arange(a), [len(v) for v in gs])})
            # Fit the mixed model by REML.
            r = smf.mixedlm("y ~ 1", df_, groups=df_["g"]).fit(reml=True)
            # Take the between and within variances.
            raw = {"between": float(r.cov_re.iloc[0, 0]), "within": float(r.scale)}
            # Count all values.
            N = sum(len(v) for v in gs)
            # Work out the degrees of freedom.
            dfs = {"between": a - 1, "within": N - a}
            # Leave the mean squares empty.
            mss = {"between": None, "within": None}
            # Name the method "reml".
            method = "reml"
    # Clamp negative estimates at zero.
    comps = {k: max(0.0, float(v)) for k, v in raw.items()}
    # Work out the total variance.
    total = sum(comps.values())
    # Return whether it is balanced, the method and the total variance.
    return {"balanced": balanced, "method": method, "total_variance": total,
            # Add the list of components with their degrees of freedom, mean square and variance.
            "components": [{"source": k, "df": dfs[k], "mean_square": None if mss[k] is None else float(mss[k]), "variance": comps[k],
                            # Add each component's standard deviation and percentage contribution.
                            "std_dev": math.sqrt(comps[k]), "pct_contribution": 100 * comps[k] / total if total > 0 else 0.0,
                            # Add whether it was clamped at zero and whether it is imprecise.
                            "clamped_at_zero": bool(raw[k] < 0), "imprecise": bool(dfs[k] < 6)} for k in raw]}


# ------------------------------------------------------------------ 83 Pareto

# Define a function that builds a Pareto analysis (the biggest causes first).
def pareto_analysis(counts: dict, top: int = 10, threshold: float = 0.8) -> dict:
    # Explain the sorting, the "Other" group and the vital few.
    """Sort by value descending (ties by category name), share and cumulative %, categories beyond the top N merged into 'Other' (always last).
    vital_few = the leading categories up to the first cumulative share >= `threshold` (80 %). Total 0 -> empty rows."""
    # Turn the counts into decimal numbers keyed by text.
    items = {str(k): float(v) for k, v in counts.items()}
    # Check whether any value is negative.
    if any(v < 0 for v in items.values()):
        # If so, stop with an error.
        raise ValueError("values must be non-negative")
    # Work out the total.
    total = sum(items.values())
    # Check whether the total is zero.
    if total == 0:
        # If so, return an empty result.
        return {"total": 0.0, "rows": [], "vital_few": [], "empty": True}
    # Sort the categories by value, largest first.
    order = sorted(items.items(), key=lambda kv: (-kv[1], kv[0]))
    # Split them into the top ones and the rest.
    head, tail = order[:top], order[top:]
    # Build the rows for the top categories.
    rows = [{"category": k, "value": v, "is_other": False} for k, v in head]
    # Check whether there are more categories.
    if tail:
        # If so, add one "Other" row with their total.
        rows.append({"category": "Other", "value": sum(v for _, v in tail), "is_other": True})
    # Start the running total, the vital-few list and a flag.
    cum, vital, hit = 0.0, [], False
    # Loop over each row.
    for r in rows:
        # Work out its share of the total.
        r["pct"] = 100 * r["value"] / total
        # Add it to the running total.
        cum += r["value"]
        # Work out the cumulative share.
        r["cum_pct"] = 100 * cum / total
        # Check whether the threshold has not been reached and the row is not "Other".
        if not hit and not r["is_other"]:
            # If so, add the category to the vital few.
            vital.append(r["category"])
        # Check whether the threshold has now been reached.
        if r["cum_pct"] >= 100 * threshold - 1e-9:
            # If so, set the flag.
            hit = True
    # Return the total, the rows and the vital few.
    return {"total": total, "rows": rows, "vital_few": vital, "empty": False,
            # Add whether the "Other" row is larger than the top category.
            "other_larger_than_top": bool(tail and rows[-1]["value"] > rows[0]["value"])}
