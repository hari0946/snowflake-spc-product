# Describe this file: control chart maths for measurement data (means, ranges, individual values), with no database use.
"""Variables control charts (plotted statistic is a measurement mean or value). Pure, synchronous, float64, no I/O.

X-bar chart with R (chart type XBAR_R), constant subgroup size n (2 to 8 is the rational range):
  plotted point  xbar_j;   CL = x_dbar = sum xbar_j / k;   R_bar = sum R_j / k over the k baseline subgroups
  UCL = x_dbar + A2(n) R_bar;   LCL = x_dbar - A2(n) R_bar;   A2 = 3 / (d2(n) sqrt(n))
  chart sigma for the zone rules  sigma_xbar = R_bar / (d2(n) sqrt(n))      (so UCL = CL + 3 sigma_xbar)
  within sigma for capability     R_bar / d2(n)
"""
# Import dataclass, to make simple result classes that only hold values.
from dataclasses import dataclass

# Import numpy for fast number-array work.
import numpy as np
# Import pandas for grouping readings.
import pandas as pd

# Import the error types this file raises for bad or missing data.
from app.errors import BadArgument, InsufficientData, InvalidInput, PreconditionFailed, SlopeUndefined, ZeroVariance
# Import the SPC constants such as d2 and c4.
from app.spc import constants
# Import the helper functions that give chart constants for each subgroup size.
from app.spc.subgroups import a2_and_a3, b3_and_b4, c4_n, d2_n, d3_and_d4, d3_n, limits_for_variable_subgroup_sizes

# Set the number of baseline subgroups below which limits are only trial limits.
TRIAL_BELOW_K = 20           # fewer baseline subgroups than this: the limits are trial limits
# Set the subgroup size above which an X-bar/S chart is the better choice.
XBAR_S_ADVICE_ABOVE_N = 10   # above this n the X-bar/S chart is the better choice
# Set the largest subgroup size for which the constants table has values.
MAX_N = 25                   # the constants table ends here


# Make the next class a simple frozen (unchangeable) data holder.
@dataclass(frozen=True)
# Define the result of an X-bar chart with R.
class XbarRResult:
    # Store the subgroup size.
    n: int
    # Store the number of subgroups.
    k: int
    # Store the centre line, the grand mean.
    cl: float                # x double-bar
    # Store the average range.
    rbar: float
    # Store the A2 constant.
    a2: float
    # Store the upper control limit.
    ucl: float
    # Store the lower control limit.
    lcl: float
    # Store the sigma used by the zone rules.
    sigma_xbar: float        # R_bar / (d2 sqrt(n)): the sigma the zone rules use
    # Store the short-term sigma used for capability.
    sigma_within: float      # R_bar / d2: short-term sigma for capability
    # Store whether these are only trial limits.
    is_trial: bool           # k < 20
    # Store whether an X-bar/S chart is advised instead.
    use_xbar_s_advised: bool # n > 10


# Define a function that checks all subgroups have the same size and returns it.
def check_constant_size(sizes) -> int:
    # Describe the function and the three errors.
    """The common subgroup size, or raise: unequal sizes -> 409 UNEQUAL_SUBGROUP_SIZE (use the variable-n chart);
    n = 1 -> 400 (an individuals chart needs I-MR); n above 25 -> 400 (no constants; use X-bar/S)."""
    # Turn the sizes into an array of whole numbers.
    s = np.asarray(sizes, dtype="int64")
    # Check whether there are no sizes.
    if len(s) == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Check whether any size differs from the first.
    if np.any(s != s[0]):
        # If so, stop with a "conflict" error.
        raise PreconditionFailed("UNEQUAL_SUBGROUP_SIZE",
                                 # Add the advice to use the variable-size chart.
                                 "The subgroups do not all have the same size; use the variable-n chart XBAR_S_VARIABLE")
    # Take the common size.
    n = int(s[0])
    # Check whether the size is below 2.
    if n < 2:
        # If so, stop and advise the individuals chart.
        raise InvalidInput("Subgroups of one reading cannot form an X-bar/R chart; use the individuals chart I_MR")
    # Check whether the size is above the allowed maximum.
    if n > MAX_N:
        # If so, stop and advise the X-bar/S chart.
        raise InvalidInput(f"Subgroup size {n} is above {MAX_N}: the range constants end there; use the X-bar/S chart")
    # Return the common size.
    return n


# Define a function that works out the limits of the X-bar chart with R.
def x_bar_chart_with_r(xbar, r, n) -> XbarRResult:
    # Describe the inputs and the zero-range error.
    """Limits of the X-bar chart with R from the k baseline subgroups: their means xbar_j, ranges R_j and sizes n_j
    (all equal). R_bar = 0 raises ZeroVariance (no limits). Not rounded."""
    # Turn the subgroup means into an array.
    x = np.asarray(xbar, dtype="float64")
    # Turn the ranges into an array.
    rg = np.asarray(r, dtype="float64")
    # Check whether the shapes of the inputs do not match.
    if x.ndim != 1 or x.shape != rg.shape or np.asarray(n).shape != x.shape:
        # If so, stop with an error.
        raise ValueError("xbar, r and n must be 1-D with the same length")
    # Check whether any value is not finite or a range is negative.
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(rg)) and np.all(rg >= 0)):
        # If so, stop with an error.
        raise ValueError("xbar and r must be finite and r >= 0")
    # Check the subgroup size.
    size = check_constant_size(n)
    # Count the subgroups.
    k = len(x)
    # Work out the average range.
    rbar = float(np.mean(rg))
    # Check whether the average range is zero.
    if rbar == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("Every subgroup range is 0, so no limits can be set (check the gauge resolution)")
    # Work out the centre line as the average of the subgroup means.
    cl = float(np.mean(x))
    # Look up the A2 constant.
    a2 = a2_and_a3(size)[0]
    # Work out the distance from the centre line to each limit.
    half = a2 * rbar
    # Look up the d2 constant.
    d2 = d2_n(size)
    # Return the result with the centre line, the limits and the two sigmas.
    return XbarRResult(size, k, cl, rbar, a2, cl + half, cl - half, rbar / (d2 * float(np.sqrt(size))), rbar / d2,
                       # Add whether the limits are only trial limits and whether X-bar/S is advised.
                       k < TRIAL_BELOW_K, size > XBAR_S_ADVICE_ABOVE_N)


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of an X-bar chart with S.
class XbarSResult:
    # Store whether the limits are different for each point.
    per_point: bool          # unequal sizes: pooled per-point limits
    # Store the common subgroup size, empty when sizes differ.
    n: int | None            # common size (None when unequal)
    # Store the number of subgroups.
    k: int
    # Store the centre line.
    cl: float
    # Store the average standard deviation.
    sbar: float | None       # None for the pooled form
    # Store the A3 constant.
    a3: float | None
    # Store the upper control limit.
    ucl: float               # equal n: CL + A3 S_bar; pooled: CL + 3 sigma / sqrt(mean n)
    # Store the lower control limit.
    lcl: float
    # Store the sigma of the chart.
    sigma: float             # equal n: sigma_xbar = S_bar / (c4 sqrt(n)); pooled: within sigma s_p / c4(d)
    # Store the short-term sigma.
    sigma_within: float      # equal n: S_bar / c4(n)
    # Store the name of the sigma method.
    sigma_method: str        # 'sbar' | 'pooled_s_variable'
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that works out the limits of the X-bar chart with S.
def x_bar_chart_with_s(xbar, s, n) -> XbarSResult:
    # Describe the formulas for equal and unequal subgroup sizes.
    """Limits of the X-bar chart with S from the k baseline subgroups: means xbar_j, standard deviations s_j, sizes n_j.
    Equal n (>= 2): CL = x_dbar, S_bar = mean s_j, UCL/LCL = CL +/- A3(n) S_bar, A3 = 3 / (c4(n) sqrt(n)),
    sigma_xbar = S_bar / (c4(n) sqrt(n)), within sigma = S_bar / c4(n). Unequal n: the pooled per-point form
    (limits_for_variable_subgroup_sizes): sigma = s_p / c4(d), limits CL +/- 3 sigma / sqrt(n_i). Every subgroup of one
    reading (n = 1) raises InvalidInput; S_bar = 0 raises ZeroVariance. Not rounded."""
    # Turn the subgroup means into an array.
    x = np.asarray(xbar, dtype="float64")
    # Turn the sizes into an array of whole numbers.
    sizes = np.asarray(n, dtype="int64")
    # Turn the standard deviations into an array, with missing ones as not-a-number.
    sd = np.asarray([np.nan if v is None else v for v in s], dtype="float64")
    # Check whether the shapes of the inputs do not match.
    if x.ndim != 1 or not (x.shape == sizes.shape == sd.shape):
        # If so, stop with an error.
        raise ValueError("xbar, s and n must be 1-D with the same length")
    # Check whether there are no subgroups.
    if len(x) == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Check whether every subgroup has just one reading.
    if np.all(sizes == 1):
        # If so, stop and advise the individuals chart.
        raise InvalidInput("Subgroups of one reading cannot form an X-bar/S chart; use the individuals chart I_MR")
    # Count the subgroups.
    k = len(x)
    # Check whether the sizes are not all equal.
    if np.any(sizes != sizes[0]):
        # If so, work out the pooled limits for different sizes.
        v = limits_for_variable_subgroup_sizes(sizes, x, sd)
        # Work out the distance from the centre line to the limit.
        half = 3.0 * v.sigma / float(np.sqrt(np.mean(sizes)))
        # Return the pooled-sigma result.
        return XbarSResult(True, None, k, v.cl, None, None, v.cl + half, v.cl - half, v.sigma, v.sigma, "pooled_s_variable",
                           # Add whether the limits are only trial limits.
                           k < TRIAL_BELOW_K)
    # Take the common subgroup size.
    size = int(sizes[0])
    # Check whether any value is not finite or a standard deviation is negative.
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(sd)) and np.all(sd >= 0)):
        # If so, stop with an error.
        raise ValueError("xbar and s must be finite and s >= 0")
    # Work out the average standard deviation.
    sbar = float(np.mean(sd))
    # Check whether it is zero.
    if sbar == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("Every subgroup standard deviation is 0, so no limits can be set (check the gauge resolution)")
    # Look up the c4 constant.
    c4 = c4_n(size)
    # Look up A3, or work it out for sizes beyond the table.
    a3 = a2_and_a3(size)[1] if size <= MAX_N else 3.0 / (c4 * float(np.sqrt(size)))
    # Work out the centre line.
    cl = float(np.mean(x))
    # Return the result with the centre line, A3 and the limits.
    return XbarSResult(False, size, k, cl, sbar, a3, cl + a3 * sbar, cl - a3 * sbar, sbar / (c4 * float(np.sqrt(size))),
                       # Add the within sigma, the method name and whether the limits are only trial limits.
                       sbar / c4, "sbar", k < TRIAL_BELOW_K)


# List the allowed methods for the between-subgroup sigma, the default first.
BETWEEN_METHODS = ("mr_of_means", "overall_of_means")   # default first
# Set the smallest number of subgroups needed for between-subgroup limits.
MIN_BETWEEN_SUBGROUPS = 3
# Set the ratio below which standard limits are called adequate.
ADEQUATE_BELOW_RATIO = 1.2
# Set the difference above which the two methods are said to differ.
METHODS_DIFFER_ABOVE = 0.20


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the between-subgroup limits.
class BetweenResult:
    # Store the number of subgroups.
    k: int
    # Store the centre line.
    cl: float                # mean of the subgroup means
    # Store the sigma of the chosen method.
    sigma: float             # sigma of the chosen method (sigma of a subgroup mean)
    # Store the name of the method.
    sigma_method: str        # 'mr_of_means' | 'overall_of_means'
    # Store the upper control limit.
    ucl: float
    # Store the lower control limit.
    lcl: float
    # Store the sigma from the moving range of the means.
    sigma_mr: float          # MR_bar(xbar) / d2(2)
    # Store the sigma from the standard deviation of the means.
    sigma_overall: float     # s(xbar), sample standard deviation of the subgroup means
    # Store the within-subgroup noise of a subgroup mean.
    sigma_within_xbar: float | None   # pooled within sigma / sqrt(n): what a subgroup mean varies by within-subgroup noise alone
    # Store the ratio of the between-subgroup sigma to the within one.
    ratio_between_to_within: float | None   # sigma_mr / sigma_within_xbar
    # Store whether the standard limits are adequate.
    standard_limits_adequate: bool          # ratio < 1.2
    # Store whether the two methods give clearly different sigmas.
    methods_differ: bool                    # |sigma_overall - sigma_mr| / sigma_mr > 20 %
    # Store whether these are only trial limits.
    is_trial: bool
    # Store the reason when the ratio is missing.
    ratio_reason_code: str | None = None    # why the ratio is null: UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA (the limits are still returned)


# Define a function that works out X-bar limits from the movement between subgroups.
def x_bar_chart_with_between_subgroup_limits(xbar, s, n, sigma_method: str = "mr_of_means", r=None) -> BetweenResult:
    # Describe the two methods and the ratio.
    """X-bar chart limits from the movement BETWEEN subgroups: the baseline subgroup means are treated as individual values.
    'mr_of_means' (default): sigma = MR_bar(xbar) / d2(2), d2(2) = 1.128379.  'overall_of_means': sigma = s(xbar), the sample
    standard deviation of the means (inflated by the very shifts the chart should detect). Limits CL +/- 3 sigma, CL = mean of
    the means. ratio_between_to_within = (MR_bar(xbar)/d2(2)) / (s_p / c4(d) / sqrt(n)), with s_p the pooled within standard
    deviation and d = sum(n_i - 1) + 1. When the subgroup ranges `r` are given and the size is constant between 2 and 8 the within
    sigma is R_bar / d2(n) instead (the product's within-sigma rule); None when there is no within estimate (every n = 1), the sizes are unequal, or it is 0.
    Fewer than 3 subgroups raises InsufficientData(k, 3); all means equal raises ZeroVariance. Not rounded."""
    # Check whether the method is not one of the allowed ones.
    if sigma_method not in BETWEEN_METHODS:
        # If so, stop with an error.
        raise BadArgument(f"sigma_method must be one of {BETWEEN_METHODS}, got {sigma_method!r}")
    # Turn the subgroup means into an array.
    x = np.asarray(xbar, dtype="float64")
    # Turn the sizes into an array of whole numbers.
    sizes = np.asarray(n, dtype="int64")
    # Turn the standard deviations into an array, with missing ones as not-a-number.
    sd = np.asarray([np.nan if v is None else v for v in s], dtype="float64")
    # Check whether the shapes of the inputs do not match.
    if x.ndim != 1 or not (x.shape == sizes.shape == sd.shape):
        # If so, stop with an error.
        raise ValueError("xbar, s and n must be 1-D with the same length")
    # Count the subgroups.
    k = len(x)
    # Check whether there are too few subgroups.
    if k < MIN_BETWEEN_SUBGROUPS:
        # If so, stop because there is too little data.
        raise InsufficientData(k, MIN_BETWEEN_SUBGROUPS)
    # Check whether any mean is not finite or a size is below 1.
    if not np.all(np.isfinite(x)) or np.any(sizes < 1):
        # If so, stop with an error.
        raise ValueError("xbar must be finite and n >= 1")
    # Work out sigma from the moving range of the means.
    sigma_mr = float(np.mean(np.abs(np.diff(x))) / constants.d2(2))
    # Work out sigma as the standard deviation of the means.
    sigma_overall = float(np.std(x, ddof=1))
    # Check whether the moving range sigma is zero.
    if sigma_mr == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("All subgroup means are equal, so no between-subgroup limits can be set")
    # Pick the sigma of the chosen method.
    sigma = sigma_mr if sigma_method == "mr_of_means" else sigma_overall
    # Work out the centre line.
    cl = float(np.mean(x))

    # Find the subgroups with at least 2 readings.
    many = sizes >= 2
    # Work out their total degrees of freedom.
    dof = int(np.sum(sizes[many] - 1))
    # Start with no within-subgroup estimate.
    within_xbar = None
    # Check whether the sizes are equal and the data is usable.
    if dof >= 1 and np.all(sizes == sizes[0]) and np.all(np.isfinite(sd[many])):
        # If so, work out the pooled standard deviation.
        s_p = float(np.sqrt(np.sum((sizes[many] - 1) * sd[many] ** 2) / dof))
        # Work out the within-subgroup noise of a mean.
        within_xbar = s_p / c4_n(dof + 1) / float(np.sqrt(sizes[0]))
    # Check whether the ranges were given and the size is between 2 and 8.
    if r is not None and np.all(sizes == sizes[0]) and 2 <= sizes[0] <= 8:
        # If so, turn the ranges into an array.
        rr = np.asarray(r, dtype="float64")
        # Check whether the ranges are usable.
        if rr.shape == x.shape and np.all(np.isfinite(rr)) and float(np.mean(rr)) > 0:
            # If so, work out the within-subgroup noise from the average range instead.
            within_xbar = float(np.mean(rr)) / constants.d2(int(sizes[0])) / float(np.sqrt(sizes[0]))
    # Work out the ratio of between to within, if there is a within estimate.
    ratio = sigma_mr / within_xbar if within_xbar else None
    # Start with no reason.
    reason = None
    # Check whether the ratio is missing.
    if ratio is None:
        # If so, choose the reason: unequal sizes, too little data, or zero variance.
        reason = ("UNEQUAL_N" if np.any(sizes != sizes[0]) else "INSUFFICIENT_DATA" if dof < 1
                  # Finish choosing the reason.
                  else "ZERO_VARIANCE")
    # Return the result with the centre line, the limits and the two sigmas.
    return BetweenResult(k, cl, sigma, sigma_method, cl + 3.0 * sigma, cl - 3.0 * sigma, sigma_mr, sigma_overall,
                         # Add the within value, the ratio and whether the standard limits are adequate.
                         within_xbar, ratio, ratio is not None and ratio < ADEQUATE_BELOW_RATIO,
                         # Add whether the methods differ, whether the limits are trial, and the reason.
                         abs(sigma_overall - sigma_mr) / sigma_mr > METHODS_DIFFER_ABOVE, k < TRIAL_BELOW_K, reason)


# Set the share of zero ranges above which the resolution is called too coarse.
RESOLUTION_ZERO_SHARE = 0.25
# Set the smallest number of different range values needed.
RESOLUTION_MIN_DISTINCT = 4


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of an R chart.
class RChartResult:
    # Store the number of subgroups that have a range.
    k: int                          # subgroups with a range (n >= 2)
    # Store the common size, empty when sizes differ.
    n: int | None                   # common size, None when the sizes differ
    # Store the average range.
    rbar: float | None              # mean range when sigma was estimated from the data, else None
    # Store the sigma, kept fixed for every point.
    sigma: float                    # sigma hat = R_bar / d2(n): held fixed for every point
    # Store, for each subgroup, whether it has a range.
    valid: list[bool]               # per input subgroup: has a range (n >= 2)
    # Store the centre line of each subgroup.
    cl: list[float]                 # per input subgroup: d2(n_i) sigma
    # Store the upper limit of each subgroup.
    ucl: list[float]                # D4(n_i) cl_i
    # Store the lower limit of each subgroup.
    lcl: list[float]                # D3(n_i) cl_i
    # Store whether each lower limit is only a floor of zero.
    lcl_is_clamped: list[bool]      # D3 = 0 is a floor, not a statistical limit: no low-side signal
    # Store the upper zone lines.
    zone_upper: list[list[float]]   # rows c = 1, 2: cl_i + c d3(n_i) cl_i / d2(n_i)
    # Store the lower zone lines.
    zone_lower: list[list[float]]
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that works out the limits of the R chart.
def r_chart(ranges, sizes, sigma_hat: float | None = None) -> RChartResult:
    # Describe the formulas, the fixed sigma and the errors.
    """R chart limits. Plotted point R_j = max - min. With sigma_hat None the baseline fixes it: constant n required,
    R_bar = mean R_j, sigma hat = R_bar / d2(n); CL = R_bar, UCL = D4(n) R_bar, LCL = D3(n) R_bar (D3 = max(0, 1 - 3 d3/d2): 0
    for n <= 6, so the LCL is a clamped floor). With a given sigma_hat (frozen) each subgroup of size n_i has its own
    CL_i = d2(n_i) sigma_hat, UCL_i = D4(n_i) CL_i, LCL_i = D3(n_i) CL_i, so unequal sizes get per-point limits with sigma fixed.
    Zone lines at CL +/- c d3(n) CL / d2(n), c = 1, 2. A subgroup of one reading has no range and is skipped. All subgroups
    of one reading raise InvalidInput; R_bar = 0 raises ZeroVariance (no limits). Not rounded."""
    # Turn the ranges into an array.
    r = np.asarray(ranges, dtype="float64")
    # Turn the sizes into an array of whole numbers.
    sz = np.asarray(sizes, dtype="int64")
    # Check whether the shapes do not match.
    if r.ndim != 1 or r.shape != sz.shape:
        # If so, stop with an error.
        raise ValueError("ranges and sizes must be 1-D with the same length")
    # Check whether there are no subgroups.
    if len(sz) == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Mark the subgroups that have at least 2 readings and a finite range.
    valid = (sz >= 2) & np.isfinite(r)
    # Check whether none are valid.
    if not valid.any():
        # If every subgroup has one reading, then.
        if np.all(sz == 1):
            # Stop and advise the individuals chart.
            raise InvalidInput("Subgroups of one reading have no range; use the individuals chart I_MR")
        # Otherwise, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Check whether any range is negative.
    if np.any(r[valid] < 0):
        # If so, stop with an error.
        raise ValueError("ranges must be >= 0")
    # Start with no average range.
    rbar = None
    # Check whether no fixed sigma was given.
    if sigma_hat is None:
        # If so, check the common size of the subgroups.
        n = check_constant_size(sz[valid]) if not np.any(sz == 1) else check_constant_size(sz)
        # Work out the average range.
        rbar = float(np.mean(r[valid]))
        # Check whether it is zero.
        if rbar == 0.0:
            # If so, stop because no limits can be set.
            raise ZeroVariance("Every subgroup range is 0, so no limits can be set (check the gauge resolution)")
        # Work out sigma from the average range.
        sigma = rbar / d2_n(n)
    # Otherwise, a fixed sigma was given.
    else:
        # Check whether it is not a finite positive number.
        if not (np.isfinite(sigma_hat) and sigma_hat > 0):
            # If so, stop with an error.
            raise ValueError("sigma_hat must be finite and > 0")
        # Use the given sigma.
        sigma = float(sigma_hat)
        # Take the common size if there is one.
        n = int(sz[valid][0]) if np.all(sz[valid] == sz[valid][0]) else None
    # Start empty lists for the centre lines, the limits and the clamp flags.
    cl, ucl, lcl, clamp = [], [], [], []
    # Start empty lists for the zone lines.
    zu, zl = [[], []], [[], []]
    # Loop over each subgroup size with its validity.
    for size, ok in zip(sz.tolist(), valid.tolist()):
        # Check whether the subgroup has no range.
        if not ok:
            # If so, loop over the lists.
            for lst in (cl, ucl, lcl):
                # Add a not-a-number placeholder to each.
                lst.append(float("nan"))
            # Mark the lower limit as not clamped.
            clamp.append(False)
            # Loop over the two zones.
            for c in range(2):
                # Add placeholders to the upper and lower zone lines.
                zu[c].append(float("nan")); zl[c].append(float("nan"))
            # Move on to the next subgroup.
            continue
        # Work out the centre line of this subgroup.
        c_l = d2_n(size) * sigma
        # Look up the D3 and D4 constants.
        d3, d4, clamped = d3_and_d4(size)
        # Add the centre line, the limits and the clamp flag.
        cl.append(c_l); ucl.append(d4 * c_l); lcl.append(d3 * c_l); clamp.append(clamped)
        # Loop over the two zones.
        for c in (1, 2):
            # Work out the distance of the zone line from the centre line.
            half = c * d3_n(size) / d2_n(size) * c_l
            # Add the upper and lower zone lines.
            zu[c - 1].append(c_l + half); zl[c - 1].append(c_l - half)
    # Count the valid subgroups.
    k = int(valid.sum())
    # Return the result with all the limits and zone lines.
    return RChartResult(k, n, rbar, sigma, valid.tolist(), cl, ucl, lcl, clamp, zu, zl, k < TRIAL_BELOW_K)


# Define a function that says whether the gauge resolution is too coarse for the R chart.
def inadequate_resolution(ranges) -> bool:
    # Describe the two conditions.
    """More than 25 % of the subgroup ranges are 0, or fewer than 4 distinct range values: the gauge cannot resolve the
    spread well enough for the R chart."""
    # Keep the finite ranges.
    r = np.asarray([v for v in ranges if v is not None and np.isfinite(v)], dtype="float64")
    # Check whether there are none.
    if len(r) == 0:
        # If so, return false.
        return False
    # Return true if too many ranges are zero or too few different values exist.
    return bool(np.mean(r == 0.0) > RESOLUTION_ZERO_SHARE or len(np.unique(r)) < RESOLUTION_MIN_DISTINCT)


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of an S chart.
class SChartResult:
    # Store the number of subgroups that have a standard deviation.
    k: int                          # subgroups with a standard deviation (n >= 2)
    # Store the common size, empty when sizes differ.
    n: int | None                   # common size, None when the sizes differ
    # Store the average standard deviation.
    sbar: float | None              # mean standard deviation (equal n, estimated from the data), else None
    # Store the sigma, kept fixed for every point.
    sigma: float                    # sigma hat held fixed: S_bar / c4(n), or the pooled s_p / c4(d) for unequal n
    # Store, for each subgroup, whether it has a standard deviation.
    valid: list[bool]
    # Store the centre line of each subgroup.
    cl: list[float]                 # c4(n_i) sigma hat
    # Store the upper limit of each subgroup.
    ucl: list[float]                # B4(n_i) cl_i = (c4 + 3 sqrt(1 - c4^2)) sigma hat
    # Store the lower limit of each subgroup.
    lcl: list[float]                # B3(n_i) cl_i
    # Store whether each lower limit is only a floor of zero.
    lcl_is_clamped: list[bool]
    # Store the sigma of S used for the zone lines.
    sigma_s: list[float]            # sigma of S for zone lines: cl_i sqrt(1 - c4^2) / c4
    # Store the upper zone lines.
    zone_upper: list[list[float]]   # rows c = 1, 2: cl_i + c sigma_s_i
    # Store the lower zone lines.
    zone_lower: list[list[float]]
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that works out the limits of the S chart.
def s_chart(spreads, sizes, sigma_hat: float | None = None) -> SChartResult:
    # Describe the formulas, the pooled sigma and the errors.
    """S chart limits. Plotted point S_j. Equal n, sigma_hat None: CL = S_bar, UCL = B4(n) S_bar, LCL = B3(n) S_bar,
    B4 = 1 + 3 sqrt(1 - c4^2)/c4, B3 = max(0, 1 - 3 sqrt(1 - c4^2)/c4) (0 for n <= 5: a clamped floor), sigma hat = S_bar/c4.
    Unequal n (or a given sigma_hat): per point CL_i = c4(n_i) sigma hat and limits (c4(n_i) +/- 3 sqrt(1 - c4(n_i)^2)) sigma hat,
    sigma hat pooled s_p / c4(d) from the baseline (or the frozen one). Zone lines at CL_i +/- c sigma_S_i, c = 1, 2. A subgroup
    of one reading has no S and is skipped; all of them raise InvalidInput; S_bar = 0 raises ZeroVariance. Not rounded."""
    # Turn the standard deviations into an array.
    sd = np.asarray(spreads, dtype="float64")
    # Turn the sizes into an array of whole numbers.
    sz = np.asarray(sizes, dtype="int64")
    # Check whether the shapes do not match.
    if sd.ndim != 1 or sd.shape != sz.shape:
        # If so, stop with an error.
        raise ValueError("spreads and sizes must be 1-D with the same length")
    # Check whether there are no subgroups.
    if len(sz) == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Mark the subgroups that have at least 2 readings and a finite standard deviation.
    valid = (sz >= 2) & np.isfinite(sd)
    # Check whether none are valid.
    if not valid.any():
        # If every subgroup has one reading, then.
        if np.all(sz == 1):
            # Stop and advise the individuals chart.
            raise InvalidInput("Subgroups of one reading have no standard deviation; use the individuals chart I_MR")
        # Otherwise, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Check whether any standard deviation is negative.
    if np.any(sd[valid] < 0):
        # If so, stop with an error.
        raise ValueError("standard deviations must be >= 0")
    # Start with no average standard deviation.
    sbar = None
    # Check whether no fixed sigma was given.
    if sigma_hat is None:
        # Take the sizes of the valid subgroups.
        vs = sz[valid]
        # Check whether they are all equal.
        if np.all(vs == vs[0]):
            # If so, take the common size.
            n = int(vs[0])
            # Work out the average standard deviation.
            sbar = float(np.mean(sd[valid]))
            # Check whether it is zero.
            if sbar == 0.0:
                # If so, stop because no limits can be set.
                raise ZeroVariance("Every subgroup standard deviation is 0, so no limits can be set (check the resolution)")
            # Work out sigma from the average standard deviation.
            sigma = sbar / c4_n(n)
        # Otherwise, the sizes are unequal.
        else:
            # There is no common size.
            n = None
            # Work out a pooled sigma from all the subgroups.
            sigma = limits_for_variable_subgroup_sizes(vs, np.zeros(len(vs)), sd[valid]).sigma     # pooled; ZeroVariance if 0
    # Otherwise, a fixed sigma was given.
    else:
        # Check whether it is not a finite positive number.
        if not (np.isfinite(sigma_hat) and sigma_hat > 0):
            # If so, stop with an error.
            raise ValueError("sigma_hat must be finite and > 0")
        # Use the given sigma.
        sigma = float(sigma_hat)
        # Take the common size if there is one.
        n = int(sz[valid][0]) if np.all(sz[valid] == sz[valid][0]) else None
    # Make a not-a-number value for the placeholders.
    nan = float("nan")
    # Start empty lists for the centre lines, the limits, the clamp flags and the sigmas.
    cl, ucl, lcl, clamp, sig_s = [], [], [], [], []
    # Start empty lists for the zone lines.
    zu, zl = [[], []], [[], []]
    # Loop over each subgroup size with its validity.
    for size, ok in zip(sz.tolist(), valid.tolist()):
        # Check whether the subgroup has no standard deviation.
        if not ok:
            # If so, loop over the lists.
            for lst in (cl, ucl, lcl, sig_s):
                # Add a not-a-number placeholder to each.
                lst.append(nan)
            # Mark the lower limit as not clamped.
            clamp.append(False)
            # Loop over the two zones.
            for c in range(2):
                # Add placeholders to the upper and lower zone lines.
                zu[c].append(nan); zl[c].append(nan)
            # Move on to the next subgroup.
            continue
        # Look up the c4 constant of this size.
        c4 = c4_n(size)
        # Work out the centre line of this subgroup.
        c_l = c4 * sigma
        # Look up the B3 and B4 constants.
        b3, b4, clamped = b3_and_b4(size)
        # Work out the sigma of S for this subgroup.
        ss = c_l * float(np.sqrt((1.0 - c4) * (1.0 + c4))) / c4
        # Add the centre line, the limits, the clamp flag and the sigma.
        cl.append(c_l); ucl.append(b4 * c_l); lcl.append(b3 * c_l); clamp.append(clamped); sig_s.append(ss)
        # Loop over the two zones.
        for c in (1, 2):
            # Add the upper and lower zone lines.
            zu[c - 1].append(c_l + c * ss); zl[c - 1].append(c_l - c * ss)
    # Count the valid subgroups.
    k = int(valid.sum())
    # Return the result with all the limits and zone lines.
    return SChartResult(k, n, sbar, sigma, valid.tolist(), cl, ucl, lcl, clamp, sig_s, zu, zl, k < TRIAL_BELOW_K)


# Set the probability used for the variance chart limits.
S2_ALPHA = 0.0027


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of a variance chart.
class S2Result:
    # Store the number of subgroups.
    k: int
    # Store the common size, empty when sizes differ.
    n: int | None            # common size, None when the sizes differ
    # Store the centre line, the pooled variance.
    cl: float                # pooled variance
    # Store the probability used.
    alpha: float
    # Store the degrees of freedom.
    df: float                # n - 1 (mean n - 1 when the sizes differ)
    # Store the upper limit.
    ucl: float               # limits at that df
    # Store the lower limit.
    lcl: float
    # Store the sigma, the square root of the pooled variance.
    sigma: float             # sqrt(pooled variance)
    # Store, for each subgroup, whether it has a variance.
    valid: list[bool]
    # Store the upper limit of each subgroup.
    point_ucl: list[float]   # per subgroup, from its own df = n_i - 1
    # Store the lower limit of each subgroup.
    point_lcl: list[float]
    # Store whether these are only trial limits.
    is_trial: bool
    # Store the reason when the limits are missing.
    reason_code: str | None = None   # QUANTILE_UNDEFINED when a chi-square quantile is not finite: the limits are then null


# Define a function that works out the limits of the variance chart.
def s2_variance_chart(variances, sizes, alpha: float | None = None) -> S2Result:
    # Describe the formulas and the errors.
    """S^2 chart with probability limits. Plotted point S_j^2. CL = the pooled variance sum (n_i - 1) s_i^2 / sum (n_i - 1)
    (= the mean of the variances when n is equal). With df = n - 1: UCL = CL chi2(1 - alpha/2; df) / df and
    LCL = CL chi2(alpha/2; df) / df (lower-tail quantiles, scipy.stats.chi2.ppf), alpha = 0.0027. Each subgroup uses its own
    df. The LCL is strictly positive, so low-side signals are possible. A subgroup of one reading has no variance and is
    skipped; all of them raise InvalidInput; CL = 0 raises ZeroVariance. Not rounded."""
    # Import the chi-square distribution.
    from scipy.stats import chi2
    # Check whether no probability was given.
    if alpha is None:
        # If so, import the setting that holds it.
        from app.appconfig import get_s2_alpha
        # Read the probability from the settings.
        alpha = get_s2_alpha()                                  # configuration, validated 0 < alpha < 1
    # Turn the variances into an array.
    v = np.asarray(variances, dtype="float64")
    # Turn the sizes into an array of whole numbers.
    sz = np.asarray(sizes, dtype="int64")
    # Check whether the shapes do not match.
    if v.ndim != 1 or v.shape != sz.shape:
        # If so, stop with an error.
        raise ValueError("variances and sizes must be 1-D with the same length")
    # Check whether the probability is not strictly between 0 and 1.
    if not 0.0 < alpha < 1.0:
        # If so, stop with an error.
        raise BadArgument("alpha must be strictly between 0 and 1")
    # Check whether there are no subgroups.
    if len(sz) == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Mark the subgroups that have at least 2 readings and a finite variance.
    valid = (sz >= 2) & np.isfinite(v)
    # Check whether none are valid.
    if not valid.any():
        # If every subgroup has one reading, then.
        if np.all(sz == 1):
            # Stop and advise the individuals chart.
            raise InvalidInput("Subgroups of one reading have no variance; use the individuals chart I_MR")
        # Otherwise, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Check whether any variance is negative.
    if np.any(v[valid] < 0):
        # If so, stop with an error.
        raise ValueError("variances must be >= 0")
    # Work out the degrees of freedom of each valid subgroup.
    dof_i = (sz[valid] - 1).astype("float64")
    # Work out the centre line, the pooled variance.
    cl = float(np.sum(dof_i * v[valid]) / np.sum(dof_i))
    # Check whether it is zero.
    if cl == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("Every subgroup variance is 0, so no limits can be set (check the gauge resolution)")
    # Work out the two probabilities for the lower and upper limits.
    lo_q, hi_q = alpha / 2.0, 1.0 - alpha / 2.0

    # Define a helper that works out the upper and lower limits for a degrees of freedom.
    def band(df):
        # Turn the degrees of freedom into an array.
        df = np.asarray(df, dtype="float64")
        # Return the upper and lower limits from the chi-square distribution.
        return cl * chi2.ppf(hi_q, df) / df, cl * chi2.ppf(lo_q, df) / df

    # Take the common size if there is one.
    n = int(sz[valid][0]) if np.all(sz[valid] == sz[valid][0]) else None
    # Work out the degrees of freedom of the chart.
    df = float(n - 1) if n is not None else float(np.mean(sz[valid]) - 1.0)
    # Ignore number warnings in the next lines.
    with np.errstate(all="ignore"):
        # Work out the upper and lower limits.
        ucl, lcl = band(df)
        # Make empty arrays for each subgroup's limits.
        pu = np.full(len(sz), np.nan); pl = np.full(len(sz), np.nan)
        # Fill in the limits of each valid subgroup from its own degrees of freedom.
        pu[valid], pl[valid] = band(sz[valid] - 1)
    # Count the valid subgroups.
    k = int(valid.sum())
    # Check whether either limit is not finite.
    if not (np.isfinite(ucl) and np.isfinite(lcl)):              # a non-finite quantile never reaches the client
        # If so, return a result with no limits and a reason.
        return S2Result(k, n, cl, alpha, df, None, None, float(np.sqrt(cl)), valid.tolist(), [None] * len(sz), [None] * len(sz),
                        # Add whether the limits are only trial limits and the reason.
                        k < TRIAL_BELOW_K, "QUANTILE_UNDEFINED")
    # Check that the limits are in the right order.
    if not (0.0 <= lcl < cl < ucl):                              # post-calculation assertion: a controlled internal error, never odd limits
        # If not, import the error type.
        from app.errors import LimitsInconsistent
        # Stop with an internal error that gives the numbers.
        raise LimitsInconsistent(f"S2 limits broke 0 <= LCL < CL < UCL (LCL {lcl:g}, CL {cl:g}, UCL {ucl:g}); none are returned")
    # Return the result with the limits and the limits of each subgroup.
    return S2Result(k, n, cl, alpha, df, float(ucl), float(lcl), float(np.sqrt(cl)), valid.tolist(), pu.tolist(), pl.tolist(),
                    # Add whether the limits are only trial limits.
                    k < TRIAL_BELOW_K)


# Set the significance level of the normality test.
NORMALITY_P = 0.05


# Define a function that checks the readings for normality inside subgroups.
def normality_warning(values, keys) -> bool | None:
    # Describe the test and when it cannot run.
    """True when the baseline readings, centred on their subgroup mean, fail the Shapiro-Wilk normality test (p < 0.05); None
    when the test cannot be run (fewer than 3 readings in subgroups of two or more, or no variation). The chi-square limits
    of the S^2 chart are not robust to non-normal data."""
    # Import the Shapiro-Wilk normality test.
    from scipy.stats import shapiro
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Turn the keys into a pandas series.
    k = pd.Series(list(keys), dtype=object)
    # Start an empty list of centred values.
    centred = []
    # Loop over each subgroup.
    for _, idx in pd.Series(range(len(x))).groupby(k, sort=False).groups.items():
        # Take the readings of this subgroup.
        g = x[np.asarray(idx)]
        # Check whether the subgroup has at least 2 readings.
        if len(g) >= 2:
            # If so, subtract the subgroup mean from each reading and keep them.
            centred.extend((g - g.mean()).tolist())
    # Turn the centred values into an array.
    c = np.asarray(centred)
    # Check whether there are too few values or no spread.
    if len(c) < 3 or np.ptp(c) == 0.0:
        # If so, return nothing.
        return None
    # Return true if the test fails, meaning the data is not normal.
    return bool(shapiro(c).pvalue < NORMALITY_P)


# List the allowed sigma methods, the default first.
I_METHODS = ("mr", "median_mr")        # default first
# Set the number that turns a median moving range into a sigma.
MEDIAN_MR_DIVISOR = 0.954
# Set the autocorrelation size that triggers a warning.
AUTOCORR_ABS_R1 = 0.5
# Set the number of readings needed for that warning.
AUTOCORR_MIN_N = 30


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the individuals chart.
class IChartResult:
    # Store the number of readings.
    n: int
    # Store the centre line.
    cl: float                # mean of the baseline readings
    # Store the average moving range.
    mrbar: float             # mean of the n - 1 span-2 moving ranges
    # Store the median moving range.
    median_mr: float
    # Store the sigma.
    sigma: float             # MR_bar / d2(2), or median(MR) / 0.954
    # Store the name of the sigma method.
    sigma_method: str
    # Store the upper control limit.
    ucl: float
    # Store the lower control limit.
    lcl: float
    # Store the moving ranges.
    mr: list[float]          # the moving ranges in time order
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that works out the limits of the individuals chart.
def i_chart_individuals(values, sigma_method: str = "mr") -> IChartResult:
    # Describe the formulas, the two methods and the errors.
    """Individuals (I) chart limits from the baseline readings in time order. CL = mean x; moving ranges MR_i = |x_i - x_(i-1)|
    (span 2, n - 1 of them); sigma hat = MR_bar / d2(2) with d2(2) = 2 / sqrt(pi) = 1.128379 at full precision (method 'mr'),
    or median(MR) / 0.954 (method 'median_mr', for baselines contaminated by a few jumps); UCL/LCL = CL +/- 3 sigma hat.
    Fewer than 2 readings raise InsufficientData(n, 2); sigma hat = 0 raises ZeroVariance. Not rounded."""
    # Check whether the sigma method is not allowed.
    if sigma_method not in I_METHODS:
        # If so, stop with an error.
        raise ValueError(f"sigma_method must be one of {I_METHODS}, got {sigma_method!r}")
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether they are not a finite flat list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether there are fewer than 2 readings.
    if len(x) < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 2)
    # Work out the moving ranges, the differences between neighbouring readings.
    mr = np.abs(np.diff(x))
    # Work out their mean and their median.
    mrbar, med = float(np.mean(mr)), float(np.median(mr))
    # Work out sigma from the mean or the median, depending on the method.
    sigma = mrbar / constants.d2(2) if sigma_method == "mr" else med / MEDIAN_MR_DIVISOR
    # Check whether sigma is zero.
    if sigma == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("The moving ranges are 0, so no limits can be set (check the gauge resolution)")
    # Work out the centre line.
    cl = float(np.mean(x))
    # Return the result with the centre line, the limits and the moving ranges.
    return IChartResult(len(x), cl, mrbar, med, sigma, sigma_method, cl + 3.0 * sigma, cl - 3.0 * sigma, mr.tolist(),
                        # Add whether there are fewer than 20 readings, meaning trial limits.
                        len(x) < 20)


# Define a function that works out the lag-1 autocorrelation.
def lag1_autocorrelation(values) -> float | None:
    # Describe the formula.
    """Sample lag-1 autocorrelation r1 = sum_{t=1}^{n-1} (x_t - xbar)(x_(t+1) - xbar) / sum_{t=1}^{n} (x_t - xbar)^2 of the
    readings in time order. None when n < 2 or the readings do not vary."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether there are fewer than 2.
    if len(x) < 2:
        # If so, return nothing.
        return None
    # Subtract the mean from each reading.
    c = x - x.mean()
    # Work out the sum of squares.
    den = float(np.sum(c * c))
    # Return nothing if there is no spread, otherwise the correlation of neighbouring readings.
    return None if den == 0.0 else float(np.sum(c[:-1] * c[1:]) / den)


# Define a function that checks the readings for strong autocorrelation.
def autocorrelation_check(values) -> tuple[float | None, bool]:
    # Describe the warning rule.
    """(r1, warning): warning when |r1| > 0.5 with at least 30 readings."""
    # Work out the autocorrelation.
    r1 = lag1_autocorrelation(values)
    # Return it with a warning flag.
    return r1, bool(r1 is not None and len(values) >= AUTOCORR_MIN_N and abs(r1) > AUTOCORR_ABS_R1)


# Define a function that checks the readings for normality.
def readings_normality_warning(values) -> bool | None:
    # Describe the test and when it cannot run.
    """True when the readings fail the Shapiro-Wilk test (p < 0.05): an individuals chart has no averaging to protect its
    limits from non-normal data. None with fewer than 3 readings or no variation."""
    # Import the Shapiro-Wilk normality test.
    from scipy.stats import shapiro
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether there are too few readings or no spread.
    if len(x) < 3 or np.ptp(x) == 0.0:
        # If so, return nothing.
        return None
    # Return true if the test fails, meaning the data is not normal.
    return bool(shapiro(x).pvalue < NORMALITY_P)


# Set the number of readings below which the limits are only trial limits.
OVERALL_TRIAL_BELOW_N = 30
# Set the ratio below which the standard chart is called adequate.
OVERALL_RATIO_ADEQUATE_BELOW = 1.2
# Set the smallest number of readings for the runs test.
RUNS_MIN_READINGS = 10
# Set the z value beyond which the runs test fails.
RUNS_Z = 1.96


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the individuals chart with overall limits.
class IOverallResult:
    # Store the number of readings.
    n: int
    # Store the centre line.
    cl: float                # mean of the baseline readings
    # Store the sample standard deviation used as sigma.
    sigma: float             # s, the sample standard deviation (divisor n - 1), NOT divided by c4
    # Store the upper control limit.
    ucl: float
    # Store the lower control limit.
    lcl: float
    # Store the sigma from the moving range, for comparison.
    sigma_mr: float          # MR_bar / d2(2), for comparison
    # Store the ratio of the two sigmas.
    ratio_overall_to_mr: float | None   # s / sigma_mr
    # Store whether the ordinary individuals chart is adequate.
    suggest_i_mr: bool       # ratio < 1.2: the standard I-MR chart is adequate
    # Store whether the runs test failed.
    runs_test_failed: bool | None       # baseline step change / drift (Wald-Wolfowitz about the median); None if not testable
    # Store whether these are only trial limits.
    is_trial: bool           # fewer than 30 baseline readings


# Define a function that runs the runs test about the median.
def runs_test_median(values) -> tuple[float, bool] | None:
    # Describe the formulas and when it returns nothing.
    """Wald-Wolfowitz runs test about the median: readings above / below the median form runs (readings equal to the median
    are dropped). With n1 above, n2 below and R runs: mu = 2 n1 n2 / (n1 + n2) + 1,
    var = 2 n1 n2 (2 n1 n2 - n1 - n2) / ((n1 + n2)^2 (n1 + n2 - 1)), z = (R - mu) / sqrt(var). Fails when |z| > 1.96.
    Returns (z, failed), or None with fewer than 10 readings or when all remaining readings lie on one side."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether there are too few readings.
    if len(x) < RUNS_MIN_READINGS:
        # If so, return nothing.
        return None
    # Mark which readings are above the median, leaving out those equal to it.
    side = x[x != np.median(x)] > np.median(x)
    # Count the readings above and below.
    n1, n2 = int(side.sum()), int((~side).sum())
    # Check whether one side is empty or there are too few readings.
    if n1 == 0 or n2 == 0 or n1 + n2 < 3:
        # If so, return nothing.
        return None
    # Count the runs, the unbroken stretches on one side.
    runs = 1 + int(np.sum(side[1:] != side[:-1]))
    # Work out the expected number of runs.
    mu = 2.0 * n1 * n2 / (n1 + n2) + 1.0
    # Work out the variance of the number of runs.
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1.0))
    # Check whether the variance is not positive.
    if var <= 0.0:
        # If so, return nothing.
        return None
    # Work out the z value.
    z = (runs - mu) / float(np.sqrt(var))
    # Return the z value and whether the test failed.
    return z, bool(abs(z) > RUNS_Z)


# Define a function that works out individuals chart limits from the overall standard deviation.
def i_chart_with_overall_limits(values) -> IOverallResult:
    # Describe the formulas, the drift warning and the errors.
    """Individuals chart with overall-sigma limits: CL = mean x, UCL/LCL = CL +/- 3 s, s the sample standard deviation of the
    baseline readings (divisor n - 1, no c4). s contains drift, so this chart cannot see slow drift: pair it with a trend
    check. Fewer than 2 readings raise InsufficientData(n, 2); s = 0 raises ZeroVariance. Trial below 30 readings. Also
    returns sigma_mr = MR_bar / d2(2) and ratio_overall_to_mr = s / sigma_mr (None when sigma_mr = 0). Not rounded."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether they are not a finite flat list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether there are fewer than 2 readings.
    if len(x) < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 2)
    # Work out the sample standard deviation.
    s = float(np.std(x, ddof=1))
    # Check whether it is zero.
    if s == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("All baseline readings are equal, so no limits can be set (check the gauge resolution)")
    # Work out the sigma from the moving range, for comparison.
    sigma_mr = float(np.mean(np.abs(np.diff(x))) / constants.d2(2))
    # Work out the ratio of the two sigmas, if possible.
    ratio = s / sigma_mr if sigma_mr > 0 else None
    # Work out the centre line.
    cl = float(np.mean(x))
    # Run the runs test.
    rt = runs_test_median(x)
    # Return the result with the centre line, the limits and the sigma.
    return IOverallResult(len(x), cl, s, cl + 3.0 * s, cl - 3.0 * s, sigma_mr, ratio,
                          # Add the ratio and whether the ordinary chart is adequate.
                          ratio is not None and ratio < OVERALL_RATIO_ADEQUATE_BELOW,
                          # Add whether the runs test failed and whether the limits are only trial limits.
                          None if rt is None else rt[1], len(x) < OVERALL_TRIAL_BELOW_N)


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the moving range chart.
class MRChartResult:
    # Store the number of readings.
    n: int                   # readings
    # Store the moving ranges.
    mr: list[float]          # MR_i = |x_i - x_(i-1)|, i >= 2
    # Store the centre line, the average moving range.
    cl: float                # MR_bar
    # Store the upper control limit.
    ucl: float               # D4(2) MR_bar, D4(2) = 3.266532 at full precision
    # Store the lower control limit.
    lcl: float               # 0: D3(2) = 0 is a clamp
    # Store whether the lower limit is only a floor of zero.
    lcl_is_clamped: bool
    # Store the sigma.
    sigma: float             # MR_bar / d2(2)


# Define a function that works out the limits of the moving range chart.
def moving_range_mr_chart(values, mrbar: float | None = None) -> MRChartResult:
    # Describe the formulas and the errors.
    """Moving-range (MR) chart. Plotted point MR_i = |x_i - x_(i-1)| (span 2, i >= 2). CL = MR_bar (the mean of the baseline
    moving ranges, or the given frozen MR_bar), UCL = D4(2) MR_bar with D4(2) = 3.266532 (not the rounded 3.267), LCL = 0
    (D3(2) = 0, a clamp: no low-side signal). Successive moving ranges are correlated, so only beyond-UCL applies.
    Fewer than 2 readings raise InsufficientData(n, 2); MR_bar = 0 raises ZeroVariance. Not rounded."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether they are not a finite flat list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether there are fewer than 2 readings.
    if len(x) < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 2)
    # Work out the moving ranges.
    mr = np.abs(np.diff(x))
    # Take the given average moving range or work it out.
    mbar = float(np.mean(mr)) if mrbar is None else float(mrbar)
    # Check whether it is not a valid number.
    if not (np.isfinite(mbar) and mbar >= 0):
        # If so, stop with an error.
        raise ValueError("mrbar must be finite and >= 0")
    # Check whether it is zero.
    if mbar == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("The moving ranges are 0, so no limits can be set (check the gauge resolution)")
    # Return the result with the limits and the sigma.
    return MRChartResult(len(x), mr.tolist(), mbar, constants.D4(2) * mbar, 0.0, True, mbar / constants.d2(2))


# Take the median chart constants from the constants file.
A2_MEDIAN = constants.A2_MEDIAN        # AIAG A2-tilde: the read-only table in constants.py (looked up, never computed)
# Set the largest subgroup size for the median chart.
MEDIAN_MAX_N = 10


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the median chart.
class MedianChartResult:
    # Store the subgroup size.
    n: int
    # Store the number of subgroups.
    k: int
    # Store the centre line.
    cl: float                # mean of the subgroup medians
    # Store the average range.
    rbar: float
    # Store the median chart constant.
    a2_median: float         # A2-tilde(n)
    # Store the upper control limit.
    ucl: float
    # Store the lower control limit.
    lcl: float
    # Store the sigma.
    sigma: float             # A2-tilde R_bar / 3
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that works out the limits of the median chart.
def median_chart_x_r(medians, ranges, sizes) -> MedianChartResult:
    # Describe the formulas and the errors.
    """Median chart (X~-R). Plotted point X~_j = the subgroup median (the mean of the middle pair for even n). CL = mean of
    the subgroup medians; UCL/LCL = CL +/- A2~(n) R_bar with the AIAG A2~ table for n = 2..10 (1.880, 1.187, 0.796, 0.691,
    0.548, 0.508, 0.433, 0.412, 0.362); sigma = A2~ R_bar / 3. Constant n required (unequal sizes raise 409
    UNEQUAL_SUBGROUP_SIZE); n = 1 or n above 10 raise InvalidInput; R_bar = 0 raises ZeroVariance. Not rounded."""
    # Turn the subgroup medians into an array.
    med = np.asarray(medians, dtype="float64")
    # Turn the ranges into an array.
    rg = np.asarray(ranges, dtype="float64")
    # Check whether the shapes do not match.
    if med.ndim != 1 or med.shape != rg.shape or np.asarray(sizes).shape != med.shape:
        # If so, stop with an error.
        raise ValueError("medians, ranges and sizes must be 1-D with the same length")
    # Check whether any value is not finite or a range is negative.
    if not (np.all(np.isfinite(med)) and np.all(np.isfinite(rg)) and np.all(rg >= 0)):
        # If so, stop with an error.
        raise ValueError("medians and ranges must be finite and ranges >= 0")
    # Check the common subgroup size.
    n = check_constant_size(sizes)
    # Check whether the size is above the maximum.
    if n > MEDIAN_MAX_N:
        # If so, stop and advise the X-bar/S chart.
        raise InvalidInput(f"Subgroup size {n} is above {MEDIAN_MAX_N}: the median chart is for subgroups of 2 to 10; use X-bar/S")
    # Work out the average range.
    rbar = float(np.mean(rg))
    # Check whether it is zero.
    if rbar == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("Every subgroup range is 0, so no limits can be set (check the gauge resolution)")
    # Work out the centre line.
    cl = float(np.mean(med))
    # Look up the median chart constant.
    a = constants.A2_median(n)
    # Return the result with the centre line, the limits and the sigma.
    return MedianChartResult(n, len(med), cl, rbar, a, cl + a * rbar, cl - a * rbar, a * rbar / 3.0, len(med) < TRIAL_BELOW_K)


# List the allowed methods for the midrange chart, the default first.
MIDRANGE_METHODS = ("midrange_within", "midrange_between")   # default first
# Set the largest subgroup size for the midrange chart.
MIDRANGE_MAX_N = 6


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the midrange chart.
class MidrangeResult:
    # Store the subgroup size.
    n: int
    # Store the number of subgroups.
    k: int
    # Store the centre line.
    cl: float                # mean of the subgroup midranges
    # Store the average range.
    rbar: float
    # Store the within-subgroup sigma.
    sigma_w: float           # within-subgroup sigma R_bar / d2(n)
    # Store the standard deviation of a midrange.
    e_m: float               # e_M(n): sd of the midrange of n standard normal values
    # Store the sigma of a plotted midrange.
    sigma: float             # sigma of a plotted midrange: e_M sigma_w ('midrange_within') or s(M) ('midrange_between')
    # Store the name of the sigma method.
    sigma_method: str
    # Store the upper control limit.
    ucl: float
    # Store the lower control limit.
    lcl: float
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that works out the limits of the midrange chart.
def midrange_chart(midranges, ranges, sizes, sigma_method: str = "midrange_within") -> MidrangeResult:
    # Describe the formulas, the two methods and the errors.
    """Midrange chart. Plotted point M_j = (x_max + x_min) / 2; CL = M_bar. Limits come from the within-subgroup sigma, not from
    the scatter of the plotted points: UCL/LCL = M_bar +/- 3 e_M(n) sigma_w with sigma_w = R_bar / d2(n) and e_M(n) the sd of
    the midrange of n standard normal values (CTRL_CONSTANTS.MIDRANGE_SD, here constants.midrange_sd). The source's form
    M_bar +/- 3 s(M) (s the sample standard deviation of the midranges, divisor k - 1) is the labelled 'midrange_between' option
    (needs 2 subgroups). Constant n required (409 otherwise); n = 1 or n above 6 raise InvalidInput; R_bar = 0 (or s(M) = 0)
    raises ZeroVariance. Not rounded."""
    # Check whether the sigma method is not allowed.
    if sigma_method not in MIDRANGE_METHODS:
        # If so, stop with an error.
        raise ValueError(f"sigma_method must be one of {MIDRANGE_METHODS}, got {sigma_method!r}")
    # Turn the midranges into an array.
    m = np.asarray(midranges, dtype="float64")
    # Turn the ranges into an array.
    rg = np.asarray(ranges, dtype="float64")
    # Check whether the shapes do not match.
    if m.ndim != 1 or m.shape != rg.shape or np.asarray(sizes).shape != m.shape:
        # If so, stop with an error.
        raise ValueError("midranges, ranges and sizes must be 1-D with the same length")
    # Check whether any value is not finite or a range is negative.
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(rg)) and np.all(rg >= 0)):
        # If so, stop with an error.
        raise ValueError("midranges and ranges must be finite and ranges >= 0")
    # Check the common subgroup size.
    n = check_constant_size(sizes)
    # Check whether the size is above the maximum.
    if n > MIDRANGE_MAX_N:
        # If so, stop with an error.
        raise InvalidInput(f"Subgroup size {n} is above {MIDRANGE_MAX_N}: the midrange chart is for subgroups of 2 to 6")
    # Work out the average range.
    rbar = float(np.mean(rg))
    # Check whether it is zero.
    if rbar == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("Every subgroup range is 0, so no limits can be set (check the gauge resolution)")
    # Work out the within-subgroup sigma.
    sigma_w = rbar / d2_n(n)
    # Look up the standard deviation of a midrange for this size.
    e_m = constants.midrange_sd(n)
    # Check whether the within method is chosen.
    if sigma_method == "midrange_within":
        # If so, work out sigma from the within-subgroup sigma.
        sigma = e_m * sigma_w
    # Otherwise, use the between-subgroup method.
    else:
        # Check whether there are fewer than 2 subgroups.
        if len(m) < 2:
            # If so, stop because there is too little data.
            raise InsufficientData(len(m), 2)
        # Work out sigma as the standard deviation of the midranges.
        sigma = float(np.std(m, ddof=1))
        # Check whether it is zero.
        if sigma == 0.0:
            # If so, stop because no limits can be set.
            raise ZeroVariance("All subgroup midranges are equal, so no between-subgroup limits can be set")
    # Work out the centre line.
    cl = float(np.mean(m))
    # Return the result with the centre line, the sigmas and the limits.
    return MidrangeResult(n, len(m), cl, rbar, sigma_w, e_m, sigma, sigma_method, cl + 3.0 * sigma, cl - 3.0 * sigma,
                          # Add whether the limits are only trial limits.
                          len(m) < TRIAL_BELOW_K)


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the moving average calculation.
class MamrResult:
    # Store the moving average of each reading.
    ma: list[float]          # MA_i = mean of the last w_eff readings ending at i
    # Store how many readings went into each average.
    w_eff: list[int]         # min(position in the current window run, w)
    # Store whether a time gap restarted the window.
    restarted: list[bool]    # True where a time gap restarted the window


# Define a function that works out moving averages of readings in time order.
def moving_average_chart_mamr(values, times, w: int, gap_multiple: float = 3.0) -> MamrResult:
    # Describe the method, the window and the restart rule.
    """Moving averages of individual readings in time order. MA_i = mean of the last min(i, w) readings ending at i: the early
    points use fewer readings (w_eff < w) and are never dropped. A gap between successive readings longer than
    gap_multiple x the median interval of the series restarts the window (that reading has w_eff = 1). The caller leaves
    excluded readings out, so they are skipped, not averaged as zero. Limits at point i: CL +/- 3 sigma / sqrt(w_eff)."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether they are not a finite flat list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether the window size is not a whole number of at least 2.
    if isinstance(w, bool) or int(w) != w or w < 2:
        # If so, stop with an error.
        raise ValueError("the span w must be an integer >= 2")
    # Check whether the gap multiple is not above zero.
    if not gap_multiple > 0:
        # If so, stop with an error.
        raise ValueError("gap_multiple must be > 0")
    # Turn the times into a clean series.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Check whether the number of times differs from the number of readings.
    if len(t) != len(x):
        # If so, stop with an error.
        raise ValueError("values and times must have the same length")
    # Start with no restarts.
    restart = np.zeros(len(x), dtype=bool)
    # Check whether there are at least 2 readings.
    if len(x) >= 2:
        # If so, work out the time gaps in seconds.
        gaps = t.diff().dt.total_seconds().to_numpy()[1:]
        # Work out the usual gap, the median.
        interval = float(np.median(gaps))
        # Check whether it is above zero.
        if interval > 0:
            # If so, mark a restart wherever a gap is much longer than usual.
            restart[1:] = gaps > gap_multiple * interval
    # Start empty lists for the averages and the window sizes.
    ma, weff = [], []
    # Start the window at the first reading.
    start = 0
    # Loop over each reading.
    for i in range(len(x)):
        # Check whether a time gap restarted the window at this reading.
        if restart[i]:
            # If so, start the window at this reading.
            start = i
        # Work out where the window begins, at most w readings back and never before the restart.
        lo = max(start, i - int(w) + 1)
        # Add the mean of the readings in the window.
        ma.append(float(np.mean(x[lo:i + 1])))
        # Add the number of readings in the window.
        weff.append(i - lo + 1)
    # Return the moving averages, the window sizes and the restart flags.
    return MamrResult(ma, weff, restart.tolist())


# Set the smallest number of subgroups for a three-way chart.
THREE_WAY_MIN_SUBGROUPS = 3     # fewer subgroups cannot separate the between from the within component
# Set the largest equal subgroup size for which the range is used.
THREE_WAY_R_MAX_N = 8      # equal n up to 8: R chart / R_bar; above: S chart / S_bar


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the three-way chart.
class ThreeWayResult:
    # Store the number of subgroups.
    k: int
    # Store the common size, or the harmonic mean when sizes differ.
    n: float                    # common size, or the harmonic mean of the sizes when they differ
    # Store whether all sizes are equal.
    equal_n: bool
    # Store how the within-subgroup sigma was found.
    within_method: str          # 'rbar' | 'sbar' | 'pooled'
    # Store whether the result is only approximate.
    approximate: bool           # unequal n: harmonic mean of n in the subtraction
    # Store the centre line.
    cl: float                   # x double-bar: mean of the subgroup means
    # Store the average moving range of the means.
    mrbar_of_means: float
    # Store the sigma of the subgroup means.
    sigma_xbar: float           # MR_bar(xbar) / d2(2): sigma of the subgroup means
    # Store the within-subgroup sigma.
    sigma_within: float         # sigma_w
    # Store the between-subgroup sigma.
    sigma_between: float        # sigma_b = sqrt(max(0, sigma_xbar^2 - sigma_w^2 / n))
    # Store the combined sigma.
    sigma_bw: float             # sqrt(sigma_b^2 + sigma_w^2)
    # Store the percentage of variation that is between subgroups.
    pct_between: float          # 100 sigma_b^2 / (sigma_b^2 + sigma_w^2)
    # Store whether the between part was set to zero.
    between_clamped: bool       # sigma_xbar^2 < sigma_w^2 / n: no detectable between component, recommend the ordinary X-bar
    # Store the average range, when it was used.
    rbar: float | None          # when within_method is 'rbar'
    # Store the average standard deviation, when it was used.
    sbar: float | None          # when within_method is 'sbar'
    # Store the upper control limit.
    ucl: float                  # means panel: cl + 3 sigma_xbar
    # Store the lower control limit.
    lcl: float
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that works out the three-way chart limits.
def three_way_chart_between_and_within(xbar, r, s, sizes) -> ThreeWayResult:
    # Describe the formulas and the errors.
    """Three-way (I-MR-R/S, between / within) chart from the k baseline subgroups: means xbar_j, ranges r_j, standard
    deviations s_j, sizes n_j. sigma_w = R_bar / d2(n) (equal n of 2..8), S_bar / c4(n) (equal n above 8) or the pooled
    s_p / c4(d) (unequal n). sigma_xbar = MR_bar(xbar) / d2(2) from consecutive subgroup means; sigma_b =
    sqrt(max(0, sigma_xbar^2 - sigma_w^2 / n)) with n the harmonic mean for unequal sizes (flagged approximate);
    sigma_BW = sqrt(sigma_b^2 + sigma_w^2); pct_between = 100 sigma_b^2 / (sigma_b^2 + sigma_w^2). Means panel limits
    CL +/- 3 sigma_xbar, MR panel UCL = D4(2) MR_bar(xbar). All means equal gives sigma_xbar = 0, sigma_b = 0 and
    between_clamped. Fewer than 3 subgroups raise InsufficientData(k, 3); every subgroup of one reading raises InvalidInput;
    sigma_w = 0 raises ZeroVariance. Not rounded."""
    # Turn the subgroup means into an array.
    x = np.asarray(xbar, dtype="float64")
    # Turn the sizes into an array of whole numbers.
    sz = np.asarray(sizes, dtype="int64")
    # Turn the ranges into an array, with missing ones as not-a-number.
    rg = np.asarray([np.nan if v is None else v for v in r], dtype="float64")
    # Turn the standard deviations into an array, with missing ones as not-a-number.
    sd = np.asarray([np.nan if v is None else v for v in s], dtype="float64")
    # Check whether the shapes do not match.
    if x.ndim != 1 or not (x.shape == sz.shape == rg.shape == sd.shape):
        # If so, stop with an error.
        raise ValueError("xbar, r, s and sizes must be 1-D with the same length")
    # Count the subgroups.
    k = len(x)
    # Check whether there are too few subgroups.
    if k < THREE_WAY_MIN_SUBGROUPS:
        # If so, stop because there is too little data.
        raise InsufficientData(k, THREE_WAY_MIN_SUBGROUPS)
    # Check whether any mean is not finite or a size is below 1.
    if not np.all(np.isfinite(x)) or np.any(sz < 1):
        # If so, stop with an error.
        raise ValueError("xbar must be finite and n >= 1")
    # Check whether every subgroup has one reading.
    if np.all(sz == 1):
        # If so, stop and advise the individuals chart.
        raise InvalidInput("Subgroups of one reading have no within-subgroup spread; use the individuals chart I_MR")
    # Work out whether all sizes are equal.
    equal = bool(np.all(sz == sz[0]))
    # Start with no average range and no average standard deviation.
    rbar = sbar = None
    # Check whether the sizes are equal.
    if equal:
        # If so, take the common size.
        n = float(sz[0])
        # Check whether the size is small enough to use the range.
        if int(sz[0]) <= THREE_WAY_R_MAX_N:
            # If so, use the average range.
            method, rbar = "rbar", float(np.mean(rg))
            # Work out the within-subgroup sigma from the range.
            sigma_w = rbar / d2_n(int(sz[0]))
        # Otherwise, use the standard deviation.
        else:
            # Use the average standard deviation.
            method, sbar = "sbar", float(np.mean(sd))
            # Work out the within-subgroup sigma from it.
            sigma_w = sbar / c4_n(int(sz[0]))
        # Check whether the within-subgroup sigma is zero.
        if sigma_w == 0.0:
            # If so, stop because no limits can be set.
            raise ZeroVariance("Every subgroup has zero spread, so sigma_within is 0 (check the gauge resolution)")
    # Otherwise, the sizes are unequal.
    else:
        # Use the pooled method.
        method = "pooled"
        # Work out the harmonic mean of the sizes.
        n = float(k / np.sum(1.0 / sz))
        # Work out a pooled within-subgroup sigma.
        sigma_w = limits_for_variable_subgroup_sizes(sz, x, sd).sigma           # pooled s_p / c4(d)
    # Work out the average moving range of the subgroup means.
    mrbar = float(np.mean(np.abs(np.diff(x))))
    # Work out the sigma of the subgroup means.
    sigma_x = mrbar / constants.d2(2)
    # Work out how much the means vary beyond the within-subgroup noise.
    excess = sigma_x ** 2 - sigma_w ** 2 / n
    # Check whether that is negative.
    clamped = bool(excess < 0.0)
    # Use zero if so, otherwise use the value as the between-subgroup variance.
    var_b = 0.0 if clamped else float(excess)
    # Work out the total variance.
    total = var_b + sigma_w ** 2
    # Work out the centre line.
    cl = float(np.mean(x))
    # Return the result with the centre line, the sigmas and the between-subgroup sigma.
    return ThreeWayResult(k, n, equal, method, not equal, cl, mrbar, sigma_x, sigma_w, float(np.sqrt(var_b)),
                          # Add the combined sigma, the percentage between, and the averages.
                          float(np.sqrt(total)), 100.0 * var_b / total, clamped, rbar, sbar, cl + 3.0 * sigma_x,
                          # Add the two limits and whether they are only trial limits.
                          cl - 3.0 * sigma_x, k < TRIAL_BELOW_K)


# Set the smallest number of points for a trend chart.
TREND_MIN_POINTS = 3
# Set the number of points from which the moving range sigma is used.
TREND_MR_FROM_N = 20
# Set the t value from which the slope counts as significant.
TREND_SLOPE_T = 2.0


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the trend chart.
class TrendResult:
    # Store the number of points.
    n: int
    # Store the intercept of the line.
    intercept: float         # a
    # Store the slope of the line.
    slope: float             # b
    # Store the standard error of the fit.
    s_e: float               # sqrt(SSE / (n - 2))
    # Store the sum of squared errors.
    sse: float
    # Store how well the line fits.
    r_squared: float
    # Store the standard error of the slope.
    se_slope: float          # s_e / sqrt(Sxx)
    # Store whether the slope is significant.
    slope_significant: bool  # |b| / se(b) >= 2
    # Store the sigma.
    sigma: float             # s_e (n < 20), or mean |residual moving range| / d2(2) (n >= 20)
    # Store the name of the sigma method.
    sigma_method: str        # 'trend_se' | 'trend_mr_residuals'
    # Store the residuals.
    residuals: list[float]
    # Store whether the residuals show a pattern.
    residual_pattern: bool | None   # the median runs test on the residuals failed (non-linear wear); None if not testable
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that counts the parts made since the last reset.
def parts_since_reset(times, reset_times) -> list[int]:
    # Describe the counting rule.
    """t_index of each reading (in time order): the 1-based count of readings since the last reset event (parts since tool
    change). A reset at or before a reading's time starts a new run; the first reading after it has t_index 1."""
    # Turn the times into a clean series.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Sort the reset times, or use an empty list if there are none.
    resets = np.sort(pd.to_datetime(pd.Series(list(reset_times))).to_numpy()) if len(list(reset_times)) else np.array([], dtype="datetime64[ns]")
    # Start an empty result list.
    out: list[int] = []
    # Start with no run and a count of zero.
    run, count = -1, 0
    # Loop over each reading time.
    for ts in t.to_numpy():
        # Count how many resets happened up to this time.
        r = int(np.searchsorted(resets, ts, side="right"))     # resets with time <= ts
        # Add one to the count, or restart at 1 after a new reset.
        count = count + 1 if r == run else 1
        # Remember which run this is.
        run = r
        # Add the count to the result.
        out.append(count)
    # Return the counts.
    return out


# Define a function that checks the part counts are valid.
def validate_t_index(t) -> None:
    # Describe the rule.
    """t_index is the count of readings since the last reset: 1, 2, 3, ... and it may only drop back to 1 (a reset recorded in FACT_EVENT).
    A duplicate, a gap or any other drop (unsorted) raises BadArgument (400) naming the position."""
    # Turn the counts into an array.
    tt = np.asarray(t, dtype="float64")
    # Loop over each position after the first.
    for i in range(1, len(tt)):
        # Check whether the count is 1, meaning a reset.
        if tt[i] == 1.0:
            # If so, move on, since a reset starts a new run.
            continue                                            # a reset starts a new run
        # Check whether the count is not one more than the one before.
        if tt[i] != tt[i - 1] + 1.0:
            # If so, stop with an error that names the position.
            raise BadArgument(f"t_index at position {i} is {tt[i]:g} after {tt[i - 1]:g}: it must count 1, 2, 3, ... and may only restart at 1 after a reset", index=i)


# Define a function that fits the trend chart.
def trend_regression_chart(t, y) -> TrendResult:
    # Describe the formulas and the errors.
    """Trend (regression) chart fit on the baseline: y_hat = a + b t by ordinary least squares, b = sum (t - t_bar)(y - y_bar) /
    sum (t - t_bar)^2, a = y_bar - b t_bar; s_e = sqrt(SSE / (n - 2)) with SSE = sum (y - y_hat)^2. Limits y_hat(t) +/- 3 sigma
    (sloped, parallel), sigma = s_e, or from 20 readings mean(|e_i - e_(i-1)|) / d2(2) of the residuals in time order. Fewer than 3
    points raise InsufficientData(n, 3); all t equal raise SlopeUndefined; a perfect fit (s_e = 0) raises ZeroVariance. Not rounded."""
    # Turn the counts into an array.
    tt = np.asarray(t, dtype="float64")
    # Turn the values into an array.
    yy = np.asarray(y, dtype="float64")
    # Check whether the inputs are not finite flat lists of equal length.
    if tt.ndim != 1 or tt.shape != yy.shape or not (np.all(np.isfinite(tt)) and np.all(np.isfinite(yy))):
        # If so, stop with an error.
        raise ValueError("t and y must be finite 1-D sequences of the same length")
    # Count the points.
    n = len(tt)
    # Check whether there are too few.
    if n < TREND_MIN_POINTS:
        # If so, stop because there is too little data.
        raise InsufficientData(n, TREND_MIN_POINTS)
    # Check whether the counts are not all equal.
    if len(tt) and not (np.all(tt == tt[0])):
        # If so, check that they are valid.
        validate_t_index(tt)
    # Subtract the mean from the counts and the values.
    tc, yc = tt - tt.mean(), yy - yy.mean()
    # Work out the sum of squares of the counts.
    sxx = float(np.sum(tc * tc))
    # Check whether it is zero.
    if sxx == 0.0:
        # If so, stop because the slope is undefined.
        raise SlopeUndefined("All t values are equal, so the slope is undefined")
    # Work out the slope.
    b = float(np.sum(tc * yc) / sxx)
    # Work out the intercept.
    a = float(yy.mean() - b * tt.mean())
    # Work out the residuals, the distances from the line.
    res = yy - (a + b * tt)
    # Work out the error sum of squares and the total sum of squares.
    sse, sst = float(np.sum(res * res)), float(np.sum(yc * yc))
    # Check whether the fit is perfect.
    if sse == 0.0 or sse <= 1e-18 * sst:
        # If so, stop because no limits can be set.
        raise ZeroVariance("The readings lie on a perfect line (s_e = 0), so no limits can be set")
    # Work out the standard error of the fit.
    s_e = float(np.sqrt(sse / (n - 2)))
    # Work out the standard error of the slope.
    se_b = s_e / float(np.sqrt(sxx))
    # Check whether there are enough points to use the moving range.
    if n >= TREND_MR_FROM_N:
        # If so, work out sigma from the moving range of the residuals.
        sigma, method = float(np.mean(np.abs(np.diff(res))) / constants.d2(2)), "trend_mr_residuals"
        # Check whether it is zero.
        if sigma == 0.0:
            # If so, stop because no limits can be set.
            raise ZeroVariance("The residual moving ranges are 0, so no limits can be set")
    # Otherwise.
    else:
        # Use the standard error of the fit as sigma.
        sigma, method = s_e, "trend_se"
    # Run the runs test on the residuals.
    rt = runs_test_median(res)
    # Return the result with the line, the fit and the slope test.
    return TrendResult(n, a, b, s_e, sse, 1.0 - sse / sst if sst > 0 else 0.0, se_b, bool(abs(b) / se_b >= TREND_SLOPE_T),
                       # Add the sigma, the method, the residuals and whether the limits are only trial limits.
                       sigma, method, res.tolist(), None if rt is None else rt[1], n < TRIAL_BELOW_K)


# Define a function that finds when the line reaches a specification limit.
def projected_spec_crossing(intercept: float, slope: float, lsl: float | None, usl: float | None) -> tuple[int | None, str | None]:
    # Describe which limit is used.
    """First whole t_index >= 1 at which the fitted line reaches the specification limit it is heading for: the USL for a rising
    line, the LSL for a falling one. (None, None) for a flat line or when that limit is not defined."""
    # Check whether the line rises and an upper limit exists.
    if slope > 0 and usl is not None:
        # If so, return the first whole count that reaches the upper limit.
        return max(1, int(np.ceil((usl - intercept) / slope))), "USL"
    # Otherwise, check whether the line falls and a lower limit exists.
    if slope < 0 and lsl is not None:
        # If so, return the first whole count that reaches the lower limit.
        return max(1, int(np.ceil((lsl - intercept) / slope))), "LSL"
    # Otherwise, return nothing.
    return None, None


# Set the smallest number of readings for the residual chart.
AR1_MIN_N = 30
# Set the largest allowed size of phi.
AR1_MAX_ABS_PHI = 0.95
# Set the z value beyond which a trend is significant.
MK_Z = 1.96
# Set the factor for deciding that sampling is irregular.
IRREGULAR_FACTOR = 3.0


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the residual chart.
class ResidualResult:
    # Store the number of readings.
    n: int
    # Store the dependence factor phi.
    phi: float
    # Store the constant of the model.
    c: float
    # Store the predicted values.
    predicted: list[float | None]    # c + phi x_(t-1); None for the first reading
    # Store the residuals.
    residuals: list[float | None]    # e_t = x_t - predicted; None for the first reading
    # Store the sigma of the residuals.
    sigma_e: float                   # MR_bar(e) / d2(2)
    # Store the upper control limit.
    ucl: float                       # + 3 sigma_e   (CL = 0)
    # Store the lower control limit.
    lcl: float                       # - 3 sigma_e
    # Store the mean of the residuals.
    residual_mean: float             # 0 for the least-squares fit
    # Store the autocorrelation of the residuals.
    residual_r1: float | None        # lag-1 autocorrelation of the residuals
    # Store whether phi is small enough.
    phi_ok: bool                     # |phi| < 0.95
    # Store the Mann-Kendall z value.
    mk_z: float                      # Mann-Kendall z of the readings in order
    # Store whether there is a significant trend.
    trend_significant: bool          # |z| > 1.96
    # Store whether the readings are stationary.
    stationary: bool                 # phi_ok and not trend_significant


# Define a function that works out the Mann-Kendall trend value.
def mann_kendall_z(values) -> float:
    # Describe the formula.
    """Mann-Kendall trend statistic z of the readings in order: S = sum_{i<j} sign(x_j - x_i), var(S) = [n(n-1)(2n+5) -
    sum_t t(t-1)(2t+5)] / 18 over the tie groups, z = (S - sign(S)) / sqrt(var) (0 when S = 0)."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Count the readings.
    n = len(x)
    # Check whether there are fewer than 3.
    if n < 3:
        # If so, return zero.
        return 0.0
    # Add up the signs of all later-minus-earlier differences.
    s = float(np.sum(np.sign(x[None, :] - x[:, None])[np.triu_indices(n, 1)]))
    # Count how many times each value occurs.
    _, counts = np.unique(x, return_counts=True)
    # Work out the variance, corrected for ties.
    var = (n * (n - 1) * (2 * n + 5) - float(np.sum(counts * (counts - 1) * (2 * counts + 5)))) / 18.0
    # Check whether the sum is zero or the variance is not positive.
    if s == 0.0 or var <= 0.0:
        # If so, return zero.
        return 0.0
    # Return the z value.
    return (s - np.sign(s)) / float(np.sqrt(var))


# Define a function that builds the residual chart for slow-moving data.
def residual_chart_for_slow_moving_data(values, min_n: int = AR1_MIN_N) -> ResidualResult:
    # Describe the model, the formulas and the errors.
    """Residual (special-cause) chart for autocorrelated individual readings. Model x_t = c + phi x_(t-1) + e_t, c and phi estimated
    together by least squares of x_t on x_(t-1) over the baseline (conditional least squares: the residuals average zero);
    e_t = x_t - (c + phi x_(t-1)) for t >= 2; sigma_e = MR_bar(e) / d2(2); CL = 0, limits +/- 3 sigma_e. The shortcut phi = r1,
    c = x_bar (1 - r1) is biased toward zero and is not used. stationary needs |phi| < 0.95 and no significant Mann-Kendall
    trend (|z| > 1.96). Fewer than min_n (30) readings raise InsufficientData(n, min_n); constant readings or sigma_e = 0 raise
    ZeroVariance. Not rounded."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether they are not a finite flat list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Count the readings.
    n = len(x)
    # Check whether there are too few readings.
    if n < max(min_n, 3):
        # If so, stop because there is too little data.
        raise InsufficientData(n, max(min_n, 3))
    # Take the previous and the current readings.
    prev, cur = x[:-1], x[1:]
    # Subtract the mean from the previous readings.
    pc = prev - prev.mean()
    # Work out the sum of squares.
    sxx = float(np.sum(pc * pc))
    # Check whether it is zero.
    if sxx == 0.0:
        # If so, stop because the readings do not vary.
        raise ZeroVariance("The readings do not vary, so no limits can be set")
    # Work out phi, how much each reading depends on the one before.
    phi = float(np.sum(pc * (cur - cur.mean())) / sxx)
    # Work out the constant.
    c = float(cur.mean() - phi * prev.mean())
    # Work out the residuals.
    e = cur - (c + phi * prev)
    # Work out sigma from the moving range of the residuals.
    sigma_e = float(np.mean(np.abs(np.diff(e))) / constants.d2(2))
    # Check whether it is zero.
    if sigma_e == 0.0:
        # If so, stop because no limits can be set.
        raise ZeroVariance("The residual moving ranges are 0, so no limits can be set")
    # Work out the Mann-Kendall trend value.
    z = mann_kendall_z(x)
    # Work out whether phi is small enough and whether the trend is significant.
    phi_ok, trend = bool(abs(phi) < AR1_MAX_ABS_PHI), bool(abs(z) > MK_Z)
    # Return the result with phi, the constant, the predicted values and the residuals.
    return ResidualResult(n, phi, c, [None] + (c + phi * prev).tolist(), [None] + e.tolist(), sigma_e, 3.0 * sigma_e,
                          # Add the limits, the residual numbers and whether the data is stationary.
                          -3.0 * sigma_e, float(e.mean()), lag1_autocorrelation(e), phi_ok, z, trend, phi_ok and not trend)


# Define a function that says whether sampling is irregular.
def irregular_sampling(times) -> bool:
    # Describe the rule.
    """True when any gap between successive readings is more than 3 times, or less than a third of, the median gap."""
    # Turn the times into a clean series.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Check whether there are fewer than 3 times.
    if len(t) < 3:
        # If so, return false.
        return False
    # Work out the gaps in seconds.
    gaps = t.diff().dt.total_seconds().to_numpy()[1:]
    # Work out the median gap.
    med = float(np.median(gaps))
    # Check whether it is not above zero.
    if med <= 0:
        # If so, return true.
        return True
    # Return true if any gap is more than three times or less than a third of the median.
    return bool(np.any(gaps > IRREGULAR_FACTOR * med) or np.any(gaps < med / IRREGULAR_FACTOR))


# Set the smallest number of baseline readings for a product.
ZMR_MIN_BASELINE = 5


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the estimate for one product.
class ProductEstimate:
    # Store the product id.
    product_id: str | None
    # Store the product's target.
    target: float | None         # T_p: the product's baseline mean, or the historical value
    # Store the product's sigma.
    sigma: float | None          # sigma_p: MR_bar within the product / d2(2), or the historical value
    # Store the number of baseline readings.
    n: int                       # baseline readings of the product
    # Store where the sigma came from.
    sigma_source: str | None     # 'by_product' | 'historical'; None when the product cannot be evaluated
    # Store whether the product can be evaluated.
    evaluable: bool


# Define a helper that turns a product id into a clean key.
def _product_key(p):
    # Return nothing for a missing product, otherwise the id as text.
    return None if p is None or (isinstance(p, float) and np.isnan(p)) or p is pd.NA else str(p)


# Define a function that works out the target and sigma of each product.
def product_estimates(values, products, historical=None, min_n: int = ZMR_MIN_BASELINE) -> dict:
    # Describe the method and the fallback to historical values.
    """Per-product centre and within sigma from the baseline readings in time order: T_p = mean, sigma_p = MR_bar / d2(2)
    ('by_product'). A product with fewer than 5 baseline readings has no estimate (not evaluable) unless the configuration gives
    historical values {product_id: (target, sigma)}, which replace the baseline ones ('historical'). Not rounded."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Turn the product ids into keys.
    keys = [_product_key(p) for p in products]
    # Check whether the numbers differ in length.
    if len(x) != len(keys):
        # If so, stop with an error.
        raise ValueError("values and products must have the same length")
    # Start an empty result dictionary.
    out: dict = {}
    # Loop over each distinct product.
    for key in dict.fromkeys(keys):
        # Take the readings of that product.
        v = x[[i for i, k in enumerate(keys) if k == key]]
        # Count them.
        n = len(v)
        # Check whether historical values exist for this product.
        if historical and key in historical:
            # If so, read the target and sigma.
            t, sg = historical[key]
            # Store them as the estimate.
            out[key] = ProductEstimate(key, float(t), float(sg), n, "historical", True)
        # Otherwise, check whether there are enough readings.
        elif n >= min_n:
            # If so, store the mean and the moving range sigma as the estimate.
            out[key] = ProductEstimate(key, float(np.mean(v)), float(np.mean(np.abs(np.diff(v))) / constants.d2(2)), n,
                                       # Mark the source as "by product".
                                       "by_product", True)
        # Otherwise, there is too little data.
        else:
            # Store an estimate that cannot be evaluated.
            out[key] = ProductEstimate(key, None, None, n, None, False)
    # Loop over the historical products.
    for key, (t, sg) in (historical or {}).items():
        # Add those that have no readings yet.
        out.setdefault(key, ProductEstimate(key, float(t), float(sg), 0, "historical", True))
    # Return the estimates.
    return out


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the short-run chart.
class ZmrResult:
    # Store the standardised values.
    z: list[float | None]
    # Store the reason when a value is missing.
    reason: list[str | None]         # None | 'NO_BASELINE' | 'ZERO_VARIANCE'
    # Store the moving range of the standardised values.
    mr_z: list[float | None]         # |Z_i - Z_(i-1)| over successive evaluated points (across products)
    # Store the target of each reading's product.
    target: list[float | None]
    # Store the sigma of each reading's product.
    sigma_p: list[float | None]
    # Store whether each reading was evaluated.
    evaluated: list[bool]
    # Store the products that cannot be evaluated.
    missing_baseline: list[str | None]   # products with readings that cannot be evaluated
    # Store the number of readings without a product.
    n_no_product: int = 0                # readings with a NULL product_id: rejected (reason NO_PRODUCT) and counted here


# Define a function that builds the short-run standardised chart.
def short_run_chart_z_mr(values, products, estimates) -> ZmrResult:
    # Describe the formulas and the special cases.
    """Short-run standardised individuals chart: Z_i = (x_i - T_p) / sigma_p for the point's product. A product without an estimate
    (no baseline, or under 5 readings and no historical sigma) is not evaluated (Z null, reason NO_BASELINE); sigma_p = 0 gives Z
    null with reason ZERO_VARIANCE. MR of Z is taken between successive evaluated points, whatever their products. The
    standardised points are then judged against the fixed limits CL 0, UCL +3, LCL -3. Not rounded."""
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Turn the product ids into keys.
    keys = [_product_key(p) for p in products]
    # Check whether the numbers differ in length.
    if len(x) != len(keys):
        # If so, stop with an error.
        raise ValueError("values and products must have the same length")
    # Start empty lists for the values, reasons, targets, sigmas and flags.
    z, reason, tg, sg, ev = [], [], [], [], []
    # Start the count of readings without a product at zero.
    n_no_product = 0
    # Loop over each reading with its product.
    for xi, k in zip(x, keys):
        # Look up the estimate of the product.
        est = estimates.get(k)
        # Check whether the reading has no product.
        if k is None:                                     # a reading without a product cannot be standardised: rejected and counted
            # If so, reject it with the reason "no product".
            z.append(None); reason.append("NO_PRODUCT"); tg.append(None); sg.append(None); ev.append(False)
            # Count it.
            n_no_product += 1
        # Otherwise, check whether there is no usable estimate.
        elif est is None or not est.evaluable:
            # If so, record the reason "no baseline" with the target.
            z.append(None); reason.append("NO_BASELINE"); tg.append(None if est is None else est.target)
            # Add the sigma and mark it as not evaluated.
            sg.append(None if est is None else est.sigma); ev.append(False)
        # Otherwise, check whether sigma is zero.
        elif est.sigma == 0.0:
            # If so, record the reason "zero variance".
            z.append(None); reason.append("ZERO_VARIANCE"); tg.append(est.target); sg.append(0.0); ev.append(False)
        # Otherwise.
        else:
            # Work out the standardised value and record the target and sigma.
            z.append(float((xi - est.target) / est.sigma)); reason.append(None); tg.append(est.target); sg.append(est.sigma)
            # Mark the reading as evaluated.
            ev.append(True)
    # Start the list of moving ranges and the previous value.
    mr, prev = [], None
    # Loop over the standardised values.
    for zi in z:
        # Check whether the value is missing.
        if zi is None:
            # If so, add an empty moving range.
            mr.append(None)
        # Otherwise.
        else:
            # Add the distance from the previous value, or nothing for the first.
            mr.append(None if prev is None else abs(zi - prev))
            # Remember this value.
            prev = zi
    # Find the products that were not evaluated.
    missing = list(dict.fromkeys(k for k, e in zip(keys, ev) if not e and estimates.get(k) is None or
                                 # Finish the list of such products.
                                 (not e and not estimates[k].evaluable)))
    # Return the result.
    return ZmrResult(z, reason, mr, tg, sg, ev, missing, n_no_product)


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the standardised X-bar chart.
class StandardizedXbarResult:
    # Store the number of subgroups.
    k: int
    # Store the centre of the baseline.
    mu: float                # baseline centre: the weighted grand mean sum n_i xbar_i / sum n_i
    # Store the pooled within-subgroup sigma.
    sigma_within: float      # pooled s_p / c4(sum(n_i - 1) + 1): never the overall standard deviation of all readings
    # Store the standardised value of each baseline subgroup.
    z: list[float]           # the baseline subgroups' own Z
    # Store the mean subgroup size.
    mean_n: float
    # Store whether these are only trial limits.
    is_trial: bool


# Define a function that standardises the subgroup means.
def standardized_z(xbar, n, mu: float, sigma: float) -> list[float]:
    # Describe the formula and the error.
    """Z_i = (xbar_i - mu) / (sigma / sqrt(n_i)). A subgroup of one reading (n_i = 1) uses sigma directly. sigma = 0 raises
    ZeroVariance. Not rounded."""
    # Check whether sigma is not a finite positive number.
    if not (np.isfinite(sigma) and sigma > 0):
        # If so, stop because the values cannot be standardised.
        raise ZeroVariance("sigma is 0, so Z cannot be formed")
    # Turn the means into an array.
    x = np.asarray(xbar, dtype="float64")
    # Turn the sizes into an array.
    sz = np.asarray(n, dtype="float64")
    # Check whether the shapes differ.
    if x.shape != sz.shape:
        # If so, stop with an error.
        raise ValueError("xbar and n must have the same length")
    # Check whether any size is below 1.
    if np.any(sz < 1) or not np.all(np.isfinite(sz)):
        # If so, stop with an error that names the position.
        raise BadArgument(f"subgroup size at index {int(np.flatnonzero((sz < 1) | ~np.isfinite(sz))[0])} must be >= 1: Z divides by sqrt(n)")
    # Return the standardised values.
    return ((x - mu) / (sigma / np.sqrt(sz))).tolist()


# Define a function that builds the standardised X-bar chart.
def standardized_x_bar_chart(xbar, s, n) -> StandardizedXbarResult:
    # Describe the method and the errors.
    """Standardised X-bar chart for subgroups of varying size. Z_i = (xbar_i - mu) / (sigma / sqrt(n_i)) with mu the baseline
    weighted grand mean and sigma the within sigma s_p / c4(sum(n_i - 1) + 1) pooled over the baseline subgroups (a one-reading
    subgroup adds nothing to s_p and uses sigma directly). CL = 0, limits +/-3, zones at +/-1 and +/-2: all Z share one
    distribution, so zone rules are valid. No subgroup with two or more readings raises InsufficientData(0, 1); sigma = 0 raises
    ZeroVariance. Not rounded."""
    # Work out the weighted centre and the pooled sigma.
    v = limits_for_variable_subgroup_sizes(n, xbar, s)          # weighted centre and pooled sigma
    # Turn the sizes into an array of whole numbers.
    sizes = np.asarray(n, dtype="int64")
    # Return the result with the centre, the sigma and the standardised values.
    return StandardizedXbarResult(len(sizes), v.cl, v.sigma, standardized_z(xbar, sizes, v.cl, v.sigma),
                                  # Add the mean size and whether the limits are only trial limits.
                                  float(np.mean(sizes)), len(sizes) < TRIAL_BELOW_K)


# Set the smallest number of readings for the run chart verdict.
RUN_MIN_READINGS = 20
# Set the largest count for which the exact test is used.
RUN_EXACT_MAX_N = 20
# Set the significance level.
RUN_ALPHA = 0.05


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the run chart.
class RunChartResult:
    # Store the median.
    median: float
    # Store whether each reading is above, below or on the median.
    sides: list[int]                 # +1 above the median, -1 below, 0 exactly on it (omitted from run counting)
    # Store the number above.
    n_above: int
    # Store the number below.
    n_below: int
    # Store the number on the median.
    n_on_median: int
    # Store the number of runs.
    runs: int
    # Store the expected number of runs.
    expected_runs: float
    # Store the longest run.
    longest_run: int
    # Store the z value.
    z: float | None
    # Store the two-sided p-value.
    p_value: float | None            # two-sided
    # Store the method used for the p-value.
    p_method: str | None             # 'exact' (n1, n2 <= 20) | 'normal'
    # Store the verdict.
    verdict: str | None              # 'random' | 'too_few_runs' | 'too_many_runs'
    # Store the reason when there is no verdict.
    verdict_reason: str | None       # why the verdict is null
    # Store the code of that reason.
    verdict_reason_code: str | None = None   # ALL_EQUAL | ONE_SIDED | TOO_FEW_READINGS | TEST_UNDEFINED when the verdict is null


# Define a helper that works out the exact distribution of the number of runs.
def _runs_pmf(n1: int, n2: int) -> dict[int, float]:
    # Describe the helper.
    """Exact distribution of the number of runs R in a random arrangement of n1 + n2 two-sign readings."""
    # Import the combinations function.
    from math import comb
    # Work out the total number of arrangements.
    total = comb(n1 + n2, n1)
    # Start an empty result.
    out = {}
    # Loop over each possible number of runs.
    for r in range(2, n1 + n2 + 1):
        # Check whether the number of runs is even.
        if r % 2 == 0:
            # If so, work out half of it.
            k = r // 2
            # Count the arrangements with that many runs.
            ways = 2 * comb(n1 - 1, k - 1) * comb(n2 - 1, k - 1)
        # Otherwise, the number of runs is odd.
        else:
            # Work out the middle number.
            k = (r - 1) // 2
            # Count the arrangements with that many runs.
            ways = comb(n1 - 1, k) * comb(n2 - 1, k - 1) + comb(n1 - 1, k - 1) * comb(n2 - 1, k)
        # Check whether any arrangement exists.
        if ways:
            # If so, store its probability.
            out[r] = ways / total
    # Return the distribution.
    return out


# Define a function that builds the run chart.
def run_chart(values) -> RunChartResult:
    # Describe the method, the formulas and the verdict.
    """Run chart: readings in time order around their median, no control limits. Each reading is above (+1), below (-1) or exactly
    on (0) the median; readings on the median are omitted from run counting (and counted). A run is a maximal sequence of
    consecutive same-sign readings. With n1 above and n2 below: E[R] = 2 n1 n2 / (n1 + n2) + 1,
    Var[R] = 2 n1 n2 (2 n1 n2 - n1 - n2) / ((n1 + n2)^2 (n1 + n2 - 1)), z = (R - E[R]) / sqrt(Var[R]). The two-sided p-value is
    exact (twice the smaller tail of the runs distribution) when n1 and n2 are both <= 20, otherwise the normal approximation.
    verdict (alpha 0.05): 'too_few_runs' / 'too_many_runs' when p < alpha, else 'random'; null with fewer than 20 readings, when
    all readings are equal, or when n1 or n2 is 0. No readings raise InsufficientData(0, 1)."""
    # Import the normal distribution.
    from scipy.stats import norm
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether they are not a finite flat list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether there are no readings.
    if len(x) == 0:
        # If so, stop because there is too little data.
        raise InsufficientData(0, 1)
    # Work out the median.
    med = float(np.median(x))
    # Mark each reading as above, below or on the median.
    sides = np.sign(x - med).astype(int)
    # Count the readings above, below and on the median.
    n1, n2, n0 = int((sides > 0).sum()), int((sides < 0).sum()), int((sides == 0).sum())
    # Keep only the readings that are not on the median.
    signs = sides[sides != 0]
    # Start the run counters at zero.
    runs = longest = 0
    # Start with no previous sign.
    prev, cur = 0, 0
    # Loop over each sign.
    for sg in signs:
        # Extend the current run or start a new one.
        cur = cur + 1 if sg == prev else 1
        # Count a new run when the sign changes.
        runs += int(sg != prev)
        # Remember this sign.
        prev = sg
        # Keep the longest run so far.
        longest = max(longest, cur)
    # Check whether only one reading is off the median.
    if n1 + n2 == 1:                                   # the variance denominator (n1 + n2 - 1) would be zero
        # If so, stop because there is too little data.
        raise InsufficientData(1, 2, "Only one reading lies off the median, so the runs test has no variance")
    # Check whether one side is empty.
    if n1 == 0 or n2 == 0:
        # If so, work out the reason.
        reason = "all readings are equal" if n1 + n2 == 0 else "test undefined: all readings lie on one side of the median"
        # Return a result with no test.
        return RunChartResult(med, sides.tolist(), n1, n2, n0, runs, 0.0 if n1 + n2 == 0 else 1.0, longest, None, None, None,
                              # Add the reason and its code.
                              None, reason, "ALL_EQUAL" if n1 + n2 == 0 else "ONE_SIDED")
    # Work out the expected number of runs.
    expected = 2.0 * n1 * n2 / (n1 + n2) + 1.0
    # Work out the variance of the number of runs.
    var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2) / ((n1 + n2) ** 2 * (n1 + n2 - 1.0))
    # Work out the z value.
    z = (runs - expected) / float(np.sqrt(var)) if var > 0 else None
    # Check whether both counts are small enough for the exact test.
    if n1 <= RUN_EXACT_MAX_N and n2 <= RUN_EXACT_MAX_N:
        # If so, work out the exact distribution.
        pmf = _runs_pmf(n1, n2)
        # Add up the probability of this many runs or fewer.
        lower = sum(p for r, p in pmf.items() if r <= runs)
        # Add up the probability of this many runs or more.
        upper = sum(p for r, p in pmf.items() if r >= runs)
        # Take twice the smaller tail as the p-value.
        p_value, method = min(1.0, 2.0 * min(lower, upper)), "exact"
    # Otherwise, check whether a z value exists.
    elif z is not None:
        # If so, work out the p-value from the normal curve.
        p_value, method = float(2.0 * norm.sf(abs(z))), "normal"
    # Otherwise.
    else:
        # There is no p-value.
        p_value, method = None, None
    # Start with no reason code.
    code = None
    # Check whether there are too few readings.
    if len(x) < RUN_MIN_READINGS:
        # If so, give no verdict and the reason "too few readings".
        verdict, reason, code = None, "too few readings to judge", "TOO_FEW_READINGS"
    # Otherwise, check whether there is no p-value.
    elif p_value is None:
        # If so, give no verdict and the reason "test undefined".
        verdict, reason, code = None, "test undefined", "TEST_UNDEFINED"
    # Otherwise.
    else:
        # Choose "random", "too few runs" or "too many runs".
        verdict = "random" if p_value >= RUN_ALPHA else ("too_few_runs" if runs < expected else "too_many_runs")
        # Add no reason.
        reason = None
    # Return the full result.
    return RunChartResult(med, sides.tolist(), n1, n2, n0, runs, expected, longest, z, p_value, method, verdict, reason, code)


# Set the default zone weights.
ZONE_DEFAULT_WEIGHTS = (1, 2, 4, 8)       # |z| < 1, 1 <= |z| < 2, 2 <= |z| < 3, |z| >= 3   (Jaehn)
# Set the default score that gives a signal.
ZONE_DEFAULT_THRESHOLD = 8
# Set the zone names.
ZONE_LABELS = ("C", "B", "A", "OUT")


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define one point of the zone chart.
class ZonePoint:
    # Store the z value.
    z: float
    # Store the zone name.
    zone: str                # 'C' | 'B' | 'A' | 'OUT'
    # Store which side of the centre line it is on.
    side: str                # 'above' | 'below'
    # Store the weight of the zone.
    weight: int
    # Store the running score.
    score: int               # S_i (the value that triggered the signal is kept on the signal point)
    # Store whether it gives a signal.
    signal: bool
    # Store where the scoring run started.
    start: int               # index of the first point of the scoring run this point belongs to


# Define a function that checks the zone chart settings.
def validate_zone_config(weights, threshold) -> tuple[tuple[int, ...], int]:
    # Describe the rule.
    """Weights (four) and threshold must be positive whole numbers: zero, negative, fractional, text or None raise BadArgument (400)."""
    # Define a helper that checks one number is a positive whole number.
    def whole(v, name):
        # Check whether the value is not valid.
        if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not np.isfinite(v) or int(v) != v or v < 1:
            # If so, stop with an error.
            raise BadArgument(f"{name} must be a positive whole number, got {v!r}")
        # Return the value as a whole number.
        return int(v)
    # Start a block to catch errors.
    try:
        # Turn the weights into a tuple.
        w = tuple(weights)
    # If that fails, handle the error.
    except TypeError:
        # Stop with an error saying four whole numbers are needed.
        raise BadArgument("weights must be four positive whole numbers [wC, wB, wA, wOUT]") from None
    # Check whether there are not four weights.
    if len(w) != 4:
        # If so, stop with an error.
        raise BadArgument("weights must be four positive whole numbers [wC, wB, wA, wOUT]")
    # Return the checked weights and threshold.
    return tuple(whole(v, "a weight") for v in w), whole(threshold, "the threshold")


# Define a function that builds the zone chart.
def zone_chart(values, cl: float, sigma: float, weights=ZONE_DEFAULT_WEIGHTS, threshold: int = ZONE_DEFAULT_THRESHOLD) -> list[ZonePoint]:
    # Describe the formulas and the scoring rule.
    """Zone control chart (Jaehn). z = (x - CL) / sigma; weight by zone: |z| < 1 -> wC, 1 <= |z| < 2 -> wB, 2 <= |z| < 3 -> wA,
    |z| >= 3 -> wOUT (default 1-2-4-8; the boundary values 1, 2, 3 belong to the outer zone). The score S_i = S_(i-1) + w_i while
    consecutive points stay on the same side of CL; a point on the other side restarts it at its own weight. A point exactly on
    CL keeps the previous side (the first point counts as 'above') and scores the zone-C weight. Signal when S_i >= threshold
    (default 8); after a signal the score resets to 0, so the next point starts at its own weight. sigma = 0 raises
    ZeroVariance."""
    # Check the settings.
    w, thr = validate_zone_config(weights, threshold)
    # Check whether sigma is not a finite positive number.
    if not (np.isfinite(sigma) and sigma > 0):
        # If so, stop because no zones can be formed.
        raise ZeroVariance("sigma is 0, so no zones can be formed")
    # Start an empty list of points.
    out: list[ZonePoint] = []
    # Start with no previous side.
    prev_side: str | None = None
    # Start the score and the run start at zero.
    score, start = 0, 0
    # Loop over each reading with its position.
    for i, x in enumerate(np.asarray(values, dtype="float64")):
        # Work out the z value.
        z = float((x - cl) / sigma)
        # Take its size.
        a = abs(z)
        # Find which zone it is in.
        k = 0 if a < 1.0 else 1 if a < 2.0 else 2 if a < 3.0 else 3
        # Find which side of the centre line it is on.
        side = "above" if z > 0 else "below" if z < 0 else (prev_side or "above")
        # Check whether a new scoring run starts here.
        if prev_side is None or side != prev_side or score == 0:
            # If so, reset the score to this point's weight.
            score, start = w[k], i
        # Otherwise.
        else:
            # Add this point's weight to the score.
            score += w[k]
        # Check whether the score reaches the threshold.
        signal = score >= thr
        # Add the point with its zone, side, weight and score.
        out.append(ZonePoint(z, ZONE_LABELS[k], side, w[k], score, signal, start))
        # Check whether this point is a signal.
        if signal:
            # If so, reset the side and the score.
            prev_side, score = None, 0
        # Otherwise.
        else:
            # Remember the side.
            prev_side = side
    # Return the points.
    return out


# Define a function that works out the average run length of the zone chart.
def zone_chart_arl(weights=ZONE_DEFAULT_WEIGHTS, threshold: int = ZONE_DEFAULT_THRESHOLD) -> float:
    # Describe the method.
    """In-control average run length (readings to the first signal) of the zone chart for independent standard normal readings:
    exact, from the finite Markov chain of states (side, score < threshold). Zone probabilities per side: C = P(0 < z < 1),
    B = P(1 <= z < 2), A = P(2 <= z < 3), OUT = P(z >= 3)."""
    # Import the normal distribution.
    from scipy.stats import norm
    # Check the settings.
    w, thr = validate_zone_config(weights, threshold)
    # Set the zone edges.
    edges = [0.0, 1.0, 2.0, 3.0, np.inf]
    # Work out the probability of each zone on one side.
    p = [float(norm.cdf(edges[j + 1]) - norm.cdf(edges[j])) for j in range(4)]       # one side
    # List the possible states of the scoring process.
    states = [(sd, s) for sd in (0, 1) for s in range(1, thr)]
    # Give each state a number.
    index = {st: i for i, st in enumerate(states)}
    # Count the states.
    m = len(states)
    # Start with an identity matrix.
    A = np.eye(m)
    # Start with a column of ones.
    b = np.ones(m)
    # Loop over each state.
    for (sd, s), i in index.items():
        # Loop over the two sides.
        for sd2 in (0, 1):
            # Loop over the four zones.
            for k in range(4):
                # Work out the new score.
                ns = s + w[k] if sd2 == sd else w[k]
                # Check whether it stays below the threshold.
                if ns < thr:
                    # If so, remove that probability from the matrix.
                    A[i, index[(sd2, ns)]] -= p[k]
    # Solve the equations.
    e = np.linalg.solve(A, b)
    # Start the run length at 1.
    arl = 1.0
    # Loop over the two sides.
    for sd2 in (0, 1):
        # Loop over the four zones.
        for k in range(4):
            # Check whether the weight stays below the threshold.
            if w[k] < thr:
                # If so, add its contribution.
                arl += p[k] * e[index[(sd2, w[k])]]
    # Return the average run length.
    return float(arl)


# Set the number of green readings needed to qualify.
PRECONTROL_QUALIFY_GREENS = 5


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the pre-control chart.
class PreControlResult:
    # Store the lower specification limit.
    lsl: float | None
    # Store the upper specification limit.
    usl: float | None
    # Store the lower pre-control line.
    pc_low: float | None             # lower pre-control line (LSL + T/4, or the half-way line of a lower-only specification)
    # Store the upper pre-control line.
    pc_high: float | None            # upper pre-control line (LSL + 3T/4, ...)
    # Store whether the specification is one-sided.
    one_sided: bool
    # Store the colour of each reading.
    colours: list[str]               # 'green' | 'yellow' | 'red'
    # Store the side of each reading.
    sides: list[str | None]          # 'low' | 'high' for yellow / red, None for green
    # Store the decisions.
    decisions: list[tuple[int, str]] # (index of the reading the decision is made at, decision)


# Define a function that gives the colour of one reading.
def precontrol_colour(x: float, lsl, usl, pc_low, pc_high) -> tuple[str, str | None]:
    # Describe the colour rules.
    """Boundaries belong to the inner colour: a reading exactly on a pre-control line is green, exactly on a specification
    limit is yellow. Red is strictly outside the specification."""
    # Check whether the reading is above the upper specification limit.
    if usl is not None and x > usl:
        # If so, return red on the high side.
        return "red", "high"
    # Check whether the reading is below the lower specification limit.
    if lsl is not None and x < lsl:
        # If so, return red on the low side.
        return "red", "low"
    # Check whether the reading is above the upper pre-control line.
    if pc_high is not None and x > pc_high:
        # If so, return yellow on the high side.
        return "yellow", "high"
    # Check whether the reading is below the lower pre-control line.
    if pc_low is not None and x < pc_low:
        # If so, return yellow on the low side.
        return "yellow", "low"
    # Otherwise, return green.
    return "green", None


# Define a function that builds the pre-control chart.
def pre_control_chart(values, lsl, usl, target=None, segments=None) -> PreControlResult:
    # Describe the lines, the colours and the decision rules.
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
    # Turn the readings into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether they are not a finite flat list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether both limits exist.
    if lsl is not None and usl is not None:
        # Check whether the lower limit is not below the upper.
        if lsl >= usl:
            # If so, stop with an error.
            raise InvalidInput("LSL must be below USL")
        # Work out the width of the specification.
        t = usl - lsl
        # Work out the two pre-control lines at a quarter and three quarters.
        pc_low, pc_high, one = lsl + t / 4.0, lsl + 3.0 * t / 4.0, False
    # Otherwise, check whether only the upper limit and a target exist.
    elif usl is not None and target is not None:
        # If so, work out the single line half way between the target and the limit.
        pc_low, pc_high, one = None, target + (usl - target) / 2.0, True
    # Otherwise, check whether only the lower limit and a target exist.
    elif lsl is not None and target is not None:
        # If so, work out the single line half way between the limit and the target.
        pc_low, pc_high, one = lsl + (target - lsl) / 2.0, None, True
    # Otherwise.
    else:
        # Stop with an error asking for the specification.
        raise ValueError("a two-sided specification, or one limit plus the target, is required")
    # Start empty lists of colours and sides.
    colours, sides = [], []
    # Loop over each reading.
    for v in x:
        # Work out its colour and side.
        c, sd = precontrol_colour(float(v), lsl, usl, pc_low, pc_high)
        # Add them to the lists.
        colours.append(c); sides.append(sd)
    # Start an empty list of decisions.
    decisions: list[tuple[int, str]] = []
    # Start in qualifying mode with no streak and no pair.
    qualifying, streak, pair = True, 0, []
    # Turn the segments into a list, if given.
    seg = None if segments is None else list(segments)
    # Check whether the number of segments differs from the number of readings.
    if seg is not None and len(seg) != len(colours):
        # If so, stop with an error.
        raise ValueError("segments must have one entry per value")
    # Loop over each colour with its position.
    for i, c in enumerate(colours):
        # Check whether a new segment starts here.
        if seg is not None and i > 0 and seg[i] != seg[i - 1]:
            # If so, go back to qualifying and clear the streak and the pair.
            qualifying, streak, pair = True, 0, []                  # a break event: nothing carries across it
        # Check whether the process is still qualifying.
        if qualifying:
            # Check whether the reading is green.
            if c == "green":
                # If so, add one to the streak.
                streak += 1
                # Check whether the streak is long enough.
                if streak == PRECONTROL_QUALIFY_GREENS:
                    # If so, record "qualified" and switch to running mode.
                    decisions.append((i, "qualified")); qualifying, pair = False, []
                # Otherwise.
                else:
                    # Record "qualifying".
                    decisions.append((i, "qualifying"))
            # Otherwise, check whether the reading is red.
            elif c == "red":
                # If so, record "stop red" and clear the streak.
                decisions.append((i, "stop_red")); streak = 0
            # Otherwise, the reading is yellow.
            else:
                # Record "qualifying" and clear the streak.
                decisions.append((i, "qualifying")); streak = 0
            # Move on to the next reading.
            continue
        # Add this reading to the pair being judged.
        pair.append(i)
        # Check whether the reading is red or the pair is complete.
        if c == "red" or len(pair) == 2:
            # Collect the colours of the pair.
            cs = [colours[j] for j in pair]
            # Check whether any is red.
            if "red" in cs:
                # If so, the decision is "stop red".
                d = "stop_red"
            # Otherwise, check whether both are yellow.
            elif cs == ["yellow", "yellow"]:
                # If so, choose "adjust" for the same side or "stop variation" for opposite sides.
                d = "adjust" if sides[pair[0]] == sides[pair[1]] else "stop_variation"
            # Otherwise.
            else:
                # The decision is "continue".
                d = "continue"
            # Record the decision.
            decisions.append((i, d))
            # Start a new pair.
            pair = []
            # Check whether the process must stop or adjust.
            if d != "continue":
                # If so, go back to qualifying.
                qualifying, streak = True, 0
    # Return the result.
    return PreControlResult(lsl, usl, pc_low, pc_high, one, colours, sides, decisions)


# Set the number of results needed for non-provisional lines.
LJ_MIN_RESULTS = 20


# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the Levey-Jennings chart.
class LeveyJenningsResult:
    # Store the number of results.
    n: int
    # Store the mean.
    mean: float
    # Store the standard deviation.
    s: float                 # overall sample standard deviation (divisor n - 1), not a moving-range sigma
    # Store the lines at minus and plus 1, 2 and 3 standard deviations.
    lines: dict[str, float]  # minus3, minus2, minus1, plus1, plus2, plus3
    # Store whether the lines are provisional.
    provisional: bool        # fewer than 20 baseline results


# Define a function that builds the Levey-Jennings chart.
def levey_jennings_chart(values) -> LeveyJenningsResult:
    # Describe the lines and the errors.
    """Levey-Jennings lines from the baseline results of one control level / lot: mean x_bar and sample standard deviation s
    (divisor n - 1; the overall s), lines x_bar +/- k s for k = 1, 2, 3, then fixed. Fewer than 20 results give provisional lines.
    Fewer than 2 results raise InsufficientData(n, 2); s = 0 raises ZeroVariance. Not rounded."""
    # Turn the results into an array.
    x = np.asarray(values, dtype="float64")
    # Check whether they are not a finite flat list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If so, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether there are fewer than 2 results.
    if len(x) < 2:
        # If so, stop because there is too little data.
        raise InsufficientData(len(x), 2)
    # Work out the sample standard deviation.
    s = float(np.std(x, ddof=1))
    # Check whether it is zero.
    if s == 0.0:
        # If so, stop because no lines can be drawn.
        raise ZeroVariance("All control results are equal (s = 0), so no lines can be drawn")
    # Work out the mean.
    m = float(np.mean(x))
    # Work out the six lines around the mean.
    lines = {"minus3": m - 3 * s, "minus2": m - 2 * s, "minus1": m - s, "plus1": m + s, "plus2": m + 2 * s, "plus3": m + 3 * s}
    # Return the result.
    return LeveyJenningsResult(len(x), m, s, lines, len(x) < LJ_MIN_RESULTS)


# ---------------------------------------------------------------- modified (acceptance) limits

# Make the next class a simple frozen data holder.
@dataclass(frozen=True)
# Define the result of the modified limits calculation.
class ModifiedLimitsResult:
    # Store the subgroup size.
    n: int
    # Store the within-subgroup sigma.
    sigma_within: float
    # Store the largest acceptable fraction nonconforming.
    delta: float                 # largest acceptable fraction nonconforming
    # Store the false alarm probability per side.
    alpha: float                 # type-I error per side
    # Store the z value of that fraction.
    z_delta: float | None
    # Store the z value of the false alarm probability.
    z_alpha: float | None
    # Store the furthest acceptable upper mean.
    mu_upper: float | None       # furthest acceptable mean: USL - Z_delta sigma
    # Store the furthest acceptable lower mean.
    mu_lower: float | None       # LSL + Z_delta sigma
    # Store the upper limit.
    ucl: float | None            # USL - (Z_delta - Z_alpha / sqrt(n)) sigma
    # Store the lower limit.
    lcl: float | None            # LSL + (Z_delta - Z_alpha / sqrt(n)) sigma
    # Store the capability index Cp.
    cp: float | None
    # Store whether the limits are possible.
    feasible: bool
    # Store the reason when the limits are missing.
    reason_code: str | None = None   # QUANTILE_UNDEFINED when Z_delta / Z_alpha is not finite: no limit is returned


# Define a function that works out modified (acceptance) limits.
def modified_limits_acceptance_control_chart(usl: float | None, lsl: float | None, sigma_within: float, n: int, delta: float = 0.01, alpha: float = 0.00135) -> ModifiedLimitsResult:
    # Describe the formulas and the errors.
    """Modified (acceptance) limits for a highly capable process (Montgomery; ISO 7870-3). Z_delta = Phi^-1(1 - delta), Z_alpha = Phi^-1(1 - alpha) (alpha = 0.00135 gives
    Z_alpha = 3). The furthest acceptable means are mu_U = USL - Z_delta sigma and mu_L = LSL + Z_delta sigma; the limits for subgroup means are
    UCL = USL - (Z_delta - Z_alpha / sqrt(n)) sigma and LCL = LSL + (Z_delta - Z_alpha / sqrt(n)) sigma, sigma the within sigma. A one-sided specification gives only the
    corresponding limit. No specification limit -> 409 SPEC_REQUIRED; UCL <= LCL (two-sided) -> 409 NO_FEASIBLE_LIMITS (never crossed limits); delta, alpha outside (0, 1), n < 1 or sigma <= 0 -> InvalidInput."""
    # Import the statistics tools from scipy.
    from scipy import stats
    # Check whether neither specification limit exists.
    if usl is None and lsl is None:
        # If so, stop because a specification limit is required.
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    # Check whether the upper limit is not above the lower limit.
    if usl is not None and lsl is not None and not usl > lsl:
        # If so, stop with an error.
        raise InvalidInput("USL must be above LSL")
    # Check whether delta or alpha is not strictly between 0 and 1.
    if not (0.0 < delta < 1.0 and 0.0 < alpha < 1.0):
        # If so, stop with an error.
        raise InvalidInput("delta and alpha must lie strictly between 0 and 1")
    # Check whether n is not a whole number of at least 1.
    if isinstance(n, bool) or int(n) != n or n < 1:
        # If so, stop with an error.
        raise InvalidInput("n must be an integer >= 1")
    # Check whether sigma is not a finite positive number.
    if not (np.isfinite(sigma_within) and sigma_within > 0):
        # If so, stop with an error.
        raise InvalidInput("sigma_within must be finite and above 0")
    # Work out the two z values.
    z_d, z_a = float(stats.norm.ppf(1.0 - delta)), float(stats.norm.ppf(1.0 - alpha))
    # Check whether either is not finite.
    if not (np.isfinite(z_d) and np.isfinite(z_a)):                         # a non-finite normal quantile never reaches the client
        # If so, return a result with no limits and a reason.
        return ModifiedLimitsResult(int(n), float(sigma_within), float(delta), float(alpha), None, None, None, None, None, None, None, False, "QUANTILE_UNDEFINED")
    # Work out the distance from the specification limit to the control limit.
    k = (z_d - z_a / float(np.sqrt(n))) * sigma_within
    # Work out the furthest acceptable upper mean.
    mu_u = None if usl is None else float(usl) - z_d * sigma_within
    # Work out the furthest acceptable lower mean.
    mu_l = None if lsl is None else float(lsl) + z_d * sigma_within
    # Work out the upper control limit.
    ucl = None if usl is None else float(usl) - k
    # Work out the lower control limit.
    lcl = None if lsl is None else float(lsl) + k
    # Work out whether the limits are possible (the upper above the lower).
    feasible = bool(ucl is None or lcl is None or ucl > lcl)
    # Check whether they are not.
    if not feasible:
        # If so, stop because the limits would cross.
        raise PreconditionFailed("NO_FEASIBLE_LIMITS", f"The process is too variable for the specification: modified limits would cross: UCL {ucl:.4f} is not above LCL {lcl:.4f}", ucl=ucl, lcl=lcl)
    # Work out the capability index Cp, if both limits exist.
    cp = None if usl is None or lsl is None else (float(usl) - float(lsl)) / (6.0 * sigma_within)
    # Return the result.
    return ModifiedLimitsResult(int(n), float(sigma_within), float(delta), float(alpha), z_d, z_a, mu_u, mu_l, ucl, lcl, cp, True)
