# Start of the file description: the registry of chart types, each with how its points are taken and how its limits are worked out.
"""Chart-type registry. Each chart-type row adds ONE entry: how its plotted points are taken from the
prepared measurements and its Phase I limit function. Pure, synchronous, float64, no I/O.

I_MR (individuals chart; the moving-range chart is a separate chart-type row):
  CL = mean(x);  MRbar = mean(|x_i - x_(i-1)|);  sigma = MRbar / d2(2)  (estimate_sigma(x, 'mr'))
  UCL = CL + E2(2) * MRbar (= CL + 3 sigma);  LCL = CL - E2(2) * MRbar.   At least 2 points.
"""
# Import dataclass, a shortcut for making simple data holder classes.
from dataclasses import dataclass
# Import Callable, used to describe values that are functions.
from typing import Callable

# Import numpy, a library for number calculations.
import numpy as np
# Import pandas, a library for working with tables of data.
import pandas as pd

# Import the SPC constants.
from app.spc import constants
# Import the function that estimates sigma.
from app.spc.sigma import estimate_sigma


# Mark the next class as a frozen data class, so its values cannot change after it is made.
@dataclass(frozen=True)
# Define the result of a limit calculation.
class LimitResult:
    # The centre line.
    cl: float
    # The upper control limit.
    ucl: float
    # The lower control limit.
    lcl: float
    # The sigma used.
    sigma: float
    # The name of the method used for sigma.
    sigma_method: str
    # The number of points used.
    n_points: int


# Mark the next class as a frozen data class.
@dataclass(frozen=True)
# Define the points that a chart plots.
class PlotPoints:
    # The id of each point.
    point_ids: np.ndarray   # int64
    # The time of each point.
    times: pd.Series        # datetime64, same order
    # The value of each point; subgroup means for subgroup charts.
    values: np.ndarray      # float64 (subgroup means for subgroup charts)
    # The size of each subgroup; only for subgroup charts.
    n: np.ndarray | None = None             # subgroup sizes (subgroup charts only)
    # The standard deviation of each subgroup; empty for a single reading.
    s: np.ndarray | None = None             # subgroup standard deviations, NaN for n = 1
    # The subgroup numbers, starting at 1, in time order.
    subgroup_ids: np.ndarray | None = None  # 1-based numbers in time order
    # The range of each subgroup; empty for a single reading.
    r: np.ndarray | None = None             # subgroup ranges, NaN for n = 1


# Mark the next class as a frozen data class.
@dataclass(frozen=True)
# Define one chart type with all its settings.
class ChartType:
    # The code of the chart type.
    code: str
    # The function that takes the plotted points from the readings.
    plot_points: Callable[[pd.DataFrame], PlotPoints]
    # The function that calculates trial limits from values only; none if there is no trial route.
    limits: Callable[[np.ndarray], LimitResult] | None   # values only (Phase I trial limits); None = no trial route
    # The function that calculates limits from all the plotted points.
    limits_for: Callable[["PlotPoints"], LimitResult]    # limits from the whole set of plotted points
    # Whether the points are subgroup statistics.
    subgroup_chart: bool = False                         # points are subgroup statistics
    # A check that raises an error when the points do not fit the chart.
    check: Callable[["PlotPoints"], None] | None = None  # raises when the points do not fit the chart (400 / 409)
    # Which spread chart must be in control before X-bar signals show.
    spread_gate: str | None = None                       # 'range' | 's': that chart must be in control before X-bar signals show
    # Whether the limits are probability limits (the S-squared chart).
    probability_limits: bool = False                     # S2 chart: chi-square limits per point, no z / zone rules
    # Whether between-subgroup diagnostics are shown.
    between_diagnostics: bool = False                    # XBAR_BETWEEN: ratio and sigma-method notices
    # How the average range follows from the stored sigma.
    range_basis: str = "xbar"                            # how R_bar follows from the stored sigma: 'xbar' | 'median'
    # Whether this is a standardised attribute chart (P or U).
    zattr: str | None = None                             # Z_P / Z_U: standardised attribute chart, 'P' | 'U'
    # Whether this is a Laney chart (P or U).
    laney: str | None = None                             # LANEY_P / LANEY_U: 'P' | 'U'
    # Whether this is the conforming-items-between-defectives chart.
    ccc: bool = False                                   # CCC_CHART: conforming items between defectives
    # Whether this is the demerit chart.
    d_chart: bool = False                               # D_CHART: demerit (weighted defect classes per unit)
    # Whether this is the time between events chart.
    t_chart: bool = False                               # T_CHART: time between rare events, y = t^(1/3.6)
    # Whether this is the units between events chart.
    g_chart: bool = False                                # G_CHART: units / time between rare events (geometric)
    # Whether this is the defects per unit chart.
    u_chart: bool = False                                # U_CHART: defects per unit, varying amount inspected
    # Whether this is the defect counts chart.
    c_chart: bool = False                                # C_CHART: defect counts in units of constant size (Poisson)
    # Whether this is the defective counts chart.
    np_chart: bool = False                               # NP_CHART: defective counts, constant sample size
    # Whether this is the proportion defective chart.
    p_chart: bool = False                                # P_CHART: proportion defective from V_INSPECTION
    # Whether this is the EWMA prediction chart.
    ewma_pred: bool = False                              # EWMA_PRED: one-step-ahead forecast errors, lambda fitted on the baseline
    # Whether this is the CUSUM chart.
    cusum: bool = False                                  # CUSUM: tabular CUSUM, k / h from CUSUM_K / CUSUM_H
    # Whether this is the EWMA chart.
    ewma: bool = False                                   # EWMA: time-varying limits, lambda / L from the chart config
    # Whether this is the Levey-Jennings chart.
    levey: bool = False                                  # LEVEY_JENNINGS: lines mean +/- k s, 1_3s / 1_2s_warning, one control level
    # Whether the chart needs a single stream of readings.
    single_stream: bool = False
    # Whether this is the zone chart.
    zone: bool = False                                   # ZONE: Jaehn zone chart on the individuals' I-MR limits
    # Whether the limits are shown as standardised values.
    standardized: bool = False                           # XBAR_Z: limits shown as Z 0, +/-3 with mu and sigma_within
    # Whether this is the short-run standardised chart.
    zmr: bool = False                                    # ZMR: short-run standardised individuals (Z-MR)
    # Whether this is the autoregressive residual chart.
    residual: bool = False                               # RESIDUAL_AR1: AR(1) residuals of autocorrelated individuals
    # Whether this is the trend chart.
    trend: bool = False                                  # TREND: regression line on t_index; fitted from the baseline each call
    # Whether this is the three-way chart.
    three_way: bool = False                              # THREE_WAY: means / MR of means / within panels + variance components
    # Whether the chart uses a span (the moving average chart).
    uses_span: bool = False                              # MAMR: the span w is the chart's SUBGROUP_SIZE
    # Whether subgroups with a large range are flagged (the midrange chart).
    range_flag: bool = False                             # MIDRANGE: flag subgroups whose R exceeds the R-chart UCL (no blocking)
    # Whether the limits use the overall sigma.
    overall_limits: bool = False                         # I_OVERALL: sigma = s; only beyond_limit; sigma_mr / ratio notices
    # Whether this is the individuals chart.
    individuals: bool = False                            # I_MR: one stream, autocorrelation / normality notices
    # The sigma methods that can be chosen; the first is the default.
    sigma_methods: tuple[str, ...] = ()                  # selectable sigma methods, default first (freeze / trial series)
    # The methods where the stored sigma gives limits for each point.
    per_point_methods: tuple[str, ...] = ()              # stored sigma is a within sigma: limits per point from n
    # The methods where the stored sigma refers to the baseline subgroup size.
    reference_n_methods: tuple[str, ...] = ()            # stored sigma is sigma_xbar at the baseline n
    # With fewer baseline subgroups than this, the limits are trial limits.
    trial_below_k: int | None = None                     # fewer baseline subgroups than this: limits are trial
    # Whether this is the modified (acceptance) chart.
    modified: bool = False                               # MODIFIED: acceptance (modified) limits from the specification and the within sigma; beyond_limit only


# Define the function that takes the points of an individuals chart.
def imr_plot_points(frame: pd.DataFrame) -> PlotPoints:
    # Renumber the rows of the readings.
    f = frame.reset_index(drop=True)
    # Build the plotted points.
    return PlotPoints(
        # Use the reading ids as the point ids.
        f["MEASUREMENT_ID"].to_numpy(dtype="int64"),
        # Use the measurement times.
        f["MEASURED_AT"],
        # Use the values as decimal numbers.
        f["VALUE"].to_numpy(dtype="float64"),
    )


# Define the limits for the moving average chart.
def mamr_limits(values: np.ndarray, span: int) -> LimitResult:
    # Description text: centre line, sigma from the moving range, and limits for a full window.
    """CL = mean x, sigma = MR_bar / d2(2) of the single readings, UCL/LCL = CL +/- 3 sigma / sqrt(span): the limits once the
    window is full (the early points are wider, per point)."""
    # Import the individuals chart calculation here, where it is needed.
    from app.spc.charts_variables import i_chart_individuals
    # Calculate the individuals chart for the values.
    r = i_chart_individuals(values, "mr")
    # Work out the half width of the limits for the span.
    half = 3.0 * r.sigma / float(np.sqrt(span))
    # Return the limits.
    return LimitResult(r.cl, r.cl + half, r.cl - half, r.sigma, "mr", r.n)


# Define the limits for the individuals chart with the overall sigma.
def i_overall_limits(values: np.ndarray) -> LimitResult:
    # Description text: centre line, sigma from the plain standard deviation, and limits of 3 sigma.
    """CL = mean x, sigma = s (no c4), UCL/LCL = CL +/- 3 s (i_chart_with_overall_limits)."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import i_chart_with_overall_limits
    # Calculate the chart with the overall sigma.
    r = i_chart_with_overall_limits(values)
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, "overall", r.n)


# Define the limits for the individuals chart.
def imr_limits(values: np.ndarray, sigma_method: str = "mr") -> LimitResult:
    # Description text: sigma from the average moving range or the median moving range.
    """Individuals chart (i_chart_individuals): CL = mean x, sigma = MR_bar / d2(2) ('mr') or median(MR) / 0.954
    ('median_mr'), UCL/LCL = CL +/- 3 sigma. InsufficientData below 2 points; ZeroVariance when sigma is 0."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import i_chart_individuals
    # Calculate the individuals chart with the chosen sigma method.
    r = i_chart_individuals(values, sigma_method)
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, r.sigma_method, r.n)


# Define the function that takes one point per subgroup.
def xbar_s_variable_plot_points(frame: pd.DataFrame, statistic: str = "mean") -> PlotPoints:
    # Description text: the mean, the size and the standard deviation of each subgroup.
    """One point per subgroup (SUBGROUP_KEY), in time order: xbar, n, s (NaN for n = 1). The point id is the
    MEASUREMENT_ID of the subgroup's last reading and t its time; subgroup_id numbers the subgroups from 1."""
    # If any reading has no subgroup key, do the next lines.
    if len(frame) and frame["SUBGROUP_KEY"].isna().any():            # mode 'column' needs SUBGROUP_ID on every reading: no silent fallback
        # Import the error here, where it is needed.
        from app.errors import PreconditionFailed
        # Count the readings without a subgroup key.
        n_missing = int(frame["SUBGROUP_KEY"].isna().sum())
        # Refuse because the chart takes its subgroups from that column.
        raise PreconditionFailed("SUBGROUP_ID_MISSING", f"{n_missing} reading(s) have no SUBGROUP_ID but the chart takes its subgroups from "
                                 # Tell the person what to supply instead.
                                 "that column (SUBGROUP_MODE 'column'): supply SUBGROUP_ID or choose subgroup size / time", n_missing=n_missing)
    # Keep only the readings that have a subgroup key.
    f = frame[frame["SUBGROUP_KEY"].notna()].reset_index(drop=True)
    # Make an empty list of decimal numbers.
    empty = np.array([], dtype="float64")
    # If there are no readings, do the next lines.
    if len(f) == 0:
        # Return empty points.
        return PlotPoints(np.array([], dtype="int64"), pd.Series([], dtype="datetime64[ns]"), empty,
                          # Fill the rest of the empty points.
                          np.array([], dtype="int64"), empty, np.array([], dtype="int64"), empty)
    # Start empty lists for ids, times, means, sizes, standard deviations and ranges.
    ids, times, xbar, n, sd, rg = [], [], [], [], [], []
    # Go through each subgroup in order.
    for _, g in f.groupby("SUBGROUP_KEY", sort=False):
        # Get the values of the subgroup.
        v = g["VALUE"].to_numpy(dtype="float64")
        # Use the id of the last reading as the point id.
        ids.append(int(g["MEASUREMENT_ID"].iloc[-1]))
        # Use the latest time of the subgroup.
        times.append(g["MEASURED_AT"].max())
        # Add the subgroup statistic: the median, the midrange or the mean.
        xbar.append(float(np.median(v)) if statistic == "median"
                    # The midrange is the average of the largest and the smallest value.
                    else float((np.max(v) + np.min(v)) / 2.0) if statistic == "midrange" else float(np.mean(v)))
        # Add the subgroup size.
        n.append(len(v))
        # Add the standard deviation, or empty for a single reading.
        sd.append(float(np.std(v, ddof=1)) if len(v) >= 2 else np.nan)
        # Add the range, or empty for a single reading.
        rg.append(float(np.max(v) - np.min(v)) if len(v) >= 2 else np.nan)
    # Return the plotted points.
    return PlotPoints(np.asarray(ids, dtype="int64"), pd.Series(pd.to_datetime(times)), np.asarray(xbar, dtype="float64"),
                      # Fill in the sizes, the standard deviations and the subgroup numbers.
                      np.asarray(n, dtype="int64"), np.asarray(sd, dtype="float64"),
                      # Fill in the ranges.
                      np.arange(1, len(ids) + 1, dtype="int64"), np.asarray(rg, dtype="float64"))


# Define the limits for the X-bar and S chart with variable subgroup sizes.
def xbar_s_variable_limits(pts: PlotPoints) -> LimitResult:
    # Description text: centre line is the weighted grand mean and sigma is the pooled standard deviation divided by c4.
    """CL = x double-bar (weighted by n), sigma = s_p / c4(d) (limits_for_variable_subgroup_sizes). The stored UCL/LCL are
    CL +/- 3 sigma / sqrt(mean n); the limits of each plotted subgroup are computed from CL, sigma and its own n."""
    # Import the calculation here, where it is needed.
    from app.spc.subgroups import limits_for_variable_subgroup_sizes
    # Calculate the limits for variable subgroup sizes.
    r = limits_for_variable_subgroup_sizes(pts.n, pts.values, pts.s)
    # Work out the half width of the limits for the average size.
    half = 3.0 * r.sigma / float(np.sqrt(np.mean(pts.n)))
    # Return the limits.
    return LimitResult(r.cl, r.cl + half, r.cl - half, r.sigma, "pooled_s_variable", len(pts.n))


# Define the function that takes the points of the median chart.
def median_plot_points(frame: pd.DataFrame) -> PlotPoints:
    # Description text: like X-bar and R, but the plotted value is the subgroup median.
    """As XBAR_R, but the plotted value is the subgroup median."""
    # Take the points with the median as the statistic.
    return xbar_r_plot_points(frame, "median")


# Define the function that takes the points of the midrange chart.
def midrange_plot_points(frame: pd.DataFrame) -> PlotPoints:
    # Description text: like X-bar and R, but the plotted value is the midrange.
    """As XBAR_R, but the plotted value is the midrange (max + min) / 2."""
    # Take the points with the midrange as the statistic.
    return xbar_r_plot_points(frame, "midrange")


# Define the check for the midrange chart.
def midrange_check(pts: PlotPoints) -> None:
    # Import the error here, where it is needed.
    from app.errors import InvalidInput
    # Run the usual X-bar and R check.
    xbar_r_check(pts)
    # If the subgroup size is above 6, do the next line.
    if len(pts.n) and int(pts.n[0]) > 6:
        # Refuse because the midrange chart is for sizes 2 to 6.
        raise InvalidInput(f"Subgroup size {int(pts.n[0])} is above 6: the midrange chart is for subgroups of 2 to 6")


# Define the limits of the midrange chart.
def midrange_limits(pts: PlotPoints, sigma_method: str = "midrange_within") -> LimitResult:
    # Description text: the centre is the mean of the midranges and the limits depend on the sigma method.
    """CL = mean of the midranges, UCL/LCL = CL +/- 3 e_M(n) R_bar / d2(n) (or 3 s(M)) (midrange_chart)."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import midrange_chart
    # Calculate the midrange chart.
    r = midrange_chart(pts.values, pts.r, pts.n, sigma_method)
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, r.sigma_method, r.k)


# Define the check for the median chart.
def median_check(pts: PlotPoints) -> None:
    # Import the error here, where it is needed.
    from app.errors import InvalidInput
    # Run the usual X-bar and R check.
    xbar_r_check(pts)
    # If the subgroup size is above 10, do the next line.
    if len(pts.n) and int(pts.n[0]) > 10:
        # Refuse because the median chart is for sizes 2 to 10.
        raise InvalidInput(f"Subgroup size {int(pts.n[0])} is above 10: the median chart is for subgroups of 2 to 10")


# Define the limits of the median chart.
def median_limits(pts: PlotPoints) -> LimitResult:
    # Description text: the centre is the mean of the medians and the limits use the A2-tilde factor.
    """CL = mean of the subgroup medians, UCL/LCL = CL +/- A2~(n) R_bar, sigma = A2~ R_bar / 3 (median_chart_x_r)."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import median_chart_x_r
    # Calculate the median chart.
    r = median_chart_x_r(pts.values, pts.r, pts.n)
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, "median_rbar", r.k)


# Define the function that takes the points of the X-bar and R chart.
def xbar_r_plot_points(frame: pd.DataFrame, statistic: str = "mean") -> PlotPoints:
    # Description text: an unfinished last subgroup is not a subgroup and is left out.
    """As XBAR_S_VARIABLE, but a trailing subgroup that did not reach the chart's size (SUBGROUP_INCOMPLETE) is not
    a subgroup and is left out."""
    # Take the points, leaving out incomplete subgroups if the column exists.
    return xbar_s_variable_plot_points(
        # Pass the statistic to use.
        frame[~frame["SUBGROUP_INCOMPLETE"].astype(bool)] if "SUBGROUP_INCOMPLETE" in frame else frame, statistic)


# Define the check for the X-bar and R chart.
def xbar_r_check(pts: PlotPoints) -> None:
    # If there are points, do the next lines.
    if len(pts.n):
        # Import the check here, where it is needed.
        from app.spc.charts_variables import check_constant_size
        # Check that all subgroups have the same size.
        check_constant_size(pts.n)


# Define the function that takes the points of the variance chart.
def s2_plot_points(frame: pd.DataFrame) -> PlotPoints:
    # Description text: subgroups of two or more readings; the plotted value is the variance.
    """Subgroups of two or more readings; the plotted value is the variance S^2 (a one-reading subgroup has none)."""
    # Take the usual subgroup points.
    p = xbar_r_plot_points(frame)
    # If every subgroup has just one reading, do the next lines.
    if len(p.n) and int(np.max(p.n)) < 2:
        # Import the error here, where it is needed.
        from app.errors import InvalidInput
        # Refuse because a single reading has no variance.
        raise InvalidInput("Subgroups of one reading have no variance; use the individuals chart I_MR")
    # Keep the subgroups with at least 2 readings.
    keep = p.n >= 2 if len(p.n) else np.array([], dtype=bool)
    # Return the points with the variance (standard deviation squared) as the value.
    return PlotPoints(p.point_ids[keep], p.times[keep].reset_index(drop=True), p.s[keep] ** 2, p.n[keep], p.s[keep],
                      # Keep the subgroup numbers and ranges of those subgroups too.
                      p.subgroup_ids[keep], p.r[keep])


# Define the check for the variance chart.
def s2_check(pts: PlotPoints) -> None:
    # If there are no points, do the next line.
    if len(pts.n) == 0:
        # Return; there is nothing to check.
        return                                  # window empty, or only one-reading subgroups (limits_for then raises)


# Define the limits of the variance chart.
def s2_limits(pts: PlotPoints) -> LimitResult:
    # Description text: the centre is the pooled variance and the limits come from the chi-square distribution.
    """CL = pooled variance, UCL/LCL = CL chi2(1 - alpha/2, alpha/2; df) / df with alpha = 0.0027 (s2_variance_chart)."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import s2_variance_chart
    # Calculate the variance chart.
    r = s2_variance_chart(pts.values, pts.n)
    # If the calculation gave a reason code, do the next lines.
    if r.reason_code is not None:                                # no limit row is built from an undefined quantile
        # Import the error here, where it is needed.
        from app.errors import LimitsInconsistent
        # Refuse because the limits are not defined.
        raise LimitsInconsistent(f"S2 limits undefined ({r.reason_code})")
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, "s2_chi2", r.k)


# Define the limits of the standardised X-bar chart.
def xbar_z_limits(pts: PlotPoints) -> LimitResult:
    # Description text: the stored row uses the grand mean and the pooled within sigma.
    """Stored row: CL = mu (weighted grand mean), sigma = pooled within sigma, UCL/LCL = mu +/- 3 sigma / sqrt(mean n) (the
    plotted Z uses the fixed limits 0, +/-3). standardized_x_bar_chart."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import standardized_x_bar_chart
    # Calculate the standardised chart.
    r = standardized_x_bar_chart(pts.values, pts.s, pts.n)
    # Work out the half width of the limits.
    half = 3.0 * r.sigma_within / float(np.sqrt(r.mean_n))
    # Return the limits.
    return LimitResult(r.mu, r.mu + half, r.mu - half, r.sigma_within, "standardized_pooled", r.k)


# Define the check for the X-bar and S chart.
def xbar_s_check(pts: PlotPoints) -> None:
    # If there are points and every subgroup has one reading, do the next lines.
    if len(pts.n) and int(np.max(pts.n)) < 2:
        # Import the error here, where it is needed.
        from app.errors import InvalidInput
        # Refuse because the chart needs subgroups of at least two readings.
        raise InvalidInput("Subgroups of one reading cannot form an X-bar/S chart; use the individuals chart I_MR")


# Define the limits of the X-bar and S chart.
def xbar_s_limits(pts: PlotPoints) -> LimitResult:
    # Description text: equal sizes use A3 times the average S; unequal sizes use the pooled form.
    """Equal n: CL = x double-bar, UCL/LCL = CL +/- A3 S_bar, sigma = sigma_xbar, method 'sbar'. Unequal n: the pooled per-point
    form, sigma = within sigma, method 'pooled_s_variable' (x_bar_chart_with_s)."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import x_bar_chart_with_s
    # Calculate the X-bar and S chart.
    r = x_bar_chart_with_s(pts.values, pts.s, pts.n)
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, r.sigma_method, r.k)


# Define the limits of the X-bar chart with between-subgroup limits.
def xbar_between_limits(pts: PlotPoints, sigma_method: str = "mr_of_means") -> LimitResult:
    # Description text: the centre is the mean of the means and sigma follows the chosen method.
    """CL = mean of the subgroup means, sigma of the chosen method, limits CL +/- 3 sigma
    (x_bar_chart_with_between_subgroup_limits)."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import x_bar_chart_with_between_subgroup_limits
    # Calculate the chart with the chosen sigma method.
    r = x_bar_chart_with_between_subgroup_limits(pts.values, pts.s, pts.n, sigma_method, pts.r)
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, r.sigma_method, r.k)


# Define the check for the three-way chart.
def three_way_check(pts: PlotPoints) -> None:
    # If there are points and every subgroup has one reading, do the next lines.
    if len(pts.n) and int(np.max(pts.n)) < 2:
        # Import the error here, where it is needed.
        from app.errors import InvalidInput
        # Refuse because the chart needs subgroups of at least two readings.
        raise InvalidInput("Subgroups of one reading cannot form a three-way chart; use the individuals chart I_MR")


# Define the limits of the three-way chart.
def three_way_limits(pts: PlotPoints) -> LimitResult:
    # Description text: the means panel uses the moving range of the means; equal means give no limits.
    """Means panel: CL = mean of the subgroup means, sigma = MR_bar(xbar) / d2(2), UCL/LCL = CL +/- 3 sigma. All means
    equal (sigma 0) gives no limits (ZeroVariance); the variance components are still available."""
    # Import the error here, where it is needed.
    from app.errors import ZeroVariance
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import three_way_chart_between_and_within
    # Calculate the three-way chart.
    r = three_way_chart_between_and_within(pts.values, pts.r, pts.s, pts.n)
    # If sigma of the means is zero, do the next lines.
    if r.sigma_xbar == 0.0:
        # Refuse because all means are equal and no limits can be made.
        raise ZeroVariance("All subgroup means are equal, so the means panel has no limits")
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma_xbar, "three_way", r.k)


# Define the limits of the X-bar and R chart.
def xbar_r_limits(pts: PlotPoints) -> LimitResult:
    # Description text: the centre is the grand mean and the limits use A2 times the average range.
    """CL = x double-bar; UCL/LCL = CL +/- A2 R_bar; sigma = R_bar / (d2 sqrt(n)) (x_bar_chart_with_r)."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import x_bar_chart_with_r
    # Calculate the X-bar and R chart.
    r = x_bar_chart_with_r(pts.values, pts.r, pts.n)
    # Return the limits.
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma_xbar, "rbar", r.k)


# Define the limits of the modified (acceptance) chart.
def modified_limits_for(pts: "PlotPoints", usl: float | None = None, lsl: float | None = None, delta: float = 0.01, alpha: float = 0.00135) -> LimitResult:
    # Description text: modified limits from the specification, the within sigma, delta and alpha.
    """Modified (acceptance) limits on subgroup means: sigma_within = R_bar / d2 of the baseline subgroups (the X-bar / R chart's within sigma), delta (0.01) and alpha (0.00135)
    as requested (request parameters); CL = the grand mean of the subgroup means. sigma is stored as sigma_xbar = sigma_within / sqrt(n) (as for XBAR_R).
    A one-sided specification gives only its limit (the other is None); no specification -> 409 SPEC_REQUIRED, limits that would cross -> 409 NO_FEASIBLE_LIMITS."""
    # Import the calculations here, where they are needed.
    from app.spc.charts_variables import modified_limits_acceptance_control_chart, x_bar_chart_with_r
    # Calculate the ordinary X-bar and R chart to get the within sigma.
    base = x_bar_chart_with_r(pts.values, pts.r, pts.n)
    # Calculate the modified limits.
    m = modified_limits_acceptance_control_chart(usl, lsl, base.sigma_within, base.n, delta, alpha)
    # If the calculation gave a reason code, do the next lines.
    if m.reason_code is not None:
        # Import the error here, where it is needed.
        from app.errors import PreconditionFailed
        # Refuse because the limits cannot be worked out.
        raise PreconditionFailed(m.reason_code, "The modified limits cannot be computed: a normal quantile is not finite for this delta / alpha")
    # Return the limits.
    return LimitResult(base.cl, m.ucl, m.lcl, base.sigma_xbar, "rbar_modified", base.k)


# Start the dictionary of all chart types.
CHART_TYPES: dict[str, ChartType] = {
    # Register the individuals chart with its points, its limits and the sigma methods.
    "I_MR": ChartType("I_MR", imr_plot_points, imr_limits, lambda pts, method="mr": imr_limits(pts.values, method),
                      # Choose the individuals settings and the sigma methods.
                      individuals=True, sigma_methods=("mr", "median_mr")),
    # Register the X-bar and S chart for variable subgroup sizes.
    "XBAR_S_VARIABLE": ChartType("XBAR_S_VARIABLE", xbar_s_variable_plot_points, None, xbar_s_variable_limits,
                                 # Choose the subgroup settings and the per-point method.
                                 subgroup_chart=True, per_point_methods=("pooled_s_variable",)),
    # Register the X-bar and R chart.
    "XBAR_R": ChartType("XBAR_R", xbar_r_plot_points, None, xbar_r_limits, subgroup_chart=True, check=xbar_r_check,
                        # Choose the spread gate and the trial limit rule.
                        spread_gate="range", trial_below_k=20),
    # Register the modified chart.
    "MODIFIED": ChartType("MODIFIED", xbar_r_plot_points, None, modified_limits_for, subgroup_chart=True, check=xbar_r_check, spread_gate="range", trial_below_k=20, modified=True),
    # Register the individuals chart with the overall sigma.
    "I_OVERALL": ChartType("I_OVERALL", imr_plot_points, i_overall_limits, lambda pts: i_overall_limits(pts.values),
                           # Choose the individuals and overall limit settings.
                           individuals=True, overall_limits=True, trial_below_k=30),
    # Register the median chart.
    "MEDIAN_XR": ChartType("MEDIAN_XR", median_plot_points, None, median_limits, subgroup_chart=True, check=median_check,
                           # Choose the spread gate and the range basis.
                           spread_gate="range", trial_below_k=20, range_basis="median"),
    # Register the midrange chart.
    "MIDRANGE": ChartType("MIDRANGE", midrange_plot_points, None, midrange_limits, subgroup_chart=True, check=midrange_check,
                          # Choose the trial limit rule and the range settings.
                          trial_below_k=20, range_flag=True, range_basis="midrange",
                          # Choose the sigma methods of the midrange chart.
                          sigma_methods=("midrange_within", "midrange_between")),
    # Register the moving average chart.
    "MAMR": ChartType("MAMR", imr_plot_points, None, lambda pts, span: mamr_limits(pts.values, span), subgroup_chart=True,
                      # Choose that it uses a span.
                      uses_span=True, trial_below_k=20),
    # Register the three-way chart.
    "THREE_WAY": ChartType("THREE_WAY", xbar_r_plot_points, None, three_way_limits, subgroup_chart=True, check=three_way_check,
                           # Choose the three-way settings.
                           trial_below_k=20, three_way=True),
    # Register the trend chart; its limits are worked out elsewhere.
    "TREND": ChartType("TREND", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the trend branch")),
                       # Choose the trend settings.
                       subgroup_chart=True, trend=True, trial_below_k=20),
    # Register the residual chart; its limits are worked out elsewhere.
    "RESIDUAL_AR1": ChartType("RESIDUAL_AR1", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the residual branch")),
                              # Choose the residual settings.
                              subgroup_chart=True, residual=True),
    # Register the short-run chart; its limits are worked out elsewhere.
    "ZMR": ChartType("ZMR", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the zmr branch")),
                     # Choose the short-run settings.
                     subgroup_chart=True, zmr=True),
    # Register the standardised X-bar chart.
    "XBAR_Z": ChartType("XBAR_Z", xbar_r_plot_points, None, xbar_z_limits, subgroup_chart=True, check=xbar_s_check,
                        # Choose the standardised settings.
                        trial_below_k=20, per_point_methods=("standardized_pooled",), standardized=True),
    # Register the variance chart.
    "S2": ChartType("S2", s2_plot_points, None, s2_limits, subgroup_chart=True, trial_below_k=20, probability_limits=True),
    # Register the X-bar chart with between-subgroup limits.
    "XBAR_BETWEEN": ChartType("XBAR_BETWEEN", xbar_r_plot_points, None, xbar_between_limits, subgroup_chart=True,
                              # Choose its sigma methods and diagnostics.
                              trial_below_k=20, sigma_methods=("mr_of_means", "overall_of_means"), between_diagnostics=True),
    # Register the X-bar and S chart.
    "XBAR_S": ChartType("XBAR_S", xbar_r_plot_points, None, xbar_s_limits, subgroup_chart=True, check=xbar_s_check,
                        # Choose the spread gate and the per-point method.
                        spread_gate="s", trial_below_k=20, per_point_methods=("pooled_s_variable",),
                        # Choose the reference size method.
                        reference_n_methods=("sbar",)),
}



# Define the limits of the Levey-Jennings chart.
def lj_limits(values: np.ndarray) -> LimitResult:
    # Description text: the centre is the mean and the limits are 3 standard deviations away.
    """CL = mean, sigma = s (overall, divisor n - 1), UCL/LCL = mean +/- 3 s (levey_jennings_chart)."""
    # Import the calculation here, where it is needed.
    from app.spc.charts_variables import levey_jennings_chart
    # Calculate the Levey-Jennings chart.
    r = levey_jennings_chart(values)
    # Return the limits.
    return LimitResult(r.mean, r.lines["plus3"], r.lines["minus3"], r.s, "overall", r.n)


# Register the EWMA chart; its limits are worked out elsewhere.
CHART_TYPES["EWMA"] = ChartType("EWMA", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the ewma branch")),
                                # Choose the EWMA settings.
                                subgroup_chart=True, single_stream=True, ewma=True, trial_below_k=None)

# Register the CUSUM chart; its limits are worked out elsewhere.
CHART_TYPES["CUSUM"] = ChartType("CUSUM", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the cusum branch")),
                                 # Choose the CUSUM settings.
                                 subgroup_chart=True, single_stream=True, cusum=True)

# Register the EWMA prediction chart; its limits are worked out elsewhere.
CHART_TYPES["EWMA_PRED"] = ChartType("EWMA_PRED", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the ewma_pred branch")),
                                     # Choose the EWMA prediction settings.
                                     subgroup_chart=True, single_stream=True, ewma_pred=True)

# Register the P chart; its limits are worked out elsewhere.
CHART_TYPES["P_CHART"] = ChartType("P_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the p_chart branch")),
                                   # Choose the P chart setting.
                                   p_chart=True)

# Register the NP chart; its limits are worked out elsewhere.
CHART_TYPES["NP_CHART"] = ChartType("NP_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the np_chart branch")),
                                    # Choose the NP chart setting.
                                    np_chart=True)

# Register the C chart; its limits are worked out elsewhere.
CHART_TYPES["C_CHART"] = ChartType("C_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the c_chart branch")),
                                   # Choose the C chart setting.
                                   c_chart=True)

# Register the U chart; its limits are worked out elsewhere.
CHART_TYPES["U_CHART"] = ChartType("U_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the u_chart branch")),
                                   # Choose the U chart setting.
                                   u_chart=True)

# Go through the two families P and U.
for _fam in ("P", "U"):
    # Register the Laney chart of this family.
    CHART_TYPES[f"LANEY_{_fam}"] = ChartType(f"LANEY_{_fam}", imr_plot_points, None,
                                             # Choose the Laney setting.
                                             lambda pts: (_ for _ in ()).throw(NotImplementedError("see the laney branch")), laney=_fam)

# Go through the two families P and U again.
for _fam in ("P", "U"):
    # Register the standardised chart of this family.
    CHART_TYPES[f"Z_{_fam}"] = ChartType(f"Z_{_fam}", imr_plot_points, None,
                                         # Choose the standardised attribute setting.
                                         lambda pts: (_ for _ in ()).throw(NotImplementedError("see the zattr branch")), zattr=_fam)

# Register the conforming-items-between-defectives chart.
CHART_TYPES["CCC_CHART"] = ChartType("CCC_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the ccc branch")),
                                     # Choose its setting and the trial limit rule.
                                     ccc=True, trial_below_k=20)
# Register the demerit chart.
CHART_TYPES["D_CHART"] = ChartType("D_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the d_chart branch")),
                                   # Choose its setting and the trial limit rule.
                                   d_chart=True, trial_below_k=20)
# Register the time between events chart.
CHART_TYPES["T_CHART"] = ChartType("T_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the t_chart branch")),
                                   # Choose its setting and the trial limit rule.
                                   t_chart=True, trial_below_k=20)
# Register the units between events chart.
CHART_TYPES["G_CHART"] = ChartType("G_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the g_chart branch")),
                                   # Choose its setting and the trial limit rule.
                                   g_chart=True, trial_below_k=20)

# Register the Levey-Jennings chart.
CHART_TYPES["LEVEY_JENNINGS"] = ChartType("LEVEY_JENNINGS", imr_plot_points, None, lambda pts: lj_limits(pts.values),
                                          # Choose its settings.
                                          subgroup_chart=True, trial_below_k=20, levey=True, single_stream=True)

# Import the dataclasses module under a private name.
import dataclasses as _dc

# Register the zone chart as a copy of the individuals chart with the zone setting on.
CHART_TYPES["ZONE"] = _dc.replace(CHART_TYPES["I_MR"], code="ZONE", zone=True)     # same freeze as I_MR: CL = mean, sigma = MR_bar / d2(2)
