"""Chart-type registry. Each chart-type row adds ONE entry: how its plotted points are taken from the
prepared measurements and its Phase I limit function. Pure, synchronous, float64, no I/O.

I_MR (individuals chart; the moving-range chart is a separate chart-type row):
  CL = mean(x);  MRbar = mean(|x_i - x_(i-1)|);  sigma = MRbar / d2(2)  (estimate_sigma(x, 'mr'))
  UCL = CL + E2(2) * MRbar (= CL + 3 sigma);  LCL = CL - E2(2) * MRbar.   At least 2 points.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from app.spc import constants
from app.spc.sigma import estimate_sigma


@dataclass(frozen=True)
class LimitResult:
    cl: float
    ucl: float
    lcl: float
    sigma: float
    sigma_method: str
    n_points: int


@dataclass(frozen=True)
class PlotPoints:
    point_ids: np.ndarray   # int64
    times: pd.Series        # datetime64, same order
    values: np.ndarray      # float64 (subgroup means for subgroup charts)
    n: np.ndarray | None = None             # subgroup sizes (subgroup charts only)
    s: np.ndarray | None = None             # subgroup standard deviations, NaN for n = 1
    subgroup_ids: np.ndarray | None = None  # 1-based numbers in time order
    r: np.ndarray | None = None             # subgroup ranges, NaN for n = 1


@dataclass(frozen=True)
class ChartType:
    code: str
    plot_points: Callable[[pd.DataFrame], PlotPoints]
    limits: Callable[[np.ndarray], LimitResult] | None   # values only (Phase I trial limits); None = no trial route
    limits_for: Callable[["PlotPoints"], LimitResult]    # limits from the whole set of plotted points
    subgroup_chart: bool = False                         # points are subgroup statistics
    check: Callable[["PlotPoints"], None] | None = None  # raises when the points do not fit the chart (400 / 409)
    spread_gate: str | None = None                       # 'range' | 's': that chart must be in control before X-bar signals show
    probability_limits: bool = False                     # S2 chart: chi-square limits per point, no z / zone rules
    between_diagnostics: bool = False                    # XBAR_BETWEEN: ratio and sigma-method notices
    range_basis: str = "xbar"                            # how R_bar follows from the stored sigma: 'xbar' | 'median'
    zattr: str | None = None                             # Z_P / Z_U: standardised attribute chart, 'P' | 'U'
    laney: str | None = None                             # LANEY_P / LANEY_U: 'P' | 'U'
    ccc: bool = False                                   # CCC_CHART: conforming items between defectives
    d_chart: bool = False                               # D_CHART: demerit (weighted defect classes per unit)
    t_chart: bool = False                               # T_CHART: time between rare events, y = t^(1/3.6)
    g_chart: bool = False                                # G_CHART: units / time between rare events (geometric)
    u_chart: bool = False                                # U_CHART: defects per unit, varying amount inspected
    c_chart: bool = False                                # C_CHART: defect counts in units of constant size (Poisson)
    np_chart: bool = False                               # NP_CHART: defective counts, constant sample size
    p_chart: bool = False                                # P_CHART: proportion defective from V_INSPECTION
    ewma_pred: bool = False                              # EWMA_PRED: one-step-ahead forecast errors, lambda fitted on the baseline
    cusum: bool = False                                  # CUSUM: tabular CUSUM, k / h from CUSUM_K / CUSUM_H
    ewma: bool = False                                   # EWMA: time-varying limits, lambda / L from the chart config
    levey: bool = False                                  # LEVEY_JENNINGS: lines mean +/- k s, 1_3s / 1_2s_warning, one control level
    single_stream: bool = False
    zone: bool = False                                   # ZONE: Jaehn zone chart on the individuals' I-MR limits
    standardized: bool = False                           # XBAR_Z: limits shown as Z 0, +/-3 with mu and sigma_within
    zmr: bool = False                                    # ZMR: short-run standardised individuals (Z-MR)
    residual: bool = False                               # RESIDUAL_AR1: AR(1) residuals of autocorrelated individuals
    trend: bool = False                                  # TREND: regression line on t_index; fitted from the baseline each call
    three_way: bool = False                              # THREE_WAY: means / MR of means / within panels + variance components
    uses_span: bool = False                              # MAMR: the span w is the chart's SUBGROUP_SIZE
    range_flag: bool = False                             # MIDRANGE: flag subgroups whose R exceeds the R-chart UCL (no blocking)
    overall_limits: bool = False                         # I_OVERALL: sigma = s; only beyond_limit; sigma_mr / ratio notices
    individuals: bool = False                            # I_MR: one stream, autocorrelation / normality notices
    sigma_methods: tuple[str, ...] = ()                  # selectable sigma methods, default first (freeze / trial series)
    per_point_methods: tuple[str, ...] = ()              # stored sigma is a within sigma: limits per point from n
    reference_n_methods: tuple[str, ...] = ()            # stored sigma is sigma_xbar at the baseline n
    trial_below_k: int | None = None                     # fewer baseline subgroups than this: limits are trial
    modified: bool = False                               # MODIFIED: acceptance (modified) limits from the specification and the within sigma; beyond_limit only


def imr_plot_points(frame: pd.DataFrame) -> PlotPoints:
    f = frame.reset_index(drop=True)
    return PlotPoints(
        f["MEASUREMENT_ID"].to_numpy(dtype="int64"),
        f["MEASURED_AT"],
        f["VALUE"].to_numpy(dtype="float64"),
    )


def mamr_limits(values: np.ndarray, span: int) -> LimitResult:
    """CL = mean x, sigma = MR_bar / d2(2) of the single readings, UCL/LCL = CL +/- 3 sigma / sqrt(span): the limits once the
    window is full (the early points are wider, per point)."""
    from app.spc.charts_variables import i_chart_individuals
    r = i_chart_individuals(values, "mr")
    half = 3.0 * r.sigma / float(np.sqrt(span))
    return LimitResult(r.cl, r.cl + half, r.cl - half, r.sigma, "mr", r.n)


def i_overall_limits(values: np.ndarray) -> LimitResult:
    """CL = mean x, sigma = s (no c4), UCL/LCL = CL +/- 3 s (i_chart_with_overall_limits)."""
    from app.spc.charts_variables import i_chart_with_overall_limits
    r = i_chart_with_overall_limits(values)
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, "overall", r.n)


def imr_limits(values: np.ndarray, sigma_method: str = "mr") -> LimitResult:
    """Individuals chart (i_chart_individuals): CL = mean x, sigma = MR_bar / d2(2) ('mr') or median(MR) / 0.954
    ('median_mr'), UCL/LCL = CL +/- 3 sigma. InsufficientData below 2 points; ZeroVariance when sigma is 0."""
    from app.spc.charts_variables import i_chart_individuals
    r = i_chart_individuals(values, sigma_method)
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, r.sigma_method, r.n)


def xbar_s_variable_plot_points(frame: pd.DataFrame, statistic: str = "mean") -> PlotPoints:
    """One point per subgroup (SUBGROUP_KEY), in time order: xbar, n, s (NaN for n = 1). The point id is the
    MEASUREMENT_ID of the subgroup's last reading and t its time; subgroup_id numbers the subgroups from 1."""
    if len(frame) and frame["SUBGROUP_KEY"].isna().any():            # mode 'column' needs SUBGROUP_ID on every reading: no silent fallback
        from app.errors import PreconditionFailed
        n_missing = int(frame["SUBGROUP_KEY"].isna().sum())
        raise PreconditionFailed("SUBGROUP_ID_MISSING", f"{n_missing} reading(s) have no SUBGROUP_ID but the chart takes its subgroups from "
                                 "that column (SUBGROUP_MODE 'column'): supply SUBGROUP_ID or choose subgroup size / time", n_missing=n_missing)
    f = frame[frame["SUBGROUP_KEY"].notna()].reset_index(drop=True)
    empty = np.array([], dtype="float64")
    if len(f) == 0:
        return PlotPoints(np.array([], dtype="int64"), pd.Series([], dtype="datetime64[ns]"), empty,
                          np.array([], dtype="int64"), empty, np.array([], dtype="int64"), empty)
    ids, times, xbar, n, sd, rg = [], [], [], [], [], []
    for _, g in f.groupby("SUBGROUP_KEY", sort=False):
        v = g["VALUE"].to_numpy(dtype="float64")
        ids.append(int(g["MEASUREMENT_ID"].iloc[-1]))
        times.append(g["MEASURED_AT"].max())
        xbar.append(float(np.median(v)) if statistic == "median"
                    else float((np.max(v) + np.min(v)) / 2.0) if statistic == "midrange" else float(np.mean(v)))
        n.append(len(v))
        sd.append(float(np.std(v, ddof=1)) if len(v) >= 2 else np.nan)
        rg.append(float(np.max(v) - np.min(v)) if len(v) >= 2 else np.nan)
    return PlotPoints(np.asarray(ids, dtype="int64"), pd.Series(pd.to_datetime(times)), np.asarray(xbar, dtype="float64"),
                      np.asarray(n, dtype="int64"), np.asarray(sd, dtype="float64"),
                      np.arange(1, len(ids) + 1, dtype="int64"), np.asarray(rg, dtype="float64"))


def xbar_s_variable_limits(pts: PlotPoints) -> LimitResult:
    """CL = x double-bar (weighted by n), sigma = s_p / c4(d) (limits_for_variable_subgroup_sizes). The stored UCL/LCL are
    CL +/- 3 sigma / sqrt(mean n); the limits of each plotted subgroup are computed from CL, sigma and its own n."""
    from app.spc.subgroups import limits_for_variable_subgroup_sizes
    r = limits_for_variable_subgroup_sizes(pts.n, pts.values, pts.s)
    half = 3.0 * r.sigma / float(np.sqrt(np.mean(pts.n)))
    return LimitResult(r.cl, r.cl + half, r.cl - half, r.sigma, "pooled_s_variable", len(pts.n))


def median_plot_points(frame: pd.DataFrame) -> PlotPoints:
    """As XBAR_R, but the plotted value is the subgroup median."""
    return xbar_r_plot_points(frame, "median")


def midrange_plot_points(frame: pd.DataFrame) -> PlotPoints:
    """As XBAR_R, but the plotted value is the midrange (max + min) / 2."""
    return xbar_r_plot_points(frame, "midrange")


def midrange_check(pts: PlotPoints) -> None:
    from app.errors import InvalidInput
    xbar_r_check(pts)
    if len(pts.n) and int(pts.n[0]) > 6:
        raise InvalidInput(f"Subgroup size {int(pts.n[0])} is above 6: the midrange chart is for subgroups of 2 to 6")


def midrange_limits(pts: PlotPoints, sigma_method: str = "midrange_within") -> LimitResult:
    """CL = mean of the midranges, UCL/LCL = CL +/- 3 e_M(n) R_bar / d2(n) (or 3 s(M)) (midrange_chart)."""
    from app.spc.charts_variables import midrange_chart
    r = midrange_chart(pts.values, pts.r, pts.n, sigma_method)
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, r.sigma_method, r.k)


def median_check(pts: PlotPoints) -> None:
    from app.errors import InvalidInput
    xbar_r_check(pts)
    if len(pts.n) and int(pts.n[0]) > 10:
        raise InvalidInput(f"Subgroup size {int(pts.n[0])} is above 10: the median chart is for subgroups of 2 to 10")


def median_limits(pts: PlotPoints) -> LimitResult:
    """CL = mean of the subgroup medians, UCL/LCL = CL +/- A2~(n) R_bar, sigma = A2~ R_bar / 3 (median_chart_x_r)."""
    from app.spc.charts_variables import median_chart_x_r
    r = median_chart_x_r(pts.values, pts.r, pts.n)
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, "median_rbar", r.k)


def xbar_r_plot_points(frame: pd.DataFrame, statistic: str = "mean") -> PlotPoints:
    """As XBAR_S_VARIABLE, but a trailing subgroup that did not reach the chart's size (SUBGROUP_INCOMPLETE) is not
    a subgroup and is left out."""
    return xbar_s_variable_plot_points(
        frame[~frame["SUBGROUP_INCOMPLETE"].astype(bool)] if "SUBGROUP_INCOMPLETE" in frame else frame, statistic)


def xbar_r_check(pts: PlotPoints) -> None:
    if len(pts.n):
        from app.spc.charts_variables import check_constant_size
        check_constant_size(pts.n)


def s2_plot_points(frame: pd.DataFrame) -> PlotPoints:
    """Subgroups of two or more readings; the plotted value is the variance S^2 (a one-reading subgroup has none)."""
    p = xbar_r_plot_points(frame)
    if len(p.n) and int(np.max(p.n)) < 2:
        from app.errors import InvalidInput
        raise InvalidInput("Subgroups of one reading have no variance; use the individuals chart I_MR")
    keep = p.n >= 2 if len(p.n) else np.array([], dtype=bool)
    return PlotPoints(p.point_ids[keep], p.times[keep].reset_index(drop=True), p.s[keep] ** 2, p.n[keep], p.s[keep],
                      p.subgroup_ids[keep], p.r[keep])


def s2_check(pts: PlotPoints) -> None:
    if len(pts.n) == 0:
        return                                  # window empty, or only one-reading subgroups (limits_for then raises)


def s2_limits(pts: PlotPoints) -> LimitResult:
    """CL = pooled variance, UCL/LCL = CL chi2(1 - alpha/2, alpha/2; df) / df with alpha = 0.0027 (s2_variance_chart)."""
    from app.spc.charts_variables import s2_variance_chart
    r = s2_variance_chart(pts.values, pts.n)
    if r.reason_code is not None:                                # no limit row is built from an undefined quantile
        from app.errors import LimitsInconsistent
        raise LimitsInconsistent(f"S2 limits undefined ({r.reason_code})")
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, "s2_chi2", r.k)


def xbar_z_limits(pts: PlotPoints) -> LimitResult:
    """Stored row: CL = mu (weighted grand mean), sigma = pooled within sigma, UCL/LCL = mu +/- 3 sigma / sqrt(mean n) (the
    plotted Z uses the fixed limits 0, +/-3). standardized_x_bar_chart."""
    from app.spc.charts_variables import standardized_x_bar_chart
    r = standardized_x_bar_chart(pts.values, pts.s, pts.n)
    half = 3.0 * r.sigma_within / float(np.sqrt(r.mean_n))
    return LimitResult(r.mu, r.mu + half, r.mu - half, r.sigma_within, "standardized_pooled", r.k)


def xbar_s_check(pts: PlotPoints) -> None:
    if len(pts.n) and int(np.max(pts.n)) < 2:
        from app.errors import InvalidInput
        raise InvalidInput("Subgroups of one reading cannot form an X-bar/S chart; use the individuals chart I_MR")


def xbar_s_limits(pts: PlotPoints) -> LimitResult:
    """Equal n: CL = x double-bar, UCL/LCL = CL +/- A3 S_bar, sigma = sigma_xbar, method 'sbar'. Unequal n: the pooled per-point
    form, sigma = within sigma, method 'pooled_s_variable' (x_bar_chart_with_s)."""
    from app.spc.charts_variables import x_bar_chart_with_s
    r = x_bar_chart_with_s(pts.values, pts.s, pts.n)
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, r.sigma_method, r.k)


def xbar_between_limits(pts: PlotPoints, sigma_method: str = "mr_of_means") -> LimitResult:
    """CL = mean of the subgroup means, sigma of the chosen method, limits CL +/- 3 sigma
    (x_bar_chart_with_between_subgroup_limits)."""
    from app.spc.charts_variables import x_bar_chart_with_between_subgroup_limits
    r = x_bar_chart_with_between_subgroup_limits(pts.values, pts.s, pts.n, sigma_method, pts.r)
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma, r.sigma_method, r.k)


def three_way_check(pts: PlotPoints) -> None:
    if len(pts.n) and int(np.max(pts.n)) < 2:
        from app.errors import InvalidInput
        raise InvalidInput("Subgroups of one reading cannot form a three-way chart; use the individuals chart I_MR")


def three_way_limits(pts: PlotPoints) -> LimitResult:
    """Means panel: CL = mean of the subgroup means, sigma = MR_bar(xbar) / d2(2), UCL/LCL = CL +/- 3 sigma. All means
    equal (sigma 0) gives no limits (ZeroVariance); the variance components are still available."""
    from app.errors import ZeroVariance
    from app.spc.charts_variables import three_way_chart_between_and_within
    r = three_way_chart_between_and_within(pts.values, pts.r, pts.s, pts.n)
    if r.sigma_xbar == 0.0:
        raise ZeroVariance("All subgroup means are equal, so the means panel has no limits")
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma_xbar, "three_way", r.k)


def xbar_r_limits(pts: PlotPoints) -> LimitResult:
    """CL = x double-bar; UCL/LCL = CL +/- A2 R_bar; sigma = R_bar / (d2 sqrt(n)) (x_bar_chart_with_r)."""
    from app.spc.charts_variables import x_bar_chart_with_r
    r = x_bar_chart_with_r(pts.values, pts.r, pts.n)
    return LimitResult(r.cl, r.ucl, r.lcl, r.sigma_xbar, "rbar", r.k)


def modified_limits_for(pts: "PlotPoints", usl: float | None = None, lsl: float | None = None, delta: float = 0.01, alpha: float = 0.00135) -> LimitResult:
    """Modified (acceptance) limits on subgroup means: sigma_within = R_bar / d2 of the baseline subgroups (the X-bar / R chart's within sigma), delta (0.01) and alpha (0.00135)
    as requested (request parameters); CL = the grand mean of the subgroup means. sigma is stored as sigma_xbar = sigma_within / sqrt(n) (as for XBAR_R).
    A one-sided specification gives only its limit (the other is None); no specification -> 409 SPEC_REQUIRED, limits that would cross -> 409 NO_FEASIBLE_LIMITS."""
    from app.spc.charts_variables import modified_limits_acceptance_control_chart, x_bar_chart_with_r
    base = x_bar_chart_with_r(pts.values, pts.r, pts.n)
    m = modified_limits_acceptance_control_chart(usl, lsl, base.sigma_within, base.n, delta, alpha)
    if m.reason_code is not None:
        from app.errors import PreconditionFailed
        raise PreconditionFailed(m.reason_code, "The modified limits cannot be computed: a normal quantile is not finite for this delta / alpha")
    return LimitResult(base.cl, m.ucl, m.lcl, base.sigma_xbar, "rbar_modified", base.k)


CHART_TYPES: dict[str, ChartType] = {
    "I_MR": ChartType("I_MR", imr_plot_points, imr_limits, lambda pts, method="mr": imr_limits(pts.values, method),
                      individuals=True, sigma_methods=("mr", "median_mr")),
    "XBAR_S_VARIABLE": ChartType("XBAR_S_VARIABLE", xbar_s_variable_plot_points, None, xbar_s_variable_limits,
                                 subgroup_chart=True, per_point_methods=("pooled_s_variable",)),
    "XBAR_R": ChartType("XBAR_R", xbar_r_plot_points, None, xbar_r_limits, subgroup_chart=True, check=xbar_r_check,
                        spread_gate="range", trial_below_k=20),
    "MODIFIED": ChartType("MODIFIED", xbar_r_plot_points, None, modified_limits_for, subgroup_chart=True, check=xbar_r_check, spread_gate="range", trial_below_k=20, modified=True),
    "I_OVERALL": ChartType("I_OVERALL", imr_plot_points, i_overall_limits, lambda pts: i_overall_limits(pts.values),
                           individuals=True, overall_limits=True, trial_below_k=30),
    "MEDIAN_XR": ChartType("MEDIAN_XR", median_plot_points, None, median_limits, subgroup_chart=True, check=median_check,
                           spread_gate="range", trial_below_k=20, range_basis="median"),
    "MIDRANGE": ChartType("MIDRANGE", midrange_plot_points, None, midrange_limits, subgroup_chart=True, check=midrange_check,
                          trial_below_k=20, range_flag=True, range_basis="midrange",
                          sigma_methods=("midrange_within", "midrange_between")),
    "MAMR": ChartType("MAMR", imr_plot_points, None, lambda pts, span: mamr_limits(pts.values, span), subgroup_chart=True,
                      uses_span=True, trial_below_k=20),
    "THREE_WAY": ChartType("THREE_WAY", xbar_r_plot_points, None, three_way_limits, subgroup_chart=True, check=three_way_check,
                           trial_below_k=20, three_way=True),
    "TREND": ChartType("TREND", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the trend branch")),
                       subgroup_chart=True, trend=True, trial_below_k=20),
    "RESIDUAL_AR1": ChartType("RESIDUAL_AR1", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the residual branch")),
                              subgroup_chart=True, residual=True),
    "ZMR": ChartType("ZMR", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the zmr branch")),
                     subgroup_chart=True, zmr=True),
    "XBAR_Z": ChartType("XBAR_Z", xbar_r_plot_points, None, xbar_z_limits, subgroup_chart=True, check=xbar_s_check,
                        trial_below_k=20, per_point_methods=("standardized_pooled",), standardized=True),
    "S2": ChartType("S2", s2_plot_points, None, s2_limits, subgroup_chart=True, trial_below_k=20, probability_limits=True),
    "XBAR_BETWEEN": ChartType("XBAR_BETWEEN", xbar_r_plot_points, None, xbar_between_limits, subgroup_chart=True,
                              trial_below_k=20, sigma_methods=("mr_of_means", "overall_of_means"), between_diagnostics=True),
    "XBAR_S": ChartType("XBAR_S", xbar_r_plot_points, None, xbar_s_limits, subgroup_chart=True, check=xbar_s_check,
                        spread_gate="s", trial_below_k=20, per_point_methods=("pooled_s_variable",),
                        reference_n_methods=("sbar",)),
}



def lj_limits(values: np.ndarray) -> LimitResult:
    """CL = mean, sigma = s (overall, divisor n - 1), UCL/LCL = mean +/- 3 s (levey_jennings_chart)."""
    from app.spc.charts_variables import levey_jennings_chart
    r = levey_jennings_chart(values)
    return LimitResult(r.mean, r.lines["plus3"], r.lines["minus3"], r.s, "overall", r.n)


CHART_TYPES["EWMA"] = ChartType("EWMA", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the ewma branch")),
                                subgroup_chart=True, single_stream=True, ewma=True, trial_below_k=None)

CHART_TYPES["CUSUM"] = ChartType("CUSUM", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the cusum branch")),
                                 subgroup_chart=True, single_stream=True, cusum=True)

CHART_TYPES["EWMA_PRED"] = ChartType("EWMA_PRED", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the ewma_pred branch")),
                                     subgroup_chart=True, single_stream=True, ewma_pred=True)

CHART_TYPES["P_CHART"] = ChartType("P_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the p_chart branch")),
                                   p_chart=True)

CHART_TYPES["NP_CHART"] = ChartType("NP_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the np_chart branch")),
                                    np_chart=True)

CHART_TYPES["C_CHART"] = ChartType("C_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the c_chart branch")),
                                   c_chart=True)

CHART_TYPES["U_CHART"] = ChartType("U_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the u_chart branch")),
                                   u_chart=True)

for _fam in ("P", "U"):
    CHART_TYPES[f"LANEY_{_fam}"] = ChartType(f"LANEY_{_fam}", imr_plot_points, None,
                                             lambda pts: (_ for _ in ()).throw(NotImplementedError("see the laney branch")), laney=_fam)

for _fam in ("P", "U"):
    CHART_TYPES[f"Z_{_fam}"] = ChartType(f"Z_{_fam}", imr_plot_points, None,
                                         lambda pts: (_ for _ in ()).throw(NotImplementedError("see the zattr branch")), zattr=_fam)

CHART_TYPES["CCC_CHART"] = ChartType("CCC_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the ccc branch")),
                                     ccc=True, trial_below_k=20)
CHART_TYPES["D_CHART"] = ChartType("D_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the d_chart branch")),
                                   d_chart=True, trial_below_k=20)
CHART_TYPES["T_CHART"] = ChartType("T_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the t_chart branch")),
                                   t_chart=True, trial_below_k=20)
CHART_TYPES["G_CHART"] = ChartType("G_CHART", imr_plot_points, None, lambda pts: (_ for _ in ()).throw(NotImplementedError("see the g_chart branch")),
                                   g_chart=True, trial_below_k=20)

CHART_TYPES["LEVEY_JENNINGS"] = ChartType("LEVEY_JENNINGS", imr_plot_points, None, lambda pts: lj_limits(pts.values),
                                          subgroup_chart=True, trial_below_k=20, levey=True, single_stream=True)

import dataclasses as _dc

CHART_TYPES["ZONE"] = _dc.replace(CHART_TYPES["I_MR"], code="ZONE", zone=True)     # same freeze as I_MR: CL = mean, sigma = MR_bar / d2(2)
