"""The 25 rows of the chart-selection sheet as AdviceRule entries (priority numbers as given: lower is shown first). Pure: every predicate reads the profile mapping only.

The profile is the data profile of app.spc.advisor.build_data_profile plus a context the service adds (flags of the parameter, specification, measurement-system status,
frozen charts, groups, categories ...). Keys beginning with an underscore carry the raw numbers the details are computed from and are never returned.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from scipy import stats

CP_ACCEPTANCE_DEFAULT = 2.0
CP_ACCEPTANCE_FLOOR = 1.67                 # the configured threshold may never go below this
FEW_POINTS = 20


def _g(p: Mapping[str, Any], k: str, default=None):
    v = p.get(k, default)
    return default if v is None else v


def _num(p, k):
    v = p.get(k)
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def is_variable(p) -> bool:
    return p.get("data_kind") == "variable"


def is_attribute(p) -> bool:
    return p.get("data_kind") == "attribute"


def strong_autocorrelation(p) -> bool:
    r1, mk = _num(p, "lag1_autocorr"), _num(p, "mann_kendall_p")
    return bool(is_variable(p) and p.get("n_points", 0) >= 30 and r1 is not None and abs(r1) > 0.5 and (mk is None or mk >= 0.05))


def significant_trend(p) -> bool:
    mk = _num(p, "mann_kendall_p")
    return bool(is_variable(p) and p.get("n_points", 0) >= 30 and mk is not None and mk < 0.05)


def expected_count(p) -> float | None:
    return _num(p, "expected_count_per_sample")


def trial_note(n: int, what: str, minimum: int = FEW_POINTS) -> list[str]:
    return [f"only {n} {what}: trial limits"] if n < minimum else []


# ------------------------------------------------------------------ 1  I-MR
def p_individuals(p) -> bool:
    return bool(is_variable(p) and p.get("n_mode") in (None, 1) and not strong_autocorrelation(p) and not significant_trend(p)
                and p.get("n_streams", 1) in (None, 0, 1))


def n_individuals(p) -> list[str]:
    w = trial_note(int(p.get("n_points", 0)), "readings")
    if p.get("natural_subgroups"):
        w.append("NATURAL_SUBGROUPS_AVAILABLE")
    sk = _num(p, "skewness")
    if sk is not None and abs(sk) > 1.0:
        w.append("SKEWED_DATA: I-MR flagged, a transformation is suggested")
    return w


def d_individuals(p) -> dict:
    x = p.get("_values")
    if x is None or len(x) < 2 or float(np.ptp(x)) == 0:
        return {}
    from app.spc.charts import imr_limits
    r = imr_limits(np.asarray(x, dtype="float64"))
    return {"cl": r.cl, "ucl": r.ucl, "lcl": r.lcl, "sigma": r.sigma, "mr_ucl": 3.2665 * (r.sigma * 1.128379)}


# ------------------------------------------------------------------ 2  X-bar R / 3 X-bar S / 4 variable n
def p_xbar_r(p) -> bool:
    return bool(is_variable(p) and p.get("equal_n") and p.get("n_mode") is not None and 2 <= p["n_mode"] <= 8)


def _rational(p) -> list[str]:
    return ["RATIONAL_SUBGROUP_CHECK_FAILED: the subgroups are not shown to be rational (one source of variation inside a subgroup): fix the subgrouping before trusting the limits"] if p.get("rational") is False else []


def n_xbar_r(p) -> list[str]:
    k = len(p.get("_subgroups") or []) or p.get("n_subgroups") or 0
    return (trial_note(int(k), "subgroups") if k else []) + _rational(p)


def d_xbar_r(p) -> dict:
    groups = p.get("_subgroups")
    if not groups or len(groups) < 2:
        return {}
    from app.spc import constants
    from app.spc.subgroups import a2_and_a3
    a = [np.asarray(g, dtype="float64") for g in groups]
    n = int(round(float(np.mean([len(g) for g in a]))))
    rbar = float(np.mean([np.ptp(g) for g in a]))
    grand = float(np.mean([g.mean() for g in a]))
    a2 = a2_and_a3(n)[0]
    return {"xbar_cl": grand, "xbar_ucl": grand + a2 * rbar, "xbar_lcl": grand - a2 * rbar, "r_cl": rbar, "r_ucl": constants.D4(n) * rbar, "r_lcl": constants.D3(n) * rbar}


def p_xbar_s(p) -> bool:
    return bool(is_variable(p) and p.get("equal_n") and p.get("n_mode") is not None and p["n_mode"] >= 9)


def n_xbar_s(p) -> list[str]:
    w = n_xbar_r(p)
    if p.get("n_mode") is not None and p["n_mode"] >= 25:
        w.append("very large subgroups: the limits become very tight and flag shifts of no practical importance; consider a between/within chart or a larger sampling interval")
    return w


def d_xbar_s(p) -> dict:
    groups = p.get("_subgroups")
    if not groups or len(groups) < 2:
        return {}
    from app.spc import constants
    a = [np.asarray(g, dtype="float64") for g in groups]
    n = int(round(float(np.mean([len(g) for g in a]))))
    c4 = constants.c4_exact(n)
    sbar = float(np.mean([g.std(ddof=1) for g in a]))
    grand = float(np.mean([g.mean() for g in a]))
    half = 3.0 * sbar / (c4 * math.sqrt(n))
    b3 = max(0.0, 1 - 3 * math.sqrt(1 - c4 * c4) / c4)
    b4 = 1 + 3 * math.sqrt(1 - c4 * c4) / c4
    return {"xbar_cl": grand, "xbar_ucl": grand + half, "xbar_lcl": grand - half, "s_cl": sbar, "s_ucl": b4 * sbar, "s_lcl": b3 * sbar}


def p_xbar_variable_n(p) -> bool:
    return bool(is_variable(p) and (p.get("n_max") or 0) >= 2 and p.get("equal_n") is False)


def types_xbar_variable_n(p) -> tuple[str, ...]:
    n_min_pos = p.get("n_min_positive") or p.get("n_min") or 1
    wide = bool((p.get("n_max") or 0) / max(1, n_min_pos) > 2)
    return ("XBAR_S_VARIABLE", "XBAR_Z") if wide else ("XBAR_S_VARIABLE",)


def n_xbar_variable_n(p) -> list[str]:
    w = []
    if p.get("n_min") == 1:
        w.append("subgroups of size 1 are plotted with the widest limits and add nothing to sigma")
    if p.get("mixed_streams"):
        w.append("STREAM_WARNING: the sizes vary because streams are mixed")
    return w


def d_xbar_variable_n(p) -> dict:
    groups = p.get("_subgroups")
    if not groups:
        return {}
    from app.spc import constants
    a = [np.asarray(g, dtype="float64") for g in groups if len(g) >= 2]
    if len(a) < 1:
        return {}
    dfs = sum(len(g) - 1 for g in a)
    sp2 = sum((len(g) - 1) * g.var(ddof=1) for g in a) / dfs
    sigma = math.sqrt(sp2) / constants.c4_exact(dfs + 1)
    return {"s_pooled": math.sqrt(sp2), "sigma_hat": sigma, "half_widths": {str(len(g)): 3.0 * sigma / math.sqrt(len(g)) for g in a}}


# ------------------------------------------------------------------ 5  autocorrelation
def p_autocorrelated(p) -> bool:
    r1 = _num(p, "lag1_autocorr")
    return bool(strong_autocorrelation(p) and r1 is not None and r1 > 0.5)


def types_autocorrelated(p) -> tuple[str, ...]:
    r1 = _num(p, "lag1_autocorr") or 0.0
    return ("EWMA_PREDICTION", "I_OVERALL") if abs(r1) >= 0.95 else ("RESIDUAL_AR1", "EWMA_PREDICTION", "I_OVERALL")


def n_autocorrelated(p) -> list[str]:
    w = ["consider sampling less often first"]
    if abs(_num(p, "lag1_autocorr") or 0) >= 0.95:
        w.append("|phi| >= 0.95: the series is not stationary, RESIDUAL_AR1 is not recommended")
    w.append("I_OVERALL needs a mandatory trend test")
    return w


# ------------------------------------------------------------------ 6  small shifts
def shift_of_interest(p) -> float | None:
    return _num(p, "shift_of_interest")


def p_small_shift(p) -> bool:
    d = shift_of_interest(p)
    if d is not None and d >= 2.0:
        return False
    if strong_autocorrelation(p):
        return False
    return bool(p.get("intent") == "detect_small_shift" or (d is not None and d < 1.5))


def d_small_shift(p) -> dict:
    from app.spc import run_length as rl
    d = shift_of_interest(p) or 1.0
    shew = rl.average_run_length_after_a_shift(d, 1, 3.0)["arl"]
    return {"shift": d, "arl1_shewhart": shew, "arl1_cusum_k0.5_h5": rl.cusum_arl(0.5, 5.0, d), "arl1_ewma_lambda0.1_L2.814": rl.ewma_arl(0.1, 2.814, d),
            "arl1_ewma_lambda0.2_L2.962": rl.ewma_arl(0.2, 2.962, d), "designs": {"EWMA": {"lambda": 0.2, "L": 2.962}, "CUSUM": {"k": 0.5, "h": 5}},
            "keep_alongside": "a Shewhart individuals or X-bar chart for large sudden shifts, or the combined Shewhart-CUSUM"}


def n_small_shift(p) -> list[str]:
    return ["the sampling baseline must supply sigma before limits are set"] if not p.get("sigma_available", True) else []


# ------------------------------------------------------------------ 7  multivariate
def p_multivariate(p) -> bool:
    return bool(p.get("data_kind") == "multivariate" and (_num(p, "max_abs_correlation") or 0) >= 0.3)


def types_multivariate(p) -> tuple[str, ...]:
    pp, cond = int(p.get("n_parameters", 2)), _num(p, "condition_number") or 1.0
    if pp > 10 or cond > 1e6:
        return ("PCA_T2_SPE",)
    if p.get("intent") == "detect_small_shift":
        return ("MEWMA", "T2_INDIVIDUAL")
    return ("T2_INDIVIDUAL", "MEWMA")


def n_multivariate(p) -> list[str]:
    pp, m = int(p.get("n_parameters", 2)), int(p.get("m_units", 0))
    need = max(50, 10 * pp)
    w = [f"baseline too small (need {need})"] if m < need else []
    w.append("univariate charts are kept for diagnosis after a signal")
    return w


def d_multivariate(p) -> dict:
    pp, m = int(p.get("n_parameters", 2)), int(p.get("m_units", 0))
    out = {"required_baseline_units": max(50, 10 * pp)}
    if m > pp + 1:
        out["phase_ii_ucl"] = "p (m + 1)(m - 1) / (m (m - p)) F(1 - alpha; p, m - p)"
        out["phase_ii_ucl_value"] = float(pp * (m + 1) * (m - 1) / (m * (m - pp)) * stats.f.ppf(0.9973, pp, m - pp))
    return out


# ------------------------------------------------------------------ 8  short run
def p_short_run(p) -> bool:
    return bool(is_variable(p) and (p.get("n_products") or 0) >= 3 and (_num(p, "median_readings_per_product") or 1e9) < 20)


def types_short_run(p) -> tuple[str, ...]:
    lp = _num(p, "levene_p_products")
    return ("Z_MR", "DEVIATION_FROM_NOMINAL") if lp is not None and lp >= 0.05 else ("Z_MR",)


def n_short_run(p) -> list[str]:
    w = []
    for pid in p.get("products_excluded") or []:
        w.append(f"product {pid} has no target and fewer than 5 readings: excluded until a baseline exists")
    if p.get("subgrouped"):
        w.append("subgrouped short runs: the standardised X-bar/R variant is not yet specified")
    return w


# ------------------------------------------------------------------ 9  P chart / 10 NP chart / 11 C chart / 12 U chart
def _rare(p) -> bool:
    e = expected_count(p)
    return bool(e is not None and e < 1.0)


def p_p_chart(p) -> bool:
    return bool(is_attribute(p) and p.get("attribute_kind") == "defectives" and p.get("equal_n") is False and not _rare(p))


def _laney(p) -> bool:
    return bool(p.get("dispersion_verdict") in ("overdispersed", "underdispersed") and (p.get("n_samples") or p.get("n_points") or 0) >= 20)


def types_p_chart(p) -> tuple[str, ...]:
    t = ["LANEY_P", "P_CHART"] if _laney(p) else ["P_CHART"]
    if (p.get("n_max") or 0) / max(1, p.get("n_min") or 1) > 4:
        t.append("Z_P")
    return tuple(t)


def n_attr(p) -> list[str]:
    w = trial_note(int(p.get("n_samples") or p.get("n_points") or 0), "samples")
    e = expected_count(p)
    if e is not None and e < 5:
        w.append(f"expected count {e:g} below 5: use exact binomial limits")
    return w


def p_np_chart(p) -> bool:
    return bool(is_attribute(p) and p.get("attribute_kind") == "defectives" and p.get("equal_n") is True and not _rare(p))


def types_np_chart(p) -> tuple[str, ...]:
    return ("LANEY_P", "NP_CHART", "P_CHART") if _laney(p) else ("NP_CHART", "P_CHART")


def n_np_chart(p) -> list[str]:
    w = n_attr(p)
    e = expected_count(p)
    if e is not None and abs(e - 5.0) < 1e-9:
        w.insert(0, "expected count 5: borderline")
    w = [x for x in w if not x.startswith("expected count") or "borderline" in x] if e is not None and abs(e - 5.0) < 1e-9 else w
    return w


def d_np_chart(p) -> dict:
    n, pb = p.get("_n"), p.get("p_bar")
    if not n or pb is None:
        return {}
    n0 = float(n[0])
    cl = n0 * pb
    half = 3 * math.sqrt(n0 * pb * (1 - pb))
    return {"cl": cl, "ucl": cl + half, "lcl": max(0.0, cl - half)}


def _demerit_no_weights(p) -> bool:
    return bool(p.get("intent") == "weighted_quality" and p.get("attribute_kind") == "defects" and not p.get("weights"))


def p_c_chart(p) -> bool:
    return bool(is_attribute(p) and p.get("attribute_kind") == "defects" and p.get("equal_n") is True and not _rare(p) and not _demerit_no_weights(p))


def types_c_chart(p) -> tuple[str, ...]:
    over = bool((_num(p, "variance_to_mean") or 0) > 2 and (p.get("n_samples") or 0) >= 20)
    return ("LANEY_U", "C_CHART") if over else ("C_CHART",)


def n_c_chart(p) -> list[str]:
    w = []
    cbar = _num(p, "c_bar")
    if cbar is not None and cbar < 5:
        w.append(f"c-bar = {cbar:g} below 5: use exact limits (UCL {int(stats.poisson.ppf(1 - 0.00135, cbar))})")
    w += trial_note(int(p.get("n_samples") or p.get("n_points") or 0), "samples")
    if (_num(p, "variance_to_mean") or 0) > 2:
        w.append("CLUSTERED_DEFECTS: more variation than a Poisson count; check for one cause producing many defects")
    return w


def d_c_chart(p) -> dict:
    cbar = _num(p, "c_bar")
    if cbar is None:
        return {}
    return {"cl": cbar, "ucl": cbar + 3 * math.sqrt(cbar), "lcl": max(0.0, cbar - 3 * math.sqrt(cbar)),
            "exact_ucl": int(stats.poisson.ppf(1 - 0.00135, cbar))}


def p_u_chart(p) -> bool:
    return bool(is_attribute(p) and p.get("attribute_kind") == "defects" and p.get("equal_n") is False and not _rare(p) and not _demerit_no_weights(p))


def types_u_chart(p) -> tuple[str, ...]:
    return ("LANEY_U", "U_CHART") if _laney(p) else ("U_CHART",)


def d_u_chart(p) -> dict:
    c, n = p.get("_c"), p.get("_n")
    if c is None or n is None:
        return {}
    ub = float(np.sum(c) / np.sum(n))
    return {"cl": ub, "ucl_by_n": {str(int(k)): ub + 3 * math.sqrt(ub / k) for k in sorted(set(float(x) for x in n))}}


# ------------------------------------------------------------------ 13 demerit
def p_demerit(p) -> bool:
    return bool(is_attribute(p) and p.get("attribute_kind") == "defects" and p.get("intent") == "weighted_quality")


def types_demerit(p) -> tuple[str, ...]:
    return ("DEMERIT", "C_CHART") if p.get("weights") else ("U_CHART",)


def n_demerit(p) -> list[str]:
    w = []
    if not p.get("weights"):
        w.append("NO_WEIGHTS_DEFINED: define the class weights (PUT /api/v1/parameters/{id}/defect-classes) or chart each class with a U chart")
    if p.get("weights_changed_in_baseline"):
        w.append("the class weights changed during the baseline: split the baseline (BASELINE_SPLIT_REQUIRED)")
    rates, wt = p.get("class_rates") or {}, p.get("weights") or {}
    contrib = {k: wt[k] * rates.get(k, 0.0) for k in wt}
    tot = sum(contrib.values())
    if tot > 0 and max(contrib.values()) / tot > 0.8:
        w.append("one class dominates the score: the chart is effectively a chart of that class")
    return w


def d_demerit(p) -> dict:
    rates, wt, n = p.get("class_rates") or {}, p.get("weights") or {}, _num(p, "mean_units") or 1.0
    centre = sum(wt[k] * rates.get(k, 0.0) for k in wt)
    sigma = math.sqrt(sum(wt[k] ** 2 * rates.get(k, 0.0) for k in wt) / n)
    return {"cl": centre, "ucl": centre + 3 * sigma, "lcl": max(0.0, centre - 3 * sigma), "companion": "a separate C or U chart for the critical defects"}


# ------------------------------------------------------------------ 14 rare events
def p_rare(p) -> bool:
    if p.get("data_kind") == "events":
        return True
    return bool(is_attribute(p) and (_rare(p) or (_num(p, "zero_share") or 0) > 0.5))


def types_rare(p) -> tuple[str, ...]:
    if p.get("data_kind") == "events":
        return ("G_CHART", "T_CHART") if p.get("has_counter") else ("T_CHART",)
    return ("G_CHART", "CCC_CHART")


def n_rare(p) -> list[str]:
    ne = int(p.get("n_events") or p.get("n_points") or 0)
    w = []
    if ne < 5:
        w.append("under 5 events: a display only, no limits")
    elif ne < 20:
        w.append("fewer than 20 events: trial limits")
    if p.get("volume_varies"):
        w.append("production volume varies: prefer units between events")
    if p.get("events_clustered"):
        w.append("events cluster by cause: not geometric / exponential")
    return w


def d_rare(p) -> dict:
    gbar = _num(p, "g_bar")
    if gbar is None:
        return {}
    ph = 1.0 / (gbar + 1.0)
    return {"p_hat": ph, "ucl_probability": math.log(0.0027 / 2) / math.log(1 - ph) - 1, "lcl_probability": math.log(1 - 0.0027 / 2) / math.log(1 - ph) - 1,
            "ucl_three_sigma": gbar + 3 * math.sqrt(gbar * (gbar + 1))}


# ------------------------------------------------------------------ 15 non-normal
def p_non_normal(p) -> bool:
    npv = _num(p, "normality_p")
    return bool(is_variable(p) and p.get("n_points", 0) >= 30 and npv is not None and npv < 0.05 and not significant_trend(p)
                and not p.get("outliers_flagged") and not p.get("mixed_streams") and not p.get("coarse_resolution"))


def types_non_normal(p) -> tuple[str, ...]:
    if (p.get("n_mode") or 1) >= 4:
        return ("XBAR_R", "NON_NORMAL_CAPABILITY")
    if p.get("all_positive", True):
        return ("BOX_COX_IMR", "FITTED_PROBABILITY_LIMITS")
    return ("JOHNSON_IMR", "FITTED_PROBABILITY_LIMITS")


def n_non_normal(p) -> list[str]:
    w = []
    if not p.get("all_positive", True):
        w.append("non-positive values: Box-Cox is unavailable without a recorded shift; Johnson or a fitted distribution is used")
    if (p.get("n_points") or 0) < 1000:
        w.append("sample percentiles only with about 1 000 readings: use the quantile method from a fitted distribution")
    return w


# ------------------------------------------------------------------ 16 lab QC
def p_lab_qc(p) -> bool:
    return bool(p.get("is_control_material"))


def n_lab_qc(p) -> list[str]:
    w = ["RULE_SET WESTGARD is enabled only through this path"]
    if (p.get("n_points") or 0) < 20:
        w.append("fewer than 20 results: provisional lines from the manufacturer's assigned values, labelled")
    return w


# ------------------------------------------------------------------ 17 acceptance
def cp_threshold(p) -> float:
    return max(CP_ACCEPTANCE_FLOOR, _num(p, "cp_threshold") or CP_ACCEPTANCE_DEFAULT)


def p_acceptance(p) -> bool:
    cp = _num(p, "cp")                                                   # the estimated Cp decides (the interval is shown, not used)
    two = p.get("lsl") is not None and p.get("usl") is not None
    one = (p.get("lsl") is None) != (p.get("usl") is None)
    return bool(p.get("intent") == "tolerate_small_shifts" and not p.get("is_customer_critical") and (two or one) and p.get("spread_in_control", True)
                and p.get("normality_ok", True) is not False and (cp is None or cp >= cp_threshold(p)) and (cp is not None or one))


def n_acceptance(p) -> list[str]:
    return ["it gives up early warning of drift: small drifts will no longer signal", "the spread chart gates interpretation: a changed sigma invalidates the limits"]


def d_acceptance(p) -> dict:
    sigma, n, usl, lsl = _num(p, "sigma_within"), int(p.get("subgroup_n") or 1), p.get("usl"), p.get("lsl")
    if not sigma:
        return {}
    delta, alpha = float(p.get("delta") or 0.01), float(p.get("alpha") or 0.00135)
    zd, za = float(stats.norm.isf(delta)), float(stats.norm.isf(alpha))
    shift = (zd - za / math.sqrt(n)) * sigma
    out = {"z_delta": zd, "z_alpha": za}
    if usl is not None:
        out["ucl"] = usl - shift
    if lsl is not None:
        out["lcl"] = lsl + shift
    return out


# ------------------------------------------------------------------ 18 trend
def p_trend(p) -> bool:
    return bool(p.get("expected_drift") or p.get("intent") == "expected_drift" or (p.get("reset_events") and p.get("segments_trending")))


def n_trend(p) -> list[str]:
    w = []
    if (p.get("n_points") or 0) < 20:
        w.append(f"only {int(p.get('n_points') or 0)} points in the segment")
    if p.get("nonlinear_wear"):
        w.append("non-linear wear: the residuals show a pattern")
    if p.get("slopes_differ"):
        w.append("slopes differ strongly between segments: the pooled slope is not valid")
    return w


def d_trend(p) -> dict:
    x = p.get("_values")
    if x is None or len(x) < 3:
        return {}
    from app.spc.charts_variables import trend_regression_chart
    t = np.arange(1, len(x) + 1, dtype="float64")
    try:
        r = trend_regression_chart(t, np.asarray(x, dtype="float64"))
    except Exception:           # noqa: BLE001
        return {}
    return {"intercept": r.intercept, "slope": r.slope, "sigma": r.sigma, "half_width": 3.0 * r.sigma}


# ------------------------------------------------------------------ 19 variation sources
def p_variation(p) -> bool:
    return bool(p.get("intent") == "find_variation_source" and (p.get("n_nested_factors") or 0) >= 2)


def n_variation(p) -> list[str]:
    w = []
    if p.get("crossed_factors"):
        w.append("crossed rather than nested factors: use a gauge R&R or a two-way ANOVA instead")
    if p.get("unbalanced"):
        w.append("unbalanced data: REML estimates, flagged")
    return w


# ------------------------------------------------------------------ 20 Pareto
def p_pareto(p) -> bool:
    return bool(p.get("data_kind") == "categories" and p.get("intent") in (None, "prioritise") and (p.get("n_categories") or 0) >= 2)


def n_pareto(p) -> list[str]:
    w = []
    tot = _num(p, "total") or 0.0
    if tot < 30:
        w.append("too few to rank: the total is below 30")
    if (_num(p, "other_share") or 0) > 0.30:
        w.append("more than 30 % uncoded or 'Other': improve the coding first")
    return w


def d_pareto(p) -> dict:
    from app.spc.inference import pareto_analysis
    c = p.get("categories")
    if not c:
        return {}
    r = pareto_analysis(c)
    return {"cumulative_pct": [row["cum_pct"] for row in r["rows"]], "vital_few": r["vital_few"]}


# ------------------------------------------------------------------ 21 pre-control
def p_pre_control(p) -> bool:
    return bool(p.get("intent") == "setup_check" and p.get("lsl") is not None and p.get("usl") is not None)


def types_pre_control(p) -> tuple[str, ...]:
    return ("PRE_CONTROL", p["frozen_chart_type"]) if p.get("frozen_chart_type") else ("PRE_CONTROL",)


def n_pre_control(p) -> list[str]:
    w = ["a specification-based set-up method, not statistical process control: it assumes Cpk of at least about 1"]
    if p.get("frozen_chart_type"):
        w.append(f"{p['frozen_chart_type']} is for ongoing monitoring; pre-control only for the set-up phase")
    cpk = _num(p, "cpk")
    if cpk is not None and cpk < 1:
        w.append("Cpk below 1: pre-control will demand constant adjustment")
    return w


def d_pre_control(p) -> dict:
    lsl, usl = p["lsl"], p["usl"]
    t = usl - lsl
    return {"green_from": lsl + t / 4, "green_to": lsl + 3 * t / 4, "qualify_with": "5 consecutive greens"}


# ------------------------------------------------------------------ 22 measurement system
def p_msa(p) -> bool:
    return bool(p.get("intent") == "qualify_measurement" or p.get("msa_status") in ("unknown", "expired"))


def types_msa(p) -> tuple[str, ...]:
    if p.get("data_kind") == "attribute" or p.get("measurement_kind") == "attribute":
        return ("ATTRIBUTE_AGREEMENT",)
    return ("TYPE1", "GRR_CROSSED", "BIAS", "LINEARITY", "STABILITY")


def n_msa(p) -> list[str]:
    w = []
    if p.get("msa_status") == "expired":
        w.append("study expired")
    if p.get("destructive"):
        w.append("destructive tests: a nested gauge R&R is needed (not specified in the workbook)")
    return w


# ------------------------------------------------------------------ 23 compare groups
def p_compare(p) -> bool:
    return bool(p.get("intent") == "compare_groups" and (p.get("n_groups") or 0) >= 2)


def types_compare(p) -> tuple[str, ...]:
    ng = int(p.get("n_groups") or 0)
    if ng == 2:
        return ("BOX_PLOT", "WELCH_T_TEST", "PAIRED_T_TEST" if p.get("paired") else "MANN_WHITNEY")
    return ("BOX_PLOT", "LEVENE", "ANOVA_TUKEY", "KRUSKAL_WALLIS")


def n_compare(p) -> list[str]:
    w = []
    if p.get("groups_are_time_ordered"):
        w.append("groups defined by time order are not independent samples if the process drifts: use a control chart")
    if (p.get("min_group_n") or 0) < 5:
        w.append("fewer than 5 readings in a group: a test is not advised")
    return w


# ------------------------------------------------------------------ 24 lot acceptance
def p_lot(p) -> bool:
    return p.get("intent") == "lot_acceptance"


def types_lot(p) -> tuple[str, ...]:
    if p.get("destructive"):
        return ("SPRT",)
    if is_variable(p) and (_num(p, "normality_p") or 0) >= 0.05:
        return ("SAMPLING_PLAN_VARIABLES", "SAMPLING_PLAN_ATTRIBUTE")
    return ("SAMPLING_PLAN_ATTRIBUTE",)


def n_lot(p) -> list[str]:
    w = ["sampling protects against bad lots but does not control the process; reduced or skip-lot inspection fits a supplier in control with adequate capability"]
    if is_variable(p) and (_num(p, "normality_p") or 1) < 0.05:
        w.append("non-normal measurements: an attribute plan instead of a variables plan")
    return w


# ------------------------------------------------------------------ 25 DOE
def p_doe(p) -> bool:
    return p.get("intent") == "optimise_settings"


def types_doe(p) -> tuple[str, ...]:
    nf, known = int(p.get("n_factors") or 0), int(p.get("n_known_important") or 0)
    if 2 <= known <= 4:
        return ("RESPONSE_SURFACE",)
    if nf >= 5:
        return ("FRACTIONAL_FACTORIAL_SCREENING",)
    return ("FACTORIAL_SCREENING",)


def pre_doe_gauge(p):
    st = p.get("msa_status")
    return (st != "unacceptable", f"gauge status {st}" if st else "no gauge study")


def n_doe(p) -> list[str]:
    w = ["randomised run order and confirmation runs afterwards are required"]
    if p.get("historical_data"):
        w.append("historical (unplanned) data: regression only, the coefficients are associations")
    if p.get("msa_status") == "unacceptable":
        w.append("run the gauge study first")
    return w
