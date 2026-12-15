# Explain in a note what this file holds: the 25 rules of the chart-selection sheet, each deciding from a data profile which chart fits.
"""The 25 rows of the chart-selection sheet as AdviceRule entries (priority numbers as given: lower is shown first). Pure: every predicate reads the profile mapping only.

The profile is the data profile of app.spc.advisor.build_data_profile plus a context the service adds (flags of the parameter, specification, measurement-system status,
frozen charts, groups, categories ...). Keys beginning with an underscore carry the raw numbers the details are computed from and are never returned.
"""
# Make type hints be read later so they can refer to classes defined further down.
from __future__ import annotations

# Import math for checks on numbers and for square roots and logs.
import math
# Import the type names for any value and for read-only dictionaries.
from typing import Any, Mapping

# Import numpy, the maths library for lists of numbers.
import numpy as np
# Import the statistics tools from scipy.
from scipy import stats

# Set the default Cp needed to accept a process for acceptance control charts.
CP_ACCEPTANCE_DEFAULT = 2.0
# Set the lowest Cp the configured threshold may ever have.
CP_ACCEPTANCE_FLOOR = 1.67                 # the configured threshold may never go below this
# Set the number of points below which limits are only trial limits.
FEW_POINTS = 20


# Define a helper that reads a value from the profile, with a default for missing values.
def _g(p: Mapping[str, Any], k: str, default=None):
    # Read the value for the key.
    v = p.get(k, default)
    # Return the default if the value is missing, otherwise the value.
    return default if v is None else v


# Define a helper that reads a number from the profile.
def _num(p, k):
    # Read the value for the key.
    v = p.get(k)
    # Return None for a missing or not-a-number value, otherwise the value as a float.
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


# Define a check for measured (variable) data.
def is_variable(p) -> bool:
    # Return True when the data kind is variable.
    return p.get("data_kind") == "variable"


# Define a check for counted (attribute) data.
def is_attribute(p) -> bool:
    # Return True when the data kind is attribute.
    return p.get("data_kind") == "attribute"


# Define a check for readings that strongly follow each other without a trend.
def strong_autocorrelation(p) -> bool:
    # Read the lag-1 autocorrelation and the trend test p-value.
    r1, mk = _num(p, "lag1_autocorr"), _num(p, "mann_kendall_p")
    # Return True for variable data with at least 30 points, a strong autocorrelation, and no significant trend.
    return bool(is_variable(p) and p.get("n_points", 0) >= 30 and r1 is not None and abs(r1) > 0.5 and (mk is None or mk >= 0.05))


# Define a check for a significant trend.
def significant_trend(p) -> bool:
    # Read the trend test p-value.
    mk = _num(p, "mann_kendall_p")
    # Return True for variable data with at least 30 points and a p-value below 0.05.
    return bool(is_variable(p) and p.get("n_points", 0) >= 30 and mk is not None and mk < 0.05)


# Define a helper that reads the expected count per sample.
def expected_count(p) -> float | None:
    # Return that number, or None.
    return _num(p, "expected_count_per_sample")


# Define a helper that makes a note when there are too few points.
def trial_note(n: int, what: str, minimum: int = FEW_POINTS) -> list[str]:
    # Return a note saying the limits are trial limits when the count is below the minimum, otherwise an empty list.
    return [f"only {n} {what}: trial limits"] if n < minimum else []


# ------------------------------------------------------------------ 1  I-MR
# Define the rule that decides whether the individuals chart fits.
def p_individuals(p) -> bool:
    # Return True for variable single readings with no strong autocorrelation, no trend,
    return bool(is_variable(p) and p.get("n_mode") in (None, 1) and not strong_autocorrelation(p) and not significant_trend(p)
                # and one stream of data.
                and p.get("n_streams", 1) in (None, 0, 1))


# Define the notes for the individuals chart.
def n_individuals(p) -> list[str]:
    # Start the notes with a trial limits note when there are few readings.
    w = trial_note(int(p.get("n_points", 0)), "readings")
    # Check whether the data has natural subgroups.
    if p.get("natural_subgroups"):
        # If so, add a note that they are available.
        w.append("NATURAL_SUBGROUPS_AVAILABLE")
    # Read the skewness.
    sk = _num(p, "skewness")
    # Check whether the data is strongly skewed.
    if sk is not None and abs(sk) > 1.0:
        # If so, add a note suggesting a transformation.
        w.append("SKEWED_DATA: I-MR flagged, a transformation is suggested")
    # Return the notes.
    return w


# Define the example limits for the individuals chart.
def d_individuals(p) -> dict:
    # Take the values from the profile.
    x = p.get("_values")
    # Check whether there are too few values or they do not vary.
    if x is None or len(x) < 2 or float(np.ptp(x)) == 0:
        # If so, return nothing.
        return {}
    # Import the individuals chart limits function.
    from app.spc.charts import imr_limits
    # Calculate the limits.
    r = imr_limits(np.asarray(x, dtype="float64"))
    # Return the centre line, limits, sigma and moving range limit.
    return {"cl": r.cl, "ucl": r.ucl, "lcl": r.lcl, "sigma": r.sigma, "mr_ucl": 3.2665 * (r.sigma * 1.128379)}


# ------------------------------------------------------------------ 2  X-bar R / 3 X-bar S / 4 variable n
# Define the rule that decides whether the X-bar and R chart fits.
def p_xbar_r(p) -> bool:
    # Return True for variable data with equal subgroup sizes from 2 to 8.
    return bool(is_variable(p) and p.get("equal_n") and p.get("n_mode") is not None and 2 <= p["n_mode"] <= 8)


# Define a helper that gives the note for subgroups that are not shown to be rational.
def _rational(p) -> list[str]:
    # Return the note asking to fix the subgrouping first.
    return ["RATIONAL_SUBGROUP_CHECK_FAILED: the subgroups are not shown to be rational (one source of variation inside a subgroup): fix the subgrouping before trusting the limits"] if p.get("rational") is False else []


# Define the notes for the X-bar and R chart.
def n_xbar_r(p) -> list[str]:
    # Count the subgroups.
    k = len(p.get("_subgroups") or []) or p.get("n_subgroups") or 0
    # Return a trial limits note when there are few subgroups, plus the rational subgroup note.
    return (trial_note(int(k), "subgroups") if k else []) + _rational(p)


# Define the example limits for the X-bar and R chart.
def d_xbar_r(p) -> dict:
    # Take the subgroups from the profile.
    groups = p.get("_subgroups")
    # Check whether there are fewer than 2.
    if not groups or len(groups) < 2:
        # If so, return nothing.
        return {}
    # Import the table of constants.
    from app.spc import constants
    # Import the factor for X-bar limits.
    from app.spc.subgroups import a2_and_a3
    # Turn each subgroup into a list of numbers.
    a = [np.asarray(g, dtype="float64") for g in groups]
    # Calculate the typical subgroup size.
    n = int(round(float(np.mean([len(g) for g in a]))))
    # Calculate the average range.
    rbar = float(np.mean([np.ptp(g) for g in a]))
    # Calculate the grand average.
    grand = float(np.mean([g.mean() for g in a]))
    # Look up the factor for the size.
    a2 = a2_and_a3(n)[0]
    # Return the limits of the X-bar chart and of the R chart.
    return {"xbar_cl": grand, "xbar_ucl": grand + a2 * rbar, "xbar_lcl": grand - a2 * rbar, "r_cl": rbar, "r_ucl": constants.D4(n) * rbar, "r_lcl": constants.D3(n) * rbar}


# Define the rule that decides whether the X-bar and S chart fits.
def p_xbar_s(p) -> bool:
    # Return True for variable data with equal subgroup sizes of 9 or more.
    return bool(is_variable(p) and p.get("equal_n") and p.get("n_mode") is not None and p["n_mode"] >= 9)


# Define the notes for the X-bar and S chart.
def n_xbar_s(p) -> list[str]:
    # Start from the notes of the X-bar and R chart.
    w = n_xbar_r(p)
    # Check whether the subgroups are 25 or larger.
    if p.get("n_mode") is not None and p["n_mode"] >= 25:
        # If so, add a note that the limits become very tight.
        w.append("very large subgroups: the limits become very tight and flag shifts of no practical importance; consider a between/within chart or a larger sampling interval")
    # Return the notes.
    return w


# Define the example limits for the X-bar and S chart.
def d_xbar_s(p) -> dict:
    # Take the subgroups from the profile.
    groups = p.get("_subgroups")
    # Check whether there are fewer than 2.
    if not groups or len(groups) < 2:
        # If so, return nothing.
        return {}
    # Import the table of constants.
    from app.spc import constants
    # Turn each subgroup into a list of numbers.
    a = [np.asarray(g, dtype="float64") for g in groups]
    # Calculate the typical subgroup size.
    n = int(round(float(np.mean([len(g) for g in a]))))
    # Look up the c4 factor.
    c4 = constants.c4_exact(n)
    # Calculate the average standard deviation.
    sbar = float(np.mean([g.std(ddof=1) for g in a]))
    # Calculate the grand average.
    grand = float(np.mean([g.mean() for g in a]))
    # Calculate the half width of the X-bar limits.
    half = 3.0 * sbar / (c4 * math.sqrt(n))
    # Calculate the lower factor for the S chart.
    b3 = max(0.0, 1 - 3 * math.sqrt(1 - c4 * c4) / c4)
    # Calculate the upper factor for the S chart.
    b4 = 1 + 3 * math.sqrt(1 - c4 * c4) / c4
    # Return the limits of the X-bar chart and of the S chart.
    return {"xbar_cl": grand, "xbar_ucl": grand + half, "xbar_lcl": grand - half, "s_cl": sbar, "s_ucl": b4 * sbar, "s_lcl": b3 * sbar}


# Define the rule that decides whether a chart for subgroups of different sizes fits.
def p_xbar_variable_n(p) -> bool:
    # Return True for variable data with subgroups of 2 or more that have different sizes.
    return bool(is_variable(p) and (p.get("n_max") or 0) >= 2 and p.get("equal_n") is False)


# Define which chart types apply for subgroups of different sizes.
def types_xbar_variable_n(p) -> tuple[str, ...]:
    # Find the smallest size above one.
    n_min_pos = p.get("n_min_positive") or p.get("n_min") or 1
    # Check whether the sizes differ by more than a factor of 2.
    wide = bool((p.get("n_max") or 0) / max(1, n_min_pos) > 2)
    # Return both charts if they do, otherwise only the first.
    return ("XBAR_S_VARIABLE", "XBAR_Z") if wide else ("XBAR_S_VARIABLE",)


# Define the notes for subgroups of different sizes.
def n_xbar_variable_n(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Check whether some subgroups have one reading.
    if p.get("n_min") == 1:
        # If so, add a note that they get the widest limits.
        w.append("subgroups of size 1 are plotted with the widest limits and add nothing to sigma")
    # Check whether streams are mixed.
    if p.get("mixed_streams"):
        # If so, add a note that the sizes vary because of that.
        w.append("STREAM_WARNING: the sizes vary because streams are mixed")
    # Return the notes.
    return w


# Define the example limits for subgroups of different sizes.
def d_xbar_variable_n(p) -> dict:
    # Take the subgroups from the profile.
    groups = p.get("_subgroups")
    # Check whether there are none.
    if not groups:
        # If so, return nothing.
        return {}
    # Import the table of constants.
    from app.spc import constants
    # Keep the subgroups with 2 or more readings.
    a = [np.asarray(g, dtype="float64") for g in groups if len(g) >= 2]
    # Check whether there are none left.
    if len(a) < 1:
        # If so, return nothing.
        return {}
    # Add up the degrees of freedom.
    dfs = sum(len(g) - 1 for g in a)
    # Calculate the pooled variance.
    sp2 = sum((len(g) - 1) * g.var(ddof=1) for g in a) / dfs
    # Calculate sigma.
    sigma = math.sqrt(sp2) / constants.c4_exact(dfs + 1)
    # Return the pooled standard deviation, sigma and the half width for each size.
    return {"s_pooled": math.sqrt(sp2), "sigma_hat": sigma, "half_widths": {str(len(g)): 3.0 * sigma / math.sqrt(len(g)) for g in a}}


# ------------------------------------------------------------------ 5  autocorrelation
# Define the rule that decides whether readings that follow each other need a special chart.
def p_autocorrelated(p) -> bool:
    # Read the lag-1 autocorrelation.
    r1 = _num(p, "lag1_autocorr")
    # Return True when the autocorrelation is strong and positive.
    return bool(strong_autocorrelation(p) and r1 is not None and r1 > 0.5)


# Define which chart types apply for readings that follow each other.
def types_autocorrelated(p) -> tuple[str, ...]:
    # Read the autocorrelation, using zero when missing.
    r1 = _num(p, "lag1_autocorr") or 0.0
    # Return two charts when the autocorrelation is very high, otherwise three.
    return ("EWMA_PREDICTION", "I_OVERALL") if abs(r1) >= 0.95 else ("RESIDUAL_AR1", "EWMA_PREDICTION", "I_OVERALL")


# Define the notes for readings that follow each other.
def n_autocorrelated(p) -> list[str]:
    # Start with the note to consider sampling less often.
    w = ["consider sampling less often first"]
    # Check whether the autocorrelation is 0.95 or more.
    if abs(_num(p, "lag1_autocorr") or 0) >= 0.95:
        # If so, add a note that the series is not stationary.
        w.append("|phi| >= 0.95: the series is not stationary, RESIDUAL_AR1 is not recommended")
    # Add the note that a trend test is mandatory.
    w.append("I_OVERALL needs a mandatory trend test")
    # Return the notes.
    return w


# ------------------------------------------------------------------ 6  small shifts
# Define a helper that reads the shift size the person cares about.
def shift_of_interest(p) -> float | None:
    # Return that number, or None.
    return _num(p, "shift_of_interest")


# Define the rule that decides whether a chart for small shifts fits.
def p_small_shift(p) -> bool:
    # Read the shift of interest.
    d = shift_of_interest(p)
    # Check whether it is 2 or more.
    if d is not None and d >= 2.0:
        # If so, a small shift chart does not fit.
        return False
    # Check whether the readings strongly follow each other.
    if strong_autocorrelation(p):
        # If so, it does not fit either.
        return False
    # Return True when the aim is small shifts or the shift is below 1.5.
    return bool(p.get("intent") == "detect_small_shift" or (d is not None and d < 1.5))


# Define the example figures for the small shift charts.
def d_small_shift(p) -> dict:
    # Import the run length calculations.
    from app.spc import run_length as rl
    # Read the shift, using 1 when missing.
    d = shift_of_interest(p) or 1.0
    # Calculate the average run length of a Shewhart chart for that shift.
    shew = rl.average_run_length_after_a_shift(d, 1, 3.0)["arl"]
    # Return the run lengths of the Shewhart, CUSUM and EWMA designs,
    return {"shift": d, "arl1_shewhart": shew, "arl1_cusum_k0.5_h5": rl.cusum_arl(0.5, 5.0, d), "arl1_ewma_lambda0.1_L2.814": rl.ewma_arl(0.1, 2.814, d),
            # and the suggested designs,
            "arl1_ewma_lambda0.2_L2.962": rl.ewma_arl(0.2, 2.962, d), "designs": {"EWMA": {"lambda": 0.2, "L": 2.962}, "CUSUM": {"k": 0.5, "h": 5}},
            # and a note to keep a Shewhart chart alongside for large sudden shifts.
            "keep_alongside": "a Shewhart individuals or X-bar chart for large sudden shifts, or the combined Shewhart-CUSUM"}


# Define the notes for the small shift charts.
def n_small_shift(p) -> list[str]:
    # Return a note that a baseline must supply sigma, when sigma is not available.
    return ["the sampling baseline must supply sigma before limits are set"] if not p.get("sigma_available", True) else []


# ------------------------------------------------------------------ 7  multivariate
# Define the rule that decides whether a multivariate chart fits.
def p_multivariate(p) -> bool:
    # Return True for multivariate data whose parameters are correlated at 0.3 or more.
    return bool(p.get("data_kind") == "multivariate" and (_num(p, "max_abs_correlation") or 0) >= 0.3)


# Define which chart types apply for multivariate data.
def types_multivariate(p) -> tuple[str, ...]:
    # Read the number of parameters and the condition number.
    pp, cond = int(p.get("n_parameters", 2)), _num(p, "condition_number") or 1.0
    # Check whether there are many parameters or the matrix is badly conditioned.
    if pp > 10 or cond > 1e6:
        # If so, suggest the PCA chart.
        return ("PCA_T2_SPE",)
    # Check whether the aim is small shifts.
    if p.get("intent") == "detect_small_shift":
        # If so, suggest MEWMA first.
        return ("MEWMA", "T2_INDIVIDUAL")
    # Otherwise, suggest T-squared first.
    return ("T2_INDIVIDUAL", "MEWMA")


# Define the notes for multivariate data.
def n_multivariate(p) -> list[str]:
    # Read the number of parameters and the number of baseline units.
    pp, m = int(p.get("n_parameters", 2)), int(p.get("m_units", 0))
    # Calculate the baseline size needed.
    need = max(50, 10 * pp)
    # Add a note when the baseline is too small.
    w = [f"baseline too small (need {need})"] if m < need else []
    # Add a note that single-parameter charts are kept for diagnosis.
    w.append("univariate charts are kept for diagnosis after a signal")
    # Return the notes.
    return w


# Define the example figures for multivariate data.
def d_multivariate(p) -> dict:
    # Read the number of parameters and the number of baseline units.
    pp, m = int(p.get("n_parameters", 2)), int(p.get("m_units", 0))
    # Start with the baseline size needed.
    out = {"required_baseline_units": max(50, 10 * pp)}
    # Check whether there are enough units.
    if m > pp + 1:
        # If so, add the formula of the Phase II limit.
        out["phase_ii_ucl"] = "p (m + 1)(m - 1) / (m (m - p)) F(1 - alpha; p, m - p)"
        # Add its value.
        out["phase_ii_ucl_value"] = float(pp * (m + 1) * (m - 1) / (m * (m - pp)) * stats.f.ppf(0.9973, pp, m - pp))
    # Return the figures.
    return out


# ------------------------------------------------------------------ 8  short run
# Define the rule that decides whether a short run chart fits.
def p_short_run(p) -> bool:
    # Return True for variable data with 3 or more products and fewer than 20 readings per product.
    return bool(is_variable(p) and (p.get("n_products") or 0) >= 3 and (_num(p, "median_readings_per_product") or 1e9) < 20)


# Define which chart types apply for short runs.
def types_short_run(p) -> tuple[str, ...]:
    # Read the p-value of the test that product spreads are equal.
    lp = _num(p, "levene_p_products")
    # Return two charts when the spreads are equal, otherwise one.
    return ("Z_MR", "DEVIATION_FROM_NOMINAL") if lp is not None and lp >= 0.05 else ("Z_MR",)


# Define the notes for short runs.
def n_short_run(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Loop over the products that are excluded.
    for pid in p.get("products_excluded") or []:
        # Add a note that the product has too little data.
        w.append(f"product {pid} has no target and fewer than 5 readings: excluded until a baseline exists")
    # Check whether the data is subgrouped.
    if p.get("subgrouped"):
        # If so, add a note that the subgrouped variant is not specified yet.
        w.append("subgrouped short runs: the standardised X-bar/R variant is not yet specified")
    # Return the notes.
    return w


# ------------------------------------------------------------------ 9  P chart / 10 NP chart / 11 C chart / 12 U chart
# Define a helper that tells whether events are rare.
def _rare(p) -> bool:
    # Read the expected count.
    e = expected_count(p)
    # Return True when it is below 1.
    return bool(e is not None and e < 1.0)


# Define the rule that decides whether the P chart fits.
def p_p_chart(p) -> bool:
    # Return True for counts of defective items with unequal sample sizes that are not rare.
    return bool(is_attribute(p) and p.get("attribute_kind") == "defectives" and p.get("equal_n") is False and not _rare(p))


# Define a helper that tells whether the Laney form is needed.
def _laney(p) -> bool:
    # Return True when the counts vary more or less than chance and there are at least 20 samples.
    return bool(p.get("dispersion_verdict") in ("overdispersed", "underdispersed") and (p.get("n_samples") or p.get("n_points") or 0) >= 20)


# Define which chart types apply for the P chart.
def types_p_chart(p) -> tuple[str, ...]:
    # Start with the Laney chart first when needed.
    t = ["LANEY_P", "P_CHART"] if _laney(p) else ["P_CHART"]
    # Check whether the sample sizes differ by more than 4 times.
    if (p.get("n_max") or 0) / max(1, p.get("n_min") or 1) > 4:
        # If so, add the standardised chart.
        t.append("Z_P")
    # Return the chart types.
    return tuple(t)


# Define the notes for count charts.
def n_attr(p) -> list[str]:
    # Start with a trial limits note when there are few samples.
    w = trial_note(int(p.get("n_samples") or p.get("n_points") or 0), "samples")
    # Read the expected count.
    e = expected_count(p)
    # Check whether it is below 5.
    if e is not None and e < 5:
        # If so, add a note to use exact limits.
        w.append(f"expected count {e:g} below 5: use exact binomial limits")
    # Return the notes.
    return w


# Define the rule that decides whether the NP chart fits.
def p_np_chart(p) -> bool:
    # Return True for counts of defective items with equal sample sizes that are not rare.
    return bool(is_attribute(p) and p.get("attribute_kind") == "defectives" and p.get("equal_n") is True and not _rare(p))


# Define which chart types apply for the NP chart.
def types_np_chart(p) -> tuple[str, ...]:
    # Return the Laney chart first when needed.
    return ("LANEY_P", "NP_CHART", "P_CHART") if _laney(p) else ("NP_CHART", "P_CHART")


# Define the notes for the NP chart.
def n_np_chart(p) -> list[str]:
    # Start from the notes for count charts.
    w = n_attr(p)
    # Read the expected count.
    e = expected_count(p)
    # Check whether it is exactly 5.
    if e is not None and abs(e - 5.0) < 1e-9:
        # If so, add a note that it is borderline.
        w.insert(0, "expected count 5: borderline")
    # Keep only the borderline note about the expected count when it is 5.
    w = [x for x in w if not x.startswith("expected count") or "borderline" in x] if e is not None and abs(e - 5.0) < 1e-9 else w
    # Return the notes.
    return w


# Define the example limits for the NP chart.
def d_np_chart(p) -> dict:
    # Read the sample sizes and the average defect rate.
    n, pb = p.get("_n"), p.get("p_bar")
    # Check whether either is missing.
    if not n or pb is None:
        # If so, return nothing.
        return {}
    # Take the first sample size.
    n0 = float(n[0])
    # Calculate the centre line.
    cl = n0 * pb
    # Calculate the half width of the limits.
    half = 3 * math.sqrt(n0 * pb * (1 - pb))
    # Return the centre line and the limits, with the lower limit never below zero.
    return {"cl": cl, "ucl": cl + half, "lcl": max(0.0, cl - half)}


# Define a helper that tells whether a weighted score was asked for without weights.
def _demerit_no_weights(p) -> bool:
    # Return True when the aim is weighted quality, the data is defect counts and no weights exist.
    return bool(p.get("intent") == "weighted_quality" and p.get("attribute_kind") == "defects" and not p.get("weights"))


# Define the rule that decides whether the C chart fits.
def p_c_chart(p) -> bool:
    # Return True for defect counts with equal sample sizes that are not rare and need no weights.
    return bool(is_attribute(p) and p.get("attribute_kind") == "defects" and p.get("equal_n") is True and not _rare(p) and not _demerit_no_weights(p))


# Define which chart types apply for the C chart.
def types_c_chart(p) -> tuple[str, ...]:
    # Work out whether there is more variation than chance with at least 20 samples.
    over = bool((_num(p, "variance_to_mean") or 0) > 2 and (p.get("n_samples") or 0) >= 20)
    # Return the Laney chart first when there is, otherwise the C chart.
    return ("LANEY_U", "C_CHART") if over else ("C_CHART",)


# Define the notes for the C chart.
def n_c_chart(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Read the average count.
    cbar = _num(p, "c_bar")
    # Check whether it is below 5.
    if cbar is not None and cbar < 5:
        # If so, add a note to use exact limits, with the exact upper limit.
        w.append(f"c-bar = {cbar:g} below 5: use exact limits (UCL {int(stats.poisson.ppf(1 - 0.00135, cbar))})")
    # Add a trial limits note when there are few samples.
    w += trial_note(int(p.get("n_samples") or p.get("n_points") or 0), "samples")
    # Check whether the variance is more than double the mean.
    if (_num(p, "variance_to_mean") or 0) > 2:
        # If so, add a note that defects are clustered.
        w.append("CLUSTERED_DEFECTS: more variation than a Poisson count; check for one cause producing many defects")
    # Return the notes.
    return w


# Define the example limits for the C chart.
def d_c_chart(p) -> dict:
    # Read the average count.
    cbar = _num(p, "c_bar")
    # Check whether it is missing.
    if cbar is None:
        # If so, return nothing.
        return {}
    # Return the centre line, the 3 sigma limits,
    return {"cl": cbar, "ucl": cbar + 3 * math.sqrt(cbar), "lcl": max(0.0, cbar - 3 * math.sqrt(cbar)),
            # and the exact upper limit.
            "exact_ucl": int(stats.poisson.ppf(1 - 0.00135, cbar))}


# Define the rule that decides whether the U chart fits.
def p_u_chart(p) -> bool:
    # Return True for defect counts with unequal sample sizes that are not rare and need no weights.
    return bool(is_attribute(p) and p.get("attribute_kind") == "defects" and p.get("equal_n") is False and not _rare(p) and not _demerit_no_weights(p))


# Define which chart types apply for the U chart.
def types_u_chart(p) -> tuple[str, ...]:
    # Return the Laney chart first when needed, otherwise the U chart.
    return ("LANEY_U", "U_CHART") if _laney(p) else ("U_CHART",)


# Define the example limits for the U chart.
def d_u_chart(p) -> dict:
    # Read the counts and the sample sizes.
    c, n = p.get("_c"), p.get("_n")
    # Check whether either is missing.
    if c is None or n is None:
        # If so, return nothing.
        return {}
    # Calculate the average rate.
    ub = float(np.sum(c) / np.sum(n))
    # Return the centre line and the upper limit for each sample size.
    return {"cl": ub, "ucl_by_n": {str(int(k)): ub + 3 * math.sqrt(ub / k) for k in sorted(set(float(x) for x in n))}}


# ------------------------------------------------------------------ 13 demerit
# Define the rule that decides whether a demerit chart fits.
def p_demerit(p) -> bool:
    # Return True for defect counts when the aim is weighted quality.
    return bool(is_attribute(p) and p.get("attribute_kind") == "defects" and p.get("intent") == "weighted_quality")


# Define which chart types apply for demerits.
def types_demerit(p) -> tuple[str, ...]:
    # Return the demerit chart when weights exist, otherwise the U chart.
    return ("DEMERIT", "C_CHART") if p.get("weights") else ("U_CHART",)


# Define the notes for the demerit chart.
def n_demerit(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Check whether there are no weights.
    if not p.get("weights"):
        # If so, add a note asking to define the class weights.
        w.append("NO_WEIGHTS_DEFINED: define the class weights (PUT /api/v1/parameters/{id}/defect-classes) or chart each class with a U chart")
    # Check whether the weights changed during the baseline.
    if p.get("weights_changed_in_baseline"):
        # If so, add a note to split the baseline.
        w.append("the class weights changed during the baseline: split the baseline (BASELINE_SPLIT_REQUIRED)")
    # Read the class rates and the weights.
    rates, wt = p.get("class_rates") or {}, p.get("weights") or {}
    # Calculate each class's share of the score.
    contrib = {k: wt[k] * rates.get(k, 0.0) for k in wt}
    # Add up the score.
    tot = sum(contrib.values())
    # Check whether one class makes up over 80 percent of it.
    if tot > 0 and max(contrib.values()) / tot > 0.8:
        # If so, add a note that the chart is really about that class.
        w.append("one class dominates the score: the chart is effectively a chart of that class")
    # Return the notes.
    return w


# Define the example limits for the demerit chart.
def d_demerit(p) -> dict:
    # Read the class rates, the weights and the average number of units.
    rates, wt, n = p.get("class_rates") or {}, p.get("weights") or {}, _num(p, "mean_units") or 1.0
    # Calculate the centre line.
    centre = sum(wt[k] * rates.get(k, 0.0) for k in wt)
    # Calculate sigma.
    sigma = math.sqrt(sum(wt[k] ** 2 * rates.get(k, 0.0) for k in wt) / n)
    # Return the centre line, the limits and a suggested companion chart.
    return {"cl": centre, "ucl": centre + 3 * sigma, "lcl": max(0.0, centre - 3 * sigma), "companion": "a separate C or U chart for the critical defects"}


# ------------------------------------------------------------------ 14 rare events
# Define the rule that decides whether a chart for rare events fits.
def p_rare(p) -> bool:
    # Check whether the data is a series of events.
    if p.get("data_kind") == "events":
        # If so, it fits.
        return True
    # Otherwise, return True for rare attribute data or data that is mostly zero.
    return bool(is_attribute(p) and (_rare(p) or (_num(p, "zero_share") or 0) > 0.5))


# Define which chart types apply for rare events.
def types_rare(p) -> tuple[str, ...]:
    # Check whether the data is a series of events.
    if p.get("data_kind") == "events":
        # If so, return both charts when a counter exists, otherwise the time chart.
        return ("G_CHART", "T_CHART") if p.get("has_counter") else ("T_CHART",)
    # Otherwise, return the gap chart and the count between chart.
    return ("G_CHART", "CCC_CHART")


# Define the notes for rare events.
def n_rare(p) -> list[str]:
    # Read the number of events.
    ne = int(p.get("n_events") or p.get("n_points") or 0)
    # Start an empty list of notes.
    w = []
    # Check whether there are fewer than 5 events.
    if ne < 5:
        # If so, add a note that there are no limits.
        w.append("under 5 events: a display only, no limits")
    # Otherwise, check whether there are fewer than 20.
    elif ne < 20:
        # If so, add a note that the limits are trial limits.
        w.append("fewer than 20 events: trial limits")
    # Check whether the volume varies.
    if p.get("volume_varies"):
        # If so, add a note to prefer units between events.
        w.append("production volume varies: prefer units between events")
    # Check whether events cluster.
    if p.get("events_clustered"):
        # If so, add a note that they are not geometric.
        w.append("events cluster by cause: not geometric / exponential")
    # Return the notes.
    return w


# Define the example limits for rare events.
def d_rare(p) -> dict:
    # Read the average gap.
    gbar = _num(p, "g_bar")
    # Check whether it is missing.
    if gbar is None:
        # If so, return nothing.
        return {}
    # Calculate the chance of an event at each unit.
    ph = 1.0 / (gbar + 1.0)
    # Return the probability limits,
    return {"p_hat": ph, "ucl_probability": math.log(0.0027 / 2) / math.log(1 - ph) - 1, "lcl_probability": math.log(1 - 0.0027 / 2) / math.log(1 - ph) - 1,
            # and the 3 sigma upper limit.
            "ucl_three_sigma": gbar + 3 * math.sqrt(gbar * (gbar + 1))}


# ------------------------------------------------------------------ 15 non-normal
# Define the rule that decides whether a chart for non-normal data fits.
def p_non_normal(p) -> bool:
    # Read the normality test p-value.
    npv = _num(p, "normality_p")
    # Return True for variable data with at least 30 points that fail the test, have no trend, no outliers, no mixed streams and a fine resolution.
    return bool(is_variable(p) and p.get("n_points", 0) >= 30 and npv is not None and npv < 0.05 and not significant_trend(p)
                # This line continues the conditions above.
                and not p.get("outliers_flagged") and not p.get("mixed_streams") and not p.get("coarse_resolution"))


# Define which chart types apply for non-normal data.
def types_non_normal(p) -> tuple[str, ...]:
    # Check whether subgroups have 4 or more readings.
    if (p.get("n_mode") or 1) >= 4:
        # If so, return the X-bar and R chart and the non-normal capability.
        return ("XBAR_R", "NON_NORMAL_CAPABILITY")
    # Check whether all values are positive.
    if p.get("all_positive", True):
        # If so, return the Box-Cox chart and fitted limits.
        return ("BOX_COX_IMR", "FITTED_PROBABILITY_LIMITS")
    # Otherwise, return the Johnson chart and fitted limits.
    return ("JOHNSON_IMR", "FITTED_PROBABILITY_LIMITS")


# Define the notes for non-normal data.
def n_non_normal(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Check whether some values are not positive.
    if not p.get("all_positive", True):
        # If so, add a note about the transformations that remain.
        w.append("non-positive values: Box-Cox is unavailable without a recorded shift; Johnson or a fitted distribution is used")
    # Check whether there are fewer than 1000 readings.
    if (p.get("n_points") or 0) < 1000:
        # If so, add a note about percentiles.
        w.append("sample percentiles only with about 1 000 readings: use the quantile method from a fitted distribution")
    # Return the notes.
    return w


# ------------------------------------------------------------------ 16 lab QC
# Define the rule that decides whether a laboratory quality control chart fits.
def p_lab_qc(p) -> bool:
    # Return True when the parameter is a control material.
    return bool(p.get("is_control_material"))


# Define the notes for laboratory quality control.
def n_lab_qc(p) -> list[str]:
    # Start with a note that the Westgard rule set is only enabled here.
    w = ["RULE_SET WESTGARD is enabled only through this path"]
    # Check whether there are fewer than 20 results.
    if (p.get("n_points") or 0) < 20:
        # If so, add a note that the lines are provisional.
        w.append("fewer than 20 results: provisional lines from the manufacturer's assigned values, labelled")
    # Return the notes.
    return w


# ------------------------------------------------------------------ 17 acceptance
# Define a helper that gives the Cp needed for acceptance charts.
def cp_threshold(p) -> float:
    # Return the configured threshold, but never below the floor.
    return max(CP_ACCEPTANCE_FLOOR, _num(p, "cp_threshold") or CP_ACCEPTANCE_DEFAULT)


# Define the rule that decides whether an acceptance chart fits.
def p_acceptance(p) -> bool:
    # Read the estimated Cp.
    cp = _num(p, "cp")                                                   # the estimated Cp decides (the interval is shown, not used)
    # Check whether both limits exist.
    two = p.get("lsl") is not None and p.get("usl") is not None
    # Check whether only one limit exists.
    one = (p.get("lsl") is None) != (p.get("usl") is None)
    # Return True when the aim is to tolerate small shifts, the parameter is not customer critical, a limit exists, the spread is in control,
    return bool(p.get("intent") == "tolerate_small_shifts" and not p.get("is_customer_critical") and (two or one) and p.get("spread_in_control", True)
                # the data is normal, and the Cp is high enough.
                and p.get("normality_ok", True) is not False and (cp is None or cp >= cp_threshold(p)) and (cp is not None or one))


# Define the notes for the acceptance chart.
def n_acceptance(p) -> list[str]:
    # Return the two warnings: early warning of drift is given up, and the spread chart gates interpretation.
    return ["it gives up early warning of drift: small drifts will no longer signal", "the spread chart gates interpretation: a changed sigma invalidates the limits"]


# Define the example limits for the acceptance chart.
def d_acceptance(p) -> dict:
    # Read sigma, the subgroup size and the limits.
    sigma, n, usl, lsl = _num(p, "sigma_within"), int(p.get("subgroup_n") or 1), p.get("usl"), p.get("lsl")
    # Check whether sigma is missing.
    if not sigma:
        # If so, return nothing.
        return {}
    # Read the false alarm and risk settings.
    delta, alpha = float(p.get("delta") or 0.01), float(p.get("alpha") or 0.00135)
    # Calculate the normal values for each.
    zd, za = float(stats.norm.isf(delta)), float(stats.norm.isf(alpha))
    # Calculate how far the limits move in.
    shift = (zd - za / math.sqrt(n)) * sigma
    # Start the result with the two normal values.
    out = {"z_delta": zd, "z_alpha": za}
    # Check whether an upper specification limit exists.
    if usl is not None:
        # If so, add the upper control limit.
        out["ucl"] = usl - shift
    # Check whether a lower specification limit exists.
    if lsl is not None:
        # If so, add the lower control limit.
        out["lcl"] = lsl + shift
    # Return the figures.
    return out


# ------------------------------------------------------------------ 18 trend
# Define the rule that decides whether a trend chart fits.
def p_trend(p) -> bool:
    # Return True when drift is expected or segments between resets are trending.
    return bool(p.get("expected_drift") or p.get("intent") == "expected_drift" or (p.get("reset_events") and p.get("segments_trending")))


# Define the notes for the trend chart.
def n_trend(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Check whether there are fewer than 20 points.
    if (p.get("n_points") or 0) < 20:
        # If so, add a note with the number of points.
        w.append(f"only {int(p.get('n_points') or 0)} points in the segment")
    # Check whether wear is not linear.
    if p.get("nonlinear_wear"):
        # If so, add a note that the residuals show a pattern.
        w.append("non-linear wear: the residuals show a pattern")
    # Check whether the slopes differ between segments.
    if p.get("slopes_differ"):
        # If so, add a note that the pooled slope is not valid.
        w.append("slopes differ strongly between segments: the pooled slope is not valid")
    # Return the notes.
    return w


# Define the example figures for the trend chart.
def d_trend(p) -> dict:
    # Take the values from the profile.
    x = p.get("_values")
    # Check whether there are fewer than 3.
    if x is None or len(x) < 3:
        # If so, return nothing.
        return {}
    # Import the trend chart function.
    from app.spc.charts_variables import trend_regression_chart
    # Number the points from 1.
    t = np.arange(1, len(x) + 1, dtype="float64")
    # Start a try block because the fit may fail.
    try:
        # Fit the trend line.
        r = trend_regression_chart(t, np.asarray(x, dtype="float64"))
    # If anything goes wrong, do the next line.
    except Exception:           # noqa: BLE001
        # Return nothing.
        return {}
    # Return the intercept, slope, sigma and the half width.
    return {"intercept": r.intercept, "slope": r.slope, "sigma": r.sigma, "half_width": 3.0 * r.sigma}


# ------------------------------------------------------------------ 19 variation sources
# Define the rule that decides whether a chart to find variation sources fits.
def p_variation(p) -> bool:
    # Return True when the aim is to find the source of variation and there are at least 2 nested factors.
    return bool(p.get("intent") == "find_variation_source" and (p.get("n_nested_factors") or 0) >= 2)


# Define the notes for finding variation sources.
def n_variation(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Check whether the factors are crossed.
    if p.get("crossed_factors"):
        # If so, add a note to use a gauge study or two-way analysis instead.
        w.append("crossed rather than nested factors: use a gauge R&R or a two-way ANOVA instead")
    # Check whether the data is unbalanced.
    if p.get("unbalanced"):
        # If so, add a note that estimates are flagged.
        w.append("unbalanced data: REML estimates, flagged")
    # Return the notes.
    return w


# ------------------------------------------------------------------ 20 Pareto
# Define the rule that decides whether a Pareto chart fits.
def p_pareto(p) -> bool:
    # Return True for category data when the aim is to prioritise and there are at least 2 categories.
    return bool(p.get("data_kind") == "categories" and p.get("intent") in (None, "prioritise") and (p.get("n_categories") or 0) >= 2)


# Define the notes for the Pareto chart.
def n_pareto(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Read the total.
    tot = _num(p, "total") or 0.0
    # Check whether it is below 30.
    if tot < 30:
        # If so, add a note that there are too few to rank.
        w.append("too few to rank: the total is below 30")
    # Check whether the share of "other" is over 30 percent.
    if (_num(p, "other_share") or 0) > 0.30:
        # If so, add a note to improve the coding.
        w.append("more than 30 % uncoded or 'Other': improve the coding first")
    # Return the notes.
    return w


# Define the example figures for the Pareto chart.
def d_pareto(p) -> dict:
    # Import the Pareto function.
    from app.spc.inference import pareto_analysis
    # Read the categories.
    c = p.get("categories")
    # Check whether there are none.
    if not c:
        # If so, return nothing.
        return {}
    # Calculate the Pareto result.
    r = pareto_analysis(c)
    # Return the cumulative percentages and the vital few.
    return {"cumulative_pct": [row["cum_pct"] for row in r["rows"]], "vital_few": r["vital_few"]}


# ------------------------------------------------------------------ 21 pre-control
# Define the rule that decides whether pre-control fits.
def p_pre_control(p) -> bool:
    # Return True when the aim is a set-up check and both limits exist.
    return bool(p.get("intent") == "setup_check" and p.get("lsl") is not None and p.get("usl") is not None)


# Define which chart types apply for pre-control.
def types_pre_control(p) -> tuple[str, ...]:
    # Return pre-control with the frozen chart type when one exists, otherwise pre-control alone.
    return ("PRE_CONTROL", p["frozen_chart_type"]) if p.get("frozen_chart_type") else ("PRE_CONTROL",)


# Define the notes for pre-control.
def n_pre_control(p) -> list[str]:
    # Start with a note that it is a specification-based method, not statistical process control.
    w = ["a specification-based set-up method, not statistical process control: it assumes Cpk of at least about 1"]
    # Check whether a frozen chart exists.
    if p.get("frozen_chart_type"):
        # If so, add a note that the chart is for monitoring and pre-control only for set-up.
        w.append(f"{p['frozen_chart_type']} is for ongoing monitoring; pre-control only for the set-up phase")
    # Read Cpk.
    cpk = _num(p, "cpk")
    # Check whether it is below 1.
    if cpk is not None and cpk < 1:
        # If so, add a note that constant adjustment will be demanded.
        w.append("Cpk below 1: pre-control will demand constant adjustment")
    # Return the notes.
    return w


# Define the example figures for pre-control.
def d_pre_control(p) -> dict:
    # Read the two limits.
    lsl, usl = p["lsl"], p["usl"]
    # Calculate the tolerance.
    t = usl - lsl
    # Return the green zone, the middle half of the tolerance, and the rule to qualify with 5 greens in a row.
    return {"green_from": lsl + t / 4, "green_to": lsl + 3 * t / 4, "qualify_with": "5 consecutive greens"}


# ------------------------------------------------------------------ 22 measurement system
# Define the rule that decides whether a measurement system study fits.
def p_msa(p) -> bool:
    # Return True when the aim is to qualify the measurement or the study is unknown or expired.
    return bool(p.get("intent") == "qualify_measurement" or p.get("msa_status") in ("unknown", "expired"))


# Define which chart types apply for measurement system studies.
def types_msa(p) -> tuple[str, ...]:
    # Check whether the data or the measurement is attribute.
    if p.get("data_kind") == "attribute" or p.get("measurement_kind") == "attribute":
        # If so, return the attribute agreement study.
        return ("ATTRIBUTE_AGREEMENT",)
    # Otherwise, return the type 1, crossed, bias, linearity and stability studies.
    return ("TYPE1", "GRR_CROSSED", "BIAS", "LINEARITY", "STABILITY")


# Define the notes for measurement system studies.
def n_msa(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Check whether the study is expired.
    if p.get("msa_status") == "expired":
        # If so, add a note.
        w.append("study expired")
    # Check whether the tests are destructive.
    if p.get("destructive"):
        # If so, add a note that a nested study is needed.
        w.append("destructive tests: a nested gauge R&R is needed (not specified in the workbook)")
    # Return the notes.
    return w


# ------------------------------------------------------------------ 23 compare groups
# Define the rule that decides whether a comparison of groups fits.
def p_compare(p) -> bool:
    # Return True when the aim is to compare groups and there are at least 2.
    return bool(p.get("intent") == "compare_groups" and (p.get("n_groups") or 0) >= 2)


# Define which tests apply for comparing groups.
def types_compare(p) -> tuple[str, ...]:
    # Read the number of groups.
    ng = int(p.get("n_groups") or 0)
    # Check whether there are exactly 2.
    if ng == 2:
        # If so, return the box plot, Welch t-test and either a paired or Mann-Whitney test.
        return ("BOX_PLOT", "WELCH_T_TEST", "PAIRED_T_TEST" if p.get("paired") else "MANN_WHITNEY")
    # Otherwise, return the box plot and the tests for several groups.
    return ("BOX_PLOT", "LEVENE", "ANOVA_TUKEY", "KRUSKAL_WALLIS")


# Define the notes for comparing groups.
def n_compare(p) -> list[str]:
    # Start an empty list of notes.
    w = []
    # Check whether the groups are defined by time order.
    if p.get("groups_are_time_ordered"):
        # If so, add a note that they may not be independent.
        w.append("groups defined by time order are not independent samples if the process drifts: use a control chart")
    # Check whether a group has fewer than 5 readings.
    if (p.get("min_group_n") or 0) < 5:
        # If so, add a note that a test is not advised.
        w.append("fewer than 5 readings in a group: a test is not advised")
    # Return the notes.
    return w


# ------------------------------------------------------------------ 24 lot acceptance
# Define the rule that decides whether lot acceptance fits.
def p_lot(p) -> bool:
    # Return True when the aim is lot acceptance.
    return p.get("intent") == "lot_acceptance"


# Define which plans apply for lot acceptance.
def types_lot(p) -> tuple[str, ...]:
    # Check whether the tests are destructive.
    if p.get("destructive"):
        # If so, return the sequential test.
        return ("SPRT",)
    # Check whether the data is variable and normal.
    if is_variable(p) and (_num(p, "normality_p") or 0) >= 0.05:
        # If so, return both kinds of sampling plan.
        return ("SAMPLING_PLAN_VARIABLES", "SAMPLING_PLAN_ATTRIBUTE")
    # Otherwise, return the attribute sampling plan.
    return ("SAMPLING_PLAN_ATTRIBUTE",)


# Define the notes for lot acceptance.
def n_lot(p) -> list[str]:
    # Start with a note that sampling protects against bad lots but does not control the process.
    w = ["sampling protects against bad lots but does not control the process; reduced or skip-lot inspection fits a supplier in control with adequate capability"]
    # Check whether the data is variable and not normal.
    if is_variable(p) and (_num(p, "normality_p") or 1) < 0.05:
        # If so, add a note to use an attribute plan.
        w.append("non-normal measurements: an attribute plan instead of a variables plan")
    # Return the notes.
    return w


# ------------------------------------------------------------------ 25 DOE
# Define the rule that decides whether an experiment design fits.
def p_doe(p) -> bool:
    # Return True when the aim is to optimise settings.
    return p.get("intent") == "optimise_settings"


# Define which designs apply.
def types_doe(p) -> tuple[str, ...]:
    # Read the number of factors and the number of known important factors.
    nf, known = int(p.get("n_factors") or 0), int(p.get("n_known_important") or 0)
    # Check whether 2 to 4 factors are known to matter.
    if 2 <= known <= 4:
        # If so, return the response surface design.
        return ("RESPONSE_SURFACE",)
    # Check whether there are 5 or more factors.
    if nf >= 5:
        # If so, return the fractional factorial design.
        return ("FRACTIONAL_FACTORIAL_SCREENING",)
    # Otherwise, return the factorial design.
    return ("FACTORIAL_SCREENING",)


# Define the check that the gauge is good enough before an experiment.
def pre_doe_gauge(p):
    # Read the gauge status.
    st = p.get("msa_status")
    # Return whether the gauge is not unacceptable, and a message about the status.
    return (st != "unacceptable", f"gauge status {st}" if st else "no gauge study")


# Define the notes for an experiment design.
def n_doe(p) -> list[str]:
    # Start with a note that random run order and confirmation runs are required.
    w = ["randomised run order and confirmation runs afterwards are required"]
    # Check whether historical data is being used.
    if p.get("historical_data"):
        # If so, add a note that only regression is possible and the numbers show association, not cause.
        w.append("historical (unplanned) data: regression only, the coefficients are associations")
    # Check whether the gauge status is unacceptable.
    if p.get("msa_status") == "unacceptable":
        # If so, add a note to run the gauge study first.
        w.append("run the gauge study first")
    # Return the notes.
    return w
