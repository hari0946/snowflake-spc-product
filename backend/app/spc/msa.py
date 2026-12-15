# Explain in a note what this file does: measurement system analysis, which checks how good the gauge is, using only maths with no database.
"""Measurement system analysis (float64, no I/O): gauge R&R (ANOVA, average and range), % tolerance, bias, linearity, Type 1 study, attribute
agreement, measurement uncertainty and gauge stability. Study data arrive as complete balanced arrays; the service rejects unbalanced studies."""
# Make type hints be read later so they can refer to classes defined further down.
from __future__ import annotations

# Import math for checks such as "is this number finite" and for square roots.
import math

# Import numpy, the maths library for lists of numbers.
import numpy as np
# Import the statistics tools from scipy, such as the F and t distributions.
from scipy import stats

# Import MappingProxyType to make read-only tables of constants.
from types import MappingProxyType

# Import the custom errors this file raises.
from app.errors import BadArgument, InsufficientData, PreconditionFailed, ZeroVariance
# Import the table of SPC constants.
from app.spc import constants
# Import the subgroup helpers under the short name sg.
from app.spc import subgroups as sg

# Set the multiplier for the spread of a gauge, 6 standard deviations.
SPREAD_MULTIPLIER = 6.0
# Set the constant 1.41 used to count distinct categories the gauge can tell apart.
SQRT2 = 1.41            # AIAG ndc constant (prompt: 1.41)


# Define the error raised when a crossed study has missing cells.
class UnbalancedStudy(PreconditionFailed):
    # Explain in a note what the error means.
    """422-style precondition: missing cells in a crossed study."""
    # Set the status code of the error to 422.
    status_code = 422

    # Define how the error is created, from a list of missing cells.
    def __init__(self, missing: list) -> None:
        # Create the error with a message and the first 50 missing cells.
        super().__init__("UNBALANCED_STUDY", f"The study is unbalanced: {len(missing)} missing cell(s)", missing_cells=missing[:50])


# Define a helper that turns a percentage into a verdict word.
def verdict_of(pct: float | None) -> str | None:
    # Explain in a note the three bands: under 10, 10 to 30, over 30 percent.
    """< 10 % acceptable, 10-30 % conditional, > 30 % unacceptable."""
    # Check whether there is no percentage.
    if pct is None:
        # If so, return no verdict.
        return None
    # Return "acceptable" below 10, "conditional" up to 30, otherwise "unacceptable".
    return "acceptable" if pct < 10 else "conditional" if pct <= 30 else "unacceptable"


# ------------------------------------------------------------------ 86 % of tolerance

# Define the function that expresses the gauge error as a percentage of the tolerance.
def of_tolerance(grr: float, lsl=None, usl=None, multiplier: float = SPREAD_MULTIPLIER, process_mean: float | None = None) -> dict:
    # Explain in a note the formulas for two-sided and one-sided specifications.
    """%Tolerance = 100 multiplier GRR / (USL - LSL). One-sided: 100 (multiplier / 2) GRR / |limit - process mean| (flagged one_sided; needs the mean).
    No tolerance: value None, reason TOLERANCE_REQUIRED. USL <= LSL -> ValueError. multiplier must be 6 or 5.15."""
    # Check whether the spread multiplier is not 6 or 5.15.
    if multiplier not in (6, 6.0, 5.15):
        # If so, stop with an error.
        raise BadArgument("the spread multiplier is 6 or 5.15")
    # Check whether the gauge error is not a finite number of at least 0.
    if not (isinstance(grr, (int, float)) and math.isfinite(grr) and grr >= 0):
        # If so, stop with an error.
        raise BadArgument("GRR must be a finite number of at least 0")
    # Start the result with empty values.
    out = {"pct_grr_tol": None, "spread_multiplier": float(multiplier), "tolerance": None, "one_sided": False, "reason": None, "verdict": None}
    # Check whether both limits exist.
    if lsl is not None and usl is not None:
        # Check whether the upper limit is not above the lower limit.
        if not usl > lsl:
            # If so, stop with an error.
            raise BadArgument("USL must be above LSL (a zero or negative tolerance has no % of tolerance)")
        # Calculate the tolerance and the percentage of it used by the gauge error.
        out.update(tolerance=usl - lsl, pct_grr_tol=100 * multiplier * grr / (usl - lsl))
    # Otherwise, check whether only one limit exists.
    elif (lsl is None) != (usl is None):
        # Check whether the process mean is missing.
        if process_mean is None:
            # If so, record that a tolerance is required.
            out["reason"] = "TOLERANCE_REQUIRED"
            # Return the result as it is.
            return out
        # Pick the limit that exists.
        lim = usl if usl is not None else lsl
        # Work out the distance from the limit to the process mean.
        d = abs(lim - process_mean)
        # Mark the result one-sided and calculate the percentage using that distance.
        out.update(one_sided=True, tolerance=d, pct_grr_tol=100 * (multiplier / 2) * grr / d if d > 0 else None)
    # Otherwise, when there are no limits, do the next line.
    else:
        # Record that a tolerance is required.
        out["reason"] = "TOLERANCE_REQUIRED"
    # Work out the verdict from the percentage.
    out["verdict"] = verdict_of(out["pct_grr_tol"])
    # Return the result.
    return out


# Define a helper that finishes the gauge study from its variance parts.
def _finish(ev2: float, av2: float, pv2: float, flags: dict, lsl, usl, multiplier, ndc_const=SQRT2, mean=None, hist_sigma=None) -> dict:
    # Calculate the gauge error from the repeatability and reproducibility variances.
    grr = math.sqrt(ev2 + av2)
    # Calculate the part variation.
    pv = math.sqrt(pv2)
    # Calculate the total variation, or use the historical sigma if one was given.
    tv = math.sqrt(grr ** 2 + pv2) if hist_sigma is None else float(hist_sigma)
    # Calculate the percentage of tolerance.
    tol = of_tolerance(grr, lsl, usl, multiplier, mean)
    # Calculate the gauge error as a percentage of the total variation.
    pct_tv = 100 * grr / tv if tv > 0 else None
    # Check whether the parts do not vary at all.
    pv_zero = pv == 0
    # Choose the tolerance as the basis when parts do not vary and a tolerance exists, otherwise the total variation.
    basis = "tolerance" if (pv_zero and tol["pct_grr_tol"] is not None) else "tv"
    # Take the percentage that belongs to that basis.
    pct_basis = tol["pct_grr_tol"] if basis == "tolerance" else pct_tv
    # Return the result with the repeatability, reproducibility, gauge error, part and total variation, and the contribution percentage,
    return {"ev": math.sqrt(ev2), "av": math.sqrt(av2), "grr": grr, "pv": pv, "tv": tv, "pct_grr_tv": pct_tv, "pct_contribution": 100 * grr ** 2 / (grr ** 2 + pv2) if grr ** 2 + pv2 > 0 else None,
            # the percentage of tolerance, the multiplier, the tolerance and whether it is one-sided,
            "pct_grr_tol": tol["pct_grr_tol"], "spread_multiplier": tol["spread_multiplier"], "tolerance": tol["tolerance"], "tolerance_one_sided": tol["one_sided"],
            # the reason for a missing tolerance, the number of distinct categories and the verdict,
            "tolerance_reason": tol["reason"], "ndc": int(math.floor(ndc_const * pv / grr)) if grr > 0 else None, "verdict": verdict_of(pct_basis),
            # the basis of the verdict, whether parts do not vary, and any extra flags.
            "verdict_basis": basis, "pv_zero": pv_zero, **flags}


# ------------------------------------------------------------------ 84 ANOVA method

# Define the function for the ANOVA method of a gauge study.
def gauge_r_r_anova_method(data, lsl=None, usl=None, pool_p: float = 0.05, multiplier: float = SPREAD_MULTIPLIER, historical_sigma: float | None = None,
                           # This input holds the process mean.
                           process_mean: float | None = None) -> dict:
    # Explain in a note how the crossed study is analysed and which errors can be raised.
    """Crossed study y[part, operator, trial] by two-way ANOVA with interaction. If the interaction F-test p > pool_p (use 1.0 to never pool; AIAG uses 0.25) the interaction
    is pooled into the error. EV^2 = MS_E (or MS_E'), AV^2 = sigma_op^2 + sigma_int^2 (negative components clamped at 0 and listed), PV^2, GRR =
    sqrt(EV^2 + AV^2), TV = sqrt(GRR^2 + PV^2) (or `historical_sigma`), %GRR(TV), %GRR(tolerance), % contribution and ndc = floor(1.41 PV / GRR).
    r = 1 -> InsufficientData; fewer than 2 parts or operators -> InsufficientData. Zero repeatability variance and zero reproducibility
    -> ZeroVariance."""
    # Turn the data into a three-dimensional list of numbers.
    y = np.asarray(data, dtype="float64")
    # Check that it is complete and finite.
    if y.ndim != 3 or not np.all(np.isfinite(y)):
        # If not, stop with an error.
        raise BadArgument("data must be a complete parts x operators x trials array")
    # Read the number of parts, operators and trials.
    p, o, r = y.shape
    # Check whether there are fewer than 2 trials.
    if r < 2:
        # If so, stop with an error because repeatability needs repeated readings.
        raise InsufficientData(r, 2, "at least 2 trials are needed to estimate repeatability")
    # Check whether there are fewer than 2 parts or operators.
    if p < 2 or o < 2:
        # If so, stop with an error.
        raise InsufficientData(min(p, o), 2, "at least 2 parts and 2 operators are needed")
    # Calculate the grand average.
    g = y.mean()
    # Calculate the averages for each part, operator and part-operator cell.
    pm, om, cm = y.mean(axis=(1, 2)), y.mean(axis=(0, 2)), y.mean(axis=2)
    # Calculate the sum of squares between parts.
    ss_part = o * r * np.sum((pm - g) ** 2)
    # Calculate the sum of squares between operators.
    ss_op = p * r * np.sum((om - g) ** 2)
    # Calculate the sum of squares of the part-operator interaction.
    ss_int = r * np.sum((cm - pm[:, None] - om[None, :] + g) ** 2)
    # Calculate the sum of squares of the repeatability error.
    ss_e = np.sum((y - cm[:, :, None]) ** 2)
    # Work out the degrees of freedom of each source.
    df_part, df_op, df_int, df_e = p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)
    # Divide each sum of squares by its degrees of freedom to get the mean squares.
    ms_part, ms_op, ms_int, ms_e = ss_part / df_part, ss_op / df_op, ss_int / df_int, ss_e / df_e
    # Check whether the repeatability error is zero.
    if ms_e == 0:
        # If so, stop with an error because the gauge resolution is too coarse.
        raise ZeroVariance("no repeatability variation (MS_E = 0): the gauge resolution is too coarse for a variance-components study")
    # Calculate the F value of the interaction.
    f_int = ms_int / ms_e
    # Calculate its p-value.
    p_int = float(stats.f.sf(f_int, df_int, df_e))
    # Decide whether the interaction is not significant and should be pooled into the error.
    pooled = bool(p_int > pool_p)
    # Start the table of results with the part row,
    rows = [{"source": "part", "df": df_part, "ss": float(ss_part), "ms": float(ms_part), "f": float(ms_part / ms_int) if ms_int > 0 else None,
             # and its p-value.
             "p_value": float(stats.f.sf(ms_part / ms_int, df_part, df_int)) if ms_int > 0 else None},
            # Add the operator row,
            {"source": "operator", "df": df_op, "ss": float(ss_op), "ms": float(ms_op), "f": float(ms_op / ms_int) if ms_int > 0 else None,
             # and its p-value.
             "p_value": float(stats.f.sf(ms_op / ms_int, df_op, df_int)) if ms_int > 0 else None},
            # Add the interaction row.
            {"source": "part*operator", "df": df_int, "ss": float(ss_int), "ms": float(ms_int), "f": float(f_int), "p_value": p_int},
            # Add the repeatability row.
            {"source": "repeatability", "df": df_e, "ss": float(ss_e), "ms": float(ms_e), "f": None, "p_value": None}]
    # Start an empty list of components that were raised to zero.
    clamped = []

    # Define a helper that raises a negative variance to zero and notes it.
    def cl(name, v):
        # Check whether the value is negative.
        if v < 0:
            # If so, record the name.
            clamped.append(name)
        # Return the value, never below zero.
        return max(0.0, float(v))
    # Check whether the interaction is pooled.
    if pooled:
        # Calculate the pooled error.
        ms_ep = (ss_int + ss_e) / (p * o * r - p - o + 1)
        # Calculate the repeatability, operator and interaction variances.
        ev2, op2, int2 = ms_ep, cl("operator", (ms_op - ms_ep) / (p * r)), 0.0
        # Calculate the part variance.
        pv2 = cl("part", (ms_part - ms_ep) / (o * r))
    # Otherwise, use the full model.
    else:
        # Calculate the repeatability, operator and interaction variances.
        ev2, op2, int2 = ms_e, cl("operator", (ms_op - ms_int) / (p * r)), cl("interaction", (ms_int - ms_e) / r)
        # Calculate the part variance.
        pv2 = cl("part", (ms_part - ms_int) / (o * r))
    # Finish the study from these variances.
    out = _finish(ev2, op2 + int2, pv2, {}, lsl, usl, multiplier, mean=process_mean if process_mean is not None else float(g), hist_sigma=historical_sigma)
    # Add the study sizes, the ANOVA table, whether it was pooled and the components,
    out.update(p=p, o=o, r=r, anova=rows, pooled=pooled, interaction=math.sqrt(int2), reproducibility_operator=math.sqrt(op2), clamped_components=clamped,
               # the interaction p-value and the method name.
               interaction_p=p_int, method="anova")
    # Record whether the process variation can be judged.
    out["process_variation_judgement"] = "unable" if out["pv_zero"] else "available"
    # Check whether the parts do not vary.
    if out["pv_zero"]:
        # If so, add a note explaining that the study cannot judge the gauge against process variation,
        out["note"] = ("parts do not vary (PV = 0, %GRR of total variation = 100 %): the study cannot judge the gauge against process variation; "
                       # and that the tolerance basis should be used.
                       "use the tolerance basis")
    # Return the result.
    return out


# ------------------------------------------------------------------ 85 average and range method

# Name the version of the table of constants, so a change in values means a new version.
MSA_K_VERSION = "v1"                                 # change a value => new version
# Store the K1 constants by number of trials.
K1 = MappingProxyType({2: 0.8862, 3: 0.5908})
# Store the K2 constants by number of operators.
K2 = MappingProxyType({2: 0.7071, 3: 0.5231})
# Store the K3 constants by number of parts.
K3 = MappingProxyType({2: 0.7071, 3: 0.5231, 4: 0.4467, 5: 0.4030, 6: 0.3742, 7: 0.3534, 8: 0.3375, 9: 0.3249, 10: 0.3146})


# Define the function for the average and range method of a gauge study.
def gauge_r_r_average_and_range_method(data, lsl=None, usl=None, multiplier: float = SPREAD_MULTIPLIER, process_mean: float | None = None) -> dict:
    # Explain in a note how the study is analysed and which sizes are allowed.
    """AIAG hand method on y[part, operator, trial]: R-bar of the cell ranges, X-diff of the operator averages, R_p of the part averages;
    EV = R-bar K1, AV = sqrt(max(0, (X-diff K2)^2 - EV^2 / (n r))), PV = R_p K3, TV and the percentages as in the ANOVA method. K1 / K2 / K3
    come from the study's r (2 or 3), k (2 or 3) and n (2..10); other sizes -> ValueError. A cell range above D4 R-bar marks the study
    provisional. R_p = 0 -> PV = 0 (tolerance basis only)."""
    # Turn the data into a three-dimensional list of numbers.
    y = np.asarray(data, dtype="float64")
    # Check that it is complete and finite.
    if y.ndim != 3 or not np.all(np.isfinite(y)):
        # If not, stop with an error.
        raise BadArgument("data must be a complete parts x operators x trials array")
    # Read the number of parts, operators and trials.
    n, k, r = y.shape
    # Check whether constants exist for these sizes.
    if r not in K1 or k not in K2 or n not in K3:
        # If not, stop with an error listing the sizes.
        raise BadArgument(f"constants exist for 2-3 trials, 2-3 operators and 2-10 parts (study has r = {r}, k = {k}, n = {n})")
    # Calculate the range of each part-operator cell.
    ranges = y.max(axis=2) - y.min(axis=2)
    # Calculate the average range.
    rbar = float(ranges.mean())
    # Calculate the average of each operator.
    om = y.mean(axis=(0, 2))
    # Calculate the difference between the highest and lowest operator.
    xdiff = float(om.max() - om.min())
    # Calculate the range of the part averages.
    rp = float(y.mean(axis=(1, 2)).max() - y.mean(axis=(1, 2)).min())
    # Calculate the repeatability.
    ev = rbar * K1[r]
    # Calculate the reproducibility before it is raised to zero.
    av_raw = (xdiff * K2[k]) ** 2 - ev ** 2 / (n * r)
    # Raise it to zero when negative.
    av2 = max(0.0, av_raw)
    # Calculate the part variation.
    pv = rp * K3[n]
    # Read the D4 factor for this number of trials.
    d4 = sg.d3_and_d4(r)[1]
    # Find the cells whose range is above the allowed limit.
    oc = [{"part_no": int(i + 1), "operator_index": int(j + 1), "range": float(ranges[i, j])} for i in range(n) for j in range(k) if ranges[i, j] > d4 * rbar and rbar > 0]
    # Finish the study from these values.
    out = _finish(ev ** 2, av2, pv ** 2, {}, lsl, usl, multiplier, mean=process_mean if process_mean is not None else float(y.mean()))
    # Take the total variation.
    tv = out["tv"]
    # Add the study sizes, averages and constants,
    out.update(n=n, k=k, r=r, r_bar=rbar, xbar_diff=xdiff, r_p=rp, k1=K1[r], k2=K2[k], k3=K3[n], av_clamped=bool(av_raw < 0), range_out_of_control=oc,
               # whether the reproducibility was raised to zero, the out of control cells and the percentages,
               provisional=bool(oc), pct_ev=100 * ev / tv if tv > 0 else None, pct_av=100 * math.sqrt(av2) / tv if tv > 0 else None,
               # the percentage of part variation, the method name and the constants version,
               pct_pv=100 * pv / tv if tv > 0 else None, method="xbar_r", k_constants_version=MSA_K_VERSION,
               # and whether the process variation can be judged.
               process_variation_judgement="unable" if out["pv_zero"] else "available")
    # Check whether the parts do not vary.
    if out["pv_zero"]:
        # If so, add a note saying to judge the gauge against the tolerance.
        out["note"] = "the part averages do not vary (R_p = 0, PV = 0): judge the gauge against the tolerance, not against process variation"
    # Return the result.
    return out


# ------------------------------------------------------------------ 87 bias

# Define the bias function, which compares the gauge average with a reference value.
def bias(values, reference: float, tolerance: float | None = None, alpha: float = 0.05, reference_uncertainty: float | None = None) -> dict:
    # Explain in a note the formulas and the errors.
    """bias = xbar - reference, t = bias / (s / sqrt(n)), df n - 1, CI bias +- t s / sqrt(n); %bias = 100 |bias| / tolerance. s = 0: t undefined with a
    note. n < 10 sets low_n; n < 2 -> InsufficientData."""
    # Check whether the reference is not a finite number.
    if isinstance(reference, bool) or not isinstance(reference, (int, float)) or not math.isfinite(reference):
        # If so, stop with an error.
        raise BadArgument("the reference value must be a finite number")
    # Check whether the reference uncertainty is not a finite number of at least 0.
    if reference_uncertainty is not None and not (isinstance(reference_uncertainty, (int, float)) and math.isfinite(reference_uncertainty) and reference_uncertainty >= 0):
        # If so, stop with an error.
        raise BadArgument("the reference uncertainty must be a finite number of at least 0")
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Check that it is a finite one-dimensional list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise BadArgument("values must be a finite 1-D sequence")
    # Count the readings.
    n = len(x)
    # Check whether there are fewer than 2.
    if n < 2:
        # If so, stop with an insufficient data error.
        raise InsufficientData(n, 2)
    # Calculate the mean and the standard deviation, which is exactly zero for identical readings.
    mean, s = float(x.mean()), (0.0 if np.ptp(x) == 0 else float(x.std(ddof=1)))        # identical readings: s is exactly 0, not rounding noise
    # Calculate the bias, the mean minus the reference.
    b = mean - reference
    # Decide whether the reference uncertainty is large enough to limit the conclusion.
    limited = bool(reference_uncertainty is not None and reference_uncertainty > 0 and reference_uncertainty >= abs(b) / 3)
    # Start the result with the basic numbers,
    out = {"n": n, "reference": reference, "mean": mean, "bias": b, "s": s, "df": n - 1, "low_n": n < 10,
           # the bias as a percentage of the tolerance and the reference uncertainty,
           "pct_bias_tolerance": None if not tolerance else 100 * abs(b) / tolerance, "reference_uncertainty": reference_uncertainty,
           # and whether the conclusion is limited.
           "conclusion_limited": limited}
    # Prepare a note when the conclusion is limited.
    lim_note = "the reference uncertainty is comparable to the bias: the conclusion is limited" if limited else None
    # Check whether there is no variation.
    if s == 0:
        # If so, return a result without a t value and with the interval equal to the bias,
        return {**out, "t": None, "p_value": None, "ci_lower": b, "ci_upper": b, "significant": b != 0,
                # and a note saying whether bias was found.
                "note": ("no bias detected" if b == 0 else "no repeatability variation observed (check resolution)") + (f"; {lim_note}" if lim_note else "")}
    # Calculate the standard error.
    se = s / math.sqrt(n)
    # Calculate the t value.
    t = b / se
    # Calculate the half width of the confidence interval.
    h = stats.t.ppf(1 - alpha / 2, n - 1) * se
    # Calculate the p-value.
    p = float(2 * stats.t.sf(abs(t), n - 1))
    # Return the result with the t value, p-value, confidence interval and whether the bias is significant.
    return {**out, "t": float(t), "p_value": p, "ci_lower": b - h, "ci_upper": b + h, "significant": bool(p < alpha), "note": lim_note}


# ------------------------------------------------------------------ 88 linearity

# Define the linearity function, which checks whether bias changes across the gauge range.
def linearity(references, readings, process_variation: float, tolerance: float | None = None, alpha: float = 0.05) -> dict:
    # Explain in a note how the line is fitted and judged.
    """Individual biases b = y - x_ref regressed on x_ref (all g m points, error df = g m - 2). linearity = |slope| x process variation (or tolerance);
    %linearity = 100 |slope|; slope / intercept t-tests; confidence band of the fitted line over the range; acceptable when the band contains 0
    everywhere. Fewer than 3 distinct references -> InsufficientData; averages-only input (one reading per reference) is flagged."""
    # Turn the reference values into a list of numbers.
    x = np.asarray(references, dtype="float64")
    # Turn the readings into a list of numbers.
    yv = np.asarray(readings, dtype="float64")
    # Check that both lists are finite, one-dimensional and the same length.
    if x.shape != yv.shape or x.ndim != 1 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(yv)):
        # If not, stop with an error.
        raise BadArgument("references and readings must be finite 1-D arrays of the same length")
    # Find the distinct reference values.
    refs = np.unique(x)
    # Check whether there are fewer than 3.
    if len(refs) < 3:
        # If so, stop with an error because linearity needs at least 3.
        raise InsufficientData(len(refs), 3, "linearity needs at least 3 distinct reference values")
    # Check that the process variation is above 0.
    if not (math.isfinite(process_variation) and process_variation > 0):
        # If not, stop with an error.
        raise BadArgument("process_variation must be above 0")
    # Calculate the bias of each reading.
    b = yv - x
    # Count the readings.
    n = len(x)
    # Calculate the degrees of freedom of the line.
    df = n - 2
    # Calculate the sum of squares of the reference values.
    sxx = float(np.sum((x - x.mean()) ** 2))
    # Calculate the slope of the bias against the reference.
    slope = float(np.sum((x - x.mean()) * (b - b.mean())) / sxx)
    # Calculate the intercept.
    icpt = float(b.mean() - slope * x.mean())
    # Calculate the leftover difference of each reading from the line.
    res = b - (icpt + slope * x)
    # Calculate the error and total sums of squares.
    sse, sst = float(np.sum(res ** 2)), float(np.sum((b - b.mean()) ** 2))
    # Calculate the standard error of the line, if there are enough degrees of freedom.
    se_e = math.sqrt(sse / df) if df > 0 else None
    # Calculate R-squared, if the bias varies.
    r2 = 1 - sse / sst if sst > 0 else None
    # Start the slope and intercept p-values as empty.
    sp = ip = None
    # Check whether the standard error is positive.
    if se_e and se_e > 0:
        # If so, calculate the t value of the slope.
        t_s = slope / (se_e / math.sqrt(sxx))
        # Calculate the t value of the intercept.
        t_i = icpt / (se_e * math.sqrt(1 / n + x.mean() ** 2 / sxx))
        # Calculate both p-values.
        sp, ip = float(2 * stats.t.sf(abs(t_s), df)), float(2 * stats.t.sf(abs(t_i), df))
    # Build 21 evenly spaced points along the range.
    grid = np.linspace(x.min(), x.max(), 21)
    # Calculate the t value for the confidence band.
    tc = stats.t.ppf(1 - alpha / 2, df) if df > 0 else float("nan")
    # Start an empty confidence band.
    band = []
    # Loop over each point of the grid.
    for g in grid:
        # Calculate the fitted bias at that point.
        fit = icpt + slope * g
        # Calculate the half width of the band there.
        h = tc * (se_e or 0.0) * math.sqrt(1 / n + (g - x.mean()) ** 2 / sxx)
        # Add the point with its lower and upper band values.
        band.append({"x": float(g), "lo": float(fit - h), "hi": float(fit + h)})
    # Start an empty list of results for each reference.
    by = []
    # Loop over each reference value.
    for rv in refs:
        # Take the biases measured at that reference.
        m = b[x == rv]
        # Add the reference, the number of readings, the mean bias and the bias as a percentage of the process variation.
        by.append({"reference": float(rv), "n": int(len(m)), "mean_bias": float(m.mean()), "pct_bias": float(100 * abs(m.mean()) / process_variation)})
    # Set the basis as the process variation.
    basis = "process_variation"
    # Calculate the linearity from the slope.
    lin = abs(slope) * process_variation
    # Return the result with the counts, the fitted line, its tests and the linearity,
    return {"g": len(refs), "n_total": n, "slope": slope, "intercept": icpt, "r_squared": r2, "slope_p": sp, "intercept_p": ip, "linearity": lin,
            # the linearity as a percentage, the basis, the results per reference and the band,
            "pct_linearity": 100 * abs(slope), "basis": basis, "by_reference": by, "band": band,
            # whether the band contains zero everywhere, and whether only averages were given,
            "acceptable": bool(all(p["lo"] <= 0 <= p["hi"] for p in band)) if df > 0 else False, "averages_only": bool(n == len(refs)),
            # whether there are few references and whether any has few readings,
            "few_references": bool(len(refs) < 5), "low_n": bool(any(r_["n"] < 10 for r_ in by)),
            # and a note about averages or a poor straight line fit.
            "note": "averages only: the tests have g - 2 degrees of freedom" if n == len(refs) else (
                # Add the note for a poor straight line fit.
                "a straight line does not describe the bias well" if r2 is not None and r2 < 0.5 else None)}


# ------------------------------------------------------------------ 89 Type 1

# Define the Type 1 gauge study, which checks one gauge on one master part.
def type_1_gauge_study(values, reference: float, tolerance: float, k_pct: float = 20.0, l_sigma: float = 6.0, resolution: float | None = None,
                       # These inputs set the alpha and whether other L values are allowed.
                       alpha: float = 0.05, allow_other_l: bool = False) -> dict:
    # Explain in a note the Cg and Cgk formulas and the pass rule.
    """Cg = (K/100 T) / (L s), Cgk = (K/200 T - |xbar - ref|) / ((L/2) s). pass = both >= 1.33 (and resolution <= 5 % of T when given). s = 0 ->
    indices None with a note; n < 25 low_n; tolerance <= 0 -> ValueError; n < 2 -> InsufficientData. bias significance by the t-test."""
    # Check whether the tolerance is not a positive finite number.
    if not (isinstance(tolerance, (int, float)) and math.isfinite(tolerance) and tolerance > 0):
        # If not, stop with an error.
        raise BadArgument("tolerance must be above 0")
    # Check whether K and L are not positive finite numbers.
    if not (math.isfinite(k_pct) and k_pct > 0 and math.isfinite(l_sigma) and l_sigma > 0):
        # If not, stop with an error.
        raise BadArgument("K and L must be positive")
    # Check whether L is not 4 or 6 and other values are not allowed.
    if l_sigma not in (4, 4.0, 6, 6.0) and not allow_other_l:
        # If so, stop with an error.
        raise BadArgument("L is 4 or 6; any other value needs allow_other_l = true")
    # Calculate the bias of the readings first.
    b = bias(values, reference, tolerance, alpha)
    # Take the count, standard deviation and mean.
    n, s, mean = b["n"], b["s"], b["mean"]
    # Start the result with the basic numbers,
    out = {"n": n, "reference": reference, "tolerance": tolerance, "mean": mean, "s": s, "bias": b["bias"], "k_pct": k_pct, "l_sigma": l_sigma,
           # the bias test values, the resolution as a percentage of the tolerance and the low count flag.
           "bias_t": b["t"], "bias_p": b["p_value"], "resolution_pct_tol": None if resolution is None else 100 * resolution / tolerance, "low_n": n < 25}
    # Check whether there is no variation.
    if s == 0:
        # If so, return a result without the indices and with a note.
        return {**out, "cg": None, "cgk": None, "pass_": False, "note": "no variation observed: the resolution is too coarse for this study (s = 0, indices undefined)"}
    # Calculate Cg, the gauge capability.
    cg = (k_pct / 100 * tolerance) / (l_sigma * s)
    # Calculate Cgk, the gauge capability including bias.
    cgk = (k_pct / 200 * tolerance - abs(mean - reference)) / ((l_sigma / 2) * s)
    # Decide whether both reach 1.33 and the resolution is small enough.
    ok = cg >= 1.33 and cgk >= 1.33 and (out["resolution_pct_tol"] is None or out["resolution_pct_tol"] <= 5)
    # Return the indices, whether the gauge passed and no note.
    return {**out, "cg": float(cg), "cgk": float(cgk), "pass_": bool(ok), "note": None}


# ------------------------------------------------------------------ 90 attribute agreement

# Define Cohen's kappa, which measures agreement between two raters.
def cohen_kappa(r1, r2, weights: str | None = None) -> dict:
    # Explain in a note the formula and when it is undefined.
    """kappa = (p_o - p_e) / (1 - p_e), se = sqrt(p_o (1 - p_o) / (N (1 - p_e)^2)), 95 % CI kappa +- 1.96 se. p_e = 1 -> kappa None with a note
    ('study parts lack variety')."""
    # Turn both ratings into lists.
    a, b = np.asarray(r1), np.asarray(r2)
    # Check that they have equal length and are not empty.
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        # If not, stop with an error.
        raise BadArgument("ratings must be equal-length non-empty 1-D arrays")
    # Count the ratings.
    n = len(a)
    # Find all categories used.
    cats = np.union1d(a, b)
    # Check whether the weights option is not valid.
    if weights not in (None, "linear", "quadratic"):
        # If so, stop with an error.
        raise BadArgument("weights is linear or quadratic (ordered categories, on request only)")
    # Check whether weights were asked for.
    if weights is not None:
        # Count the categories.
        k_ = len(cats)
        # Turn the first ratings into category positions.
        ia = np.searchsorted(cats, a)
        # Turn the second ratings into category positions.
        ib = np.searchsorted(cats, b)
        # Calculate the distance between every pair of categories.
        dist = np.abs(np.subtract.outer(np.arange(k_), np.arange(k_))) / max(1, k_ - 1)
        # Choose linear or squared weights.
        wmat = dist if weights == "linear" else dist ** 2
        # Start an empty table of observed agreement.
        obs = np.zeros((k_, k_))
        # Loop over every pair of ratings.
        for i_, j_ in zip(ia, ib):
            # Add one to the matching cell.
            obs[i_, j_] += 1
        # Turn the counts into shares.
        obs /= n
        # Calculate the expected agreement table.
        exp = np.outer(obs.sum(1), obs.sum(0))
        # Calculate the expected weighted disagreement.
        den = float(np.sum(wmat * exp))
        # Check whether it is zero.
        if den == 0:
            # If so, return a result saying the study parts lack variety.
            return {"kappa": None, "p_o": float(np.mean(a == b)), "p_e": 1.0, "se": None, "ci": None, "n": n, "note": "study parts lack variety: kappa is undefined", "weights": weights}
        # Calculate the weighted kappa.
        kw = 1 - float(np.sum(wmat * obs)) / den
        # Return the weighted result.
        return {"kappa": float(kw), "p_o": float(np.mean(a == b)), "p_e": None, "se": None, "ci": None, "n": n, "note": None, "weights": weights}
    # Calculate the observed agreement.
    po = float(np.mean(a == b))
    # Calculate the agreement expected by chance.
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    # Check whether chance agreement is complete.
    if pe >= 1:
        # If so, return a result saying kappa is undefined.
        return {"kappa": None, "p_o": po, "p_e": pe, "se": None, "ci": None, "n": n, "note": "study parts lack variety: kappa is undefined"}
    # Calculate kappa.
    k = (po - pe) / (1 - pe)
    # Calculate its standard error.
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    # Return kappa with its 95 percent confidence interval.
    return {"kappa": float(k), "p_o": po, "p_e": pe, "se": float(se), "ci": [float(k - 1.96 * se), float(k + 1.96 * se)], "n": n, "note": None}


# Define Fleiss' kappa, which measures agreement between several raters.
def fleiss_kappa(table) -> dict:
    # Explain in a note what the table must look like.
    """Fleiss' kappa for subjects x categories counts (every row sums to the same number of raters m >= 2)."""
    # Turn the table into a list of numbers.
    t = np.asarray(table, dtype="float64")
    # Check that it is a table of non-negative whole numbers with at least 2 subjects.
    if t.ndim != 2 or len(t) < 2 or not np.all(np.isfinite(t)) or np.any(t < 0) or np.any(t != np.floor(t)):
        # If not, stop with an error.
        raise BadArgument("table totals must be non-negative whole numbers (subjects x categories counts)")
    # Add up the ratings for each subject.
    m = t.sum(axis=1)
    # Check that every subject has the same number of ratings, at least 2.
    if len(set(m)) != 1 or m[0] < 2:
        # If not, stop with an error.
        raise ValueError("every subject needs the same number (>= 2) of ratings")
    # Read the number of subjects and ratings.
    N, m = len(t), m[0]
    # Calculate the share of ratings in each category.
    pi = t.sum(axis=0) / (N * m)
    # Calculate the agreement of each subject.
    Pi = (np.sum(t ** 2, axis=1) - m) / (m * (m - 1))
    # Calculate the observed and chance agreement.
    po, pe = float(Pi.mean()), float(np.sum(pi ** 2))
    # Check whether chance agreement is complete.
    if pe >= 1:
        # If so, return a result saying the study parts lack variety.
        return {"fleiss_kappa": None, "ci": None, "note": "study parts lack variety"}
    # Calculate kappa.
    k = (po - pe) / (1 - pe)
    # Calculate its standard error.
    se = math.sqrt(2 / (N * m * (m - 1))) * math.sqrt(max(0.0, (pe - (2 * m - 3) * pe ** 2 + 2 * (m - 2) * np.sum(pi ** 3)) / (1 - pe) ** 2)) if m > 2 else math.sqrt(po * (1 - po) / (N * (1 - pe) ** 2))
    # Return kappa with its confidence interval.
    return {"fleiss_kappa": float(k), "ci": [float(k - 1.96 * se), float(k + 1.96 * se)], "note": None}


# Define the attribute agreement study, which checks how well appraisers agree.
def attribute_agreement_kappa(ratings: dict, standard=None, good=1, weights: str | None = None) -> dict:
    # Explain in a note what the inputs are and how the verdict is chosen.
    """ratings: {appraiser: array parts x trials}; standard: known true category per part. Convention: the category `good` (default 1) is
    acceptable product. Per appraiser: vs standard (kappa over all trials pooled, effectiveness = agreement, miss rate = bad called good,
    false-alarm rate = good called bad) and within appraiser (mean pairwise kappa and % agreement over the trials); between appraisers: Fleiss' kappa
    on each appraiser's first trial. Fewer than 30 parts is flagged. Verdict from the smallest kappa: > 0.75 good, < 0.40 poor."""
    # Check whether there are no ratings.
    if not ratings:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 2)
    # Turn each appraiser's ratings into a list.
    arr = {k: np.asarray(v) for k, v in ratings.items()}
    # Collect the shapes of the lists.
    shapes = {v.shape for v in arr.values()}
    # Check that all appraisers have the same two-dimensional shape with at least 2 parts.
    if len(shapes) != 1 or next(iter(shapes))[0] < 2 or any(v.ndim != 2 for v in arr.values()):
        # If not, stop with an error.
        raise ValueError("every appraiser needs the same parts x trials matrix with at least 2 parts")
    # Read the number of parts and trials.
    parts, trials = next(iter(shapes))
    # Collect the categories each appraiser used.
    sets = {k: set(np.unique(v).tolist()) for k, v in arr.items()}
    # Find all categories used by anyone.
    union = set().union(*sets.values())
    # Loop over each appraiser's categories.
    for k, st in sets.items():
        # Check whether they differ from the full set.
        if st != union:
            # If so, stop with an error because all must use the same categories.
            raise BadArgument(f"appraiser {k!r} did not use the categories {sorted(union - st)}: all raters must have the same category set")
    # Turn the standard into a list, if given.
    std = None if standard is None else np.asarray(standard)
    # Start an empty list of results.
    out = []
    # Loop over each appraiser.
    for name, m in arr.items():
        # Start their row with empty comparisons.
        row = {"id": str(name), "vs_standard": None, "within": None}
        # Check whether a standard was given.
        if std is not None:
            # Check that it has one value per part.
            if len(std) != parts:
                # If not, stop with an error.
                raise ValueError("standard needs one value per part")
            # Flatten the ratings and repeat the standard for each trial.
            x, s = m.reshape(-1), np.repeat(std, trials)
            # Calculate kappa against the standard.
            ck = cohen_kappa(x, s, weights)
            # Find the bad parts and the good parts.
            bad, ok = s != good, s == good
            # Store kappa, its interval, the agreement, the miss rate,
            row["vs_standard"] = {"kappa": ck["kappa"], "ci": ck["ci"], "effectiveness": float(np.mean(x == s)),
                                  # Add the miss rate, the share of bad parts called good.
                                  "miss_rate": float(np.mean(x[bad] == good)) if bad.any() else None,
                                  # Add the false alarm rate (good parts called bad) and the note from the kappa result.
                                  "false_alarm_rate": float(np.mean(x[ok] != good)) if ok.any() else None, "note": ck["note"]}
        # Check whether there are at least 2 trials.
        if trials >= 2:
            # Calculate kappa between every pair of trials.
            ks = [cohen_kappa(m[:, i], m[:, j], weights) for i in range(trials) for j in range(i + 1, trials)]
            # Keep the kappas that exist.
            kv = [k["kappa"] for k in ks if k["kappa"] is not None]
            # Store the average kappa and the average agreement.
            row["within"] = {"kappa": float(np.mean(kv)) if kv else None, "pct_agreement": float(100 * np.mean([k["p_o"] for k in ks]))}
        # Add the row to the results.
        out.append(row)
    # Start with no comparison between appraisers.
    between = None
    # Check whether there are at least 2 appraisers.
    if len(arr) >= 2:
        # Find all categories in the first trials.
        cats = np.unique(np.concatenate([v.reshape(-1) for v in arr.values()]))
        # Build a table counting the ratings of each part in each category.
        tbl = np.array([[sum(int(v[p, 0] == c) for v in arr.values()) for c in cats] for p in range(parts)])
        # Use Fleiss' kappa for more than 2 appraisers, otherwise Cohen's kappa,
        between = fleiss_kappa(tbl) if len(arr) > 2 else {**{"fleiss_kappa": None, "ci": None}, **{
            # and rename its fields to match.
            k_: v_ for k_, v_ in (lambda c: {"fleiss_kappa": c["kappa"], "ci": c["ci"], "note": c["note"]})(cohen_kappa(*[v[:, 0] for v in arr.values()])).items()}}
    # Collect all kappas that exist.
    ks_all = [r["vs_standard"]["kappa"] for r in out if r["vs_standard"] and r["vs_standard"]["kappa"] is not None] + \
             [r["within"]["kappa"] for r in out if r["within"] and r["within"]["kappa"] is not None] + \
             ([between["fleiss_kappa"]] if between and between.get("fleiss_kappa") is not None else [])
    # Choose the verdict from the smallest kappa: good, poor or marginal.
    verdict = None if not ks_all else "good" if min(ks_all) > 0.75 else "poor" if min(ks_all) < 0.40 else "marginal"
    # Return the number of parts, the appraisers, the comparison between them, the verdict and flags.
    return {"n_parts": parts, "appraisers": out, "between": between, "verdict": verdict, "few_parts": parts < 30, "weights": weights}


# ------------------------------------------------------------------ 91 uncertainty

# Define how each kind of distribution is converted to a standard uncertainty.
DIVISORS = {"standard": 1.0, "rectangular": math.sqrt(3), "triangular": math.sqrt(6)}


# Define the function that builds a measurement uncertainty budget.
def measurement_uncertainty(sources, tolerance: float | None = None, coverage_factor: float | None = None) -> dict:
    # Explain in a note how each source is used and which errors can be raised.
    """GUM budget. Each source: {source, type 'A'|'B', value, distribution, sensitivity (1), n (type A), k (normal), df (type B, optional),
    correlated (bool), includes_repeatability (bool)}. Type A: u = s / sqrt(n) (df n - 1); Type B needs an explicit distribution: rectangular sqrt(3),
    triangular sqrt(6), normal k (k >= 1 required), standard 1 (a limit without distribution or divisor -> BadArgument). Negative or non-finite values
    -> BadArgument. u_c = sqrt(sum (c u)^2) (uncorrelated); sources flagged `correlated` are listed under `correlated_sources` for manual treatment
    (the budget then understates / overstates u_c). A Type A repeatability source beside a Type B source that includes repeatability is a double
    count (warning). nu_eff by Welch-Satterthwaite when every source has a df, k = 2 unless nu_eff < 30 (then t(0.975, nu_eff)) or the caller gives a
    coverage_factor (>= 1, else BadArgument); U = k u_c; pct_of_tolerance = 100 U / tolerance."""
    # Check whether there are no sources.
    if not sources:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Check whether the coverage factor is not a number of at least 1.
    if coverage_factor is not None and not (isinstance(coverage_factor, (int, float)) and math.isfinite(coverage_factor) and coverage_factor >= 1):
        # If so, stop with an error.
        raise BadArgument("the coverage factor k must be at least 1")
    # Start empty lists for the rows, warnings and correlated sources.
    rows, warnings, correlated = [], [], []
    # Loop over each source.
    for s in sources:
        # Read its type, A or B.
        typ = s.get("type")
        # Start a try block to read the numbers.
        try:
            # Read the value and the sensitivity.
            val, c = float(s["value"]), float(s.get("sensitivity", 1.0))
        # Catch values that are missing or not numbers.
        except (TypeError, ValueError, KeyError):
            # Stop with an error naming the source.
            raise BadArgument(f"source {s.get('source')!r}: value and sensitivity must be numbers") from None
        # Check that the value is finite and at least 0.
        if not (math.isfinite(val) and val >= 0 and math.isfinite(c)):
            # If not, stop with an error.
            raise BadArgument(f"source {s.get('source')!r}: an uncertainty must be a finite number of at least 0")
        # Read the distribution.
        dist = s.get("distribution")
        # Check whether it is a Type A source.
        if typ == "A":
            # Read the number of readings.
            n = s.get("n")
            # Check that there are at least 2.
            if not n or n < 2:
                # If not, stop with an error.
                raise BadArgument("a Type A source needs n >= 2 readings")
            # Calculate the uncertainty, divisor and degrees of freedom.
            u, div, dfi = val / math.sqrt(n), math.sqrt(n), float(n - 1)
        # Otherwise, check whether it is a Type B source.
        elif typ == "B":
            # Check whether no distribution was given.
            if dist is None:
                # If so, stop with an error because a divisor is needed.
                raise BadArgument(f"source {s.get('source')!r}: a Type B limit needs a distribution (standard, rectangular, triangular or normal) and so a divisor")
            # Find the divisor from the distribution.
            div = s.get("k") if dist == "normal" else DIVISORS.get(dist)
            # Check whether the divisor is missing or invalid.
            if not div or div <= 0 or (dist == "normal" and div < 1):
                # If so, stop with an error.
                raise BadArgument(f"source {s.get('source')!r}: a divisor is required (distribution {dist!r}; a normal k is at least 1)")
            # Calculate the uncertainty and the degrees of freedom.
            u, dfi = val / div, s.get("df") if s.get("df") else math.inf
        # Otherwise, the type is not valid.
        else:
            # Stop with an error saying the type must be A or B.
            raise BadArgument("type must be A or B")
        # Check whether the source is correlated.
        if s.get("correlated"):
            # If so, add it to the list of correlated sources.
            correlated.append(s.get("source", "?"))
        # Add a row with the source's details,
        rows.append({"source": s.get("source", "?"), "type": typ, "value": val, "distribution": dist if typ == "B" else "normal (mean of n)", "divisor": float(div),
                     # including the standard uncertainty and helper values,
                     "sensitivity": c, "standard_uncertainty": u, "_cu": c * u, "_df": dfi, "_rep": typ == "A" and "repeatab" in str(s.get("source", "")).lower(),
                     # and whether it includes repeatability.
                     "_incl": bool(s.get("includes_repeatability"))})
    # Check whether repeatability is counted twice.
    if any(r["_rep"] for r in rows) and any(r["_incl"] for r in rows):
        # If so, add a double counting warning.
        warnings.append("DOUBLE_COUNTING: repeatability is in a Type A source and also inside a Type B source (for example a gauge certificate)")
    # Check whether any sources are correlated.
    if correlated:
        # If so, add a warning to treat them by hand.
        warnings.append("CORRELATED_SOURCES: u_c assumes uncorrelated sources; treat " + ", ".join(correlated) + " manually")
    # Add up the squared contributions.
    uc2 = sum(r["_cu"] ** 2 for r in rows)
    # Calculate the combined uncertainty.
    uc = math.sqrt(uc2)
    # Loop over each row.
    for r in rows:
        # Calculate its contribution percentage.
        r["contribution_pct"] = 100 * r["_cu"] ** 2 / uc2 if uc2 > 0 else 0.0
    # Calculate the sum for the Welch-Satterthwaite formula.
    denom = sum(r["_cu"] ** 4 / r["_df"] for r in rows if math.isfinite(r["_df"]))
    # Calculate the effective degrees of freedom.
    nu = None if denom == 0 else uc ** 4 / denom
    # Choose the coverage factor: the given one, 2, or a t value for few degrees of freedom.
    k = float(coverage_factor) if coverage_factor is not None else (2.0 if nu is None or nu >= 30 else float(stats.t.ppf(0.975, nu)))
    # Calculate the expanded uncertainty.
    U = k * uc
    # Loop over each row.
    for r in rows:
        # Remove the helper values.
        r.pop("_cu"), r.pop("_df"), r.pop("_rep"), r.pop("_incl")
    # Return the sources, combined and expanded uncertainty, the degrees of freedom, the coverage factor and the tolerance percentage,
    return {"sources": rows, "u_combined": uc, "nu_eff": nu, "k": k, "u_expanded": U, "pct_of_tolerance": None if not tolerance else 100 * U / tolerance,
            # the warnings and the correlated sources.
            "warnings": warnings, "correlated_sources": correlated}


# ------------------------------------------------------------------ 92 stability

# Define a helper that finds Nelson rule signals on the readings.
def _nelson(values: np.ndarray, cl: float, sigma: float) -> list[list[str]]:
    # Count the readings.
    n = len(values)
    # Start an empty list of signals for each reading.
    out: list[list[str]] = [[] for _ in range(n)]
    # Work out whether each reading is above or below the centre.
    side = np.sign(values - cl)
    # Loop over each reading.
    for i in range(n):
        # Check whether it is beyond the 3 sigma limits.
        if abs(values[i] - cl) > 3 * sigma:
            # If so, add the beyond limits signal.
            out[i].append("N1_beyond_limits")
        # Check whether the last 9 readings are all on one side.
        if i >= 8 and side[i] != 0 and np.all(side[i - 8:i + 1] == side[i]):
            # If so, add the nine on one side signal.
            out[i].append("N2_nine_same_side")
        # Check whether there are at least 6 readings so far.
        if i >= 5:
            # Look at the last 5 differences.
            w = np.diff(values[i - 5:i + 1])
            # Check whether they all go up or all go down.
            if np.all(w > 0) or np.all(w < 0):
                # If so, add the six trending signal.
                out[i].append("N3_six_trending")
    # Return the signals.
    return out


# Define the function that checks the stability of the gauge over time.
def gauge_stability(values, reference: float | None = None, days_per_reading: float | None = None, baseline_n: int = 20) -> dict:
    # Explain in a note what is calculated and which errors can be raised.
    """Individuals chart of the master readings: CL = mean, sigma = MR-bar / d2(2) (1.128379), limits CL +- 3 sigma, MR chart UCL = 3.2665 MR-bar;
    Nelson N1 (beyond limits), N2 (9 on one side) and N3 (6 trending). Fewer than `baseline_n` points -> trial limits. A significant Mann-Kendall
    trend (p < 0.05, needs >= 8 points) is reported as drift; with 20 or more baseline points a drifting baseline sets can_freeze False. Constant
    readings -> ZeroVariance. bias_estimate = CL - reference."""
    # Import the distribution checks, which hold the trend test.
    from app.spc import distribution_checks as dc
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Check that it is a finite one-dimensional list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise BadArgument("values must be a finite 1-D sequence")
    # Check whether there are fewer than 3 readings.
    if len(x) < 3:
        # If so, stop with an insufficient data error.
        raise InsufficientData(len(x), 3)
    # Use the first readings as the baseline for the limits.
    base = x[:baseline_n] if len(x) > baseline_n else x         # limits come from the baseline only; later readings are judged against them
    # Calculate the moving range of all readings.
    mr = np.abs(np.diff(x))
    # Calculate the average moving range of the baseline.
    mrbar = float(np.abs(np.diff(base)).mean())
    # Check whether it is zero.
    if mrbar == 0:
        # If so, stop with an error because no limits can be set.
        raise ZeroVariance("the master readings do not vary: no limits can be set (check resolution)")
    # Calculate the centre line from the baseline.
    cl = float(base.mean())
    # Calculate sigma from the moving range.
    sigma = mrbar / constants.d2(2)
    # Find the Nelson signals.
    sig = _nelson(x, cl, sigma)
    # Run the trend test on the baseline if there are at least 8 readings.
    mk = dc.mann_kendall_trend_test(base, days_per_reading, min_n=min(8, len(base))) if len(base) >= 8 else None
    # Decide whether the trend is significant.
    drifting = bool(mk and mk["p_value"] < 0.05)
    # Check whether any signal was found.
    any_sig = any(sig)
    # Return the points, each with its value, moving range and signals,
    return {"points": [{"index": i, "value": float(v), "mr": None if i == 0 else float(mr[i - 1]), "signals": sig[i]} for i, v in enumerate(x)],
            # and the limits and the moving range limit, marked trial if the baseline is short,
            "limits": {"cl": cl, "ucl": cl + 3 * sigma, "lcl": cl - 3 * sigma, "sigma": sigma, "mr_bar": mrbar, "mr_ucl": 3.2665 * mrbar, "is_trial": len(x) < baseline_n},
            # the reference and the bias estimate,
            "reference": reference, "bias_estimate": None if reference is None else cl - reference,
            # the drift results,
            "drift": {"mann_kendall_p": None if mk is None else mk["p_value"], "sen_slope_per_day": None if mk is None else mk["sen_slope_per_day"],
                      # slope and test numbers,
                      "sen_slope_per_reading": None if mk is None else mk["sen_slope_per_reading"], "s": None if mk is None else mk["s"]},
            # the status: signal, drifting or stable,
            "status": "signal" if any_sig else "drifting" if drifting else "stable",
            # and whether the limits can be frozen.
            "can_freeze": bool(len(x) >= baseline_n and not drifting)}
