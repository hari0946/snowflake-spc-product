# Describe this file: the maths for process capability (how well a process fits its specification limits), with no database use.
"""Process capability and performance maths (float64, no I/O). Within sigma comes from subgroups.sigma_estimates (the single sigma helper);
indices that need a missing specification limit, a zero sigma or a missing target are returned as None, never as inf or a default."""
# Let type hints be stored as plain text so newer type-hint styles work everywhere.
from __future__ import annotations

# Import math for square roots, logarithms and checking numbers.
import math
# Import dataclass so results can be simple read-only value holders.
from dataclasses import dataclass

# Import numpy for fast number-array work.
import numpy as np
# Import scipy's stats tools for distribution maths.
from scipy import stats

# Import the error types this file raises when input is bad or data is missing.
from app.errors import BadArgument, InsufficientData, PreconditionFailed
# Import the subgroups module, which holds the one shared helper that estimates sigma.
from app.spc import subgroups as sg

# Set the usual "sigma shift" of 1.5 used when converting between short-term and long-term sigma levels.
SIGMA_SHIFT_DEFAULT = 1.5


# ------------------------------------------------------------------ 20 / 21 sigma

# Make the next class a frozen value holder, so its values cannot be changed later.
@dataclass(frozen=True)
# Define a class that stores the within (short-term) sigma and how it was worked out.
class WithinSigma:
    # The method used: range-based, standard-deviation-based, pooled, or moving-range based.
    method: str                         # rbar | sbar | pooled | mr
    # The sigma value itself.
    sigma: float
    # The degrees of freedom behind the sigma.
    df: float
    # All the sigma estimates that were calculated.
    estimates: list
    # The ratio of overall sigma to within sigma.
    overall_over_within: float | None
    # Warnings, for example when moving ranges understate the long-term variation.
    warnings: list = None              # MR_UNDERSTATES_LONG_TERM for autocorrelated individuals


# Define a function that works out the within (short-term) sigma from the readings.
def within_sigma(values, groups=None) -> WithinSigma:
    # Explain which method is chosen by the shape of the data.
    """Within (short-term) sigma by the data shape (recorded in `method`): constant n 2..8 -> R_bar/d2(n); constant n >= 9 -> S_bar/c4(n); unequal
    n -> pooled s_p / c4(sum(n_i - 1) + 1); individuals -> MR_bar/d2(2). Sigma 0 is returned as 0 (callers leave every dependent index None);
    no readings raise InsufficientData."""
    # Ask the shared helper for all sigma estimates.
    r = sg.sigma_estimates(values, groups, "all")
    # Collect the distinct subgroup sizes, or an empty set if there are no groups.
    sizes = {len(g) for g in groups} if groups else set()
    # Check whether there are no groups, or every group has just one reading.
    if not groups or sizes == {1}:
        # If so, use the moving-range method.
        m = "mr"
    # Otherwise, check whether the subgroup sizes differ.
    elif len(sizes) > 1:
        # If so, use the pooled method.
        m = "pooled"
    # Otherwise (all subgroups have the same size).
    else:
        # Use the range method for sizes up to 8, otherwise the standard-deviation method.
        m = "rbar" if next(iter(sizes)) <= 8 else "sbar"
    # Pick the estimate that used the chosen method.
    e = next(x for x in r.estimates if x.method == m)
    # Check whether that estimate is not available.
    if e.sigma is None:
        # If so, stop with an error saying the within sigma cannot be worked out, and why.
        raise InsufficientData(len(np.atleast_1d(values)), 2, f"within sigma by {m} is not available ({e.reason_code})")
    # Start an empty list of warnings.
    warns = []
    # Check whether the moving-range method was used.
    if m == "mr":
        # Turn the values into an array of decimal numbers.
        x = np.asarray(values, dtype="float64")
        # Check whether there are at least 30 readings.
        if len(x) >= 30:
            # If so, work out each reading's distance from the mean.
            d = x - x.mean()
            # Work out the sum of the squared distances.
            den = float(np.sum(d * d))
            # Check whether readings strongly depend on the one before; if so, the moving-range sigma is too small.
            if den > 0 and abs(float(np.sum(d[:-1] * d[1:]) / den)) > 0.5:       # strongly autocorrelated: successive differences are small, MR-bar is too small
                # If so, add a warning that the moving range understates long-term variation.
                warns.append("MR_UNDERSTATES_LONG_TERM")
    # Return the within sigma with its method, degrees of freedom, all estimates and the warnings.
    return WithinSigma(m, float(e.sigma), float(e.df), r.estimates, r.overall_over_within, warns)


# Define a function that works out the overall (long-term) sigma.
def overall_sigma(values, unbiased: bool = False) -> tuple[float, float]:
    # Explain the divisor and the unbiased option.
    """(sigma_o, df): s with divisor N - 1 and no c4 (AIAG); unbiased=True gives s / c4(N). N = 1 raises InsufficientData (422)."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Check whether there are fewer than 2 readings.
    if len(x) < 2:
        # If so, stop with an error for too little data.
        raise InsufficientData(len(x), 2)
    # Work out the sample standard deviation.
    s = float(np.std(x, ddof=1))
    # Return the sigma (corrected if asked) and its degrees of freedom.
    return (s / sg.c4_n(len(x)) if unbiased else s), float(len(x) - 1)


# ------------------------------------------------------------------ 22-29 indices

# Define a helper that says whether a sigma is usable (not missing and above zero).
def _s(sigma):
    # Return true only if sigma exists and is above zero.
    return sigma is not None and sigma > 0


# Define a helper that checks a number such as a limit or target.
def _finite_or_none(name: str, v):
    # Explain that None stays None and anything else must be a finite number.
    """A specification limit / mean / target: None stays None, anything that is not a finite number raises BadArgument (400)."""
    # Check whether the value is missing.
    if v is None:
        # If so, return None.
        return None
    # Check whether the value is a boolean, not a number, or not finite.
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
        # If so, stop with an error naming the input.
        raise BadArgument(f"{name} must be a finite number, got {v!r}")
    # Return the value as a decimal number.
    return float(v)


# Define a function that calculates CPU and CPL (distance to each limit in units of three sigma).
def cpu_and_cpl(mean, sigma, lsl=None, usl=None) -> tuple[float | None, float | None]:
    # Explain the formulas and that negative values are valid.
    """(CPU, CPL) = ((USL - mean) / 3 sigma, (mean - LSL) / 3 sigma); a missing limit or sigma = 0 gives None. Negative values are valid."""
    # Check the mean and both limits are numbers (or missing).
    mean, lsl, usl = _finite_or_none("the mean", mean), _finite_or_none("LSL", lsl), _finite_or_none("USL", usl)
    # Check whether sigma is not usable.
    if not _s(sigma):
        # If so, return nothing for both.
        return None, None
    # Return CPU and CPL, each None if its limit is missing.
    return (None if usl is None else (usl - mean) / (3 * sigma)), (None if lsl is None else (mean - lsl) / (3 * sigma))


# Define a function that calculates Cp (the width of the specification divided by six sigma).
def cp(sigma, lsl=None, usl=None) -> float | None:
    # Explain the formula and when the result is None.
    """(USL - LSL) / (6 sigma); None for a one-sided specification or sigma = 0. USL <= LSL raises ValueError."""
    # Check both limits are numbers (or missing).
    lsl, usl = _finite_or_none("LSL", lsl), _finite_or_none("USL", usl)
    # Check whether both limits exist but the upper is not above the lower.
    if lsl is not None and usl is not None and not usl > lsl:
        # If so, stop with an error.
        raise BadArgument("USL must be above LSL")
    # Check whether a limit is missing or sigma is not usable.
    if lsl is None or usl is None or not _s(sigma):
        # If so, return None.
        return None
    # Return the specification width divided by six sigma.
    return (usl - lsl) / (6 * sigma)


# Define a function that calculates Cpk (the capability that accounts for the process being off-centre).
def cpk(mean, sigma, lsl=None, usl=None) -> tuple[float | None, str | None]:
    # Explain that it is the smaller of CPU and CPL, and that at least one limit is needed.
    """(min(CPU, CPL), side 'upper'|'lower'). Both limits missing raises PreconditionFailed SPEC_REQUIRED (409); sigma = 0 gives (None, None)."""
    # Check whether both limits are missing.
    if lsl is None and usl is None:
        # If so, stop with an error saying at least one limit is required.
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    # Work out CPU and CPL.
    u, l = cpu_and_cpl(mean, sigma, lsl, usl)
    # Keep the values that exist, each with the name of its side.
    c = [(v, s) for v, s in ((u, "upper"), (l, "lower")) if v is not None]
    # Check whether none exist.
    if not c:
        # If so, return nothing.
        return None, None
    # Return the smaller value with its side.
    return min(c, key=lambda t: t[0])


# Define a function that calculates the performance indices Pp and Ppk from the overall sigma.
def ppu_ppl_pp_ppk(mean, sigma_o, lsl=None, usl=None) -> dict:
    # Explain that they use the same formulas as the potential indices.
    """Performance indices from the overall sigma (same formulas as the potential ones)."""
    # Work out the two one-sided values.
    ppu, ppl = cpu_and_cpl(mean, sigma_o, lsl, usl)
    # Work out Ppk and its side, or nothing if both limits are missing.
    ppk, side = (None, None) if lsl is None and usl is None else cpk(mean, sigma_o, lsl, usl)
    # Return all the performance indices together.
    return {"ppu": ppu, "ppl": ppl, "pp": cp(sigma_o, lsl, usl), "ppk": ppk, "side": side}


# Define a function that calculates Cpm (the Taguchi index, which also penalises being off target).
def cpm_taguchi(mean, sigma, target, lsl=None, usl=None) -> float | None:
    # Explain the formula and which sigma may be used.
    """(USL - LSL) / (6 tau), tau = sqrt(sigma^2 + (mean - T)^2); sigma is overall s ('overall') or within sigma ('within') as chosen by the
    caller. None for a missing target, one-sided specification or tau = 0."""
    # Check the mean, target, limits and sigma are numbers (or missing).
    mean, target, lsl, usl, sigma = (_finite_or_none(n, v) for n, v in (("the mean", mean), ("TARGET", target), ("LSL", lsl), ("USL", usl), ("sigma", sigma)))
    # Check whether the target or a limit is missing.
    if target is None or lsl is None or usl is None:
        # If so, return None.
        return None
    # Work out tau, the spread around the target.
    tau = math.sqrt(sigma ** 2 + (mean - target) ** 2)
    # Return None if tau is zero, otherwise the specification width divided by six tau.
    return None if tau == 0 else (usl - lsl) / (6 * tau)


# Define a function that calculates Cpmk (Cpm for the nearer limit).
def cpmk(mean, sigma, target, lsl=None, usl=None) -> float | None:
    # Explain the formula and when the result is None.
    """min(USL - mean, mean - LSL) / (3 tau); one-sided uses the single distance; None for a missing target or tau = 0."""
    # Check the mean, target, limits and sigma are numbers (or missing).
    mean, target, lsl, usl, sigma = (_finite_or_none(n, v) for n, v in (("the mean", mean), ("TARGET", target), ("LSL", lsl), ("USL", usl), ("sigma", sigma)))
    # Check whether the target is missing or both limits are missing.
    if target is None or (lsl is None and usl is None):
        # If so, return None.
        return None
    # Work out tau, the spread around the target.
    tau = math.sqrt(sigma ** 2 + (mean - target) ** 2)
    # Check whether tau is zero.
    if tau == 0:
        # If so, return None.
        return None
    # Return the smaller distance to a limit divided by three tau.
    return min([d for d in (None if usl is None else usl - mean, None if lsl is None else mean - lsl) if d is not None]) / (3 * tau)


# Define a function that calculates the capability ratio Cr (six sigma divided by the specification width).
def capability_ratio_cr(sigma, lsl=None, usl=None) -> float | None:
    # Explain that it equals one divided by Cp.
    """6 sigma / (USL - LSL) = 1 / Cp; None for a one-sided specification, and None when sigma is 0 or missing, like Cp (eval CAP-C07)."""
    # Check both limits are numbers (or missing).
    lsl, usl = _finite_or_none("LSL", lsl), _finite_or_none("USL", usl)
    # Check whether a limit is missing.
    if lsl is None or usl is None:
        # If so, return None.
        return None
    # Check whether the upper limit is not above the lower.
    if not usl > lsl:
        # If so, stop with an error.
        raise BadArgument("USL must be above LSL")
    # Check whether sigma is not usable.
    if not _s(sigma):
        # If so, return None.
        return None
    # Return six sigma divided by the specification width.
    return 6 * sigma / (usl - lsl)


# Define a function that calculates the centring index K (how far the mean is from the middle of the specification).
def centring_index_k(mean, lsl=None, usl=None) -> dict | None:
    # Explain the formula and what K above 1 means.
    """K = |mean - m| / d with m the specification midpoint and d the half-tolerance, uncapped (K > 1: mean outside the specification, where
    Cpk = Cp (1 - K) is negative). Returns k, k_signed, capability_lost_pct (100 K) or None for a one-sided specification."""
    # Check the mean and both limits are numbers (or missing).
    mean, lsl, usl = _finite_or_none("the mean", mean), _finite_or_none("LSL", lsl), _finite_or_none("USL", usl)
    # Check whether a limit is missing.
    if lsl is None or usl is None:
        # If so, return None.
        return None
    # Check whether the upper limit is not above the lower.
    if not usl > lsl:
        # If so, stop with an error, which also avoids dividing by zero.
        raise BadArgument("USL must be above LSL: the half-tolerance is 0")                # never a division by zero
    # Work out the midpoint and the half-width of the specification.
    m, d = (usl + lsl) / 2, (usl - lsl) / 2
    # Work out the signed distance of the mean from the midpoint, as a share of the half-width.
    ks = (mean - m) / d
    # Return K, its signed value, the percentage of capability lost and whether the mean is outside the specification.
    return {"k": abs(ks), "k_signed": ks, "capability_lost_pct": 100 * abs(ks), "mean_outside": abs(ks) > 1}


# ------------------------------------------------------------------ 30-32 Z, sigma level, shift

# Define a function that calculates Z values and the benchmark Z for the specification limits.
def z_usl_z_lsl_z_bench(mean, sigma, lsl=None, usl=None) -> dict | None:
    # Explain what Z_USL, Z_LSL, the total fraction outside and Z_bench mean.
    """Z_USL, Z_LSL, p_total = sf(Z_USL) + sf(Z_LSL) (a missing side contributes 0) and Z_bench = isf(p_total) (survival function: exact beyond
    6 sigma). p_total = 0 at machine precision gives z_bench None with z_bench_capped True. sigma = 0 or no limits give None."""
    # Check whether sigma is not usable or both limits are missing.
    if not _s(sigma) or (lsl is None and usl is None):
        # If so, return None.
        return None
    # Work out Z for the upper limit, if it exists.
    zu = None if usl is None else (usl - mean) / sigma
    # Work out Z for the lower limit, if it exists.
    zl = None if lsl is None else (mean - lsl) / sigma
    # Work out the total fraction outside the limits, adding both tails.
    p = (0.0 if zu is None else float(stats.norm.sf(zu))) + (0.0 if zl is None else float(stats.norm.sf(zl)))
    # Work out the benchmark Z from that fraction, if it is between 0 and 1.
    zb = float(stats.norm.isf(p)) if 0 < p < 1 else None
    # Return the Z values, the fraction, the benchmark Z, whether it was capped, and a display text for the capped case.
    return {"z_usl": zu, "z_lsl": zl, "p_total": p, "z_bench": zb, "z_bench_capped": p == 0.0, "z_bench_display": "> 8" if p == 0.0 else None}


# Define a function that works out the sigma level of a process.
def sigma_level(z_bench_lt=None, z_bench_st=None, shift: float = SIGMA_SHIFT_DEFAULT) -> dict:
    # Explain the two routes: long-term Z plus the shift, or short-term Z with no shift.
    """Route (a): long-term Z_bench + shift (basis 'long_term'); route (b): short-term Z_bench with no addition (basis 'short_term'). Both given:
    route (a) is used and z_shift_actual = Z_ST - Z_LT is reported. The shift is a convention, never measured."""
    # Check whether the shift is not a number between 0 and 2.
    if isinstance(shift, bool) or not isinstance(shift, (int, float)) or not (math.isfinite(shift) and 0.0 <= shift <= 2.0):
        # If so, stop with an error.
        raise BadArgument("the sigma shift must be a finite number between 0 and 2")
    # Check whether neither Z value is given.
    if z_bench_lt is None and z_bench_st is None:
        # If so, return a result with no level and a display text saying above 6.
        return {"sigma_level": None, "sigma_level_basis": None, "shift_convention": shift, "z_shift_actual": None, "sigma_level_display": "> 6"}
    # Work out the actual shift if both Z values are given.
    actual = None if z_bench_lt is None or z_bench_st is None else z_bench_st - z_bench_lt
    # Check whether the long-term Z is given.
    if z_bench_lt is not None:
        # If so, return the sigma level as long-term Z plus the shift.
        return {"sigma_level": z_bench_lt + shift, "sigma_level_basis": "long_term", "shift_convention": shift, "z_shift_actual": actual}
    # Otherwise, return the short-term Z as the sigma level.
    return {"sigma_level": z_bench_st, "sigma_level_basis": "short_term", "shift_convention": shift, "z_shift_actual": None}


# Define a function that converts a short-term Z to a long-term Z using a shift.
def z_shift(z_st: float, shift: float = SIGMA_SHIFT_DEFAULT, z_bench_overall: float | None = None) -> dict:
    # Explain the formula and the measured values.
    """Conventional Z_LT = Z_ST - shift (shift in 0..2, else ValueError) with its PPM = 1e6 sf(Z_LT); when the measured overall Z_bench is given
    it is reported as z_lt_measured with the actual shift Z_ST - Z_LT."""
    # Check whether the shift is not a number between 0 and 2.
    if isinstance(shift, bool) or not isinstance(shift, (int, float)) or not (math.isfinite(shift) and 0.0 <= shift <= 2.0):
        # If so, stop with an error.
        raise BadArgument("the sigma shift must be a finite number between 0 and 2")
    # Work out the long-term Z by taking the shift off the short-term Z.
    lt = z_st - shift
    # Start the result with the Z values and the parts per million at that long-term Z.
    out = {"z_st": z_st, "z_lt_conventional": lt, "ppm_lt_conventional": float(1e6 * stats.norm.sf(lt)), "shift_convention": shift,
           # Leave the measured values empty for now.
           "z_shift_actual": None, "z_lt_measured": None, "ppm_lt_measured": None}
    # Check whether a measured overall Z was given.
    if z_bench_overall is not None:
        # If so, add the actual shift and the measured long-term Z with its parts per million.
        out.update(z_shift_actual=z_st - z_bench_overall, z_lt_measured=z_bench_overall, ppm_lt_measured=float(1e6 * stats.norm.sf(z_bench_overall)))
    # Return the result.
    return out


# ------------------------------------------------------------------ 33-35 PPM and yield

# Define a function that counts the parts actually outside the specification.
def observed_parts_per_million(values, lsl=None, usl=None, confidence: float = 0.95, n_excluded_out_of_spec: int = 0, excluded_out_of_spec_ids=None) -> dict:
    # Explain that a reading exactly on a limit counts as good.
    """Counts outside the specification (strict inequalities: a reading on a limit conforms), PPM below / above / total and the exact
    Clopper-Pearson upper bound Beta^-1(confidence; k + 1, n - k) of the proportion (ppm_upper_95). n = 0 -> InsufficientData; no limits -> 409."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Check whether there are no readings.
    if len(x) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether both limits are missing.
    if lsl is None and usl is None:
        # If so, stop with an error saying a limit is required.
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    # Count the readings.
    n = len(x)
    # Count the readings below the lower limit.
    nb = int(np.sum(x < lsl)) if lsl is not None else 0
    # Count the readings above the upper limit.
    na = int(np.sum(x > usl)) if usl is not None else 0
    # Add the two counts.
    k = nb + na
    # Work out the upper confidence bound of the fraction outside (1 if every reading is outside).
    upper = 1.0 if k == n else float(stats.beta.ppf(confidence, k + 1, n - k))
    # Return the counts and the parts per million below, above and in total.
    return {"n": n, "n_below": nb, "n_above": na, "ppm_below": 1e6 * nb / n, "ppm_above": 1e6 * na / n, "ppm_total": 1e6 * k / n,
            # Add the upper bound, the confidence level and the number excluded as out of specification.
            "ppm_upper_95": 1e6 * upper, "confidence": confidence, "n_excluded_out_of_spec": n_excluded_out_of_spec,
            # Add the list of excluded ids and whether no failure was found.
            "excluded_out_of_spec_ids": list(excluded_out_of_spec_ids or []), "zero_found": k == 0}


# Define a function that works out the expected parts per million outside the specification.
def expected_parts_per_million(mean, sigma, lsl=None, usl=None) -> dict:
    # Explain that it uses the normal curve, and what happens when sigma is zero.
    """Normal-model PPM below / above / total with cdf and sf on the correct tail. sigma = 0: 0 PPM if the mean is inside, 1e6 if outside
    (flagged zero_sigma)."""
    # Check the mean, sigma and limits are numbers (or missing).
    mean, sigma, lsl, usl = (_finite_or_none(n, v) for n, v in (("the mean", mean), ("sigma", sigma), ("LSL", lsl), ("USL", usl)))
    # Check whether sigma is not above zero.
    if not sigma > 0:
        # If so, treat everything as outside if the mean is below the lower limit.
        b = 1e6 if lsl is not None and mean < lsl else 0.0
        # Treat everything as outside if the mean is above the upper limit.
        a = 1e6 if usl is not None and mean > usl else 0.0
        # Return those values and flag the zero sigma.
        return {"ppm_below": b, "ppm_above": a, "ppm_total": b + a, "zero_sigma": True}
    # Work out the parts per million below the lower limit.
    b = 0.0 if lsl is None else float(1e6 * stats.norm.cdf((lsl - mean) / sigma))
    # Work out the parts per million above the upper limit.
    a = 0.0 if usl is None else float(1e6 * stats.norm.sf((usl - mean) / sigma))
    # Return the values and mark that sigma was not zero.
    return {"ppm_below": b, "ppm_above": a, "ppm_total": b + a, "zero_sigma": False}


# Define a function that works out the yield, the share of good parts.
def yield_stat(values, mean, sigma_overall, sigma_within, lsl=None, usl=None, confidence: float = 0.95) -> dict:
    # Explain the observed yield and the expected yields.
    """Observed yield % = 100 (1 - k/n) with the exact lower bound 100 Beta^-1(1 - confidence; n - k, k + 1), and the expected yields % = 100 -
    PPM_expected / 1e4 for overall and within sigma. n = 0 -> InsufficientData."""
    # Count the parts outside the limits.
    o = observed_parts_per_million(values, lsl, usl, confidence)
    # Read the number of readings and the number outside.
    n, k = o["n"], o["n_below"] + o["n_above"]
    # Work out the lower confidence bound of the yield (0 if every reading is outside).
    lower = 0.0 if k == n else float(stats.beta.ppf(1 - confidence, n - k, k + 1))
    # Work out the expected parts per million using the overall sigma.
    eo = expected_parts_per_million(mean, sigma_overall, lsl, usl)["ppm_total"]
    # Work out the same using the within sigma, if there is one.
    ew = None if sigma_within is None else expected_parts_per_million(mean, sigma_within, lsl, usl)["ppm_total"]
    # Return the observed yield, its lower bound and the expected overall yield.
    return {"yield_observed_pct": 100 * (1 - k / n), "yield_observed_lower_95": 100 * lower, "yield_expected_overall_pct": 100 - eo / 1e4,
            # Add the expected within yield.
            "yield_expected_within_pct": None if ew is None else 100 - ew / 1e4}


# ------------------------------------------------------------------ 36-37 DPMO, FPY / RTY

# Define a function that works out the short-term sigma level of the capability.
def sigma_level_short_term(cpk_value: float | None) -> float | None:
    # Explain that it is three times Cpk and is shown beside the benchmark sigma level.
    """Short-term sigma level of the capability = 3 x Cpk (within sigma), eval CAP-C01 / C02. It is reported BESIDE sigma_level(), which stays the
    Z-bench figure: for a centred process 3 x Cpk counts only the nearer limit, Z bench counts both tails."""
    # Return None if Cpk is missing, otherwise three times Cpk.
    return None if cpk_value is None else 3.0 * cpk_value


# Define a function that calculates defects per unit, per opportunity and per million opportunities.
def dpu_dpo_dpmo(defects: float, units: float, opportunities: float | None, shift: float = SIGMA_SHIFT_DEFAULT) -> dict:
    # Explain the formulas and the special cases.
    """DPU = D/U, DPO = D/(U O), DPMO = 1e6 DPO, Poisson first-pass yield e^-DPU, Z_LT = isf(DPO) and sigma level Z_LT + shift. O null or 0 gives
    DPO / DPMO / Z None with reason OPPORTUNITIES_REQUIRED; DPO > 1 is flagged OPPORTUNITY_COUNT_TOO_LOW (no Z); D = 0 gives the 95 % upper
    bound 3/(U O) x 1e6 in `dpmo_upper_95`."""
    # Check whether the defects are not a whole non-negative number.
    if isinstance(defects, bool) or not isinstance(defects, (int, float, np.integer, np.floating)) or not math.isfinite(defects) or defects < 0 or defects != int(defects):
        # If so, stop with an error.
        raise BadArgument("defects must be a whole number >= 0")
    # Check whether the units are not a finite number above zero.
    if isinstance(units, bool) or not isinstance(units, (int, float, np.integer, np.floating)) or not math.isfinite(units) or not units > 0:
        # If so, stop with an error.
        raise BadArgument("units must be a finite number > 0")
    # Work out the defects per unit.
    dpu = defects / units
    # Start the result with the counts and empty values.
    out = {"defects": defects, "units": units, "opportunities_per_unit": opportunities, "dpu": dpu, "dpo": None, "dpmo": None, "z_lt": None,
           # Add the expected first-pass yield from the Poisson formula.
           "sigma_level": None, "fpy_poisson": math.exp(-dpu), "reason_code": None, "dpmo_upper_95": None}
    # Check whether the number of opportunities is missing or not above zero.
    if not opportunities or opportunities <= 0:
        # If so, set the reason that opportunities are required.
        out["reason_code"] = "OPPORTUNITIES_REQUIRED"
        # Return the result as it is.
        return out
    # Work out the defects per opportunity.
    dpo = defects / (units * opportunities)
    # Add it and the per-million value to the result.
    out.update(dpo=dpo, dpmo=1e6 * dpo)
    # Check whether the defects per opportunity is above 1.
    if dpo > 1:
        # If so, set the reason that the opportunity count is too low.
        out["reason_code"] = "OPPORTUNITY_COUNT_TOO_LOW"
        # Return the result as it is.
        return out
    # Check whether there are no defects.
    if defects == 0:
        # If so, add the 95 % upper bound on the per-million rate.
        out["dpmo_upper_95"] = 3.0 / (units * opportunities) * 1e6
    # Otherwise, check whether the rate is below 1.
    elif dpo < 1:
        # If so, work out the long-term Z from the rate.
        out["z_lt"] = float(stats.norm.isf(dpo))
        # Add the shift to get the sigma level.
        out["sigma_level"] = out["z_lt"] + shift
    # Otherwise (every opportunity is defective).
    else:                                                    # dpo = 1: no Z exists, and the caller is told why (eval DPM-C07)
        # Set the reason that all opportunities are defective, because no Z exists.
        out["reason_code"] = "ALL_OPPORTUNITIES_DEFECTIVE"
    # Return the result.
    return out


# Define a function that works out first-pass yield and rolled throughput yield.
def first_pass_yield_rolled_throughput_yield(steps) -> dict:
    # Explain the input steps and the formulas.
    """steps: list of (units_in, first_pass_good) or None for a step without data. FPY_j = good / in, RTY = prod FPY_j, normalised yield =
    RTY^(1/m). first_pass_good > units_in raises ValueError; a None step gives rty / normalised None with reason MISSING_STEP; units_in = 0
    counts as missing."""
    # Check whether there are no steps.
    if not steps:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Start an empty list of first-pass yields.
    fpys = []
    # Loop over every step.
    for s in steps:
        # Check whether the step is missing or has no units.
        if s is None or not s[0] > 0:
            # If so, record it as missing.
            fpys.append(None)
            # Move on to the next step.
            continue
        # Read the units in and the units that passed first time.
        u, g = float(s[0]), float(s[1])
        # Check whether more passed than went in, or the count is negative.
        if g > u or g < 0:
            # If so, stop with an error.
            raise ValueError("first_pass_good must be between 0 and units_in")
        # Record this step's first-pass yield.
        fpys.append(g / u)
    # Check whether any step is missing.
    if any(f is None for f in fpys):
        # If so, return no total yield, with the reason MISSING_STEP.
        return {"fpy": fpys, "m": len(steps), "rty": None, "normalised_yield": None, "worst_step": None, "reason_code": "MISSING_STEP"}
    # Check whether any step has a first-pass yield of zero.
    if any(f == 0.0 for f in fpys):
        # If so, the total yield is zero.
        rty, norm_y = 0.0, 0.0
    # Otherwise.
    else:
        # Add up the logs of the yields, which avoids tiny numbers rounding to zero.
        log_rty = float(np.sum(np.log(fpys)))                                  # log-sum: 500 steps at 0.99 or 5,000 at 0.9 do not underflow in the sum
        # Work out the rolled yield and the normalised yield from that sum.
        rty, norm_y = float(math.exp(log_rty)), float(math.exp(log_rty / len(steps)))
    # Return the step yields, the number of steps, the rolled yield and the normalised yield.
    return {"fpy": fpys, "m": len(steps), "rty": rty, "normalised_yield": norm_y,
            # Add the worst step and no reason code.
            "worst_step": int(np.argmin(fpys)), "reason_code": None}


# ------------------------------------------------------------------ 38 percentile method

# List the distributions the fitted percentile method may try.
NN_CANDIDATES = ("norm", "lognorm", "weibull_min", "gamma")
# Set the number of readings needed for the empirical percentile method.
EMPIRICAL_MIN_N = 1000
# Set the two percentile levels (0.135 % and 99.865 %) that mark the spread of a process.
Q_LOW, Q_HIGH = 0.00135, 0.99865


# Define a helper that fits one distribution to the data.
def _fit(name: str, x: np.ndarray):
    # Check whether the normal distribution was asked for.
    if name == "norm":
        # If so, return its mean and standard deviation.
        return (float(x.mean()), float(x.std(ddof=1)))
    # Otherwise fit the named distribution (needs all-positive data) and return its parameters, or None.
    return tuple(float(v) for v in getattr(stats, name).fit(x, floc=0)) if x.min() > 0 else None


# Define a function that works out the performance indices for non-normal data using percentiles.
def percentile_method_non_normal(values, lsl=None, usl=None, method: str = "auto", distribution: str | None = None) -> dict:
    # Explain the formulas and the two ways to get the percentiles.
    """ISO 22514-2 quantile method: Pp = (USL - LSL) / (X_.99865 - X_.00135), PPU = (USL - X_.5) / (X_.99865 - X_.5), PPL = (X_.5 - LSL) /
    (X_.5 - X_.00135), Ppk = min. 'fitted': quantiles from the best of normal / lognormal / Weibull / gamma by AIC (or `distribution`),
    gof_p = Kolmogorov-Smirnov p of the fitted law; 'empirical': type 7 quantiles, only for n >= 1000 (else InsufficientData(n, 1000));
    'auto': empirical when n >= 1000, else fitted. Performance indices only. q_high or q_low equal to the median gives the dependent index None."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Count the readings.
    n = len(x)
    # Check whether the method is not one of the allowed names.
    if method not in ("auto", "fitted", "empirical"):
        # If so, stop with an error.
        raise ValueError("method must be auto, fitted or empirical")
    # Check whether automatic method choice was asked for.
    if method == "auto":
        # If so, use the empirical method for large data, otherwise the fitted method.
        method = "empirical" if n >= EMPIRICAL_MIN_N else "fitted"
    # Start with no distribution, parameters, goodness of fit or expected parts per million.
    dist = params = gof = ex = None
    # Check whether the empirical method is used.
    if method == "empirical":
        # Check whether there are too few readings for it.
        if n < EMPIRICAL_MIN_N:
            # If so, stop with an error saying how many are needed.
            raise InsufficientData(n, EMPIRICAL_MIN_N, f"The empirical quantile method needs at least {EMPIRICAL_MIN_N} readings, found {n}")
        # Work out the three percentiles straight from the data.
        ql, med, qh = (float(np.quantile(x, q, method="linear")) for q in (Q_LOW, 0.5, Q_HIGH))
    # Otherwise (the fitted method).
    else:
        # Check whether there are fewer than 3 readings.
        if n < 3:
            # If so, stop with an error for too little data.
            raise InsufficientData(n, 3)
        # Start with no best fit.
        best = None
        # Loop over the candidate distributions (the one asked for, or all of them).
        for nm in ([distribution] if distribution else list(NN_CANDIDATES)):
            # Fit this distribution.
            p = _fit(nm, x)
            # Check whether it cannot be fitted.
            if p is None:
                # If so, try the next one.
                continue
            # Work out the log-likelihood of the fit.
            ll = float(np.sum(getattr(stats, nm).logpdf(x, *p)))
            # Work out the AIC score (smaller is better).
            aic = 2 * len(p) - 2 * ll
            # Check whether this is the best fit so far.
            if best is None or aic < best[0]:
                # If so, remember it.
                best = (aic, nm, p)
        # Check whether no distribution could be fitted.
        if best is None:
            # If so, stop with an error saying the data must be positive.
            raise InsufficientData(n, n, "no candidate distribution can be fitted (non-positive data)")
        # Take the best fit.
        _, dist, p = best
        # Get the distribution object by name.
        d = getattr(stats, dist)
        # Work out the three percentiles from the fitted distribution.
        ql, med, qh = (float(d.ppf(q, *p)) for q in (Q_LOW, 0.5, Q_HIGH))
        # Save the fitted parameters under their names.
        params = {"loc": p[0], "scale": p[1]} if dist == "norm" else {"shape": p[0], "loc": p[1], "scale": p[2]}
        # Work out how well the fit matches the data (a goodness-of-fit p-value).
        gof = float(stats.kstest(x, d(*p).cdf).pvalue)
        # Work out the expected parts per million outside the limits from the fit.
        ex = 1e6 * ((float(d.cdf(lsl, *p)) if lsl is not None else 0.0) + (float(d.sf(usl, *p)) if usl is not None else 0.0))
    # Note which fitted percentiles lie beyond the observed data (an extrapolation).
    extrapolated = [name for name, v, beyond in (("q_low", ql, ql < float(x.min())), ("q_high", qh, qh > float(x.max()))) if beyond] if method == "fitted" else []
    # Work out Pp from the percentiles, if possible.
    pp = None if lsl is None or usl is None or not qh > ql else (usl - lsl) / (qh - ql)
    # Work out PPU from the percentiles, if possible.
    ppu = None if usl is None or not qh > med else (usl - med) / (qh - med)
    # Work out PPL from the percentiles, if possible.
    ppl = None if lsl is None or not med > ql else (med - lsl) / (med - ql)
    # Collect the one-sided values that exist.
    ks = [v for v in (ppu, ppl) if v is not None]
    # Return the sample size, method, distribution, parameters, percentiles and the Pp and PPU values.
    return {"n": n, "method": method, "distribution": dist, "params": params, "q_low": ql, "median": med, "q_high": qh, "pp": pp, "ppu": ppu,
            # Add PPL, Ppk (the smaller one-sided value), the expected parts per million and the goodness of fit.
            "ppl": ppl, "ppk": min(ks) if ks else None, "expected_ppm": ex, "gof_p": gof,
            # Add the list of extrapolated percentiles.
            "extrapolated_quantiles": extrapolated,            # a fitted tail quantile beyond the observed range: an extrapolation, not data
            # Add warnings for a poor fit and for extrapolated percentiles.
            "warnings": (["POOR_FIT"] if gof is not None and gof < 0.05 else []) + (["QUANTILE_EXTRAPOLATED"] if extrapolated else [])}


# ------------------------------------------------------------------ 39 Box-Cox

# List the "convenient" Box-Cox lambda values that are easy to explain.
BC_CONVENIENT = (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


# Define a function that applies the Box-Cox transformation to data.
def box_cox(x, lam: float) -> np.ndarray:
    # Explain the formula and how it avoids losing precision.
    """(x^lam - 1) / lam through expm1(lam ln x) / lam (ln x for lam = 0): no precision loss for lam near 0 (1e-9) or large |lam| (-5)."""
    # Turn the data into an array of decimal numbers.
    x = np.asarray(x, dtype="float64")
    # Take the natural logarithm of each value.
    lx = np.log(x)
    # Check whether lambda is practically zero.
    if abs(lam) < 1e-12:
        # If so, return the logs.
        return lx
    # Ignore overflow and invalid-number warnings in the next step.
    with np.errstate(over="ignore", invalid="ignore"):
        # Return the transformed values using a precise formula.
        return np.expm1(lam * lx) / lam


# Define a function that undoes the Box-Cox transformation.
def box_cox_inverse(y, lam: float) -> np.ndarray:
    # Explain the formula for lambda zero and for other lambdas.
    """Back-transform of box_cox: exp(y) for lambda = 0, else (lambda y + 1)^(1 / lambda)."""
    # Turn the values into an array of decimal numbers.
    y = np.asarray(y, dtype="float64")
    # Ignore overflow, invalid-number and divide warnings.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        # Check whether lambda is practically zero.
        if abs(lam) < 1e-12:
            # If so, the original values are the exponential of the transformed values.
            out = np.exp(y)
        # Otherwise.
        else:
            # Work out the number that must be raised to a power.
            base = lam * y + 1.0
            # Raise it to the power one divided by lambda where it is positive, otherwise give "not a number".
            out = np.where(base > 0, np.power(np.where(base > 0, base, 1.0), 1.0 / lam), np.nan)        # beyond the valid range: NaN, never an error
    # Return the values, replacing anything infinite with "not a number".
    return np.where(np.isfinite(out), out, np.nan)


# Define a function that undoes Box-Cox and says why any value could not be converted.
def box_cox_inverse_checked(y, lam: float) -> dict:
    # Explain that values outside the valid range come back empty with a reason code.
    """Inverse with a reason: values outside the valid range (lam y + 1 <= 0) come back null with reason_code OUT_OF_VALID_RANGE."""
    # Undo the transformation.
    v = box_cox_inverse(y, lam)
    # Check whether any value could not be converted.
    bad = bool(np.any(np.isnan(v)))
    # Return the values (empty where they could not be converted) and a reason code if some failed.
    return {"values": [None if np.isnan(t) else float(t) for t in np.atleast_1d(v)], "reason_code": "OUT_OF_VALID_RANGE" if bad else None}


# Set the time limit, in seconds, for the search for lambda.
BC_MAX_SECONDS = 20.0        # wall-clock budget of the lambda search
# Set the maximum number of refinement steps.
BC_MAX_ITERATIONS = 500      # iteration cap of the refinement


# Define a helper that finds the best Box-Cox lambda by maximum likelihood.
def _bc_mle(x: np.ndarray, max_seconds: float = BC_MAX_SECONDS) -> float:
    # Import the time module.
    import time
    # Import the scipy tool that finds a minimum.
    from scipy.optimize import minimize_scalar
    # Import the error raised when the search fails.
    from app.errors import OptimiserFailed
    # Work out the time at which the search must stop.
    deadline = time.monotonic() + max_seconds

    # Define a function that returns the log-likelihood for one lambda value.
    def llf(l):
        # Check whether the time limit has passed.
        if time.monotonic() >= deadline:
            # If so, stop with an error saying the search took too long.
            raise OptimiserFailed(f"the Box-Cox search exceeded its {max_seconds:g} s budget", "TIMEOUT")
        # Work out the log-likelihood for this lambda.
        v = float(stats.boxcox_llf(l, x))
        # Check whether it is not a finite number.
        if not np.isfinite(v):
            # If so, stop with an error.
            raise OptimiserFailed("the Box-Cox log-likelihood is not finite", "NON_FINITE")
        # Return the log-likelihood.
        return v
    # Make a grid of 201 lambda values between -5 and 5.
    grid = np.linspace(-5, 5, 201)
    # Pick the grid value with the highest log-likelihood as the starting point.
    start = grid[int(np.argmax([llf(g) for g in grid]))]
    # Refine the answer near that start with a bounded search.
    r = minimize_scalar(lambda l: -llf(l), bounds=(max(-5, start - 0.05), min(5, start + 0.05)), method="bounded",
                        # Give the search its precision and its maximum number of steps.
                        options={"xatol": 1e-10, "maxiter": BC_MAX_ITERATIONS})
    # Return the best lambda found.
    return float(r.x)


# Define a function that finds the Box-Cox transformation for the readings.
def box_cox_transformation(values, shift: float = 0.0, min_n: int = 30) -> dict:
    # Explain how lambda, its 95 % interval and the rounded value are found.
    """Box-Cox fit by maximum profile log-likelihood over [-5, 5]; 95 % interval {lam: llf(lam) >= llf_max - chi2(0.95; 1)/2}; the rounded
    convenient value (-1, -.5, 0, .5, 1, 2) closest to lambda-hat that lies in the interval is `lambda_rounded`. x + shift must be > 0 (else
    422 NON_POSITIVE_DATA with the number of offending readings); n < min_n -> InsufficientData. An interval containing 1 sets
    transform_needed False. lambda-hat on the search boundary sets adequate False."""
    # Turn the readings into an array and add the shift.
    x = np.asarray(values, dtype="float64") + shift
    # Check whether there are too few readings.
    if len(x) < min_n:
        # If so, stop with an error for too little data.
        raise InsufficientData(len(x), min_n)
    # Count the readings that are not positive.
    bad = int(np.sum(~(x > 0)))
    # Check whether there are any.
    if bad:
        # Import the error for non-positive data.
        from app.errors import NonPositiveData
        # Stop with an error saying how many readings are not positive.
        raise NonPositiveData(f"{bad} readings are not positive; configure a shift (it is stored with the model)", n_offending=bad, shift=shift)
    # Find the best lambda.
    lam = _bc_mle(x)
    # Work out the log-likelihood at that lambda.
    ll = float(stats.boxcox_llf(lam, x))
    # Work out the cut-off that defines the 95 % interval.
    cut = ll - stats.chi2.ppf(0.95, 1) / 2
    # Make a fine grid of lambda values between -10 and 10.
    grid = np.linspace(-10, 10, 8001)
    # Keep the grid values whose log-likelihood is above the cut-off.
    inside = grid[[stats.boxcox_llf(g, x) >= cut for g in grid]]
    # Take the lowest and highest of them as the interval, or use lambda itself if none.
    lo, hi = (float(inside.min()), float(inside.max())) if len(inside) else (lam, lam)
    # Find the convenient lambda values that lie inside the interval.
    cand = [c for c in BC_CONVENIENT if lo <= c <= hi]
    # Transform the data with the best lambda.
    y = box_cox(x, lam)
    # Start an empty list of warnings.
    warn = []
    # Check whether lambda is at the edge of the search range.
    if abs(lam) >= 4.999:
        # If so, warn that the transformation is not adequate.
        warn.append("TRANSFORMATION_NOT_ADEQUATE")
    # Check whether the transformed values are almost constant (precision loss).
    if np.std(y) / max(abs(np.mean(y)), 1e-300) < 1e-6:
        # If so, add a precision-loss warning.
        warn.append("PRECISION_LOSS")
    # Return lambda, the log-likelihoods and the interval.
    return {"lambda_hat": lam, "llf": ll, "llf_at_zero": float(stats.boxcox_llf(0.0, x)), "ci_lower": lo, "ci_upper": hi,
            # Add the rounded lambda (the convenient value nearest to it) and whether a transformation is needed.
            "lambda_rounded": min(cand, key=lambda c: abs(c - lam)) if cand else None, "transform_needed": not (lo <= 1.0 <= hi),
            # Add the shift, the number of readings, whether the transformation is adequate and the warnings.
            "shift": shift, "n": len(x), "adequate": abs(lam) < 4.999, "warnings": warn}


# ------------------------------------------------------------------ 40 Johnson

# Define a function that applies a Johnson transformation to data.
def johnson_transform(x, family: str, gamma: float, eta: float, eps: float, lam: float):
    # Explain the formulas for the three families.
    """z = gamma + eta f((x - eps) / lam): SU asinh; SL (lam unused) ln(x - eps); SB ln((x - eps) / (lam + eps - x)). Values outside the support
    (x <= eps for SL, outside (eps, eps + lam) for SB) give NaN."""
    # Turn the data into an array of decimal numbers.
    x = np.asarray(x, dtype="float64")
    # Check whether the family is not one of the three allowed.
    if family not in ("SU", "SL", "SB"):
        # If so, stop with an error.
        raise BadArgument(f"family must be SU, SL or SB, got {family!r}")
    # Check whether the model parameters are not valid.
    if not (np.isfinite(eta) and eta > 0) or (family != "SL" and not (np.isfinite(lam) and lam > 0)):
        # If so, stop with an error explaining what must be above zero.
        raise BadArgument(f"an invalid Johnson model is rejected: eta must be > 0 and lambda > 0 (eta {eta!r}, lambda {lam!r})")
    # Ignore number warnings in the next steps.
    with np.errstate(all="ignore"):
        # Check whether this is the SU family.
        if family == "SU":
            # If so, return the transformed values using the inverse hyperbolic sine.
            return gamma + eta * np.arcsinh((x - eps) / lam)
        # Check whether this is the SL family.
        if family == "SL":
            # If so, return the transformed values using a logarithm, or "not a number" outside the range.
            return np.where(x > eps, gamma + eta * np.log(x - eps), np.nan)
        # Check whether this is the SB family.
        if family == "SB":
            # If so, mark the values inside the allowed range.
            ok = (x > eps) & (x < eps + lam)
            # Return the transformed values using a logarithm, or "not a number" outside the range.
            return np.where(ok, gamma + eta * np.log((x - eps) / (lam + eps - x)), np.nan)
    # Stop with an error if no family matched.
    raise ValueError("family must be SU, SL or SB")


# Define a function that converts transformed values back to the original scale.
def johnson_inverse(z, family: str, gamma: float, eta: float, eps: float, lam: float):
    # Explain the formulas for the three families.
    """x from z = gamma + eta f((x - eps) / lam): SU eps + lam sinh(u); SL eps + exp(u); SB eps + lam / (1 + exp(-u)), u = (z - gamma) / eta."""
    # Work out the standardised value from the transformed value.
    u = (np.asarray(z, dtype="float64") - gamma) / eta
    # Check whether this is the SU family.
    if family == "SU":
        # If so, return the original values using the hyperbolic sine.
        return eps + lam * np.sinh(u)
    # Check whether this is the SL family.
    if family == "SL":
        # If so, return the original values using the exponential.
        return eps + np.exp(u)
    # Check whether this is the SB family.
    if family == "SB":
        # If so, return the original values using the logistic formula.
        return eps + lam / (1.0 + np.exp(-u))
    # Stop with an error if no family matched.
    raise ValueError("family must be SU, SL or SB")


# Define a function that works out the p-value of the Anderson-Darling normality test.
def anderson_darling_p(z) -> float:
    # Explain that it uses an approximation.
    """p-value of the Anderson-Darling normality test (estimated mean and sd), D'Agostino & Stephens approximation."""
    # Sort the values.
    z = np.sort(np.asarray(z, dtype="float64"))
    # Count the values.
    n = len(z)
    # Standardise the values using their mean and standard deviation.
    s = (z - z.mean()) / z.std(ddof=1)
    # Work out the normal cumulative chances, kept slightly away from 0 and 1.
    cdf = np.clip(stats.norm.cdf(s), 1e-300, 1 - 1e-16)
    # Make the numbers 1 to n.
    i = np.arange(1, n + 1)
    # Work out the Anderson-Darling statistic.
    a2 = -n - np.sum((2 * i - 1) / n * (np.log(cdf) + np.log1p(-cdf[::-1])))
    # Adjust the statistic for the sample size.
    a = a2 * (1 + 0.75 / n + 2.25 / n ** 2)
    # Check whether the statistic is at least 0.6.
    if a >= 0.6:
        # If so, cap it at the point where the formula turns around, to avoid overflow.
        b = min(a, 5.709 / (2 * 0.0186))                    # past this turning point (about 153) the fit rises again and overflows; p is about 0 there
        # Work out the p-value with the formula for large statistics.
        p = math.exp(1.2937 - 5.709 * b + 0.0186 * b ** 2)
    # Otherwise, check whether it is above 0.34.
    elif a > 0.34:
        # If so, work out the p-value with the formula for medium statistics.
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    # Otherwise, check whether it is above 0.2.
    elif a > 0.2:
        # If so, work out the p-value with the formula for smaller statistics.
        p = 1 - math.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    # Otherwise.
    else:
        # Work out the p-value with the formula for the smallest statistics.
        p = 1 - math.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    # Return the p-value, kept between 0 and 1.
    return float(min(1.0, max(0.0, p)))


# Define a helper that estimates the Johnson family and parameters from four quantiles.
def _jfit(x: np.ndarray, z: float):
    # Explain the method and what is returned.
    """Slifker-Shapiro quantile estimates at +-z and +-3z (Chou-Polansky-Mason). Returns (family, gamma, eta, eps, lam) or None."""
    # Work out the normal percentile points for the chosen z.
    q = stats.norm.cdf([-3 * z, -z, z, 3 * z, 0.0])
    # Read the matching quantiles of the data.
    x3m, xm, xp, x3p, x0 = (float(np.quantile(x, v)) for v in q)
    # Work out the three distances between the quantiles.
    m, n, p = x3p - xp, xm - x3m, xp - xm
    # Check whether any distance is not above zero.
    if min(m, n, p) <= 0:
        # If so, return nothing.
        return None
    # Work out the quantile ratio that decides the family.
    qr = m * n / p ** 2
    # Check whether the ratio is about 1, which means the shifted lognormal (SL) family.
    if abs(qr - 1) < 1e-3:                                   # SL: shifted lognormal
        # Work out the denominator for the shift.
        den = xp + xm - 2 * x0
        # Check whether it is zero.
        if den == 0:
            # If so, return nothing.
            return None
        # Work out the shift.
        eps = (xp * xm - x0 ** 2) / den
        # Check whether the data cannot be shifted that way.
        if not (xm - eps > 0 and xp - eps > 0 and x0 - eps > 0) or xp == xm:
            # If so, return nothing.
            return None
        # Work out the scale parameter.
        eta = 2 * z / math.log((xp - eps) / (xm - eps))
        # Return the SL parameters if the scale is positive, otherwise nothing.
        return ("SL", -eta * math.log(x0 - eps), eta, eps, 1.0) if eta > 0 else None
    # Check whether the ratio is above 1, which means the SU family.
    if qr > 1:                                                # SU (a, b = m/p, n/p)
        # Work out the two ratios a and b.
        a, b = m / p, n / p
        # Check whether they cannot give a valid SU fit.
        if a + b <= 2 or 0.5 * (a + b) < 1:
            # If so, return nothing.
            return None
        # Work out the scale parameter.
        eta = 2 * z / math.acosh(0.5 * (a + b))
        # Work out the shape parameter.
        gam = eta * math.asinh((b - a) / (2 * math.sqrt(qr - 1)))
        # Work out the lambda parameter.
        lam = 2 * p * math.sqrt(qr - 1) / ((a + b - 2) * math.sqrt(a + b + 2))
        # Work out the shift parameter.
        eps = 0.5 * (xp + xm) + p * (b - a) / (2 * (a + b - 2))
        # Return the SU parameters if valid, otherwise nothing.
        return ("SU", gam, eta, eps, lam) if lam > 0 and eta > 0 else None
    # Otherwise (the SB family), work out the two distance ratios.
    pm, pn = p / m, p / n
    # Work out a constant that must be at least 1.
    c = 0.5 * math.sqrt((1 + pm) * (1 + pn))
    # Check whether it is below 1.
    if c < 1:
        # If so, return nothing.
        return None
    # Work out the check value d for the SB family.
    d = p ** 2 / (m * n) - 1                                  # SB
    # Work out an inner value used in the formulas.
    inner = (1 + pm) * (1 + pn) - 2
    # Check whether the values cannot give a valid SB fit.
    if d <= 0 or inner ** 2 - 4 < 0 or (1 + pm) * (1 + pn) - 4 < 0:
        # If so, return nothing.
        return None
    # Work out the scale parameter.
    eta = z / math.acosh(c)
    # Work out the lambda parameter.
    lam = p * math.sqrt(inner ** 2 - 4) / d
    # Work out the shape parameter.
    gam = eta * math.asinh((pn - pm) * math.sqrt((1 + pm) * (1 + pn) - 4) / (2 * d))
    # Work out the shift parameter.
    eps = 0.5 * (xp + xm) - 0.5 * lam + p * (pn - pm) / (2 * d)
    # Return the SB parameters if valid, otherwise nothing.
    return ("SB", gam, eta, eps, lam) if lam > 0 and eta > 0 else None


# Define a helper that fits a shifted lognormal by maximum likelihood.
def _sl_mle(x: np.ndarray):
    # Explain the formula and when nothing is returned.
    """Shifted lognormal by maximum likelihood: z = gamma + eta ln(x - eps), eta = 1 / sigma, gamma = -eta ln(scale). None when no shift below the data exists."""
    # Try the fit.
    try:
        # Fit a lognormal distribution to the data.
        s, loc, scale = stats.lognorm.fit(x)
    # If the fit fails for any reason, handle it.
    except Exception:
        # Return nothing.
        return None
    # Check whether the fit is not valid or does not lie below the data.
    if not (np.isfinite([s, loc, scale]).all() and s > 0 and scale > 0 and loc < float(x.min())):
        # If so, return nothing.
        return None
    # Work out the scale parameter.
    eta = 1.0 / s
    # Return the SL parameters.
    return ("SL", -eta * math.log(scale), eta, float(loc), 1.0)


# Define the function that fits the Johnson transformation to the readings.
def johnson_transformation(values, lsl=None, usl=None, target=None, min_n: int = 50) -> dict:
    # Explain the method, the 0.10 acceptance level and the extra values transformed.
    """Fit the Johnson system: for z in 0.25 .. 1.25 estimate (family, gamma, eta, eps, lambda) from four symmetric quantiles (QR = m n / p^2: SB
    if < 1, SL if = 1, SU if > 1), keep the fit whose transformed data has the largest Anderson-Darling p, accept only if p > 0.10 (else 409
    NO_ADEQUATE_TRANSFORM). n < min_n -> InsufficientData. LSL / USL / TARGET are transformed with the same function (None when not
    transformable). Fewer than 10 distinct values adds warning FEW_DISTINCT_VALUES."""
    # Turn the readings into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Check whether there are too few readings.
    if len(x) < min_n:
        # If so, stop with an error for too little data.
        raise InsufficientData(len(x), min_n)
    # Start with no best fit.
    best = None
    # Try the simplest family, shifted lognormal, first.
    sl = _sl_mle(x)                     # SL is the simplest family (3 parameters): taken whenever it gives an adequate normal fit
    # Check whether it could be fitted.
    if sl is not None:
        # If so, transform the data with it.
        t = johnson_transform(x, *sl)
        # Check whether the transformed data are finite and not constant.
        if np.all(np.isfinite(t)) and t.std() > 0:
            # If so, work out how normal they look.
            p_sl = anderson_darling_p(t)
            # Check whether they look normal enough.
            if p_sl > 0.10:
                # If so, keep this fit as the best one.
                best = (p_sl, 0.0, sl)
    # Loop over the five z values for the quantile method.
    for z in (0.25, 0.5, 0.75, 1.0, 1.25):
        # Check whether a shifted lognormal has already been accepted.
        if best is not None and best[1] == 0.0:
            # If so, stop looking.
            break
        # Estimate a fit for this z.
        f = _jfit(x, z)
        # Check whether none could be made.
        if f is None:
            # If so, try the next z.
            continue
        # Transform the data with this fit.
        t = johnson_transform(x, *f)
        # Check whether the transformed data are not finite or constant.
        if not np.all(np.isfinite(t)) or t.std() == 0:
            # If so, try the next z.
            continue
        # Work out how normal the transformed data look.
        p = anderson_darling_p(t)
        # Check whether this is the best fit so far.
        if best is None or p > best[0]:
            # If so, keep it.
            best = (p, z, f)
    # Check whether there is no fit or the best one is not good enough.
    if best is None or best[0] <= 0.10:
        # If so, stop with an error saying no Johnson family fits well enough.
        raise PreconditionFailed("NO_ADEQUATE_TRANSFORM", "No Johnson family gives an adequate normal fit (p > 0.10); use a fitted distribution",
                                 # Pass the best p-value with that error.
                                 best_p=None if best is None else best[0])
    # Unpack the best fit into its parts.
    p, z, (fam, g, e, eps, lam) = best

    # Define a small helper that transforms one number.
    def tr(v):
        # Check whether the number is missing.
        if v is None:
            # If so, return nothing.
            return None
        # Transform the number with the chosen fit.
        r = float(johnson_transform([v], fam, g, e, eps, lam)[0])
        # Return it if finite, otherwise nothing.
        return r if math.isfinite(r) else None
    # Transform the lower limit, upper limit and target.
    lt, ut, tt = tr(lsl), tr(usl), tr(target)
    # Return the family, its parameters, the z used, the p-value and the number of readings.
    return {"family": fam, "gamma": g, "eta": e, "epsilon": eps, "lambda": lam, "z_grid": z, "ad_p": p, "n": len(x), "lsl_t": lt, "usl_t": ut,
            # Add the transformed target and whether the limits could be transformed.
            "target_t": tt, "transformable": not ((lsl is not None and lt is None) or (usl is not None and ut is None)),
            # Add a warning if there are fewer than 10 distinct values.
            "warnings": ["FEW_DISTINCT_VALUES"] if len(np.unique(x)) < 10 else []}


# ------------------------------------------------------------------ 41 count data

# Define a function that works out capability for count data (binomial or Poisson).
def capability_for_count_data(model: str, counts, sizes, confidence: float = 0.95, shift: float = SIGMA_SHIFT_DEFAULT) -> dict:
    # Explain the binomial and Poisson formulas.
    """Binomial: p_bar = sum d / sum n, % defective, PPM, Z = isf(p_bar) (None for p_bar = 0), Clopper-Pearson interval, conventional sigma level
    Z + shift. Poisson: DPU = sum c / sum units, interval chi2(a/2; 2C)/(2U) .. chi2(1 - a/2; 2C + 2)/(2U), yield e^-DPU. Counts must be
    non-negative integers (binomial: d <= n), sizes > 0."""
    # Turn the counts into an array of decimal numbers.
    c = np.asarray(counts, dtype="float64")
    # Turn the sizes into an array of decimal numbers.
    s = np.asarray(sizes, dtype="float64")
    # Check whether there are no counts or the lists differ in length.
    if len(c) == 0 or len(c) != len(s):
        # If so, stop with an error for too little data.
        raise InsufficientData(len(c), 1)
    # Check whether any count is negative or not whole, or any size is not above zero.
    if np.any(c < 0) or np.any(c != np.floor(c)) or np.any(~(s > 0)):
        # If so, stop with an error.
        raise ValueError("counts must be non-negative integers and sizes above 0")
    # Work out the significance level from the confidence.
    a = 1 - confidence
    # Add up the counts and the sizes.
    D, N = float(c.sum()), float(s.sum())
    # Start the result with the model and the totals.
    base = {"model": model, "n_samples": len(c), "total_inspected": N, "total_count": D}
    # Check whether the model is binomial.
    if model == "binomial":
        # Check whether any count is above its size.
        if np.any(c > s):
            # If so, stop with an error.
            raise ValueError("defectives cannot exceed the sample size")
        # Work out the proportion defective.
        p = D / N
        # Work out the lower end of the confidence interval.
        lo = 0.0 if D == 0 else float(stats.beta.ppf(a / 2, D, N - D + 1))
        # Work out the upper end of the confidence interval.
        hi = 1.0 if D == N else float(stats.beta.ppf(1 - a / 2, D + 1, N - D))
        # Work out the Z value for that proportion, if it is between 0 and 1.
        z = float(stats.norm.isf(p)) if 0 < p < 1 else None
        # Return the proportion, the percentage and parts per million defective, the interval and Z.
        return {**base, "p_bar": p, "dpu": None, "pct_defective": 100 * p, "ppm": 1e6 * p, "ci_lower": lo, "ci_upper": hi, "z": z,
                # Add the conventional sigma level.
                "sigma_level_conventional": None if z is None else z + shift, "yield_poisson": None,
                # Add the flags for zero defects and a non-positive Z.
                "zero_found": D == 0, "upper_bound_only": D == 0, "z_non_positive": z is not None and z <= 0}
    # Check whether the model is Poisson.
    if model == "poisson":
        # Work out the defects per unit.
        u = D / N
        # Work out the lower end of the interval.
        lo = 0.0 if D == 0 else float(stats.chi2.ppf(a / 2, 2 * D) / (2 * N))
        # Work out the upper end of the interval.
        hi = float(stats.chi2.ppf(1 - a / 2, 2 * D + 2) / (2 * N))
        # Return the defects per unit and the interval.
        return {**base, "p_bar": None, "dpu": u, "pct_defective": None, "ppm": None, "ci_lower": lo, "ci_upper": hi, "z": None,
                # Add the expected yield.
                "sigma_level_conventional": None, "yield_poisson": math.exp(-u)}
    # Stop with an error if the model is neither.
    raise ValueError("model must be binomial or poisson")


# ------------------------------------------------------------------ 42 confidence intervals

# Define a function that works out confidence intervals for capability indices.
def capability_confidence_intervals(value: float, kind: str, n: int, nu: float, confidence: float = 0.95, interval: str = "two_sided") -> dict:
    # Explain the formulas for Cp and Cpk.
    """kind 'cp' (also Pp): value * sqrt(chi2(a/2; nu) / nu) .. value * sqrt(chi2(1 - a/2; nu) / nu); kind 'cpk' (also Ppk): Bissell value +-
    z sqrt(1 / (9 n) + value^2 / (2 nu)). interval 'lower' returns the one-sided lower bound only (a, z_{1-a} instead of a/2). n = number of
    readings, nu the degrees of freedom of the sigma used (non-integer allowed). low_n flags n < 30."""
    # Check whether the kind or the interval type is not allowed.
    if kind not in ("cp", "cpk") or interval not in ("two_sided", "lower"):
        # If so, stop with an error.
        raise BadArgument("kind is cp or cpk; interval is two_sided or lower")
    # Check whether the confidence is not strictly between 0 and 1.
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        # If so, stop with an error.
        raise BadArgument(f"confidence must be strictly between 0 and 1, got {confidence!r}")
    # Check whether the number of readings is invalid.
    if not (isinstance(n, (int, float, np.integer)) and n >= 1):
        # If so, stop with an error.
        raise BadArgument("n must be >= 1")
    # Check whether the degrees of freedom are invalid.
    if not (isinstance(nu, (int, float, np.integer, np.floating)) and nu > 0):
        # If so, stop with an error.
        raise InsufficientData(int(n), int(n), "the degrees of freedom nu must be above 0")
    # Work out the significance level.
    a = 1 - confidence
    # Work out the tail share: all of it for a lower bound, half for a two-sided interval.
    tail = a if interval == "lower" else a / 2
    # Check whether the index is Cp or Pp.
    if kind == "cp":
        # If so, work out the lower end with the chi-square formula.
        lo = value * math.sqrt(stats.chi2.ppf(tail, nu) / nu)
        # Work out the upper end, unless only a lower bound was asked for.
        hi = None if interval == "lower" else value * math.sqrt(stats.chi2.ppf(1 - tail, nu) / nu)
    # Otherwise (Cpk or Ppk).
    else:
        # Work out the half-width with the normal-curve formula.
        half = stats.norm.ppf(1 - tail) * math.sqrt(1 / (9 * n) + value ** 2 / (2 * nu))
        # Work out both ends from it.
        lo, hi = value - half, None if interval == "lower" else value + half
    # Check whether any end is not a finite number.
    if not (math.isfinite(lo) and (hi is None or math.isfinite(hi))):
        # If so, return no interval, with the reason QUANTILE_UNDEFINED.
        return {"lower": None, "upper": None, "confidence": confidence, "interval_type": interval, "low_n": n < 30, "reason_code": "QUANTILE_UNDEFINED"}
    # Return the interval ends, the confidence and the interval type.
    return {"lower": float(lo), "upper": None if hi is None else float(hi), "confidence": confidence, "interval_type": interval,
            # Add whether there are few readings and no reason code.
            "low_n": n < 30, "reason_code": None}


# ------------------------------------------------------------------ 43 Taguchi

# Define a function that works out the Taguchi loss (the cost of being off target).
def taguchi_loss_function(target: float, limit_low: float | None = None, limit_high: float | None = None, cost_low: float | None = None,
                          # Finish the list of inputs with the high cost, the values and a single value.
                          cost_high: float | None = None, values=None, y: float | None = None) -> dict:
    # Explain the formula and the errors.
    """k = A / Delta^2 per side (Delta = |limit - target|; Delta = 0 raises ValueError; a missing cost with a limit raises PreconditionFailed
    COST_REQUIRED). Single unit L(y) = k_side (y - T)^2 (k_low below the target, k_high above; a one-sided specification uses its k on both sides).
    `values` give the average loss per unit (mean of the unit losses), total loss, loss_from_offset = k_side(mean) (mean - T)^2 and
    loss_from_variance = average - offset."""
    # Define a small helper that works out the loss constant k for one side.
    def kof(limit, cost):
        # Check whether this side has no limit.
        if limit is None:
            # If so, return nothing.
            return None
        # Work out the distance from the target to the limit.
        d = abs(limit - target)
        # Check whether the distance is zero.
        if d == 0:
            # If so, stop with an error.
            raise BadArgument("a limit equal to the target gives a zero-width tolerance")
        # Check whether the cost at this limit is missing.
        if cost is None:
            # If so, stop with an error saying the cost is required.
            raise PreconditionFailed("COST_REQUIRED", "The cost at the specification limit is required")
        # Check whether the cost is not a finite number of at least zero.
        if isinstance(cost, bool) or not isinstance(cost, (int, float, np.integer, np.floating)) or not math.isfinite(cost) or cost < 0:
            # If so, stop with an error.
            raise BadArgument(f"the cost at a limit must be a finite number >= 0, got {cost!r}")
        # Return the cost divided by the squared distance.
        return cost / d ** 2
    # Check whether there is no target.
    if target is None:
        # If so, stop with an error saying the target is required.
        raise PreconditionFailed("TARGET_REQUIRED", "The Taguchi loss function needs the TARGET")
    # Work out k for the low side and the high side.
    kl, kh = kof(limit_low, cost_low), kof(limit_high, cost_high)
    # Check whether both are missing.
    if kl is None and kh is None:
        # If so, stop with an error saying a limit is required.
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    # For a one-sided specification, use the single k on both sides.
    kl_eff, kh_eff = (kl if kl is not None else kh), (kh if kh is not None else kl)
    # Start the result with both k values and a label saying this is a model, not a booked cost.
    out = {"k_low": kl, "k_high": kh, "label": "model, not booked cost"}
    # Check whether a single value was given.
    if y is not None:
        # If so, work out its loss with the k of its side.
        out["loss"] = (kl_eff if y < target else kh_eff) * (y - target) ** 2
    # Check whether a list of values was given.
    if values is not None:
        # Turn the values into an array.
        v = np.asarray(values, dtype="float64")
        # Check whether there are none.
        if len(v) == 0:
            # If so, stop with an error for too little data.
            raise InsufficientData(0, 1)
        # Work out the loss of each value.
        unit = np.where(v < target, kl_eff, kh_eff) * (v - target) ** 2
        # Work out the mean value.
        mean = float(v.mean())
        # Work out the loss that comes from the mean being off target.
        off = float((kl_eff if mean < target else kh_eff) * (mean - target) ** 2)
        # Work out the average loss per unit.
        avg = float(unit.mean())
        # Add the average loss, the total loss, the loss from the offset and the loss from the variance.
        out.update(avg_loss_per_unit=avg, total_loss=avg * len(v), loss_from_offset=off, loss_from_variance=avg - off, n=len(v))
    # Return the result.
    return out
