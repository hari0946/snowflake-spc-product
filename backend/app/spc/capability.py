"""Process capability and performance maths (float64, no I/O). Within sigma comes from subgroups.sigma_estimates (the single sigma helper);
indices that need a missing specification limit, a zero sigma or a missing target are returned as None, never as inf or a default."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from app.errors import BadArgument, InsufficientData, PreconditionFailed
from app.spc import subgroups as sg

SIGMA_SHIFT_DEFAULT = 1.5


# ------------------------------------------------------------------ 20 / 21 sigma

@dataclass(frozen=True)
class WithinSigma:
    method: str                         # rbar | sbar | pooled | mr
    sigma: float
    df: float
    estimates: list
    overall_over_within: float | None
    warnings: list = None              # MR_UNDERSTATES_LONG_TERM for autocorrelated individuals


def within_sigma(values, groups=None) -> WithinSigma:
    """Within (short-term) sigma by the data shape (recorded in `method`): constant n 2..8 -> R_bar/d2(n); constant n >= 9 -> S_bar/c4(n); unequal
    n -> pooled s_p / c4(sum(n_i - 1) + 1); individuals -> MR_bar/d2(2). Sigma 0 is returned as 0 (callers leave every dependent index None);
    no readings raise InsufficientData."""
    r = sg.sigma_estimates(values, groups, "all")
    sizes = {len(g) for g in groups} if groups else set()
    if not groups or sizes == {1}:
        m = "mr"
    elif len(sizes) > 1:
        m = "pooled"
    else:
        m = "rbar" if next(iter(sizes)) <= 8 else "sbar"
    e = next(x for x in r.estimates if x.method == m)
    if e.sigma is None:
        raise InsufficientData(len(np.atleast_1d(values)), 2, f"within sigma by {m} is not available ({e.reason_code})")
    warns = []
    if m == "mr":
        x = np.asarray(values, dtype="float64")
        if len(x) >= 30:
            d = x - x.mean()
            den = float(np.sum(d * d))
            if den > 0 and abs(float(np.sum(d[:-1] * d[1:]) / den)) > 0.5:       # strongly autocorrelated: successive differences are small, MR-bar is too small
                warns.append("MR_UNDERSTATES_LONG_TERM")
    return WithinSigma(m, float(e.sigma), float(e.df), r.estimates, r.overall_over_within, warns)


def overall_sigma(values, unbiased: bool = False) -> tuple[float, float]:
    """(sigma_o, df): s with divisor N - 1 and no c4 (AIAG); unbiased=True gives s / c4(N). N = 1 raises InsufficientData (422)."""
    x = np.asarray(values, dtype="float64")
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    s = float(np.std(x, ddof=1))
    return (s / sg.c4_n(len(x)) if unbiased else s), float(len(x) - 1)


# ------------------------------------------------------------------ 22-29 indices

def _s(sigma):
    return sigma is not None and sigma > 0


def _finite_or_none(name: str, v):
    """A specification limit / mean / target: None stays None, anything that is not a finite number raises BadArgument (400)."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(v):
        raise BadArgument(f"{name} must be a finite number, got {v!r}")
    return float(v)


def cpu_and_cpl(mean, sigma, lsl=None, usl=None) -> tuple[float | None, float | None]:
    """(CPU, CPL) = ((USL - mean) / 3 sigma, (mean - LSL) / 3 sigma); a missing limit or sigma = 0 gives None. Negative values are valid."""
    mean, lsl, usl = _finite_or_none("the mean", mean), _finite_or_none("LSL", lsl), _finite_or_none("USL", usl)
    if not _s(sigma):
        return None, None
    return (None if usl is None else (usl - mean) / (3 * sigma)), (None if lsl is None else (mean - lsl) / (3 * sigma))


def cp(sigma, lsl=None, usl=None) -> float | None:
    """(USL - LSL) / (6 sigma); None for a one-sided specification or sigma = 0. USL <= LSL raises ValueError."""
    lsl, usl = _finite_or_none("LSL", lsl), _finite_or_none("USL", usl)
    if lsl is not None and usl is not None and not usl > lsl:
        raise BadArgument("USL must be above LSL")
    if lsl is None or usl is None or not _s(sigma):
        return None
    return (usl - lsl) / (6 * sigma)


def cpk(mean, sigma, lsl=None, usl=None) -> tuple[float | None, str | None]:
    """(min(CPU, CPL), side 'upper'|'lower'). Both limits missing raises PreconditionFailed SPEC_REQUIRED (409); sigma = 0 gives (None, None)."""
    if lsl is None and usl is None:
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    u, l = cpu_and_cpl(mean, sigma, lsl, usl)
    c = [(v, s) for v, s in ((u, "upper"), (l, "lower")) if v is not None]
    if not c:
        return None, None
    return min(c, key=lambda t: t[0])


def ppu_ppl_pp_ppk(mean, sigma_o, lsl=None, usl=None) -> dict:
    """Performance indices from the overall sigma (same formulas as the potential ones)."""
    ppu, ppl = cpu_and_cpl(mean, sigma_o, lsl, usl)
    ppk, side = (None, None) if lsl is None and usl is None else cpk(mean, sigma_o, lsl, usl)
    return {"ppu": ppu, "ppl": ppl, "pp": cp(sigma_o, lsl, usl), "ppk": ppk, "side": side}


def cpm_taguchi(mean, sigma, target, lsl=None, usl=None) -> float | None:
    """(USL - LSL) / (6 tau), tau = sqrt(sigma^2 + (mean - T)^2); sigma is overall s ('overall') or within sigma ('within') as chosen by the
    caller. None for a missing target, one-sided specification or tau = 0."""
    mean, target, lsl, usl, sigma = (_finite_or_none(n, v) for n, v in (("the mean", mean), ("TARGET", target), ("LSL", lsl), ("USL", usl), ("sigma", sigma)))
    if target is None or lsl is None or usl is None:
        return None
    tau = math.sqrt(sigma ** 2 + (mean - target) ** 2)
    return None if tau == 0 else (usl - lsl) / (6 * tau)


def cpmk(mean, sigma, target, lsl=None, usl=None) -> float | None:
    """min(USL - mean, mean - LSL) / (3 tau); one-sided uses the single distance; None for a missing target or tau = 0."""
    mean, target, lsl, usl, sigma = (_finite_or_none(n, v) for n, v in (("the mean", mean), ("TARGET", target), ("LSL", lsl), ("USL", usl), ("sigma", sigma)))
    if target is None or (lsl is None and usl is None):
        return None
    tau = math.sqrt(sigma ** 2 + (mean - target) ** 2)
    if tau == 0:
        return None
    return min([d for d in (None if usl is None else usl - mean, None if lsl is None else mean - lsl) if d is not None]) / (3 * tau)


def capability_ratio_cr(sigma, lsl=None, usl=None) -> float | None:
    """6 sigma / (USL - LSL) = 1 / Cp; None for a one-sided specification, and None when sigma is 0 or missing, like Cp (eval CAP-C07)."""
    lsl, usl = _finite_or_none("LSL", lsl), _finite_or_none("USL", usl)
    if lsl is None or usl is None:
        return None
    if not usl > lsl:
        raise BadArgument("USL must be above LSL")
    if not _s(sigma):
        return None
    return 6 * sigma / (usl - lsl)


def centring_index_k(mean, lsl=None, usl=None) -> dict | None:
    """K = |mean - m| / d with m the specification midpoint and d the half-tolerance, uncapped (K > 1: mean outside the specification, where
    Cpk = Cp (1 - K) is negative). Returns k, k_signed, capability_lost_pct (100 K) or None for a one-sided specification."""
    mean, lsl, usl = _finite_or_none("the mean", mean), _finite_or_none("LSL", lsl), _finite_or_none("USL", usl)
    if lsl is None or usl is None:
        return None
    if not usl > lsl:
        raise BadArgument("USL must be above LSL: the half-tolerance is 0")                # never a division by zero
    m, d = (usl + lsl) / 2, (usl - lsl) / 2
    ks = (mean - m) / d
    return {"k": abs(ks), "k_signed": ks, "capability_lost_pct": 100 * abs(ks), "mean_outside": abs(ks) > 1}


# ------------------------------------------------------------------ 30-32 Z, sigma level, shift

def z_usl_z_lsl_z_bench(mean, sigma, lsl=None, usl=None) -> dict | None:
    """Z_USL, Z_LSL, p_total = sf(Z_USL) + sf(Z_LSL) (a missing side contributes 0) and Z_bench = isf(p_total) (survival function: exact beyond
    6 sigma). p_total = 0 at machine precision gives z_bench None with z_bench_capped True. sigma = 0 or no limits give None."""
    if not _s(sigma) or (lsl is None and usl is None):
        return None
    zu = None if usl is None else (usl - mean) / sigma
    zl = None if lsl is None else (mean - lsl) / sigma
    p = (0.0 if zu is None else float(stats.norm.sf(zu))) + (0.0 if zl is None else float(stats.norm.sf(zl)))
    zb = float(stats.norm.isf(p)) if 0 < p < 1 else None
    return {"z_usl": zu, "z_lsl": zl, "p_total": p, "z_bench": zb, "z_bench_capped": p == 0.0, "z_bench_display": "> 8" if p == 0.0 else None}


def sigma_level(z_bench_lt=None, z_bench_st=None, shift: float = SIGMA_SHIFT_DEFAULT) -> dict:
    """Route (a): long-term Z_bench + shift (basis 'long_term'); route (b): short-term Z_bench with no addition (basis 'short_term'). Both given:
    route (a) is used and z_shift_actual = Z_ST - Z_LT is reported. The shift is a convention, never measured."""
    if isinstance(shift, bool) or not isinstance(shift, (int, float)) or not (math.isfinite(shift) and 0.0 <= shift <= 2.0):
        raise BadArgument("the sigma shift must be a finite number between 0 and 2")
    if z_bench_lt is None and z_bench_st is None:
        return {"sigma_level": None, "sigma_level_basis": None, "shift_convention": shift, "z_shift_actual": None, "sigma_level_display": "> 6"}
    actual = None if z_bench_lt is None or z_bench_st is None else z_bench_st - z_bench_lt
    if z_bench_lt is not None:
        return {"sigma_level": z_bench_lt + shift, "sigma_level_basis": "long_term", "shift_convention": shift, "z_shift_actual": actual}
    return {"sigma_level": z_bench_st, "sigma_level_basis": "short_term", "shift_convention": shift, "z_shift_actual": None}


def z_shift(z_st: float, shift: float = SIGMA_SHIFT_DEFAULT, z_bench_overall: float | None = None) -> dict:
    """Conventional Z_LT = Z_ST - shift (shift in 0..2, else ValueError) with its PPM = 1e6 sf(Z_LT); when the measured overall Z_bench is given
    it is reported as z_lt_measured with the actual shift Z_ST - Z_LT."""
    if isinstance(shift, bool) or not isinstance(shift, (int, float)) or not (math.isfinite(shift) and 0.0 <= shift <= 2.0):
        raise BadArgument("the sigma shift must be a finite number between 0 and 2")
    lt = z_st - shift
    out = {"z_st": z_st, "z_lt_conventional": lt, "ppm_lt_conventional": float(1e6 * stats.norm.sf(lt)), "shift_convention": shift,
           "z_shift_actual": None, "z_lt_measured": None, "ppm_lt_measured": None}
    if z_bench_overall is not None:
        out.update(z_shift_actual=z_st - z_bench_overall, z_lt_measured=z_bench_overall, ppm_lt_measured=float(1e6 * stats.norm.sf(z_bench_overall)))
    return out


# ------------------------------------------------------------------ 33-35 PPM and yield

def observed_parts_per_million(values, lsl=None, usl=None, confidence: float = 0.95, n_excluded_out_of_spec: int = 0, excluded_out_of_spec_ids=None) -> dict:
    """Counts outside the specification (strict inequalities: a reading on a limit conforms), PPM below / above / total and the exact
    Clopper-Pearson upper bound Beta^-1(confidence; k + 1, n - k) of the proportion (ppm_upper_95). n = 0 -> InsufficientData; no limits -> 409."""
    x = np.asarray(values, dtype="float64")
    if len(x) == 0:
        raise InsufficientData(0, 1)
    if lsl is None and usl is None:
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    n = len(x)
    nb = int(np.sum(x < lsl)) if lsl is not None else 0
    na = int(np.sum(x > usl)) if usl is not None else 0
    k = nb + na
    upper = 1.0 if k == n else float(stats.beta.ppf(confidence, k + 1, n - k))
    return {"n": n, "n_below": nb, "n_above": na, "ppm_below": 1e6 * nb / n, "ppm_above": 1e6 * na / n, "ppm_total": 1e6 * k / n,
            "ppm_upper_95": 1e6 * upper, "confidence": confidence, "n_excluded_out_of_spec": n_excluded_out_of_spec,
            "excluded_out_of_spec_ids": list(excluded_out_of_spec_ids or []), "zero_found": k == 0}


def expected_parts_per_million(mean, sigma, lsl=None, usl=None) -> dict:
    """Normal-model PPM below / above / total with cdf and sf on the correct tail. sigma = 0: 0 PPM if the mean is inside, 1e6 if outside
    (flagged zero_sigma)."""
    mean, sigma, lsl, usl = (_finite_or_none(n, v) for n, v in (("the mean", mean), ("sigma", sigma), ("LSL", lsl), ("USL", usl)))
    if not sigma > 0:
        b = 1e6 if lsl is not None and mean < lsl else 0.0
        a = 1e6 if usl is not None and mean > usl else 0.0
        return {"ppm_below": b, "ppm_above": a, "ppm_total": b + a, "zero_sigma": True}
    b = 0.0 if lsl is None else float(1e6 * stats.norm.cdf((lsl - mean) / sigma))
    a = 0.0 if usl is None else float(1e6 * stats.norm.sf((usl - mean) / sigma))
    return {"ppm_below": b, "ppm_above": a, "ppm_total": b + a, "zero_sigma": False}


def yield_stat(values, mean, sigma_overall, sigma_within, lsl=None, usl=None, confidence: float = 0.95) -> dict:
    """Observed yield % = 100 (1 - k/n) with the exact lower bound 100 Beta^-1(1 - confidence; n - k, k + 1), and the expected yields % = 100 -
    PPM_expected / 1e4 for overall and within sigma. n = 0 -> InsufficientData."""
    o = observed_parts_per_million(values, lsl, usl, confidence)
    n, k = o["n"], o["n_below"] + o["n_above"]
    lower = 0.0 if k == n else float(stats.beta.ppf(1 - confidence, n - k, k + 1))
    eo = expected_parts_per_million(mean, sigma_overall, lsl, usl)["ppm_total"]
    ew = None if sigma_within is None else expected_parts_per_million(mean, sigma_within, lsl, usl)["ppm_total"]
    return {"yield_observed_pct": 100 * (1 - k / n), "yield_observed_lower_95": 100 * lower, "yield_expected_overall_pct": 100 - eo / 1e4,
            "yield_expected_within_pct": None if ew is None else 100 - ew / 1e4}


# ------------------------------------------------------------------ 36-37 DPMO, FPY / RTY

def sigma_level_short_term(cpk_value: float | None) -> float | None:
    """Short-term sigma level of the capability = 3 x Cpk (within sigma), eval CAP-C01 / C02. It is reported BESIDE sigma_level(), which stays the
    Z-bench figure: for a centred process 3 x Cpk counts only the nearer limit, Z bench counts both tails."""
    return None if cpk_value is None else 3.0 * cpk_value


def dpu_dpo_dpmo(defects: float, units: float, opportunities: float | None, shift: float = SIGMA_SHIFT_DEFAULT) -> dict:
    """DPU = D/U, DPO = D/(U O), DPMO = 1e6 DPO, Poisson first-pass yield e^-DPU, Z_LT = isf(DPO) and sigma level Z_LT + shift. O null or 0 gives
    DPO / DPMO / Z None with reason OPPORTUNITIES_REQUIRED; DPO > 1 is flagged OPPORTUNITY_COUNT_TOO_LOW (no Z); D = 0 gives the 95 % upper
    bound 3/(U O) x 1e6 in `dpmo_upper_95`."""
    if isinstance(defects, bool) or not isinstance(defects, (int, float, np.integer, np.floating)) or not math.isfinite(defects) or defects < 0 or defects != int(defects):
        raise BadArgument("defects must be a whole number >= 0")
    if isinstance(units, bool) or not isinstance(units, (int, float, np.integer, np.floating)) or not math.isfinite(units) or not units > 0:
        raise BadArgument("units must be a finite number > 0")
    dpu = defects / units
    out = {"defects": defects, "units": units, "opportunities_per_unit": opportunities, "dpu": dpu, "dpo": None, "dpmo": None, "z_lt": None,
           "sigma_level": None, "fpy_poisson": math.exp(-dpu), "reason_code": None, "dpmo_upper_95": None}
    if not opportunities or opportunities <= 0:
        out["reason_code"] = "OPPORTUNITIES_REQUIRED"
        return out
    dpo = defects / (units * opportunities)
    out.update(dpo=dpo, dpmo=1e6 * dpo)
    if dpo > 1:
        out["reason_code"] = "OPPORTUNITY_COUNT_TOO_LOW"
        return out
    if defects == 0:
        out["dpmo_upper_95"] = 3.0 / (units * opportunities) * 1e6
    elif dpo < 1:
        out["z_lt"] = float(stats.norm.isf(dpo))
        out["sigma_level"] = out["z_lt"] + shift
    else:                                                    # dpo = 1: no Z exists, and the caller is told why (eval DPM-C07)
        out["reason_code"] = "ALL_OPPORTUNITIES_DEFECTIVE"
    return out


def first_pass_yield_rolled_throughput_yield(steps) -> dict:
    """steps: list of (units_in, first_pass_good) or None for a step without data. FPY_j = good / in, RTY = prod FPY_j, normalised yield =
    RTY^(1/m). first_pass_good > units_in raises ValueError; a None step gives rty / normalised None with reason MISSING_STEP; units_in = 0
    counts as missing."""
    if not steps:
        raise InsufficientData(0, 1)
    fpys = []
    for s in steps:
        if s is None or not s[0] > 0:
            fpys.append(None)
            continue
        u, g = float(s[0]), float(s[1])
        if g > u or g < 0:
            raise ValueError("first_pass_good must be between 0 and units_in")
        fpys.append(g / u)
    if any(f is None for f in fpys):
        return {"fpy": fpys, "m": len(steps), "rty": None, "normalised_yield": None, "worst_step": None, "reason_code": "MISSING_STEP"}
    if any(f == 0.0 for f in fpys):
        rty, norm_y = 0.0, 0.0
    else:
        log_rty = float(np.sum(np.log(fpys)))                                  # log-sum: 500 steps at 0.99 or 5,000 at 0.9 do not underflow in the sum
        rty, norm_y = float(math.exp(log_rty)), float(math.exp(log_rty / len(steps)))
    return {"fpy": fpys, "m": len(steps), "rty": rty, "normalised_yield": norm_y,
            "worst_step": int(np.argmin(fpys)), "reason_code": None}


# ------------------------------------------------------------------ 38 percentile method

NN_CANDIDATES = ("norm", "lognorm", "weibull_min", "gamma")
EMPIRICAL_MIN_N = 1000
Q_LOW, Q_HIGH = 0.00135, 0.99865


def _fit(name: str, x: np.ndarray):
    if name == "norm":
        return (float(x.mean()), float(x.std(ddof=1)))
    return tuple(float(v) for v in getattr(stats, name).fit(x, floc=0)) if x.min() > 0 else None


def percentile_method_non_normal(values, lsl=None, usl=None, method: str = "auto", distribution: str | None = None) -> dict:
    """ISO 22514-2 quantile method: Pp = (USL - LSL) / (X_.99865 - X_.00135), PPU = (USL - X_.5) / (X_.99865 - X_.5), PPL = (X_.5 - LSL) /
    (X_.5 - X_.00135), Ppk = min. 'fitted': quantiles from the best of normal / lognormal / Weibull / gamma by AIC (or `distribution`),
    gof_p = Kolmogorov-Smirnov p of the fitted law; 'empirical': type 7 quantiles, only for n >= 1000 (else InsufficientData(n, 1000));
    'auto': empirical when n >= 1000, else fitted. Performance indices only. q_high or q_low equal to the median gives the dependent index None."""
    x = np.asarray(values, dtype="float64")
    n = len(x)
    if method not in ("auto", "fitted", "empirical"):
        raise ValueError("method must be auto, fitted or empirical")
    if method == "auto":
        method = "empirical" if n >= EMPIRICAL_MIN_N else "fitted"
    dist = params = gof = ex = None
    if method == "empirical":
        if n < EMPIRICAL_MIN_N:
            raise InsufficientData(n, EMPIRICAL_MIN_N, f"The empirical quantile method needs at least {EMPIRICAL_MIN_N} readings, found {n}")
        ql, med, qh = (float(np.quantile(x, q, method="linear")) for q in (Q_LOW, 0.5, Q_HIGH))
    else:
        if n < 3:
            raise InsufficientData(n, 3)
        best = None
        for nm in ([distribution] if distribution else list(NN_CANDIDATES)):
            p = _fit(nm, x)
            if p is None:
                continue
            ll = float(np.sum(getattr(stats, nm).logpdf(x, *p)))
            aic = 2 * len(p) - 2 * ll
            if best is None or aic < best[0]:
                best = (aic, nm, p)
        if best is None:
            raise InsufficientData(n, n, "no candidate distribution can be fitted (non-positive data)")
        _, dist, p = best
        d = getattr(stats, dist)
        ql, med, qh = (float(d.ppf(q, *p)) for q in (Q_LOW, 0.5, Q_HIGH))
        params = {"loc": p[0], "scale": p[1]} if dist == "norm" else {"shape": p[0], "loc": p[1], "scale": p[2]}
        gof = float(stats.kstest(x, d(*p).cdf).pvalue)
        ex = 1e6 * ((float(d.cdf(lsl, *p)) if lsl is not None else 0.0) + (float(d.sf(usl, *p)) if usl is not None else 0.0))
    extrapolated = [name for name, v, beyond in (("q_low", ql, ql < float(x.min())), ("q_high", qh, qh > float(x.max()))) if beyond] if method == "fitted" else []
    pp = None if lsl is None or usl is None or not qh > ql else (usl - lsl) / (qh - ql)
    ppu = None if usl is None or not qh > med else (usl - med) / (qh - med)
    ppl = None if lsl is None or not med > ql else (med - lsl) / (med - ql)
    ks = [v for v in (ppu, ppl) if v is not None]
    return {"n": n, "method": method, "distribution": dist, "params": params, "q_low": ql, "median": med, "q_high": qh, "pp": pp, "ppu": ppu,
            "ppl": ppl, "ppk": min(ks) if ks else None, "expected_ppm": ex, "gof_p": gof,
            "extrapolated_quantiles": extrapolated,            # a fitted tail quantile beyond the observed range: an extrapolation, not data
            "warnings": (["POOR_FIT"] if gof is not None and gof < 0.05 else []) + (["QUANTILE_EXTRAPOLATED"] if extrapolated else [])}


# ------------------------------------------------------------------ 39 Box-Cox

BC_CONVENIENT = (-1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


def box_cox(x, lam: float) -> np.ndarray:
    """(x^lam - 1) / lam through expm1(lam ln x) / lam (ln x for lam = 0): no precision loss for lam near 0 (1e-9) or large |lam| (-5)."""
    x = np.asarray(x, dtype="float64")
    lx = np.log(x)
    if abs(lam) < 1e-12:
        return lx
    with np.errstate(over="ignore", invalid="ignore"):
        return np.expm1(lam * lx) / lam


def box_cox_inverse(y, lam: float) -> np.ndarray:
    """Back-transform of box_cox: exp(y) for lambda = 0, else (lambda y + 1)^(1 / lambda)."""
    y = np.asarray(y, dtype="float64")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if abs(lam) < 1e-12:
            out = np.exp(y)
        else:
            base = lam * y + 1.0
            out = np.where(base > 0, np.power(np.where(base > 0, base, 1.0), 1.0 / lam), np.nan)        # beyond the valid range: NaN, never an error
    return np.where(np.isfinite(out), out, np.nan)


def box_cox_inverse_checked(y, lam: float) -> dict:
    """Inverse with a reason: values outside the valid range (lam y + 1 <= 0) come back null with reason_code OUT_OF_VALID_RANGE."""
    v = box_cox_inverse(y, lam)
    bad = bool(np.any(np.isnan(v)))
    return {"values": [None if np.isnan(t) else float(t) for t in np.atleast_1d(v)], "reason_code": "OUT_OF_VALID_RANGE" if bad else None}


BC_MAX_SECONDS = 20.0        # wall-clock budget of the lambda search
BC_MAX_ITERATIONS = 500      # iteration cap of the refinement


def _bc_mle(x: np.ndarray, max_seconds: float = BC_MAX_SECONDS) -> float:
    import time
    from scipy.optimize import minimize_scalar
    from app.errors import OptimiserFailed
    deadline = time.monotonic() + max_seconds

    def llf(l):
        if time.monotonic() >= deadline:
            raise OptimiserFailed(f"the Box-Cox search exceeded its {max_seconds:g} s budget", "TIMEOUT")
        v = float(stats.boxcox_llf(l, x))
        if not np.isfinite(v):
            raise OptimiserFailed("the Box-Cox log-likelihood is not finite", "NON_FINITE")
        return v
    grid = np.linspace(-5, 5, 201)
    start = grid[int(np.argmax([llf(g) for g in grid]))]
    r = minimize_scalar(lambda l: -llf(l), bounds=(max(-5, start - 0.05), min(5, start + 0.05)), method="bounded",
                        options={"xatol": 1e-10, "maxiter": BC_MAX_ITERATIONS})
    return float(r.x)


def box_cox_transformation(values, shift: float = 0.0, min_n: int = 30) -> dict:
    """Box-Cox fit by maximum profile log-likelihood over [-5, 5]; 95 % interval {lam: llf(lam) >= llf_max - chi2(0.95; 1)/2}; the rounded
    convenient value (-1, -.5, 0, .5, 1, 2) closest to lambda-hat that lies in the interval is `lambda_rounded`. x + shift must be > 0 (else
    422 NON_POSITIVE_DATA with the number of offending readings); n < min_n -> InsufficientData. An interval containing 1 sets
    transform_needed False. lambda-hat on the search boundary sets adequate False."""
    x = np.asarray(values, dtype="float64") + shift
    if len(x) < min_n:
        raise InsufficientData(len(x), min_n)
    bad = int(np.sum(~(x > 0)))
    if bad:
        from app.errors import NonPositiveData
        raise NonPositiveData(f"{bad} readings are not positive; configure a shift (it is stored with the model)", n_offending=bad, shift=shift)
    lam = _bc_mle(x)
    ll = float(stats.boxcox_llf(lam, x))
    cut = ll - stats.chi2.ppf(0.95, 1) / 2
    grid = np.linspace(-10, 10, 8001)
    inside = grid[[stats.boxcox_llf(g, x) >= cut for g in grid]]
    lo, hi = (float(inside.min()), float(inside.max())) if len(inside) else (lam, lam)
    cand = [c for c in BC_CONVENIENT if lo <= c <= hi]
    y = box_cox(x, lam)
    warn = []
    if abs(lam) >= 4.999:
        warn.append("TRANSFORMATION_NOT_ADEQUATE")
    if np.std(y) / max(abs(np.mean(y)), 1e-300) < 1e-6:
        warn.append("PRECISION_LOSS")
    return {"lambda_hat": lam, "llf": ll, "llf_at_zero": float(stats.boxcox_llf(0.0, x)), "ci_lower": lo, "ci_upper": hi,
            "lambda_rounded": min(cand, key=lambda c: abs(c - lam)) if cand else None, "transform_needed": not (lo <= 1.0 <= hi),
            "shift": shift, "n": len(x), "adequate": abs(lam) < 4.999, "warnings": warn}


# ------------------------------------------------------------------ 40 Johnson

def johnson_transform(x, family: str, gamma: float, eta: float, eps: float, lam: float):
    """z = gamma + eta f((x - eps) / lam): SU asinh; SL (lam unused) ln(x - eps); SB ln((x - eps) / (lam + eps - x)). Values outside the support
    (x <= eps for SL, outside (eps, eps + lam) for SB) give NaN."""
    x = np.asarray(x, dtype="float64")
    if family not in ("SU", "SL", "SB"):
        raise BadArgument(f"family must be SU, SL or SB, got {family!r}")
    if not (np.isfinite(eta) and eta > 0) or (family != "SL" and not (np.isfinite(lam) and lam > 0)):
        raise BadArgument(f"an invalid Johnson model is rejected: eta must be > 0 and lambda > 0 (eta {eta!r}, lambda {lam!r})")
    with np.errstate(all="ignore"):
        if family == "SU":
            return gamma + eta * np.arcsinh((x - eps) / lam)
        if family == "SL":
            return np.where(x > eps, gamma + eta * np.log(x - eps), np.nan)
        if family == "SB":
            ok = (x > eps) & (x < eps + lam)
            return np.where(ok, gamma + eta * np.log((x - eps) / (lam + eps - x)), np.nan)
    raise ValueError("family must be SU, SL or SB")


def johnson_inverse(z, family: str, gamma: float, eta: float, eps: float, lam: float):
    """x from z = gamma + eta f((x - eps) / lam): SU eps + lam sinh(u); SL eps + exp(u); SB eps + lam / (1 + exp(-u)), u = (z - gamma) / eta."""
    u = (np.asarray(z, dtype="float64") - gamma) / eta
    if family == "SU":
        return eps + lam * np.sinh(u)
    if family == "SL":
        return eps + np.exp(u)
    if family == "SB":
        return eps + lam / (1.0 + np.exp(-u))
    raise ValueError("family must be SU, SL or SB")


def anderson_darling_p(z) -> float:
    """p-value of the Anderson-Darling normality test (estimated mean and sd), D'Agostino & Stephens approximation."""
    z = np.sort(np.asarray(z, dtype="float64"))
    n = len(z)
    s = (z - z.mean()) / z.std(ddof=1)
    cdf = np.clip(stats.norm.cdf(s), 1e-300, 1 - 1e-16)
    i = np.arange(1, n + 1)
    a2 = -n - np.sum((2 * i - 1) / n * (np.log(cdf) + np.log1p(-cdf[::-1])))
    a = a2 * (1 + 0.75 / n + 2.25 / n ** 2)
    if a >= 0.6:
        b = min(a, 5.709 / (2 * 0.0186))                    # past this turning point (about 153) the fit rises again and overflows; p is about 0 there
        p = math.exp(1.2937 - 5.709 * b + 0.0186 * b ** 2)
    elif a > 0.34:
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a ** 2)
    elif a > 0.2:
        p = 1 - math.exp(-8.318 + 42.796 * a - 59.938 * a ** 2)
    else:
        p = 1 - math.exp(-13.436 + 101.14 * a - 223.73 * a ** 2)
    return float(min(1.0, max(0.0, p)))


def _jfit(x: np.ndarray, z: float):
    """Slifker-Shapiro quantile estimates at +-z and +-3z (Chou-Polansky-Mason). Returns (family, gamma, eta, eps, lam) or None."""
    q = stats.norm.cdf([-3 * z, -z, z, 3 * z, 0.0])
    x3m, xm, xp, x3p, x0 = (float(np.quantile(x, v)) for v in q)
    m, n, p = x3p - xp, xm - x3m, xp - xm
    if min(m, n, p) <= 0:
        return None
    qr = m * n / p ** 2
    if abs(qr - 1) < 1e-3:                                   # SL: shifted lognormal
        den = xp + xm - 2 * x0
        if den == 0:
            return None
        eps = (xp * xm - x0 ** 2) / den
        if not (xm - eps > 0 and xp - eps > 0 and x0 - eps > 0) or xp == xm:
            return None
        eta = 2 * z / math.log((xp - eps) / (xm - eps))
        return ("SL", -eta * math.log(x0 - eps), eta, eps, 1.0) if eta > 0 else None
    if qr > 1:                                                # SU (a, b = m/p, n/p)
        a, b = m / p, n / p
        if a + b <= 2 or 0.5 * (a + b) < 1:
            return None
        eta = 2 * z / math.acosh(0.5 * (a + b))
        gam = eta * math.asinh((b - a) / (2 * math.sqrt(qr - 1)))
        lam = 2 * p * math.sqrt(qr - 1) / ((a + b - 2) * math.sqrt(a + b + 2))
        eps = 0.5 * (xp + xm) + p * (b - a) / (2 * (a + b - 2))
        return ("SU", gam, eta, eps, lam) if lam > 0 and eta > 0 else None
    pm, pn = p / m, p / n
    c = 0.5 * math.sqrt((1 + pm) * (1 + pn))
    if c < 1:
        return None
    d = p ** 2 / (m * n) - 1                                  # SB
    inner = (1 + pm) * (1 + pn) - 2
    if d <= 0 or inner ** 2 - 4 < 0 or (1 + pm) * (1 + pn) - 4 < 0:
        return None
    eta = z / math.acosh(c)
    lam = p * math.sqrt(inner ** 2 - 4) / d
    gam = eta * math.asinh((pn - pm) * math.sqrt((1 + pm) * (1 + pn) - 4) / (2 * d))
    eps = 0.5 * (xp + xm) - 0.5 * lam + p * (pn - pm) / (2 * d)
    return ("SB", gam, eta, eps, lam) if lam > 0 and eta > 0 else None


def _sl_mle(x: np.ndarray):
    """Shifted lognormal by maximum likelihood: z = gamma + eta ln(x - eps), eta = 1 / sigma, gamma = -eta ln(scale). None when no shift below the data exists."""
    try:
        s, loc, scale = stats.lognorm.fit(x)
    except Exception:
        return None
    if not (np.isfinite([s, loc, scale]).all() and s > 0 and scale > 0 and loc < float(x.min())):
        return None
    eta = 1.0 / s
    return ("SL", -eta * math.log(scale), eta, float(loc), 1.0)


def johnson_transformation(values, lsl=None, usl=None, target=None, min_n: int = 50) -> dict:
    """Fit the Johnson system: for z in 0.25 .. 1.25 estimate (family, gamma, eta, eps, lambda) from four symmetric quantiles (QR = m n / p^2: SB
    if < 1, SL if = 1, SU if > 1), keep the fit whose transformed data has the largest Anderson-Darling p, accept only if p > 0.10 (else 409
    NO_ADEQUATE_TRANSFORM). n < min_n -> InsufficientData. LSL / USL / TARGET are transformed with the same function (None when not
    transformable). Fewer than 10 distinct values adds warning FEW_DISTINCT_VALUES."""
    x = np.asarray(values, dtype="float64")
    if len(x) < min_n:
        raise InsufficientData(len(x), min_n)
    best = None
    sl = _sl_mle(x)                     # SL is the simplest family (3 parameters): taken whenever it gives an adequate normal fit
    if sl is not None:
        t = johnson_transform(x, *sl)
        if np.all(np.isfinite(t)) and t.std() > 0:
            p_sl = anderson_darling_p(t)
            if p_sl > 0.10:
                best = (p_sl, 0.0, sl)
    for z in (0.25, 0.5, 0.75, 1.0, 1.25):
        if best is not None and best[1] == 0.0:
            break
        f = _jfit(x, z)
        if f is None:
            continue
        t = johnson_transform(x, *f)
        if not np.all(np.isfinite(t)) or t.std() == 0:
            continue
        p = anderson_darling_p(t)
        if best is None or p > best[0]:
            best = (p, z, f)
    if best is None or best[0] <= 0.10:
        raise PreconditionFailed("NO_ADEQUATE_TRANSFORM", "No Johnson family gives an adequate normal fit (p > 0.10); use a fitted distribution",
                                 best_p=None if best is None else best[0])
    p, z, (fam, g, e, eps, lam) = best

    def tr(v):
        if v is None:
            return None
        r = float(johnson_transform([v], fam, g, e, eps, lam)[0])
        return r if math.isfinite(r) else None
    lt, ut, tt = tr(lsl), tr(usl), tr(target)
    return {"family": fam, "gamma": g, "eta": e, "epsilon": eps, "lambda": lam, "z_grid": z, "ad_p": p, "n": len(x), "lsl_t": lt, "usl_t": ut,
            "target_t": tt, "transformable": not ((lsl is not None and lt is None) or (usl is not None and ut is None)),
            "warnings": ["FEW_DISTINCT_VALUES"] if len(np.unique(x)) < 10 else []}


# ------------------------------------------------------------------ 41 count data

def capability_for_count_data(model: str, counts, sizes, confidence: float = 0.95, shift: float = SIGMA_SHIFT_DEFAULT) -> dict:
    """Binomial: p_bar = sum d / sum n, % defective, PPM, Z = isf(p_bar) (None for p_bar = 0), Clopper-Pearson interval, conventional sigma level
    Z + shift. Poisson: DPU = sum c / sum units, interval chi2(a/2; 2C)/(2U) .. chi2(1 - a/2; 2C + 2)/(2U), yield e^-DPU. Counts must be
    non-negative integers (binomial: d <= n), sizes > 0."""
    c = np.asarray(counts, dtype="float64")
    s = np.asarray(sizes, dtype="float64")
    if len(c) == 0 or len(c) != len(s):
        raise InsufficientData(len(c), 1)
    if np.any(c < 0) or np.any(c != np.floor(c)) or np.any(~(s > 0)):
        raise ValueError("counts must be non-negative integers and sizes above 0")
    a = 1 - confidence
    D, N = float(c.sum()), float(s.sum())
    base = {"model": model, "n_samples": len(c), "total_inspected": N, "total_count": D}
    if model == "binomial":
        if np.any(c > s):
            raise ValueError("defectives cannot exceed the sample size")
        p = D / N
        lo = 0.0 if D == 0 else float(stats.beta.ppf(a / 2, D, N - D + 1))
        hi = 1.0 if D == N else float(stats.beta.ppf(1 - a / 2, D + 1, N - D))
        z = float(stats.norm.isf(p)) if 0 < p < 1 else None
        return {**base, "p_bar": p, "dpu": None, "pct_defective": 100 * p, "ppm": 1e6 * p, "ci_lower": lo, "ci_upper": hi, "z": z,
                "sigma_level_conventional": None if z is None else z + shift, "yield_poisson": None,
                "zero_found": D == 0, "upper_bound_only": D == 0, "z_non_positive": z is not None and z <= 0}
    if model == "poisson":
        u = D / N
        lo = 0.0 if D == 0 else float(stats.chi2.ppf(a / 2, 2 * D) / (2 * N))
        hi = float(stats.chi2.ppf(1 - a / 2, 2 * D + 2) / (2 * N))
        return {**base, "p_bar": None, "dpu": u, "pct_defective": None, "ppm": None, "ci_lower": lo, "ci_upper": hi, "z": None,
                "sigma_level_conventional": None, "yield_poisson": math.exp(-u)}
    raise ValueError("model must be binomial or poisson")


# ------------------------------------------------------------------ 42 confidence intervals

def capability_confidence_intervals(value: float, kind: str, n: int, nu: float, confidence: float = 0.95, interval: str = "two_sided") -> dict:
    """kind 'cp' (also Pp): value * sqrt(chi2(a/2; nu) / nu) .. value * sqrt(chi2(1 - a/2; nu) / nu); kind 'cpk' (also Ppk): Bissell value +-
    z sqrt(1 / (9 n) + value^2 / (2 nu)). interval 'lower' returns the one-sided lower bound only (a, z_{1-a} instead of a/2). n = number of
    readings, nu the degrees of freedom of the sigma used (non-integer allowed). low_n flags n < 30."""
    if kind not in ("cp", "cpk") or interval not in ("two_sided", "lower"):
        raise BadArgument("kind is cp or cpk; interval is two_sided or lower")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 < confidence < 1:
        raise BadArgument(f"confidence must be strictly between 0 and 1, got {confidence!r}")
    if not (isinstance(n, (int, float, np.integer)) and n >= 1):
        raise BadArgument("n must be >= 1")
    if not (isinstance(nu, (int, float, np.integer, np.floating)) and nu > 0):
        raise InsufficientData(int(n), int(n), "the degrees of freedom nu must be above 0")
    a = 1 - confidence
    tail = a if interval == "lower" else a / 2
    if kind == "cp":
        lo = value * math.sqrt(stats.chi2.ppf(tail, nu) / nu)
        hi = None if interval == "lower" else value * math.sqrt(stats.chi2.ppf(1 - tail, nu) / nu)
    else:
        half = stats.norm.ppf(1 - tail) * math.sqrt(1 / (9 * n) + value ** 2 / (2 * nu))
        lo, hi = value - half, None if interval == "lower" else value + half
    if not (math.isfinite(lo) and (hi is None or math.isfinite(hi))):
        return {"lower": None, "upper": None, "confidence": confidence, "interval_type": interval, "low_n": n < 30, "reason_code": "QUANTILE_UNDEFINED"}
    return {"lower": float(lo), "upper": None if hi is None else float(hi), "confidence": confidence, "interval_type": interval,
            "low_n": n < 30, "reason_code": None}


# ------------------------------------------------------------------ 43 Taguchi

def taguchi_loss_function(target: float, limit_low: float | None = None, limit_high: float | None = None, cost_low: float | None = None,
                          cost_high: float | None = None, values=None, y: float | None = None) -> dict:
    """k = A / Delta^2 per side (Delta = |limit - target|; Delta = 0 raises ValueError; a missing cost with a limit raises PreconditionFailed
    COST_REQUIRED). Single unit L(y) = k_side (y - T)^2 (k_low below the target, k_high above; a one-sided specification uses its k on both sides).
    `values` give the average loss per unit (mean of the unit losses), total loss, loss_from_offset = k_side(mean) (mean - T)^2 and
    loss_from_variance = average - offset."""
    def kof(limit, cost):
        if limit is None:
            return None
        d = abs(limit - target)
        if d == 0:
            raise BadArgument("a limit equal to the target gives a zero-width tolerance")
        if cost is None:
            raise PreconditionFailed("COST_REQUIRED", "The cost at the specification limit is required")
        if isinstance(cost, bool) or not isinstance(cost, (int, float, np.integer, np.floating)) or not math.isfinite(cost) or cost < 0:
            raise BadArgument(f"the cost at a limit must be a finite number >= 0, got {cost!r}")
        return cost / d ** 2
    if target is None:
        raise PreconditionFailed("TARGET_REQUIRED", "The Taguchi loss function needs the TARGET")
    kl, kh = kof(limit_low, cost_low), kof(limit_high, cost_high)
    if kl is None and kh is None:
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    kl_eff, kh_eff = (kl if kl is not None else kh), (kh if kh is not None else kl)
    out = {"k_low": kl, "k_high": kh, "label": "model, not booked cost"}
    if y is not None:
        out["loss"] = (kl_eff if y < target else kh_eff) * (y - target) ** 2
    if values is not None:
        v = np.asarray(values, dtype="float64")
        if len(v) == 0:
            raise InsufficientData(0, 1)
        unit = np.where(v < target, kl_eff, kh_eff) * (v - target) ** 2
        mean = float(v.mean())
        off = float((kl_eff if mean < target else kh_eff) * (mean - target) ** 2)
        avg = float(unit.mean())
        out.update(avg_loss_per_unit=avg, total_loss=avg * len(v), loss_from_offset=off, loss_from_variance=avg - off, n=len(v))
    return out
