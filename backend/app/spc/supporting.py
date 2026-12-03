"""Sampling plans, reliability, plant metrics and designed experiments (float64, no I/O)."""
from __future__ import annotations

import itertools
import math
import re

import numpy as np
from scipy import optimize, stats

import time
from types import MappingProxyType

from app.errors import AppError, BadArgument, InsufficientData, OptimiserFailed, PreconditionFailed


# ------------------------------------------------------------------ 99 OC curve

def _pa_binomial(c: int, n: int, p):
    return stats.binom.cdf(c, n, p)


OC_MAX_POINTS = 2000


def oc_curve(n: int, c: int, lot_size: int | None = None, p_max: float | None = None, points: int = 101, hypergeometric: bool | None = None) -> dict:
    """Operating characteristic of the single sampling plan (n, c): accept when defectives d <= c. Binomial (type B) by default;
    hypergeometric (type A, D = round(N p)) when a lot size is given and n/N > 0.1 (stated in `model`). c >= n, n > N, n < 1 or c < 0 ->
    ValueError. Summary points p at P_a = 0.95 / 0.50 / 0.10."""
    for name, v in (("n", n), ("c", c), ("lot_size", lot_size), ("p_max", p_max), ("points", points)):
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            raise BadArgument(f"{name} must be a finite number")
    if n < 1 or c < 0 or int(n) != n or int(c) != c or (lot_size is not None and int(lot_size) != lot_size):
        raise BadArgument("n, c and the lot size must be whole numbers with n >= 1 and c >= 0")
    if not 2 <= points <= OC_MAX_POINTS:
        raise BadArgument(f"the curve grid is capped at {OC_MAX_POINTS} points (2 or more)")
    if c >= n:
        raise BadArgument("c >= n accepts every lot: the plan is meaningless")
    if lot_size is not None and n > lot_size:
        raise BadArgument("the sample cannot exceed the lot size")
    hyper = lot_size is not None and (hypergeometric if hypergeometric is not None else n / lot_size > 0.1)
    if p_max is not None and not 0 < p_max <= 1:
        raise BadArgument("p_max must be in (0, 1]")

    def pa(p):
        if hyper:
            return float(stats.hypergeom.cdf(c, lot_size, round(lot_size * p), n))
        return float(_pa_binomial(c, n, p))

    def p_at(target):
        if hyper:
            ds = np.arange(0, lot_size + 1)
            vals = stats.hypergeom.cdf(c, lot_size, ds, n)
            idx = int(np.argmax(vals <= target))
            return float(idx / lot_size)
        return float(optimize.brentq(lambda p: pa(p) - target, 1e-12, 1 - 1e-12))
    p95, p50, p10 = p_at(0.95), p_at(0.50), p_at(0.10)
    top = p_max if p_max else min(1.0, max(3 * p10, 0.05))
    ps = np.linspace(0.0, top, points)
    return {"model": "hypergeometric" if hyper else "binomial", "curve": [{"p": float(p), "pa": pa(float(p))} for p in ps], "p_at_95": p95,
            "p_at_50": p50, "p_at_10": p10, "note": "c = 0 plan: the curve has no inflection point (it falls steeply from the start, a harsh producer's risk)" if c == 0 else None}


def acceptance_probability(n: int, c: int, p: float, lot_size: int | None = None, hypergeometric: bool | None = None) -> float:
    """P_a(p); hypergeometric (type A) when requested, or by default for n/N > 0.1; otherwise binomial."""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0, 1]")
    if lot_size is not None and (hypergeometric if hypergeometric is not None else n / lot_size > 0.1):
        return float(stats.hypergeom.cdf(c, lot_size, round(lot_size * p), n))
    return float(_pa_binomial(c, n, p))


# ------------------------------------------------------------------ 100 AOQ / ATI

def aoq_aoql_ati(lot_size: int, n: int, c: int, p: float | None = None, policy: str = "replace", points: int = 101) -> dict:
    """Rectifying inspection. replace: AOQ = P_a p (N - n)/N; remove: AOQ = P_a p (N - n)/(N - n p - (1 - P_a) p (N - n)); ATI = n + (1 - P_a)(N - n).
    AOQL = max AOQ over p in [0, 1] (bounded scalar minimisation of -AOQ) and the p where it occurs. n >= N: AOQ = 0 (100 % inspection)."""
    for name, v in (("lot_size", lot_size), ("n", n), ("c", c)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v:
            raise BadArgument(f"{name} must be a whole number")
    if policy not in ("replace", "remove"):
        raise BadArgument("policy must be replace or remove")
    if lot_size < 1 or n < 1 or c < 0 or c >= n or n > lot_size:
        raise BadArgument("require 1 <= n <= N and 0 <= c < n (N and n positive whole numbers)")

    def pa(q):
        return float(_pa_binomial(c, n, q))

    def aoq(q):
        a = pa(q)
        if n >= lot_size:
            return 0.0
        if policy == "replace":
            return a * q * (lot_size - n) / lot_size
        den = lot_size - n * q - (1 - a) * q * (lot_size - n)
        return a * q * (lot_size - n) / den if den > 0 else 0.0

    def ati(q):
        return n + (1 - pa(q)) * (lot_size - n)
    grid = np.linspace(0, 1, 2001)
    vals = np.array([aoq(q) for q in grid])
    i = int(np.argmax(vals))
    lo, hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    aoql_method = "optimiser"
    try:
        r = optimize.minimize_scalar(lambda q: -aoq(q), bounds=(lo, hi), method="bounded", options={"xatol": 1e-10, "maxiter": 200})
        if not (math.isfinite(float(r.fun)) and math.isfinite(float(r.x))) or float(-r.fun) < float(vals[i]) - 1e-12:
            raise RuntimeError("optimiser result unusable")
        aoql, p_at = float(-r.fun), float(r.x)
    except Exception:                                  # the grid maximum is the fallback: flagged, never NaN
        aoql, p_at, aoql_method = float(vals[i]), float(grid[i]), "grid"
    out = {"aoql": aoql, "p_at_aoql": p_at, "aoql_method": aoql_method, "curve": [{"p": float(q), "pa": pa(float(q)), "aoq": aoq(float(q)), "ati": ati(float(q))}
                                                                  for q in np.linspace(0, 1, points)], "note": "inspection error is ignored"}
    if p is not None:
        if not (isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1):
            raise BadArgument("p must be in [0, 1]")
        out.update(pa=pa(p), aoq=aoq(p), ati=ati(p))
    return out


# ------------------------------------------------------------------ 101 variables plan

def plan_from_table(aql: str, code_letter: str) -> dict:
    """The plan {n, k} for an AQL and code letter; one that is not in the stored table -> BadArgument (400)."""
    table = load_variables_plan_table()
    plan = table.get(str(aql), {}).get(str(code_letter))
    if plan is None:
        raise BadArgument(f"AQL {aql!r} with code letter {code_letter!r} is not in the plan table (version {VARIABLES_PLAN_TABLE_VERSION})")
    return dict(plan)


def variables_sampling_plan(values, k: float, lsl: float | None = None, usl: float | None = None, n_plan: int | None = None, side: str | None = None) -> dict:
    """k-method with unknown sigma: Q_U = (USL - xbar)/s, Q_L = (xbar - LSL)/s; accept when each limit's Q >= k. n different from the plan's n ->
    ValueError; no limit -> PreconditionFailed 409. s = 0: accept only if all readings lie inside the limits (flagged)."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)):
        raise InsufficientData(len(np.atleast_1d(x)), 2)
    if n_plan is not None and len(x) != n_plan:
        raise BadArgument(f"the sample has {len(x)} readings but the plan needs {n_plan}")
    if side not in (None, "upper", "lower", "both"):
        raise BadArgument("side is upper, lower or both")
    if lsl is None and usl is None:
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    if (side in ("upper", "both") and usl is None) or (side in ("lower", "both") and lsl is None):
        raise PreconditionFailed("SPEC_REQUIRED", f"The {side} side is being tested but its specification limit is missing")
    if side == "upper":
        lsl = None
    elif side == "lower":
        usl = None
    n, mean, s = len(x), float(x.mean()), float(x.std(ddof=1))
    warns = []
    if s == 0:
        ok = bool(np.all(x <= usl) if usl is not None else True) and bool(np.all(x >= lsl) if lsl is not None else True)      # every reading inside the limits
        warns.append("ZERO_STANDARD_DEVIATION")
        return {"n": n, "mean": mean, "s": 0.0, "q_upper": None, "q_lower": None, "k": k, "decision": "accept" if ok else "reject", "limiting_side": None,
                "warnings": warns}
    qu = None if usl is None else (usl - mean) / s
    ql = None if lsl is None else (mean - lsl) / s
    qs = [(q, side) for q, side in ((qu, "upper"), (ql, "lower")) if q is not None]
    worst = min(qs, key=lambda t: t[0])
    return {"n": n, "mean": mean, "s": s, "q_upper": qu, "q_lower": ql, "k": k, "decision": "accept" if all(q >= k for q, _ in qs) else "reject",
            "limiting_side": worst[1], "warnings": warns}


# ISO 3951 / ANSI Z1.9 plan table: {aql: {code_letter: {"n": sample size, "k": acceptability constant}}}. The values have not been supplied yet, so the table is empty;
# only its structure is checked (validate_variables_plan_table) until the real table arrives.
VARIABLES_PLAN_TABLE_VERSION = "v0-empty"            # change the values => new version
VARIABLES_PLAN_TABLE = MappingProxyType({})          # read-only


def validate_variables_plan_table(table) -> None:
    """Structure check: AQL -> code letter -> {n: positive integer, k: positive number}. ValueError names the first offending entry."""
    from collections.abc import Mapping
    if not isinstance(table, Mapping):
        raise BadArgument("the plan table must be a mapping AQL -> code letter -> {n, k}")
    for aql, letters in table.items():
        if not isinstance(letters, dict):
            raise ValueError(f"AQL {aql!r}: expected a mapping of code letters")
        for letter, plan in letters.items():
            n, k = plan.get("n") if isinstance(plan, dict) else None, plan.get("k") if isinstance(plan, dict) else None
            if isinstance(n, bool) or not isinstance(n, int) or n < 2 or isinstance(k, bool) or not isinstance(k, (int, float)) or not k > 0:
                raise ValueError(f"AQL {aql!r}, code letter {letter!r}: needs n (integer >= 2) and k (> 0)")


def load_variables_plan_table() -> dict:
    """The stored plan table (validated). Empty until the ISO 3951 / Z1.9 values are supplied."""
    validate_variables_plan_table(VARIABLES_PLAN_TABLE)
    return VARIABLES_PLAN_TABLE


def variables_plan_design(p1: float, alpha: float, p2: float, beta: float, curve_points: int = 41) -> dict:
    """Design equations: k = (z_p2 z_a + z_p1 z_b)/(z_a + z_b), n = (1 + k^2/2)((z_a + z_b)/(z_p1 - z_p2))^2 rounded up, z_q = Phi^-1(1 - q).
    P_a(p) = P(T >= k sqrt(n)), T ~ noncentral t(n - 1, z_p sqrt(n)). Requires 0 < p1 < p2 < 1 and risks in (0, 0.5)."""
    if not (0 < p1 < p2 < 1) or not (0 < alpha < 0.5) or not (0 < beta < 0.5):
        raise BadArgument("require 0 < p1 < p2 < 1 and alpha, beta in (0, 0.5)")
    z = lambda q: float(stats.norm.isf(q))
    za, zb, z1, z2 = z(alpha), z(beta), z(p1), z(p2)
    k = (z2 * za + z1 * zb) / (za + zb)
    n_raw = (1 + k * k / 2) * ((za + zb) / (z1 - z2)) ** 2
    n = max(2, math.ceil(n_raw - 1e-9))

    def pa(p):
        return float(stats.nct.sf(k * math.sqrt(n), n - 1, z(p) * math.sqrt(n)))
    ps = np.linspace(max(1e-4, p1 / 4), min(0.5, p2 * 2), curve_points)
    return {"n": n, "n_raw": n_raw, "k": k, "pa_at_p1": pa(p1), "pa_at_p2": pa(p2), "oc_curve": [{"p": float(p), "pa": pa(float(p))} for p in ps]}


# ------------------------------------------------------------------ 102 SPRT

SPRT_DEFAULT_TRUNCATION_MULTIPLE = 3.0


def sequential_sampling_sprt(p0: float, p1: float, alpha: float, beta: float, truncation: int | None = None, truncation_multiple: float = SPRT_DEFAULT_TRUNCATION_MULTIPLE) -> dict:
    """Wald boundaries ln A = ln((1 - beta)/alpha), ln B = ln(beta/(1 - alpha)); defective adds ln(p1/p0), good ln((1 - p1)/(1 - p0)). Count form:
    accept d <= -h1 + s m, reject d >= h2 + s m. Wald's ASN at p0 / p1, the smallest all-good run that accepts and the fewest defectives
    that reject. Truncation m_max: the `truncation` given (a positive whole number) or, when absent, `truncation_multiple` (APP_CONFIG
    SPRT_TRUNCATION_MULTIPLE, default 3) x the fixed-sample size. p0 >= p1 or risks outside (0, 0.5) -> BadArgument."""
    if not (isinstance(p0, (int, float)) and isinstance(p1, (int, float)) and isinstance(alpha, (int, float)) and isinstance(beta, (int, float))) or \
            not all(math.isfinite(v) for v in (p0, p1, alpha, beta)) or not (0 < p0 < p1 < 1) or not (0 < alpha < 0.5) or not (0 < beta < 0.5):
        raise BadArgument("require 0 < p0 < p1 < 1 and alpha, beta in (0, 0.5)")
    if truncation is not None and (isinstance(truncation, bool) or int(truncation) != truncation or truncation < 1):
        raise BadArgument("the truncation limit must be a positive whole number")
    if not (math.isfinite(truncation_multiple) and truncation_multiple > 0):
        raise BadArgument("the truncation multiple must be positive")
    lnA, lnB = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
    g1, g2 = math.log(p1 / p0), math.log((1 - p0) / (1 - p1))
    h1, h2, s = -lnB / (g1 + g2), lnA / (g1 + g2), g2 / (g1 + g2)
    ez0 = p0 * g1 - (1 - p0) * g2
    ez1 = p1 * g1 - (1 - p1) * g2
    asn0 = ((1 - alpha) * lnB + alpha * lnA) / ez0
    asn1 = (beta * lnB + (1 - beta) * lnA) / ez1
    za, zb = stats.norm.isf(alpha), stats.norm.isf(beta)
    n_fixed = ((za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2
    return {"p0": p0, "p1": p1, "alpha": alpha, "beta": beta, "ln_a": lnA, "ln_b": lnB, "a": math.exp(lnA), "b": math.exp(lnB), "h1": h1, "h2": h2,
            "slope": s, "g_defective": g1, "g_good": -g2, "min_items_to_accept": math.ceil(-lnB / g2 - 1e-12), "min_defectives_to_reject": math.ceil(lnA / g1 - 1e-12),
            "asn_at_p0": asn0, "asn_at_p1": asn1, "n_fixed": n_fixed,
            "m_max": int(truncation) if truncation is not None else math.ceil(truncation_multiple * n_fixed),
            "truncation_source": "request" if truncation is not None else "config"}


def sprt_evaluate(design: dict, results) -> dict:
    """results: 0/1 per item in inspection order (1 = defective). Stops at the first decision (later items ignored, flagged); at m_max without a
    decision the nearer boundary decides and `truncated` is set."""
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v not in (0, 1) for v in results):
        raise BadArgument("results must be 0 (good) or 1 (defective)")
    r = [int(v) for v in results]
    g1, g0 = design["g_defective"], design["g_good"]
    lnA, lnB, mmax = design["ln_a"], design["ln_b"], design["m_max"]
    llr, d, path, state, at = 0.0, 0, [], "continue", None
    for m, v in enumerate(r, start=1):
        llr += g1 if v else g0
        d += v
        path.append({"m": m, "d": d, "llr": llr})
        if llr >= lnA:
            state, at = "reject", m
            break
        if llr <= lnB:
            state, at = "accept", m
            break
        if m >= mmax:
            state, at = ("reject" if (lnA - llr) < (llr - lnB) else "accept"), m
            break
    m = len(path)
    return {"m": m, "d": d, "llr": llr, "state": state, "decided_at_item": at, "path": path, "ignored_after_decision": max(0, len(r) - m) if at else 0,
            "truncated": bool(at and at >= mmax and (llr < lnA and llr > lnB))}


# ------------------------------------------------------------------ 103 Weibull

MTTF_NOTE = ("MTTF is the mean life of an item that is not repaired; it is the same as MTBF only for a renewal process (a repairable item restored to as good as new "
             "after every failure)")
WEIBULL_PLOT_R2_MIN = 0.95          # chosen default (not supplied): a lower probability-plot R^2 suggests mixed failure modes
WEIBULL_MAX_SECONDS = 30.0
WEIBULL_MAX_ITER = 200


def weibull_evaluate(beta: float, eta: float, t: float) -> dict:
    """R, F, hazard, MTTF = eta Gamma(1 + 1/beta), B10 and the median life. beta, eta <= 0 or t < 0 -> ValueError. t = 0 with beta < 1: hazard None."""
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (beta, eta, t)) or not (beta > 0 and eta > 0) or t < 0:
        raise BadArgument("beta and eta must be finite and above 0, and t finite and >= 0")
    r = math.exp(-((t / eta) ** beta))
    if t == 0 and beta < 1:
        h, note = None, "hazard is infinite at t = 0 for beta < 1"
    else:
        h, note = (beta / eta) * (t / eta) ** (beta - 1) if t > 0 or beta >= 1 else 0.0, None
        if t == 0 and beta > 1:
            h = 0.0
        if t == 0 and beta == 1:
            h = 1 / eta
    return {"reliability": r, "unreliability": 1 - r, "hazard": h, "mttf": eta * math.gamma(1 + 1 / beta), "b10": eta * (-math.log(0.9)) ** (1 / beta),
            "b50": eta * math.log(2) ** (1 / beta), "note": note, "mttf_note": MTTF_NOTE}


def _wb_loglik(beta, eta, f, s):
    if beta <= 0 or eta <= 0:
        return -math.inf
    z = (f / eta) ** beta
    return float(len(f) * (math.log(beta) - beta * math.log(eta)) + (beta - 1) * np.sum(np.log(f)) - np.sum(z) - np.sum((s / eta) ** beta))


def weibull_reliability(failures, suspensions=(), confidence: float = 0.95, max_seconds: float = WEIBULL_MAX_SECONDS) -> dict:
    """Two-parameter Weibull by maximum likelihood with right-censored units (profile: eta^beta = sum t^beta / r, root of the beta score), median-rank
    regression (Benard (i - 0.3)/(n + 0.4)) when fewer than 20 failures, and likelihood-ratio bounds on beta and eta. Fewer than 5 failures (or every
    unit suspended) -> InsufficientData (422); non-positive or non-finite times -> BadArgument (400). A search that does not converge, exceeds
    WEIBULL_MAX_ITER iterations or `max_seconds`, or gives a non-finite result -> OptimiserFailed (422, reason_code). plot_r2 is the R^2 of the
    median-rank probability plot: below WEIBULL_PLOT_R2_MIN `mixed_modes_suspected` advises a per-mode fit."""
    t0 = time.monotonic()
    f = np.asarray(failures, dtype="float64")
    s = np.asarray(suspensions, dtype="float64")
    if f.ndim != 1 or s.ndim != 1:
        raise BadArgument("failure and suspension times must be 1-D lists")
    if np.any(f <= 0) or np.any(s <= 0) or not np.all(np.isfinite(f)) or not np.all(np.isfinite(s)):
        raise BadArgument("times must be positive and finite (a zero or negative time is not a life)")
    if len(f) == 0 and len(s) > 0:
        raise InsufficientData(0, 5, "every unit is suspended: there is nothing to fit")
    if len(f) < 5:
        raise InsufficientData(len(f), 5, "at least 5 failures are required (all units suspended: no fit)")
    f0, s0 = f, s
    scale = float(max(f.max(), s.max() if len(s) else 0.0))
    f, s = f / scale, s / scale                       # fit on a unit scale: no overflow in t^beta
    allt = np.concatenate([f, s])
    r = len(f)

    def check_time():
        if time.monotonic() - t0 > max_seconds:
            raise OptimiserFailed("the Weibull search ran out of time", "TIMEOUT")

    def eta_of(b):
        return (np.sum(allt ** b) / r) ** (1 / b)

    def score(b):
        check_time()
        return np.sum(allt ** b * np.log(allt)) / np.sum(allt ** b) - 1 / b - np.mean(np.log(f))
    try:
        beta = float(optimize.brentq(score, 0.01, 200, maxiter=WEIBULL_MAX_ITER))
    except OptimiserFailed:
        raise
    except (ValueError, RuntimeError, FloatingPointError):
        raise OptimiserFailed("the shape parameter could not be found (the data may be degenerate, e.g. identical failure times)", "NO_CONVERGENCE") from None
    eta = float(eta_of(beta))
    if not (math.isfinite(beta) and math.isfinite(eta)):
        raise OptimiserFailed("the fit produced a non-finite parameter", "NON_FINITE")
    ll = _wb_loglik(beta, eta, f, s)
    cut = ll - stats.chi2.ppf(confidence, 1) / 2

    def prof_b(b):
        check_time()
        return _wb_loglik(b, eta_of(b), f, s) - cut

    def prof_e(e):
        check_time()
        res = optimize.minimize_scalar(lambda b: -_wb_loglik(b, e, f, s), bounds=(0.01, 200), method="bounded", options={"maxiter": WEIBULL_MAX_ITER})
        return -res.fun - cut

    def bounds(fun, mle, lo0, hi0):
        lo = optimize.brentq(fun, lo0, mle, maxiter=WEIBULL_MAX_ITER) if fun(lo0) < 0 else lo0
        hi = optimize.brentq(fun, mle, hi0, maxiter=WEIBULL_MAX_ITER) if fun(hi0) < 0 else hi0
        return float(lo), float(hi)
    try:
        b_lo, b_hi = bounds(prof_b, beta, max(0.01, beta / 10), beta * 10)
        e_lo, e_hi = bounds(prof_e, eta, eta / 10, eta * 10)
    except OptimiserFailed:
        raise
    except (ValueError, RuntimeError, FloatingPointError):
        raise OptimiserFailed("the confidence bounds did not converge", "NO_CONVERGENCE") from None
    eta, e_lo, e_hi = eta * scale, e_lo * scale, e_hi * scale
    f, s = f0, s0
    ll = _wb_loglik(beta, eta, f, s)
    out = {"n_failures": r, "n_suspensions": len(s), "beta": beta, "eta": eta, "loglik": ll, "beta_ci": [b_lo, b_hi], "eta_ci": [e_lo, e_hi], "method": "mle_censored",
           "median_rank_regression": None, "plot_r2": None, "mixed_modes_suspected": False, "advice": None,
           **weibull_evaluate(beta, eta, float(np.median(f)))}
    n_all = len(allt)
    ft = np.sort(f)
    order = np.argsort(np.concatenate([f, s]))
    isf = np.concatenate([np.ones(r), np.zeros(len(s))])[order]
    prev, ranks, remaining = 0.0, [], n_all
    for flag in isf:                                  # Johnson's adjusted ranks handle suspensions; with none this reduces to i
        if flag:
            inc = (n_all + 1 - prev) / (1 + remaining)
            prev += inc
            ranks.append(prev)
        remaining -= 1
    F = (np.array(ranks) - 0.3) / (n_all + 0.4)
    x, y = np.log(ft), np.log(-np.log(1 - F))
    if np.ptp(x) > 0:
        b_, a_ = np.polyfit(x, y, 1)
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        out["plot_r2"] = r2
        if r < 20:
            out["median_rank_regression"] = {"beta": float(b_), "eta": float(math.exp(-a_ / b_))}
        if r2 < WEIBULL_PLOT_R2_MIN:
            out["mixed_modes_suspected"] = True
            out["advice"] = "the probability plot is bent: the failures may come from more than one failure mode; fit each mode separately"
    return out


# ------------------------------------------------------------------ 104 MTBF / availability

def mtbf_and_availability(operating_h: float, failures: int, repair_h: float, confidence: float = 0.95) -> dict:
    """MTBF = operating hours / failures, MTTR = repair hours / failures, A = MTBF/(MTBF + MTTR), failure rate 1/MTBF. Zero failures: mtbf None and the
    lower bound T/(-ln alpha) (= 2T/chi2(1 - alpha; 2))."""
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (operating_h, repair_h, failures)) or operating_h < 0 or repair_h < 0 or failures < 0 or int(failures) != failures:
        raise BadArgument("operating time, repair time and failures must be finite, whole where counted, and >= 0")
    alpha = 1 - confidence
    if failures == 0:
        lower = operating_h / -math.log(alpha) if operating_h > 0 else None
        return {"failures": 0, "mtbf_h": None, "mtbf_lower_95_h": lower, "mttr_h": None, "availability": 1.0 if repair_h == 0 else operating_h / (operating_h + repair_h) if operating_h + repair_h > 0 else None,
                "failure_rate_per_h": None}
    mtbf, mttr = operating_h / failures, repair_h / failures
    return {"failures": int(failures), "mtbf_h": mtbf, "mtbf_lower_95_h": None, "mttr_h": mttr, "availability": mtbf / (mtbf + mttr) if mtbf + mttr > 0 else None,
            "failure_rate_per_h": 1 / mtbf if mtbf > 0 else None}


def merge_intervals(intervals):
    """Union of (start, end) intervals (overlaps merged); returns sorted disjoint intervals."""
    out = []
    for a, b in sorted((a, b) for a, b in intervals if b > a):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ------------------------------------------------------------------ 105 OEE

def _oee_row(planned_min, run_min, total, good, ideal):
    if not all(math.isfinite(v) for v in (planned_min, run_min, total, good, ideal)):
        raise BadArgument("times and counts must be finite numbers")
    if min(planned_min, total, good, run_min, ideal) < 0:
        raise BadArgument("times and counts may not be negative")
    if planned_min == 0:
        raise InsufficientData(0, 1, "planned production time must be above 0")
    if ideal == 0:
        raise PreconditionFailed("CYCLE_TIME_REQUIRED", "The ideal cycle time is missing or zero: performance cannot be computed")
    if good > total or run_min > planned_min:
        raise BadArgument("require good <= total and run time <= planned time")
    a = run_min / planned_min
    p_unc = None if run_min == 0 else ideal * total / run_min
    p = None if p_unc is None else min(1.0, p_unc)
    q = None if total == 0 else good / total
    oee = 0.0 if total == 0 or p is None else a * p * q
    return {"planned_min": planned_min, "run_min": run_min, "total_count": total, "good_count": good, "availability": a, "performance": p,
            "performance_uncapped": p_unc, "quality": q, "oee": oee, "performance_capped": bool(p_unc is not None and p_unc > 1),
            "_ideal_total": ideal * total}


def oee(rows) -> dict:
    """rows: dicts planned_min, run_min, total_count, good_count, ideal_cycle_min (+ optional key). A = run/planned, P = ideal x total / run (capped at
    1 for the product, uncapped reported), Q = good/total. Totals are computed from summed numerators and denominators, never by averaging
    percentages. Losses (minutes): availability = planned - run, performance = run - ideal x total, quality = ideal x (total - good).
    planned <= 0 -> InsufficientData (422); good > total -> ValueError."""
    if not rows:
        raise InsufficientData(0, 1)
    out, S = [], {"planned_min": 0.0, "run_min": 0.0, "total_count": 0.0, "good_count": 0.0, "ideal": 0.0}
    for i, r in enumerate(rows):
        if r.get("ideal_cycle_min") is None:
            raise PreconditionFailed("CYCLE_TIME_REQUIRED", "The ideal cycle time is missing: performance cannot be computed")
        cf, ct, sf, st = r.get("count_from"), r.get("count_to"), r.get("stops_from"), r.get("stops_to")
        if any(v is not None for v in (cf, ct, sf, st)) and (cf != sf or ct != st):
            raise BadArgument(f"row {i + 1}: the counts and the stops must share the same period boundaries (shift cut-off): the windows do not match")
        d = _oee_row(float(r["planned_min"]), float(r["run_min"]), float(r["total_count"]), float(r["good_count"]), float(r["ideal_cycle_min"]))
        d["key"] = str(r.get("key", i + 1))
        d["_ideal_total"] = float(r["ideal_cycle_min"]) * float(r["total_count"])
        out.append(d)
        for k in ("planned_min", "run_min", "total_count", "good_count"):
            S[k] += d[k]
        S["ideal"] += d["_ideal_total"]
    a = S["run_min"] / S["planned_min"]
    pu = None if S["run_min"] == 0 else S["ideal"] / S["run_min"]
    p = None if pu is None else min(1.0, pu)
    q = None if S["total_count"] == 0 else S["good_count"] / S["total_count"]
    tot = {"planned_min": S["planned_min"], "run_min": S["run_min"], "total_count": S["total_count"], "good_count": S["good_count"], "availability": a,
           "performance": p, "performance_uncapped": pu, "quality": q, "oee": 0.0 if q is None or p is None else a * p * q,
           "performance_capped": bool(pu is not None and pu > 1)}
    good_ideal = sum(float(r["ideal_cycle_min"]) * float(r["good_count"]) for r in rows)
    losses = {"availability_min": S["planned_min"] - S["run_min"], "performance_min": S["run_min"] - S["ideal"], "quality_min": S["ideal"] - good_ideal}
    for d in out:
        d.pop("_ideal_total")
    return {"rows": out, "totals": tot, "losses": losses}


# ------------------------------------------------------------------ 106 COPQ

COPQ_DEFAULT_MAX_AMOUNT = 1e12          # chosen default (not supplied); APP_CONFIG.COPQ_MAX_AMOUNT overrides


def cost_of_poor_quality(entries, sales: dict | None = None, includes_appraisal: bool = False, max_amount: float = COPQ_DEFAULT_MAX_AMOUNT) -> dict:
    """entries: {period, category in prevention|appraisal|internal_failure|external_failure, amount, currency}. COPQ = internal + external failure
    (+ appraisal when `includes_appraisal`), COQ = all four. Negative amounts (credits) are kept. Mixed currencies -> PreconditionFailed 409.
    Missing categories show 0 and are listed in not_recorded. sales: {period: amount} for COPQ % of sales."""
    cats = ("prevention", "appraisal", "internal_failure", "external_failure")
    if not entries:
        return {"rows": [], "currency": None, "copq_definition": _copq_def(includes_appraisal), "empty": True, "copq": 0.0, "coq": 0.0,
                "prevention": 0.0, "appraisal": 0.0, "internal_failure": 0.0, "external_failure": 0.0, "not_recorded": list(cats)}
    cur = {e.get("currency") for e in entries}
    if len(cur) > 1:
        raise PreconditionFailed("MIXED_CURRENCIES", f"Entries use several currencies {sorted(map(str, cur))}; no exchange rates are available")
    by: dict[str, dict[str, float]] = {}
    seen: dict[str, set] = {}
    for e in entries:
        if e["category"] not in cats:
            raise BadArgument(f"unknown category {e['category']!r}")
        a = e["amount"]
        if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or abs(a) > max_amount:
            raise BadArgument(f"amounts must be finite and at most {max_amount:g} in size (got {str(a)[:20]})")
        d = by.setdefault(str(e["period"]), {c: 0.0 for c in cats})
        d[e["category"]] += float(e["amount"])
        seen.setdefault(str(e["period"]), set()).add(e["category"])
    rows = []
    for period in sorted(by):
        d = by[period]
        copq = d["internal_failure"] + d["external_failure"] + (d["appraisal"] if includes_appraisal else 0.0)
        coq = sum(d.values())
        sl = None if not sales else sales.get(period)
        rows.append({"period": period, **d, "copq": copq, "coq": coq, "copq_pct_sales": None if not sl else 100 * copq / sl,
                     "coq_pct_sales": None if not sl else 100 * coq / sl, "not_recorded": [c for c in cats if c not in seen[period]]})
    return {"rows": rows, "currency": next(iter(cur)), "copq_definition": _copq_def(includes_appraisal), "empty": False}


def _copq_def(inc: bool) -> str:
    return "COPQ = internal failure + external failure" + (" + appraisal" if inc else "") + "; COQ = prevention + appraisal + internal failure + external failure"


# ------------------------------------------------------------------ 107 factorial effects

def _full_factorial_terms(k: int, names):
    terms = []
    for r in range(1, k + 1):
        for comb in itertools.combinations(range(k), r):
            terms.append(("".join(names[i] for i in comb), comb))
    return terms


FACTOR_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,19}$")


def factorial_effects(levels, responses, names=None, centre=None, alpha: float = 0.05) -> dict:
    """2^k full factorial or a regular 2^(k-p) fraction. levels: runs x k matrix of -1/+1 (exactly two levels per factor), responses: replicate lists
    per run (replicate counts may differ). effect = contrast . ybar / (N/2); coefficient = effect/2. Replicated: s^2 pooled within runs, se =
    sqrt(4 s^2 sum(1/n_i) / N^2), t with sum(n_i - 1) df; unreplicated: Lenth's pseudo standard error (method 'lenth', significance |t_PSE| >
    t(1 - alpha/2; m/3), no t-tests and no p-values). A missing or repeated run (not a regular fraction) -> InsufficientData 422. For a fraction the
    estimated effects are alias groups, named in `aliases` ({label: [every term in the group]}); `design` says full or fractional. Factor names must be
    unique identifiers (letter first; letters, digits, '_'; at most 20), otherwise BadArgument. Non-finite responses -> BadArgument (the service
    drops and counts them first). centre: replicate responses at the centre point, reported as a separate curvature check."""
    L = np.asarray(levels, dtype="float64")
    if L.ndim != 2 or L.size == 0 or not np.all(np.isin(L, (-1.0, 1.0))):
        raise BadArgument("levels must be a runs x factors matrix with exactly two levels per factor, coded -1 and +1")
    n_runs, k = L.shape
    names = [str(n) for n in names] if names else [chr(65 + i) for i in range(k)]
    if len(names) != k:
        raise BadArgument("one name per factor")
    if len(set(names)) != k or any(not FACTOR_NAME_RE.match(n) for n in names):
        raise BadArgument("factor names must be unique identifiers (a letter first, then letters, digits or '_'; at most 20 characters)")
    combos = {tuple(row) for row in L}
    full = len(combos) == 2 ** k and n_runs == 2 ** k
    if not full:
        regular = (n_runs < 2 ** k and n_runs >= k + 1 and (n_runs & (n_runs - 1)) == 0 and len(combos) == n_runs and np.allclose(L.T @ L, n_runs * np.eye(k)))
        if not regular:
            raise InsufficientData(len(combos), 2 ** k, "a run is missing or repeated: effects are not orthogonal (use the regression endpoint)")
    ys = []
    for r in responses:
        a = np.asarray(r, dtype="float64")
        if a.ndim != 1 or not np.all(np.isfinite(a)):
            raise BadArgument("responses must be finite numbers")
        ys.append(a)
    if len(ys) != n_runs or any(len(y) < 1 for y in ys):
        raise InsufficientData(len(ys), n_runs, "every run needs at least one response")
    ni = np.array([len(y) for y in ys], dtype="float64")
    ybar = np.array([y.mean() for y in ys])
    N = n_runs
    # alias groups: terms with the same (sign-normalised) contrast column are estimated together; the identity column belongs to the mean
    groups: dict[tuple, list[str]] = {}
    reps: dict[tuple, tuple] = {}
    for term, comb in _full_factorial_terms(k, names):
        col = np.prod(L[:, list(comb)], axis=1)
        key = tuple((col * col[0]).astype(int))
        if all(v == 1 for v in key):
            continue
        groups.setdefault(key, []).append(term)
        reps.setdefault(key, comb)
    effects = []
    for key, terms in groups.items():
        col = np.prod(L[:, list(reps[key])], axis=1)
        effects.append((terms[0], float(col @ ybar / (N / 2)), terms))
    aliases = None if full else {t[0]: t for _, _, t in effects if len(t) > 1}
    res = {"n_runs": n_runs, "replicates": int(ni.max()), "grand_mean": float(ybar.mean()), "aliases": aliases, "design": "full" if full else "fractional"}
    if np.any(ni > 1):
        df = int(np.sum(ni - 1))
        s2 = float(sum(np.sum((y - y.mean()) ** 2) for y in ys) / df)
        se = math.sqrt(4 * s2 * float(np.sum(1 / ni)) / (N * N))
        out = []
        for term, e, _ in effects:
            t = None if se == 0 else e / se
            p = None if t is None else float(2 * stats.t.sf(abs(t), df))
            out.append({"term": term, "effect": e, "coefficient": e / 2, "std_error": se, "t": t, "p_value": p, "significant": bool(p is not None and p < alpha),
                        "method": "replicate_t"})
        res.update(error_variance=s2, error_df=df)
    else:
        absd = np.abs([e for _, e, _ in effects])
        s0 = 1.5 * float(np.median(absd))
        pse = 1.5 * float(np.median(absd[absd < 2.5 * s0])) if np.any(absd < 2.5 * s0) else s0
        m = len(effects)
        df = m / 3
        crit = float(stats.t.ppf(1 - alpha / 2, df))
        out = []
        for term, e, _ in effects:
            t = None if pse == 0 else e / pse
            out.append({"term": term, "effect": e, "coefficient": e / 2, "std_error": pse, "t": t, "p_value": None,
                        "significant": bool(t is not None and abs(t) > crit), "method": "lenth"})
        res.update(pse=pse, lenth_df=df, note="unreplicated: Lenth's pseudo standard error is used (method lenth): no replicate t-tests and no p-values")
    res["effects"] = out
    if centre is not None:
        c = np.asarray(centre, dtype="float64")
        if c.ndim != 1 or not np.all(np.isfinite(c)) or len(c) == 0:
            raise BadArgument("centre responses must be a non-empty list of finite numbers")
        curv = float(ybar.mean() - c.mean())
        cd = {"curvature": curv, "n_centre": len(c), "t": None, "p_value": None}
        if len(c) >= 2 and c.std(ddof=1) > 0:
            se_c = float(c.std(ddof=1) * math.sqrt(1 / n_runs + 1 / len(c)))
            cd["t"] = curv / se_c
            cd["p_value"] = float(2 * stats.t.sf(abs(cd["t"]), len(c) - 1))
        res["curvature"] = cd
    return res


# ------------------------------------------------------------------ 108 response surface

def response_surface_model(X, y, centre=None, half_range=None, alpha: float = 0.05) -> dict:
    """Second-order model in coded units: y = b0 + sum b_i x_i + sum b_ii x_i^2 + sum b_ij x_i x_j by least squares (QR / lstsq). Stationary point
    x* = -1/2 B^-1 b, y* = b0 + 1/2 x*' b, nature from the eigenvalues of B (all negative maximum, all positive minimum, else saddle). B singular ->
    stationary point None with the steepest-ascent direction. Saturated fit -> no standard errors (flagged). Lack-of-fit F test when X rows repeat.
    Fewer points than terms -> InsufficientData. inside_region: |x*| <= the largest design radius."""
    A = np.atleast_2d(np.asarray(X, dtype="float64"))
    if A.shape[0] == 1 and np.asarray(X).ndim == 1:
        A = A.T
    yv = np.asarray(y, dtype="float64")
    n, k = A.shape
    if len(yv) != n:
        raise BadArgument("X and y need the same number of rows")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(yv))):
        raise BadArgument("X and y must be finite")
    if half_range is not None:
        hr = np.asarray(half_range, dtype="float64")
        if hr.shape != (k,) or not np.all(np.isfinite(hr)) or np.any(hr <= 0):
            raise BadArgument("every factor needs a half-range above 0 (a zero half-range cannot convert coded units)")
    names = [f"x{i + 1}" for i in range(k)]
    cols, terms = [np.ones(n)], ["intercept"]
    for i in range(k):
        cols.append(A[:, i])
        terms.append(names[i])
    for i in range(k):
        cols.append(A[:, i] ** 2)
        terms.append(f"{names[i]}^2")
    for i, j in itertools.combinations(range(k), 2):
        cols.append(A[:, i] * A[:, j])
        terms.append(f"{names[i]}*{names[j]}")
    D = np.column_stack(cols)
    pcount = D.shape[1]
    if n < pcount:
        raise InsufficientData(n, pcount, "fewer design points than model terms")
    beta, *_ = np.linalg.lstsq(D, yv, rcond=None)
    res = yv - D @ beta
    sse, sst = float(res @ res), float(np.sum((yv - yv.mean()) ** 2))
    df = n - pcount
    saturated = df == 0
    se = p = [None] * pcount
    if not saturated:
        P = np.linalg.pinv(D)                          # least-squares solver form: (D'D)^+ = P P', no D'D is formed or inverted
        se = np.sqrt((sse / df) * np.sum(P ** 2, axis=1))
        p = [None if s_ == 0 else float(2 * stats.t.sf(abs(b / s_), df)) for b, s_ in zip(beta, se)]
    coefs = [{"term": t, "estimate": float(b), "std_error": None if s_ is None else float(s_), "p_value": p_} for t, b, s_, p_ in zip(terms, beta, se, p)]
    b0, b = float(beta[0]), beta[1:1 + k]
    B = np.zeros((k, k))
    for i in range(k):
        B[i, i] = beta[1 + k + i]
    idx = 1 + 2 * k
    for i, j in itertools.combinations(range(k), 2):
        B[i, j] = B[j, i] = beta[idx] / 2
        idx += 1
    eig = np.linalg.eigvalsh(B)
    out = {"coefficients": coefs, "r_squared": 1 - sse / sst if sst > 0 else None,
           "adj_r_squared": None if saturated or sst == 0 else 1 - (sse / df) / (sst / (n - 1)), "saturated": saturated, "eigenvalues": [float(v) for v in eig],
           "lack_of_fit_p": None}
    if np.linalg.matrix_rank(B, tol=1e-10) < k:
        out.update(stationary_point_coded=None, stationary_point_natural=None, predicted_at_stationary=None, nature=None, inside_region=None, extrapolation=None,
                   steepest_ascent=(b / np.linalg.norm(b)).tolist() if np.linalg.norm(b) > 0 else None,
                   note="B is singular: no stationary point; direction of steepest ascent given")
    else:
        xs = -0.5 * np.linalg.solve(B, b)
        nature = "maximum" if np.all(eig < 0) else "minimum" if np.all(eig > 0) else "saddle"
        radius = float(np.max(np.linalg.norm(A, axis=1)))
        out.update(stationary_point_coded=[float(v) for v in xs], predicted_at_stationary=float(b0 + 0.5 * xs @ b), nature=nature,
                   inside_region=bool(np.linalg.norm(xs) <= radius + 1e-12), extrapolation=bool(np.linalg.norm(xs) > radius + 1e-12), steepest_ascent=None,
                   note=None if np.linalg.norm(xs) <= radius + 1e-12 else "the stationary point lies outside the design region: extrapolation, confirm with extra runs",
                   stationary_point_natural=None if centre is None else [float(c + h * v) for c, h, v in zip(centre, half_range or [1.0] * k, xs)])
    rows = {tuple(r) for r in A.round(12)}
    if len(rows) < n and not saturated:
        groups: dict[tuple, list] = {}
        for r_, yy in zip(map(tuple, A.round(12)), yv):
            groups.setdefault(r_, []).append(yy)
        ss_pe = sum(float(np.sum((np.array(g) - np.mean(g)) ** 2)) for g in groups.values())
        df_pe = n - len(groups)
        df_lof = len(groups) - pcount
        if df_pe > 0 and df_lof > 0 and ss_pe > 0:
            f = ((sse - ss_pe) / df_lof) / (ss_pe / df_pe)
            out["lack_of_fit_p"] = float(stats.f.sf(f, df_lof, df_pe))
    return out


# ------------------------------------------------------------------ 109 Taguchi S/N

def taguchi_signal_to_noise_ratio(values, kind: str, target: float | None = None) -> dict:
    """Per-run S/N in dB. larger: -10 log10(mean 1/y^2) (a zero reading -> None, ZERO_RESPONSE; negative -> ValueError); smaller: -10 log10(mean y^2)
    (all zero -> None); nominal: 10 log10(ybar^2/s^2) (s = 0 -> None, ZERO_VARIANCE; one replicate -> InsufficientData); nominal_target: -10
    log10(mean (y - T)^2) (needs a target)."""
    y = np.asarray(values, dtype="float64")
    if y.ndim != 1 or len(y) == 0 or not np.all(np.isfinite(y)):
        raise BadArgument("values must be a non-empty finite 1-D sequence")
    base = {"n": len(y), "mean": float(y.mean()), "s": float(y.std(ddof=1)) if len(y) > 1 else None, "type": kind}      # the type used is echoed
    if kind == "larger":
        if np.any(y < 0):
            raise BadArgument("larger-is-better needs non-negative responses")
        if np.any(y == 0):
            return {**base, "sn_db": None, "reason": "ZERO_RESPONSE"}
        return {**base, "sn_db": float(-10 * math.log10(np.mean(1 / y ** 2))), "reason": None}
    if kind == "smaller":
        m = float(np.mean(y ** 2))
        return {**base, "sn_db": None if m == 0 else float(-10 * math.log10(m)), "reason": "PERFECT_RESULT" if m == 0 else None}
    if kind == "nominal":
        if len(y) < 2:
            raise InsufficientData(len(y), 2)
        if base["s"] == 0:
            return {**base, "sn_db": None, "reason": "ZERO_VARIANCE", "note": "no variation observed"}
        if y.mean() == 0:
            return {**base, "sn_db": None, "reason": "ZERO_MEAN"}
        return {**base, "sn_db": float(10 * math.log10(y.mean() ** 2 / base["s"] ** 2)), "reason": None}
    if kind == "nominal_target":
        if target is None:
            raise BadArgument("nominal_target needs a target")
        m = float(np.mean((y - target) ** 2))
        return {**base, "sn_db": None if m == 0 else float(-10 * math.log10(m)), "reason": "PERFECT_RESULT" if m == 0 else None}
    raise BadArgument("type must be larger, smaller, nominal or nominal_target")


def signal_to_noise_effects(levels, sn_values, names=None) -> dict:
    """Mean S/N per factor level over the runs with a defined S/N, and the best (highest) level of each factor."""
    L = np.asarray(levels)
    sn = np.asarray([np.nan if v is None else v for v in sn_values], dtype="float64")
    k = L.shape[1]
    names = list(names) if names else [chr(65 + i) for i in range(k)]
    eff, best = [], {}
    for j in range(k):
        for lv in sorted(set(L[:, j].tolist())):
            m = sn[(L[:, j] == lv) & ~np.isnan(sn)]
            eff.append({"factor": names[j], "level": lv, "mean_sn": None if len(m) == 0 else float(m.mean())})
        cand = [e for e in eff if e["factor"] == names[j] and e["mean_sn"] is not None]
        if cand:
            best[names[j]] = max(cand, key=lambda e: e["mean_sn"])["level"]
    return {"factor_effects": eff, "best_levels": best}


# The SPC logic sheet places its guard-rail functions here; they live in app/spc/logic.py.
from app.spc.logic import *  # noqa: E402,F401,F403


# ------------------------------------------------------------------ attribute sampling plan from AQL / LTPD

class NoPlanFound(AppError):          # 422 with the closest plan
    status_code = 422
    code = "NO_PLAN_FOUND"


def sampling_plan_search(aql: float, ltpd: float, alpha: float = 0.05, beta: float = 0.10, lot_size: int | None = None, max_n: int = 2000, hypergeometric: bool | None = None) -> dict:
    """Smallest single sampling plan (n, c) with P_a(AQL) >= 1 - alpha and P_a(LTPD) <= beta (binomial; hypergeometric when a lot size is given and n / N > 0.1).
    For each n the smallest c that protects the producer is taken (it also minimises the consumer's risk). AQL, LTPD, alpha, beta must lie in (0, 1) and AQL < LTPD
    (BadArgument -> 400). When no plan with n <= max_n (or <= N) meets both, NoPlanFound (422) carries the closest plan and its risks."""
    for name, v in (("aql", aql), ("ltpd", ltpd), ("alpha", alpha), ("beta", beta)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v < 1:
            raise BadArgument(f"{name} must be a finite number strictly between 0 and 1")
    if not aql < ltpd:
        raise BadArgument("AQL must be below LTPD")
    if isinstance(max_n, bool) or int(max_n) != max_n or max_n < 2 or max_n > 100000:
        raise BadArgument("max_n must be a whole number from 2 to 100 000")
    if lot_size is not None and (isinstance(lot_size, bool) or int(lot_size) != lot_size or lot_size < 2):
        raise BadArgument("lot_size must be a whole number of at least 2")
    top = int(min(max_n, lot_size or max_n))

    def pa(n, c, p):
        if lot_size is not None and (hypergeometric if hypergeometric is not None else n / lot_size > 0.1):
            return float(stats.hypergeom.cdf(c, lot_size, round(lot_size * p), n))
        return float(stats.binom.cdf(c, n, p))
    best, best_gap = None, math.inf
    for n in range(1, top + 1):
        c = int(stats.binom.ppf(1 - alpha, n, aql)) if lot_size is None or n / lot_size <= 0.1 else 0
        while c > 0 and pa(n, c - 1, aql) >= 1 - alpha:
            c -= 1
        while c < n and pa(n, c, aql) < 1 - alpha:
            c += 1
        if c >= n:
            continue
        p1, p2 = pa(n, c, aql), pa(n, c, ltpd)
        gap = max(0.0, (1 - alpha) - p1) + max(0.0, p2 - beta)
        if gap < best_gap - 1e-15:
            best, best_gap = (n, c, p1, p2), gap
        if gap == 0:
            break
    if best is None:
        raise NoPlanFound("no plan with c < n exists within the limit", reason_code="NO_PLAN")
    n, c, p1, p2 = best
    out = {"n": n, "c": c, "pa_at_aql": p1, "pa_at_ltpd": p2, "producer_risk": 1 - p1, "consumer_risk": p2, "model": "hypergeometric" if (lot_size is not None and n / lot_size > 0.1) else "binomial",
           "meets_conditions": best_gap == 0, "max_n": top}
    if best_gap > 0:
        raise NoPlanFound(f"no plan with n <= {top} meets both risks: the closest has n = {n}, c = {c}", closest_plan=out)
    return out


# ------------------------------------------------------------------ full two-level design (seeded run order)

DOE_MAX_FACTORS_DEFAULT = 6               # chosen default (not supplied): 2^6 = 64 runs; APP_CONFIG.DOE_MAX_FACTORS overrides


def full_two_level_design(factors, replicates: int = 1, centre_points: int = 0, seed: int = 12345, randomise: bool = True, max_factors: int = DOE_MAX_FACTORS_DEFAULT) -> dict:
    """The full 2^k factorial in standard order (first factor changes fastest) with `replicates` copies, optional centre points (coded 0), and a run order randomised
    with a fixed numpy seed (stored in the result: the same seed gives the same order). Factor names are unique identifiers (letter first, letters / digits / '_', at
    most 20 characters); 2 to max_factors factors (BadArgument -> 400). Fractional designs are not available until their generators are supplied."""
    names = [str(f) for f in factors]
    if len(names) < 2 or len(names) > max_factors:
        raise BadArgument(f"a design needs 2 to {max_factors} factors ({len(names)} given)")
    if len(set(names)) != len(names) or any(not FACTOR_NAME_RE.match(n) for n in names):
        raise BadArgument("factor names must be unique identifiers (a letter first, then letters, digits or '_'; at most 20 characters)")
    for name, v, lo, hi in (("replicates", replicates, 1, 20), ("centre_points", centre_points, 0, 20)):
        if isinstance(v, bool) or int(v) != v or not lo <= v <= hi:
            raise BadArgument(f"{name} must be a whole number from {lo} to {hi}")
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2 ** 32:
        raise BadArgument("seed must be a whole number from 0 to 2^32 - 1")
    k = len(names)
    base = [[(-1 if (i >> j) & 1 == 0 else 1) for j in range(k)] for i in range(2 ** k)]
    runs = [{"standard_order": i + 1, "replicate": r + 1, "is_centre": False, "levels": dict(zip(names, row))} for r in range(int(replicates)) for i, row in enumerate(base)]
    runs += [{"standard_order": None, "replicate": None, "is_centre": True, "levels": {n: 0 for n in names}} for _ in range(int(centre_points))]
    order = list(range(len(runs)))
    if randomise:
        order = [int(i) for i in np.random.default_rng(int(seed)).permutation(len(runs))]
    ordered = [{"run_no": pos + 1, **runs[i]} for pos, i in enumerate(order)]
    return {"factors": names, "n_runs": len(ordered), "replicates": int(replicates), "centre_points": int(centre_points), "randomised": bool(randomise), "seed": int(seed),
            "design": "full_two_level", "runs": ordered,
            "notes": ["randomised run order: run in the order given", "confirmation runs are needed afterwards", "fractional designs are not available yet (generators not supplied)"]}
