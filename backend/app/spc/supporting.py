# Describe this file: the maths for sampling plans, reliability, plant measures and designed experiments, with no database use.
"""Sampling plans, reliability, plant metrics and designed experiments (float64, no I/O)."""
# Let type hints be stored as plain text so newer type-hint styles work everywhere.
from __future__ import annotations

# Import itertools to build combinations of factors.
import itertools
# Import math for logarithms, square roots and checking numbers.
import math
# Import re for matching text patterns such as factor names.
import re

# Import numpy for fast number-array work.
import numpy as np
# Import scipy's optimisation and statistics tools.
from scipy import optimize, stats

# Import time to stop long searches after a time limit.
import time
# Import a read-only dictionary type for the plan table.
from types import MappingProxyType

# Import the error types this file raises for bad input or failed searches.
from app.errors import AppError, BadArgument, InsufficientData, OptimiserFailed, PreconditionFailed


# ------------------------------------------------------------------ 99 OC curve

# Define a helper that gives the chance of accepting a lot under the binomial model.
def _pa_binomial(c: int, n: int, p):
    # Return the chance that the number of defectives is at most c.
    return stats.binom.cdf(c, n, p)


# Set the largest number of points allowed on an operating-characteristic curve.
OC_MAX_POINTS = 2000


# Define a function that works out the operating-characteristic (OC) curve of a sampling plan.
def oc_curve(n: int, c: int, lot_size: int | None = None, p_max: float | None = None, points: int = 101, hypergeometric: bool | None = None) -> dict:
    # Explain the plan: accept when defectives are at most c, binomial or hypergeometric model.
    """Operating characteristic of the single sampling plan (n, c): accept when defectives d <= c. Binomial (type B) by default;
    hypergeometric (type A, D = round(N p)) when a lot size is given and n/N > 0.1 (stated in `model`). c >= n, n > N, n < 1 or c < 0 ->
    ValueError. Summary points p at P_a = 0.95 / 0.50 / 0.10."""
    # Loop over the numeric inputs with their names.
    for name, v in (("n", n), ("c", c), ("lot_size", lot_size), ("p_max", p_max), ("points", points)):
        # Check whether the input is given but is not a finite number.
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            # If so, stop with an error naming the input.
            raise BadArgument(f"{name} must be a finite number")
    # Check whether n, c or the lot size is not a valid whole number.
    if n < 1 or c < 0 or int(n) != n or int(c) != c or (lot_size is not None and int(lot_size) != lot_size):
        # If so, stop with an error.
        raise BadArgument("n, c and the lot size must be whole numbers with n >= 1 and c >= 0")
    # Check whether the number of curve points is outside the allowed range.
    if not 2 <= points <= OC_MAX_POINTS:
        # If so, stop with an error.
        raise BadArgument(f"the curve grid is capped at {OC_MAX_POINTS} points (2 or more)")
    # Check whether c is at least n, which would accept every lot.
    if c >= n:
        # If so, stop with an error, because the plan is meaningless.
        raise BadArgument("c >= n accepts every lot: the plan is meaningless")
    # Check whether the sample is bigger than the lot.
    if lot_size is not None and n > lot_size:
        # If so, stop with an error.
        raise BadArgument("the sample cannot exceed the lot size")
    # Decide whether to use the hypergeometric model: only when a lot size is given and the sample is more than 10 % of the lot.
    hyper = lot_size is not None and (hypergeometric if hypergeometric is not None else n / lot_size > 0.1)
    # Check whether the largest defect rate is given but is not in (0, 1].
    if p_max is not None and not 0 < p_max <= 1:
        # If so, stop with an error.
        raise BadArgument("p_max must be in (0, 1]")

    # Define a helper that gives the chance of accepting a lot at defect rate p.
    def pa(p):
        # Check whether the hypergeometric model is used.
        if hyper:
            # If so, return the chance from the hypergeometric distribution.
            return float(stats.hypergeom.cdf(c, lot_size, round(lot_size * p), n))
        # Otherwise, return the chance from the binomial distribution.
        return float(_pa_binomial(c, n, p))

    # Define a helper that finds the defect rate at which the chance of accepting equals a target.
    def p_at(target):
        # Check whether the hypergeometric model is used.
        if hyper:
            # If so, list every possible number of defectives in the lot.
            ds = np.arange(0, lot_size + 1)
            # Work out the chance of accepting for each.
            vals = stats.hypergeom.cdf(c, lot_size, ds, n)
            # Find the first one at or below the target.
            idx = int(np.argmax(vals <= target))
            # Return that as a fraction of the lot.
            return float(idx / lot_size)
        # Otherwise, search for the defect rate where the chance equals the target.
        return float(optimize.brentq(lambda p: pa(p) - target, 1e-12, 1 - 1e-12))
    # Find the defect rates for 95 %, 50 % and 10 % chance of acceptance.
    p95, p50, p10 = p_at(0.95), p_at(0.50), p_at(0.10)
    # Choose the largest rate to draw on the curve.
    top = p_max if p_max else min(1.0, max(3 * p10, 0.05))
    # Make an evenly spaced list of defect rates for the curve.
    ps = np.linspace(0.0, top, points)
    # Return the model name, the curve points and the rate at 95 % acceptance.
    return {"model": "hypergeometric" if hyper else "binomial", "curve": [{"p": float(p), "pa": pa(float(p))} for p in ps], "p_at_95": p95,
            # Add the rates at 50 % and 10 % acceptance and a note for the c = 0 case.
            "p_at_50": p50, "p_at_10": p10, "note": "c = 0 plan: the curve has no inflection point (it falls steeply from the start, a harsh producer's risk)" if c == 0 else None}


# Define a function that gives the chance of accepting a lot at one defect rate.
def acceptance_probability(n: int, c: int, p: float, lot_size: int | None = None, hypergeometric: bool | None = None) -> float:
    # Explain which model is used.
    """P_a(p); hypergeometric (type A) when requested, or by default for n/N > 0.1; otherwise binomial."""
    # Check whether the defect rate is outside 0 to 1.
    if not 0 <= p <= 1:
        # If so, stop with an error.
        raise ValueError("p must be in [0, 1]")
    # Check whether the hypergeometric model should be used.
    if lot_size is not None and (hypergeometric if hypergeometric is not None else n / lot_size > 0.1):
        # If so, return the hypergeometric chance.
        return float(stats.hypergeom.cdf(c, lot_size, round(lot_size * p), n))
    # Otherwise, return the binomial chance.
    return float(_pa_binomial(c, n, p))


# ------------------------------------------------------------------ 100 AOQ / ATI

# Define a function that works out AOQ, AOQL and ATI for rectifying inspection.
def aoq_aoql_ati(lot_size: int, n: int, c: int, p: float | None = None, policy: str = "replace", points: int = 101) -> dict:
    # Explain the formulas and the two policies.
    """Rectifying inspection. replace: AOQ = P_a p (N - n)/N; remove: AOQ = P_a p (N - n)/(N - n p - (1 - P_a) p (N - n)); ATI = n + (1 - P_a)(N - n).
    AOQL = max AOQ over p in [0, 1] (bounded scalar minimisation of -AOQ) and the p where it occurs. n >= N: AOQ = 0 (100 % inspection)."""
    # Loop over the whole-number inputs.
    for name, v in (("lot_size", lot_size), ("n", n), ("c", c)):
        # Check whether the input is not a whole finite number.
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v:
            # If so, stop with an error.
            raise BadArgument(f"{name} must be a whole number")
    # Check whether the policy is neither "replace" nor "remove".
    if policy not in ("replace", "remove"):
        # If so, stop with an error.
        raise BadArgument("policy must be replace or remove")
    # Check whether the lot size, sample size and c are not sensible.
    if lot_size < 1 or n < 1 or c < 0 or c >= n or n > lot_size:
        # If so, stop with an error explaining the rule.
        raise BadArgument("require 1 <= n <= N and 0 <= c < n (N and n positive whole numbers)")

    # Define a helper that gives the chance of accepting at defect rate q.
    def pa(q):
        # Return the binomial chance of acceptance.
        return float(_pa_binomial(c, n, q))

    # Define a helper that gives the average outgoing quality at defect rate q.
    def aoq(q):
        # Work out the chance of acceptance.
        a = pa(q)
        # Check whether the whole lot is inspected.
        if n >= lot_size:
            # If so, the outgoing quality is zero.
            return 0.0
        # Check whether the policy is "replace".
        if policy == "replace":
            # If so, return the formula for replacing defectives.
            return a * q * (lot_size - n) / lot_size
        # Otherwise, work out the denominator for the "remove" policy.
        den = lot_size - n * q - (1 - a) * q * (lot_size - n)
        # Return the formula for removing defectives, or 0 if the denominator is not positive.
        return a * q * (lot_size - n) / den if den > 0 else 0.0

    # Define a helper that gives the average total inspected at defect rate q.
    def ati(q):
        # Return the sample plus the rest of the lot inspected when it is rejected.
        return n + (1 - pa(q)) * (lot_size - n)
    # Make a fine grid of 2001 defect rates between 0 and 1.
    grid = np.linspace(0, 1, 2001)
    # Work out the average outgoing quality at each.
    vals = np.array([aoq(q) for q in grid])
    # Find the position of the highest value.
    i = int(np.argmax(vals))
    # Take the grid points on each side of it as the search range.
    lo, hi = grid[max(0, i - 1)], grid[min(len(grid) - 1, i + 1)]
    # Note that the optimiser will be used.
    aoql_method = "optimiser"
    # Try to refine the peak with the optimiser.
    try:
        # Search for the maximum between the two grid points.
        r = optimize.minimize_scalar(lambda q: -aoq(q), bounds=(lo, hi), method="bounded", options={"xatol": 1e-10, "maxiter": 200})
        # Check whether the result is unusable or lower than the grid maximum.
        if not (math.isfinite(float(r.fun)) and math.isfinite(float(r.x))) or float(-r.fun) < float(vals[i]) - 1e-12:
            # If so, raise an error to use the fallback.
            raise RuntimeError("optimiser result unusable")
        # Take the refined maximum and where it happens.
        aoql, p_at = float(-r.fun), float(r.x)
    # If anything went wrong, handle it by using the grid maximum.
    except Exception:                                  # the grid maximum is the fallback: flagged, never NaN
        # Take the grid maximum and mark the method as "grid".
        aoql, p_at, aoql_method = float(vals[i]), float(grid[i]), "grid"
    # Start the result with the maximum, where it happens, the method and the curve points.
    out = {"aoql": aoql, "p_at_aoql": p_at, "aoql_method": aoql_method, "curve": [{"p": float(q), "pa": pa(float(q)), "aoq": aoq(float(q)), "ati": ati(float(q))}
                                                                  # Finish the curve for a given number of points and add a note that inspection error is ignored.
                                                                  for q in np.linspace(0, 1, points)], "note": "inspection error is ignored"}
    # Check whether a single defect rate was given.
    if p is not None:
        # Check whether it is not a number between 0 and 1.
        if not (isinstance(p, (int, float)) and math.isfinite(p) and 0 <= p <= 1):
            # If so, stop with an error.
            raise BadArgument("p must be in [0, 1]")
        # Add the results for that defect rate.
        out.update(pa=pa(p), aoq=aoq(p), ati=ati(p))
    # Return the result.
    return out


# ------------------------------------------------------------------ 101 variables plan

# Define a function that looks up a variables sampling plan from the table.
def plan_from_table(aql: str, code_letter: str) -> dict:
    # Explain that a plan not in the table gives an error.
    """The plan {n, k} for an AQL and code letter; one that is not in the stored table -> BadArgument (400)."""
    # Load the plan table.
    table = load_variables_plan_table()
    # Look up the plan for this AQL and code letter.
    plan = table.get(str(aql), {}).get(str(code_letter))
    # Check whether the plan is not in the table.
    if plan is None:
        # If so, stop with an error.
        raise BadArgument(f"AQL {aql!r} with code letter {code_letter!r} is not in the plan table (version {VARIABLES_PLAN_TABLE_VERSION})")
    # Return a copy of the plan.
    return dict(plan)


# Define a function that makes an accept or reject decision with the variables sampling method.
def variables_sampling_plan(values, k: float, lsl: float | None = None, usl: float | None = None, n_plan: int | None = None, side: str | None = None) -> dict:
    # Explain the quality measures and when a sample is accepted.
    """k-method with unknown sigma: Q_U = (USL - xbar)/s, Q_L = (xbar - LSL)/s; accept when each limit's Q >= k. n different from the plan's n ->
    ValueError; no limit -> PreconditionFailed 409. s = 0: accept only if all readings lie inside the limits (flagged)."""
    # Turn the values into an array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Check whether there are fewer than 2 readings or any is not finite.
    if x.ndim != 1 or len(x) < 2 or not np.all(np.isfinite(x)):
        # If so, stop with an error for too little data.
        raise InsufficientData(len(np.atleast_1d(x)), 2)
    # Check whether the sample size differs from the plan's size.
    if n_plan is not None and len(x) != n_plan:
        # If so, stop with an error.
        raise BadArgument(f"the sample has {len(x)} readings but the plan needs {n_plan}")
    # Check whether the side is not one of the allowed names.
    if side not in (None, "upper", "lower", "both"):
        # If so, stop with an error.
        raise BadArgument("side is upper, lower or both")
    # Check whether there are no specification limits.
    if lsl is None and usl is None:
        # If so, stop with an error saying a limit is required.
        raise PreconditionFailed("SPEC_REQUIRED", "At least one specification limit is required")
    # Check whether a side is being tested but its limit is missing.
    if (side in ("upper", "both") and usl is None) or (side in ("lower", "both") and lsl is None):
        # If so, stop with an error.
        raise PreconditionFailed("SPEC_REQUIRED", f"The {side} side is being tested but its specification limit is missing")
    # Check whether only the upper side is tested.
    if side == "upper":
        # If so, ignore the lower limit.
        lsl = None
    # Otherwise, check whether only the lower side is tested.
    elif side == "lower":
        # Ignore the upper limit.
        usl = None
    # Work out the sample size, mean and standard deviation.
    n, mean, s = len(x), float(x.mean()), float(x.std(ddof=1))
    # Start an empty list of warnings.
    warns = []
    # Check whether the standard deviation is zero.
    if s == 0:
        # If so, accept only if every reading is inside the limits.
        ok = bool(np.all(x <= usl) if usl is not None else True) and bool(np.all(x >= lsl) if lsl is not None else True)      # every reading inside the limits
        # Add a warning about the zero standard deviation.
        warns.append("ZERO_STANDARD_DEVIATION")
        # Return the decision with the sample statistics and no quality measures.
        return {"n": n, "mean": mean, "s": 0.0, "q_upper": None, "q_lower": None, "k": k, "decision": "accept" if ok else "reject", "limiting_side": None,
                # Add the warnings.
                "warnings": warns}
    # Work out the upper quality measure, if there is an upper limit.
    qu = None if usl is None else (usl - mean) / s
    # Work out the lower quality measure, if there is a lower limit.
    ql = None if lsl is None else (mean - lsl) / s
    # Collect the quality measures that exist, with their sides.
    qs = [(q, side) for q, side in ((qu, "upper"), (ql, "lower")) if q is not None]
    # Find the worst (smallest) one.
    worst = min(qs, key=lambda t: t[0])
    # Return the statistics and "accept" only if every quality measure reaches the required k.
    return {"n": n, "mean": mean, "s": s, "q_upper": qu, "q_lower": ql, "k": k, "decision": "accept" if all(q >= k for q, _ in qs) else "reject",
            # Add the limiting side and the warnings.
            "limiting_side": worst[1], "warnings": warns}


# ISO 3951 / ANSI Z1.9 plan table: {aql: {code_letter: {"n": sample size, "k": acceptability constant}}}. The values have not been supplied yet, so the table is empty;
# only its structure is checked (validate_variables_plan_table) until the real table arrives.
# Set the version name of the plan table; the table is empty until the real values arrive.
VARIABLES_PLAN_TABLE_VERSION = "v0-empty"            # change the values => new version
# Create the empty read-only plan table.
VARIABLES_PLAN_TABLE = MappingProxyType({})          # read-only


# Define a function that checks the structure of a plan table.
def validate_variables_plan_table(table) -> None:
    # Explain what a valid table looks like.
    """Structure check: AQL -> code letter -> {n: positive integer, k: positive number}. ValueError names the first offending entry."""
    # Import the Mapping type used for the check.
    from collections.abc import Mapping
    # Check whether the table is not a mapping.
    if not isinstance(table, Mapping):
        # If so, stop with an error.
        raise BadArgument("the plan table must be a mapping AQL -> code letter -> {n, k}")
    # Loop over each AQL with its code letters.
    for aql, letters in table.items():
        # Check whether the code letters are not a dictionary.
        if not isinstance(letters, dict):
            # If so, stop with an error naming the AQL.
            raise ValueError(f"AQL {aql!r}: expected a mapping of code letters")
        # Loop over each code letter with its plan.
        for letter, plan in letters.items():
            # Read the sample size n and the constant k from the plan.
            n, k = plan.get("n") if isinstance(plan, dict) else None, plan.get("k") if isinstance(plan, dict) else None
            # Check whether n is not a whole number of at least 2, or k is not a number above 0.
            if isinstance(n, bool) or not isinstance(n, int) or n < 2 or isinstance(k, bool) or not isinstance(k, (int, float)) or not k > 0:
                # If so, stop with an error naming the entry.
                raise ValueError(f"AQL {aql!r}, code letter {letter!r}: needs n (integer >= 2) and k (> 0)")


# Define a function that loads the stored plan table.
def load_variables_plan_table() -> dict:
    # Explain that it is empty until the values are supplied.
    """The stored plan table (validated). Empty until the ISO 3951 / Z1.9 values are supplied."""
    # Check the structure of the table.
    validate_variables_plan_table(VARIABLES_PLAN_TABLE)
    # Return the table.
    return VARIABLES_PLAN_TABLE


# Define a function that designs a variables sampling plan from two quality points and two risks.
def variables_plan_design(p1: float, alpha: float, p2: float, beta: float, curve_points: int = 41) -> dict:
    # Explain the formulas for k and n.
    """Design equations: k = (z_p2 z_a + z_p1 z_b)/(z_a + z_b), n = (1 + k^2/2)((z_a + z_b)/(z_p1 - z_p2))^2 rounded up, z_q = Phi^-1(1 - q).
    P_a(p) = P(T >= k sqrt(n)), T ~ noncentral t(n - 1, z_p sqrt(n)). Requires 0 < p1 < p2 < 1 and risks in (0, 0.5)."""
    # Check whether the quality levels or risks are outside their allowed ranges.
    if not (0 < p1 < p2 < 1) or not (0 < alpha < 0.5) or not (0 < beta < 0.5):
        # If so, stop with an error.
        raise BadArgument("require 0 < p1 < p2 < 1 and alpha, beta in (0, 0.5)")
    # Define a small helper that turns a probability into a normal z value.
    z = lambda q: float(stats.norm.isf(q))
    # Work out z for the two risks and the two quality levels.
    za, zb, z1, z2 = z(alpha), z(beta), z(p1), z(p2)
    # Work out the acceptance constant k.
    k = (z2 * za + z1 * zb) / (za + zb)
    # Work out the sample size before rounding.
    n_raw = (1 + k * k / 2) * ((za + zb) / (z1 - z2)) ** 2
    # Round the sample size up, with a minimum of 2.
    n = max(2, math.ceil(n_raw - 1e-9))

    # Define a helper that gives the chance of acceptance at defect rate p.
    def pa(p):
        # Return the chance using the non-central t distribution.
        return float(stats.nct.sf(k * math.sqrt(n), n - 1, z(p) * math.sqrt(n)))
    # Make a list of defect rates for the curve.
    ps = np.linspace(max(1e-4, p1 / 4), min(0.5, p2 * 2), curve_points)
    # Return the sample size, k, the chances at the two quality levels and the curve.
    return {"n": n, "n_raw": n_raw, "k": k, "pa_at_p1": pa(p1), "pa_at_p2": pa(p2), "oc_curve": [{"p": float(p), "pa": pa(float(p))} for p in ps]}


# ------------------------------------------------------------------ 102 SPRT

# Set how many times the fixed-sample size the sequential plan may run before it is stopped.
SPRT_DEFAULT_TRUNCATION_MULTIPLE = 3.0


# Define a function that designs a sequential (SPRT) sampling plan.
def sequential_sampling_sprt(p0: float, p1: float, alpha: float, beta: float, truncation: int | None = None, truncation_multiple: float = SPRT_DEFAULT_TRUNCATION_MULTIPLE) -> dict:
    # Explain the Wald boundaries and the accept and reject lines.
    """Wald boundaries ln A = ln((1 - beta)/alpha), ln B = ln(beta/(1 - alpha)); defective adds ln(p1/p0), good ln((1 - p1)/(1 - p0)). Count form:
    accept d <= -h1 + s m, reject d >= h2 + s m. Wald's ASN at p0 / p1, the smallest all-good run that accepts and the fewest defectives
    that reject. Truncation m_max: the `truncation` given (a positive whole number) or, when absent, `truncation_multiple` (APP_CONFIG
    SPRT_TRUNCATION_MULTIPLE, default 3) x the fixed-sample size. p0 >= p1 or risks outside (0, 0.5) -> BadArgument."""
    # Check whether any of the four inputs is not a number.
    if not (isinstance(p0, (int, float)) and isinstance(p1, (int, float)) and isinstance(alpha, (int, float)) and isinstance(beta, (int, float))) or \
            not all(math.isfinite(v) for v in (p0, p1, alpha, beta)) or not (0 < p0 < p1 < 1) or not (0 < alpha < 0.5) or not (0 < beta < 0.5):
        # If so, stop with an error saying what is required.
        raise BadArgument("require 0 < p0 < p1 < 1 and alpha, beta in (0, 0.5)")
    # Check whether the truncation limit is given but is not a positive whole number.
    if truncation is not None and (isinstance(truncation, bool) or int(truncation) != truncation or truncation < 1):
        # If so, stop with an error.
        raise BadArgument("the truncation limit must be a positive whole number")
    # Check whether the truncation multiple is not a positive finite number.
    if not (math.isfinite(truncation_multiple) and truncation_multiple > 0):
        # If so, stop with an error.
        raise BadArgument("the truncation multiple must be positive")
    # Work out the two log boundaries from the risks.
    lnA, lnB = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
    # Work out how much a defective and a good item move the running total.
    g1, g2 = math.log(p1 / p0), math.log((1 - p0) / (1 - p1))
    # Work out the line positions and the slope of the accept and reject lines.
    h1, h2, s = -lnB / (g1 + g2), lnA / (g1 + g2), g2 / (g1 + g2)
    # Work out the expected movement per item when the defect rate is p0.
    ez0 = p0 * g1 - (1 - p0) * g2
    # Work out the expected movement per item when the defect rate is p1.
    ez1 = p1 * g1 - (1 - p1) * g2
    # Work out the average sample number at p0.
    asn0 = ((1 - alpha) * lnB + alpha * lnA) / ez0
    # Work out the average sample number at p1.
    asn1 = (beta * lnB + (1 - beta) * lnA) / ez1
    # Look up the normal z values for the two risks.
    za, zb = stats.norm.isf(alpha), stats.norm.isf(beta)
    # Work out the sample size of the equivalent fixed-sample plan.
    n_fixed = ((za * math.sqrt(p0 * (1 - p0)) + zb * math.sqrt(p1 * (1 - p1))) / (p1 - p0)) ** 2
    # Return the inputs, the boundaries and the line positions.
    return {"p0": p0, "p1": p1, "alpha": alpha, "beta": beta, "ln_a": lnA, "ln_b": lnB, "a": math.exp(lnA), "b": math.exp(lnB), "h1": h1, "h2": h2,
            # Add the slope, the movements and the smallest counts that accept or reject.
            "slope": s, "g_defective": g1, "g_good": -g2, "min_items_to_accept": math.ceil(-lnB / g2 - 1e-12), "min_defectives_to_reject": math.ceil(lnA / g1 - 1e-12),
            # Add the average sample numbers and the fixed-sample size.
            "asn_at_p0": asn0, "asn_at_p1": asn1, "n_fixed": n_fixed,
            # Add the stopping size: the one given, or the multiple times the fixed-sample size.
            "m_max": int(truncation) if truncation is not None else math.ceil(truncation_multiple * n_fixed),
            # Add where the stopping size came from.
            "truncation_source": "request" if truncation is not None else "config"}


# Define a function that applies the SPRT design to a list of results.
def sprt_evaluate(design: dict, results) -> dict:
    # Explain what happens at a decision and at the stopping size.
    """results: 0/1 per item in inspection order (1 = defective). Stops at the first decision (later items ignored, flagged); at m_max without a
    decision the nearer boundary decides and `truncated` is set."""
    # Check whether any result is not 0 or 1.
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v not in (0, 1) for v in results):
        # If so, stop with an error.
        raise BadArgument("results must be 0 (good) or 1 (defective)")
    # Turn the results into whole numbers.
    r = [int(v) for v in results]
    # Get the movement of a defective and a good item.
    g1, g0 = design["g_defective"], design["g_good"]
    # Get the boundaries and the stopping size.
    lnA, lnB, mmax = design["ln_a"], design["ln_b"], design["m_max"]
    # Start the running total, the defective count, the path, the state and the decision position.
    llr, d, path, state, at = 0.0, 0, [], "continue", None
    # Loop over each item with its position.
    for m, v in enumerate(r, start=1):
        # Add the movement of this item to the running total.
        llr += g1 if v else g0
        # Add the item to the defective count.
        d += v
        # Save the point in the path.
        path.append({"m": m, "d": d, "llr": llr})
        # Check whether the total crossed the reject boundary.
        if llr >= lnA:
            # If so, record "reject" at this item.
            state, at = "reject", m
            # Stop looking at more items.
            break
        # Check whether the total crossed the accept boundary.
        if llr <= lnB:
            # If so, record "accept" at this item.
            state, at = "accept", m
            # Stop looking at more items.
            break
        # Check whether the stopping size has been reached.
        if m >= mmax:
            # If so, decide by the nearer boundary and record the position.
            state, at = ("reject" if (lnA - llr) < (llr - lnB) else "accept"), m
            # Stop looking at more items.
            break
    # Count how many items were used.
    m = len(path)
    # Return the counts, the running total, the state, the decision position and the path.
    return {"m": m, "d": d, "llr": llr, "state": state, "decided_at_item": at, "path": path, "ignored_after_decision": max(0, len(r) - m) if at else 0,
            # Add whether the test was stopped at the stopping size.
            "truncated": bool(at and at >= mmax and (llr < lnA and llr > lnB))}


# ------------------------------------------------------------------ 103 Weibull

# Describe the MTTF note: when it equals MTBF.
MTTF_NOTE = ("MTTF is the mean life of an item that is not repaired; it is the same as MTBF only for a renewal process (a repairable item restored to as good as new "
             # Finish the note text.
             "after every failure)")
# Set the lowest acceptable fit quality (0.95) of the probability plot.
WEIBULL_PLOT_R2_MIN = 0.95          # chosen default (not supplied): a lower probability-plot R^2 suggests mixed failure modes
# Set the time limit, in seconds, for the Weibull search.
WEIBULL_MAX_SECONDS = 30.0
# Set the maximum number of search steps.
WEIBULL_MAX_ITER = 200


# Define a function that works out the Weibull reliability numbers for a time.
def weibull_evaluate(beta: float, eta: float, t: float) -> dict:
    # Explain what is returned and the special cases.
    """R, F, hazard, MTTF = eta Gamma(1 + 1/beta), B10 and the median life. beta, eta <= 0 or t < 0 -> ValueError. t = 0 with beta < 1: hazard None."""
    # Check whether any input is not a finite number, or beta or eta is not above 0, or the time is negative.
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in (beta, eta, t)) or not (beta > 0 and eta > 0) or t < 0:
        # If so, stop with an error.
        raise BadArgument("beta and eta must be finite and above 0, and t finite and >= 0")
    # Work out the reliability at this time.
    r = math.exp(-((t / eta) ** beta))
    # Check whether the time is zero and the shape is below 1.
    if t == 0 and beta < 1:
        # If so, the hazard is undefined, so give none and a note.
        h, note = None, "hazard is infinite at t = 0 for beta < 1"
    # Otherwise.
    else:
        # Work out the hazard rate.
        h, note = (beta / eta) * (t / eta) ** (beta - 1) if t > 0 or beta >= 1 else 0.0, None
        # Check whether the time is zero and the shape is above 1.
        if t == 0 and beta > 1:
            # If so, the hazard is zero.
            h = 0.0
        # Check whether the time is zero and the shape is exactly 1.
        if t == 0 and beta == 1:
            # If so, the hazard is one divided by eta.
            h = 1 / eta
    # Return the reliability, unreliability, hazard, mean life and the life at 10 % failures.
    return {"reliability": r, "unreliability": 1 - r, "hazard": h, "mttf": eta * math.gamma(1 + 1 / beta), "b10": eta * (-math.log(0.9)) ** (1 / beta),
            # Add the median life, the note and the MTTF note.
            "b50": eta * math.log(2) ** (1 / beta), "note": note, "mttf_note": MTTF_NOTE}


# Define a helper that works out the Weibull log-likelihood.
def _wb_loglik(beta, eta, f, s):
    # Check whether beta or eta is not positive.
    if beta <= 0 or eta <= 0:
        # If so, return minus infinity.
        return -math.inf
    # Work out the scaled failure times to the power beta.
    z = (f / eta) ** beta
    # Return the log-likelihood of the failures and the suspended units.
    return float(len(f) * (math.log(beta) - beta * math.log(eta)) + (beta - 1) * np.sum(np.log(f)) - np.sum(z) - np.sum((s / eta) ** beta))


# Define the function that fits a Weibull distribution to failure and suspension times.
def weibull_reliability(failures, suspensions=(), confidence: float = 0.95, max_seconds: float = WEIBULL_MAX_SECONDS) -> dict:
    # Explain the method: maximum likelihood, median ranks and likelihood-ratio bounds.
    """Two-parameter Weibull by maximum likelihood with right-censored units (profile: eta^beta = sum t^beta / r, root of the beta score), median-rank
    regression (Benard (i - 0.3)/(n + 0.4)) when fewer than 20 failures, and likelihood-ratio bounds on beta and eta. Fewer than 5 failures (or every
    unit suspended) -> InsufficientData (422); non-positive or non-finite times -> BadArgument (400). A search that does not converge, exceeds
    WEIBULL_MAX_ITER iterations or `max_seconds`, or gives a non-finite result -> OptimiserFailed (422, reason_code). plot_r2 is the R^2 of the
    median-rank probability plot: below WEIBULL_PLOT_R2_MIN `mixed_modes_suspected` advises a per-mode fit."""
    # Note the start time.
    t0 = time.monotonic()
    # Turn the failure times into an array.
    f = np.asarray(failures, dtype="float64")
    # Turn the suspension times into an array.
    s = np.asarray(suspensions, dtype="float64")
    # Check whether either is not a one-dimensional list.
    if f.ndim != 1 or s.ndim != 1:
        # If so, stop with an error.
        raise BadArgument("failure and suspension times must be 1-D lists")
    # Check whether any time is not positive or not finite.
    if np.any(f <= 0) or np.any(s <= 0) or not np.all(np.isfinite(f)) or not np.all(np.isfinite(s)):
        # If so, stop with an error.
        raise BadArgument("times must be positive and finite (a zero or negative time is not a life)")
    # Check whether there are no failures but some suspensions.
    if len(f) == 0 and len(s) > 0:
        # If so, stop with an error, because there is nothing to fit.
        raise InsufficientData(0, 5, "every unit is suspended: there is nothing to fit")
    # Check whether there are fewer than 5 failures.
    if len(f) < 5:
        # If so, stop with an error for too little data.
        raise InsufficientData(len(f), 5, "at least 5 failures are required (all units suspended: no fit)")
    # Keep the original times.
    f0, s0 = f, s
    # Work out a scale from the largest time.
    scale = float(max(f.max(), s.max() if len(s) else 0.0))
    # Divide all times by the scale to avoid overflow.
    f, s = f / scale, s / scale                       # fit on a unit scale: no overflow in t^beta
    # Join failures and suspensions into one list.
    allt = np.concatenate([f, s])
    # Count the failures.
    r = len(f)

    # Define a helper that stops the search when the time limit is passed.
    def check_time():
        # Check whether too much time has passed.
        if time.monotonic() - t0 > max_seconds:
            # If so, stop with an error.
            raise OptimiserFailed("the Weibull search ran out of time", "TIMEOUT")

    # Define a helper that works out eta for a given beta.
    def eta_of(b):
        # Return eta from the sum of the powered times.
        return (np.sum(allt ** b) / r) ** (1 / b)

    # Define a helper that gives the score equation for beta.
    def score(b):
        # Check the time limit.
        check_time()
        # Return the score, which is zero at the best beta.
        return np.sum(allt ** b * np.log(allt)) / np.sum(allt ** b) - 1 / b - np.mean(np.log(f))
    # Try to find beta.
    try:
        # Search for the beta where the score is zero.
        beta = float(optimize.brentq(score, 0.01, 200, maxiter=WEIBULL_MAX_ITER))
    # If the search was stopped by the time limit, handle it.
    except OptimiserFailed:
        # Pass the error on.
        raise
    # If the search failed in any other way, handle it.
    except (ValueError, RuntimeError, FloatingPointError):
        # Stop with an error saying the shape could not be found.
        raise OptimiserFailed("the shape parameter could not be found (the data may be degenerate, e.g. identical failure times)", "NO_CONVERGENCE") from None
    # Work out eta from the best beta.
    eta = float(eta_of(beta))
    # Check whether beta or eta is not a finite number.
    if not (math.isfinite(beta) and math.isfinite(eta)):
        # If so, stop with an error.
        raise OptimiserFailed("the fit produced a non-finite parameter", "NON_FINITE")
    # Work out the log-likelihood at the best fit.
    ll = _wb_loglik(beta, eta, f, s)
    # Work out the cut-off that defines the confidence bounds.
    cut = ll - stats.chi2.ppf(confidence, 1) / 2

    # Define a helper that gives the profile log-likelihood for beta, minus the cut-off.
    def prof_b(b):
        # Check the time limit.
        check_time()
        # Return the profile value.
        return _wb_loglik(b, eta_of(b), f, s) - cut

    # Define a helper that gives the profile log-likelihood for eta, minus the cut-off.
    def prof_e(e):
        # Check the time limit.
        check_time()
        # Find the best beta for this eta.
        res = optimize.minimize_scalar(lambda b: -_wb_loglik(b, e, f, s), bounds=(0.01, 200), method="bounded", options={"maxiter": WEIBULL_MAX_ITER})
        # Return the profile value.
        return -res.fun - cut

    # Define a helper that finds the two bounds where the profile crosses zero.
    def bounds(fun, mle, lo0, hi0):
        # Find the lower bound.
        lo = optimize.brentq(fun, lo0, mle, maxiter=WEIBULL_MAX_ITER) if fun(lo0) < 0 else lo0
        # Find the upper bound.
        hi = optimize.brentq(fun, mle, hi0, maxiter=WEIBULL_MAX_ITER) if fun(hi0) < 0 else hi0
        # Return both bounds.
        return float(lo), float(hi)
    # Try to find the bounds.
    try:
        # Find the bounds for beta.
        b_lo, b_hi = bounds(prof_b, beta, max(0.01, beta / 10), beta * 10)
        # Find the bounds for eta.
        e_lo, e_hi = bounds(prof_e, eta, eta / 10, eta * 10)
    # If the search was stopped by the time limit, handle it.
    except OptimiserFailed:
        # Pass the error on.
        raise
    # If the search failed in any other way, handle it.
    except (ValueError, RuntimeError, FloatingPointError):
        # Stop with an error saying the bounds did not converge.
        raise OptimiserFailed("the confidence bounds did not converge", "NO_CONVERGENCE") from None
    # Scale eta and its bounds back to the original units.
    eta, e_lo, e_hi = eta * scale, e_lo * scale, e_hi * scale
    # Restore the original times.
    f, s = f0, s0
    # Work out the log-likelihood in the original units.
    ll = _wb_loglik(beta, eta, f, s)
    # Start the result with the counts, the parameters, the bounds and the method.
    out = {"n_failures": r, "n_suspensions": len(s), "beta": beta, "eta": eta, "loglik": ll, "beta_ci": [b_lo, b_hi], "eta_ci": [e_lo, e_hi], "method": "mle_censored",
           # Add empty fields for the median-rank results and advice.
           "median_rank_regression": None, "plot_r2": None, "mixed_modes_suspected": False, "advice": None,
           # Add the reliability numbers at the median failure time.
           **weibull_evaluate(beta, eta, float(np.median(f)))}
    # Count all units.
    n_all = len(allt)
    # Sort the failure times.
    ft = np.sort(f)
    # Find the order of all times.
    order = np.argsort(np.concatenate([f, s]))
    # Mark which of them are failures.
    isf = np.concatenate([np.ones(r), np.zeros(len(s))])[order]
    # Start the rank calculation.
    prev, ranks, remaining = 0.0, [], n_all
    # Loop over the units in time order.
    for flag in isf:                                  # Johnson's adjusted ranks handle suspensions; with none this reduces to i
        # Check whether this unit failed.
        if flag:
            # If so, work out the adjusted rank step.
            inc = (n_all + 1 - prev) / (1 + remaining)
            # Add the step to the running rank.
            prev += inc
            # Save the rank.
            ranks.append(prev)
        # Reduce the number of units remaining.
        remaining -= 1
    # Work out the median rank of each failure.
    F = (np.array(ranks) - 0.3) / (n_all + 0.4)
    # Work out the x and y values of the probability plot.
    x, y = np.log(ft), np.log(-np.log(1 - F))
    # Check whether the failure times are not all equal.
    if np.ptp(x) > 0:
        # If so, fit a straight line through the plot.
        b_, a_ = np.polyfit(x, y, 1)
        # Work out how well the line fits.
        r2 = float(np.corrcoef(x, y)[0, 1] ** 2)
        # Save the fit quality.
        out["plot_r2"] = r2
        # Check whether there are fewer than 20 failures.
        if r < 20:
            # If so, save the median-rank estimates of beta and eta.
            out["median_rank_regression"] = {"beta": float(b_), "eta": float(math.exp(-a_ / b_))}
        # Check whether the fit is poor.
        if r2 < WEIBULL_PLOT_R2_MIN:
            # If so, flag that mixed failure modes are suspected.
            out["mixed_modes_suspected"] = True
            # Add advice to fit each failure mode separately.
            out["advice"] = "the probability plot is bent: the failures may come from more than one failure mode; fit each mode separately"
    # Return the result.
    return out


# ------------------------------------------------------------------ 104 MTBF / availability

# Define a function that works out MTBF, MTTR and availability.
def mtbf_and_availability(operating_h: float, failures: int, repair_h: float, confidence: float = 0.95) -> dict:
    # Explain the formulas and the zero-failure case.
    """MTBF = operating hours / failures, MTTR = repair hours / failures, A = MTBF/(MTBF + MTTR), failure rate 1/MTBF. Zero failures: mtbf None and the
    lower bound T/(-ln alpha) (= 2T/chi2(1 - alpha; 2))."""
    # Check whether any input is invalid or negative.
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (operating_h, repair_h, failures)) or operating_h < 0 or repair_h < 0 or failures < 0 or int(failures) != failures:
        # If so, stop with an error.
        raise BadArgument("operating time, repair time and failures must be finite, whole where counted, and >= 0")
    # Work out the significance level.
    alpha = 1 - confidence
    # Check whether there were no failures.
    if failures == 0:
        # If so, work out the lower bound of the MTBF.
        lower = operating_h / -math.log(alpha) if operating_h > 0 else None
        # Return the result with no MTBF and availability of 1 if there was no repair time.
        return {"failures": 0, "mtbf_h": None, "mtbf_lower_95_h": lower, "mttr_h": None, "availability": 1.0 if repair_h == 0 else operating_h / (operating_h + repair_h) if operating_h + repair_h > 0 else None,
                # Add the failure rate (none).
                "failure_rate_per_h": None}
    # Work out the MTBF and the MTTR.
    mtbf, mttr = operating_h / failures, repair_h / failures
    # Return the counts, MTBF, MTTR and availability.
    return {"failures": int(failures), "mtbf_h": mtbf, "mtbf_lower_95_h": None, "mttr_h": mttr, "availability": mtbf / (mtbf + mttr) if mtbf + mttr > 0 else None,
            # Add the failure rate.
            "failure_rate_per_h": 1 / mtbf if mtbf > 0 else None}


# Define a function that merges overlapping time intervals.
def merge_intervals(intervals):
    # Explain that it returns sorted, separate intervals.
    """Union of (start, end) intervals (overlaps merged); returns sorted disjoint intervals."""
    # Start an empty list.
    out = []
    # Loop over the intervals in order, ignoring empty ones.
    for a, b in sorted((a, b) for a, b in intervals if b > a):
        # Check whether this interval overlaps the last one.
        if out and a <= out[-1][1]:
            # If so, extend the last one.
            out[-1] = (out[-1][0], max(out[-1][1], b))
        # Otherwise.
        else:
            # Add it as a new interval.
            out.append((a, b))
    # Return the merged intervals.
    return out


# ------------------------------------------------------------------ 105 OEE

# Define a helper that works out OEE for one row.
def _oee_row(planned_min, run_min, total, good, ideal):
    # Check whether any input is not finite.
    if not all(math.isfinite(v) for v in (planned_min, run_min, total, good, ideal)):
        # If so, stop with an error.
        raise BadArgument("times and counts must be finite numbers")
    # Check whether any input is negative.
    if min(planned_min, total, good, run_min, ideal) < 0:
        # If so, stop with an error.
        raise BadArgument("times and counts may not be negative")
    # Check whether planned time is zero.
    if planned_min == 0:
        # If so, stop with an error.
        raise InsufficientData(0, 1, "planned production time must be above 0")
    # Check whether the ideal cycle time is zero.
    if ideal == 0:
        # If so, stop with an error saying it is required.
        raise PreconditionFailed("CYCLE_TIME_REQUIRED", "The ideal cycle time is missing or zero: performance cannot be computed")
    # Check whether good count exceeds total or run time exceeds planned time.
    if good > total or run_min > planned_min:
        # If so, stop with an error.
        raise BadArgument("require good <= total and run time <= planned time")
    # Work out availability: run time divided by planned time.
    a = run_min / planned_min
    # Work out uncapped performance, or None if there was no run time.
    p_unc = None if run_min == 0 else ideal * total / run_min
    # Cap performance at 1.
    p = None if p_unc is None else min(1.0, p_unc)
    # Work out quality: good parts divided by total parts.
    q = None if total == 0 else good / total
    # Work out OEE as availability times performance times quality.
    oee = 0.0 if total == 0 or p is None else a * p * q
    # Return the inputs, availability and performance.
    return {"planned_min": planned_min, "run_min": run_min, "total_count": total, "good_count": good, "availability": a, "performance": p,
            # Add the uncapped performance, quality, OEE and whether performance was capped.
            "performance_uncapped": p_unc, "quality": q, "oee": oee, "performance_capped": bool(p_unc is not None and p_unc > 1),
            # Add the ideal total, used when rows are combined.
            "_ideal_total": ideal * total}


# Define a function that works out OEE for several rows and their total.
def oee(rows) -> dict:
    # Explain the formulas and the losses.
    """rows: dicts planned_min, run_min, total_count, good_count, ideal_cycle_min (+ optional key). A = run/planned, P = ideal x total / run (capped at
    1 for the product, uncapped reported), Q = good/total. Totals are computed from summed numerators and denominators, never by averaging
    percentages. Losses (minutes): availability = planned - run, performance = run - ideal x total, quality = ideal x (total - good).
    planned <= 0 -> InsufficientData (422); good > total -> ValueError."""
    # Check whether there are no rows.
    if not rows:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Start the list of rows and the running totals.
    out, S = [], {"planned_min": 0.0, "run_min": 0.0, "total_count": 0.0, "good_count": 0.0, "ideal": 0.0}
    # Loop over each row with its position.
    for i, r in enumerate(rows):
        # Check whether the ideal cycle time is missing.
        if r.get("ideal_cycle_min") is None:
            # If so, stop with an error.
            raise PreconditionFailed("CYCLE_TIME_REQUIRED", "The ideal cycle time is missing: performance cannot be computed")
        # Read the period boundaries of the counts and the stops.
        cf, ct, sf, st = r.get("count_from"), r.get("count_to"), r.get("stops_from"), r.get("stops_to")
        # Check whether the counts and stops do not share the same period.
        if any(v is not None for v in (cf, ct, sf, st)) and (cf != sf or ct != st):
            # If so, stop with an error naming the row.
            raise BadArgument(f"row {i + 1}: the counts and the stops must share the same period boundaries (shift cut-off): the windows do not match")
        # Work out OEE for this row.
        d = _oee_row(float(r["planned_min"]), float(r["run_min"]), float(r["total_count"]), float(r["good_count"]), float(r["ideal_cycle_min"]))
        # Save the row's key.
        d["key"] = str(r.get("key", i + 1))
        # Save the row's ideal total.
        d["_ideal_total"] = float(r["ideal_cycle_min"]) * float(r["total_count"])
        # Add the row to the list.
        out.append(d)
        # Loop over the four values that are added up.
        for k in ("planned_min", "run_min", "total_count", "good_count"):
            # Add this row's value to the total.
            S[k] += d[k]
        # Add this row's ideal total to the total.
        S["ideal"] += d["_ideal_total"]
    # Work out total availability.
    a = S["run_min"] / S["planned_min"]
    # Work out total uncapped performance.
    pu = None if S["run_min"] == 0 else S["ideal"] / S["run_min"]
    # Cap total performance at 1.
    p = None if pu is None else min(1.0, pu)
    # Work out total quality.
    q = None if S["total_count"] == 0 else S["good_count"] / S["total_count"]
    # Build the totals row with the sums and availability.
    tot = {"planned_min": S["planned_min"], "run_min": S["run_min"], "total_count": S["total_count"], "good_count": S["good_count"], "availability": a,
           # Add performance, quality, OEE and whether performance was capped.
           "performance": p, "performance_uncapped": pu, "quality": q, "oee": 0.0 if q is None or p is None else a * p * q,
           # Finish the totals row.
           "performance_capped": bool(pu is not None and pu > 1)}
    # Work out the ideal time of the good parts.
    good_ideal = sum(float(r["ideal_cycle_min"]) * float(r["good_count"]) for r in rows)
    # Work out the lost minutes for availability, performance and quality.
    losses = {"availability_min": S["planned_min"] - S["run_min"], "performance_min": S["run_min"] - S["ideal"], "quality_min": S["ideal"] - good_ideal}
    # Loop over the rows.
    for d in out:
        # Remove the helper value from each row.
        d.pop("_ideal_total")
    # Return the rows, the totals and the losses.
    return {"rows": out, "totals": tot, "losses": losses}


# ------------------------------------------------------------------ 106 COPQ

# Set the largest cost amount allowed by default.
COPQ_DEFAULT_MAX_AMOUNT = 1e12          # chosen default (not supplied); APP_CONFIG.COPQ_MAX_AMOUNT overrides


# Define a function that works out the cost of poor quality.
def cost_of_poor_quality(entries, sales: dict | None = None, includes_appraisal: bool = False, max_amount: float = COPQ_DEFAULT_MAX_AMOUNT) -> dict:
    # Explain the four categories and how COPQ is defined.
    """entries: {period, category in prevention|appraisal|internal_failure|external_failure, amount, currency}. COPQ = internal + external failure
    (+ appraisal when `includes_appraisal`), COQ = all four. Negative amounts (credits) are kept. Mixed currencies -> PreconditionFailed 409.
    Missing categories show 0 and are listed in not_recorded. sales: {period: amount} for COPQ % of sales."""
    # List the four cost categories.
    cats = ("prevention", "appraisal", "internal_failure", "external_failure")
    # Check whether there are no entries.
    if not entries:
        # If so, return an empty result with the definition.
        return {"rows": [], "currency": None, "copq_definition": _copq_def(includes_appraisal), "empty": True, "copq": 0.0, "coq": 0.0,
                # Add zero amounts and list all categories as not recorded.
                "prevention": 0.0, "appraisal": 0.0, "internal_failure": 0.0, "external_failure": 0.0, "not_recorded": list(cats)}
    # Collect the currencies used.
    cur = {e.get("currency") for e in entries}
    # Check whether there is more than one currency.
    if len(cur) > 1:
        # If so, stop with an error, because there are no exchange rates.
        raise PreconditionFailed("MIXED_CURRENCIES", f"Entries use several currencies {sorted(map(str, cur))}; no exchange rates are available")
    # Start a dictionary of totals by period.
    by: dict[str, dict[str, float]] = {}
    # Start a dictionary of categories seen by period.
    seen: dict[str, set] = {}
    # Loop over each entry.
    for e in entries:
        # Check whether the category is unknown.
        if e["category"] not in cats:
            # If so, stop with an error.
            raise BadArgument(f"unknown category {e['category']!r}")
        # Read the amount.
        a = e["amount"]
        # Check whether the amount is not a finite number or is too large.
        if isinstance(a, bool) or not isinstance(a, (int, float)) or not math.isfinite(a) or abs(a) > max_amount:
            # If so, stop with an error.
            raise BadArgument(f"amounts must be finite and at most {max_amount:g} in size (got {str(a)[:20]})")
        # Get or start the totals for this period.
        d = by.setdefault(str(e["period"]), {c: 0.0 for c in cats})
        # Add the amount to its category.
        d[e["category"]] += float(e["amount"])
        # Remember that this category was seen in this period.
        seen.setdefault(str(e["period"]), set()).add(e["category"])
    # Start the list of result rows.
    rows = []
    # Loop over each period in order.
    for period in sorted(by):
        # Get the totals of the period.
        d = by[period]
        # Work out the cost of poor quality for this period.
        copq = d["internal_failure"] + d["external_failure"] + (d["appraisal"] if includes_appraisal else 0.0)
        # Work out the total cost of quality.
        coq = sum(d.values())
        # Look up the sales of this period, if any.
        sl = None if not sales else sales.get(period)
        # Add a row with the totals and the COPQ as a percentage of sales.
        rows.append({"period": period, **d, "copq": copq, "coq": coq, "copq_pct_sales": None if not sl else 100 * copq / sl,
                     # Add the COQ percentage and the categories that were not recorded.
                     "coq_pct_sales": None if not sl else 100 * coq / sl, "not_recorded": [c for c in cats if c not in seen[period]]})
    # Return the rows, the currency and the definition.
    return {"rows": rows, "currency": next(iter(cur)), "copq_definition": _copq_def(includes_appraisal), "empty": False}


# Define a helper that describes how COPQ was defined.
def _copq_def(inc: bool) -> str:
    # Return the definition text, mentioning appraisal if it is included.
    return "COPQ = internal failure + external failure" + (" + appraisal" if inc else "") + "; COQ = prevention + appraisal + internal failure + external failure"


# ------------------------------------------------------------------ 107 factorial effects

# Define a helper that lists every factor combination (term) of a full factorial.
def _full_factorial_terms(k: int, names):
    # Start an empty list.
    terms = []
    # Loop over every combination size.
    for r in range(1, k + 1):
        # Loop over every combination of that size.
        for comb in itertools.combinations(range(k), r):
            # Add the term name made from the factor names, with its factor positions.
            terms.append(("".join(names[i] for i in comb), comb))
    # Return the terms.
    return terms


# Set the pattern a factor name must match: a letter, then letters, digits or underscores, at most 20 characters.
FACTOR_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,19}$")


# Define a function that works out the effects of a two-level factorial experiment.
def factorial_effects(levels, responses, names=None, centre=None, alpha: float = 0.05) -> dict:
    # Explain the inputs, the formulas and the error cases.
    """2^k full factorial or a regular 2^(k-p) fraction. levels: runs x k matrix of -1/+1 (exactly two levels per factor), responses: replicate lists
    per run (replicate counts may differ). effect = contrast . ybar / (N/2); coefficient = effect/2. Replicated: s^2 pooled within runs, se =
    sqrt(4 s^2 sum(1/n_i) / N^2), t with sum(n_i - 1) df; unreplicated: Lenth's pseudo standard error (method 'lenth', significance |t_PSE| >
    t(1 - alpha/2; m/3), no t-tests and no p-values). A missing or repeated run (not a regular fraction) -> InsufficientData 422. For a fraction the
    estimated effects are alias groups, named in `aliases` ({label: [every term in the group]}); `design` says full or fractional. Factor names must be
    unique identifiers (letter first; letters, digits, '_'; at most 20), otherwise BadArgument. Non-finite responses -> BadArgument (the service
    drops and counts them first). centre: replicate responses at the centre point, reported as a separate curvature check."""
    # Turn the factor levels into an array.
    L = np.asarray(levels, dtype="float64")
    # Check whether the levels are not a table of -1 and +1 values.
    if L.ndim != 2 or L.size == 0 or not np.all(np.isin(L, (-1.0, 1.0))):
        # If so, stop with an error.
        raise BadArgument("levels must be a runs x factors matrix with exactly two levels per factor, coded -1 and +1")
    # Read the number of runs and factors.
    n_runs, k = L.shape
    # Use the given factor names, or make A, B, C and so on.
    names = [str(n) for n in names] if names else [chr(65 + i) for i in range(k)]
    # Check whether the number of names differs from the number of factors.
    if len(names) != k:
        # If so, stop with an error.
        raise BadArgument("one name per factor")
    # Check whether the names are not unique or not valid.
    if len(set(names)) != k or any(not FACTOR_NAME_RE.match(n) for n in names):
        # If so, stop with an error.
        raise BadArgument("factor names must be unique identifiers (a letter first, then letters, digits or '_'; at most 20 characters)")
    # Collect the distinct level combinations.
    combos = {tuple(row) for row in L}
    # Check whether this is a full factorial.
    full = len(combos) == 2 ** k and n_runs == 2 ** k
    # Check whether it is not full.
    if not full:
        # Work out whether it is a regular fraction.
        regular = (n_runs < 2 ** k and n_runs >= k + 1 and (n_runs & (n_runs - 1)) == 0 and len(combos) == n_runs and np.allclose(L.T @ L, n_runs * np.eye(k)))
        # Check whether it is not a regular fraction.
        if not regular:
            # If so, stop with an error saying a run is missing or repeated.
            raise InsufficientData(len(combos), 2 ** k, "a run is missing or repeated: effects are not orthogonal (use the regression endpoint)")
    # Start the list of responses per run.
    ys = []
    # Loop over the responses of each run.
    for r in responses:
        # Turn them into an array.
        a = np.asarray(r, dtype="float64")
        # Check whether they are not a list of finite numbers.
        if a.ndim != 1 or not np.all(np.isfinite(a)):
            # If so, stop with an error.
            raise BadArgument("responses must be finite numbers")
        # Add them to the list.
        ys.append(a)
    # Check whether the number of runs does not match, or any run has no response.
    if len(ys) != n_runs or any(len(y) < 1 for y in ys):
        # If so, stop with an error.
        raise InsufficientData(len(ys), n_runs, "every run needs at least one response")
    # Count the responses in each run.
    ni = np.array([len(y) for y in ys], dtype="float64")
    # Work out the average response of each run.
    ybar = np.array([y.mean() for y in ys])
    # Count the runs.
    N = n_runs
    # alias groups: terms with the same (sign-normalised) contrast column are estimated together; the identity column belongs to the mean
    # Start a dictionary of alias groups.
    groups: dict[tuple, list[str]] = {}
    # Start a dictionary of the first term of each group.
    reps: dict[tuple, tuple] = {}
    # Loop over every term.
    for term, comb in _full_factorial_terms(k, names):
        # Work out the contrast column of the term.
        col = np.prod(L[:, list(comb)], axis=1)
        # Make a key from the column, so aliased terms share a key.
        key = tuple((col * col[0]).astype(int))
        # Check whether this is the column of the overall mean.
        if all(v == 1 for v in key):
            # If so, skip it.
            continue
        # Add the term to its group.
        groups.setdefault(key, []).append(term)
        # Remember the first term of the group.
        reps.setdefault(key, comb)
    # Start the list of effects.
    effects = []
    # Loop over each group.
    for key, terms in groups.items():
        # Work out the contrast column of the group.
        col = np.prod(L[:, list(reps[key])], axis=1)
        # Add the group's effect: its contrast times the average responses, divided by half the runs.
        effects.append((terms[0], float(col @ ybar / (N / 2)), terms))
    # Build the alias list for a fractional design.
    aliases = None if full else {t[0]: t for _, _, t in effects if len(t) > 1}
    # Start the result with the number of runs, replicates, grand mean, aliases and design type.
    res = {"n_runs": n_runs, "replicates": int(ni.max()), "grand_mean": float(ybar.mean()), "aliases": aliases, "design": "full" if full else "fractional"}
    # Check whether any run has more than one response.
    if np.any(ni > 1):
        # If so, work out the degrees of freedom of the error.
        df = int(np.sum(ni - 1))
        # Work out the pooled error variance.
        s2 = float(sum(np.sum((y - y.mean()) ** 2) for y in ys) / df)
        # Work out the standard error of an effect.
        se = math.sqrt(4 * s2 * float(np.sum(1 / ni)) / (N * N))
        # Start the list of effect results.
        out = []
        # Loop over each effect.
        for term, e, _ in effects:
            # Work out its t value.
            t = None if se == 0 else e / se
            # Work out its p-value.
            p = None if t is None else float(2 * stats.t.sf(abs(t), df))
            # Add its term, effect, coefficient, error, t value and p-value.
            out.append({"term": term, "effect": e, "coefficient": e / 2, "std_error": se, "t": t, "p_value": p, "significant": bool(p is not None and p < alpha),
                        # Finish the entry with the method used.
                        "method": "replicate_t"})
        # Add the error variance and degrees of freedom to the result.
        res.update(error_variance=s2, error_df=df)
    # Otherwise (no replicates).
    else:
        # Take the sizes of all effects.
        absd = np.abs([e for _, e, _ in effects])
        # Work out a first estimate of the spread.
        s0 = 1.5 * float(np.median(absd))
        # Work out Lenth's pseudo standard error.
        pse = 1.5 * float(np.median(absd[absd < 2.5 * s0])) if np.any(absd < 2.5 * s0) else s0
        # Count the effects.
        m = len(effects)
        # Work out the degrees of freedom of Lenth's method.
        df = m / 3
        # Work out the critical t value.
        crit = float(stats.t.ppf(1 - alpha / 2, df))
        # Start the list of effect results.
        out = []
        # Loop over each effect.
        for term, e, _ in effects:
            # Work out its t value.
            t = None if pse == 0 else e / pse
            # Add its term, effect, coefficient, error and t value, with no p-value.
            out.append({"term": term, "effect": e, "coefficient": e / 2, "std_error": pse, "t": t, "p_value": None,
                        # Add whether it is significant and the method used.
                        "significant": bool(t is not None and abs(t) > crit), "method": "lenth"})
        # Add the standard error, degrees of freedom and a note to the result.
        res.update(pse=pse, lenth_df=df, note="unreplicated: Lenth's pseudo standard error is used (method lenth): no replicate t-tests and no p-values")
    # Add the list of effects to the result.
    res["effects"] = out
    # Check whether centre-point responses were given.
    if centre is not None:
        # Turn them into an array.
        c = np.asarray(centre, dtype="float64")
        # Check whether they are not a non-empty list of finite numbers.
        if c.ndim != 1 or not np.all(np.isfinite(c)) or len(c) == 0:
            # If so, stop with an error.
            raise BadArgument("centre responses must be a non-empty list of finite numbers")
        # Work out the curvature: the average of the runs minus the centre average.
        curv = float(ybar.mean() - c.mean())
        # Start the curvature result.
        cd = {"curvature": curv, "n_centre": len(c), "t": None, "p_value": None}
        # Check whether there are at least 2 centre points with some spread.
        if len(c) >= 2 and c.std(ddof=1) > 0:
            # If so, work out the standard error of the curvature.
            se_c = float(c.std(ddof=1) * math.sqrt(1 / n_runs + 1 / len(c)))
            # Work out the t value.
            cd["t"] = curv / se_c
            # Work out the p-value.
            cd["p_value"] = float(2 * stats.t.sf(abs(cd["t"]), len(c) - 1))
        # Add the curvature result to the result.
        res["curvature"] = cd
    # Return the result.
    return res


# ------------------------------------------------------------------ 108 response surface

# Define a function that fits a second-order response surface model.
def response_surface_model(X, y, centre=None, half_range=None, alpha: float = 0.05) -> dict:
    # Explain the model, the stationary point and the special cases.
    """Second-order model in coded units: y = b0 + sum b_i x_i + sum b_ii x_i^2 + sum b_ij x_i x_j by least squares (QR / lstsq). Stationary point
    x* = -1/2 B^-1 b, y* = b0 + 1/2 x*' b, nature from the eigenvalues of B (all negative maximum, all positive minimum, else saddle). B singular ->
    stationary point None with the steepest-ascent direction. Saturated fit -> no standard errors (flagged). Lack-of-fit F test when X rows repeat.
    Fewer points than terms -> InsufficientData. inside_region: |x*| <= the largest design radius."""
    # Turn the design into a two-dimensional array.
    A = np.atleast_2d(np.asarray(X, dtype="float64"))
    # Check whether it is a single column given as a flat list.
    if A.shape[0] == 1 and np.asarray(X).ndim == 1:
        # If so, turn it into a column.
        A = A.T
    # Turn the responses into an array.
    yv = np.asarray(y, dtype="float64")
    # Read the number of points and factors.
    n, k = A.shape
    # Check whether the numbers of rows differ.
    if len(yv) != n:
        # If so, stop with an error.
        raise BadArgument("X and y need the same number of rows")
    # Check whether any value is not finite.
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(yv))):
        # If so, stop with an error.
        raise BadArgument("X and y must be finite")
    # Check whether half-ranges were given.
    if half_range is not None:
        # If so, turn them into an array.
        hr = np.asarray(half_range, dtype="float64")
        # Check whether they are not valid.
        if hr.shape != (k,) or not np.all(np.isfinite(hr)) or np.any(hr <= 0):
            # If so, stop with an error.
            raise BadArgument("every factor needs a half-range above 0 (a zero half-range cannot convert coded units)")
    # Name the factors x1, x2 and so on.
    names = [f"x{i + 1}" for i in range(k)]
    # Start the model columns with the intercept.
    cols, terms = [np.ones(n)], ["intercept"]
    # Loop over each factor.
    for i in range(k):
        # Add its column (the linear term).
        cols.append(A[:, i])
        # Add its name.
        terms.append(names[i])
    # Loop over each factor again.
    for i in range(k):
        # Add its squared column.
        cols.append(A[:, i] ** 2)
        # Add its name.
        terms.append(f"{names[i]}^2")
    # Loop over each pair of factors.
    for i, j in itertools.combinations(range(k), 2):
        # Add the product column (the interaction).
        cols.append(A[:, i] * A[:, j])
        # Add its name.
        terms.append(f"{names[i]}*{names[j]}")
    # Put the columns together into one matrix.
    D = np.column_stack(cols)
    # Count the model terms.
    pcount = D.shape[1]
    # Check whether there are fewer points than terms.
    if n < pcount:
        # If so, stop with an error.
        raise InsufficientData(n, pcount, "fewer design points than model terms")
    # Fit the model by least squares.
    beta, *_ = np.linalg.lstsq(D, yv, rcond=None)
    # Work out the residuals.
    res = yv - D @ beta
    # Work out the error sum of squares and the total sum of squares.
    sse, sst = float(res @ res), float(np.sum((yv - yv.mean()) ** 2))
    # Work out the degrees of freedom of the error.
    df = n - pcount
    # Check whether the model fits the data exactly (no spare points).
    saturated = df == 0
    # Start with no standard errors or p-values.
    se = p = [None] * pcount
    # Check whether there are spare points.
    if not saturated:
        # If so, work out a helper matrix for the standard errors.
        P = np.linalg.pinv(D)                          # least-squares solver form: (D'D)^+ = P P', no D'D is formed or inverted
        # Work out the standard error of each coefficient.
        se = np.sqrt((sse / df) * np.sum(P ** 2, axis=1))
        # Work out the p-value of each coefficient.
        p = [None if s_ == 0 else float(2 * stats.t.sf(abs(b / s_), df)) for b, s_ in zip(beta, se)]
    # Build the list of coefficients with their estimates, errors and p-values.
    coefs = [{"term": t, "estimate": float(b), "std_error": None if s_ is None else float(s_), "p_value": p_} for t, b, s_, p_ in zip(terms, beta, se, p)]
    # Separate the intercept and the linear coefficients.
    b0, b = float(beta[0]), beta[1:1 + k]
    # Start the matrix of second-order terms.
    B = np.zeros((k, k))
    # Loop over each factor.
    for i in range(k):
        # Put the squared-term coefficient on the diagonal.
        B[i, i] = beta[1 + k + i]
    # Start the position of the interaction coefficients.
    idx = 1 + 2 * k
    # Loop over each pair of factors.
    for i, j in itertools.combinations(range(k), 2):
        # Put half the interaction coefficient in both off-diagonal places.
        B[i, j] = B[j, i] = beta[idx] / 2
        # Move to the next coefficient.
        idx += 1
    # Work out the eigenvalues of the matrix.
    eig = np.linalg.eigvalsh(B)
    # Start the result with the coefficients and R squared.
    out = {"coefficients": coefs, "r_squared": 1 - sse / sst if sst > 0 else None,
           # Add the adjusted R squared, whether the fit is saturated and the eigenvalues.
           "adj_r_squared": None if saturated or sst == 0 else 1 - (sse / df) / (sst / (n - 1)), "saturated": saturated, "eigenvalues": [float(v) for v in eig],
           # Leave the lack-of-fit p-value empty for now.
           "lack_of_fit_p": None}
    # Check whether the matrix is singular.
    if np.linalg.matrix_rank(B, tol=1e-10) < k:
        # If so, give no stationary point.
        out.update(stationary_point_coded=None, stationary_point_natural=None, predicted_at_stationary=None, nature=None, inside_region=None, extrapolation=None,
                   # Give the direction of steepest ascent instead.
                   steepest_ascent=(b / np.linalg.norm(b)).tolist() if np.linalg.norm(b) > 0 else None,
                   # Add a note that explains this.
                   note="B is singular: no stationary point; direction of steepest ascent given")
    # Otherwise.
    else:
        # Work out the stationary point.
        xs = -0.5 * np.linalg.solve(B, b)
        # Decide whether it is a maximum, a minimum or a saddle.
        nature = "maximum" if np.all(eig < 0) else "minimum" if np.all(eig > 0) else "saddle"
        # Work out the largest radius of the design.
        radius = float(np.max(np.linalg.norm(A, axis=1)))
        # Add the stationary point and the predicted value there.
        out.update(stationary_point_coded=[float(v) for v in xs], predicted_at_stationary=float(b0 + 0.5 * xs @ b), nature=nature,
                   # Add whether it is inside the design region.
                   inside_region=bool(np.linalg.norm(xs) <= radius + 1e-12), extrapolation=bool(np.linalg.norm(xs) > radius + 1e-12), steepest_ascent=None,
                   # Add a note when it lies outside the design region.
                   note=None if np.linalg.norm(xs) <= radius + 1e-12 else "the stationary point lies outside the design region: extrapolation, confirm with extra runs",
                   # Add the stationary point in natural units, if the centre is known.
                   stationary_point_natural=None if centre is None else [float(c + h * v) for c, h, v in zip(centre, half_range or [1.0] * k, xs)])
    # Collect the distinct design rows.
    rows = {tuple(r) for r in A.round(12)}
    # Check whether some rows repeat and the model is not saturated.
    if len(rows) < n and not saturated:
        # If so, start groups of repeated rows.
        groups: dict[tuple, list] = {}
        # Loop over each row with its response.
        for r_, yy in zip(map(tuple, A.round(12)), yv):
            # Add the response to its group.
            groups.setdefault(r_, []).append(yy)
        # Work out the pure-error sum of squares.
        ss_pe = sum(float(np.sum((np.array(g) - np.mean(g)) ** 2)) for g in groups.values())
        # Work out the pure-error degrees of freedom.
        df_pe = n - len(groups)
        # Work out the lack-of-fit degrees of freedom.
        df_lof = len(groups) - pcount
        # Check whether the test can be done.
        if df_pe > 0 and df_lof > 0 and ss_pe > 0:
            # If so, work out the F value.
            f = ((sse - ss_pe) / df_lof) / (ss_pe / df_pe)
            # Work out the lack-of-fit p-value.
            out["lack_of_fit_p"] = float(stats.f.sf(f, df_lof, df_pe))
    # Return the result.
    return out


# ------------------------------------------------------------------ 109 Taguchi S/N

# Define a function that works out the Taguchi signal-to-noise ratio.
def taguchi_signal_to_noise_ratio(values, kind: str, target: float | None = None) -> dict:
    # Explain the four types and the special cases.
    """Per-run S/N in dB. larger: -10 log10(mean 1/y^2) (a zero reading -> None, ZERO_RESPONSE; negative -> ValueError); smaller: -10 log10(mean y^2)
    (all zero -> None); nominal: 10 log10(ybar^2/s^2) (s = 0 -> None, ZERO_VARIANCE; one replicate -> InsufficientData); nominal_target: -10
    log10(mean (y - T)^2) (needs a target)."""
    # Turn the values into an array.
    y = np.asarray(values, dtype="float64")
    # Check whether they are not a non-empty list of finite numbers.
    if y.ndim != 1 or len(y) == 0 or not np.all(np.isfinite(y)):
        # If so, stop with an error.
        raise BadArgument("values must be a non-empty finite 1-D sequence")
    # Start the result with the count, mean, spread and type.
    base = {"n": len(y), "mean": float(y.mean()), "s": float(y.std(ddof=1)) if len(y) > 1 else None, "type": kind}      # the type used is echoed
    # Check whether the type is "larger is better".
    if kind == "larger":
        # Check whether any response is negative.
        if np.any(y < 0):
            # If so, stop with an error.
            raise BadArgument("larger-is-better needs non-negative responses")
        # Check whether any response is zero.
        if np.any(y == 0):
            # If so, return no ratio, with the reason ZERO_RESPONSE.
            return {**base, "sn_db": None, "reason": "ZERO_RESPONSE"}
        # Return the ratio worked out for larger-is-better.
        return {**base, "sn_db": float(-10 * math.log10(np.mean(1 / y ** 2))), "reason": None}
    # Check whether the type is "smaller is better".
    if kind == "smaller":
        # Work out the mean of the squared responses.
        m = float(np.mean(y ** 2))
        # Return the ratio, or none if the mean is zero.
        return {**base, "sn_db": None if m == 0 else float(-10 * math.log10(m)), "reason": "PERFECT_RESULT" if m == 0 else None}
    # Check whether the type is "nominal is best".
    if kind == "nominal":
        # Check whether there are fewer than 2 responses.
        if len(y) < 2:
            # If so, stop with an error.
            raise InsufficientData(len(y), 2)
        # Check whether the spread is zero.
        if base["s"] == 0:
            # If so, return no ratio, with the reason ZERO_VARIANCE.
            return {**base, "sn_db": None, "reason": "ZERO_VARIANCE", "note": "no variation observed"}
        # Check whether the mean is zero.
        if y.mean() == 0:
            # If so, return no ratio, with the reason ZERO_MEAN.
            return {**base, "sn_db": None, "reason": "ZERO_MEAN"}
        # Return the ratio worked out for nominal-is-best.
        return {**base, "sn_db": float(10 * math.log10(y.mean() ** 2 / base["s"] ** 2)), "reason": None}
    # Check whether the type is "nominal with a target".
    if kind == "nominal_target":
        # Check whether the target is missing.
        if target is None:
            # If so, stop with an error.
            raise BadArgument("nominal_target needs a target")
        # Work out the mean squared distance from the target.
        m = float(np.mean((y - target) ** 2))
        # Return the ratio, or none if the mean is zero.
        return {**base, "sn_db": None if m == 0 else float(-10 * math.log10(m)), "reason": "PERFECT_RESULT" if m == 0 else None}
    # Stop with an error if the type is not one of the four.
    raise BadArgument("type must be larger, smaller, nominal or nominal_target")


# Define a function that averages the signal-to-noise ratio for each factor level.
def signal_to_noise_effects(levels, sn_values, names=None) -> dict:
    # Explain what is returned.
    """Mean S/N per factor level over the runs with a defined S/N, and the best (highest) level of each factor."""
    # Turn the factor levels into an array.
    L = np.asarray(levels)
    # Turn the ratios into an array, using not-a-number for missing ones.
    sn = np.asarray([np.nan if v is None else v for v in sn_values], dtype="float64")
    # Count the factors.
    k = L.shape[1]
    # Use the given names, or make A, B, C and so on.
    names = list(names) if names else [chr(65 + i) for i in range(k)]
    # Start the list of effects and the best levels.
    eff, best = [], {}
    # Loop over each factor.
    for j in range(k):
        # Loop over each level of the factor.
        for lv in sorted(set(L[:, j].tolist())):
            # Pick the ratios of the runs at this level.
            m = sn[(L[:, j] == lv) & ~np.isnan(sn)]
            # Add the level's mean ratio.
            eff.append({"factor": names[j], "level": lv, "mean_sn": None if len(m) == 0 else float(m.mean())})
        # Collect the levels of this factor that have a ratio.
        cand = [e for e in eff if e["factor"] == names[j] and e["mean_sn"] is not None]
        # Check whether there are any.
        if cand:
            # Save the level with the highest mean ratio as the best level.
            best[names[j]] = max(cand, key=lambda e: e["mean_sn"])["level"]
    # Return the effects and the best levels.
    return {"factor_effects": eff, "best_levels": best}


# The SPC logic sheet places its guard-rail functions here; they live in app/spc/logic.py.
# Import the guard-rail functions from the logic module so they are available here too.
from app.spc.logic import *  # noqa: E402,F401,F403


# ------------------------------------------------------------------ attribute sampling plan from AQL / LTPD

# Define an error used when no sampling plan meets the conditions.
class NoPlanFound(AppError):          # 422 with the closest plan
    # Set its HTTP status code to 422.
    status_code = 422
    # Set its error code.
    code = "NO_PLAN_FOUND"


# Define a function that searches for the smallest sampling plan that meets the quality and risk requirements.
def sampling_plan_search(aql: float, ltpd: float, alpha: float = 0.05, beta: float = 0.10, lot_size: int | None = None, max_n: int = 2000, hypergeometric: bool | None = None) -> dict:
    # Explain the search and the error that is raised when no plan fits.
    """Smallest single sampling plan (n, c) with P_a(AQL) >= 1 - alpha and P_a(LTPD) <= beta (binomial; hypergeometric when a lot size is given and n / N > 0.1).
    For each n the smallest c that protects the producer is taken (it also minimises the consumer's risk). AQL, LTPD, alpha, beta must lie in (0, 1) and AQL < LTPD
    (BadArgument -> 400). When no plan with n <= max_n (or <= N) meets both, NoPlanFound (422) carries the closest plan and its risks."""
    # Loop over the four inputs.
    for name, v in (("aql", aql), ("ltpd", ltpd), ("alpha", alpha), ("beta", beta)):
        # Check whether the input is not a number strictly between 0 and 1.
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 < v < 1:
            # If so, stop with an error.
            raise BadArgument(f"{name} must be a finite number strictly between 0 and 1")
    # Check whether the AQL is not below the LTPD.
    if not aql < ltpd:
        # If so, stop with an error.
        raise BadArgument("AQL must be below LTPD")
    # Check whether max_n is not a valid whole number.
    if isinstance(max_n, bool) or int(max_n) != max_n or max_n < 2 or max_n > 100000:
        # If so, stop with an error.
        raise BadArgument("max_n must be a whole number from 2 to 100 000")
    # Check whether the lot size is given but is not a valid whole number.
    if lot_size is not None and (isinstance(lot_size, bool) or int(lot_size) != lot_size or lot_size < 2):
        # If so, stop with an error.
        raise BadArgument("lot_size must be a whole number of at least 2")
    # Work out the largest sample size to try.
    top = int(min(max_n, lot_size or max_n))

    # Define a helper that gives the chance of acceptance for a plan at defect rate p.
    def pa(n, c, p):
        # Check whether the hypergeometric model is used.
        if lot_size is not None and (hypergeometric if hypergeometric is not None else n / lot_size > 0.1):
            # If so, return the hypergeometric chance.
            return float(stats.hypergeom.cdf(c, lot_size, round(lot_size * p), n))
        # Otherwise, return the binomial chance.
        return float(stats.binom.cdf(c, n, p))
    # Start with no best plan and an infinite gap.
    best, best_gap = None, math.inf
    # Loop over each sample size.
    for n in range(1, top + 1):
        # Start with the smallest c that protects the producer.
        c = int(stats.binom.ppf(1 - alpha, n, aql)) if lot_size is None or n / lot_size <= 0.1 else 0
        # Lower c while the producer is still protected.
        while c > 0 and pa(n, c - 1, aql) >= 1 - alpha:
            # Lower c by one.
            c -= 1
        # Raise c while the producer is not protected.
        while c < n and pa(n, c, aql) < 1 - alpha:
            # Raise c by one.
            c += 1
        # Check whether c has reached n.
        if c >= n:
            # If so, try the next sample size.
            continue
        # Work out the chance of acceptance at the AQL and at the LTPD.
        p1, p2 = pa(n, c, aql), pa(n, c, ltpd)
        # Work out how far the plan is from meeting both risks.
        gap = max(0.0, (1 - alpha) - p1) + max(0.0, p2 - beta)
        # Check whether this plan is closer than the best so far.
        if gap < best_gap - 1e-15:
            # If so, keep it as the best.
            best, best_gap = (n, c, p1, p2), gap
        # Check whether both risks are met.
        if gap == 0:
            # If so, stop searching.
            break
    # Check whether no plan was found at all.
    if best is None:
        # If so, stop with an error.
        raise NoPlanFound("no plan with c < n exists within the limit", reason_code="NO_PLAN")
    # Take the best plan.
    n, c, p1, p2 = best
    # Build the result with the plan, the chances, the risks and the model.
    out = {"n": n, "c": c, "pa_at_aql": p1, "pa_at_ltpd": p2, "producer_risk": 1 - p1, "consumer_risk": p2, "model": "hypergeometric" if (lot_size is not None and n / lot_size > 0.1) else "binomial",
           # Add whether the conditions are met and the largest size tried.
           "meets_conditions": best_gap == 0, "max_n": top}
    # Check whether the plan does not meet both risks.
    if best_gap > 0:
        # If so, stop with an error that carries the closest plan.
        raise NoPlanFound(f"no plan with n <= {top} meets both risks: the closest has n = {n}, c = {c}", closest_plan=out)
    # Return the plan.
    return out


# ------------------------------------------------------------------ full two-level design (seeded run order)

# Set the largest number of factors allowed by default.
DOE_MAX_FACTORS_DEFAULT = 6               # chosen default (not supplied): 2^6 = 64 runs; APP_CONFIG.DOE_MAX_FACTORS overrides


# Define a function that builds a full two-level experimental design.
def full_two_level_design(factors, replicates: int = 1, centre_points: int = 0, seed: int = 12345, randomise: bool = True, max_factors: int = DOE_MAX_FACTORS_DEFAULT) -> dict:
    # Explain the standard order, centre points and the seeded random run order.
    """The full 2^k factorial in standard order (first factor changes fastest) with `replicates` copies, optional centre points (coded 0), and a run order randomised
    with a fixed numpy seed (stored in the result: the same seed gives the same order). Factor names are unique identifiers (letter first, letters / digits / '_', at
    most 20 characters); 2 to max_factors factors (BadArgument -> 400). Fractional designs are not available until their generators are supplied."""
    # Turn the factors into a list of names.
    names = [str(f) for f in factors]
    # Check whether the number of factors is outside the allowed range.
    if len(names) < 2 or len(names) > max_factors:
        # If so, stop with an error.
        raise BadArgument(f"a design needs 2 to {max_factors} factors ({len(names)} given)")
    # Check whether the names are not unique or not valid.
    if len(set(names)) != len(names) or any(not FACTOR_NAME_RE.match(n) for n in names):
        # If so, stop with an error.
        raise BadArgument("factor names must be unique identifiers (a letter first, then letters, digits or '_'; at most 20 characters)")
    # Loop over the replicates and centre points settings.
    for name, v, lo, hi in (("replicates", replicates, 1, 20), ("centre_points", centre_points, 0, 20)):
        # Check whether the setting is not a whole number in its range.
        if isinstance(v, bool) or int(v) != v or not lo <= v <= hi:
            # If so, stop with an error.
            raise BadArgument(f"{name} must be a whole number from {lo} to {hi}")
    # Check whether the seed is not a valid whole number.
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2 ** 32:
        # If so, stop with an error.
        raise BadArgument("seed must be a whole number from 0 to 2^32 - 1")
    # Count the factors.
    k = len(names)
    # Build every combination of low (-1) and high (+1) levels.
    base = [[(-1 if (i >> j) & 1 == 0 else 1) for j in range(k)] for i in range(2 ** k)]
    # Make the runs for each replicate and combination.
    runs = [{"standard_order": i + 1, "replicate": r + 1, "is_centre": False, "levels": dict(zip(names, row))} for r in range(int(replicates)) for i, row in enumerate(base)]
    # Add the centre-point runs, with every factor at level 0.
    runs += [{"standard_order": None, "replicate": None, "is_centre": True, "levels": {n: 0 for n in names}} for _ in range(int(centre_points))]
    # Start with the runs in standard order.
    order = list(range(len(runs)))
    # Check whether the order should be random.
    if randomise:
        # If so, shuffle the runs with the fixed seed.
        order = [int(i) for i in np.random.default_rng(int(seed)).permutation(len(runs))]
    # Number the runs in the new order.
    ordered = [{"run_no": pos + 1, **runs[i]} for pos, i in enumerate(order)]
    # Return the factors, the number of runs, the settings and the seed.
    return {"factors": names, "n_runs": len(ordered), "replicates": int(replicates), "centre_points": int(centre_points), "randomised": bool(randomise), "seed": int(seed),
            # Add the design type and the ordered runs.
            "design": "full_two_level", "runs": ordered,
            # Add notes: run in the order given, do confirmation runs, and fractional designs are not available yet.
            "notes": ["randomised run order: run in the order given", "confirmation runs are needed afterwards", "fractional designs are not available yet (generators not supplied)"]}
