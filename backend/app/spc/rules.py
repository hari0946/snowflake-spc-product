"""The only rule engine. Pure, synchronous, float64, no I/O, no clock.

RULES is the single registry {rule_code: function}; each rule row prompt adds ONE function with
@register("CODE"). A rule function has the signature

    fn(ctx: RuleContext, params: Mapping | None = None) -> list[Signal]

`evaluate` runs the rules of a rule set over ONE segment of one chart: the caller splits the chart at
every limit change and chart restart (so a pattern can never span one), calls evaluate per segment
and maps point_index back to the chart. Excluded rows are already removed from `points`.

Signal = {point_index, rule_code, side, severity, pattern_indices}
  indices are 0-based positions in `points`; pattern_indices are sorted and include point_index;
  side is 'UPPER' | 'LOWER' | None; severity is 'high' | 'medium' | 'low', defined by the rule.

z = (x - CL) / sigma. Zone boundaries j = 1..3, per point:
  with UCL/LCL: CL + j (UCL - CL) / 3 above and CL - j (CL - LCL) / 3 below  (asymmetric / per-point limits)
  without:      CL +/- j sigma
"""
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence, TypedDict

import numpy as np

from app.errors import BadArgument, InvalidInput, RuleNotApplicable

# The chart_type string of a Levey-Jennings chart: the WESTGARD rule set and the Westgard rule codes are restricted to it.
LEVEY_JENNINGS_CHART_TYPE: str | None = "LEVEY_JENNINGS"

SIDES = ("UPPER", "LOWER", None)
SEVERITIES = ("high", "medium", "low")

# rule_code -> display name; each rule row prompt adds its entry. Unlisted codes display as the code.
RULE_NAMES: dict[str, str] = {}


def rule_name(rule_code: str) -> str:
    return RULE_NAMES.get(rule_code, rule_code)


class Signal(TypedDict):
    point_index: int
    rule_code: str
    side: str | None
    severity: str
    pattern_indices: list[int]


@dataclass(frozen=True)
class RuleContext:
    x: np.ndarray            # plotted statistics, float64, shape (N,)
    z: np.ndarray            # (x - cl) / sigma
    cl: float
    sigma: float
    ucl: np.ndarray          # per-point; CL + 3 sigma when no limits were given
    lcl: np.ndarray          # per-point; CL - 3 sigma when no limits were given
    zone_upper: np.ndarray   # shape (3, N): zone_upper[j-1] = upper boundary j
    zone_lower: np.ndarray   # shape (3, N): zone_lower[j-1] = lower boundary j
    comparison: str = "strict"  # APP_CONFIG LIMIT_COMPARISON: 'strict' | 'inclusive'


RuleFn = Callable[[RuleContext, Mapping[str, Any] | None], list[Signal]]

RULES: dict[str, RuleFn] = {}

# rule_set -> ordered rule codes. Filled in by the rule row prompts (each says which sets it joins).
RULE_SETS: dict[str, tuple[str, ...]] = {k: ("beyond_limit",) for k in ("WE", "NELSON", "AIAG", "WESTGARD")}
CUSTOM = "CUSTOM"
RULE_SET_NAMES = (*RULE_SETS, CUSTOM)


def register(rule_code: str) -> Callable[[RuleFn], RuleFn]:
    def deco(fn: RuleFn) -> RuleFn:
        if rule_code in RULES:
            raise ValueError(f"rule {rule_code!r} is already registered")
        RULES[rule_code] = fn
        return fn

    return deco


def make_signal(point_index: int, rule_code: str, side: str | None, severity: str,
                pattern_indices: Sequence[int]) -> Signal:
    """Build a validated signal (use this inside rule functions)."""
    if side not in SIDES:
        raise ValueError(f"side must be one of {SIDES}, got {side!r}")
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")
    pattern = sorted({int(i) for i in pattern_indices} | {int(point_index)})
    return {"point_index": int(point_index), "rule_code": rule_code, "side": side,
            "severity": severity, "pattern_indices": pattern}


def _per_point(value, n: int, name: str) -> np.ndarray:
    a = np.asarray(value, dtype="float64")
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(f"{name} must be a scalar or have one value per point ({n})")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def build_context(points, cl: float, sigma: float, ucl=None, lcl=None, comparison: str = "strict") -> RuleContext:
    x = np.asarray(points, dtype="float64")
    if x.ndim != 1:
        raise ValueError("points must be 1-D")
    if not np.all(np.isfinite(x)):
        raise ValueError("points must be finite (remove NULL/NaN rows first)")
    if not np.isfinite(cl):
        raise ValueError("cl must be finite")
    if not (np.isfinite(sigma) and sigma > 0):
        raise ValueError("sigma must be finite and > 0")
    n = len(x)
    if (ucl is None) != (lcl is None):
        raise ValueError("give both ucl and lcl, or neither")
    j = np.arange(1, 4, dtype="float64")[:, None]
    if ucl is None:
        u = np.full(n, cl + 3.0 * sigma)
        l = np.full(n, cl - 3.0 * sigma)
        up = cl + j * sigma * np.ones(n)
        lo = cl - j * sigma * np.ones(n)
    else:
        u, l = _per_point(ucl, n, "ucl"), _per_point(lcl, n, "lcl")
        if np.any(u <= cl) or np.any(l >= cl):
            raise ValueError("need lcl < cl < ucl")
        up = cl + j * (u - cl) / 3.0
        lo = cl - j * (cl - l) / 3.0
    return RuleContext(x, (x - cl) / sigma, float(cl), float(sigma), u, l, up, lo, comparison)


@register("beyond_limit")
def _beyond_limit(ctx: RuleContext, params: Mapping[str, Any] | None = None) -> list[Signal]:
    """Phase II: a point above the UCL (side UPPER) or below the LCL (side LOWER) of the frozen limits;
    app.spc.subgroups.fixed_limits_phase_ii decides, with ctx.comparison ('strict' or 'inclusive'). Severity 'high'."""
    from app.spc.subgroups import fixed_limits_phase_ii
    sides = fixed_limits_phase_ii(ctx.x, ctx.ucl, ctx.lcl, ctx.comparison)
    return [make_signal(i, "beyond_limit", "UPPER" if s == "high" else "LOWER", "high", [i])
            for i, s in enumerate(sides) if s is not None]


@register("1_3s")
def _one_three_s(ctx: RuleContext, params: Mapping[str, Any] | None = None) -> list[Signal]:
    """Levey-Jennings / Westgard 1_3s (reject): a result beyond the mean +/- 3s lines (UCL / LCL of the chart)."""
    from app.spc.subgroups import fixed_limits_phase_ii
    sides = fixed_limits_phase_ii(ctx.x, ctx.ucl, ctx.lcl, ctx.comparison)
    return [make_signal(i, "1_3s", "UPPER" if sd == "high" else "LOWER", "high", [i]) for i, sd in enumerate(sides) if sd]


@register("1_2s_warning")
def _one_two_s_warning(ctx: RuleContext, params: Mapping[str, Any] | None = None) -> list[Signal]:
    """Westgard 1_2s (warning): a result beyond the mean +/- 2s lines but not beyond +/- 3s (a 1_3s result is a reject, not a
    warning). The 2s lines are CL +/- 2 (UCL - CL) / 3, i.e. zone boundary j = 2."""
    from app.spc.subgroups import fixed_limits_phase_ii
    two = fixed_limits_phase_ii(ctx.x, ctx.zone_upper[1], ctx.zone_lower[1], ctx.comparison)
    three = fixed_limits_phase_ii(ctx.x, ctx.ucl, ctx.lcl, ctx.comparison)
    return [make_signal(i, "1_2s_warning", "UPPER" if sd == "high" else "LOWER", "medium", [i])
            for i, (sd, rj) in enumerate(zip(two, three)) if sd and not rj]


# ----------------------------------------------------------------------------------------------------------------------------------
# Run rules (Western Electric, Nelson, AIAG, Westgard). All comparisons against zone lines and the centre line are strict: a point exactly on a
# line is not counted. z is rounded to 9 decimals only by the callers that compare against limits (beyond_limit); zone arrays carry the
# per-point boundaries, so asymmetric or per-point limits work.

def _p(params, key, default):
    return default if not params or params.get(key) is None else params[key]


def _above(ctx: RuleContext, j: int) -> np.ndarray:
    """x strictly above zone boundary j (j = 0: the centre line)."""
    return ctx.x > (ctx.cl if j == 0 else ctx.zone_upper[j - 1])


def _below(ctx: RuleContext, j: int) -> np.ndarray:
    return ctx.x < (ctx.cl if j == 0 else ctx.zone_lower[j - 1])


def _k_of_m(ctx: RuleContext, code: str, k: int, m: int, j: int, severity: str) -> list[Signal]:
    """At least k of the last m points beyond zone line j on the same side, the current point being one of them."""
    out: list[Signal] = []
    n = len(ctx.x)
    if n < k:                                               # fewer points than the rule counts: not evaluable (see not_evaluable); eval NEL-20
        return out
    for side, flags in (("UPPER", _above(ctx, j)), ("LOWER", _below(ctx, j))):
        for i in range(n):                                  # a window at the start of the segment holds the points available so far
            if not flags[i]:
                continue
            lo = max(0, i - m + 1)
            w = np.flatnonzero(flags[lo:i + 1]) + lo
            if len(w) >= k:
                out.append(make_signal(i, code, side, severity, w.tolist()))
    return out


ON_CENTRE_COARSE_SHARE = 0.10   # more than this share of the points exactly on the centre line points to coarse measurement resolution


def on_centre_share(points, cl: float) -> dict:
    """Share of the plotted points exactly on the centre line. Such a point belongs to neither side, so it ends a one-sided run; a large share
    (above ON_CENTRE_COARSE_SHARE) means the measurement resolution is too coarse for run rules."""
    x = np.asarray(points, dtype="float64")
    n_on = int(np.sum(x == cl))
    share = n_on / len(x) if len(x) else 0.0
    return {"n_points": int(len(x)), "n_on_centre": n_on, "share": share, "coarse_resolution": bool(share > ON_CENTRE_COARSE_SHARE)}


def _run_one_side(ctx: RuleContext, code: str, length: int, severity: str) -> list[Signal]:
    out: list[Signal] = []
    for side, flags in (("UPPER", _above(ctx, 0)), ("LOWER", _below(ctx, 0))):
        run = 0
        for i, f in enumerate(flags):
            run = run + 1 if f else 0
            if run >= length:
                out.append(make_signal(i, code, side, severity, range(i - length + 1, i + 1)))
    return out


def _trend(ctx: RuleContext, code: str, length: int, severity: str, allow_equal: bool = False) -> list[Signal]:
    x, out = ctx.x, []
    d = np.diff(x)
    for side, ok in (("UPPER", d >= 0 if allow_equal else d > 0), ("LOWER", d <= 0 if allow_equal else d < 0)):
        run = 0                                                 # consecutive qualifying steps
        for i in range(1, len(x)):
            run = run + 1 if ok[i - 1] else 0
            if run >= length - 1:
                w = x[i - length + 1:i + 1]
                if allow_equal and np.all(w == w[0]):
                    continue                                    # a flat stretch is not a trend
                out.append(make_signal(i, code, side, severity, range(i - length + 1, i + 1)))
    return out


REBASELINE_OUTCOME = "rebaseline_after_confirmed_improvement"
SIGNAL_OUTCOMES = ("cause_found_and_corrected", "no_cause_found", "false_alarm")


def signal_outcomes(rule_code: str) -> tuple[str, ...]:
    """Outcomes offered when a signal is closed. A stratification signal (15 points within 1 sigma) can mean the variation really fell, so it also
    offers the re-baseline outcome (new limits after a confirmed improvement)."""
    return SIGNAL_OUTCOMES + ((REBASELINE_OUTCOME,) if rule_code == "R8_STRATIFICATION_15" else ())


def trend_near_misses_by_ties(points, length: int = 6) -> dict:
    """How many trend signals a tie prevented: points where a window of `length` non-strictly rising (or falling) values, with at least one tie
    and not all equal, exists but the strict trend rule (every step moves) does not fire. Reported next to the trend rule."""
    x = np.asarray(points, dtype="float64")
    ctx = build_context(x, float(np.mean(x)), float(np.std(x) or 1.0)) if len(x) else None
    if ctx is None:
        return {"length": length, "n_broken_by_ties": 0, "point_indices": []}
    strict = {s["point_index"] for s in _trend(ctx, "T", length, "medium")}
    loose = {s["point_index"] for s in _trend(ctx, "T", length, "medium", allow_equal=True)}
    idx = sorted(loose - strict)
    return {"length": length, "n_broken_by_ties": len(idx), "point_indices": idx}


def _beyond_rounded(ctx: RuleContext, code: str, severity: str = "high") -> list[Signal]:
    """A point beyond its own (per-point) limits: the distance to the limit is rounded to 9 decimals before comparing, so 3.0000000000000004 sigma is
    on the limit, not beyond it. Strict unless ctx.comparison is 'inclusive'."""
    hi = np.round(ctx.x - ctx.ucl, 9)
    lo = np.round(ctx.lcl - ctx.x, 9)
    inc = ctx.comparison == "inclusive"
    out = []
    for i in range(len(ctx.x)):
        if (hi[i] >= 0) if inc else (hi[i] > 0):
            out.append(make_signal(i, code, "UPPER", severity, [i]))
        elif (lo[i] >= 0) if inc else (lo[i] > 0):
            out.append(make_signal(i, code, "LOWER", severity, [i]))
    return out


@register("R1_BEYOND_3S")
def _r1(ctx, params=None):
    """WE1 / Nelson N1: one point beyond the 3-sigma limits themselves (per-point UCL / LCL), strict unless LIMIT_COMPARISON = inclusive.
    A clamped LCL (a limit at its floor) is passed as such by the caller, so a reading cannot fall below it."""
    return _beyond_rounded(ctx, "R1_BEYOND_3S")


@register("R2_2OF3_2S")
def _r2(ctx, params=None):
    """WE2 / Nelson N5: 2 of 3 consecutive points beyond 2 sigma on the same side; the current point is one of them."""
    return _k_of_m(ctx, "R2_2OF3_2S", 2, 3, 2, "medium")


@register("R3_4OF5_1S")
def _r3(ctx, params=None):
    """WE3 / Nelson N6: 4 of 5 consecutive points beyond 1 sigma on the same side; the current point is one of them."""
    return _k_of_m(ctx, "R3_4OF5_1S", 4, 5, 1, "medium")


@register("R4_RUN_8")
def _r4(ctx, params=None):
    """WE4: 8 consecutive points strictly on one side of the frozen centre line (params.length overrides 8)."""
    return _run_one_side(ctx, "R4_RUN_8", int(_p(params, "length", 8)), "medium")


@register("R5_RUN_9")
def _r5(ctx, params=None):
    """Nelson N2: 9 consecutive points strictly on one side of the centre line."""
    return _run_one_side(ctx, "R5_RUN_9", int(_p(params, "length", 9)), "medium")


@register("AIAG_RUN_7")
def _aiag_run(ctx, params=None):
    """AIAG: 7 consecutive points strictly on one side of the centre line."""
    return _run_one_side(ctx, "AIAG_RUN_7", int(_p(params, "length", 7)), "medium")


@register("R6_TREND_6")
def _r6(ctx, params=None):
    """Nelson N3: 6 consecutive points steadily rising or falling (a tie breaks the trend); centre line and sigma are not used."""
    return _trend(ctx, "R6_TREND_6", int(_p(params, "length", 6)), "medium")


@register("AIAG_TREND_7")
def _aiag_trend(ctx, params=None):
    """AIAG: 7 consecutive points steadily rising or falling; params.allow_equal (default false) lets equal consecutive values continue a trend."""
    return _trend(ctx, "AIAG_TREND_7", int(_p(params, "length", 7)), "medium", bool(_p(params, "allow_equal", False)))


@register("R7_ALTERNATING_14")
def _r7(ctx, params=None):
    """Nelson N4: 14 consecutive points alternating up and down (13 non-zero differences, each opposite in sign to the one before)."""
    L = int(_p(params, "length", 14))
    sg = np.sign(np.diff(ctx.x))
    out, run = [], 0                                            # run = alternating differences ending at i
    for i in range(1, len(ctx.x)):
        if sg[i - 1] == 0:
            run = 0
        elif i >= 2 and sg[i - 2] != 0 and sg[i - 1] == -sg[i - 2]:
            run += 1
        else:
            run = 1
        if run >= L - 1:
            out.append(make_signal(i, "R7_ALTERNATING_14", None, "low", range(i - L + 1, i + 1)))
    return out


@register("R8_STRATIFICATION_15")
def _r8(ctx, params=None):
    """Nelson N7: 15 consecutive points within 1 sigma of the centre line; a point exactly on 1 sigma counts as within (eval NEL-29).
    The distance to the line is rounded to 9 decimals, as for the 3-sigma limits."""
    L = int(_p(params, "length", 15))
    if not np.allclose(ctx.ucl - ctx.cl, ctx.cl - ctx.lcl, rtol=1e-9, atol=1e-12):
        return []                                               # the rule needs symmetric zones: with unequal half-widths "within 1 sigma" has no single meaning
    inside = (np.round(ctx.x - ctx.zone_upper[0], 9) <= 0) & (np.round(ctx.zone_lower[0] - ctx.x, 9) <= 0)
    out, run = [], 0
    for i, f in enumerate(inside):
        run = run + 1 if f else 0
        if run >= L:
            out.append(make_signal(i, "R8_STRATIFICATION_15", None, "low", range(i - L + 1, i + 1)))
    return out


@register("R9_MIXTURE_8")
def _r9(ctx, params=None):
    """Nelson N8: 8 consecutive points all more than 1 sigma from the centre line; with require_both_sides (default true) at least one above
    and one below."""
    L = int(_p(params, "length", 8))
    both = bool(_p(params, "require_both_sides", True))
    up, lo = _above(ctx, 1), _below(ctx, 1)
    beyond = up | lo
    out, run = [], 0
    for i, f in enumerate(beyond):
        run = run + 1 if f else 0
        if run >= L:
            w = range(i - L + 1, i + 1)
            if both and not (up[list(w)].any() and lo[list(w)].any()):
                continue
            out.append(make_signal(i, "R9_MIXTURE_8", None, "low", w))
    return out


# --- Westgard (Levey-Jennings charts only) ---

def _wg_sev(params) -> str:
    return "medium" if _p(params, "policy", "reject") == "warning" else "high"


def rule_wording(params=None) -> str:
    """'reject' or 'warning': the wording of a Westgard rule follows the rule set configuration (params.policy, default reject)."""
    return "warning" if _p(params, "policy", "reject") == "warning" else "reject"


@register("WG_1_3S")
def _wg13(ctx, params=None):
    """Westgard 1-3s: one result beyond mean +/- 3 s (strict)."""
    return _beyond_rounded(ctx, "WG_1_3S", _wg_sev(params))


@register("WG_2_2S")
def _wg22(ctx, params=None):
    """Westgard 2-2s: two consecutive results both beyond the same 2 s line (strict)."""
    return _k_of_m(ctx, "WG_2_2S", 2, 2, 2, "high")


@register("WG_R_4S")
def _wgr4(ctx, params=None):
    """Westgard R-4s: one result above +2 s and another below -2 s (either order) within one run. params.run_ids (one id per point) defines the
    runs; without it, or with params.across_runs true, two consecutive results on opposite sides count (the across-run form)."""
    up, lo = _above(ctx, 2), _below(ctx, 2)
    ids = _p(params, "run_ids", None)
    across = bool(_p(params, "across_runs", False))
    if ids is None and not across:
        raise BadArgument("R-4s is judged within one run: give run_ids (one run id per point), or across_runs = true for the across-run form")
    if ids is not None and (len(ids) != len(ctx.x) or any(i is None for i in ids)):
        raise BadArgument("run_ids needs one run id for every point (a missing run id is refused)")
    out = []
    for i in range(1, len(ctx.x)):
        pairs = [i - 1] if across else [j for j in range(i) if ids[j] == ids[i]]
        for j in pairs:
            if (up[i] and lo[j]) or (lo[i] and up[j]):
                out.append(make_signal(i, "WG_R_4S", None, "high", [j, i]))
                break
    return out


@register("WG_4_1S")
def _wg41(ctx, params=None):
    """Westgard 4-1s: four consecutive results beyond the same 1 s line (policy reject or warning is recorded as the severity)."""
    return _k_of_m(ctx, "WG_4_1S", 4, 4, 1, _wg_sev(params))


@register("WG_10_X")
def _wg10x(ctx, params=None):
    """Westgard 10-x: ten consecutive results strictly on one side of the mean."""
    return _run_one_side(ctx, "WG_10_X", int(_p(params, "length", 10)), "medium")


# --- chart-level and time-weighted signals ---

def runs_about_the_median_runs_test(values, min_n: int = 20) -> dict:
    """Wald-Wolfowitz runs about the median (readings on the median dropped): runs, E[R], Var, z, exact / normal p (see distribution_checks.runs_test).
    Fewer than `min_n` readings: statistics shown, verdict None. Not attributed to a single point."""
    from app.spc.distribution_checks import runs_test
    r = runs_test(values)
    r["verdict"] = None if len(values) < min_n or not r["valid"] else ("reject" if r["reject"] else "ok")
    return r


@register("RUNS_MEDIAN")
def _runs_median(ctx, params=None):
    """Chart-level randomness check for run charts: one signal on the last point (side None, severity low) when the runs test rejects (needs 20+
    readings; undefined when all points are on one side of the median)."""
    n = len(ctx.x)
    if n < int(_p(params, "min_n", 20)):
        return []
    r = runs_about_the_median_runs_test(ctx.x.tolist(), int(_p(params, "min_n", 20)))
    return [make_signal(n - 1, "RUNS_MEDIAN", None, "low", range(n))] if r["verdict"] == "reject" else []


def cusum_signal_cusum_chart(x, mu0: float, sigma: float, k: float, h: float, restarts=()) -> dict:
    """Tabular CUSUM: C+ = max(0, x - (mu0 + K) + C+_prev), C- = max(0, (mu0 - K) - x + C-_prev), K = k sigma, H = h sigma; signal when C > H (strict).
    N+ / N- count the points since the sum left zero; shift estimate mu0 +/- (K + C/N). `restarts` are indices at which both sums reset to 0.
    sigma <= 0 -> ValueError. After a signal the sums keep accumulating."""
    if not (sigma > 0 and k >= 0 and h > 0):
        raise ValueError("sigma and h must be above 0 and k >= 0")
    K, H = k * sigma, h * sigma
    cp = cm = 0.0
    npl = nmi = 0
    rs = {int(r) for r in restarts}
    cps, cms, nps, nms, sigs, est = [], [], [], [], [], []
    for i, v in enumerate(np.asarray(x, dtype="float64")):
        if i in rs:
            cp = cm = 0.0
            npl = nmi = 0
        cp = max(0.0, v - (mu0 + K) + cp)
        cm = max(0.0, (mu0 - K) - v + cm)
        npl = npl + 1 if cp > 0 else 0
        nmi = nmi + 1 if cm > 0 else 0
        cps.append(cp); cms.append(cm); nps.append(npl); nms.append(nmi)
        side = "UPPER" if cp > H else "LOWER" if cm > H else None
        sigs.append(side)
        est.append(mu0 + K + cp / npl if side == "UPPER" else mu0 - K - cm / nmi if side == "LOWER" else None)
    return {"c_plus": cps, "c_minus": cms, "n_plus": nps, "n_minus": nms, "signal": sigs, "shift_estimate": est, "K": K, "H": H}


@register("CUSUM_SIGNAL")
def _cusum(ctx, params=None):
    """CUSUM chart alarm (params k, h; centre = mu0, sigma = ctx.sigma): C+ or C- strictly above H = h sigma."""
    r = cusum_signal_cusum_chart(ctx.x, ctx.cl, ctx.sigma, float(_p(params, "k", 0.5)), float(_p(params, "h", 5.0)), _p(params, "restarts", ()))
    return [make_signal(i, "CUSUM_SIGNAL", s, "high", [i]) for i, s in enumerate(r["signal"]) if s]


def ewma_signal_ewma_chart(x, mu0: float, sigma: float, lam: float, L: float, restarts=()) -> dict:
    """z_i = lam x_i + (1 - lam) z_{i-1}, z_0 = mu0; signal when z_i is strictly beyond mu0 +/- L sigma sqrt(lam/(2 - lam) [1 - (1 - lam)^(2i)]), i counted from the
    last restart (a restart resets z to mu0). sigma <= 0 or lam outside (0, 1] -> ValueError."""
    if not (sigma > 0 and 0 < lam <= 1 and L > 0):
        raise ValueError("sigma and L must be above 0 and lambda in (0, 1]")
    z, i0 = mu0, 0
    rs = {int(r) for r in restarts}
    zs, hw, sg = [], [], []
    for i, v in enumerate(np.asarray(x, dtype="float64")):
        if i in rs:
            z, i0 = mu0, i
        z = lam * v + (1 - lam) * z
        w = L * sigma * float(np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * (i - i0 + 1)))))
        zs.append(z); hw.append(w)
        sg.append("UPPER" if z > mu0 + w else "LOWER" if z < mu0 - w else None)
    return {"z": zs, "half_width": hw, "signal": sg}


@register("EWMA_SIGNAL")
def _ewma(ctx, params=None):
    """EWMA chart alarm (params lambda, L; centre = mu0, sigma = ctx.sigma)."""
    r = ewma_signal_ewma_chart(ctx.x, ctx.cl, ctx.sigma, float(_p(params, "lambda", 0.2)), float(_p(params, "L", 3.0)), _p(params, "restarts", ()))
    return [make_signal(i, "EWMA_SIGNAL", s, "high", [i]) for i, s in enumerate(r["signal"]) if s]


RULE_NAMES.update({
    "beyond_limit": "One point beyond the control limits", "R1_BEYOND_3S": "WE1 / N1: one point beyond 3 sigma",
    "R2_2OF3_2S": "WE2 / N5: 2 of 3 beyond 2 sigma", "R3_4OF5_1S": "WE3 / N6: 4 of 5 beyond 1 sigma", "R4_RUN_8": "WE4: 8 in a row on one side",
    "R5_RUN_9": "N2: 9 in a row on one side", "R6_TREND_6": "N3: 6 in a row rising or falling", "R7_ALTERNATING_14": "N4: 14 in a row alternating",
    "R8_STRATIFICATION_15": "N7: 15 in a row within 1 sigma", "R9_MIXTURE_8": "N8: 8 in a row beyond 1 sigma, none within",
    "AIAG_RUN_7": "AIAG: 7 in a row on one side", "AIAG_TREND_7": "AIAG: 7 in a row rising or falling", "WG_1_3S": "Westgard 1-3s",
    "WG_2_2S": "Westgard 2-2s", "WG_R_4S": "Westgard R-4s", "WG_4_1S": "Westgard 4-1s", "WG_10_X": "Westgard 10-x", "RUNS_MEDIAN": "Runs about the median",
    "CUSUM_SIGNAL": "CUSUM signal", "EWMA_SIGNAL": "EWMA signal", "1_3s": "Westgard 1-3s (Levey-Jennings)", "1_2s_warning": "Westgard 1-2s warning"})

# Rule sets (ordered). 'beyond_limit' is the engine's one-point-beyond-limits rule (same condition as R1_BEYOND_3S).
RULE_SETS.update({
    "WE": ("beyond_limit", "R2_2OF3_2S", "R3_4OF5_1S", "R4_RUN_8"),
    "NELSON": ("beyond_limit", "R5_RUN_9", "R6_TREND_6", "R7_ALTERNATING_14", "R2_2OF3_2S", "R3_4OF5_1S", "R8_STRATIFICATION_15", "R9_MIXTURE_8"),
    "AIAG": ("beyond_limit", "AIAG_RUN_7", "AIAG_TREND_7"),
    "WESTGARD": ("WG_1_3S", "WG_2_2S", "WG_R_4S", "WG_4_1S", "WG_10_X"),
})

# rule_code -> (family, probability that one window of in-control normal independent points shows the pattern), as given with each rule
RULE_INFO: dict[str, tuple[str, float | None]] = {
    "beyond_limit": ("limit", 0.0026998), "R1_BEYOND_3S": ("limit", 0.0026998), "R2_2OF3_2S": ("zone", 0.003058), "R3_4OF5_1S": ("zone", 0.005532),
    "R4_RUN_8": ("run", 0.0078125), "R5_RUN_9": ("run", 0.00390625), "R6_TREND_6": ("trend", 0.002778), "R7_ALTERNATING_14": ("alternating", 0.004574),
    "R8_STRATIFICATION_15": ("zone", 0.003261), "R9_MIXTURE_8": ("zone", 0.0001028), "AIAG_RUN_7": ("run", 0.015625), "AIAG_TREND_7": ("trend", 0.000397),
    "WG_1_3S": ("westgard", 0.0027), "WG_2_2S": ("westgard", 0.001035), "WG_R_4S": ("westgard", 0.001035), "WG_4_1S": ("westgard", 0.001267),
    "WG_10_X": ("westgard", 0.001953), "RUNS_MEDIAN": ("chart", None), "CUSUM_SIGNAL": ("cusum", None), "EWMA_SIGNAL": ("ewma", None),
    "1_3s": ("westgard", 0.0027), "1_2s_warning": ("westgard", None)}

# --- which rules may be used on which charts ---
WESTGARD_CODES = frozenset({"WG_1_3S", "WG_2_2S", "WG_R_4S", "WG_4_1S", "WG_10_X"})
AIAG_RULE_CODES = frozenset({"AIAG_RUN_7", "AIAG_TREND_7"})
DEFAULT_AIAG_EDITION = "AIAG SPC Reference Manual, 2nd edition"


def rule_edition(rule_code: str, configured: str | None = None) -> str | None:
    """The AIAG edition a rule follows (recorded with the rule); `configured` is APP_CONFIG.AIAG_EDITION. None for rules of other families."""
    if rule_code not in AIAG_RULE_CODES:
        return None
    return configured or DEFAULT_AIAG_EDITION


def rule_arl(rule_code: str) -> float | None:
    """In-control ARL of one rule on its own: 1 / (probability of the pattern in one window of independent normal points). None for rules without one."""
    prob = RULE_INFO.get(rule_code, (None, None))[1]
    return None if not prob else 1.0 / prob


PATTERN_CODES = frozenset({"R2_2OF3_2S", "R3_4OF5_1S", "R4_RUN_8", "R5_RUN_9", "R6_TREND_6", "R7_ALTERNATING_14", "R8_STRATIFICATION_15", "R9_MIXTURE_8",
                           "AIAG_RUN_7", "AIAG_TREND_7"})
RUN_LENGTH_VARIANTS = frozenset({"R4_RUN_8", "R5_RUN_9", "AIAG_RUN_7"})          # one run-length variant per chart
TREND_VARIANTS = frozenset({"R6_TREND_6", "AIAG_TREND_7"})                        # one trend-length variant per chart


RUN_CHART_TYPE = "RUN_CHART"          # the chart type of a run chart: points about the median, no control limits


class RuleNotAllowed(InvalidInput):
    code = "RULE_NOT_ALLOWED_FOR_CHART_TYPE"


class RuleConflict(InvalidInput):
    """409: two run-length (or two trend) variants enabled on one chart."""
    status_code = 409
    code = "RULE_CONFLICT"


def check_rules_for_chart(codes, chart_type: str | None) -> None:
    """400 RULE_NOT_ALLOWED_FOR_CHART_TYPE when a rule does not fit the chart (Westgard codes on a non-Levey-Jennings chart, pattern rules on
    CUSUM / EWMA / smoothed charts, CUSUM_SIGNAL / EWMA_SIGNAL off their own chart); 400 RULE_CONFLICT when two run-length or two trend variants are
    enabled together."""
    codes = list(codes)
    if len([c for c in codes if c in RUN_LENGTH_VARIANTS]) > 1:
        raise RuleConflict("only one run-length rule (R4_RUN_8, R5_RUN_9, AIAG_RUN_7) can be enabled on a chart")
    if len([c for c in codes if c in TREND_VARIANTS]) > 1:
        raise RuleConflict("only one trend rule (R6_TREND_6, AIAG_TREND_7) can be enabled on a chart")
    if chart_type is None:
        return
    from app.spc.charts import CHART_TYPES
    ct = CHART_TYPES.get(chart_type)
    smoothed = bool(ct and (ct.ewma or ct.cusum or ct.ewma_pred or ct.uses_span))
    for c in codes:
        bad = None
        if ct is not None and ct.modified and c != "beyond_limit":
            raise RuleNotApplicable(f"rule {c} is not applicable on a modified-limits chart: the limits are set by the specification, so only beyond_limit is used")
        if c in WESTGARD_CODES and chart_type != LEVEY_JENNINGS_CHART_TYPE:
            bad = "applies only to Levey-Jennings charts"
        elif c in PATTERN_CODES and smoothed:
            raise RuleNotApplicable(f"rule {c} is not valid on cumulative or smoothed statistics (EWMA, CUSUM, moving average)")
        elif c == "RUNS_MEDIAN" and chart_type != RUN_CHART_TYPE:
            bad = "applies only to run charts (charts without control limits)"
        elif c == "CUSUM_SIGNAL" and not (ct and ct.cusum):
            bad = "applies only to CUSUM charts"
        elif c == "EWMA_SIGNAL" and not (ct and ct.ewma):
            bad = "applies only to EWMA charts"
        if bad:
            raise RuleNotAllowed(f"rule {c} {bad}")


MIN_POINTS = {"beyond_limit": 1, "R1_BEYOND_3S": 1, "R2_2OF3_2S": 2, "R3_4OF5_1S": 4, "R4_RUN_8": 8, "R5_RUN_9": 9, "AIAG_RUN_7": 7, "R6_TREND_6": 6, "AIAG_TREND_7": 7,
              "R7_ALTERNATING_14": 14, "R8_STRATIFICATION_15": 15, "R9_MIXTURE_8": 8, "WG_1_3S": 1, "WG_2_2S": 2, "WG_R_4S": 2, "WG_4_1S": 4, "WG_10_X": 10,
              "RUNS_MEDIAN": 20, "CUSUM_SIGNAL": 1, "EWMA_SIGNAL": 1, "1_3s": 1, "1_2s_warning": 1}
LENGTH_PARAM_RULES = {"R4_RUN_8": 8, "R5_RUN_9": 9, "AIAG_RUN_7": 7, "WG_10_X": 10}
RUN_LENGTH_RANGE = (5, 15)
BOOL_PARAMS = ("require_both_sides", "allow_equal", "across_runs")
# every option some rule reads; anything else is a typing mistake that would otherwise be ignored without a word (eval NEL-45)
KNOWN_PARAMS = frozenset(BOOL_PARAMS) | {"length", "policy", "run_ids", "min_n", "k", "h", "restarts", "lambda", "L"}
RULE_HINTS = {
    "R7_ALTERNATING_14": "alternation is a known sign of over-stratified data (two streams mixed, or alternating by design): check the subgrouping",
    "R8_STRATIFICATION_15": "too-wide limits (an inflated sigma estimate) make this rule fire: check the sigma estimate and the subgrouping",
}


def min_points(code: str, params: Mapping[str, Any] | None = None) -> int:
    """The number of points a rule needs before it can be evaluated (a length parameter overrides the default window)."""
    base = MIN_POINTS.get(code, 1)
    if code in LENGTH_PARAM_RULES and params and params.get("length") is not None:
        return int(params["length"])
    if code in ("R6_TREND_6", "AIAG_TREND_7", "R7_ALTERNATING_14", "R8_STRATIFICATION_15", "R9_MIXTURE_8") and params and params.get("length") is not None:
        return int(params["length"])
    return base


def not_evaluable(codes_with_params, n_points: int) -> list[dict]:
    """Rules that cannot be evaluated because the limit period holds fewer points than their window: [{rule_code, min_points, n_points, reason_code}]."""
    out = []
    for c, p in codes_with_params:
        need = min_points(c, p)
        if n_points < need:
            out.append({"rule_code": c, "min_points": need, "n_points": int(n_points), "reason_code": "TOO_FEW_POINTS"})
    return out


def check_rule_params(plan) -> None:
    """Rule options are validated: run lengths are whole numbers from 5 to 15, flags are booleans, a Westgard policy is 'reject' or 'warning'."""
    for code, params in plan:
        if not params:
            continue
        if not isinstance(params, Mapping):
            raise BadArgument(f"rule {code}: params must be an object")
        unknown = sorted(str(k)[:20] for k in params if k not in KNOWN_PARAMS)
        if unknown:
            raise BadArgument(f"rule {code}: unknown option {', '.join(unknown[:5])}")
        for k in BOOL_PARAMS:
            if k in params and not isinstance(params[k], bool):
                raise BadArgument(f"rule {code}: {k} must be true or false (got {str(params[k])[:20]})")
        if "policy" in params and params["policy"] not in ("reject", "warning"):
            raise BadArgument(f"rule {code}: policy must be reject or warning (got {str(params['policy'])[:20]})")
        if "length" in params:
            v = params["length"]
            lo, hi = RUN_LENGTH_RANGE
            if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
                if code in LENGTH_PARAM_RULES or code in ("R6_TREND_6", "AIAG_TREND_7", "R7_ALTERNATING_14", "R8_STRATIFICATION_15", "R9_MIXTURE_8"):
                    raise BadArgument(f"rule {code}: length must be a whole number from {lo} to {hi} (got {str(v)[:20]})")


def _check_signal(s: Signal, n: int, code: str) -> None:
    idx = s["pattern_indices"]
    ok = (s["rule_code"] == code and s["side"] in SIDES and s["severity"] in SEVERITIES
          and 0 <= s["point_index"] < n and idx == sorted(set(idx)) and s["point_index"] in idx
          and all(0 <= i < n for i in idx))
    if not ok:
        raise ValueError(f"rule {code!r} returned an invalid signal: {s!r}")


def _plan(rule_set: str, custom_rules: Sequence[Mapping[str, Any]] | None, chart_type: str | None
          ) -> list[tuple[str, Mapping[str, Any] | None]]:
    if rule_set == CUSTOM:
        plan = [(r["rule_code"], r.get("params")) for r in (custom_rules or []) if r.get("enabled", True)]
        check_rule_params(plan)
    elif rule_set in RULE_SETS:
        if (rule_set == "WESTGARD" and LEVEY_JENNINGS_CHART_TYPE is not None
                and chart_type != LEVEY_JENNINGS_CHART_TYPE):
            raise InvalidInput("rule set WESTGARD applies only to Levey-Jennings charts")
        # the named rule set has no run column to read: R-4s uses the across-run form (two neighbouring results on opposite sides)
        plan = [(code, {"across_runs": True} if code == "WG_R_4S" else None) for code in RULE_SETS[rule_set]]
    else:
        raise InvalidInput(f"unknown rule_set {rule_set!r}; expected one of {RULE_SET_NAMES}")
    for code, _ in plan:
        if code not in RULES:
            raise InvalidInput(f"unknown rule_code {code!r}")
    if rule_set == CUSTOM:
        check_rules_for_chart([c for c, _ in plan], chart_type)
    else:                                                        # a named set quietly skips the rules that do not fit this chart type
        def fits(code):
            try:
                check_rules_for_chart([code], chart_type)
                return True
            except (RuleNotAllowed, RuleNotApplicable):
                return False
        plan = [(c, p) for c, p in plan if fits(c)] if rule_set != "WESTGARD" else plan
    return plan


def evaluate(points, cl: float, sigma: float, rule_set: str, ucl=None, lcl=None, *,
             chart_type: str | None = None,
             custom_rules: Sequence[Mapping[str, Any]] | None = None,
             limit_comparison: str = "strict") -> list[Signal]:
    """Run the rule set over one segment. ucl/lcl: scalar or one value per point, both or neither.
    custom_rules ({rule_code, enabled, params}, as in CTRL_CHART_RULE) is used only for 'CUSTOM'."""
    plan = _plan(rule_set, custom_rules, chart_type)
    ctx = build_context(points, cl, sigma, ucl, lcl, limit_comparison)
    n = len(ctx.x)
    out: list[Signal] = []
    if n:
        for code, params in plan:
            for s in RULES[code](ctx, params):
                _check_signal(s, n, code)
                out.append(s)
    out.sort(key=lambda s: (s["point_index"], s["rule_code"], s["side"] or ""))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------
# The rules sheet names the rule functions; each is the registered rule under its own name (rule_code in the comment).
rule_1_one_point_beyond_3_sigma = _r1                      # R1_BEYOND_3S
rule_2_2_of_3_beyond_2_sigma = _r2                         # R2_2OF3_2S
rule_3_4_of_5_beyond_1_sigma = _r3                         # R3_4OF5_1S
rule_4_8_in_a_row_on_one_side = _r4                        # R4_RUN_8
rule_5_9_in_a_row_on_one_side = _r5                        # R5_RUN_9
rule_6_6_in_a_row_rising_or_falling = _r6                  # R6_TREND_6
rule_7_14_in_a_row_alternating = _r7                       # R7_ALTERNATING_14
rule_8_15_in_a_row_within_1_sigma = _r8                    # R8_STRATIFICATION_15
rule_9_8_in_a_row_beyond_1_sigma_none_within = _r9         # R9_MIXTURE_8
rule_7_in_a_row_on_one_side = _aiag_run                    # AIAG_RUN_7
rule_7_in_a_row_rising_or_falling = _aiag_trend            # AIAG_TREND_7
rule_1_3s = _wg13                                          # WG_1_3S
rule_2_2s = _wg22                                          # WG_2_2S
rule_r_4s = _wgr4                                          # WG_R_4S
rule_4_1s = _wg41                                          # WG_4_1S
rule_10_x = _wg10x                                         # WG_10_X
runs_about_the_median = runs_about_the_median_runs_test    # RUNS_MEDIAN (statistics); the registered rule is _runs_median
cusum_signal = _cusum                                      # CUSUM_SIGNAL
ewma_signal = _ewma                                        # EWMA_SIGNAL
