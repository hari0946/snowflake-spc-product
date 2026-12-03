"""SPC logic sheet: the guard rails. Pure decision functions (no I/O); the services and routes feed them and enforce their verdicts.
Re-exported from app.spc.supporting, where the sheet places them."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from app.errors import InsufficientData, PreconditionFailed
from app.spc import capability as cap


# ------------------------------------------------------------------ 1 common cause and special cause

def common_cause_and_special_cause(has_frozen_limits: bool, signals, window_points: int = 25) -> dict:
    """A special cause is, by definition, a signal produced by the rule engine against frozen limits; everything else is common cause. `signals` are the
    signals of the last `window_points` points: dicts with 'status' (None / 'open' / 'acknowledged' / 'in_action' / 'closed') and optionally 'detected_at'.
    status 'trial' without frozen limits, 'signal' while any signal is still open (unacknowledged), else 'in_control'. An acknowledged signal is kept
    (never deleted) but no longer keeps the chart in 'signal'."""
    if not has_frozen_limits:                       # no frozen limits: no status at all (never 'in_control')
        return {"status": None, "reason_code": "LIMITS_NOT_FROZEN", "open_signals": 0, "last_signal_at": None, "window_points": window_points}
    opened = [s for s in signals if (s.get("status") or "open") == "open"]
    times = [s["detected_at"] for s in signals if s.get("detected_at") is not None]
    return {"status": "signal" if opened else "in_control", "reason_code": None, "open_signals": len(opened), "last_signal_at": max(times) if times else None,
            "window_points": window_points}


# ------------------------------------------------------------------ 2 rational subgrouping

def rational_subgrouping(subgroups: dict, max_span_s: float | None = None) -> dict:
    """subgroups: {subgroup_id: {"keys": {"machine": [...], "product": [...], "shift": [...], "operator": [...]}, "times": [seconds]}}. A subgroup is mixed
    when its readings do not share one machine, product or shift, or span more than max_span_s (reason 'span'). A change of operator is a warning (not
    mixed). A key list that is missing or contains None cannot be verified (listed in `unverifiable`). One-reading subgroups are not audited. A subgroup flagged multi_cavity is routed to the three-way chart (listed in `routed`), never blocked."""
    mixed, warnings, unverifiable, audited, routed = [], {}, set(), 0, []
    for sid, g in subgroups.items():
        if g.get("multi_cavity"):                    # a deliberate within-subgroup structure (cavities, heads) is not "mixed": use the three-way chart
            routed.append({"subgroup_id": sid, "route_to": "THREE_WAY"})
            continue
        keys = g.get("keys") or {}
        times = list(g.get("times") or [])
        n = max([len(v) for v in keys.values() if v is not None] + [len(times)] + [0])
        if n < 2:
            continue
        audited += 1
        reasons = []
        for name in ("machine", "product", "shift"):
            vals = keys.get(name)
            if vals is None or any(v is None for v in vals):
                unverifiable.add(name)
            elif len(set(vals)) > 1:
                reasons.append(name)
        op = keys.get("operator")
        if op is None:
            unverifiable.add("operator")
        elif len(set(op)) > 1:
            warnings[sid] = ["operator"]
        if max_span_s is not None and times and (max(times) - min(times)) > max_span_s:
            reasons.append("span")
        if reasons:
            mixed.append({"subgroup_id": sid, "reasons": reasons})
    return {"n_subgroups": audited, "n_mixed": len(mixed), "mixed": mixed, "pct_mixed": 100 * len(mixed) / audited if audited else 0.0,
            "warnings": warnings, "unverifiable": sorted(unverifiable), "routed": routed}


# ------------------------------------------------------------------ 3 check the spread chart first

def check_the_spread_chart_first(unresolved_spread_signals_in_window: int, unresolved_spread_signals_in_baseline: int = 0) -> dict:
    """spread_in_control = no unresolved beyond-limit signal on the spread panel in the window and none in the baseline behind the limits (a spread signal with
    a recorded cause and an excluded subgroup is resolved and no longer counted by the caller). interpretation_blocked = not spread_in_control; the centre
    panel then carries no signals (see centre_signals) and limits cannot be frozen from the blocked baseline."""
    ok = unresolved_spread_signals_in_window == 0 and unresolved_spread_signals_in_baseline == 0
    reason = None if ok else ("SPREAD_OUT_OF_CONTROL_IN_BASELINE" if unresolved_spread_signals_in_baseline else "RANGE_OUT_OF_CONTROL")
    return {"spread_chart_in_control": ok, "interpretation_blocked": not ok, "blocked_reason": reason}


def centre_signals(blocked: bool, signals: list) -> list:
    return [] if blocked else list(signals)


# ------------------------------------------------------------------ 4 Phase I and Phase II

def limit_state(row: dict | None) -> str:
    """'trial' (computed, not frozen: no locked row), 'frozen' (locked, open-ended) or 'superseded' (VALID_TO set)."""
    if row is None or not row.get("LOCKED_BY"):
        return "trial"
    return "superseded" if row.get("VALID_TO") is not None else "frozen"


def phase_i_and_phase_ii(values, has_cause, max_passes: int = 3) -> dict:
    """Phase I on individual readings (I-MR limits): compute, flag points beyond the limits, exclude only the flagged points that have a documented cause,
    recompute; at most 3 passes. Returns every pass {cl, ucl, lcl, sigma, n, flagged, excluded} and the final one. A flagged point without a cause stays
    in the data (the baseline is then not stable)."""
    from app.spc import charts as chart_types
    if not 1 <= max_passes <= 3:
        raise ValueError("Phase I allows at most 3 passes")
    x = np.asarray(values, dtype="float64")
    cause = np.asarray(has_cause, dtype=bool)
    keep = np.ones(len(x), dtype=bool)
    passes = []
    for _ in range(max_passes):
        idx = np.flatnonzero(keep)
        lim = chart_types.imr_limits(x[idx])
        flagged = [int(idx[j]) for j, v in enumerate(x[idx]) if v > lim.ucl or v < lim.lcl]
        drop = [i for i in flagged if cause[i]]
        passes.append({"pass": len(passes) + 1, "cl": lim.cl, "ucl": lim.ucl, "lcl": lim.lcl, "sigma": lim.sigma, "n": len(idx), "flagged": flagged, "excluded": drop})
        if not drop:
            break
        keep[drop] = False
    last = passes[-1]
    return {"passes": passes, "final": last, "unexplained": [i for i in last["flagged"] if not cause[i]], "stable": not last["flagged"]}


# ------------------------------------------------------------------ 5 control limits are not specification limits

SPEC_LINE_CHARTS = frozenset({"I_MR", "I_OVERALL", "RUN_CHART", "PRE_CONTROL", "HISTOGRAM", "TREND", "RESIDUAL_AR1", "ZMR"})


def control_limits_are_not_specification_limits(chart_type: str, lsl=None, usl=None, target=None) -> dict:
    """Specification lines may be drawn on charts of individual values only (I chart, run chart, histogram, pre-control), never on charts of subgroup
    statistics (X-bar, median, R, S, EWMA of means). Returns {spec_lines: {lsl, usl, target} | None, allows_spec_lines}."""
    allowed = chart_type in SPEC_LINE_CHARTS
    return {"allows_spec_lines": allowed, "spec_lines": {"lsl": lsl, "usl": usl, "target": target} if allowed and (lsl is not None or usl is not None) else None}


def natural_process_limits(mean: float, sigma_within: float) -> tuple[float, float]:
    """x-double-bar +/- 3 sigma_w (not the X-bar limits, which use sigma_w / sqrt(n)): the range to compare with the specification."""
    return mean - 3 * sigma_within, mean + 3 * sigma_within


def check_manual_limits(lcl: float, ucl: float, lsl=None, usl=None, tol: float = 1e-9) -> None:
    """Standards-given limits must not simply be the specification: ValueError('LIMITS_EQUAL_SPEC') when they coincide with it."""
    if not ucl > lcl:
        raise ValueError("ucl must be above lcl")
    hit_u = usl is not None and abs(ucl - usl) <= tol
    hit_l = lsl is not None and abs(lcl - lsl) <= tol
    if (hit_u and hit_l) or (hit_u and lsl is None) or (hit_l and usl is None):
        raise ValueError("LIMITS_EQUAL_SPEC")


# ------------------------------------------------------------------ 6 in control is not the same as capable

def in_control_is_not_the_same_as_capable(has_frozen_limits_covering_window: bool | None, n_signals: int, spread_in_control: bool = True) -> dict:
    """stability 'unknown' without a chart or on trial limits (amber), 'unstable' with an unresolved signal in the window or an out-of-control spread panel,
    else 'stable'. Capability indices (Cp, Cpk, expected PPM) are flagged 'not_predictive' unless stable; Pp / Ppk and observed PPM stay valid
    descriptions of the past."""
    if not has_frozen_limits_covering_window:
        st = "unknown"
    elif n_signals > 0 or not spread_in_control:
        st = "unstable"
    else:
        st = "stable"
    return {"stability": st, "stability_ok": st == "stable", "n_signals": n_signals, "capability_flag": None if st == "stable" else "not_predictive"}


# ------------------------------------------------------------------ 7 short-term and long-term variation

@dataclass(frozen=True)
class KindedSigma:
    value: float
    kind: str                      # 'within' | 'overall'
    method: str | None = None


def cp_index_requires_within(sigma: KindedSigma, lsl, usl) -> float | None:
    """Cp (also CPU, CPL, Cr, control limits) accepts only a within sigma: an overall sigma raises ValueError."""
    if sigma.kind != "within":
        raise ValueError("Cp needs a within (short-term) sigma, not an overall one")
    return cap.cp(sigma.value, lsl, usl)


def pp_index_requires_overall(sigma: KindedSigma, lsl, usl) -> float | None:
    """Pp (also Ppk, PPU, PPL, Pr, default Cpm, expected PPM as delivered) accepts only an overall sigma."""
    if sigma.kind != "overall":
        raise ValueError("Pp needs an overall (long-term) sigma, not a within one")
    return cap.cp(sigma.value, lsl, usl)


def short_term_and_long_term_variation(sigma_within: KindedSigma, sigma_overall: KindedSigma, cpk: float | None = None, ppk: float | None = None) -> dict:
    """overall / within (and Ppk / Cpk) as the stability indicator; above about 1.3 the process moved between subgroups. Ratios below 1 are reported as is."""
    if sigma_within.kind != "within" or sigma_overall.kind != "overall":
        raise ValueError("pass the within sigma first and the overall sigma second")
    ratio = None if not sigma_within.value > 0 else sigma_overall.value / sigma_within.value
    moved = bool(ratio is not None and ratio > 1.3)
    return {"overall_over_within": ratio, "reason_code": None if ratio is not None else "ZERO_WITHIN_SIGMA", "ppk_over_cpk": None if not cpk or ppk is None else ppk / cpk, "between_subgroup_movement": moved,
            "message": "process moves between subgroups" if moved else None}


# ------------------------------------------------------------------ 8 independence assumption

INDEPENDENCE_REMEDIES = ["longer sampling interval", "residual (AR(1)) chart", "EWMA prediction chart", "individuals chart with overall-sigma limits plus a trend test"]


def independence_assumption(values, min_n: int = 30, times=None) -> dict:
    """Lag-1 autocorrelation of the plotted baseline points. NaN / Inf readings are dropped and counted (n_dropped) first. n < min_n: 'not_assessed' (no
    classification). Zero variance: valid False, reason ZERO_VARIANCE. |r1| <= 1.96/sqrt(n) 'independent'; <= 0.5 'weak'; above 'strong'. A significant
    Mann-Kendall trend (n >= 8) is named: 'trend, not autocorrelation' with a pointer to the trend chart. A negative r1 beyond the bound adds a warning. With
    `times`, sampling_regular False (flagged) when the gap CV exceeds 0.5. Recommendation for 'strong' (in order): longer sampling interval, residual (AR(1))
    chart, EWMA prediction chart, individuals with overall-sigma limits."""
    from app.spc import distribution_checks as dc
    raw = np.asarray(values, dtype="float64")
    ok = np.isfinite(raw)
    x, n_dropped = raw[ok], int((~ok).sum())
    n = len(x)
    reg = True
    if times is not None and len(times) == len(raw):
        t = np.asarray([float(v) if isinstance(v, (int, float, np.integer, np.floating)) else np.datetime64(v, "s").astype("int64") for v in np.asarray(times, dtype=object)[ok]], dtype="float64")
        gaps = np.diff(t)
        reg = bool(len(gaps) == 0 or gaps.mean() == 0 or gaps.std() / gaps.mean() <= 0.5)
    base = {"r1": None, "n": n, "n_dropped": n_dropped, "classification": "not_assessed", "recommendation": None, "recommendations": [], "warnings": [],
            "trend_detected": False, "valid": True, "reason_code": None, "sampling_regular": reg, "explanation": None}
    if not reg:
        base["warnings"] = ["IRREGULAR_SAMPLING_INTERVALS"]
    if n >= 1 and np.ptp(x) == 0:
        return {**base, "valid": False, "reason_code": "ZERO_VARIANCE"}
    if n < min_n or n < 3:
        return base
    r1 = float(dc._acf(x, 1)[0])
    bound = 1.96 / math.sqrt(n)
    mk = dc.mann_kendall_trend_test(x, min_n=3) if n >= 8 else None
    trend = bool(mk and mk["p_value"] < 0.05)
    cls = "independent" if abs(r1) <= bound else "weak" if abs(r1) <= 0.5 else "strong"
    warns = base["warnings"] + (["NEGATIVE_AUTOCORRELATION_OVER_ADJUSTMENT_OR_MIXED_STREAMS"] if r1 < -bound else [])
    rec = None
    recs: list[str] = []
    expl = None
    if trend and cls != "independent":
        expl = "trend, not autocorrelation: the lag-1 correlation is produced by the trend; look at the trend chart"
    if cls == "strong":
        rec = "trend chart" if trend else ("longer sampling interval, a residual (AR(1)) chart, an EWMA prediction chart, or an individuals chart with overall-sigma limits plus a trend test")
        recs = INDEPENDENCE_REMEDIES                     # in this order
    return {**base, "r1": r1, "classification": cls, "recommendation": rec, "recommendations": list(recs), "warnings": warns, "trend_detected": trend, "bound": bound,
            "explanation": expl}


# ------------------------------------------------------------------ 9 normality assumption

NORMALITY_NEXT_STEPS = ["look for outliers", "look for mixtures of populations", "check for a physical bound", "check rounding / measurement resolution",
                        "then a fitted distribution or a transformation"]      # causes first, a different model last


def normality_assumption(values, alpha: float = 0.05, one_sided: bool = False) -> dict:
    """Anderson-Darling p >= alpha for n >= 20, otherwise 'not_assessed' with a warning (the Shapiro-Wilk statistic is still shown). normality_ok is None when
    not assessed. When false the caller offers: look for causes first (outliers, mixtures, a bound, rounding), then a fitted distribution or a transformation."""
    from app.spc import distribution_checks as dc
    raw = np.asarray(values, dtype="float64")
    x = raw[np.isfinite(raw)]
    n_dropped = int(len(raw) - len(x))
    n = len(x)
    if one_sided:                                   # a one-sided characteristic (a bound at zero, a ceiling) is not normal by nature: the normal method is skipped by default
        return {"test": None, "statistic": None, "p_value": None, "n": n, "n_dropped": n_dropped, "normality_ok": None, "status": "skipped",
                "warnings": ["ONE_SIDED_NORMAL_METHOD_SKIPPED"], "reason": "ONE_SIDED_CHARACTERISTIC"}
    if n < 3 or np.ptp(x) == 0:
        return {"test": None, "statistic": None, "p_value": None, "n": n, "n_dropped": n_dropped, "normality_ok": None, "status": "not_assessed", "warnings": ["TOO_FEW_OR_IDENTICAL_READINGS"]}
    if n < 20:
        sw = dc.shapiro_wilk_test(x)
        return {"test": "shapiro_wilk", "statistic": sw["statistic"], "p_value": sw["p_value"], "n": n, "n_dropped": n_dropped, "normality_ok": None, "status": "not_assessed",
                "warnings": ["FEWER_THAN_20_READINGS_NORMALITY_NOT_ASSESSED"]}
    ad = dc.anderson_darling_test(x)
    if ad["p_value"] < alpha and len(np.unique(x)) < 10:         # a coarse gauge makes the test reject for the wrong reason: a resolution warning, not a rejection
        return {"test": "anderson_darling", "statistic": ad["statistic"], "p_value": ad["p_value"], "n": n, "n_dropped": n_dropped, "normality_ok": None, "status": "not_assessed",
                "warnings": ["COARSE_RESOLUTION_NORMALITY_NOT_ASSESSED"], "reason": "COARSE_RESOLUTION"}
    ok = bool(ad["p_value"] >= alpha)
    warns = [] if ok else ["NORMALITY_REJECTED_LOOK_FOR_CAUSES_THEN_USE_A_NON_NORMAL_METHOD"]
    steps = [] if ok else list(NORMALITY_NEXT_STEPS)
    if len(np.unique(x)) < 10:
        warns.append("COARSE_RESOLUTION_TIES")
    return {"test": "anderson_darling", "statistic": ad["statistic"], "p_value": ad["p_value"], "n": n, "n_dropped": n_dropped, "normality_ok": ok, "status": "ok" if ok else "rejected",
            "warnings": warns, "next_steps": steps, **dc.skew_kurtosis(x)}


# ------------------------------------------------------------------ 10 zones

def zones(cl: float, ucl: float, lcl: float, values=None, lcl_is_clamped: bool = False) -> dict:
    """Six bands of one sigma between the limits: band width above = (UCL - CL)/3, below = (CL - LCL)/3 (per-point limits are passed point by point). Returns
    {u1, u2, l1, l2} (l1 / l2 None when the LCL is clamped: no lower zones) and, for `values`, each point's zone 'C' | 'B' | 'A' | 'OUT' and side
    'above' | 'below' | 'on'. A point exactly on a boundary belongs to the outer zone (display only; the rules stay strict)."""
    wu, wl = (ucl - cl) / 3.0, (cl - lcl) / 3.0
    if not (wu > 0 and wl > 0):
        return {"zones": None, "points": [], "reason_code": "ZERO_VARIANCE"}
    z = {"u1": cl + wu, "u2": cl + 2 * wu, "l1": None if lcl_is_clamped else cl - wl, "l2": None if lcl_is_clamped else cl - 2 * wl}
    pts = []
    for v in (values if values is not None else []):
        d = v - cl
        side = "above" if d > 0 else "below" if d < 0 else "on"
        k = abs(d) / (wu if d >= 0 else wl)
        pts.append({"zone": "C" if k < 1 else "B" if k < 2 else "A" if k < 3 else "OUT", "side": side})
    return {"zones": z, "points": pts}


# ------------------------------------------------------------------ 11 over-adjustment

RUNS_MIN_POINTS = 20            # the runs test about the median is not judged below this many points
ALTERNATION_MIN_POINTS = 14     # the smallest series any pattern test can judge


def over_adjustment(adjustment_times, signal_times, point_times, values, lookback_points: int = 10, min_n_r1: int = 30) -> dict:
    """Detects tampering. A recorded adjustment is warranted when a chart signal occurred within the last `lookback_points` plotted points before it (a signal
    acknowledged afterwards still counts). unwarranted_rate = unwarranted / all. Also: the alternation rule (14 alternating points), the runs test about the
    median (too many runs) and a negative lag-1 autocorrelation beyond -1.96/sqrt(n) with n >= 30. verdict 'possible_tampering' when unwarranted adjustments exist
    or the series pattern shows over-correction; None (no verdict) when there is no adjustment and too few points for any pattern test."""
    from app.spc import distribution_checks as dc
    from app.spc import rules as R
    adj = list(adjustment_times)
    pt = [np.datetime64(t) for t in point_times]
    sg = [np.datetime64(t) for t in signal_times]
    unwarranted = 0
    for a in adj:
        a = np.datetime64(a)
        before = [i for i, t in enumerate(pt) if t <= a]
        if not before:
            unwarranted += 1
            continue
        lo = pt[max(0, len(before) - lookback_points)]
        if not any(lo <= s <= a for s in sg):
            unwarranted += 1
    x = np.asarray(values, dtype="float64")
    alt = 0
    if len(x) >= 14 and np.ptp(x) > 0:
        ctx = R.build_context(x, float(x.mean()), max(float(x.std(ddof=1)), 1e-12))
        alt = len(R.RULES["R7_ALTERNATING_14"](ctx, None))
    runs, r1 = None, None
    if len(x) >= RUNS_MIN_POINTS and np.ptp(x) > 0:
        rt = dc.runs_test(x)
        runs = {"runs": rt["runs"], "expected": rt["expected_runs"], "direction": rt["direction"], "p_value": rt["p_value"]} if rt["valid"] else None
    if len(x) >= min_n_r1 and np.ptp(x) > 0:
        r1 = float(dc._acf(x, 1)[0])
    pattern = alt > 0 or bool(runs and runs["direction"] == "too_many" and runs["p_value"] < 0.05) or bool(r1 is not None and r1 < -1.96 / math.sqrt(len(x)))
    return {"adjustments": len(adj), "unwarranted": unwarranted, "unwarranted_rate": (unwarranted / len(adj)) if adj else None, "r1": r1, "alternation_signals": alt,
            "runs_test": runs, "verdict": None if (not adj and len(x) < ALTERNATION_MIN_POINTS) else "possible_tampering" if (unwarranted > 0 or pattern) else "ok"}


# ------------------------------------------------------------------ 12 subgroup size and sensitivity

def subgroup_size_and_sensitivity(delta: float, power: float = 0.5, L: float = 3.0, ns=(1, 2, 3, 4, 5, 6, 8, 9, 10, 15, 20, 25), rate_per_h: float | None = None) -> dict:
    """Detection probability of one subgroup P(n) and ARL1 = 1/P for sizes ns, the smallest n for the required power, and the guidance of the sheet. delta = 0 ->
    ValueError; n required above 25 recommends EWMA / CUSUM; n = 1 is a last resort."""
    from app.errors import BadArgument
    from app.spc import run_length as rl
    for n_ in ns:
        if isinstance(n_, bool) or not isinstance(n_, int) or n_ < 1:
            raise BadArgument("every subgroup size must be a positive whole number")
    req = rl.sample_size_to_detect_a_shift(delta, power, L)
    table = [{"n": n, "power": rl.xbar_power(delta, n, L), "arl1": 1 / rl.xbar_power(delta, n, L),
              "minutes_to_collect": None if not rate_per_h else n / rate_per_h * 60.0} for n in ns]       # time to collect n parts at the production rate
    if req["n_required"] > 25:
        rec = "n above 25: use an EWMA or CUSUM chart for a shift this small instead of larger subgroups"
    elif abs(delta) < 1:
        rec = "for shifts below 1 sigma prefer EWMA / CUSUM to very large subgroups"
    elif req["n_required"] <= 5:
        rec = f"n = {max(req['n_required'], 2)} detects this shift quickly; keep the subgroup rational (short time span)"
    else:
        rec = f"n = {req['n_required']}: check that the subgroup is still rational (collected in a short time span)"
    return {"n_required": req["n_required"], "achieved_power": req["achieved_power"], "table": table, "recommendation": rec,
            "minutes_to_collect_required": None if not rate_per_h else req["n_required"] / rate_per_h * 60.0}


# ------------------------------------------------------------------ 13 sampling frequency

def sampling_frequency(arl0: float, arl1: float, interval_s: float, rate_per_h: float | None = None, fraction_nonconforming: float | None = None,
                       intervals=None) -> dict:
    """time to detect = (ARL1 - 0.5) h; false-alarm interval = ARL0 h; units before detection = time to detect x rate; expected nonconforming = that x fraction
    nonconforming after the shift. `intervals` (seconds) adds a comparison table. interval <= 0 -> ValueError."""
    if interval_s is None or not interval_s > 0:
        from app.errors import InvalidInterval
        raise InvalidInterval("the sampling interval is missing, zero or negative")
    h = interval_s / 3600.0

    def row(sec):
        t = (arl1 - 0.5) * sec / 3600.0
        return {"interval_s": float(sec), "hours_to_detect": t, "units_before_detection": None if rate_per_h is None else t * rate_per_h}
    base = row(interval_s)
    return {"interval_s": interval_s, "arl0": arl0, "arl1": arl1, "hours_between_false_alarms": arl0 * h, "hours_to_detect": base["hours_to_detect"],
            "hours_to_detect_without_correction": arl1 * h, "units_before_detection": base["units_before_detection"],
            "expected_nonconforming_units": None if base["units_before_detection"] is None or fraction_nonconforming is None else base["units_before_detection"] * fraction_nonconforming,
            "false_alarms_per_day": 24.0 / (arl0 * h), "table": [row(i) for i in (intervals or [interval_s / 2, interval_s, interval_s * 2])]}


def fraction_nonconforming_after_shift(lsl, usl, mu: float, sigma: float, delta: float) -> float:
    """p(delta) = Phi((LSL - mu - delta sigma)/sigma) + 1 - Phi((USL - mu - delta sigma)/sigma)."""
    lo = 0.0 if lsl is None else float(stats.norm.cdf((lsl - mu - delta * sigma) / sigma))
    hi = 0.0 if usl is None else float(stats.norm.sf((usl - mu - delta * sigma) / sigma))
    return lo + hi


# ------------------------------------------------------------------ 14 how much data for limits

def how_much_data_for_limits(n_subgroups: int, n_readings: int, n_products: int = 1, min_points: int | None = None, r1: float | None = None) -> dict:
    """limit_status: fewer than 20 subgroups (or 20 individual readings) -> 'trial' (cannot be frozen without an override); 20-24 subgroups or fewer than 100
    readings -> 'provisional'; at least 25 subgroups and 100 readings -> 'established'. A recalculation is proposed once the baseline reaches 100 subgroups."""
    if min_points is None:
        from app import appconfig
        min_points = appconfig.get_min_points_for_limits()
    if n_subgroups < min_points:
        st = "trial"
    elif n_subgroups >= 25 and n_readings >= 100:
        st = "established"
    else:
        st = "provisional"
    short_run = st == "trial" and n_products > 1              # several parts, each with too few readings for limits of its own: standardise them (Z-MR chart)
    warnings = ["AUTOCORRELATED_DATA_NEED_MORE_POINTS"] if r1 is not None and abs(r1) > 0.5 else []        # a warning only: the status rule is unchanged
    return {"limit_status": st, "n_points": n_subgroups, "n_readings": n_readings, "n_found": n_subgroups, "n_required": min_points, "may_freeze": st != "trial",
            "review_proposed": n_subgroups >= 100, "route_to": "ZMR" if short_run else None, "warnings": warnings}


# ------------------------------------------------------------------ 15 how much data for capability

def how_much_data_for_capability(n_readings: int, n_subgroups: int | None = None) -> dict:
    """n_ok = N >= 30 individual readings; n_preferred = N >= 100 (or 25 subgroups). Below 30 no index is returned (the route answers 422)."""
    return {"n_ok": n_readings >= 30, "n_preferred": n_readings >= 100 or bool(n_subgroups and n_subgroups >= 25), "n_found": n_readings, "n_required": 30}


def capability_verdict(value: float | None, lower: float | None, threshold: float = 1.33, rule: str = "lower") -> str | None:
    """'demonstrated' when the judged quantity (the lower confidence bound by default, or the point estimate) reaches the threshold, else 'not_demonstrated'."""
    if value is None:
        return None
    judged = lower if rule == "lower" and lower is not None else value
    return "demonstrated" if judged >= threshold else "not_demonstrated"


# ------------------------------------------------------------------ 16 measurement resolution

def measurement_resolution(ranges, readings, sigma_within: float, declared_resolution: float | None = None, range_ucl: float | None = None,
                           tolerance: float | None = None) -> dict:
    """Checks on the baseline: number of distinct range values within the range limit, share of zero ranges, the observed increment (smallest non-zero difference
    between distinct readings) over sigma_within. adequate: >= 5 distinct ranges, <= 25 % zeros and increment <= sigma/2; marginal: exactly 4 distinct ranges or increment
    up to sigma; inadequate otherwise."""
    r = np.asarray(ranges, dtype="float64")
    if range_ucl is not None:
        r = r[r <= range_ucl]
    x = np.unique(np.round(np.asarray(readings, dtype="float64"), 12))        # 0.1 steps carry binary noise (0.30000000000000004): round it away first
    inc = round(float(np.min(np.diff(x))), 12) if len(x) > 1 else None
    use = declared_resolution if declared_resolution else inc
    n_distinct = int(len(np.unique(np.round(r, 12))))
    zero = float(np.mean(r == 0)) if len(r) else 0.0
    ratio = None if use is None or not sigma_within > 0 else use / sigma_within
    source = "declared" if declared_resolution else ("observed" if inc is not None else None)
    if n_distinct < 4 or zero > 0.25 or (ratio is not None and ratio > 1.0):
        st = "inadequate"
    elif n_distinct == 4 or (ratio is not None and ratio > 0.5):
        st = "marginal"
    else:
        st = "adequate"
    note = None
    if st != "adequate":
        note = "the gauge is too coarse for this process: rounding and truncation cannot be told apart from the data, so both are reported as a coarse resolution"
    return {"resolution_declared": declared_resolution, "resolution_source": source,
            "resolution_note": "no resolution declared on the parameter: the observed increment is used" if source == "observed" else None, "note": note,
            "reason_code": None if sigma_within > 0 else "ZERO_SIGMA_WITHIN",
            "increment_observed": inc, "n_distinct_ranges": n_distinct, "share_zero_ranges": zero, "sigma_within": sigma_within,
            "increment_over_sigma": None if inc is None or not sigma_within > 0 else inc / sigma_within, "status": st,
            "tolerance_rule_ok": None if use is None or not tolerance else bool(use <= tolerance / 10.0 + 1e-12)}        # the increment is at most a tenth of the tolerance


# ------------------------------------------------------------------ 17 measurement system first

def measurement_system_first(pct_grr_tv: float | None, pct_grr_tol: float | None, ndc: int | None, study_date=None, today=None, validity_months: int = 12,
                             basis: str = "tv") -> dict:
    """status from the latest gauge R&R study: %GRR < 10 acceptable, 10-30 conditional, > 30 unacceptable on the stated basis ('tv' total variation for control
    use, 'tolerance' for product acceptance); control use also needs ndc >= 5. No study 'unknown'; older than the validity period 'expired'."""
    if pct_grr_tv is None and pct_grr_tol is None:
        return {"status": "unknown", "basis": basis, "pct_grr_tv": None, "pct_grr_tol": None, "ndc": None, "expired": False}
    expired = False
    if study_date is not None and today is not None:
        months = (today.year - study_date.year) * 12 + (today.month - study_date.month) - (1 if today.day < study_date.day else 0)
        expired = months > validity_months
    pct = pct_grr_tv if basis == "tv" else pct_grr_tol
    if expired:
        st = "expired"
    elif pct is None:
        st = "unknown"
    else:
        st = "acceptable" if pct < 10 else "conditional" if pct <= 30 else "unacceptable"
        if basis == "tv" and st == "acceptable" and ndc is not None and ndc < 5:
            st = "conditional"
    return {"status": st, "basis": basis, "pct_grr_tv": pct_grr_tv, "pct_grr_tol": pct_grr_tol, "ndc": ndc, "expired": expired}


def true_process_cp(cp_observed: float, pct_grr_tv: float) -> float:
    """Cp_true = Cp_obs / sqrt(1 - (%GRR_TV / 100)^2): the observed variance is process variance plus gauge variance."""
    return cp_observed / math.sqrt(1 - (pct_grr_tv / 100) ** 2)


# ------------------------------------------------------------------ 18 stratification and mixed streams

def stratification_and_mixed_streams(groups: dict, alpha: float = 0.01, share_threshold: float = 0.20, test: str = "anova") -> dict:
    """One-way ANOVA of the readings by stream key. between-stream variance sigma2_b = (MSB - MSW)/n0 (n0 = the effective group size), share = sigma2_b /
    (sigma2_b + MSW). Verdict 'mixed' when p < alpha AND share > threshold; a significant difference below the share threshold (or a large share that is not
    significant) is information only. Recommendation: one chart per stream, a between / within chart, or a standardised short-run chart; many streams -> group charts."""
    from app.spc import inference as inf
    if test not in ("anova", "kruskal"):
        raise ValueError("test must be 'anova' or 'kruskal'")
    xs_all = {k: np.asarray(v, dtype="float64") for k, v in groups.items()}
    xs = {k: v for k, v in xs_all.items() if len(v) >= 3}                    # groups with fewer than 3 readings are excluded and listed
    excluded = [str(k) for k, v in xs_all.items() if len(v) < 3]
    if len(xs) < 2:
        return {"n_levels": len(xs), "f": None, "p_value": None, "between_share": None, "verdict": "single_stream", "recommendation": None, "excluded": excluded,
                "short_run_route": None}
    a = dict(inf.one_way_anova(xs))
    if test == "kruskal" and a["f"] is not None:                    # the rank test judges significance; the variance share still comes from the mean squares
        kw = inf.kruskal_wallis(xs)
        a["p_value"] = kw["p_value"] if kw["p_value"] is not None else a["p_value"]
    if a["f"] is None:
        return {"n_levels": len(xs), "f": None, "p_value": None, "between_share": None, "verdict": "single_stream", "recommendation": None, "excluded": excluded,
                "short_run_route": None}
    n = np.array([len(v) for v in xs.values()], dtype=float)
    k, N = len(xs), n.sum()
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    s2b = max(0.0, (a["msb"] - a["msw"]) / n0)
    share = s2b / (s2b + a["msw"]) if s2b + a["msw"] > 0 else 0.0
    mixed = bool(a["p_value"] < alpha and share > share_threshold)
    rec = None
    if mixed:
        rec = ("one chart per stream, or - when the streams are intentionally pooled (a family of parts) - a standardised short-run chart" if k <= 8
               else "a between / within chart or group charts (max / min per group), not one test or chart per stream")
    elif a["p_value"] < alpha:
        rec = "streams differ significantly but the between-stream share is below the threshold: information only"
    elif share > share_threshold:
        rec = "between-stream share is large but not statistically significant: information only"
    return {"n_levels": k, "test": test, "f": a["f"], "p_value": a["p_value"], "between_share": share, "verdict": "mixed" if mixed else "single_stream", "recommendation": rec,
            "sigma2_between": s2b, "msw": a["msw"], "excluded": excluded, "short_run_route": "ZMR" if mixed else None}


# ------------------------------------------------------------------ 19 false alarms against detection speed

def false_alarms_against_detection_speed(rule_keys: list[str], shifts=(0.5, 1.0, 1.5, 2.0), interval_s: float | None = None, n: int = 1, threshold: float = 100.0) -> dict:
    """ARL0 of the enabled rules (exact Markov chain; keys as in run_length.RULES) and ARL1 for the reference shifts (a shift of delta sigma moves a subgroup
    mean by delta sqrt(n) of its own sigma), in points and, with the sampling interval, in time. needs_confirmation when ARL0 is below the threshold."""
    from app.spc import run_length as rl
    a0 = rl.combined_false_alarm_rate_of_several_rules(rule_keys, 0.0)["arl"]
    by = {float(d): rl.combined_false_alarm_rate_of_several_rules(rule_keys, d * math.sqrt(n))["arl"] for d in shifts}
    out = {"arl0": a0, "arl1_by_shift": by, "needs_confirmation": a0 < threshold, "threshold": threshold, "false_alarms_per_month": None, "hours_to_detect_by_shift": None,
           "hours_between_false_alarms": None}
    if interval_s:
        h = interval_s / 3600.0
        out["false_alarms_per_month"] = 30 * 24 / (a0 * h)
        out["hours_between_false_alarms"] = a0 * h
        out["hours_to_detect_by_shift"] = {d: (v - 0.5) * h for d, v in by.items()}
    return out


# ------------------------------------------------------------------ 20 treat outliers carefully

def treat_outliers_carefully(is_excluded: bool, code: str | None, reason: str | None, n_baseline: int, n_excluded_after: int, max_share: float = 0.10) -> dict:
    """An exclusion needs a reason code and a reason of at least 10 characters (ValueError 'REASON_REQUIRED' -> 400); after it the baseline may not have more than
    `max_share` of its points excluded (409 EXCLUSION_LIMIT_EXCEEDED). Re-including needs a reason too. Never deletes a row."""
    if not (reason and len(reason.strip()) >= 10) or (is_excluded and not (code and code.strip())):
        raise ValueError("REASON_REQUIRED")
    share = n_excluded_after / n_baseline if n_baseline else 0.0
    if is_excluded and share > max_share + 1e-12:
        raise PreconditionFailed("EXCLUSION_LIMIT_EXCEEDED", f"{n_excluded_after} of {n_baseline} baseline points ({100 * share:.0f} %) would be excluded; the limit is {100 * max_share:.0f} %",
                                 share=share)
    return {"ok": True, "baseline_share_excluded": share}


# ------------------------------------------------------------------ 21 attribute chart sample size

def attribute_chart_sample_size(model: str, rate: float, sizes) -> dict:
    """Expected count per sample: binomial n p-bar, Poisson u-bar n. >= 5 adequate; 1 to 5 marginal (exact limits); < 1 inadequate (G or T chart, or a larger sample). n is
    judged at the 10th percentile of the sample sizes. recommended_n_for_lcl: n > 9 (1 - p)/p (binomial) for a non-zero LCL; n for a 50 % chance of at least one
    defective per sample: ln 0.5 / ln (1 - p). rate 0 cannot be sized (suggest G / T)."""
    s = np.asarray(sizes, dtype="float64")
    if len(s) == 0 or not np.all(s > 0):
        raise ValueError("sizes must be positive")
    if model not in ("binomial", "poisson"):
        raise ValueError("model must be binomial or poisson")
    if not (isinstance(rate, (int, float)) and math.isfinite(rate)) or rate < 0 or (model == "binomial" and rate > 1):
        raise ValueError("the rate must be a finite number: a proportion in [0, 1] (binomial) or a non-negative count per unit (Poisson)")
    n_min = float(np.percentile(s, 10))
    if rate <= 0:
        return {"model": model, "rate": rate, "n_min": n_min, "expected_count_min": 0.0, "share_zero_samples": 1.0, "status": "inadequate", "recommended_n_for_lcl": None,
                "recommended_chart": "G", "n_for_half_chance": None, "n_for_expected_5": None}
    expected = n_min * rate
    zero_share = float(np.mean(np.exp(-s * rate) if model == "poisson" else (1 - rate) ** s))
    st = "adequate" if expected >= 5 else "marginal" if expected >= 1 else "inadequate"
    return {"model": model, "rate": rate, "n_min": n_min, "expected_count_min": expected, "share_zero_samples": zero_share, "status": st,
            "recommended_n_for_lcl": (int(math.floor(9 * (1 - rate) / rate + 1e-9)) + 1) if model == "binomial" else None,
            "recommended_chart": None if st == "adequate" else ("exact limits" if st == "marginal" else "G"),
            "n_for_half_chance": math.ceil(math.log(0.5) / math.log(1 - rate)) if model == "binomial" and rate < 1 else None, "n_for_expected_5": math.ceil(5 / rate)}


# ------------------------------------------------------------------ 22 reaction plan

DEFAULT_SLA = {"high": {"ack_min": 15, "close_h": 8}, "medium": {"ack_min": 60, "close_h": 24}, "low": {"ack_min": 240, "close_h": 72}}


def signal_transition(current: str | None, action: str) -> str:
    """Life cycle open -> acknowledged -> in_action -> closed | closed_no_cause. acknowledge needs 'open'; start_action needs 'acknowledged' (acknowledging with an
    action text goes straight to in_action); close needs 'acknowledged' or 'in_action'. Anything else raises PreconditionFailed(INVALID_SIGNAL_TRANSITION)."""
    cur = current or "open"
    nxt = {("open", "acknowledge"): "acknowledged", ("open", "acknowledge_with_action"): "in_action", ("acknowledged", "start_action"): "in_action",
           ("acknowledged", "close"): "closed", ("in_action", "close"): "closed", ("acknowledged", "close_no_cause"): "closed_no_cause",
           ("in_action", "close_no_cause"): "closed_no_cause"}
    if (cur, action) not in nxt:
        raise PreconditionFailed("INVALID_SIGNAL_TRANSITION", f"a signal that is {cur!r} cannot {action}")
    return nxt[(cur, action)]


def can_close(cause_code: str | None, action_text: str | None, verification: str | None, no_cause_found: bool = False) -> None:
    """Closing needs an action text and a verification, and a cause code unless 'no cause found' (closed_no_cause, counted). ValueError names the missing parts."""
    missing = [n for n, v in (("action_text", action_text), ("verification", verification)) if not (v and v.strip())]
    if not no_cause_found and not (cause_code and cause_code.strip()):
        missing.append("cause_code")
    if missing:
        raise ValueError("incomplete: " + ", ".join(missing))


def signal_escalation(severity, status, detected_at, now, sla=None) -> dict:
    """is_overdue and escalation level of one signal: 0 on time (or closed), 1 past its service level (unacknowledged past ack_min, or unclosed past close_h),
    2 past twice that, 3 past four times that. Level only; nothing is sent (no delivery channel yet)."""
    sla = sla or DEFAULT_SLA
    st = status or "open"
    if st in ("closed", "closed_no_cause") or detected_at is None:
        return {"is_overdue": False, "escalation_level": 0}
    lim = sla.get(severity or "medium", sla["medium"])
    limit_min = lim["ack_min"] if st == "open" else lim["close_h"] * 60
    ratio = ((now - detected_at).total_seconds() / 60) / limit_min
    level = 0 if ratio <= 1 else 1 if ratio <= 2 else 2 if ratio <= 4 else 3
    return {"is_overdue": level > 0, "escalation_level": level}


def reaction_metrics(signals, now, sla=None) -> dict:
    """signals: dicts severity, status, detected_at, acknowledged_at, closed_at, cause_code. open = not closed; overdue = unacknowledged past the severity's ack time or
    unclosed past its close time; median minutes to acknowledge, median hours to close, share closed with a cause."""
    sla = sla or DEFAULT_SLA
    opened = [s for s in signals if (s.get("status") or "open") not in ("closed", "closed_no_cause")]
    overdue = 0
    for s in opened:
        lim = sla.get(s.get("severity") or "medium", sla["medium"])
        age_min = (now - s["detected_at"]).total_seconds() / 60
        if (s.get("status") or "open") == "open" and age_min > lim["ack_min"]:
            overdue += 1
        elif age_min > lim["close_h"] * 60:
            overdue += 1
    ack = [(s["acknowledged_at"] - s["detected_at"]).total_seconds() / 60 for s in signals if s.get("acknowledged_at") is not None and s.get("detected_at") is not None]
    clo = [(s["closed_at"] - s["detected_at"]).total_seconds() / 3600 for s in signals if s.get("closed_at") is not None and s.get("detected_at") is not None]
    closed = [s for s in signals if (s.get("status") or "") in ("closed", "closed_no_cause")]
    with_cause = [s for s in closed if s["status"] == "closed" and s.get("cause_code")]
    return {"open": len(opened), "overdue": overdue, "median_minutes_to_ack": float(np.median(ack)) if ack else None, "median_hours_to_close": float(np.median(clo)) if clo else None,
            "pct_closed_with_cause": 100 * len(with_cause) / len(closed) if closed else None}


# ------------------------------------------------------------------ 23 recalculate limits only after a real change

def recalculate_limits_only_after_a_real_change(change_event: dict | None, justification: str | None, baseline_from, baseline_to, n_subgroups: int, critical: bool = False,
                                                requested_by: str | None = None, approved_by: str | None = None, override: bool = False, min_subgroups: int = 20) -> dict:
    """A new limit version needs a linked change record (FACT_EVENT type PROCESS_CHANGE; 409 CHANGE_RECORD_REQUIRED unless `override`), a justification of at least 20
    characters (ValueError), a baseline that starts at or after the change (409 BASELINE_PREDATES_CHANGE), at least 20 subgroups (422) and, for a critical chart, an
    approver different from the requester (otherwise 'pending_approval'). The old row is closed with VALID_TO = the change time, never edited."""
    if change_event is None and not override:
        raise PreconditionFailed("CHANGE_RECORD_REQUIRED", "A limit revision needs a linked process-change record")
    if not (justification and len(justification.strip()) >= 20):
        raise ValueError("justification must have at least 20 characters")
    if change_event is not None and np.datetime64(baseline_from) < np.datetime64(change_event["started_at"]):
        raise PreconditionFailed("BASELINE_PREDATES_CHANGE", "The baseline must be collected entirely after the change")
    if n_subgroups < min_subgroups:
        raise InsufficientData(n_subgroups, min_subgroups)
    pending = bool(critical and not (approved_by and approved_by != requested_by))
    return {"status": "pending_approval" if pending else "approved", "valid_from": None if change_event is None else change_event["started_at"], "exception": bool(override and change_event is None)}
