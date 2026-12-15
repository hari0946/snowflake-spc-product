# Describe this file: the SPC "logic sheet", a set of guard-rail checks that only decide things and never touch the database.
"""SPC logic sheet: the guard rails. Pure decision functions (no I/O); the services and routes feed them and enforce their verdicts.
Re-exported from app.spc.supporting, where the sheet places them."""
# Let type hints be stored as plain text so newer type-hint styles work everywhere.
from __future__ import annotations

# Import math for square roots, logarithms and other plain maths.
import math
# Import dataclass so we can build a small class that only holds values.
from dataclasses import dataclass

# Import numpy, the library used here for fast number-array work.
import numpy as np
# Import scipy's stats tools, used here for normal-curve maths.
from scipy import stats

# Import the two error types this file raises when data is too small or a rule is broken.
from app.errors import InsufficientData, PreconditionFailed
# Import the capability module, used here to calculate the Cp index.
from app.spc import capability as cap


# ------------------------------------------------------------------ 1 common cause and special cause

# Define a function that says whether a chart is in control or has a real warning signal.
def common_cause_and_special_cause(has_frozen_limits: bool, signals, window_points: int = 25) -> dict:
    # Explain in a note that a special cause is a rule-engine signal against frozen limits, and everything else is common cause.
    """A special cause is, by definition, a signal produced by the rule engine against frozen limits; everything else is common cause. `signals` are the
    signals of the last `window_points` points: dicts with 'status' (None / 'open' / 'acknowledged' / 'in_action' / 'closed') and optionally 'detected_at'.
    status 'trial' without frozen limits, 'signal' while any signal is still open (unacknowledged), else 'in_control'. An acknowledged signal is kept
    (never deleted) but no longer keeps the chart in 'signal'."""
    # Check whether the chart has no frozen limits yet.
    if not has_frozen_limits:                       # no frozen limits: no status at all (never 'in_control')
        # If limits are not frozen, return no status at all, so the chart is never called "in control" by mistake.
        return {"status": None, "reason_code": "LIMITS_NOT_FROZEN", "open_signals": 0, "last_signal_at": None, "window_points": window_points}
    # Collect the signals that are still open (nobody has acknowledged them yet).
    opened = [s for s in signals if (s.get("status") or "open") == "open"]
    # Collect the times at which signals were detected, skipping signals with no time.
    times = [s["detected_at"] for s in signals if s.get("detected_at") is not None]
    # Return "signal" if any signal is open, otherwise "in_control", with the counts and the latest signal time.
    return {"status": "signal" if opened else "in_control", "reason_code": None, "open_signals": len(opened), "last_signal_at": max(times) if times else None,
            # Finish the returned result with the size of the window that was checked.
            "window_points": window_points}


# ------------------------------------------------------------------ 2 rational subgrouping

# Define a function that checks whether subgroups mix readings from different machines, products or shifts.
def rational_subgrouping(subgroups: dict, max_span_s: float | None = None) -> dict:
    # Explain in a note what the subgroups input looks like and when a subgroup counts as mixed.
    """subgroups: {subgroup_id: {"keys": {"machine": [...], "product": [...], "shift": [...], "operator": [...]}, "times": [seconds]}}. A subgroup is mixed
    when its readings do not share one machine, product or shift, or span more than max_span_s (reason 'span'). A change of operator is a warning (not
    mixed). A key list that is missing or contains None cannot be verified (listed in `unverifiable`). One-reading subgroups are not audited. A subgroup flagged multi_cavity is routed to the three-way chart (listed in `routed`), never blocked."""
    # Set up empty holders: mixed subgroups, warnings, keys that cannot be checked, a count of audited subgroups, and routed subgroups.
    mixed, warnings, unverifiable, audited, routed = [], {}, set(), 0, []
    # Go through every subgroup, one at a time, with its id and its data.
    for sid, g in subgroups.items():
        # Check whether this subgroup is deliberately built from several cavities or heads.
        if g.get("multi_cavity"):                    # a deliberate within-subgroup structure (cavities, heads) is not "mixed": use the three-way chart
            # If so, it is not "mixed"; note that it should be sent to the three-way chart.
            routed.append({"subgroup_id": sid, "route_to": "THREE_WAY"})
            # Move on to the next subgroup without further checks.
            continue
        # Get the group's keys (machine, product, shift, operator), or an empty dictionary if there are none.
        keys = g.get("keys") or {}
        # Get the list of reading times, or an empty list if there are none.
        times = list(g.get("times") or [])
        # Work out how many readings the subgroup has, using the longest key list or the time list.
        n = max([len(v) for v in keys.values() if v is not None] + [len(times)] + [0])
        # Check whether the subgroup has fewer than 2 readings.
        if n < 2:
            # Skip it, because a one-reading subgroup cannot be mixed.
            continue
        # Count this subgroup as audited.
        audited += 1
        # Start an empty list of reasons why this subgroup is mixed.
        reasons = []
        # Loop over the three keys that must be the same inside a subgroup.
        for name in ("machine", "product", "shift"):
            # Get the list of values recorded for this key.
            vals = keys.get(name)
            # Check whether the list is missing or has an unknown (None) value.
            if vals is None or any(v is None for v in vals):
                # If so, remember that this key cannot be verified.
                unverifiable.add(name)
            # Otherwise, check whether the subgroup contains more than one different value.
            elif len(set(vals)) > 1:
                # If so, add this key to the reasons the subgroup is mixed.
                reasons.append(name)
        # Get the list of operators for this subgroup.
        op = keys.get("operator")
        # Check whether the operator list is missing.
        if op is None:
            # If so, remember that the operator cannot be verified.
            unverifiable.add("operator")
        # Otherwise, check whether more than one operator was involved.
        elif len(set(op)) > 1:
            # If so, record only a warning, because a change of operator does not make the subgroup mixed.
            warnings[sid] = ["operator"]
        # Check whether a maximum time span is set and the readings are spread over more time than that.
        if max_span_s is not None and times and (max(times) - min(times)) > max_span_s:
            # If so, add "span" to the reasons.
            reasons.append("span")
        # Check whether any reason was found.
        if reasons:
            # If so, add this subgroup to the list of mixed subgroups with its reasons.
            mixed.append({"subgroup_id": sid, "reasons": reasons})
    # Return a summary: how many were audited, how many were mixed, the list, and the percentage mixed (0 if none were audited).
    return {"n_subgroups": audited, "n_mixed": len(mixed), "mixed": mixed, "pct_mixed": 100 * len(mixed) / audited if audited else 0.0,
            # Add the warnings, the keys that could not be verified (sorted), and the routed subgroups to the summary.
            "warnings": warnings, "unverifiable": sorted(unverifiable), "routed": routed}


# ------------------------------------------------------------------ 3 check the spread chart first

# Define a function that checks the spread chart before the centre chart may be read.
def check_the_spread_chart_first(unresolved_spread_signals_in_window: int, unresolved_spread_signals_in_baseline: int = 0) -> dict:
    # Explain in a note when the spread chart counts as in control and when reading the centre chart is blocked.
    """spread_in_control = no unresolved beyond-limit signal on the spread panel in the window and none in the baseline behind the limits (a spread signal with
    a recorded cause and an excluded subgroup is resolved and no longer counted by the caller). interpretation_blocked = not spread_in_control; the centre
    panel then carries no signals (see centre_signals) and limits cannot be frozen from the blocked baseline."""
    # The spread chart is fine only if there are no unresolved spread signals in the window and in the baseline.
    ok = unresolved_spread_signals_in_window == 0 and unresolved_spread_signals_in_baseline == 0
    # Choose the reason text: none if fine, otherwise say whether the problem was in the baseline or in the window.
    reason = None if ok else ("SPREAD_OUT_OF_CONTROL_IN_BASELINE" if unresolved_spread_signals_in_baseline else "RANGE_OUT_OF_CONTROL")
    # Return whether the spread chart is in control, whether reading the centre chart is blocked, and the reason.
    return {"spread_chart_in_control": ok, "interpretation_blocked": not ok, "blocked_reason": reason}


# Define a function that decides which centre-chart signals are shown.
def centre_signals(blocked: bool, signals: list) -> list:
    # Return an empty list if reading is blocked, otherwise return a copy of the signals.
    return [] if blocked else list(signals)


# ------------------------------------------------------------------ 4 Phase I and Phase II

# Define a function that says whether a set of limits is trial, frozen or superseded.
def limit_state(row: dict | None) -> str:
    # Describe the three possible answers in a short note.
    """'trial' (computed, not frozen: no locked row), 'frozen' (locked, open-ended) or 'superseded' (VALID_TO set)."""
    # Check whether there is no limits row, or the row was never locked by anyone.
    if row is None or not row.get("LOCKED_BY"):
        # If so, the limits are only "trial" (calculated but not frozen).
        return "trial"
    # Otherwise return "superseded" if the row has an end date, or "frozen" if it is still open-ended.
    return "superseded" if row.get("VALID_TO") is not None else "frozen"


# Define a function that cleans a baseline in up to three passes (Phase I) and then reports it.
def phase_i_and_phase_ii(values, has_cause, max_passes: int = 3) -> dict:
    # Describe the method: compute limits, drop points that have a documented cause, and repeat.
    """Phase I on individual readings (I-MR limits): compute, flag points beyond the limits, exclude only the flagged points that have a documented cause,
    recompute; at most 3 passes. Returns every pass {cl, ucl, lcl, sigma, n, flagged, excluded} and the final one. A flagged point without a cause stays
    in the data (the baseline is then not stable)."""
    # Import the chart module here, inside the function, under a shorter name.
    from app.spc import charts as chart_types
    # Check whether the number of passes is outside the allowed range 1 to 3.
    if not 1 <= max_passes <= 3:
        # If so, stop with an error saying at most 3 passes are allowed.
        raise ValueError("Phase I allows at most 3 passes")
    # Turn the readings into a numpy array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the "has a documented cause" flags into a true/false array.
    cause = np.asarray(has_cause, dtype=bool)
    # Start with every point marked as kept.
    keep = np.ones(len(x), dtype=bool)
    # Start an empty list that will hold the result of each pass.
    passes = []
    # Repeat once per allowed pass.
    for _ in range(max_passes):
        # Find the positions of the points that are still kept.
        idx = np.flatnonzero(keep)
        # Calculate the individuals-chart limits from the kept points only.
        lim = chart_types.imr_limits(x[idx])
        # Find the points that lie above the upper limit or below the lower limit.
        flagged = [int(idx[j]) for j, v in enumerate(x[idx]) if v > lim.ucl or v < lim.lcl]
        # Of those, pick the ones that have a documented cause; only these may be removed.
        drop = [i for i in flagged if cause[i]]
        # Save this pass: its limits, how many points were used, the flagged points and the removed points.
        passes.append({"pass": len(passes) + 1, "cl": lim.cl, "ucl": lim.ucl, "lcl": lim.lcl, "sigma": lim.sigma, "n": len(idx), "flagged": flagged, "excluded": drop})
        # Check whether no point can be removed.
        if not drop:
            # If so, stop repeating, because the limits will not change.
            break
        # Mark the removed points as not kept, so the next pass leaves them out.
        keep[drop] = False
    # Take the last pass as the final result.
    last = passes[-1]
    # Return all passes, the final one, flagged points with no cause, and whether the baseline is stable (nothing flagged).
    return {"passes": passes, "final": last, "unexplained": [i for i in last["flagged"] if not cause[i]], "stable": not last["flagged"]}


# ------------------------------------------------------------------ 5 control limits are not specification limits

# List the chart types that are allowed to show specification lines.
SPEC_LINE_CHARTS = frozenset({"I_MR", "I_OVERALL", "RUN_CHART", "PRE_CONTROL", "HISTOGRAM", "TREND", "RESIDUAL_AR1", "ZMR"})


# Define a function that says whether a chart may show specification lines.
def control_limits_are_not_specification_limits(chart_type: str, lsl=None, usl=None, target=None) -> dict:
    # Explain in a note that specification lines may only be drawn on charts of individual values.
    """Specification lines may be drawn on charts of individual values only (I chart, run chart, histogram, pre-control), never on charts of subgroup
    statistics (X-bar, median, R, S, EWMA of means). Returns {spec_lines: {lsl, usl, target} | None, allows_spec_lines}."""
    # Check whether this chart type is in the allowed list.
    allowed = chart_type in SPEC_LINE_CHARTS
    # Return whether lines are allowed, and the lsl, usl and target lines only if allowed and at least one limit is given.
    return {"allows_spec_lines": allowed, "spec_lines": {"lsl": lsl, "usl": usl, "target": target} if allowed and (lsl is not None or usl is not None) else None}


# Define a function that calculates the natural process limits (mean plus or minus 3 sigma).
def natural_process_limits(mean: float, sigma_within: float) -> tuple[float, float]:
    # Explain that these are used to compare the process with the specification.
    """x-double-bar +/- 3 sigma_w (not the X-bar limits, which use sigma_w / sqrt(n)): the range to compare with the specification."""
    # Return the lower and upper natural limits.
    return mean - 3 * sigma_within, mean + 3 * sigma_within


# Define a function that rejects manual limits that are just the specification limits.
def check_manual_limits(lcl: float, ucl: float, lsl=None, usl=None, tol: float = 1e-9) -> None:
    # Explain that equal limits raise the error LIMITS_EQUAL_SPEC.
    """Standards-given limits must not simply be the specification: ValueError('LIMITS_EQUAL_SPEC') when they coincide with it."""
    # Check whether the upper limit is not above the lower limit.
    if not ucl > lcl:
        # If so, stop with an error, because the limits make no sense.
        raise ValueError("ucl must be above lcl")
    # Work out whether the upper limit equals the upper specification limit.
    hit_u = usl is not None and abs(ucl - usl) <= tol
    # Work out whether the lower limit equals the lower specification limit.
    hit_l = lsl is not None and abs(lcl - lsl) <= tol
    # Check whether both match, or one matches and there is no other specification limit.
    if (hit_u and hit_l) or (hit_u and lsl is None) or (hit_l and usl is None):
        # If so, stop with the error LIMITS_EQUAL_SPEC.
        raise ValueError("LIMITS_EQUAL_SPEC")


# ------------------------------------------------------------------ 6 in control is not the same as capable

# Define a function that decides whether the process is stable enough to trust capability numbers.
def in_control_is_not_the_same_as_capable(has_frozen_limits_covering_window: bool | None, n_signals: int, spread_in_control: bool = True) -> dict:
    # Explain in a note how stability is judged and when capability numbers are not predictive.
    """stability 'unknown' without a chart or on trial limits (amber), 'unstable' with an unresolved signal in the window or an out-of-control spread panel,
    else 'stable'. Capability indices (Cp, Cpk, expected PPM) are flagged 'not_predictive' unless stable; Pp / Ppk and observed PPM stay valid
    descriptions of the past."""
    # Check whether there are no frozen limits covering the window.
    if not has_frozen_limits_covering_window:
        # If so, stability is "unknown".
        st = "unknown"
    # Otherwise, check whether there are signals or the spread chart is out of control.
    elif n_signals > 0 or not spread_in_control:
        # If so, stability is "unstable".
        st = "unstable"
    # Otherwise everything is fine.
    else:
        # Stability is "stable".
        st = "stable"
    # Return the stability, whether it is ok, the signal count, and a flag that Cp and Cpk are "not predictive" unless stable.
    return {"stability": st, "stability_ok": st == "stable", "n_signals": n_signals, "capability_flag": None if st == "stable" else "not_predictive"}


# ------------------------------------------------------------------ 7 short-term and long-term variation

# Make the next class a frozen data holder, so its values cannot be changed after creation.
@dataclass(frozen=True)
# Define a class that stores a sigma value together with its kind (within or overall).
class KindedSigma:
    # The numeric value of the sigma.
    value: float
    # The kind of sigma, either "within" (short term) or "overall" (long term).
    kind: str                      # 'within' | 'overall'
    # The method used to calculate it; optional.
    method: str | None = None


# Define a function that calculates Cp, which must use a within sigma.
def cp_index_requires_within(sigma: KindedSigma, lsl, usl) -> float | None:
    # Explain that an overall sigma is not allowed here.
    """Cp (also CPU, CPL, Cr, control limits) accepts only a within sigma: an overall sigma raises ValueError."""
    # Check whether the sigma is not a "within" sigma.
    if sigma.kind != "within":
        # If so, stop with an error explaining the mistake.
        raise ValueError("Cp needs a within (short-term) sigma, not an overall one")
    # Return the Cp index worked out by the capability module.
    return cap.cp(sigma.value, lsl, usl)


# Define a function that calculates Pp, which must use an overall sigma.
def pp_index_requires_overall(sigma: KindedSigma, lsl, usl) -> float | None:
    # Explain that a within sigma is not allowed here.
    """Pp (also Ppk, PPU, PPL, Pr, default Cpm, expected PPM as delivered) accepts only an overall sigma."""
    # Check whether the sigma is not an "overall" sigma.
    if sigma.kind != "overall":
        # If so, stop with an error explaining the mistake.
        raise ValueError("Pp needs an overall (long-term) sigma, not a within one")
    # Return the index worked out by the capability module.
    return cap.cp(sigma.value, lsl, usl)


# Define a function that compares overall variation with within variation.
def short_term_and_long_term_variation(sigma_within: KindedSigma, sigma_overall: KindedSigma, cpk: float | None = None, ppk: float | None = None) -> dict:
    # Explain that a ratio above about 1.3 means the process moved between subgroups.
    """overall / within (and Ppk / Cpk) as the stability indicator; above about 1.3 the process moved between subgroups. Ratios below 1 are reported as is."""
    # Check whether the two sigmas were passed in the wrong order.
    if sigma_within.kind != "within" or sigma_overall.kind != "overall":
        # If so, stop with an error.
        raise ValueError("pass the within sigma first and the overall sigma second")
    # Work out overall divided by within, or None if the within sigma is zero.
    ratio = None if not sigma_within.value > 0 else sigma_overall.value / sigma_within.value
    # Decide whether the process moved: true when the ratio is above 1.3.
    moved = bool(ratio is not None and ratio > 1.3)
    # Return the ratio, a reason code if it could not be calculated, and the Ppk divided by Cpk ratio if both exist.
    return {"overall_over_within": ratio, "reason_code": None if ratio is not None else "ZERO_WITHIN_SIGMA", "ppk_over_cpk": None if not cpk or ppk is None else ppk / cpk, "between_subgroup_movement": moved,
            # Add a message to the result only when the process moved between subgroups.
            "message": "process moves between subgroups" if moved else None}


# ------------------------------------------------------------------ 8 independence assumption

# List the suggested remedies when readings depend on each other.
INDEPENDENCE_REMEDIES = ["longer sampling interval", "residual (AR(1)) chart", "EWMA prediction chart", "individuals chart with overall-sigma limits plus a trend test"]


# Define a function that checks whether readings are independent of each other.
def independence_assumption(values, min_n: int = 30, times=None) -> dict:
    # Explain in a note how the lag-1 autocorrelation is judged, and what is recommended for strong dependence.
    """Lag-1 autocorrelation of the plotted baseline points. NaN / Inf readings are dropped and counted (n_dropped) first. n < min_n: 'not_assessed' (no
    classification). Zero variance: valid False, reason ZERO_VARIANCE. |r1| <= 1.96/sqrt(n) 'independent'; <= 0.5 'weak'; above 'strong'. A significant
    Mann-Kendall trend (n >= 8) is named: 'trend, not autocorrelation' with a pointer to the trend chart. A negative r1 beyond the bound adds a warning. With
    `times`, sampling_regular False (flagged) when the gap CV exceeds 0.5. Recommendation for 'strong' (in order): longer sampling interval, residual (AR(1))
    chart, EWMA prediction chart, individuals with overall-sigma limits."""
    # Import the distribution checks module under a shorter name.
    from app.spc import distribution_checks as dc
    # Turn the readings into a numpy array of decimal numbers.
    raw = np.asarray(values, dtype="float64")
    # Mark which readings are real, finite numbers.
    ok = np.isfinite(raw)
    # Keep only the real readings, and count how many were dropped.
    x, n_dropped = raw[ok], int((~ok).sum())
    # Count the readings that remain.
    n = len(x)
    # Assume sampling is regular until the times show otherwise.
    reg = True
    # Check whether times were given and there is one time per reading.
    if times is not None and len(times) == len(raw):
        # Turn every time into a plain number of seconds so the gaps can be measured.
        t = np.asarray([float(v) if isinstance(v, (int, float, np.integer, np.floating)) else np.datetime64(v, "s").astype("int64") for v in np.asarray(times, dtype=object)[ok]], dtype="float64")
        # Work out the gaps between neighbouring times.
        gaps = np.diff(t)
        # Sampling is regular when the gaps vary by no more than half of their average.
        reg = bool(len(gaps) == 0 or gaps.mean() == 0 or gaps.std() / gaps.mean() <= 0.5)
    # Build the default result, used when there is not enough data to judge.
    base = {"r1": None, "n": n, "n_dropped": n_dropped, "classification": "not_assessed", "recommendation": None, "recommendations": [], "warnings": [],
            # Finish the default result with the trend flag, validity, reason, regular-sampling flag and explanation.
            "trend_detected": False, "valid": True, "reason_code": None, "sampling_regular": reg, "explanation": None}
    # Check whether the sampling is not regular.
    if not reg:
        # If so, add a warning about irregular sampling intervals.
        base["warnings"] = ["IRREGULAR_SAMPLING_INTERVALS"]
    # Check whether there are readings and they are all the same value.
    if n >= 1 and np.ptp(x) == 0:
        # If so, return an invalid result, because the correlation cannot be worked out.
        return {**base, "valid": False, "reason_code": "ZERO_VARIANCE"}
    # Check whether there are too few readings to judge.
    if n < min_n or n < 3:
        # If so, return the default "not assessed" result.
        return base
    # Work out the lag-1 autocorrelation (how much each reading depends on the one before it).
    r1 = float(dc._acf(x, 1)[0])
    # Work out the limit below which the correlation counts as noise.
    bound = 1.96 / math.sqrt(n)
    # If there are at least 8 readings, run a trend test on them.
    mk = dc.mann_kendall_trend_test(x, min_n=3) if n >= 8 else None
    # Decide whether a significant trend was found.
    trend = bool(mk and mk["p_value"] < 0.05)
    # Classify as independent, weak or strong dependence.
    cls = "independent" if abs(r1) <= bound else "weak" if abs(r1) <= 0.5 else "strong"
    # Add a warning if the correlation is strongly negative.
    warns = base["warnings"] + (["NEGATIVE_AUTOCORRELATION_OVER_ADJUSTMENT_OR_MIXED_STREAMS"] if r1 < -bound else [])
    # Start with no recommendation.
    rec = None
    # Start with an empty list of recommendations.
    recs: list[str] = []
    # Start with no explanation.
    expl = None
    # Check whether there is a trend and some dependence was found.
    if trend and cls != "independent":
        # If so, explain that the dependence is caused by the trend, so look at the trend chart.
        expl = "trend, not autocorrelation: the lag-1 correlation is produced by the trend; look at the trend chart"
    # Check whether the dependence is strong.
    if cls == "strong":
        # If so, recommend the trend chart when there is a trend, otherwise the longer list of remedies.
        rec = "trend chart" if trend else ("longer sampling interval, a residual (AR(1)) chart, an EWMA prediction chart, or an individuals chart with overall-sigma limits plus a trend test")
        # Use the standard list of remedies, in order.
        recs = INDEPENDENCE_REMEDIES                     # in this order
    # Return the default result with the correlation, class, recommendations, warnings, trend flag and bound filled in.
    return {**base, "r1": r1, "classification": cls, "recommendation": rec, "recommendations": list(recs), "warnings": warns, "trend_detected": trend, "bound": bound,
            # Add the explanation to the returned result.
            "explanation": expl}


# ------------------------------------------------------------------ 9 normality assumption

# List the next steps to take when readings are not normal (causes first, other models last).
NORMALITY_NEXT_STEPS = ["look for outliers", "look for mixtures of populations", "check for a physical bound", "check rounding / measurement resolution",
                        # Finish the list with the last step, a fitted distribution or a transformation.
                        "then a fitted distribution or a transformation"]      # causes first, a different model last


# Define a function that checks whether the readings follow a normal curve.
def normality_assumption(values, alpha: float = 0.05, one_sided: bool = False) -> dict:
    # Explain in a note how normality is judged and what happens with fewer than 20 readings.
    """Anderson-Darling p >= alpha for n >= 20, otherwise 'not_assessed' with a warning (the Shapiro-Wilk statistic is still shown). normality_ok is None when
    not assessed. When false the caller offers: look for causes first (outliers, mixtures, a bound, rounding), then a fitted distribution or a transformation."""
    # Import the distribution checks module under a shorter name.
    from app.spc import distribution_checks as dc
    # Turn the readings into a numpy array of decimal numbers.
    raw = np.asarray(values, dtype="float64")
    # Keep only the real, finite readings.
    x = raw[np.isfinite(raw)]
    # Count how many readings were dropped.
    n_dropped = int(len(raw) - len(x))
    # Count the readings that remain.
    n = len(x)
    # Check whether the characteristic is one-sided (such as a value that cannot go below zero).
    if one_sided:                                   # a one-sided characteristic (a bound at zero, a ceiling) is not normal by nature: the normal method is skipped by default
        # If so, skip the normal test and return a "skipped" result.
        return {"test": None, "statistic": None, "p_value": None, "n": n, "n_dropped": n_dropped, "normality_ok": None, "status": "skipped",
                # Add the warning and the reason to the skipped result.
                "warnings": ["ONE_SIDED_NORMAL_METHOD_SKIPPED"], "reason": "ONE_SIDED_CHARACTERISTIC"}
    # Check whether there are fewer than 3 readings or all readings are equal.
    if n < 3 or np.ptp(x) == 0:
        # If so, return a "not assessed" result with a warning.
        return {"test": None, "statistic": None, "p_value": None, "n": n, "n_dropped": n_dropped, "normality_ok": None, "status": "not_assessed", "warnings": ["TOO_FEW_OR_IDENTICAL_READINGS"]}
    # Check whether there are fewer than 20 readings.
    if n < 20:
        # If so, run the smaller Shapiro-Wilk test, only for display.
        sw = dc.shapiro_wilk_test(x)
        # Return a "not assessed" result that still shows the test numbers.
        return {"test": "shapiro_wilk", "statistic": sw["statistic"], "p_value": sw["p_value"], "n": n, "n_dropped": n_dropped, "normality_ok": None, "status": "not_assessed",
                # Add the warning that fewer than 20 readings is too few to judge.
                "warnings": ["FEWER_THAN_20_READINGS_NORMALITY_NOT_ASSESSED"]}
    # Run the Anderson-Darling normality test.
    ad = dc.anderson_darling_test(x)
    # Check whether the test rejects normality but there are only a few different values (a coarse gauge).
    if ad["p_value"] < alpha and len(np.unique(x)) < 10:         # a coarse gauge makes the test reject for the wrong reason: a resolution warning, not a rejection
        # If so, return a "not assessed" result, because coarse rounding would cause a false rejection.
        return {"test": "anderson_darling", "statistic": ad["statistic"], "p_value": ad["p_value"], "n": n, "n_dropped": n_dropped, "normality_ok": None, "status": "not_assessed",
                # Add the coarse-resolution warning and reason.
                "warnings": ["COARSE_RESOLUTION_NORMALITY_NOT_ASSESSED"], "reason": "COARSE_RESOLUTION"}
    # Decide whether the data passes: true when the p-value is at least alpha.
    ok = bool(ad["p_value"] >= alpha)
    # Add a warning only when normality was rejected.
    warns = [] if ok else ["NORMALITY_REJECTED_LOOK_FOR_CAUSES_THEN_USE_A_NON_NORMAL_METHOD"]
    # Suggest next steps only when normality was rejected.
    steps = [] if ok else list(NORMALITY_NEXT_STEPS)
    # Check whether there are fewer than 10 different values.
    if len(np.unique(x)) < 10:
        # If so, add a warning about ties from a coarse gauge.
        warns.append("COARSE_RESOLUTION_TIES")
    # Return the test result, p-value, status, warnings and next steps.
    return {"test": "anderson_darling", "statistic": ad["statistic"], "p_value": ad["p_value"], "n": n, "n_dropped": n_dropped, "normality_ok": ok, "status": "ok" if ok else "rejected",
            # Add the skewness and kurtosis numbers to the result.
            "warnings": warns, "next_steps": steps, **dc.skew_kurtosis(x)}


# ------------------------------------------------------------------ 10 zones

# Define a function that splits the space between the limits into one-sigma zones.
def zones(cl: float, ucl: float, lcl: float, values=None, lcl_is_clamped: bool = False) -> dict:
    # Explain in a note how the one-sigma zones are built and what is returned for each point.
    """Six bands of one sigma between the limits: band width above = (UCL - CL)/3, below = (CL - LCL)/3 (per-point limits are passed point by point). Returns
    {u1, u2, l1, l2} (l1 / l2 None when the LCL is clamped: no lower zones) and, for `values`, each point's zone 'C' | 'B' | 'A' | 'OUT' and side
    'above' | 'below' | 'on'. A point exactly on a boundary belongs to the outer zone (display only; the rules stay strict)."""
    # Work out the width of one zone above and below the centre line.
    wu, wl = (ucl - cl) / 3.0, (cl - lcl) / 3.0
    # Check whether either width is not above zero.
    if not (wu > 0 and wl > 0):
        # If so, return no zones, because the variance is zero.
        return {"zones": None, "points": [], "reason_code": "ZERO_VARIANCE"}
    # Build the zone boundaries; the lower ones are None when the lower limit is clamped.
    z = {"u1": cl + wu, "u2": cl + 2 * wu, "l1": None if lcl_is_clamped else cl - wl, "l2": None if lcl_is_clamped else cl - 2 * wl}
    # Start an empty list for the zone of each point.
    pts = []
    # Loop over the readings, or over nothing if none were given.
    for v in (values if values is not None else []):
        # Work out how far this reading is from the centre line.
        d = v - cl
        # Decide whether it is above, below or exactly on the centre line.
        side = "above" if d > 0 else "below" if d < 0 else "on"
        # Work out how many zone widths away from the centre it is.
        k = abs(d) / (wu if d >= 0 else wl)
        # Save its zone: C (inner), B, A, or OUT, together with its side.
        pts.append({"zone": "C" if k < 1 else "B" if k < 2 else "A" if k < 3 else "OUT", "side": side})
    # Return the zone boundaries and each point's zone.
    return {"zones": z, "points": pts}


# ------------------------------------------------------------------ 11 over-adjustment

# Set the smallest number of points needed for the runs test.
RUNS_MIN_POINTS = 20            # the runs test about the median is not judged below this many points
# Set the smallest number of points needed for the alternation test.
ALTERNATION_MIN_POINTS = 14     # the smallest series any pattern test can judge


# Define a function that detects over-adjustment (tampering) of the process.
def over_adjustment(adjustment_times, signal_times, point_times, values, lookback_points: int = 10, min_n_r1: int = 30) -> dict:
    # Explain in a note how tampering is detected and when the verdict is "possible_tampering".
    """Detects tampering. A recorded adjustment is warranted when a chart signal occurred within the last `lookback_points` plotted points before it (a signal
    acknowledged afterwards still counts). unwarranted_rate = unwarranted / all. Also: the alternation rule (14 alternating points), the runs test about the
    median (too many runs) and a negative lag-1 autocorrelation beyond -1.96/sqrt(n) with n >= 30. verdict 'possible_tampering' when unwarranted adjustments exist
    or the series pattern shows over-correction; None (no verdict) when there is no adjustment and too few points for any pattern test."""
    # Import the distribution checks module under a shorter name.
    from app.spc import distribution_checks as dc
    # Import the rules module under the short name R.
    from app.spc import rules as R
    # Make a list of the times when adjustments were recorded.
    adj = list(adjustment_times)
    # Convert the plotted point times into date-time values.
    pt = [np.datetime64(t) for t in point_times]
    # Convert the signal times into date-time values.
    sg = [np.datetime64(t) for t in signal_times]
    # Start counting the adjustments that were not warranted.
    unwarranted = 0
    # Loop over every recorded adjustment.
    for a in adj:
        # Make sure this adjustment time is a date-time value.
        a = np.datetime64(a)
        # Find the points plotted up to the time of the adjustment.
        before = [i for i, t in enumerate(pt) if t <= a]
        # Check whether there were no points before the adjustment.
        if not before:
            # If so, count it as unwarranted, because no signal could have led to it.
            unwarranted += 1
            # Move on to the next adjustment.
            continue
        # Find the start of the look-back window just before the adjustment.
        lo = pt[max(0, len(before) - lookback_points)]
        # Check whether no signal happened inside that window.
        if not any(lo <= s <= a for s in sg):
            # If so, count the adjustment as unwarranted.
            unwarranted += 1
    # Turn the readings into a numpy array of decimal numbers.
    x = np.asarray(values, dtype="float64")
    # Start the count of alternating-point signals at zero.
    alt = 0
    # Check whether there are enough readings and they are not all equal.
    if len(x) >= 14 and np.ptp(x) > 0:
        # Build the data the rules need, using the mean and standard deviation of the readings.
        ctx = R.build_context(x, float(x.mean()), max(float(x.std(ddof=1)), 1e-12))
        # Count how many signals the 14-alternating-points rule gives.
        alt = len(R.RULES["R7_ALTERNATING_14"](ctx, None))
    # Start the runs result and the autocorrelation as "not worked out".
    runs, r1 = None, None
    # Check whether there are enough readings for the runs test.
    if len(x) >= RUNS_MIN_POINTS and np.ptp(x) > 0:
        # Run the runs test.
        rt = dc.runs_test(x)
        # Keep the key numbers of the runs test, or None if the test was not valid.
        runs = {"runs": rt["runs"], "expected": rt["expected_runs"], "direction": rt["direction"], "p_value": rt["p_value"]} if rt["valid"] else None
    # Check whether there are enough readings for the autocorrelation check.
    if len(x) >= min_n_r1 and np.ptp(x) > 0:
        # Work out the lag-1 autocorrelation.
        r1 = float(dc._acf(x, 1)[0])
    # Decide whether the series shows an over-correction pattern from alternation, too many runs, or negative correlation.
    pattern = alt > 0 or bool(runs and runs["direction"] == "too_many" and runs["p_value"] < 0.05) or bool(r1 is not None and r1 < -1.96 / math.sqrt(len(x)))
    # Return the counts, the unwarranted rate, the correlation and the alternation count.
    return {"adjustments": len(adj), "unwarranted": unwarranted, "unwarranted_rate": (unwarranted / len(adj)) if adj else None, "r1": r1, "alternation_signals": alt,
            # Add the runs result and a verdict: none, possible tampering, or ok.
            "runs_test": runs, "verdict": None if (not adj and len(x) < ALTERNATION_MIN_POINTS) else "possible_tampering" if (unwarranted > 0 or pattern) else "ok"}


# ------------------------------------------------------------------ 12 subgroup size and sensitivity

# Define a function that shows how subgroup size changes the chance of seeing a shift.
def subgroup_size_and_sensitivity(delta: float, power: float = 0.5, L: float = 3.0, ns=(1, 2, 3, 4, 5, 6, 8, 9, 10, 15, 20, 25), rate_per_h: float | None = None) -> dict:
    # Explain in a note what the table of subgroup sizes shows and when EWMA or CUSUM is recommended.
    """Detection probability of one subgroup P(n) and ARL1 = 1/P for sizes ns, the smallest n for the required power, and the guidance of the sheet. delta = 0 ->
    ValueError; n required above 25 recommends EWMA / CUSUM; n = 1 is a last resort."""
    # Import the error type used for bad subgroup sizes.
    from app.errors import BadArgument
    # Import the run-length module under a short name.
    from app.spc import run_length as rl
    # Loop over every subgroup size that was asked for.
    for n_ in ns:
        # Check whether the size is a boolean, not a whole number, or less than 1.
        if isinstance(n_, bool) or not isinstance(n_, int) or n_ < 1:
            # If so, stop with an error saying sizes must be positive whole numbers.
            raise BadArgument("every subgroup size must be a positive whole number")
    # Work out the smallest subgroup size that reaches the required power.
    req = rl.sample_size_to_detect_a_shift(delta, power, L)
    # Build a table with the detection chance and the average run length for every size.
    table = [{"n": n, "power": rl.xbar_power(delta, n, L), "arl1": 1 / rl.xbar_power(delta, n, L),
              # Add the time needed to collect each subgroup at the given production rate.
              "minutes_to_collect": None if not rate_per_h else n / rate_per_h * 60.0} for n in ns]       # time to collect n parts at the production rate
    # Check whether the required size is above 25.
    if req["n_required"] > 25:
        # If so, recommend an EWMA or CUSUM chart instead of larger subgroups.
        rec = "n above 25: use an EWMA or CUSUM chart for a shift this small instead of larger subgroups"
    # Otherwise, check whether the shift is smaller than 1 sigma.
    elif abs(delta) < 1:
        # If so, recommend EWMA or CUSUM instead of very large subgroups.
        rec = "for shifts below 1 sigma prefer EWMA / CUSUM to very large subgroups"
    # Otherwise, check whether a size of 5 or less is enough.
    elif req["n_required"] <= 5:
        # If so, say this size detects the shift quickly, and remind the user to keep subgroups rational.
        rec = f"n = {max(req['n_required'], 2)} detects this shift quickly; keep the subgroup rational (short time span)"
    # Otherwise, use this fallback.
    else:
        # Say the size is needed, and remind the user to check the subgroup is still rational.
        rec = f"n = {req['n_required']}: check that the subgroup is still rational (collected in a short time span)"
    # Return the required size, the power reached, the table and the recommendation.
    return {"n_required": req["n_required"], "achieved_power": req["achieved_power"], "table": table, "recommendation": rec,
            # Add the time needed to collect the required number of parts.
            "minutes_to_collect_required": None if not rate_per_h else req["n_required"] / rate_per_h * 60.0}


# ------------------------------------------------------------------ 13 sampling frequency

# Define a function that works out how a sampling interval affects detection and false alarms.
def sampling_frequency(arl0: float, arl1: float, interval_s: float, rate_per_h: float | None = None, fraction_nonconforming: float | None = None,
                       # Finish the function's list of inputs, including an optional list of intervals to compare.
                       intervals=None) -> dict:
    # Explain in a note the formulas for time to detect, false-alarm spacing and units made before detection.
    """time to detect = (ARL1 - 0.5) h; false-alarm interval = ARL0 h; units before detection = time to detect x rate; expected nonconforming = that x fraction
    nonconforming after the shift. `intervals` (seconds) adds a comparison table. interval <= 0 -> ValueError."""
    # Check whether the interval is missing, zero or negative.
    if interval_s is None or not interval_s > 0:
        # Import the error type for a bad interval.
        from app.errors import InvalidInterval
        # Stop with an error explaining that the interval is missing, zero or negative.
        raise InvalidInterval("the sampling interval is missing, zero or negative")
    # Convert the sampling interval from seconds to hours.
    h = interval_s / 3600.0

    # Define a small helper that calculates detection time for one interval.
    def row(sec):
        # Work out the average hours until a shift is detected.
        t = (arl1 - 0.5) * sec / 3600.0
        # Return the interval, the hours to detect, and the units made before detection.
        return {"interval_s": float(sec), "hours_to_detect": t, "units_before_detection": None if rate_per_h is None else t * rate_per_h}
    # Calculate the same numbers for the interval that was asked for.
    base = row(interval_s)
    # Return the results: false-alarm spacing, hours to detect and units made before detection.
    return {"interval_s": interval_s, "arl0": arl0, "arl1": arl1, "hours_between_false_alarms": arl0 * h, "hours_to_detect": base["hours_to_detect"],
            # Add the uncorrected hours to detect and the units before detection.
            "hours_to_detect_without_correction": arl1 * h, "units_before_detection": base["units_before_detection"],
            # Add the expected number of faulty units, only when the needed numbers are known.
            "expected_nonconforming_units": None if base["units_before_detection"] is None or fraction_nonconforming is None else base["units_before_detection"] * fraction_nonconforming,
            # Add the false alarms per day and a table comparing several intervals.
            "false_alarms_per_day": 24.0 / (arl0 * h), "table": [row(i) for i in (intervals or [interval_s / 2, interval_s, interval_s * 2])]}


# Define a function that works out the fraction of faulty parts after the process shifts.
def fraction_nonconforming_after_shift(lsl, usl, mu: float, sigma: float, delta: float) -> float:
    # Give the formula it uses.
    """p(delta) = Phi((LSL - mu - delta sigma)/sigma) + 1 - Phi((USL - mu - delta sigma)/sigma)."""
    # Work out the share that falls below the lower specification limit, or 0 if there is none.
    lo = 0.0 if lsl is None else float(stats.norm.cdf((lsl - mu - delta * sigma) / sigma))
    # Work out the share that falls above the upper specification limit, or 0 if there is none.
    hi = 0.0 if usl is None else float(stats.norm.sf((usl - mu - delta * sigma) / sigma))
    # Return the two shares added together.
    return lo + hi


# ------------------------------------------------------------------ 14 how much data for limits

# Define a function that says how much data is needed before limits can be frozen.
def how_much_data_for_limits(n_subgroups: int, n_readings: int, n_products: int = 1, min_points: int | None = None, r1: float | None = None) -> dict:
    # Describe the trial, provisional and established levels.
    """limit_status: fewer than 20 subgroups (or 20 individual readings) -> 'trial' (cannot be frozen without an override); 20-24 subgroups or fewer than 100
    readings -> 'provisional'; at least 25 subgroups and 100 readings -> 'established'. A recalculation is proposed once the baseline reaches 100 subgroups."""
    # Check whether no minimum number of points was given.
    if min_points is None:
        # Import the app settings module.
        from app import appconfig
        # Read the minimum number of points from the app settings.
        min_points = appconfig.get_min_points_for_limits()
    # Check whether there are fewer subgroups than the minimum.
    if n_subgroups < min_points:
        # If so, the limits are only "trial".
        st = "trial"
    # Otherwise, check whether there are at least 25 subgroups and 100 readings.
    elif n_subgroups >= 25 and n_readings >= 100:
        # If so, the limits are "established".
        st = "established"
    # Otherwise.
    else:
        # The limits are "provisional".
        st = "provisional"
    # Decide whether this is a short-run case: trial limits with several products.
    short_run = st == "trial" and n_products > 1              # several parts, each with too few readings for limits of its own: standardise them (Z-MR chart)
    # Add a warning when readings depend strongly on each other, because then more points are needed.
    warnings = ["AUTOCORRELATED_DATA_NEED_MORE_POINTS"] if r1 is not None and abs(r1) > 0.5 else []        # a warning only: the status rule is unchanged
    # Return the status, the counts, whether freezing is allowed, and a hint to review after 100 subgroups.
    return {"limit_status": st, "n_points": n_subgroups, "n_readings": n_readings, "n_found": n_subgroups, "n_required": min_points, "may_freeze": st != "trial",
            # Add the chart route for short runs, and the warnings.
            "review_proposed": n_subgroups >= 100, "route_to": "ZMR" if short_run else None, "warnings": warnings}


# ------------------------------------------------------------------ 15 how much data for capability

# Define a function that says whether there is enough data for a capability study.
def how_much_data_for_capability(n_readings: int, n_subgroups: int | None = None) -> dict:
    # Explain the minimum (30) and the preferred (100) number of readings.
    """n_ok = N >= 30 individual readings; n_preferred = N >= 100 (or 25 subgroups). Below 30 no index is returned (the route answers 422)."""
    # Return whether there are at least 30 readings, whether there are enough for the preferred level, and the counts.
    return {"n_ok": n_readings >= 30, "n_preferred": n_readings >= 100 or bool(n_subgroups and n_subgroups >= 25), "n_found": n_readings, "n_required": 30}


# Define a function that says whether the capability index is demonstrated.
def capability_verdict(value: float | None, lower: float | None, threshold: float = 1.33, rule: str = "lower") -> str | None:
    # Explain that it uses the lower confidence bound by default.
    """'demonstrated' when the judged quantity (the lower confidence bound by default, or the point estimate) reaches the threshold, else 'not_demonstrated'."""
    # Check whether there is no value to judge.
    if value is None:
        # If so, return None.
        return None
    # Choose the number to judge: the lower bound by default, otherwise the plain value.
    judged = lower if rule == "lower" and lower is not None else value
    # Return "demonstrated" if the number reaches the threshold, otherwise "not_demonstrated".
    return "demonstrated" if judged >= threshold else "not_demonstrated"


# ------------------------------------------------------------------ 16 measurement resolution

# Define a function that checks whether the gauge resolution is fine enough.
def measurement_resolution(ranges, readings, sigma_within: float, declared_resolution: float | None = None, range_ucl: float | None = None,
                           # Finish the function's list of inputs, including the tolerance.
                           tolerance: float | None = None) -> dict:
    # Describe the checks: distinct ranges, share of zero ranges and the size of the smallest step.
    """Checks on the baseline: number of distinct range values within the range limit, share of zero ranges, the observed increment (smallest non-zero difference
    between distinct readings) over sigma_within. adequate: >= 5 distinct ranges, <= 25 % zeros and increment <= sigma/2; marginal: exactly 4 distinct ranges or increment
    up to sigma; inadequate otherwise."""
    # Turn the ranges into a numpy array of decimal numbers.
    r = np.asarray(ranges, dtype="float64")
    # Check whether a range upper limit was given.
    if range_ucl is not None:
        # If so, keep only the ranges within that limit.
        r = r[r <= range_ucl]
    # Find the distinct readings after rounding away tiny binary errors.
    x = np.unique(np.round(np.asarray(readings, dtype="float64"), 12))        # 0.1 steps carry binary noise (0.30000000000000004): round it away first
    # Find the smallest step between distinct readings, or None if there is only one.
    inc = round(float(np.min(np.diff(x))), 12) if len(x) > 1 else None
    # Use the declared resolution if there is one, otherwise the observed step.
    use = declared_resolution if declared_resolution else inc
    # Count the distinct range values.
    n_distinct = int(len(np.unique(np.round(r, 12))))
    # Work out the share of ranges that are exactly zero.
    zero = float(np.mean(r == 0)) if len(r) else 0.0
    # Work out the step divided by the within sigma, or None if it cannot be done.
    ratio = None if use is None or not sigma_within > 0 else use / sigma_within
    # Note whether the resolution was declared, observed or unknown.
    source = "declared" if declared_resolution else ("observed" if inc is not None else None)
    # Check for the worst case: fewer than 4 distinct ranges, many zero ranges or a step bigger than sigma.
    if n_distinct < 4 or zero > 0.25 or (ratio is not None and ratio > 1.0):
        # If so, the resolution is "inadequate".
        st = "inadequate"
    # Otherwise, check for the middle case: exactly 4 distinct ranges or a step bigger than half a sigma.
    elif n_distinct == 4 or (ratio is not None and ratio > 0.5):
        # If so, the resolution is "marginal".
        st = "marginal"
    # Otherwise.
    else:
        # The resolution is "adequate".
        st = "adequate"
    # Start with no note.
    note = None
    # Check whether the resolution is not adequate.
    if st != "adequate":
        # If so, write a note that the gauge is too coarse for this process.
        note = "the gauge is too coarse for this process: rounding and truncation cannot be told apart from the data, so both are reported as a coarse resolution"
    # Return the declared resolution and where it came from.
    return {"resolution_declared": declared_resolution, "resolution_source": source,
            # Add a note when the observed step was used, and the main note.
            "resolution_note": "no resolution declared on the parameter: the observed increment is used" if source == "observed" else None, "note": note,
            # Add a reason code if the within sigma is zero.
            "reason_code": None if sigma_within > 0 else "ZERO_SIGMA_WITHIN",
            # Add the observed step, the distinct-range count, the zero share and the sigma.
            "increment_observed": inc, "n_distinct_ranges": n_distinct, "share_zero_ranges": zero, "sigma_within": sigma_within,
            # Add the step divided by sigma and the final status.
            "increment_over_sigma": None if inc is None or not sigma_within > 0 else inc / sigma_within, "status": st,
            # Add whether the step is at most a tenth of the tolerance.
            "tolerance_rule_ok": None if use is None or not tolerance else bool(use <= tolerance / 10.0 + 1e-12)}        # the increment is at most a tenth of the tolerance


# ------------------------------------------------------------------ 17 measurement system first

# Define a function that judges the measurement system before the process is judged.
def measurement_system_first(pct_grr_tv: float | None, pct_grr_tol: float | None, ndc: int | None, study_date=None, today=None, validity_months: int = 12,
                             # Finish the function's list of inputs, including the basis ("tv" or tolerance).
                             basis: str = "tv") -> dict:
    # Describe the levels: under 10 % acceptable, 10 to 30 % conditional, over 30 % unacceptable.
    """status from the latest gauge R&R study: %GRR < 10 acceptable, 10-30 conditional, > 30 unacceptable on the stated basis ('tv' total variation for control
    use, 'tolerance' for product acceptance); control use also needs ndc >= 5. No study 'unknown'; older than the validity period 'expired'."""
    # Check whether there is no gauge study at all.
    if pct_grr_tv is None and pct_grr_tol is None:
        # If so, return the status "unknown" with empty values.
        return {"status": "unknown", "basis": basis, "pct_grr_tv": None, "pct_grr_tol": None, "ndc": None, "expired": False}
    # Assume the study has not expired.
    expired = False
    # Check whether both the study date and today's date are known.
    if study_date is not None and today is not None:
        # Work out how many whole months have passed since the study.
        months = (today.year - study_date.year) * 12 + (today.month - study_date.month) - (1 if today.day < study_date.day else 0)
        # The study has expired if that is longer than the allowed period.
        expired = months > validity_months
    # Pick which percentage to judge: total variation or tolerance.
    pct = pct_grr_tv if basis == "tv" else pct_grr_tol
    # Check whether the study has expired.
    if expired:
        # If so, the status is "expired".
        st = "expired"
    # Otherwise, check whether there is no percentage for this basis.
    elif pct is None:
        # If so, the status is "unknown".
        st = "unknown"
    # Otherwise, judge the percentage.
    else:
        # Choose "acceptable" below 10, "conditional" up to 30, otherwise "unacceptable".
        st = "acceptable" if pct < 10 else "conditional" if pct <= 30 else "unacceptable"
        # Check whether it is acceptable on the total-variation basis but ndc is below 5.
        if basis == "tv" and st == "acceptable" and ndc is not None and ndc < 5:
            # If so, lower the status to "conditional".
            st = "conditional"
    # Return the status, the basis, the percentages, ndc and the expired flag.
    return {"status": st, "basis": basis, "pct_grr_tv": pct_grr_tv, "pct_grr_tol": pct_grr_tol, "ndc": ndc, "expired": expired}


# Define a function that works out the true process Cp after removing gauge variation.
def true_process_cp(cp_observed: float, pct_grr_tv: float) -> float:
    # Give the formula it uses.
    """Cp_true = Cp_obs / sqrt(1 - (%GRR_TV / 100)^2): the observed variance is process variance plus gauge variance."""
    # Return the observed Cp divided by the square root of one minus the squared gauge share.
    return cp_observed / math.sqrt(1 - (pct_grr_tv / 100) ** 2)


# ------------------------------------------------------------------ 18 stratification and mixed streams

# Define a function that checks whether readings from several streams are mixed.
def stratification_and_mixed_streams(groups: dict, alpha: float = 0.01, share_threshold: float = 0.20, test: str = "anova") -> dict:
    # Explain in a note how streams are compared with a one-way ANOVA and when they are called "mixed".
    """One-way ANOVA of the readings by stream key. between-stream variance sigma2_b = (MSB - MSW)/n0 (n0 = the effective group size), share = sigma2_b /
    (sigma2_b + MSW). Verdict 'mixed' when p < alpha AND share > threshold; a significant difference below the share threshold (or a large share that is not
    significant) is information only. Recommendation: one chart per stream, a between / within chart, or a standardised short-run chart; many streams -> group charts."""
    # Import the inference module under a short name.
    from app.spc import inference as inf
    # Check whether the test name is neither "anova" nor "kruskal".
    if test not in ("anova", "kruskal"):
        # If so, stop with an error.
        raise ValueError("test must be 'anova' or 'kruskal'")
    # Turn each stream's readings into a numpy array.
    xs_all = {k: np.asarray(v, dtype="float64") for k, v in groups.items()}
    # Keep only the streams that have at least 3 readings.
    xs = {k: v for k, v in xs_all.items() if len(v) >= 3}                    # groups with fewer than 3 readings are excluded and listed
    # List the names of the streams that were left out.
    excluded = [str(k) for k, v in xs_all.items() if len(v) < 3]
    # Check whether fewer than 2 streams remain.
    if len(xs) < 2:
        # If so, return "single_stream", because there is nothing to compare.
        return {"n_levels": len(xs), "f": None, "p_value": None, "between_share": None, "verdict": "single_stream", "recommendation": None, "excluded": excluded,
                # Add the final result field for the short-run route.
                "short_run_route": None}
    # Run a one-way ANOVA across the streams and keep the result.
    a = dict(inf.one_way_anova(xs))
    # Check whether the rank-based Kruskal test was asked for and the ANOVA worked.
    if test == "kruskal" and a["f"] is not None:                    # the rank test judges significance; the variance share still comes from the mean squares
        # If so, run the Kruskal-Wallis test.
        kw = inf.kruskal_wallis(xs)
        # Use its p-value for the verdict when it has one.
        a["p_value"] = kw["p_value"] if kw["p_value"] is not None else a["p_value"]
    # Check whether the ANOVA could not give an F value.
    if a["f"] is None:
        # If so, return "single_stream" again.
        return {"n_levels": len(xs), "f": None, "p_value": None, "between_share": None, "verdict": "single_stream", "recommendation": None, "excluded": excluded,
                # Add the final result field for the short-run route.
                "short_run_route": None}
    # Collect the number of readings in each stream.
    n = np.array([len(v) for v in xs.values()], dtype=float)
    # Work out the number of streams and the total number of readings.
    k, N = len(xs), n.sum()
    # Work out the effective group size from the group sizes.
    n0 = (N - np.sum(n ** 2) / N) / (k - 1)
    # Work out the variance between streams, never below zero.
    s2b = max(0.0, (a["msb"] - a["msw"]) / n0)
    # Work out the share of total variance that comes from differences between streams.
    share = s2b / (s2b + a["msw"]) if s2b + a["msw"] > 0 else 0.0
    # Decide that the streams are mixed when the p-value is small and the share is large.
    mixed = bool(a["p_value"] < alpha and share > share_threshold)
    # Start with no recommendation.
    rec = None
    # Check whether the streams are mixed.
    if mixed:
        # If so, recommend one chart per stream, or a standardised short-run chart, when there are 8 streams or fewer.
        rec = ("one chart per stream, or - when the streams are intentionally pooled (a family of parts) - a standardised short-run chart" if k <= 8
               # Otherwise recommend a between/within chart or group charts.
               else "a between / within chart or group charts (max / min per group), not one test or chart per stream")
    # Otherwise, check whether the streams differ significantly.
    elif a["p_value"] < alpha:
        # If so, say the difference is small, so it is information only.
        rec = "streams differ significantly but the between-stream share is below the threshold: information only"
    # Otherwise, check whether the between-stream share is large.
    elif share > share_threshold:
        # If so, say the share is large but not significant, so it is information only.
        rec = "between-stream share is large but not statistically significant: information only"
    # Return the number of streams, the test, F value, p-value, share, verdict and recommendation.
    return {"n_levels": k, "test": test, "f": a["f"], "p_value": a["p_value"], "between_share": share, "verdict": "mixed" if mixed else "single_stream", "recommendation": rec,
            # Add the between-stream variance, the within mean square, the excluded streams and the short-run route.
            "sigma2_between": s2b, "msw": a["msw"], "excluded": excluded, "short_run_route": "ZMR" if mixed else None}


# ------------------------------------------------------------------ 19 false alarms against detection speed

# Define a function that compares false alarms with detection speed for the chosen rules.
def false_alarms_against_detection_speed(rule_keys: list[str], shifts=(0.5, 1.0, 1.5, 2.0), interval_s: float | None = None, n: int = 1, threshold: float = 100.0) -> dict:
    # Explain what is returned: average run lengths in points and, with an interval, in hours.
    """ARL0 of the enabled rules (exact Markov chain; keys as in run_length.RULES) and ARL1 for the reference shifts (a shift of delta sigma moves a subgroup
    mean by delta sqrt(n) of its own sigma), in points and, with the sampling interval, in time. needs_confirmation when ARL0 is below the threshold."""
    # Import the run-length module under a short name.
    from app.spc import run_length as rl
    # Work out the average run length with no shift (the time between false alarms).
    a0 = rl.combined_false_alarm_rate_of_several_rules(rule_keys, 0.0)["arl"]
    # Work out the average run length for each shift size that was asked for.
    by = {float(d): rl.combined_false_alarm_rate_of_several_rules(rule_keys, d * math.sqrt(n))["arl"] for d in shifts}
    # Start the result with these values and with the other fields left empty.
    out = {"arl0": a0, "arl1_by_shift": by, "needs_confirmation": a0 < threshold, "threshold": threshold, "false_alarms_per_month": None, "hours_to_detect_by_shift": None,
           # Finish the result with the hours-between-false-alarms field.
           "hours_between_false_alarms": None}
    # Check whether a sampling interval was given.
    if interval_s:
        # If so, convert it from seconds to hours.
        h = interval_s / 3600.0
        # Work out the false alarms per month.
        out["false_alarms_per_month"] = 30 * 24 / (a0 * h)
        # Work out the hours between false alarms.
        out["hours_between_false_alarms"] = a0 * h
        # Work out the hours needed to detect each shift.
        out["hours_to_detect_by_shift"] = {d: (v - 0.5) * h for d, v in by.items()}
    # Return the result.
    return out


# ------------------------------------------------------------------ 20 treat outliers carefully

# Define a function that checks whether an outlier may be excluded.
def treat_outliers_carefully(is_excluded: bool, code: str | None, reason: str | None, n_baseline: int, n_excluded_after: int, max_share: float = 0.10) -> dict:
    # Explain the rules: a reason code, a reason of at least 10 characters and at most 10 % of points excluded.
    """An exclusion needs a reason code and a reason of at least 10 characters (ValueError 'REASON_REQUIRED' -> 400); after it the baseline may not have more than
    `max_share` of its points excluded (409 EXCLUSION_LIMIT_EXCEEDED). Re-including needs a reason too. Never deletes a row."""
    # Check whether the reason is missing or too short, or an exclusion has no code.
    if not (reason and len(reason.strip()) >= 10) or (is_excluded and not (code and code.strip())):
        # If so, stop with the error REASON_REQUIRED.
        raise ValueError("REASON_REQUIRED")
    # Work out the share of the baseline that would be excluded.
    share = n_excluded_after / n_baseline if n_baseline else 0.0
    # Check whether this exclusion would pass the allowed share.
    if is_excluded and share > max_share + 1e-12:
        # If so, stop with an error that says how many points would be excluded and what the limit is.
        raise PreconditionFailed("EXCLUSION_LIMIT_EXCEEDED", f"{n_excluded_after} of {n_baseline} baseline points ({100 * share:.0f} %) would be excluded; the limit is {100 * max_share:.0f} %",
                                 # Pass the share as extra detail with the error.
                                 share=share)
    # Return "ok" and the share excluded.
    return {"ok": True, "baseline_share_excluded": share}


# ------------------------------------------------------------------ 21 attribute chart sample size

# Define a function that checks whether the samples are big enough for an attribute chart.
def attribute_chart_sample_size(model: str, rate: float, sizes) -> dict:
    # Explain in a note how the expected count per sample decides adequate, marginal or inadequate.
    """Expected count per sample: binomial n p-bar, Poisson u-bar n. >= 5 adequate; 1 to 5 marginal (exact limits); < 1 inadequate (G or T chart, or a larger sample). n is
    judged at the 10th percentile of the sample sizes. recommended_n_for_lcl: n > 9 (1 - p)/p (binomial) for a non-zero LCL; n for a 50 % chance of at least one
    defective per sample: ln 0.5 / ln (1 - p). rate 0 cannot be sized (suggest G / T)."""
    # Turn the sample sizes into a numpy array of decimal numbers.
    s = np.asarray(sizes, dtype="float64")
    # Check whether there are no sizes, or any size is not above zero.
    if len(s) == 0 or not np.all(s > 0):
        # If so, stop with an error.
        raise ValueError("sizes must be positive")
    # Check whether the model is neither "binomial" nor "poisson".
    if model not in ("binomial", "poisson"):
        # If so, stop with an error.
        raise ValueError("model must be binomial or poisson")
    # Check whether the rate is not a finite number or is outside its allowed range.
    if not (isinstance(rate, (int, float)) and math.isfinite(rate)) or rate < 0 or (model == "binomial" and rate > 1):
        # If so, stop with an error that explains the allowed rate.
        raise ValueError("the rate must be a finite number: a proportion in [0, 1] (binomial) or a non-negative count per unit (Poisson)")
    # Take the 10th percentile of the sample sizes as the "small" size to judge.
    n_min = float(np.percentile(s, 10))
    # Check whether the rate is zero or less.
    if rate <= 0:
        # If so, return an "inadequate" result that recommends a G chart.
        return {"model": model, "rate": rate, "n_min": n_min, "expected_count_min": 0.0, "share_zero_samples": 1.0, "status": "inadequate", "recommended_n_for_lcl": None,
                # Fill the remaining fields of that result with None.
                "recommended_chart": "G", "n_for_half_chance": None, "n_for_expected_5": None}
    # Work out the expected count in a small sample.
    expected = n_min * rate
    # Work out the share of samples that would have zero events.
    zero_share = float(np.mean(np.exp(-s * rate) if model == "poisson" else (1 - rate) ** s))
    # Judge the status: adequate at 5 or more, marginal from 1 up, otherwise inadequate.
    st = "adequate" if expected >= 5 else "marginal" if expected >= 1 else "inadequate"
    # Return the model, rate, size, expected count, zero share and status.
    return {"model": model, "rate": rate, "n_min": n_min, "expected_count_min": expected, "share_zero_samples": zero_share, "status": st,
            # Add the sample size needed for a non-zero lower limit (binomial only).
            "recommended_n_for_lcl": (int(math.floor(9 * (1 - rate) / rate + 1e-9)) + 1) if model == "binomial" else None,
            # Add the chart recommendation based on the status.
            "recommended_chart": None if st == "adequate" else ("exact limits" if st == "marginal" else "G"),
            # Add the sample size for a 50 % chance of one event, and the size for an expected count of 5.
            "n_for_half_chance": math.ceil(math.log(0.5) / math.log(1 - rate)) if model == "binomial" and rate < 1 else None, "n_for_expected_5": math.ceil(5 / rate)}


# ------------------------------------------------------------------ 22 reaction plan

# Set the default time limits for each severity: minutes to acknowledge and hours to close.
DEFAULT_SLA = {"high": {"ack_min": 15, "close_h": 8}, "medium": {"ack_min": 60, "close_h": 24}, "low": {"ack_min": 240, "close_h": 72}}


# Define a function that moves a signal to its next life-cycle state.
def signal_transition(current: str | None, action: str) -> str:
    # Describe the allowed life cycle from open to closed.
    """Life cycle open -> acknowledged -> in_action -> closed | closed_no_cause. acknowledge needs 'open'; start_action needs 'acknowledged' (acknowledging with an
    action text goes straight to in_action); close needs 'acknowledged' or 'in_action'. Anything else raises PreconditionFailed(INVALID_SIGNAL_TRANSITION)."""
    # Use "open" when no current state is given.
    cur = current or "open"
    # Build the table of allowed moves from (state, action) to the new state.
    nxt = {("open", "acknowledge"): "acknowledged", ("open", "acknowledge_with_action"): "in_action", ("acknowledged", "start_action"): "in_action",
           # Continue the table with the closing moves.
           ("acknowledged", "close"): "closed", ("in_action", "close"): "closed", ("acknowledged", "close_no_cause"): "closed_no_cause",
           # Finish the table with the move to closed without a cause.
           ("in_action", "close_no_cause"): "closed_no_cause"}
    # Check whether this move is not in the table.
    if (cur, action) not in nxt:
        # If so, stop with an error saying the signal cannot do that action now.
        raise PreconditionFailed("INVALID_SIGNAL_TRANSITION", f"a signal that is {cur!r} cannot {action}")
    # Return the new state.
    return nxt[(cur, action)]


# Define a function that checks whether a signal may be closed.
def can_close(cause_code: str | None, action_text: str | None, verification: str | None, no_cause_found: bool = False) -> None:
    # Explain what is needed: an action text, a verification, and a cause code unless no cause was found.
    """Closing needs an action text and a verification, and a cause code unless 'no cause found' (closed_no_cause, counted). ValueError names the missing parts."""
    # List the required texts that are missing or blank.
    missing = [n for n, v in (("action_text", action_text), ("verification", verification)) if not (v and v.strip())]
    # Check whether a cause is required and the cause code is missing.
    if not no_cause_found and not (cause_code and cause_code.strip()):
        # If so, add the cause code to the missing list.
        missing.append("cause_code")
    # Check whether anything is missing.
    if missing:
        # If so, stop with an error that names what is missing.
        raise ValueError("incomplete: " + ", ".join(missing))


# Define a function that works out whether a signal is overdue and how far.
def signal_escalation(severity, status, detected_at, now, sla=None) -> dict:
    # Explain in a note how the overdue flag and escalation levels 0 to 3 are decided.
    """is_overdue and escalation level of one signal: 0 on time (or closed), 1 past its service level (unacknowledged past ack_min, or unclosed past close_h),
    2 past twice that, 3 past four times that. Level only; nothing is sent (no delivery channel yet)."""
    # Use the default time limits when none are given.
    sla = sla or DEFAULT_SLA
    # Use "open" when no status is given.
    st = status or "open"
    # Check whether the signal is closed or has no detection time.
    if st in ("closed", "closed_no_cause") or detected_at is None:
        # If so, return "not overdue" with level 0.
        return {"is_overdue": False, "escalation_level": 0}
    # Get the time limits for this severity, using "medium" if it is unknown.
    lim = sla.get(severity or "medium", sla["medium"])
    # Choose the limit in minutes: the acknowledge time if open, otherwise the close time.
    limit_min = lim["ack_min"] if st == "open" else lim["close_h"] * 60
    # Work out how many times over the limit the signal's age is.
    ratio = ((now - detected_at).total_seconds() / 60) / limit_min
    # Pick the level: 0 on time, 1 up to twice the limit, 2 up to four times, 3 beyond that.
    level = 0 if ratio <= 1 else 1 if ratio <= 2 else 2 if ratio <= 4 else 3
    # Return whether it is overdue and the level.
    return {"is_overdue": level > 0, "escalation_level": level}


# Define a function that summarises how well signals are handled.
def reaction_metrics(signals, now, sla=None) -> dict:
    # Describe the input signals and what is calculated.
    """signals: dicts severity, status, detected_at, acknowledged_at, closed_at, cause_code. open = not closed; overdue = unacknowledged past the severity's ack time or
    unclosed past its close time; median minutes to acknowledge, median hours to close, share closed with a cause."""
    # Use the default time limits when none are given.
    sla = sla or DEFAULT_SLA
    # Collect the signals that are not closed.
    opened = [s for s in signals if (s.get("status") or "open") not in ("closed", "closed_no_cause")]
    # Start the overdue counter at zero.
    overdue = 0
    # Loop over each signal that is not closed.
    for s in opened:
        # Get the time limits for this signal's severity.
        lim = sla.get(s.get("severity") or "medium", sla["medium"])
        # Work out its age in minutes.
        age_min = (now - s["detected_at"]).total_seconds() / 60
        # Check whether it is still open and older than the acknowledge time.
        if (s.get("status") or "open") == "open" and age_min > lim["ack_min"]:
            # If so, count it as overdue.
            overdue += 1
        # Otherwise, check whether it is older than the close time.
        elif age_min > lim["close_h"] * 60:
            # If so, count it as overdue.
            overdue += 1
    # Work out the minutes each signal took to be acknowledged.
    ack = [(s["acknowledged_at"] - s["detected_at"]).total_seconds() / 60 for s in signals if s.get("acknowledged_at") is not None and s.get("detected_at") is not None]
    # Work out the hours each signal took to be closed.
    clo = [(s["closed_at"] - s["detected_at"]).total_seconds() / 3600 for s in signals if s.get("closed_at") is not None and s.get("detected_at") is not None]
    # Collect the signals that were closed.
    closed = [s for s in signals if (s.get("status") or "") in ("closed", "closed_no_cause")]
    # Collect those closed with a cause.
    with_cause = [s for s in closed if s["status"] == "closed" and s.get("cause_code")]
    # Return the open count, the overdue count and the median minutes to acknowledge and hours to close.
    return {"open": len(opened), "overdue": overdue, "median_minutes_to_ack": float(np.median(ack)) if ack else None, "median_hours_to_close": float(np.median(clo)) if clo else None,
            # Add the percentage of closed signals that had a cause.
            "pct_closed_with_cause": 100 * len(with_cause) / len(closed) if closed else None}


# ------------------------------------------------------------------ 23 recalculate limits only after a real change

# Define a function that checks whether limits may be recalculated after a real process change.
def recalculate_limits_only_after_a_real_change(change_event: dict | None, justification: str | None, baseline_from, baseline_to, n_subgroups: int, critical: bool = False,
                                                # Finish the function's list of inputs, including who asked and who approved.
                                                requested_by: str | None = None, approved_by: str | None = None, override: bool = False, min_subgroups: int = 20) -> dict:
    # Describe the rules a new limits version must meet.
    """A new limit version needs a linked change record (FACT_EVENT type PROCESS_CHANGE; 409 CHANGE_RECORD_REQUIRED unless `override`), a justification of at least 20
    characters (ValueError), a baseline that starts at or after the change (409 BASELINE_PREDATES_CHANGE), at least 20 subgroups (422) and, for a critical chart, an
    approver different from the requester (otherwise 'pending_approval'). The old row is closed with VALID_TO = the change time, never edited."""
    # Check whether there is no change record and no override.
    if change_event is None and not override:
        # If so, stop with an error that a change record is needed.
        raise PreconditionFailed("CHANGE_RECORD_REQUIRED", "A limit revision needs a linked process-change record")
    # Check whether the written reason is missing or shorter than 20 characters.
    if not (justification and len(justification.strip()) >= 20):
        # If so, stop with an error.
        raise ValueError("justification must have at least 20 characters")
    # Check whether the baseline starts before the process change.
    if change_event is not None and np.datetime64(baseline_from) < np.datetime64(change_event["started_at"]):
        # If so, stop with an error, because the baseline must come entirely after the change.
        raise PreconditionFailed("BASELINE_PREDATES_CHANGE", "The baseline must be collected entirely after the change")
    # Check whether there are too few subgroups.
    if n_subgroups < min_subgroups:
        # If so, stop with an error for insufficient data.
        raise InsufficientData(n_subgroups, min_subgroups)
    # Decide whether approval is still pending: true for a critical chart unless a different person approved it.
    pending = bool(critical and not (approved_by and approved_by != requested_by))
    # Return the status (pending or approved), the start time and the other details of the decision.
    return {"status": "pending_approval" if pending else "approved", "valid_from": None if change_event is None else change_event["started_at"], "exception": bool(override and change_event is None)}
