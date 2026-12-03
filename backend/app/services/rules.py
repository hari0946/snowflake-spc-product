import json
from datetime import datetime

from app import appconfig, executor
from app.db import repo
from app.errors import InvalidInput, PreconditionFailed
from app.services.charts import Outcome, _chart_or_404, _chart_type
from app.spc import rules as R
from app.spc import run_length as rl


def effective_codes(rule_set: str, rules_in, chart_type: str):
    """Rule codes (with params) a rule set enables on this chart type: a named set skips the rules that do not fit the chart; CUSTOM must be valid as given."""
    if rule_set == R.CUSTOM:
        if not rules_in:
            raise InvalidInput("CUSTOM needs a list of rules")
        plan = [(r.rule_code, r.params) for r in rules_in if r.enabled]
        for c, _ in plan:
            if c not in R.RULES:
                raise InvalidInput(f"unknown rule_code {c!r}")
        R.check_rule_params(plan)
        R.check_rules_for_chart([c for c, _ in plan], chart_type)
        return plan
    if rules_in:
        raise InvalidInput("rules are only given with rule_set = CUSTOM")
    if rule_set == "WESTGARD" and chart_type != R.LEVEY_JENNINGS_CHART_TYPE:
        raise InvalidInput("rule set WESTGARD applies only to Levey-Jennings charts")
    plan = []
    for c in R.RULE_SETS[rule_set]:
        try:
            R.check_rules_for_chart([c], chart_type)
            plan.append((c, None))
        except (R.RuleNotAllowed, R.RuleNotApplicable):
            pass
    return plan


async def combined_arl0(codes):
    keys = list(dict.fromkeys(rl.ENGINE_TO_ARL[c] for c in codes if c in rl.ENGINE_TO_ARL))
    unsupported = [c for c in codes if c not in rl.ENGINE_TO_ARL]
    if not keys:
        return None, unsupported
    r = await executor.run_light(rl.combined_false_alarm_rate_of_several_rules, keys, 0.0)
    return r["arl"], unsupported


async def put_rules(chart_id: int, body) -> Outcome:
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    try:
        plan = effective_codes(body.rule_set, body.rules, chart["CHART_TYPE"])
    except R.RuleConflict:
        raise
    arl0, unsupported = await combined_arl0([c for c, _ in plan])
    thr = appconfig.get_false_alarm_arl0_min()
    if arl0 is not None and arl0 < thr and not body.acknowledge_false_alarm_rate:
        raise PreconditionFailed("CONFIRM_FALSE_ALARM_RATE",
                                 f"These rules give an in-control ARL of {arl0:.1f} points (below {thr:g}): set acknowledge_false_alarm_rate = true to apply them",
                                 arl0=arl0, threshold=thr)
    rows = [(c, True, "null" if p is None else json.dumps(p)) for c, p in plan] if body.rule_set == R.CUSTOM else []
    res = await repo.replace_chart_rules(chart_id, body.rule_set, rows)
    extra = await _speed_figures(chart, ctype, [c for c, _ in plan])
    return Outcome({**extra, "chart_id": chart_id, "rule_set": body.rule_set, "rules": [{"rule_code": c, "enabled": True, "params": p} for c, p in plan],
                    "arl0": arl0, "arl0_exact": not unsupported, "unsupported_rules": unsupported, "threshold": thr,
                    "acknowledged": bool(body.acknowledge_false_alarm_rate)}, res.query_id)


async def _speed_figures(chart, ctype, codes) -> dict:
    """ARL1 for 0.5 / 1 / 1.5 / 2 sigma and the times that follow from the chart's sampling interval (false alarms against detection speed)."""
    from app.services.run_length import _observed_interval
    from app.spc import logic
    keys = list(dict.fromkeys(rl.ENGINE_TO_ARL[c] for c in codes if c in rl.ENGINE_TO_ARL))
    if not keys:
        return {}
    n = chart.get("SUBGROUP_SIZE")
    n = 1 if n is None or n != n or not ctype.subgroup_chart else int(n)
    gap, _, _ = await _observed_interval(chart)
    r = await executor.run_light(logic.false_alarms_against_detection_speed, keys, (0.5, 1.0, 1.5, 2.0), gap, n, appconfig.get_false_alarm_arl0_min())
    frozen = [x for x in (await repo.fetch_limits(chart["CHART_ID"], datetime(1900, 1, 1), datetime(9999, 12, 31))).frame["LOCKED_BY"] if x is not None and x == x]
    return {"arl1_by_shift": {str(k): v for k, v in r["arl1_by_shift"].items()}, "false_alarms_per_month": r["false_alarms_per_month"],
            "hours_to_detect_by_shift": None if r["hours_to_detect_by_shift"] is None else {str(k): v for k, v in r["hours_to_detect_by_shift"].items()},
            "interval_s": gap, "arl_approximate": not frozen,
            "suggestion": "for small-shift detection use an EWMA or CUSUM chart with ARL0 near 370-500 instead of stacking rules" if r["arl0"] < 200 else None}


def catalogue() -> dict:
    return {"rules": [{"rule_code": c, "name": R.rule_name(c), "family": R.RULE_INFO.get(c, ("other", None))[0],
                       "window_false_alarm_probability": R.RULE_INFO.get(c, ("other", None))[1], "arl_key": rl.ENGINE_TO_ARL.get(c),
                       "arl0": R.rule_arl(c), "min_points": R.min_points(c), "hint": R.RULE_HINTS.get(c)} for c in sorted(R.RULES)],
            "rule_sets": {k: list(v) for k, v in R.RULE_SETS.items()}}
