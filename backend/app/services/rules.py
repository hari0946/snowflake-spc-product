# Import json, used to store rule settings as text.
import json
# Import datetime, the type for dates and times.
from datetime import datetime

# Import the app settings and the executor that runs calculations.
from app import appconfig, executor
# Import the database helper functions.
from app.db import repo
# Import the errors that can be raised.
from app.errors import InvalidInput, PreconditionFailed
# Import helpers that find a chart and its type.
from app.services.charts import Outcome, _chart_or_404, _chart_type
# Import the rule definitions, under the name R.
from app.spc import rules as R
# Import the run length calculations, under the name rl.
from app.spc import run_length as rl


# Define the function that finds which rules a rule set switches on for a chart type.
def effective_codes(rule_set: str, rules_in, chart_type: str):
    # A description of what it returns.
    """Rule codes (with params) a rule set enables on this chart type: a named set skips the rules that do not fit the chart; CUSTOM must be valid as given."""
    # If the rule set is custom, do the next lines.
    if rule_set == R.CUSTOM:
        # If no rules were given, do the next line.
        if not rules_in:
            # Raise an error saying a list of rules is needed.
            raise InvalidInput("CUSTOM needs a list of rules")
        # Keep the rules that are switched on, with their settings.
        plan = [(r.rule_code, r.params) for r in rules_in if r.enabled]
        # Check each rule.
        for c, _ in plan:
            # If a rule code is not known, do the next line.
            if c not in R.RULES:
                # Raise an error naming it.
                raise InvalidInput(f"unknown rule_code {c!r}")
        # Check the settings of the rules.
        R.check_rule_params(plan)
        # Check the rules fit this chart type.
        R.check_rules_for_chart([c for c, _ in plan], chart_type)
        # Return the rules.
        return plan
    # If rules were given for a set that is not custom, do the next line.
    if rules_in:
        # Raise an error saying rules go only with the custom set.
        raise InvalidInput("rules are only given with rule_set = CUSTOM")
    # If the set is Westgard and the chart is not Levey-Jennings, do the next line.
    if rule_set == "WESTGARD" and chart_type != R.LEVEY_JENNINGS_CHART_TYPE:
        # Raise an error saying Westgard applies only to Levey-Jennings charts.
        raise InvalidInput("rule set WESTGARD applies only to Levey-Jennings charts")
    # Start an empty list of rules.
    plan = []
    # Go through each rule of the set.
    for c in R.RULE_SETS[rule_set]:
        # Try to use it.
        try:
            # Check the rule fits the chart type.
            R.check_rules_for_chart([c], chart_type)
            # Add the rule.
            plan.append((c, None))
        # If the rule does not fit, do the next line.
        except (R.RuleNotAllowed, R.RuleNotApplicable):
            # Skip it.
            pass
    # Return the rules.
    return plan


# Define the function that works out the combined in-control run length.
async def combined_arl0(codes):
    # List the rules that have a known run length key, without repeats.
    keys = list(dict.fromkeys(rl.ENGINE_TO_ARL[c] for c in codes if c in rl.ENGINE_TO_ARL))
    # List the rules that have none.
    unsupported = [c for c in codes if c not in rl.ENGINE_TO_ARL]
    # If there are no keys, do the next line.
    if not keys:
        # Return nothing and the list of rules without keys.
        return None, unsupported
    # Calculate the combined false alarm rate in a worker thread.
    r = await executor.run_light(rl.combined_false_alarm_rate_of_several_rules, keys, 0.0)
    # Return the run length and the list of rules without keys.
    return r["arl"], unsupported


# Define the function that saves the rules of a chart.
async def put_rules(chart_id: int, body) -> Outcome:
    # Read the chart from the database, or fail if it is not found.
    chart = (await _chart_or_404(chart_id)).row
    # Find the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Try to find the rules.
    try:
        # Find the rules the chart will use.
        plan = effective_codes(body.rule_set, body.rules, chart["CHART_TYPE"])
    # If the rules conflict, do the next line.
    except R.RuleConflict:
        # Pass the error on.
        raise
    # Work out the combined run length.
    arl0, unsupported = await combined_arl0([c for c, _ in plan])
    # Take the lowest run length that is allowed.
    thr = appconfig.get_false_alarm_arl0_min()
    # If the run length is too low and the person did not accept it, do the next lines.
    if arl0 is not None and arl0 < thr and not body.acknowledge_false_alarm_rate:
        # Raise an error asking the person to confirm.
        raise PreconditionFailed("CONFIRM_FALSE_ALARM_RATE",
                                 # Include the figure and the lowest allowed value in the message.
                                 f"These rules give an in-control ARL of {arl0:.1f} points (below {thr:g}): set acknowledge_false_alarm_rate = true to apply them",
                                 # Add the figure and the lowest allowed value to the error.
                                 arl0=arl0, threshold=thr)
    # Make the rows to save, only for a custom set.
    rows = [(c, True, "null" if p is None else json.dumps(p)) for c, p in plan] if body.rule_set == R.CUSTOM else []
    # Replace the rules of the chart in the database.
    res = await repo.replace_chart_rules(chart_id, body.rule_set, rows)
    # Work out the extra figures about speed of detection.
    extra = await _speed_figures(chart, ctype, [c for c, _ in plan])
    # Return the answer with the rules and the run length.
    return Outcome({**extra, "chart_id": chart_id, "rule_set": body.rule_set, "rules": [{"rule_code": c, "enabled": True, "params": p} for c, p in plan],
                    # Add whether the figure is exact, the rules without a figure and the threshold.
                    "arl0": arl0, "arl0_exact": not unsupported, "unsupported_rules": unsupported, "threshold": thr,
                    # Add whether the person accepted it, and the query id.
                    "acknowledged": bool(body.acknowledge_false_alarm_rate)}, res.query_id)


# Define the function that works out the speed of detection figures.
async def _speed_figures(chart, ctype, codes) -> dict:
    # A description of the figures.
    """ARL1 for 0.5 / 1 / 1.5 / 2 sigma and the times that follow from the chart's sampling interval (false alarms against detection speed)."""
    # Import the helper that finds the sampling interval.
    from app.services.run_length import _observed_interval
    # Import the logic calculations.
    from app.spc import logic
    # List the rules that have a known run length key.
    keys = list(dict.fromkeys(rl.ENGINE_TO_ARL[c] for c in codes if c in rl.ENGINE_TO_ARL))
    # If there are none, do the next line.
    if not keys:
        # Return an empty answer.
        return {}
    # Take the subgroup size of the chart.
    n = chart.get("SUBGROUP_SIZE")
    # Use 1 for charts without subgroups.
    n = 1 if n is None or n != n or not ctype.subgroup_chart else int(n)
    # Find the observed gap between readings.
    gap, _, _ = await _observed_interval(chart)
    # Calculate the run length after shifts and the false alarms per month.
    r = await executor.run_light(logic.false_alarms_against_detection_speed, keys, (0.5, 1.0, 1.5, 2.0), gap, n, appconfig.get_false_alarm_arl0_min())
    # Find out whether the chart has frozen limits.
    frozen = [x for x in (await repo.fetch_limits(chart["CHART_ID"], datetime(1900, 1, 1), datetime(9999, 12, 31))).frame["LOCKED_BY"] if x is not None and x == x]
    # Start the answer with the run length after each shift and the false alarms per month.
    return {"arl1_by_shift": {str(k): v for k, v in r["arl1_by_shift"].items()}, "false_alarms_per_month": r["false_alarms_per_month"],
            # Add the hours to detect each shift.
            "hours_to_detect_by_shift": None if r["hours_to_detect_by_shift"] is None else {str(k): v for k, v in r["hours_to_detect_by_shift"].items()},
            # Add the interval and whether the figures are approximate.
            "interval_s": gap, "arl_approximate": not frozen,
            # Add a suggestion when the run length is low.
            "suggestion": "for small-shift detection use an EWMA or CUSUM chart with ARL0 near 370-500 instead of stacking rules" if r["arl0"] < 200 else None}


# Define the function that gives the catalogue of all rules.
def catalogue() -> dict:
    # Return the list of rules, each with its code, name and family.
    return {"rules": [{"rule_code": c, "name": R.rule_name(c), "family": R.RULE_INFO.get(c, ("other", None))[0],
                       # Add the false alarm chance per window and the key used to find the combined run length.
                       "window_false_alarm_probability": R.RULE_INFO.get(c, ("other", None))[1], "arl_key": rl.ENGINE_TO_ARL.get(c),
                       # Add the run length of the rule alone, the least points it needs and its hint, for every rule in order.
                       "arl0": R.rule_arl(c), "min_points": R.min_points(c), "hint": R.RULE_HINTS.get(c)} for c in sorted(R.RULES)],
            # Return the rule sets and the rules they hold.
            "rule_sets": {k: list(v) for k, v in R.RULE_SETS.items()}}
