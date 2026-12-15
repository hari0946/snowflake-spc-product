# Describe this file: the use-cases of the SPC logic sheet, which load data from the database and call the pure maths in app.spc.logic.
"""SPC logic sheet: use-cases around the pure decision functions of app.spc.logic (repository I/O here, maths there)."""
# Let type hints be stored as plain text so newer type-hint styles work everywhere.
from __future__ import annotations

# Import datetime tools for dates, time gaps and time zones.
from datetime import datetime, timedelta, timezone
# Import Any, the type hint for "any kind of value".
from typing import Any

# Import numpy for fast number-array work.
import numpy as np
# Import pandas for working with tables and timestamps.
import pandas as pd

# Import the app settings and the executor that runs heavy work off the main thread.
from app import appconfig, executor
# Import the repository, the module that talks to the database.
from app.db import repo
# Import the error types this file raises for bad input, missing data and failed conditions.
from app.errors import InvalidInput, NotFound, PreconditionFailed, InsufficientData
# Import the charts service under the short name ch.
from app.services import charts as ch
# Import the shared result type and chart helpers from the charts service.
from app.services.charts import Outcome, _chart_or_404, _chart_type, none_if_na
# Import the helper that loads the readings of a chart.
from app.services.measurements import load_measurements
# Import the SPC constants and the pure logic functions.
from app.spc import constants, logic

# Define a very early and a very late date, used to ask for "all time".
_WIDE_FROM, _WIDE_TO = datetime(1900, 1, 1), datetime(9999, 12, 31)
# List the signal severities from most to least serious.
SEVERITIES = ("high", "medium", "low")


# Define a helper that gives the current time.
def _now() -> datetime:
    # Return the current time in UTC.
    return datetime.now(timezone.utc)


# Define a helper that turns any time into a plain UTC time with no time-zone label.
def _naive(t) -> datetime:
    # Turn the value into a pandas timestamp.
    t = pd.Timestamp(t)
    # If it has a time zone, convert it to UTC and drop the label, then return it as a normal datetime.
    return (t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t).to_pydatetime()


# Define a helper that turns a table into a list of plain dictionaries.
def _records(frame: pd.DataFrame) -> list[dict]:
    # Replace missing values with None and return one dictionary per row.
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


# Define an async helper that fetches the frozen (locked) limit rows of a chart.
async def _frozen_rows(chart_id: int) -> list[dict]:
    # Fetch all limits of the chart and keep only the rows that have a LOCKED_BY value.
    return [r for r in _records((await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)).frame) if r.get("LOCKED_BY")]


# ------------------------------------------------------------------ signals: status, life cycle, reaction plan (items 1, 22)

# Define a function that gives the life-cycle status of a stored signal.
def signal_status(row: dict) -> str:
    # Describe the function, including how older rows get a status.
    """Life-cycle status of a stored signal; rows written before the life cycle existed derive it from the acknowledgement."""
    # Read the stored status of the signal.
    st = none_if_na(row.get("STATUS"))
    # Check whether a status is stored.
    if st:
        # If so, return it.
        return st
    # Otherwise, return "acknowledged" if someone acknowledged it, and "open" if not.
    return "acknowledged" if none_if_na(row.get("ACKNOWLEDGED_BY")) else "open"


# Define a function that turns a signal row into the dictionary the API returns.
def signal_view(row: dict, rule_names: dict | None = None) -> dict:
    # Import the rules module here, to look up rule names.
    from app.spc import rules
    # Start the returned dictionary with the signal id, chart id, point id and rule code.
    return {"signal_id": int(row["SIGNAL_ID"]), "chart_id": int(row["CHART_ID"]), "point_id": str(int(row["POINT_ID"])), "rule_code": row["RULE_CODE"],
            # Add the list of rule codes, the side of the point, and the severity.
            "rule_codes": [row["RULE_CODE"]], "side": ch.SIDE_TO_API.get(none_if_na(row.get("SIDE")), none_if_na(row.get("SIDE"))), "severity": row.get("SEVERITY"),
            # Add the status, the time it was detected, and who acknowledged it.
            "status": signal_status(row), "detected_at": none_if_na(row.get("DETECTED_AT")), "acknowledged_by": none_if_na(row.get("ACKNOWLEDGED_BY")),
            # Add when it was acknowledged, the cause code and the action text.
            "acknowledged_at": none_if_na(row.get("ACKNOWLEDGED_AT")), "cause_code": none_if_na(row.get("CAUSE_CODE")), "action_text": none_if_na(row.get("ACTION_TEXT")),
            # Add the verification note, and who closed it and when.
            "verification": none_if_na(row.get("VERIFICATION")), "closed_by": none_if_na(row.get("CLOSED_BY")), "closed_at": none_if_na(row.get("CLOSED_AT")),
            # Add the readable rule name, or the code itself if the rule is unknown.
            "rule_name": rules.rule_name(row["RULE_CODE"]) if row["RULE_CODE"] in rules.RULES else row["RULE_CODE"],
            # Add the escalation information, which says whether the signal is overdue.
            **logic.signal_escalation(row.get("SEVERITY"), signal_status(row), _py(row.get("DETECTED_AT")), _now().replace(tzinfo=None))}


# Define a function that groups signals on the same point into one case.
def _group_cases(views: list[dict]) -> list[dict]:
    # Explain that several rules on one point become one case.
    """Several rules firing on the same point open one case carrying all rule codes (the first signal's id)."""
    # Start an empty dictionary of cases, keyed by chart and point.
    cases: dict[tuple, dict] = {}
    # Loop over each signal view.
    for v in views:
        # Build the key from the chart id and the point id.
        k = (v["chart_id"], v["point_id"])
        # Check whether a case already exists for this point.
        if k in cases:
            # If so, add this signal's rule code to the case.
            cases[k]["rule_codes"].append(v["rule_code"])
            # Add this signal's id to the case.
            cases[k]["signal_ids"].append(v["signal_id"])
            # Keep the highest escalation level of the signals.
            cases[k]["escalation_level"] = max(cases[k]["escalation_level"], v["escalation_level"])
            # Mark the case overdue if its escalation level is above zero.
            cases[k]["is_overdue"] = cases[k]["escalation_level"] > 0
            # Define the order of the life-cycle steps, from least to most advanced.
            order = ("open", "acknowledged", "in_action", "closed_no_cause", "closed")       # the case is as far along as its least advanced signal
            # Check whether this signal is less advanced than the case's current status.
            if order.index(v["status"]) < order.index(cases[k]["status"]):
                # If so, set the case to this signal's status.
                cases[k]["status"] = v["status"]
            # Check whether this signal is more severe than the case's current severity.
            if SEVERITIES.index(v["severity"] or "low") < SEVERITIES.index(cases[k]["severity"] or "low"):
                # If so, set the case to this severity.
                cases[k]["severity"] = v["severity"]
        # Otherwise, there is no case for this point yet.
        else:
            # Create the case from this signal with lists of its rule code and its id.
            cases[k] = {**v, "rule_codes": [v["rule_code"]], "signal_ids": [v["signal_id"]]}
    # Return the cases as a list.
    return list(cases.values())


# Define an async helper that finds the last points plotted on a chart.
async def _window_point_ids(chart, ctype, window_points: int) -> tuple[list[str] | None, Any, Any]:
    # Describe the helper and what it returns.
    """The last `window_points` plotted points of the chart: (point ids, first time, last time), or (None, ...) when the chart has no plot of its own."""
    # Start a block to catch errors.
    try:
        # Load the readings of the chart over all time.
        m = await load_measurements(chart, _WIDE_FROM, _WIDE_TO)
        # Work out the plotted points from the readings.
        pts = ctype.plot_points(m.frame)
    # If the chart type has no plot of its own, handle the error.
    except Exception:           # noqa: BLE001  chart types that do not plot measurements
        # Return nothing for the ids and times.
        return None, None, None
    # Check whether there are no points.
    if len(pts.values) == 0:
        # If so, return an empty list and no times.
        return [], None, None
    # Take the ids of the last points as text.
    ids = [str(int(i)) for i in pts.point_ids[-window_points:]]
    # Turn the times into a clean series of timestamps.
    t = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    # Return the ids, the first time and the last time of the window.
    return ids, t.iloc[-len(ids)], t.iloc[-1]


# Define an async function that gives the status of a chart.
async def chart_status(chart_id: int, window_points: int = 25) -> Outcome:
    # Explain the status values and how the window is evaluated.
    """'trial' without frozen limits; else 'signal' while any signal of the last W points is unacknowledged, otherwise 'in_control'. The window is
    (re-)evaluated first, so late-arriving data only re-evaluate the affected window."""
    # Load the chart, or stop with a "not found" error.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Fetch the frozen limit rows.
    frozen = await _frozen_rows(chart_id)
    # Fetch the notices of the chart.
    notices = await _notices(chart_id)
    # Check whether there are no frozen limits.
    if not frozen:
        # If so, return a "trial" status with the notices.
        return Outcome({"chart_id": chart_id, **logic.common_cause_and_special_cause(False, [], window_points), "notices": notices}, "q-status")
    # Find the ids and times of the last points.
    ids, t0, t1 = await _window_point_ids(chart, ctype, window_points)
    # Check whether there are any points.
    if ids:
        # Start a block to catch errors.
        try:
            # Re-evaluate the signals of that window so late data is included.
            await ch.get_signals(chart_id, t0.to_pydatetime(), (t1 + pd.Timedelta(seconds=1)).to_pydatetime(), None)
        # If the window cannot be evaluated, handle the error.
        except (InvalidInput, PreconditionFailed):
            # Ignore it and carry on.
            pass
    # Fetch the stored signals of the chart.
    res = await repo.fetch_signals_of_charts([chart_id])
    # Turn the signal rows into plain dictionaries.
    rows = _records(res.frame)
    # Check whether the window of points is known.
    if ids is not None:
        # If so, make a set of the point ids.
        keep = set(ids)
        # Keep only the signals on points in the window.
        rows = [r for r in rows if str(int(r["POINT_ID"])) in keep]
    # Work out the status from the signals in the window.
    out = logic.common_cause_and_special_cause(True, [{"status": signal_status(r), "detected_at": none_if_na(r.get("DETECTED_AT"))} for r in rows], window_points)
    # Return the chart id, the status and the notices.
    return Outcome({"chart_id": chart_id, **out, "notices": notices}, res.query_id)


# Define an async helper that fetches the notices of a chart.
async def _notices(chart_id: int) -> list[dict]:
    # Fetch the notice rows and turn them into dictionaries.
    rows = _records((await repo.fetch_notices(chart_id)).frame)
    # Import the json module under the name _j.
    import json as _j
    # Start building the list of notices, one dictionary per row.
    return [{"notice_id": int(r["NOTICE_ID"]), "kind": r["KIND"], "limit_id": None if r["LIMIT_ID"] is None else int(r["LIMIT_ID"]), "created_at": none_if_na(r["CREATED_AT"]),
             # Add who created the notice and its details, read from JSON text if needed.
             "created_by": r["CREATED_BY"], "details": _j.loads(r["DETAILS"]) if isinstance(r["DETAILS"], str) else (r["DETAILS"] or {})} for r in rows]


# Define an async function that records a notice when baseline data changes after freezing.
async def note_baseline_change(param_id, measured_at, measurement_id: int, user: str, is_excluded: bool, action: str | None = None) -> int:
    # Explain that frozen limits do not change, but a notice is stored.
    """Editing or excluding baseline data after a freeze does not change the frozen limits: it stores a BASELINE_CHANGED notice on each chart whose frozen
    baseline window holds the reading. Returns the number of notices stored."""
    # Start the counter at zero and read the time of the changed reading.
    n, t = 0, pd.Timestamp(measured_at)
    # Loop over the charts of the parameter.
    for chart in _records((await repo.fetch_charts_of_param(param_id)).frame):
        # Read the chart id.
        cid = int(chart["CHART_ID"])
        # Loop over the frozen limit rows of the chart.
        for r in await _frozen_rows(cid):
            # Read the baseline start and end of the row.
            bf, bt = none_if_na(r.get("BASELINE_FROM")), none_if_na(r.get("BASELINE_TO"))
            # Check whether the baseline is missing, the row is closed, or the reading is outside the baseline.
            if bf is None or bt is None or none_if_na(r["VALID_TO"]) is not None or not (pd.Timestamp(bf) <= t <= pd.Timestamp(bt)):
                # If so, skip this row.
                continue
            # Store a BASELINE_CHANGED notice with the measurement id and the action.
            await repo.insert_notice(cid, int(r["LIMIT_ID"]), "BASELINE_CHANGED", {"measurement_id": str(measurement_id), "action": action or ("excluded" if is_excluded else "re-included"),
                                     # Add the note that the frozen limits are unchanged, then who and when.
                                     "note": "frozen limits are unchanged; recalculate deliberately (limits/revise) if the change matters"}, user, _now())
            # Count the notice.
            n += 1
    # Return how many notices were stored.
    return n


# Define an async function that lists the exceptions made when revising limits.
async def exceptions_list() -> Outcome:
    # Fetch the audit rows for limit-revise exceptions.
    res = await repo.fetch_audit_by_action("LIMITS_REVISE_EXCEPTION")
    # Build one dictionary per row with the time, the person and their role.
    out = [{"at": none_if_na(r["EVENT_AT"]), "actor": r["ACTOR"], "role": r["ACTOR_ROLE"], "chart_id": str(r["ENTITY_ID"]),
            # Add the chart id and the details, read from JSON text if needed.
            "details": __import__("json").loads(r["DETAILS"]) if isinstance(r["DETAILS"], str) else (r["DETAILS"] or {})} for r in _records(res.frame)]
    # Return the list.
    return Outcome(out, res.query_id)


# Define an async function that gives the status of a whole line (machine).
async def line_status(line_id: str) -> Outcome:
    # Explain that a line is a machine id and how its status is worked out.
    """A line is a MACHINE_ID: the status of each of its charts and the aggregate ('signal' when any chart signals, 'trial' when none has frozen limits)."""
    # Fetch the charts of the machine.
    charts = _records((await repo.fetch_charts_of_machine(line_id)).frame)
    # Work out the status of each chart.
    per = [(await chart_status(int(c["CHART_ID"]))).data for c in charts]
    # Check whether the machine has no charts.
    if not per:
        # If so, stop with a "not found" error.
        raise NotFound(f"No chart on line {line_id!r}")
    # Collect the status of each chart.
    states = [p["status"] for p in per]
    # Pick "signal" if any chart signals, else "in_control" if any is in control, else "trial".
    agg = "signal" if "signal" in states else "in_control" if "in_control" in states else "trial"
    # Collect the times of the last signals.
    times = [p["last_signal_at"] for p in per if p["last_signal_at"] is not None]
    # Return the line id, the overall status, the number of open signals and the last signal time.
    return Outcome({"line_id": line_id, "status": agg, "open_signals": sum(p["open_signals"] for p in per), "last_signal_at": max(times) if times else None,
                    # Add the per-chart statuses and the query name.
                    "charts": per}, "q-line-status")


# Define an async helper that loads a signal or stops if it does not exist.
async def _signal_or_404(signal_id: int) -> dict:
    # Fetch the signal row.
    row = (await repo.fetch_signal_any(signal_id)).row
    # Check whether it was not found.
    if row is None:
        # If so, import the error type.
        from app.errors import SignalNotFound
        # Raise a "signal not found" error.
        raise SignalNotFound(signal_id)
    # Return the signal row.
    return row


# Define an async function that lists signals for a line or a chart.
async def list_signals(status: str | None, line_id: str | None, chart_id: int | None) -> Outcome:
    # Check whether a chart id was given.
    if chart_id is not None:
        # If so, use just that chart.
        chart_ids = [chart_id]
    # Otherwise, check whether a line id was given.
    elif line_id is not None:
        # If so, use all charts of that machine.
        chart_ids = [int(c["CHART_ID"]) for c in _records((await repo.fetch_charts_of_machine(line_id)).frame)]
    # Otherwise, neither was given.
    else:
        # Stop with an error asking for one of them.
        raise InvalidInput("give line_id or chart_id")
    # Fetch the signals, filtered by status unless the status is none or "any".
    res = await repo.fetch_signals_of_charts(chart_ids, None if status in (None, "any") else status)
    # Turn the rows into signal views.
    views = [signal_view(r) for r in _records(res.frame)]
    # Check whether only open signals were asked for.
    if status == "open":
        # If so, keep only the ones whose status is "open".
        views = [v for v in views if v["status"] == "open"]
    # Group the signals into cases and return them.
    return Outcome(_group_cases(views), res.query_id)


# Define an async helper that updates the other signals on the same point.
async def _update_siblings(row: dict, signal_id: int, fields: dict, require: tuple) -> list[int]:
    # Explain that signals on one point form a case and move together.
    """Several rules on the same point are one case: the other signals of the point follow the life-cycle step of the one the user acted on."""
    # Start an empty list of updated ids.
    done = []
    # Loop over every signal of the chart.
    for r in _records((await repo.fetch_signals_of_charts([int(row["CHART_ID"])])).frame):
        # Check whether it is another signal on the same point with a matching status.
        if int(r["SIGNAL_ID"]) != signal_id and int(r["POINT_ID"]) == int(row["POINT_ID"]) and (signal_status(r) in [x or "open" for x in require]):
            # If so, update it and check that the update worked.
            if (await repo.update_signal(int(r["SIGNAL_ID"]), fields, require)).row.get("updated"):
                # Remember its id.
                done.append(int(r["SIGNAL_ID"]))
    # Return the ids that were updated.
    return done


# Define an async function that acknowledges a signal.
async def acknowledge(signal_id: int, user: str, cause_code: str | None, action_text: str | None) -> Outcome:
    # Explain that the signal moves from open to acknowledged and is never deleted.
    """open -> acknowledged (who, when); with an action text the case goes straight to in_action. The signal is never deleted."""
    # Load the signal or stop if it does not exist.
    row = await _signal_or_404(signal_id)
    # Work out the next status; with an action text it goes straight to "in_action".
    nxt = logic.signal_transition(signal_status(row), "acknowledge_with_action" if action_text and action_text.strip() else "acknowledge")
    # Read the current time.
    at = _now()
    # Build the fields to store: status, who, when, cause and action.
    fields = {"STATUS": nxt, "ACKNOWLEDGED_BY": user, "ACKNOWLEDGED_AT": _naive(at), "CAUSE_CODE": cause_code, "ACTION_TEXT": action_text, "ACKNOWLEDGE_NOTE": action_text}
    # Update the signal, but only if it is still open.
    res = await repo.update_signal(signal_id, fields, ("open", None))
    # Check whether the update did not happen.
    if not (res.row or {}).get("updated"):
        # If so, stop because the signal changed in the meantime.
        raise PreconditionFailed("INVALID_SIGNAL_TRANSITION", f"Signal {signal_id} changed meanwhile")
    # Update the other signals on the same point too.
    ids = await _update_siblings(row, signal_id, fields, ("open", None))
    # Return the updated signal and the ids of all signals changed.
    return Outcome({**signal_view({**row, **fields}), "acknowledged_at": at, "signal_ids": [signal_id, *ids]}, "q-ack")


# Define an async function that closes a signal.
async def close(signal_id: int, user: str, cause_code: str | None, action_text: str | None, verification: str | None, no_cause_found: bool) -> Outcome:
    # Explain the two ways a signal can be closed.
    """acknowledged / in_action -> closed (cause, action, verification) or closed_no_cause (investigated, none found; counted in the metrics)."""
    # Load the signal or stop if it does not exist.
    row = await _signal_or_404(signal_id)
    # Start a block to catch errors.
    try:
        # Check that a cause, action and verification are given, unless no cause was found.
        logic.can_close(cause_code, action_text, verification, no_cause_found)
    # If the check fails, handle the error.
    except ValueError as e:
        # Stop with an input error carrying the message.
        raise InvalidInput(str(e), code_missing=str(e)) from None
    # Work out the next status from the current one.
    nxt = logic.signal_transition(signal_status(row), "close_no_cause" if no_cause_found else "close")
    # Read the current time.
    at = _now()
    # Build the fields to store: status, cause, action, verification and who closed it.
    fields = {"STATUS": nxt, "CAUSE_CODE": cause_code, "ACTION_TEXT": action_text, "VERIFICATION": verification, "CLOSED_BY": user, "CLOSED_AT": _naive(at)}
    # Update the signal, but only if it is acknowledged or in action.
    res = await repo.update_signal(signal_id, fields, ("acknowledged", "in_action"))
    # Check whether the update did not happen.
    if not (res.row or {}).get("updated"):
        # If so, stop because the signal changed in the meantime.
        raise PreconditionFailed("INVALID_SIGNAL_TRANSITION", f"Signal {signal_id} changed meanwhile")
    # Update the other signals on the same point too.
    ids = await _update_siblings(row, signal_id, fields, ("acknowledged", "in_action"))
    # Return the closed signal and the ids of all signals changed.
    return Outcome({**signal_view({**row, **fields}), "closed_at": at, "signal_ids": [signal_id, *ids]}, "q-close")


# Define an async function that works out how fast signals are handled on a line.
async def reaction_metrics(line_id: str) -> Outcome:
    # Collect the chart ids of the machine.
    charts = [int(c["CHART_ID"]) for c in _records((await repo.fetch_charts_of_machine(line_id)).frame)]
    # Check whether there are no charts.
    if not charts:
        # If so, stop with a "not found" error.
        raise NotFound(f"No chart on line {line_id!r}")
    # Fetch the signals of those charts.
    rows = _records((await repo.fetch_signals_of_charts(charts)).frame)
    # Build a simple record per signal with its severity, status and detection and acknowledgement times.
    sig = [{"severity": r.get("SEVERITY"), "status": signal_status(r), "detected_at": _py(r.get("DETECTED_AT")), "acknowledged_at": _py(r.get("ACKNOWLEDGED_AT")),
            # Add the close time and the cause code.
            "closed_at": _py(r.get("CLOSED_AT")), "cause_code": none_if_na(r.get("CAUSE_CODE"))} for r in rows]
    # Read the current time without a time-zone label.
    now = _now().replace(tzinfo=None)
    # Return the line id and the metrics.
    return Outcome({"line_id": line_id, **logic.reaction_metrics(sig, now)}, "q-metrics")


# Define a helper that turns a value into a plain datetime or None.
def _py(v):
    # Replace a missing value with None.
    v = none_if_na(v)
    # Return None, or the value as a plain datetime.
    return None if v is None else _naive(v)


# Define an async function that returns the reaction plan of a chart.
async def get_reaction_plan(chart_id: int) -> Outcome:
    # Check that the chart exists.
    await _chart_or_404(chart_id)
    # Fetch the plan rows.
    res = await repo.fetch_reaction_plan(chart_id)
    # Start an empty list of steps for each severity.
    plan: dict[str, list[str]] = {s: [] for s in SEVERITIES}
    # Loop over the rows sorted by severity and step number.
    for r in sorted(_records(res.frame), key=lambda r: (r["SEVERITY"], int(r["STEP_NO"]))):
        # Add the step text under its severity.
        plan.setdefault(r["SEVERITY"], []).append(r["STEP_TEXT"])
    # Return the chart id and the plan.
    return Outcome({"chart_id": chart_id, "steps": plan}, res.query_id)


# Define an async function that saves the reaction plan of a chart.
async def put_reaction_plan(chart_id: int, steps: dict[str, list[str]]) -> Outcome:
    # Check that the chart exists.
    await _chart_or_404(chart_id)
    # Find any severities that are not allowed.
    bad = [k for k in steps if k not in SEVERITIES]
    # Check whether there are any.
    if bad:
        # If so, stop with an error.
        raise InvalidInput(f"severity must be one of {list(SEVERITIES)}; got {bad}")
    # Build the rows with severity, step number and trimmed text, skipping empty texts.
    rows = [(sev, i + 1, t.strip()) for sev, texts in steps.items() for i, t in enumerate(texts) if t and t.strip()]
    # Replace the stored plan with these rows.
    res = await repo.replace_reaction_plan(chart_id, rows)
    # Return the chart id and the saved plan.
    return Outcome({"chart_id": chart_id, "steps": {s: [t for sv, _, t in rows if sv == s] for s in SEVERITIES}}, res.query_id)


# Define an async function that activates a chart.
async def activate_chart(chart_id: int) -> Outcome:
    # Explain that a reaction plan with at least one step is required.
    """409 REACTION_PLAN_REQUIRED unless the chart has a reaction plan with at least one step."""
    # Check that the chart exists.
    await _chart_or_404(chart_id)
    # Fetch its reaction plan.
    plan = await repo.fetch_reaction_plan(chart_id)
    # Check whether the plan is empty.
    if len(plan.frame) == 0:
        # If so, stop with a "reaction plan required" error.
        raise PreconditionFailed("REACTION_PLAN_REQUIRED", "A chart needs a reaction plan (PUT /charts/{id}/reaction-plan) before it is activated")
    # Mark the chart active.
    res = await repo.set_chart_active(chart_id, True)
    # Return the chart id, the active flag and the number of plan steps.
    return Outcome({"chart_id": chart_id, "is_active": True, "plan_steps": len(plan.frame)}, res.query_id)


# ------------------------------------------------------------------ rational subgrouping (item 2)

# List the event types that count as a recorded change.
CHANGE_RECORD_TYPES = ("PROCESS_CHANGE", "CORRECTIVE_ACTION")      # a recorded corrective action is the evidence of a verified improvement (e.g. 15 points within 1 sigma after it)


# Define a function that gives the shift name from a time.
def shift_of(ts: pd.Timestamp) -> str:
    # Explain how shift start hours come from the settings.
    """Shift label from the hour of day: APP_CONFIG.SHIFT_START_HOURS (default 6, 14, 22 = three eight-hour shifts)."""
    # Import the json and os modules.
    import json, os
    # Read the APP_CONFIG setting from the environment.
    raw = os.environ.get("APP_CONFIG")
    # Read the shift start hours, with 6, 14 and 22 as the default.
    starts = sorted((json.loads(raw) if raw else {}).get("SHIFT_START_HOURS", [6, 14, 22]))
    # Turn the time into hours with decimals.
    h = ts.hour + ts.minute / 60
    # Start with the last shift, which runs past midnight.
    cur = starts[-1]
    # Loop over the shift start hours.
    for s in starts:
        # Check whether the time is at or after this start.
        if h >= s:
            # If so, this is the current shift start.
            cur = s
    # Return the shift name, such as S06.
    return f"S{cur:02d}"


# Define an async function that checks whether subgroups mix machines, products or shifts.
async def subgroup_audit(chart_id: int) -> Outcome:
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Read the baseline start and end of the chart.
    b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
    # Use the baseline as the time range, or all time if there is none.
    t0, t1 = (b_from.to_pydatetime(), b_to.to_pydatetime()) if b_from is not None and b_to is not None else (_WIDE_FROM, _WIDE_TO)
    # Load the readings in that range.
    m = await load_measurements(chart, t0, t1)
    # Take the table of readings.
    f = m.frame
    # Start an empty dictionary of subgroups.
    groups: dict[str, dict] = {}
    # Loop over each subgroup.
    for key, g in f.groupby("SUBGROUP_KEY", sort=False):
        # Store the machines and products found in the subgroup.
        groups[str(key)] = {"keys": {"machine": [None if pd.isna(v) else v for v in g["MACHINE_ID"]], "product": [None if pd.isna(v) else v for v in g["PRODUCT_ID"]],
                                     # Store the shifts of its readings and an empty operator.
                                     "shift": [shift_of(pd.Timestamp(t)) for t in g["MEASURED_AT"]], "operator": None},
                            # Store the times of its readings as numbers.
                            "times": [pd.Timestamp(t).timestamp() for t in g["MEASURED_AT"]]}
    # Read the sampling seconds of the chart.
    secs = none_if_na(chart.get("SUBGROUP_SECONDS"))
    # Work out the maximum allowed time span of a subgroup.
    span = 2.0 * float(secs) if secs else appconfig.get_subgroup_max_span_s()
    # Run the rational subgrouping check.
    out = logic.rational_subgrouping(groups, span)
    # Add the list of subgroups that are left out of the range calculation.
    out["subgroups_excluded_from_rbar"] = [x["subgroup_id"] for x in out["mixed"]]
    # Add the maximum span used.
    out["max_span_s"] = span
    # Return the result with the query name and counts.
    return Outcome(out, m.measurements_query_id, m.counts)


# ------------------------------------------------------------------ Phase I trial limits and history (items 4, 14, 16)

# Define a helper that turns a limit row into the dictionary the API returns.
def _limit_view(r: dict) -> dict:
    # Start the dictionary with the limit id, state, centre line, limits and sigma.
    return {"limit_id": int(r["LIMIT_ID"]), "state": logic.limit_state(r), "cl": r["CL"], "ucl": r["UCL"], "lcl": r["LCL"], "sigma": r["SIGMA"], "sigma_method": r["SIGMA_METHOD"],
            # Add the number of points, the source, and when the limit is valid.
            "n_points": r["N_POINTS"], "limit_source": r["LIMIT_SOURCE"], "valid_from": none_if_na(r["VALID_FROM"]), "valid_to": none_if_na(r["VALID_TO"]),
            # Add who locked it and when, and the baseline start.
            "locked_by": none_if_na(r.get("LOCKED_BY")), "locked_at": none_if_na(r.get("LOCKED_AT")), "baseline_from": none_if_na(r.get("BASELINE_FROM")),
            # Add the baseline end.
            "baseline_to": none_if_na(r.get("BASELINE_TO"))}


# Define an async function that lists all limit versions of a chart.
async def limits_history(chart_id: int) -> Outcome:
    # Check that the chart exists.
    await _chart_or_404(chart_id)
    # Fetch all limit rows over all time.
    res = await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)
    # Return one view per limit row.
    return Outcome([_limit_view(r) for r in _records(res.frame)], res.query_id)


# Define an async function that checks whether the measurement resolution is fine enough.
async def resolution_check(chart_id: int) -> Outcome:
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Read the baseline start and end.
    b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
    # Use the baseline as the time range, or all time if there is none.
    t0, t1 = (b_from.to_pydatetime(), b_to.to_pydatetime()) if b_from is not None and b_to is not None else (_WIDE_FROM, _WIDE_TO)
    # Load the readings in that range.
    m = await load_measurements(chart, t0, t1)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Take the reading values as decimal numbers.
    vals = m.frame["VALUE"].to_numpy(dtype="float64")
    # Check whether all readings are only 0 or 1.
    if len(vals) and set(np.unique(vals)) <= {0.0, 1.0}:
        # If so, stop and ask for an attribute chart.
        raise InvalidInput("The readings are 0/1: use an attribute chart")
    # Check whether the points carry subgroup ranges.
    if pts.r is not None and len(pts.r) and np.isfinite(pts.r).any():
        # If so, take the finite ranges.
        ranges = pts.r[np.isfinite(pts.r)]
        # Work out sigma from the average range.
        sigma = float(np.nanmean(ranges) / np.mean([_d2(int(k)) for k in pts.n[np.isfinite(pts.r)]]))
        # Work out the upper range limit.
        rucl = float(np.mean([constants.D4(int(k)) for k in pts.n[np.isfinite(pts.r)]]) * np.mean(ranges))
    # Otherwise, there are no subgroup ranges.
    else:
        # Use the moving ranges between neighbouring values.
        ranges = np.abs(np.diff(pts.values))
        # Work out sigma from the average moving range.
        sigma = float(np.mean(ranges) / constants.d2(2)) if len(ranges) else 0.0
        # Work out the upper range limit, or none if there are no ranges.
        rucl = 3.267 * float(np.mean(ranges)) if len(ranges) else None
    # Fetch the parameter, to read its declared resolution.
    param = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    # Run the measurement resolution check.
    res = logic.measurement_resolution(ranges, vals, sigma, none_if_na(param.get("RESOLUTION")), rucl)
    # Turn the declared resolution into a plain number.
    res["resolution_declared"] = None if res["resolution_declared"] is None else float(res["resolution_declared"])
    # Check whether there are fewer than 5 ranges.
    if len(ranges) < 5:
        # If so, add a "too few subgroups" warning.
        res["warnings"] = ["TOO_FEW_SUBGROUPS"]
    # Return the result with the query name and counts.
    return Outcome(res, m.measurements_query_id, m.counts)


# Define a helper that gives the d2 constant for a subgroup size.
def _d2(n: int) -> float:
    # Import the constants module.
    from app.spc import constants
    # Return d2, using at least a size of 2.
    return constants.d2(max(2, n))


# ------------------------------------------------------------------ manual (standards-given) limits and revisions (items 5, 23)

# Define an async function that stores limits given from a standard (not calculated).
async def manual_limits(chart_id: int, user: str, mu0: float, sigma0: float, justification: str, k: float = 3.0) -> Outcome:
    # Explain the formula and the two errors.
    """Standards-given limits: CL = mu0, +/- k sigma0 (/ sqrt(n) on a subgroup chart). 409 when the chart already has open limits; 400 LIMITS_EQUAL_SPEC when they coincide
    with the specification."""
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Check whether the justification is shorter than 10 characters.
    if not (justification and len(justification.strip()) >= 10):
        # If so, stop with an error.
        raise InvalidInput("a justification (at least 10 characters) is required")
    # Check whether sigma0 is not above zero.
    if not sigma0 > 0:
        # If so, stop with an error.
        raise InvalidInput("sigma0 must be above 0")
    # Fetch the existing limits.
    existing = await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)
    # Check whether any limit is still open-ended.
    if existing.frame["VALID_TO"].isna().any():
        # If so, stop because the chart already has frozen limits.
        raise PreconditionFailed("LIMITS_ALREADY_FROZEN", "This chart already has an open-ended frozen limit row; revise it instead")
    # Read the subgroup size, if this is a subgroup chart.
    n = none_if_na(chart.get("SUBGROUP_SIZE")) if ctype.subgroup_chart else None
    # Work out the half-width: k times sigma, divided by the square root of the subgroup size.
    half = k * sigma0 / (float(np.sqrt(n)) if n else 1.0)
    # Work out the lower and upper limits around mu0.
    lcl, ucl = mu0 - half, mu0 + half
    # Fetch the parameter, to read its specification limits.
    param = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    # Start a block to catch errors.
    try:
        # Check that the limits do not equal the specification limits.
        logic.check_manual_limits(lcl, ucl, none_if_na(param.get("LSL")), none_if_na(param.get("USL")))
    # If the check fails, handle the error.
    except ValueError as e:
        # Import the base error type.
        from app.errors import AppError
        # Check whether the error is that the limits equal the specification.
        if str(e) == "LIMITS_EQUAL_SPEC":
            # Define a special error class for this case.
            class LimitsEqualSpec(InvalidInput):
                # Give it the code LIMITS_EQUAL_SPEC.
                code = "LIMITS_EQUAL_SPEC"
            # Raise it with a message that control limits describe the process.
            raise LimitsEqualSpec("The limits coincide with the specification limits: control limits describe the process, not the customer's requirement") from None
        # For any other check error, stop with an input error.
        raise InvalidInput(str(e)) from None
    # Read the baseline end time.
    b_to = ch._ts(chart.get("BASELINE_TO"))
    # Use it as the start of validity, or the current time if there is none.
    valid_from = b_to.to_pydatetime() if b_to is not None else _naive(_now())
    # Import the chart types module under a short name.
    from app.spc import charts as chart_types
    # Build the limit result from mu0, the limits and sigma0.
    lim = chart_types.LimitResult(mu0, ucl, lcl, sigma0, "standard_given", 0)
    # Build a baseline object that carries this limit result.
    bl = ch.Baseline(chart, ctype, lim, type("M", (), {"counts": None, "measurements_query_id": "q-manual"})(), None, b_to or pd.Timestamp(valid_from), b_to or pd.Timestamp(valid_from))
    # Store the limits in the database.
    out = await ch.store_limits(chart_id, bl, user, limit_source="standard_given", valid_from=valid_from)
    # Return the stored limits with the justification, mu0 and sigma0.
    return Outcome({**out.data, "justification": justification.strip(), "mu0": mu0, "sigma0": sigma0}, out.query_id)


# Define an async function that revises (replaces) the frozen limits.
async def revise_limits(chart_id: int, user: str, role: str, change_event_id: int | None, justification: str | None, baseline_from, baseline_to,
                        # Finish the list of inputs with the override flag and the return type.
                        override: bool = False) -> tuple[Outcome, int]:
    # Explain the rules for a revision and the two status codes.
    """A new limit version needs a process-change record, a justification, a baseline entirely after the change with 20 subgroups; critical charts wait for a
    different approver. Returns (outcome, http status 201 | 202)."""
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Start with no change event.
    event = None
    # Check whether a change record id was given.
    if change_event_id is not None:
        # If so, fetch the event.
        ev = (await repo.fetch_event(change_event_id)).row
        # Check whether the event is missing or is the wrong type.
        if ev is None or str(ev.get("EVENT_TYPE", "")).upper() not in CHANGE_RECORD_TYPES:
            # If so, stop with a "change record required" error.
            raise PreconditionFailed("CHANGE_RECORD_REQUIRED", f"event {change_event_id} is not a PROCESS_CHANGE or CORRECTIVE_ACTION record")
        # Keep the start time of the event.
        event = {"started_at": none_if_na(ev["STARTED_AT"])}
    # Turn the baseline start and end into timestamps.
    bf, bt = pd.Timestamp(baseline_from), pd.Timestamp(baseline_to)
    # Check whether the start has a time zone.
    if bf.tzinfo is not None:
        # If so, convert both to UTC and drop the labels.
        bf, bt = bf.tz_convert("UTC").tz_localize(None), bt.tz_convert("UTC").tz_localize(None)
    # Find the limit rows that are still open.
    open_rows = [r for r in await _frozen_rows(chart_id) if none_if_na(r["VALID_TO"]) is None]
    # Start with no subgroup count.
    n_sub = None
    # Start with no baseline result.
    bl = None
    # Start with no verdict.
    verdict = None
    # the cheap checks first (change record, justification, baseline after the change), then the data
    # Start a block to catch errors.
    try:
        # Run the cheap checks first, using a huge subgroup count as a stand-in.
        logic.recalculate_limits_only_after_a_real_change(event, justification, bf, bt, 10 ** 6, bool(chart.get("IS_CRITICAL")), user, None, override)
    # If the data is not enough yet, handle the error.
    except InsufficientData:
        # Ignore it, because the data is checked next.
        pass
    # Calculate the limits from the new baseline.
    bl = await ch.compute_baseline_limits(chart_id, None, (bf.to_pydatetime(), bt.to_pydatetime()))
    # Read how many subgroups it used.
    n_sub = int(bl.lim.n_points)
    # Run the checks again with the real subgroup count.
    verdict = logic.recalculate_limits_only_after_a_real_change(event, justification, bf, bt, n_sub, bool(chart.get("IS_CRITICAL")), user, None, override)
    # Valid from the change time if there is one, otherwise the baseline start.
    valid_from = pd.Timestamp(event["started_at"]) if event else bf
    # The status is "pending_approval" if the verdict says so, otherwise "approved".
    status = "pending_approval" if verdict["status"] == "pending_approval" else "approved"
    # Store the revision request.
    rev = await repo.insert_revision(chart_id=chart_id, requested_by=user, requested_at=_now(), status=status, change_event_id=change_event_id,
                                     # Add the justification and the baseline dates.
                                     justification=justification.strip(), baseline_from=bf.to_pydatetime(), baseline_to=bt.to_pydatetime())
    # Read the new revision id.
    rid = int(rev.row["revision_id"])
    # Start with the flag "only widened" set to false.
    widened = False                      # a revision that only widens the limits after signals is highlighted for review
    # Check whether there are open limit rows.
    if open_rows:
        # If so, work out the width of the old limits.
        old_w = float(open_rows[0]["UCL"]) - float(open_rows[0]["LCL"])
        # Fetch the signals of the chart.
        sigs = _records((await repo.fetch_signals_of_charts([chart_id])).frame)
        # Mark it as widened if there are signals and the new limits are wider.
        widened = bool(sigs) and (bl.lim.ucl - bl.lim.lcl) > old_w + 1e-12
    # Build the result with the revision id, status, exception and number of points.
    data: dict[str, Any] = {"revision_id": rid, "status": status, "chart_id": chart_id, "exception": verdict["exception"], "n_points": n_sub,
                            # Add the start time and the widened flag.
                            "valid_from": valid_from.to_pydatetime(), "widened_after_signals": widened}
    # Check whether approval is still pending.
    if status == "pending_approval":
        # If so, return the result with HTTP status 202.
        return Outcome(data, rev.query_id), 202
    # Otherwise, apply the revision: close the old limits and store the new ones.
    new = await _apply_revision(chart_id, bl, open_rows, user, valid_from.to_pydatetime())
    # Record who approved it and the new limit id.
    await repo.update_revision(rid, {"APPROVED_BY": user, "APPROVED_AT": _naive(_now()), "LIMIT_ID": new["limit_id"]})
    # Return the new limit ids and how much data there is, with HTTP status 201.
    return Outcome({**data, "limit_id": new["limit_id"], "old_limit_id": new.get("old_limit_id"), "limit_status": logic.how_much_data_for_limits(n_sub, len(bl.m.frame))["limit_status"]},
                   # Add the query name of the revision.
                   rev.query_id), 201


# Define an async helper that closes the old limits and stores the new ones.
async def _apply_revision(chart_id: int, bl: ch.Baseline, open_rows: list[dict], user: str, valid_from: datetime) -> dict:
    # Start with no old limit id.
    old_id = None
    # Loop over the open limit rows.
    for r in open_rows:
        # Close the old row at the change time, without editing it otherwise.
        await repo.close_limit(r["LIMIT_ID"], valid_from)      # the old row is closed with VALID_TO = the change time, never edited otherwise
        # Remember the old limit id.
        old_id = int(r["LIMIT_ID"])
    # Store the new limits.
    out = await ch.store_limits(chart_id, bl, user, valid_from=valid_from)
    # Return the new and old limit ids.
    return {"limit_id": int(out.data["LIMIT_ID"]), "old_limit_id": old_id}


# Define an async function that approves a pending revision.
async def approve_revision(chart_id: int, revision_id: int, user: str) -> Outcome:
    # Fetch the revision.
    rev = (await repo.fetch_revision(revision_id)).row
    # Check whether it is missing or belongs to another chart.
    if rev is None or int(rev["CHART_ID"]) != chart_id:
        # If so, stop with a "not found" error.
        raise NotFound(f"No revision {revision_id} on chart {chart_id}")
    # Check whether it is not pending approval.
    if rev["STATUS"] != "pending_approval":
        # If so, stop with an error that says its status.
        raise PreconditionFailed("REVISION_NOT_PENDING", f"Revision {revision_id} is {rev['STATUS']}")
    # Check whether the approver is the person who requested it.
    if rev["REQUESTED_BY"] == user:
        # If so, import the error type.
        from app.errors import ApproverMustDiffer
        # Stop, because the approver must be a different person.
        raise ApproverMustDiffer("The approver must be a different person than the requester")
    # Fetch the change event, if there is one.
    ev = (await repo.fetch_event(rev["CHANGE_EVENT_ID"])).row if rev.get("CHANGE_EVENT_ID") is not None else None
    # Valid from the event start, otherwise the baseline start.
    valid_from = pd.Timestamp(ev["STARTED_AT"]) if ev else pd.Timestamp(rev["BASELINE_FROM"])
    # Calculate the limits from the revision's baseline.
    bl = await ch.compute_baseline_limits(chart_id, None, (rev["BASELINE_FROM"], rev["BASELINE_TO"]))
    # Find the limit rows that are still open.
    open_rows = [r for r in await _frozen_rows(chart_id) if none_if_na(r["VALID_TO"]) is None]
    # Apply the revision.
    new = await _apply_revision(chart_id, bl, open_rows, user, valid_from.to_pydatetime())
    # Mark the revision approved, with who, when and the new limit id.
    await repo.update_revision(revision_id, {"STATUS": "approved", "APPROVED_BY": user, "APPROVED_AT": _naive(_now()), "LIMIT_ID": new["limit_id"]})
    # Return the revision id, the status and the new limit ids.
    return Outcome({"revision_id": revision_id, "status": "approved", **new}, "q-approve")


# ------------------------------------------------------------------ stream check, sample size, adjustment audit (items 11, 18, 21)

# Define an async helper that loads the baseline readings of a chart.
async def _baseline_frame(chart):
    # Read the baseline start and end.
    b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
    # Use the baseline as the time range, or all time if there is none.
    t0, t1 = (b_from.to_pydatetime(), b_to.to_pydatetime()) if b_from is not None and b_to is not None else (_WIDE_FROM, _WIDE_TO)
    # Load and return the readings.
    return await load_measurements(chart, t0, t1)


# Define an async function that checks whether the data mixes several streams.
async def stream_check(chart_id: int) -> Outcome:
    # Import the rules module under the name R.
    from app.spc import rules as R
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Load the baseline readings.
    m = await _baseline_frame(chart)
    # Take the table of readings.
    f = m.frame
    # Start empty lists and a counter for the checked keys.
    keys, recs, checked = [], [], 0
    # Loop over the machine and product columns.
    for name, col in (("machine", "MACHINE_ID"), ("product", "PRODUCT_ID")):
        # Check whether the column is missing or has no values.
        if col not in f or f[col].isna().all():
            # If so, skip it.
            continue
        # Group the values by this column, keeping groups of at least 2.
        groups = {str(k): g["VALUE"].to_numpy(dtype="float64") for k, g in f.groupby(col) if len(g) >= 2}
        # Check whether there are fewer than 2 groups.
        if len(groups) < 2:
            # If so, skip it.
            continue
        # Count this key as checked.
        checked += 1
        # Run the stratification and mixed-streams test.
        r = logic.stratification_and_mixed_streams(groups)
        # Add the key's result to the list.
        keys.append({"key": name, "n_levels": r["n_levels"], "f": r["f"], "p_value": r["p_value"], "between_share": r["between_share"], "verdict": r["verdict"]})
        # Check whether the test gave a recommendation.
        if r["recommendation"]:
            # If so, add it to the list.
            recs.append(f"{name}: {r['recommendation']}")
    # Take all values as decimal numbers.
    x = f["VALUE"].to_numpy(dtype="float64")
    # Start the stratification and mixture counts at zero.
    strat = mix = 0
    # Check whether there are at least 15 values with some spread.
    if len(x) >= 15 and np.ptp(x) > 0:
        # If so, build the rule context from the values.
        ctx = R.build_context(x, float(x.mean()), float(x.std(ddof=1)))
        # Count the stratification and mixture rule signals.
        strat, mix = len(R.RULES["R8_STRATIFICATION_15"](ctx, None)), len(R.RULES["R9_MIXTURE_8"](ctx, None))
    # Check whether no key could be checked.
    if checked == 0:
        # If so, the verdict is that the stream cannot be checked.
        verdict, rec = "cannot_check", "no stream key (machine, product) has two or more levels with data: the stream cannot be checked"
    # Otherwise, check whether any key is mixed.
    elif any(k["verdict"] == "mixed" for k in keys):
        # If so, the verdict is "mixed", with the recommendations joined.
        verdict, rec = "mixed", "; ".join(recs)
    # Otherwise.
    else:
        # The verdict is "single_stream".
        verdict, rec = "single_stream", "; ".join(recs) or None
    # Return the keys without their verdicts, the rule signal counts and the verdict.
    return Outcome({"keys": [{k: v for k, v in e.items() if k != "verdict"} for e in keys], "rule_signals": {"stratification": strat, "mixture": mix}, "verdict": verdict,
                    # Add the recommendation, the query name and counts.
                    "recommendation": rec}, m.measurements_query_id, m.counts)


# Define an async function that checks the sample sizes of an attribute chart.
async def sample_size_check(chart_id: int) -> Outcome:
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Check whether it is not a p, np, c or u chart.
    if not (ctype.p_chart or ctype.np_chart or ctype.c_chart or ctype.u_chart):
        # If so, stop with an error.
        raise InvalidInput("the sample-size check applies to p, np, c and u charts")
    # Read the baseline start and end.
    b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
    # Use the baseline as the time range, or all time if there is none.
    t0, t1 = (b_from.to_pydatetime(), b_to.to_pydatetime()) if b_from is not None and b_to is not None else (_WIDE_FROM, _WIDE_TO)
    # Pick "p" for defective counts and "c" for defect counts.
    kind = "p" if (ctype.p_chart or ctype.np_chart) else "c"
    # Load the inspection records.
    f, qid = await ch._inspections(chart, t0, t1, kind)
    # Check whether there are no records.
    if len(f) == 0:
        # If so, stop because there is no data.
        raise InsufficientData(0, 1)
    # Take the sample sizes as decimal numbers.
    n = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Check whether this is a p-type chart.
    if kind == "p":
        # If so, work out the overall defective rate.
        rate = float(f["DEFECTIVES"].sum() / n.sum())
        # Use the binomial model.
        model = "binomial"
    # Otherwise.
    else:
        # Work out the overall defect rate.
        rate = float(f["DEFECTS"].sum() / n.sum())
        # Use the Poisson model.
        model = "poisson"
    # Run the sample size check.
    r = logic.attribute_chart_sample_size(model, rate, n)
    # Start with the Laney chart not suggested.
    laney, verdict = False, None
    # Check whether this is a p-type chart with a rate between 0 and 1 and at least 2 samples.
    if kind == "p" and 0 < rate < 1 and len(n) >= 2:                  # a separate check from the sizing: more variation between samples than the binomial allows -> Laney P'
        # If so, import the dispersion test.
        from app.spc.charts_attribute import dispersion_test
        # Run it on the defective counts.
        disp = dispersion_test(f["DEFECTIVES"].to_numpy(dtype=float), n, rate)
        # Take its verdict, or none.
        verdict = None if disp is None else disp.verdict
        # Suggest the Laney chart if the data is over-dispersed.
        laney = verdict == "overdispersed"
    # Return the Laney flag, the verdict and the sample size numbers.
    return Outcome({"laney_suggested": laney, "dispersion_verdict": verdict, **{k: r[k] for k in ("model", "rate", "n_min", "expected_count_min", "share_zero_samples", "status", "recommended_n_for_lcl", "recommended_chart")}
                   # Add the extra sample sizes and the query name.
                   | {"n_for_half_chance": r.get("n_for_half_chance"), "n_for_expected_5": r.get("n_for_expected_5")}}, qid)


# Define an async function that audits the adjustments made on a machine.
async def adjustment_audit(chart_id: int, t_from: datetime, t_to: datetime, lookback_points: int | None = None) -> Outcome:
    # Use the given look-back, or the setting's default.
    lookback_points = lookback_points or appconfig.get_adjustment_lookback_points()
    # Check whether the start is not before the end.
    if not t_from < t_to:
        # If so, stop with an error.
        raise InvalidInput("'from' must be before 'to'")
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Fetch the parameter.
    param = (await repo.fetch_parameter(chart["PARAM_ID"])).row
    # Fetch the events of the machine in that period.
    ev = _records((await repo.fetch_events(param["MACHINE_ID"], t_from, t_to)).frame)
    # Keep the events of type ADJUSTMENT that fall in the period.
    adj = [e for e in ev if str(e["EVENT_TYPE"]).upper() == "ADJUSTMENT" and t_from <= _naive(e["STARTED_AT"]) < t_to]
    # Load the readings in the period.
    m = await load_measurements(chart, t_from, t_to)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Start a block to catch errors.
    try:
        # Re-evaluate the signals of the period.
        await ch.get_signals(chart_id, t_from, t_to, None)
    # If that is not possible, handle the error.
    except (InvalidInput, PreconditionFailed):
        # Ignore it and carry on.
        pass
    # Fetch the stored signals.
    rows = _records((await repo.fetch_signals_of_charts([chart_id])).frame)
    # Map each point id to its time.
    t_by_id = {int(i): pd.Timestamp(t) for i, t in zip(pts.point_ids, pts.times)}
    # Collect the times of the points that have a signal.
    sig_t = [t_by_id[int(r["POINT_ID"])] for r in rows if int(r["POINT_ID"]) in t_by_id]
    # Run the over-adjustment check.
    res = logic.over_adjustment([_naive(e["STARTED_AT"]) for e in adj], sig_t, list(pts.times), pts.values, lookback_points)
    # Add a warning if no events were recorded at all.
    res["warnings"] = [] if ev else ["ADJUSTMENTS_NOT_RECORDED"]
    # Start with no reason code.
    res["reason_code"] = None
    # Check whether there are no events.
    if not ev:                                        # no event was logged at all: 'no tampering' cannot be claimed, the audit says the adjustments are not recorded
        # If so, remove the verdict.
        res["verdict"] = None
        # Set the reason code to "adjustments not recorded".
        res["reason_code"] = "ADJUSTMENTS_NOT_RECORDED"
    # Add the note that the verdict is advice only.
    res["advisory"] = "the verdict is advisory: nothing is changed or written because of it"
    # Count the engineered adjustments that were left out.
    res["engineered_adjustments_excluded"] = len([e for e in ev if str(e["EVENT_TYPE"]).upper() == "ENGINEERED_ADJUSTMENT"])
    # Return the result with the query name and counts.
    return Outcome(res, m.measurements_query_id, m.counts)


# ------------------------------------------------------------------ measurement system first (item 17)

# Define an async function that gives the status of the measurement system for a parameter.
async def msa_status(param_id: int, basis: str = "tv") -> Outcome:
    # Import the measurement system service.
    from app.services import msa as msa_svc
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, import the error type.
        from app.errors import ParameterNotFound
        # Stop with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Check whether the basis is not "tv" or "tolerance".
    if basis not in ("tv", "tolerance"):
        # If so, stop with an error.
        raise InvalidInput("basis must be 'tv' or 'tolerance'")
    # Fetch the parameter row.
    prow = (await repo.fetch_parameter(param_id)).row
    # Fetch the measurement system studies of the parameter.
    studies = _records((await repo.fetch_msa_studies_of_param(param_id)).frame)
    # Collect the ids of attribute agreement studies.
    attr_studies = [int(s["STUDY_ID"]) for s in studies if any(w in str(s.get("STUDY_TYPE", "")).upper() for w in ("ATTRIBUTE", "AGREEMENT"))]
    # Check whether there are such studies or the parameter is an attribute type.
    if attr_studies or bool(none_if_na(prow.get("IS_ATTRIBUTE"))):
        # attribute characteristics have no %GRR: the status comes from an attribute-agreement study (no acceptance thresholds were supplied, so none is judged here)
        # Return an "unknown" status, because attribute data has no %GRR.
        return Outcome({"status": "unknown", "basis": basis, "pct_grr_tv": None, "pct_grr_tol": None, "ndc": None, "study_id": attr_studies[0] if attr_studies else None, "study_date": None,
                        # Add empty values, the study kind and the study ids.
                        "expired": False, "studies": [], "study_kind": "attribute_agreement", "attribute_study_ids": attr_studies, "part_range": None, "process_range": None,
                        # Add a warning that depends on whether an attribute study exists, and the query name.
                        "warnings": ["USE_ATTRIBUTE_AGREEMENT_STUDY"] if not attr_studies else ["ATTRIBUTE_AGREEMENT_RESULT_IN_STUDY_ROUTE"]}, "q-msa-status")
    # Read the current time without a time-zone label.
    today = _now().replace(tzinfo=None)
    # Read how many months a study stays valid.
    months = int(appconfig.get_number("MSA_VALIDITY_MONTHS", 12))
    # Work out the observed process range.
    process_range = await _process_range(param_id, prow, today)
    # Start an empty list of studies.
    listed = []
    # Loop over the studies.
    for s in studies:
        # Check whether the study is not a gauge R&R study.
        if "GRR" not in str(s.get("STUDY_TYPE", "")).upper():
            # If so, skip it.
            continue
        # Start a block to catch errors.
        try:
            # Calculate the gauge R&R of the study with the ANOVA method.
            g = (await msa_svc.grr(int(s["STUDY_ID"]), "anova", 0.25, None)).data
        # If it cannot be judged, handle the error.
        except Exception:           # noqa: BLE001  an unbalanced or empty study cannot be judged
            # Skip the study.
            continue
        # Read the date of the study.
        d = none_if_na(s.get("STUDY_DATE"))
        # Work out the status from %GRR, the number of categories and the age of the study.
        r = logic.measurement_system_first(g.get("pct_grr_tv"), g.get("pct_grr_tol"), g.get("ndc"), None if d is None else pd.Timestamp(d), pd.Timestamp(today), months, basis)
        # Work out the range of the parts used.
        part_range = await _study_part_range(int(s["STUDY_ID"]))
        # Add a warning if the parts do not cover the process range.
        warns = ["PARTS_DO_NOT_SPAN_PROCESS_RANGE"] if part_range is not None and process_range is not None and part_range < process_range else []
        # Add the study to the list, with its id, date and part range.
        listed.append({**r, "study_id": int(s["STUDY_ID"]), "study_date": None if d is None else pd.Timestamp(d).date().isoformat(), "part_range": part_range,
                       # Add the process range and the warnings.
                       "process_range": process_range, "warnings": warns})
    # Check whether no study could be judged.
    if not listed:
        # If so, return an "unknown" status with no study.
        return Outcome({**logic.measurement_system_first(None, None, None, basis=basis), "study_id": None, "study_date": None, "studies": [], "study_kind": "gauge_rr", "part_range": None,
                        # Add the process range and no warnings, and the query name.
                        "process_range": process_range, "warnings": []}, "q-msa-status")
    # Define the order of the statuses from worst to best.
    order = {"unacceptable": 0, "expired": 1, "conditional": 2, "unknown": 3, "acceptable": 4}
    # Pick the worst study.
    worst = min(listed, key=lambda r: order[r["status"]])
    # Return the worst result with all studies.
    return Outcome({**worst, "studies": listed, "study_kind": "gauge_rr"}, "q-msa-status")


# Define an async helper that gives the range of the part means of a study.
async def _study_part_range(study_id: int) -> float | None:
    # Explain what the range means.
    """Range (max - min) of the part means of a study: the spread of the parts the study actually used."""
    # Fetch the readings of the study.
    rd = (await repo.fetch_msa_study(study_id)).readings
    # Check whether there are no readings.
    if rd is None or len(rd) == 0:
        # If so, return nothing.
        return None
    # Turn the values into numbers.
    v = pd.to_numeric(rd["VALUE"], errors="coerce")
    # Work out the mean of each part.
    means = v.groupby(rd["PART_NO"]).mean().dropna()
    # Return the largest minus the smallest mean, or none if there are fewer than two parts.
    return float(means.max() - means.min()) if len(means) >= 2 else None


# Define an async helper that gives the observed range of a parameter's readings.
async def _process_range(param_id: int, prow, today) -> float | None:
    # Explain the window and the fallback to the specification width.
    """Observed range of the parameter's readings over the last MSA_PROCESS_WINDOW_DAYS days (default 90, chosen); with fewer than 2 readings the specification width USL - LSL."""
    # Read the window length in days.
    days = int(appconfig.get_number("MSA_PROCESS_WINDOW_DAYS", 90))
    # Start a block to catch errors.
    try:
        # Fetch the readings of the window, up to 10,000.
        fr = (await repo.fetch_measurements(param_id, today - timedelta(days=days), today + timedelta(days=1), limit=10000)).frame
        # Take the numeric values, or an empty series if there are none.
        v = pd.to_numeric(fr["VALUE"], errors="coerce").dropna() if len(fr) else pd.Series(dtype="float64")
    # If the readings cannot be read, handle the error.
    except Exception:       # noqa: BLE001  no readings view access: fall back to the specification
        # Use an empty series.
        v = pd.Series(dtype="float64")
    # Check whether there are at least 2 values with some spread.
    if len(v) >= 2 and float(v.max() - v.min()) > 0:
        # If so, return the largest minus the smallest value.
        return float(v.max() - v.min())
    # Otherwise, read the specification limits.
    lsl, usl = none_if_na(prow.get("LSL")), none_if_na(prow.get("USL"))
    # Return the specification width if both limits exist, otherwise none.
    return float(usl) - float(lsl) if lsl is not None and usl is not None and usl > lsl else None


# ------------------------------------------------------------------ sampling frequency (item 13)

# Define an async function that works out how often to sample.
async def sampling_frequency(chart_id: int | None, design: dict | None, shift_sigma: float | None, interval_s: int | None, rate_per_h: float | None) -> Outcome:
    # Import the run-length module.
    from app.spc import run_length as rl
    # Import the helper that finds the observed sampling interval.
    from app.services.run_length import _observed_interval
    # Import the helper that lists the active rules.
    from app.services.rules import effective_codes
    # Start an empty list of warnings.
    warnings: list[str] = []
    # Set the starting defaults: subgroup size 1, rule WE1, and no limits.
    n, keys, source, lsl, usl, mu, sigma = 1, ["WE1"], "given", None, None, None, None
    # Check whether a chart id was given.
    if chart_id is not None:
        # If so, load the chart or stop if it does not exist.
        chart = (await _chart_or_404(chart_id)).row
        # Look up the chart type.
        ctype = _chart_type(chart["CHART_TYPE"])
        # Read the subgroup size.
        sn = none_if_na(chart.get("SUBGROUP_SIZE"))
        # Use it for a subgroup chart, otherwise use 1.
        n = int(sn) if sn and ctype.subgroup_chart else 1
        # Work out the active rules, unless the rule set is custom.
        plan = effective_codes(chart["RULE_SET"], None, chart["CHART_TYPE"]) if chart["RULE_SET"] != "CUSTOM" else []
        # Map them to run-length rule names, with WE1 as the default.
        keys = list(dict.fromkeys(rl.ENGINE_TO_ARL[c] for c, _ in plan if c in rl.ENGINE_TO_ARL)) or ["WE1"]
        # Check whether the given interval is zero or negative.
        if interval_s is not None and interval_s <= 0:
            # If so, import the error type.
            from app.errors import InvalidInterval
            # Stop with an error.
            raise InvalidInterval("the sampling interval must be above 0")
        # Check whether no interval was given.
        if interval_s is None:
            # If so, find the observed interval, whether it varies, and extra details.
            gap, varies, ex = await _observed_interval(chart)
            # Check whether no interval could be observed.
            if gap is None:
                # If so, import the error type.
                from app.errors import InvalidInterval
                # Stop and ask for the interval.
                raise InvalidInterval("the sampling interval is missing: give interval_s, the chart has no baseline to observe it from")
            # Use the observed gap, rounded, and note where it came from.
            interval_s, source = int(round(gap)), "observed"
            # Check whether the sampling is irregular.
            if varies:                                       # irregular or missed sampling: the 90th-percentile gap is the realistic wait, and it is flagged
                # If so, use the 90th percentile gap instead.
                interval_s, source = int(round(ex.get("p90") or gap)), "observed_p90"
                # Add an "irregular sampling" warning.
                warnings.append("IRREGULAR_SAMPLING")
            # Check whether the readings depend on each other.
            if ex.get("autocorrelated"):
                # If so, add a warning that sampling is too frequent.
                warnings.append("AUTOCORRELATED_SAMPLING_TOO_FREQUENT")
        # Fetch the limits of the chart.
        lim = (await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)).frame
        # Check whether there are any.
        if len(lim):
            # If so, take the latest sigma and centre line.
            sigma, mu = float(lim["SIGMA"].iloc[-1]), float(lim["CL"].iloc[-1])
        # Fetch the parameter.
        param = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
        # Read its specification limits.
        lsl, usl = none_if_na(param.get("LSL")), none_if_na(param.get("USL"))
    # Otherwise, check whether a design was given instead.
    elif design:
        # Read the subgroup size from the design.
        n = int(design.get("n", 1))
        # Read the rules from the design, with WE1 as the default.
        keys = design.get("rules") or ["WE1"]
    # Otherwise, nothing was given.
    else:
        # Stop with an error asking for a chart id or a design.
        raise InvalidInput("give chart_id or design")
    # Check whether the interval is missing, zero or negative.
    if not interval_s or interval_s <= 0:
        # If so, import the error type.
        from app.errors import InvalidInterval
        # Stop with an error.
        raise InvalidInterval("the sampling interval is missing, zero or negative")
    # Use the given shift size, or try 1, 1.5 and 2 sigma.
    shifts = [float(shift_sigma)] if shift_sigma is not None else [1.0, 1.5, 2.0]
    # Work out the false alarm run length of the rules, on a worker thread.
    arl0 = await executor.run_light(rl.combined_false_alarm_rate_of_several_rules, keys, 0.0)
    # Start an empty list of results.
    rows = []
    # Loop over each shift size.
    for d in shifts:
        # Work out the run length after the shift.
        a1 = (await executor.run_light(rl.combined_false_alarm_rate_of_several_rules, keys, d * float(np.sqrt(n))))["arl"]
        # Work out the fraction outside the specification after the shift, if the limits are known.
        p = None if None in (lsl, usl) and (lsl is None and usl is None) or sigma is None else logic.fraction_nonconforming_after_shift(lsl, usl, mu, sigma, d)
        # Work out the sampling frequency numbers for this shift.
        rows.append(logic.sampling_frequency(arl0["arl"], a1, float(interval_s), rate_per_h, p, [interval_s / 2, interval_s, interval_s * 2]) | {"shift_sigma": d})
    # Take the first row as the main result.
    main = rows[0]
    # Check whether no production rate was given.
    if rate_per_h is None:
        # If so, leave out the unit counts.
        main = {**main, "units_before_detection": None, "expected_nonconforming_units": None}
    # Build the result with the interval, run lengths and hours between false alarms.
    out = {"interval_s": float(interval_s), "interval_source": source, "arl0": main["arl0"], "arl1": main["arl1"], "hours_between_false_alarms": main["hours_between_false_alarms"],
           # Add the hours to detect.
           "hours_to_detect": main["hours_to_detect"], "hours_to_detect_without_correction": main["hours_to_detect_without_correction"],
           # Add the units before detection and the false alarms per day.
           "units_before_detection": main["units_before_detection"], "expected_nonconforming_units": main["expected_nonconforming_units"], "false_alarms_per_day": main["false_alarms_per_day"],
           # Add the table, the results by shift and the warnings.
           "table": main["table"], "by_shift": [{"shift_sigma": r["shift_sigma"], "arl1": r["arl1"], "hours_to_detect": r["hours_to_detect"]} for r in rows], "warnings": warnings,
           # Add the reason when the nonconforming share cannot be worked out.
           "nonconforming_reason": None if (lsl is not None or usl is not None) and sigma is not None else ("SPEC_LIMITS_MISSING" if (lsl is None and usl is None) else "SIGMA_MISSING")}
    # Return the result.
    return Outcome(out, "calc")


# ------------------------------------------------------------------ freeze guards (items 3, 4, 8, 14)

# Define a function that counts spread points beyond their limits.
def spread_signals_in(pts, ctype) -> int:
    # Describe what it counts.
    """Beyond-limit points of the spread panel (R, S, or the moving range of an individuals chart) of a set of plotted points, against their own limits."""
    # Import the constants module.
    from app.spc import constants
    # Check whether there are no points.
    if pts is None:
        # If so, return zero.
        return 0
    # Check whether the chart has a range or S spread panel.
    if ctype.spread_gate in ("range", "s") and pts.n is not None:
        # If so, take the kind of spread.
        kind = ctype.spread_gate
        # Take the ranges or standard deviations.
        spread = pts.r if kind == "range" else pts.s
        # Keep the finite values with a subgroup size of at least 2.
        ok = np.isfinite(spread) & (pts.n >= 2)
        # Check whether none are left.
        if ok.sum() == 0:
            # If so, return zero.
            return 0
        # Take the subgroup sizes of those points.
        n = pts.n[ok].astype(int)
        # Check whether it is a range chart.
        if kind == "range":
            # If so, work out the average sigma from the ranges.
            sw = float(np.mean([r / constants.d2(k) for r, k in zip(spread[ok], n)]))
            # Work out the upper limit for each point.
            hi = np.array([constants.D4(k) * constants.d2(k) * sw for k in n])
        # Otherwise, it is an S chart.
        else:
            # Work out the average sigma from the standard deviations.
            sw = float(np.mean([s / constants.c4(k) for s, k in zip(spread[ok], n)]))
            # Work out the upper limit for each point.
            hi = np.array([constants.B4(k) * constants.c4(k) * sw for k in n])
        # Return how many spread values are above their upper limit.
        return int((spread[ok] > hi).sum())
    # Check whether it is an individuals chart with at least 3 values.
    if ctype.code in ("I_MR", "I_OVERALL") and len(pts.values) >= 3:
        # If so, work out the moving ranges.
        mr = np.abs(np.diff(pts.values))
        # Return how many are above 3.267 times the average, or zero if the average is zero.
        return int((mr > 3.267 * mr.mean()).sum()) if mr.mean() > 0 else 0
    # Otherwise, return zero.
    return 0


# List the chart kinds that do not assume independent readings.
ASSUMES_INDEPENDENCE_EXCLUDED = ("residual", "trend", "ewma_pred", "cusum", "ewma")


# Define a function that builds the checks done before limits are frozen.
def make_freeze_guard(force: bool, force_unstable: bool, ack_autocorrelation: bool, reason: str | None, overrides: list):
    # Describe the checks and the overrides.
    """The pre-freeze checks of the logic sheet. Overrides (force / force_unstable_baseline / acknowledge_autocorrelation) need a reason and are returned in
    `overrides` for the audit entry. Switched off wholesale by APP_CONFIG.FREEZE_GUARDS = false; the spread gate alone by SPREAD_GATE = false (audited downgrade)."""
    # Work out whether a reason of at least 10 characters was given.
    ok_reason = bool(reason and len(reason.strip()) >= 10)

    # Define a helper that records an override when a reason is given.
    def need_reason(name):
        # Check whether there is no valid reason.
        if not ok_reason:
            # If so, import the error type.
            from app.errors import ReasonRequired
            # Stop with an error saying a reason is needed.
            raise ReasonRequired(f"{name} needs a reason of at least 10 characters")
        # Otherwise, record the override with its reason.
        overrides.append({"override": name, "reason": reason.strip()})

    # Define the guard function that runs the checks on a baseline.
    async def guard(bl: ch.Baseline) -> None:
        # Check whether the freeze checks are switched off.
        if not appconfig.get_flag("FREEZE_GUARDS", True):
            # If so, do nothing.
            return
        # Take the points and the limits.
        pts, lim = bl.pts, bl.lim
        # Read the number of subgroups.
        n_sub = int(lim.n_points)
        # Read the number of readings.
        n_read = int(len(bl.m.frame)) if hasattr(bl.m, "frame") else n_sub
        # Work out whether there is enough data.
        data = logic.how_much_data_for_limits(n_sub, n_read)
        # Check whether the baseline is only a trial.
        if data["limit_status"] == "trial":
            # If so, check whether no force flag was given.
            if not force:
                # If so, stop because the baseline has too few points.
                raise PreconditionFailed("INSUFFICIENT_BASELINE", f"The baseline has {n_sub} points; {data['n_required']} are needed before limits are frozen",
                                         # Add how many were found and how many are needed.
                                         n_found=n_sub, n_required=data["n_required"])
            # Otherwise, record the "force" override.
            need_reason("force")
        # Check whether there are points.
        if pts is not None and len(pts.values):
            # Find points beyond the trial limits.
            bad = [int(pts.point_ids[i]) for i, v in enumerate(pts.values) if v > lim.ucl or v < lim.lcl]
            # Check whether there are any.
            if bad:
                # If so, check whether no force flag was given.
                if not force_unstable:
                    # If so, stop because there are unexplained out-of-limit points.
                    raise PreconditionFailed("UNEXPLAINED_OUT_OF_LIMIT_POINTS", f"{len(bad)} baseline point(s) are beyond the trial limits without a recorded exclusion: exclude them "
                                             # Add the advice and the point ids.
                                             "with a cause, or freeze with force_unstable_baseline and a reason", point_ids=[str(b) for b in bad])
                # Otherwise, record the "force unstable baseline" override.
                need_reason("force_unstable_baseline")
            # Count the spread points beyond their limits.
            n_spread = spread_signals_in(pts, bl.ctype)
            # Check whether there are any.
            if n_spread:
                # Check whether the spread gate is switched on.
                if appconfig.get_flag("SPREAD_GATE", True):
                    # If so, stop because the spread chart is not in control.
                    raise PreconditionFailed("SPREAD_NOT_IN_CONTROL", f"The spread chart has {n_spread} unresolved point(s) beyond its limits in the baseline: limits from this baseline "
                                             # Add the advice and the number of signals.
                                             "cannot be frozen until the cause is recorded and the subgroup excluded", n_signals=n_spread)
                # Otherwise, record that the gate was downgraded to a warning.
                overrides.append({"override": "SPREAD_GATE_DOWNGRADED_TO_WARNING", "n_signals": n_spread})
            # Check whether this chart type assumes independent readings.
            if not any(getattr(bl.ctype, a, False) for a in ASSUMES_INDEPENDENCE_EXCLUDED):
                # If so, check how much the readings depend on each other.
                ind = logic.independence_assumption(pts.values)
                # Check whether the dependence is strong.
                if ind["classification"] == "strong":
                    # If so, check whether it was not acknowledged.
                    if not ack_autocorrelation:
                        # If so, stop because the baseline is strongly autocorrelated.
                        raise PreconditionFailed("AUTOCORRELATED_BASELINE", f"The baseline is strongly autocorrelated (r1 = {ind['r1']:.2f}): standard limits are not recommended. "
                                                 # Add the advice and the numbers.
                                                 f"{ind['recommendation']}", r1=ind["r1"], n=ind["n"], recommendation=ind["recommendation"])
                    # Otherwise, record the "acknowledge autocorrelation" override.
                    need_reason("acknowledge_autocorrelation")
    # Return the guard function.
    return guard


# ------------------------------------------------------------------ series enrichment (items 5, 8, 10)

# List the chart kinds that show zones.
ZONE_CHARTS = frozenset({"XBAR_R", "XBAR_S", "XBAR_S_VARIABLE", "I_MR", "I_OVERALL", "XBAR_Z", "Z_P", "Z_U", "LEVEY_JENNINGS", "MEDIAN_XR", "THREE_WAY", "XBAR_BETWEEN"})


# Define an async function that adds extra information to a built series.
async def enrich_series(chart_id: int, d: dict) -> dict:
    # Explain what is added and that nothing existing changes.
    """Adds to a built series: spec_lines / allows_spec_lines (individual-value charts only), zones on the limits and zone / side on each point (zone charts),
    and the autocorrelation classification of the baseline. Pure additions; nothing existing is changed."""
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Read the chart type code.
    code = d["chart_type"]
    # Fetch the parameter.
    param = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    # Work out whether specification lines may be shown, and which.
    sl = logic.control_limits_are_not_specification_limits(code, none_if_na(param.get("LSL")), none_if_na(param.get("USL")), none_if_na(param.get("TARGET")))
    # Add those to the series.
    d["allows_spec_lines"], d["spec_lines"] = sl["allows_spec_lines"], sl["spec_lines"]
    # Check whether the chart type shows zones.
    if code in ZONE_CHARTS:
        # If so, loop over the points.
        for p in d["points"]:
            # Check whether the point has no zone, has all limits, and is not excluded.
            if p.get("zone") is None and None not in (p.get("cl"), p.get("ucl"), p.get("lcl")) and not p.get("is_excluded"):
                # If so, work out its zone.
                z = logic.zones(p["cl"], p["ucl"], p["lcl"], [p["value"]], lcl_is_clamped=p["lcl"] <= 0 < p["cl"] and p["lcl"] == 0)
                # Check whether a zone was found.
                if z["points"]:
                    # If so, store the zone and the side on the point.
                    p["zone"], p["side"] = z["points"][0]["zone"], z["points"][0]["side"]
        # Loop over the limits.
        for l in d["limits"]:
            # Check whether all limit values exist.
            if None not in (l.cl, l.ucl, l.lcl):
                # If so, add the zone boundaries to the limit.
                l.zones = logic.zones(l.cl, l.ucl, l.lcl, lcl_is_clamped=bool(l.lcl_is_clamped))["zones"]
    # Start a block to catch errors.
    try:
        # Add the measurement system status as a badge.
        d["gates"] = {"msa_status": (await msa_status(chart["PARAM_ID"])).data["status"]}
    # If it fails, handle the error, since the badge is only advice.
    except Exception:           # noqa: BLE001  the badge is advice; it must not break the series
        # Set no badge.
        d["gates"] = None
    # Read the autocorrelation entry.
    ac = d.get("autocorrelation")
    # Check whether it exists.
    if ac is not None:
        # If so, start with no baseline values.
        base = None
        # Read the baseline start and end.
        b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
        # Check whether both exist.
        if b_from is not None and b_to is not None:
            # If so, look up the chart type.
            ctype = _chart_type(code)
            # Load the baseline readings and work out their plotted values.
            base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame).values
        # Check whether baseline values exist.
        if base is not None:
            # If so, check how much the readings depend on each other.
            ind = logic.independence_assumption(base)
            # Add the size, classification, advice and warnings.
            ac.update({"n": ind["n"], "classification": ind["classification"], "recommendation": ind["recommendation"], "warnings": ind["warnings"]})
    # Return the series.
    return d


# ------------------------------------------------------------------ stability before capability (item 6)

# Define a helper that says whether a signal is resolved.
def _resolved(row: dict) -> bool:
    # Explain that a closed or explained signal no longer counts.
    """A signal no longer counts against stability once closed or acknowledged with a recorded cause (its point excluded or the cause removed)."""
    # Return true if it is closed, or acknowledged with a recorded cause.
    return signal_status(row) in ("closed", "closed_no_cause") or (signal_status(row) != "open" and bool(none_if_na(row.get("CAUSE_CODE"))))


# Define an async helper that gives the signals as they would be after re-evaluation.
async def _signals_as_reevaluated(chart_id: int, t_from: datetime, t_to: datetime) -> list[dict]:
    # Explain that nothing is stored.
    """The chart's signals as they would stand after re-evaluating the window, without storing anything: the stored signals outside the window,
    plus the new evaluation of the window with the life-cycle fields it would keep. When the window cannot be evaluated (InvalidInput /
    PreconditionFailed), the stored signals as they are."""
    # Start a block to catch errors.
    try:
        # Re-evaluate the signals of the window, without saving.
        chart, records, _ = await ch.evaluate_signals(chart_id, t_from, t_to, None)
    # If that is not possible, handle the error.
    except (InvalidInput, PreconditionFailed):
        # Return the stored signals as they are.
        return _records((await repo.fetch_signals_of_charts([chart_id])).frame)
    # Fetch the stored signals.
    stored = _records((await repo.fetch_signals_of_charts([chart_id])).frame)
    # Find the ids of the signals inside the window.
    in_window = {int(i) for i in (await repo.fetch_signals(chart_id, chart["PARAM_ID"], t_from, t_to)).frame["SIGNAL_ID"]}
    # Keep the stored signals outside the window.
    outside = [r for r in stored if int(r["SIGNAL_ID"]) not in in_window]
    # Return those plus the new evaluation of the window.
    return outside + repo.signals_after_window_replace([r for r in stored if int(r["SIGNAL_ID"]) in in_window], records)


# Define an async function that checks stability before capability.
async def stability_gate(param_id: int, t_from: datetime, t_to: datetime) -> dict:
    # Explain that it only reads and stores nothing.
    """READ ONLY: stores nothing (the Statistics page calls this through two GET routes).
    Stability of the parameter for a capability window: a chart of the parameter has frozen (not trial) limits covering the window, none of its
    enabled rules left an unresolved signal in the window and its spread panel is in control. No chart or only trial limits -> 'unknown'."""
    # Fetch the charts of the parameter.
    charts = _records((await repo.fetch_charts_of_param(param_id)).frame)
    # Start the lists and counters, assuming the spread is in control.
    covering, n_sig, ids, spread_ok = [], 0, [], True
    # Loop over the charts.
    for chart in charts:
        # Read the chart id.
        cid = int(chart["CHART_ID"])
        # Keep the frozen limit rows that cover the window.
        rows = [r for r in await _frozen_rows(cid) if _naive(r["VALID_FROM"]) < t_to and (none_if_na(r["VALID_TO"]) is None or _naive(r["VALID_TO"]) > t_from)]
        # Check whether there are none.
        if not rows:
            # If so, skip this chart.
            continue
        # Remember that this chart covers the window.
        covering.append(cid)
        # Look up the chart type.
        ctype = _chart_type(chart["CHART_TYPE"])
        # Start with no points.
        pts = None
        # Start a block to catch errors.
        try:
            # Load the readings of the window.
            m = await load_measurements(chart, t_from, t_to)
            # Work out the plotted points.
            pts = ctype.plot_points(m.frame)
            # Check whether the spread has points beyond its limits.
            if spread_signals_in(pts, ctype) and ctype.spread_gate:
                # If so, mark the spread as not in control.
                spread_ok = False
        # If anything fails, handle the error.
        except Exception:               # noqa: BLE001
            # Ignore it and carry on.
            pass
        # Collect the ids of the points in the window.
        window_ids = {str(int(i)) for i in pts.point_ids} if pts is not None else None
        # Loop over the signals as they would be after re-evaluation.
        for r in await _signals_as_reevaluated(cid, t_from, t_to):
            # Check whether the signal is in the window and not resolved.
            if (window_ids is None or str(int(r["POINT_ID"])) in window_ids) and not _resolved(r):
                # If so, count it.
                n_sig += 1
                # Check whether the signal has an id.
                if r["SIGNAL_ID"] is not None:                    # a signal that was never stored has no id
                    # If so, remember it.
                    ids.append(int(r["SIGNAL_ID"]))
    # Start with no frozen limits found.
    any_frozen = False
    # Loop over the charts again.
    for chart in charts:
        # Fetch the frozen limit rows.
        frozen = await _frozen_rows(int(chart["CHART_ID"]))
        # Check whether there are none.
        if not frozen:
            # If so, skip this chart.
            continue
        # Remember that some chart has frozen limits.
        any_frozen = True
        # Find the earliest valid-from time.
        first = min(_naive(r["VALID_FROM"]) for r in frozen)
        # Find the latest valid-to time, or none if a row is still open.
        last_to = None if any(none_if_na(r["VALID_TO"]) is None for r in frozen) else max(_naive(r["VALID_TO"]) for r in frozen)
        # Check whether the window is inside the validity of the limits.
        if first <= t_from and (last_to is None or last_to >= t_to):
            # If so, stop the loop.
            break
    # Otherwise, if no chart covered the window.
    else:
        # Check whether some chart had frozen limits.
        if any_frozen:
            # If so, stop because the window is not covered by the limits.
            raise PreconditionFailed("WINDOW_NOT_COVERED", "The capability window is not inside the validity of the chart's frozen limits: choose a window the limits cover, or freeze limits for it",
                                     # Add the window dates to the error.
                                     window_from=str(t_from), window_to=str(t_to))
    # Work out whether the process is in control, using the number of signals and the spread.
    out = logic.in_control_is_not_the_same_as_capable(bool(covering) or None, n_sig, spread_ok)
    # Return the result with the signal ids and the chart ids.
    return {**out, "signal_ids": ids, "chart_ids": covering}
