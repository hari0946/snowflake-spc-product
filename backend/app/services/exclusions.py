# Import the date and time types used for timestamps.
from datetime import datetime, timezone

# Import pandas, a library for working with tables of data.
import pandas as pd

# Import the app settings.
from app import appconfig
# Import the database helper functions.
from app.db import repo
# Import the errors used in this file.
from app.errors import InvalidInput, MeasurementNotFound, ReasonRequired
# Import Outcome, the object that carries a result and its query id.
from app.services.charts import Outcome
# Import the SPC logic checks.
from app.spc import logic

# Two extreme dates, the year 1900 and the year 9999, meaning "any time".
_WIDE_FROM, _WIDE_TO = datetime(1900, 1, 1), datetime(9999, 12, 31)


# Define a helper that counts readings in the baseline and how many are excluded; it waits for the database.
async def _baseline_counts(param_id, measured_at, extra_id: int | None):
    # Description text: it returns two numbers for the worst chart of the parameter, or zeros.
    """(readings in the baseline window that holds this reading, how many of them are excluded now) for the worst chart of the parameter, or (0, 0)."""
    # Start with the worst case as zero readings and zero excluded.
    worst = (0, 0)
    # Load all charts that belong to this parameter.
    charts = await repo.fetch_charts_of_param(param_id)
    # Go through each chart as a dictionary, with missing values turned into None.
    for ch in charts.frame.astype(object).where(charts.frame.notna(), None).to_dict("records"):
        # Read the baseline start and end of the chart.
        bf, bt = ch.get("BASELINE_FROM"), ch.get("BASELINE_TO")
        # If the chart has no baseline or the reading is outside it, skip this chart.
        if bf is None or bt is None or not (pd.Timestamp(bf) <= pd.Timestamp(measured_at) <= pd.Timestamp(bt)):
            # Move on to the next chart.
            continue
        # Load all readings inside this chart's baseline window.
        rows = await repo.fetch_measurements(param_id, pd.Timestamp(bf).to_pydatetime(), pd.Timestamp(bt).to_pydatetime(), None, None, 10 ** 9)
        # Collect the reading ids into a set (empty if there are no rows).
        ids = set(rows.frame["MEASUREMENT_ID"].astype("int64").tolist()) if len(rows.frame) else set()
        # Load the ids of readings that are excluded in the same window.
        ex = await repo.select_exclusion_ids(param_id, pd.Timestamp(bf).to_pydatetime(), pd.Timestamp(bt).to_pydatetime(), None, None)
        # Collect the excluded ids into a set (empty if there are none).
        ex_ids = set(ex.frame["MEASUREMENT_ID"].astype("int64").tolist()) if len(ex.frame) else set()
        # If an extra reading is about to be excluded, do the next line.
        if extra_id is not None:
            # Add it to the excluded set so the count includes it.
            ex_ids.add(int(extra_id))
        # If this chart has more readings, or the same number but more excluded, do the next line.
        if len(ids) > worst[0] or (len(ids) == worst[0] and len(ex_ids & ids) > worst[1]):
            # Remember this chart's counts as the new worst case.
            worst = (len(ids), len(ex_ids & ids))
    # Return the worst counts.
    return worst


# The longest reason text allowed, in characters.
MAX_REASON_LENGTH = 500            # characters; the stored text is never longer
# The longest reason code allowed.
MAX_CODE_LENGTH = 50


# Define a function that checks the reason and the code text.
def _check_reason_text(reason: str | None, code: str | None) -> None:
    # Description text: control characters and too long text are refused; other text is safe because it is saved through bound parameters.
    """A reason (and code) may not hold control characters (NUL, newline, escape, ...) and may not exceed the column length.
    Other text, SQL-looking text included, is legal: it is stored through bound parameters and never interpreted."""
    # Loop over the reason and the code, each with its name and its length limit.
    for name, text, limit in (("reason", reason, MAX_REASON_LENGTH), ("code", code, MAX_CODE_LENGTH)):
        # If this one was not given, do the next line.
        if text is None:
            # Skip it and go to the next one.
            continue
        # If the text has any control character (like a newline or escape), do the next line.
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in text):
            # Refuse the request and say which field is wrong.
            raise InvalidInput(f"the {name} may not contain control characters")
        # If the text is longer than its limit, do the next line.
        if len(text) > limit:
            # Refuse the request and say how long the text was.
            raise InvalidInput(f"the {name} may not be longer than {limit} characters (got {len(text)})")


# Define the function that excludes or re-includes one reading; it waits for the database.
async def set_measurement_exclusion(measurement_id: int, is_excluded: bool, reason: str | None, user: str, code: str | None = None, event_id: int | None = None) -> Outcome:
    # Description text: it never deletes the reading, it records the reason, and it withdraws the warnings of that point.
    """Exclude or re-include one reading: an audited action with a reason code and text (never deletes the row). Exclusion withdraws the signals of the point
    (closed with the exclusion reason) and may not push the baseline above 10 % excluded (409 EXCLUSION_LIMIT_EXCEEDED)."""
    # Load the reading from the database.
    m = (await repo.fetch_measurement(measurement_id)).row
    # If the reading does not exist, do the next line.
    if m is None:
        # Refuse with a "reading not found" error.
        raise MeasurementNotFound(measurement_id)
    # Check the reason and code text.
    _check_reason_text(reason, code)
    # If a code was given and it is not in the allowed list, do the next line.
    if code is not None and code.strip() and code.strip().upper() not in appconfig.get_exclusion_codes():
        # Define a new error type for this case, built on the invalid-input error.
        class ReasonCodeNotAllowed(InvalidInput):
            # Give it its own error code, REASON_CODE_NOT_ALLOWED.
            code = "REASON_CODE_NOT_ALLOWED"
        # Refuse with a message that shows the code and the allowed list.
        raise ReasonCodeNotAllowed(f"reason code {code.strip()[:30]!r} is not in the allow-list {appconfig.get_exclusion_codes()}")
    # Clean up the code: remove spaces and make it upper case, or keep None.
    code = None if code is None else code.strip().upper()
    # Read the setting that turns the exclusion guard checks on or off.
    guards = appconfig.get_flag("EXCLUSION_GUARDS", True)
    # Start a block that turns check failures into one clear error.
    try:
        # If the guard checks are on, do the next lines.
        if guards:
            # Count the baseline readings and how many are already excluded.
            n_base, n_ex = await _baseline_counts(m["PARAM_ID"], m["MEASURED_AT"], measurement_id if is_excluded else None)
            # If the reading is being re-included, do the next line.
            if not is_excluded:
                # Take one off the excluded count, but never below zero.
                n_ex = max(0, n_ex - 1) if n_ex else 0
            # Run the logic check that refuses an exclusion pushing the baseline over the allowed share (10 percent by default).
            logic.treat_outliers_carefully(is_excluded, code, reason, n_base, n_ex, appconfig.get_number("EXCLUSION_MAX_SHARE", 0.10))
        # If the guards are off, still require a code for exclusion and a reason of at least 10 characters.
        elif not (reason and len(reason.strip()) >= 10) or (is_excluded and not (code and code.strip())):
            # Raise an error that jumps to the handler below.
            raise ValueError("REASON_REQUIRED")
    # If any check above raised a ValueError, catch it.
    except ValueError:
        # Refuse with the message that a reason code and a reason of at least 10 characters are required.
        raise ReasonRequired("A reason code and a reason of at least 10 characters are required") from None
    # If an event id was given but no such event exists, do the next line.
    if event_id is not None and (await repo.fetch_event(event_id)).row is None:
        # Refuse because the event does not exist.
        raise InvalidInput(f"event_id {event_id} is not a FACT_EVENT")
    # Remove spaces around the reason.
    reason = reason.strip()
    # Start the count of withdrawn warnings at zero.
    withdrawn = 0
    # If the reading is being excluded, do the next lines.
    if is_excluded:
        # Take the current time in UTC.
        at = datetime.now(timezone.utc)
        # Save the exclusion with its reason, user, time, code and event.
        res = await repo.set_exclusion_with_code(measurement_id, reason, user, at, code.strip(), event_id)
        # Load the charts of this parameter.
        charts = await repo.fetch_charts_of_param(m["PARAM_ID"])
        # Withdraw the warnings of this point on all those charts, with the exclusion reason.
        w = await repo.withdraw_signals_of_point([int(c) for c in charts.frame["CHART_ID"]], str(measurement_id), user, at, reason)
        # Read how many warnings were withdrawn, using 0 if none.
        withdrawn = int((w.row or {}).get("withdrawn", 0))
        # Build the answer data describing the exclusion, starting with the ids and the reason.
        data = {"measurement_id": measurement_id, "is_excluded": True, "reason": reason, "code": code.strip(), "event_id": event_id, "excluded_by": user, "excluded_at": at,
                # Add the number of warnings withdrawn to the answer data.
                "signals_withdrawn": withdrawn}
    # Otherwise the reading is being re-included, so do the next lines.
    else:
        # Remove the exclusion from the database.
        res = await repo.clear_exclusion(measurement_id)
        # Build the answer data describing the re-inclusion.
        data = {"measurement_id": measurement_id, "is_excluded": False, "reason": reason, "code": code, "event_id": event_id, "excluded_by": None, "excluded_at": None,
                # Add that no warnings were withdrawn.
                "signals_withdrawn": 0}
    # Import the logic service only here, where it is needed.
    from app.services import logic as lsvc
    # Record notices about the baseline change and add them to the answer.
    data["baseline_notices"] = await lsvc.note_baseline_change(m["PARAM_ID"], m["MEASURED_AT"], measurement_id, user, is_excluded)
    # Return the answer data and the query id.
    return Outcome(data, res.query_id)


# Define the function that lists the excluded readings of a parameter; it waits for the database.
async def list_exclusions(param_id: int) -> Outcome:
    # If the parameter does not exist, do the next line.
    if (await repo.fetch_parameter(param_id)).row is None:
        # Import the error used when a parameter is not found.
        from app.errors import ParameterNotFound
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Load the excluded readings of the parameter.
    res = await repo.fetch_exclusions_of_param(param_id)
    # Turn missing values into None so they can be shown.
    f = res.frame.astype(object).where(res.frame.notna(), None)
    # Build one dictionary per excluded reading, starting with its id, time, value and reason.
    rows = [{"measurement_id": str(int(r["MEASUREMENT_ID"])), "measured_at": pd.Timestamp(r["MEASURED_AT"]).to_pydatetime(), "value": float(r["VALUE"]), "reason": r["REASON"],
             # Add the reason code, the event id (or None), and who excluded it.
             "code": r["CODE"], "event_id": None if r["EVENT_ID"] is None else int(r["EVENT_ID"]), "excluded_by": r["EXCLUDED_BY"],
             # Add when it was excluded, or None, then repeat for every row in the table.
             "excluded_at": None if r["EXCLUDED_AT"] is None else pd.Timestamp(r["EXCLUDED_AT"]).to_pydatetime()} for r in f.to_dict("records")]
    # Return the list and the query id.
    return Outcome(rows, res.query_id)


# Define the function that excludes many readings at once; it waits for the database.
async def bulk_exclude(ids: list[int], code: str, reason: str, event_id: int, user: str) -> Outcome:
    # Description text: everything is checked before the first save.
    """Exclude many readings under one linked FACT_EVENT. All readings and the event are checked before the first write (all or nothing on the checks)."""
    # If the list of ids has duplicates, do the next line.
    if len(set(ids)) != len(ids):
        # Refuse because the ids must be distinct.
        raise InvalidInput("measurement_ids must be distinct")
    # Load the linked event.
    ev = (await repo.fetch_event(event_id)).row
    # If the event does not exist, do the next line.
    if ev is None:
        # Refuse because a bulk exclusion needs a real event.
        raise InvalidInput(f"a bulk exclusion needs a linked FACT_EVENT: event_id {event_id} was not found")
    # Go through each reading id.
    for mid in ids:
        # If that reading does not exist, do the next line.
        if (await repo.fetch_measurement(mid)).row is None:
            # Refuse with a "reading not found" error.
            raise MeasurementNotFound(mid)
    # Check the reason and code text once.
    _check_reason_text(reason, code)
    # Start the withdrawn count at zero and an empty list of finished ids.
    withdrawn, done = 0, []
    # Go through each reading id again.
    for mid in ids:
        # Exclude that reading using the single-reading function.
        out = await set_measurement_exclusion(mid, True, reason, user, code, event_id)
        # Add the warnings it withdrew to the total.
        withdrawn += int(out.data.get("signals_withdrawn", 0))
        # Remember this id as done.
        done.append(mid)
    # Return the summary: how many were excluded, the event, the code, the ids and the total of withdrawn warnings.
    return Outcome({"n_excluded": len(done), "event_id": event_id, "code": code.strip().upper(), "measurement_ids": done, "signals_withdrawn": withdrawn}, "q-bulk-exclusion")
