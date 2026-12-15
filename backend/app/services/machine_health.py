# Start of the file description: it explains how the health of a machine is decided; it only reads and stores nothing.
"""Is a machine healthy? READ ONLY: nothing is stored (it never calls the chart signals action, which saves).

The rule, as confirmed by the product owner:
  unhealthy    a completed check finds an UNACKNOWLEDGED warning among a chart's latest 25 points (this wins over everything else);
  healthy      the machine has charts, and EVERY chart has fixed limits in force, a recent reading, a check that succeeds and no unacknowledged warning;
  not_checked  anything else.
"Healthy" speaks about these chart checks only: not Cpk, not OEE, not the equipment itself. The age limit was left to the developer ("you decide").
Every saved chart of the machine is required.

app.services.logic.chart_status is NOT used: it reports 'in_control' when its evaluation fails, and line_status does so when any one chart is in control."""
# Import the date and time types used for the age of readings.
from datetime import datetime, timedelta, timezone

# Import pandas, a library for working with tables of data.
import pandas as pd

# Import the app settings and the executor that runs heavy work off the main thread.
from app import appconfig, executor
# Import the database helper functions.
from app.db import repo
# Import the general app error type.
from app.errors import AppError
# Import the chart service functions under the short name "ch".
from app.services import charts as ch
# Import the logic service functions under the short name "lsvc".
from app.services import logic as lsvc
# Import the function that loads the readings of a chart.
from app.services.measurements import load_measurements
# Import the spread check used for range and S charts.
from app.spc.series import spread_gate

# How many of the latest points are judged for warnings.
WINDOW_POINTS = 25
# How many extra earlier points are evaluated first, so a run rule sees where its run began.
RUN_IN_POINTS = 25                     # evaluated before the judged points, so that a run rule ending on one of them sees where its run began
# The oldest a latest reading may be, in hours, before the check is "not checked".
MAX_READING_AGE_HOURS = 24
# A small allowance of 5 minutes for clocks that are slightly ahead.
_CLOCK_SLACK = timedelta(minutes=5)

# The three words a machine can be given: healthy, unhealthy or not checked.
HEALTHY, UNHEALTHY, NOT_CHECKED = "healthy", "unhealthy", "not_checked"


# Define a helper that returns the current time in UTC.
def _now() -> datetime:
    # Take the current UTC time and remove the time zone so it fits the database times.
    return datetime.now(timezone.utc).replace(tzinfo=None)


# Define the function that turns the state of every chart into one verdict for the machine.
def machine_verdict(states: list[str]) -> str:
    # If any chart is unhealthy, do the next line.
    if UNHEALTHY in states:
        # The whole machine is unhealthy, which wins over everything else.
        return UNHEALTHY
    # The machine is healthy only if it has charts and all of them are healthy; otherwise it is not checked.
    return HEALTHY if states and all(s == HEALTHY for s in states) else NOT_CHECKED


# Define a helper that says whether the range or S chart is out of control; it waits for the database.
async def _spread_is_out(chart: dict, ctype, t_from: datetime, t_to: datetime) -> bool:
    # Description text: while that chart is out, no signals are produced, so an empty answer says nothing.
    """While the range / S chart is out, ch.evaluate_signals returns NO signals: an empty answer then says nothing about the chart."""
    # Load the readings and turn them into the points that this chart type plots.
    pts = ctype.plot_points((await load_measurements(chart, t_from, t_to)).frame)
    # If there are no points, do the next line.
    if not len(pts.values):
        # Return False, because there is nothing to judge.
        return False
    # Load the fixed limits that were in force in this window.
    limits = await ch._frozen_limits(chart, ctype, await repo.fetch_limits(int(chart["CHART_ID"]), t_from, t_to))
    # Pick the range values or the standard deviation values, depending on the chart type.
    spread = pts.r if ctype.spread_gate == "range" else pts.s
    # Run the spread check and return True when it says the spread is out of control.
    return not (await executor.run_light(spread_gate, pts.times, spread, pts.n, limits, appconfig.get_limit_comparison(), ctype.spread_gate))[0]


# Define the function that judges one chart; it returns the health, the reason, the number of open warnings and the latest time.
async def _judge(chart_id: int, now: datetime) -> tuple[str, str, int, datetime | None]:
    # Description text: it explains the four values that come back.
    """(health, reason, unacknowledged warnings among the judged points, time of the latest point)."""
    # Load the chart row, or fail with "not found".
    chart = (await ch._chart_or_404(chart_id)).row
    # Look up the chart type from its code.
    ctype = ch._chart_type(chart["CHART_TYPE"])
    # Collect the fixed limit rows that are in force right now.
    frozen = [r for r in await lsvc._frozen_rows(chart_id)
              # A limit row counts if it started before now and has not ended yet.
              if lsvc._naive(r["VALID_FROM"]) <= now and (ch.none_if_na(r["VALID_TO"]) is None or lsvc._naive(r["VALID_TO"]) > now)]
    # If no fixed limits are in force, do the next line.
    if not frozen:
        # Return "not checked" with the reason that the chart has no fixed limits.
        return NOT_CHECKED, "The chart has no fixed limits in force.", 0, None
    # Find the ids of the latest points and the time of the last one.
    ids, _, last = await lsvc._window_point_ids(chart, ctype, WINDOW_POINTS + RUN_IN_POINTS)
    # If this chart type cannot be checked without saving, do the next line.
    if ids is None:
        # Return "not checked" with that reason.
        return NOT_CHECKED, "This kind of chart cannot be checked without saving.", 0, None
    # If there are no points at all, do the next line.
    if not ids:
        # Return "not checked" because the chart has no readings.
        return NOT_CHECKED, "The chart has no readings.", 0, None
    # Load all readings and turn them into plotted points.
    points = ctype.plot_points((await load_measurements(chart, lsvc._WIDE_FROM, lsvc._WIDE_TO)).frame)
    # Find the time of the first point that will be evaluated.
    first = lsvc._naive(points.times.iloc[-len(ids)] if hasattr(points.times, "iloc") else points.times[-len(ids)])
    # Find the time of the latest point.
    latest = lsvc._naive(last)
    # Remember which points are the ones being judged (the latest ones).
    judged = set(ids[-WINDOW_POINTS:])
    # Set the end of the window one second after the latest point.
    t_to = latest + timedelta(seconds=1)

    # Evaluate the warnings in that window without saving anything.
    _, records, _ = await ch.evaluate_signals(chart_id, first, t_to, None)
    # If the chart has a spread chart that is out of control, do the next line.
    if ctype.spread_gate and await _spread_is_out(chart, ctype, first, t_to):
        # Return "not checked", because warnings cannot be judged while the spread is out.
        return NOT_CHECKED, "The range or standard deviation chart is out of control, so warnings on this chart cannot be judged.", 0, latest

    # what is stored keeps its acknowledgement; what was never stored is unacknowledged
    # Load the warnings that are already saved for this chart.
    stored = lsvc._records((await repo.fetch_signals_of_charts([chart_id])).frame)
    # Collect the ids of the saved warnings that fall inside this window.
    in_window = {int(i) for i in (await repo.fetch_signals(chart_id, chart["PARAM_ID"], first, t_to)).frame["SIGNAL_ID"]}
    # Combine the saved warnings with the freshly found ones, replacing those in the window.
    current = repo.signals_after_window_replace([r for r in stored if int(r["SIGNAL_ID"]) in in_window], records)
    # Keep the warnings on judged points that are still open (not acknowledged).
    found = [r for r in current if str(int(r["POINT_ID"])) in judged and lsvc.signal_status(r) == "open"]
    # If there are such warnings, do the next lines.
    if found:
        # Count the points that have an open warning; one point can break several rules.
        points = len({int(r["POINT_ID"]) for r in found})                    # one point can break several rules: count the points, and say how many warnings
        # Return "unhealthy" with a message that says how many points and how many warnings are open.
        return (UNHEALTHY, f"{points} of the latest {WINDOW_POINTS} points {'has' if points == 1 else 'have'} an unacknowledged warning ({len(found)} warning{'' if len(found) == 1 else 's'} in all).",
                # Pass on the number of warnings and the latest time.
                len(found), latest)
    # If the latest reading is dated in the future, do the next line.
    if latest > now + _CLOCK_SLACK:
        # Return "not checked" and suggest checking the time zone of the readings.
        return NOT_CHECKED, "The latest reading is dated in the future: check the time zone of the readings.", 0, latest
    # If the latest reading is older than the allowed age, do the next line.
    if now - latest > timedelta(hours=MAX_READING_AGE_HOURS):
        # Return "not checked" because the latest reading is too old.
        return NOT_CHECKED, f"The latest reading is older than {MAX_READING_AGE_HOURS} hours.", 0, latest
    # Find saved warnings outside the window that are still open.
    older = [r for r in stored if int(r["SIGNAL_ID"]) not in in_window and lsvc.signal_status(r) == "open"]
    # Add open warnings in the current list that are on points that are not judged.
    older += [r for r in current if str(int(r["POINT_ID"])) not in judged and r["SIGNAL_ID"] is not None and lsvc.signal_status(r) == "open"]
    # If any older warning is still open, do the next line.
    if older:
        # Return "not checked" because an older warning has not been acknowledged.
        return NOT_CHECKED, "An older saved warning has not been acknowledged.", 0, latest
    # Otherwise return "healthy" with a message that no warning is open.
    return HEALTHY, f"No unacknowledged warning in the latest {len(judged)} points.", 0, latest


# A starting value chosen by the developer: Cpk and OEE use the latest 100 readings of each chart.
FIGURE_READINGS = 100          # developer-chosen starting value: Cpk and the OEE estimate use the latest 100 readings of each saved chart


# Define the function that works out Cpk and an OEE estimate for one chart; it waits for the database.
async def _figures(chart_row: dict) -> dict:
    # Description text: both values are None when they cannot be worked out.
    """Cpk of the chart's parameter (needs LSL and USL on the parameter) and an OEE ESTIMATE from its readings. Both are None when they cannot be worked out."""
    # Import the capability service only here, where it is needed.
    from app.services import capability as capsvc
    # Import the supporting calculations only here, where they are needed.
    from app.spc import supporting as sp
    # Start the answer with Cpk, its note and OEE all empty.
    out = {"cpk": None, "cpk_note": None, "oee": None}
    # Read the chart id.
    cid = int(chart_row["CHART_ID"])
    # Load the chart row, or fail with "not found".
    chart = (await ch._chart_or_404(cid)).row
    # Load all readings of the chart's parameter, machine and product.
    raw = (await repo.fetch_measurements(chart["PARAM_ID"], lsvc._WIDE_FROM, lsvc._WIDE_TO, ch.none_if_na(chart.get("MACHINE_ID")), ch.none_if_na(chart.get("PRODUCT_ID")))).frame
    # Keep only the latest 100 readings.
    raw = raw.tail(FIGURE_READINGS)
    # If there are fewer than 2 readings, do the next lines.
    if len(raw) < 2:
        # Write a note saying there are too few readings.
        out["cpk_note"] = "Fewer than 2 readings."
        # Return the answer as it is.
        return out
    # Find the time window of those readings.
    t_from, t_to = lsvc._naive(raw["MEASURED_AT"].iloc[0]), lsvc._naive(raw["MEASURED_AT"].iloc[-1]) + timedelta(seconds=1)
    # Load the fixed limit rows; Cpk uses only readings after the fixed limits begin.
    frozen = await lsvc._frozen_rows(cid)                          # Cpk is worked out only from readings after the fixed limits begin (the capability rule)
    # Start the capability window at the first fixed limit, or at the first reading if none.
    cap_from = max(t_from, min(lsvc._naive(r["VALID_FROM"]) for r in frozen)) if frozen else t_from
    # Load the parameter row to get its specification limits.
    spec = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    # Read the lower and the upper specification limit.
    lsl, usl = capsvc._num(spec.get("LSL")), capsvc._num(spec.get("USL"))
    # If either limit is missing, do the next line.
    if lsl is None or usl is None:
        # Write a note saying the measurement has no specification limits.
        out["cpk_note"] = "The measurement has no lower and upper specification limit."
    # Otherwise both limits exist, so do the next lines.
    else:
        # Start a block that catches errors from the capability calculation.
        try:
            # Calculate the capability for the window.
            res = await capsvc.capability(int(chart["PARAM_ID"]), cap_from, t_to, ch.none_if_na(chart.get("MACHINE_ID")), ch.none_if_na(chart.get("PRODUCT_ID")),
                                          # Pass the fixed settings: no subgroups, 95 percent confidence, two sided, overall sigma, no transform.
                                          None, None, 0.95, "two_sided", "overall", "none", False)
            # Read the Cpk from the result.
            cpk = res.data.get("cpk")
            # Store the Cpk as a number, or keep None.
            out["cpk"] = None if cpk is None else float(cpk)
            # Store a note if Cpk could not be worked out.
            out["cpk_note"] = None if cpk is not None else "Cpk could not be worked out."
        # If the calculation raised an app error, catch it.
        except AppError as e:
            # Store a note saying that Cpk is not shown and why.
            out["cpk_note"] = f"Cpk not shown: {e.detail}"
    # OEE ESTIMATE from the readings (developer choice, not production counts): planned time = first to last reading plus one interval; run time = readings x
    # the usual interval (gaps longer than that are stops); ideal cycle = the usual interval; good = a good-quality reading that is inside the specification.
    # Turn the reading times into proper date and time values.
    times = pd.to_datetime(raw["MEASURED_AT"])
    # Work out the gaps between readings, in minutes.
    gaps = times.diff().dropna().dt.total_seconds() / 60
    # Keep only the gaps above zero.
    gaps = gaps[gaps > 0]
    # If there is at least one gap, do the next lines.
    if len(gaps):
        # The usual interval is the median gap.
        usual = float(gaps.median())
        # Planned time runs from the first to the last reading plus one usual interval.
        planned = float((times.iloc[-1] - times.iloc[0]).total_seconds() / 60) + usual
        # Count the readings.
        total = len(raw)
        # Mark the readings whose quality code counts as good.
        good_q = raw["QUALITY"].isin(appconfig.get_app_config().good_quality_codes)
        # Start a column that says every reading is inside the specification.
        inside = pd.Series(True, index=raw.index)
        # If there is a lower limit, do the next line.
        if lsl is not None:
            # Mark readings below the lower limit as not inside.
            inside &= raw["VALUE"] >= lsl
        # If there is an upper limit, do the next line.
        if usl is not None:
            # Mark readings above the upper limit as not inside.
            inside &= raw["VALUE"] <= usl
        # Count the readings that have good quality and are inside the specification.
        good = int((good_q & inside).sum())
        # Run time is the number of readings times the usual interval, but never more than planned time.
        run = min(planned, total * usual)
        # Start a block that catches errors in the OEE calculation.
        try:
            # Calculate OEE from the planned time, the run time, the counts and the ideal cycle time.
            tot = sp.oee([{"planned_min": planned, "run_min": run, "total_count": total, "good_count": good, "ideal_cycle_min": usual}])["totals"]
            # Store the OEE as a number.
            out["oee"] = float(tot["oee"])
        # If the calculation failed for any reason, catch it.
        except Exception:
            # Store no OEE.
            out["oee"] = None
    # Return the answer with Cpk, its note and OEE.
    return out


# Define the function that checks the health of a whole machine (called a line); it waits for the database.
async def health_check(line_id: str) -> tuple[dict, str]:
    # Description text: a line is a machine id.
    """A line is a MACHINE_ID."""
    # Load all charts of that machine.
    res = await repo.fetch_charts_of_machine(line_id)
    # Read the current time.
    now = _now()
    # Start an empty list for the chart results.
    charts = []
    # Go through each chart row.
    for row in lsvc._records(res.frame):
        # Read the chart id.
        cid = int(row["CHART_ID"])
        # Start a block that catches errors while judging.
        try:
            # Judge the chart and read its health, the reason, the open warnings and the latest time.
            health, reason, n, latest = await _judge(cid, now)
        # If the judging failed with an app error, catch it.
        except AppError as e:
            # Treat the chart as "not checked" and say the check did not succeed.
            health, reason, n, latest = NOT_CHECKED, f"The check did not succeed: {e.detail}", 0, None
        # Start a block that catches errors while working out the figures.
        try:
            # Work out Cpk and OEE for the chart.
            figs = await _figures(row)
        # If that failed with an app error, catch it.
        except AppError as e:
            # Use empty figures and a note that Cpk is not shown.
            figs = {"cpk": None, "cpk_note": f"Cpk not shown: {e.detail}", "oee": None}
        # Add this chart's figures, ids, type, health and reason to the list.
        charts.append({**figs, "chart_id": cid, "param_id": int(row["PARAM_ID"]), "chart_type": str(row["CHART_TYPE"]), "health": health, "reason": reason,
                       # Also add the number of open warnings and the time of the last reading.
                       "open_warnings": n, "last_reading_at": latest})
    # Collect every Cpk value that exists.
    cpks = [c["cpk"] for c in charts if c.get("cpk") is not None]
    # Collect every OEE value that exists.
    oees = [c["oee"] for c in charts if c.get("oee") is not None]
    # Return the machine answer: the lowest Cpk and OEE, the line id, the overall health and the chart list.
    return ({"cpk": min(cpks) if cpks else None, "oee": min(oees) if oees else None, "line_id": line_id, "health": machine_verdict([c["health"] for c in charts]), "charts": charts, "window_points": WINDOW_POINTS,
             # Also return the age limit and the check time, followed by the query id.
             "max_reading_age_hours": MAX_READING_AGE_HOURS, "checked_at": now}, res.query_id)
