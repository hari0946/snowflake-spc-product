# Import math, for checking that numbers are finite.
import math
# Import the datetime type, used for the time windows.
from datetime import datetime

# Import numpy, a library for number calculations.
import numpy as np
# Import pandas, a library for working with tables of data.
import pandas as pd
# Import the statistics tools from scipy.
from scipy import stats

# Import the app settings and the executor that runs heavy work off the main thread.
from app import appconfig, executor
# Import the database helper functions.
from app.db import repo
# Import the errors this file can raise.
from app.errors import InsufficientData, InvalidInput, ParameterNotFound
# Import the holder that counts how many readings were used or dropped.
from app.spc.prepare import PrepareCounts
# Import a helper that makes a chart description with no subgroup rule.
from app.services.basic_stats import _no_subgroups
# Import the result holder used by the services.
from app.services.charts import Outcome
# Import the function that loads the readings.
from app.services.measurements import load_measurements
# Import the subgroup calculations under the short name "sg".
from app.spc import subgroups as sg
# Import the supporting calculations under the short name "sp".
from app.spc import supporting as sp


# Define a helper that runs a calculation on a worker thread.
async def _run(fn, *a, **k):
    # Start a block that catches bad input.
    try:
        # Run the function on a worker thread and return its answer.
        return await executor.run_light(fn, *a, **k)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define a helper that removes the time zone from a time.
def _n(dt):
    # Return the time without a time zone, or as it is if it has none.
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


# Define the function that decides on a variables sampling plan; it waits for the database.
async def variables_decide(req) -> Outcome:
    # Start with "calc", meaning no database query was used.
    q = "calc"
    # If both or neither of values and parameter id were given, do the next line.
    if (req.values is None) == (req.param_id is None):
        # Refuse because exactly one is needed.
        raise InvalidInput("give either values or param_id with window")
    # Take the values from the request.
    values = req.values
    # Start with no bad values counted.
    n_bad = 0
    # If values were sent in the request, do the next lines.
    if values is not None:                           # NaN / Inf readings are dropped and counted before the decision
        # Keep only the values that are finite numbers.
        fin = [v for v in values if math.isfinite(v)]
        # Count the dropped values and keep the clean list.
        n_bad, values = len(values) - len(fin), fin
    # If no values were sent, they must come from the database.
    if values is None:
        # If there is no window, do the next line.
        if req.window is None:
            # Refuse because a window is needed with a parameter id.
            raise InvalidInput("window is required with param_id")
        # If the parameter does not exist, do the next line.
        if (await repo.fetch_parameter(req.param_id)).row is None:
            # Refuse with a "parameter not found" error.
            raise ParameterNotFound(req.param_id)
        # Load the readings in the window.
        m = await load_measurements(_no_subgroups(req.param_id), _n(req.window.from_), _n(req.window.to))
        # Take the values and the id of the last query.
        values, q = m.frame["VALUE"].tolist(), m.query_ids[-1]
    # Take the plan settings k and n from the request.
    k, n_plan = req.k, req.n
    # If a stored plan was asked for with a quality level or a code letter, do the next lines.
    if req.aql is not None or req.code_letter is not None:
        # If one of the two is missing, do the next line.
        if req.aql is None or req.code_letter is None:
            # Refuse because both are needed to pick a stored plan.
            raise InvalidInput("give both aql and code_letter to select a stored plan")
        # Look up the stored plan.
        plan = await _run(sp.plan_from_table, req.aql, req.code_letter)
        # Use its k and n.
        k, n_plan = float(plan["k"]), int(plan["n"])
    # If there is still no k, do the next line.
    if k is None:
        # Refuse because k or a stored plan is needed.
        raise InvalidInput("give k, or aql and code_letter for a stored plan")
    # Calculate the sampling plan decision on a worker thread.
    r = await _run(sp.variables_sampling_plan, values, k, req.lsl, req.usl, n_plan, req.side)
    # Add the version of the plan table, if a stored plan was used.
    r["plan_table_version"] = sp.VARIABLES_PLAN_TABLE_VERSION if req.aql is not None else None
    # Turn the values into an array of numbers.
    x = np.asarray(values, dtype="float64")
    # Calculate the normality p value when there are 3 to 5000 different values.
    r["normality_p"] = float(stats.shapiro(x).pvalue) if 3 <= len(x) <= 5000 and np.ptp(x) > 0 else None
    # If the data is not normal at the 5 percent level, do the next line.
    if r["normality_p"] is not None and r["normality_p"] < 0.05:
        # Add a warning to use an attribute plan.
        r["warnings"].append("NON_NORMAL_SAMPLE_USE_AN_ATTRIBUTE_PLAN")
    # Build the counts of dropped values, if any were dropped.
    cnt = PrepareCounts(len(values) + n_bad, 0, n_bad, len(values), 0, 0) if n_bad else None
    # Return the result as an Outcome.
    return Outcome(r, q, cnt)


# Define the function that evaluates a sequential sampling plan; it waits for the database.
async def sprt_evaluate(req) -> Outcome:
    # Design the plan from the two quality levels, the two risks and the truncation.
    d = await _run(sp.sequential_sampling_sprt, req.design.p0, req.design.p1, req.design.alpha, req.design.beta, req.design.truncation,
                   # Add the setting for the truncation multiple.
                   appconfig.get_sprt_truncation_multiple())
    # If both or neither of results and parameter id were given, do the next line.
    if (req.results is None) == (req.param_id is None):
        # Refuse because exactly one is needed.
        raise InvalidInput("give either results or param_id with window")
    # If results were sent in the request, do the next line.
    if req.results is not None:
        # Evaluate the plan on those results and return it.
        return Outcome({**await _run(sp.sprt_evaluate, d, req.results), "source": "request", "ordered_by": None}, "calc")
    # If there is no window, do the next line.
    if req.window is None:
        # Refuse because a window is needed with a parameter id.
        raise InvalidInput("window is required with param_id")
    # If the parameter does not exist, do the next line.
    if (await repo.fetch_parameter(req.param_id)).row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(req.param_id)
    # Load the inspections in the window.
    res = await repo.fetch_inspections(req.param_id, _n(req.window.from_), _n(req.window.to))
    # Put them in the true inspection order, with ties broken by id.
    f = res.frame.sort_values(["INSPECTED_AT", "INSPECTION_ID"], kind="stable")          # true inspection order, ties by INSPECTION_ID
    # If any inspection is not a single item with a 0 or 1 result, do the next line.
    if (f["SAMPLE_SIZE"] != 1).any() or not f["DEFECTIVES"].isin([0, 1]).all():
        # Refuse because the plan needs one item per inspection.
        raise InvalidInput("the sequential plan needs one item per inspection with a 0 / 1 result (SAMPLE_SIZE = 1, DEFECTIVES 0 or 1)")
    # Evaluate the plan on the inspections and return it.
    return Outcome({**await _run(sp.sprt_evaluate, d, [int(v) for v in f["DEFECTIVES"]]), "source": "inspections", "ordered_by": "INSPECTED_AT, INSPECTION_ID"}, res.query_id)


# Define the function that fits a Weibull model; it waits for the calculation.
async def weibull_fit(req) -> Outcome:
    # If both or neither of failures and observations were given, do the next line.
    if (req.failures is None) == (req.observations is None):
        # Refuse because exactly one is needed.
        raise InvalidInput("give either failures (with suspensions) or observations with a status for every time")
    # If observations were given, do the next lines.
    if req.observations is not None:
        # Collect the times of the failed items.
        failures = [o.time for o in req.observations if o.status == "failed"]
        # Collect the times of the items still running (suspended).
        suspensions = [o.time for o in req.observations if o.status == "suspended"]
    # Otherwise use the failures and suspensions given.
    else:
        # Take them from the request.
        failures, suspensions = req.failures, req.suspensions
    # the search can take a while: the process pool when it runs, the thread pool otherwise
    # Start a block that catches bad input.
    try:
        # Run the slow search, in a process pool when it is available.
        r = await executor.run_auto(sp.weibull_reliability, failures, suspensions, heavy=True)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Return the result; "calc" shows no database query was used.
    return Outcome(r, "calc")


# Define the function that calculates reliability of a machine; it waits for the database.
async def reliability(machine_id, t_from, t_to) -> Outcome:
    # Read the reliability settings.
    cfg = appconfig.get_reliability_config()
    # Get the function that tidies event type names.
    norm = sg.normalise_event_type
    # Collect the names of failure events and planned stop events.
    fail_t, plan_t = {norm(t) for t in cfg["failure"]}, {norm(t) for t in cfg["planned"]}
    # Load the events of the machine in the window.
    res = await repo.fetch_events(machine_id, t_from, t_to)
    # Take the table of events.
    ev = res.frame
    # Read the start and end of the window as proper times.
    lo, hi = pd.Timestamp(t_from), pd.Timestamp(t_to)
    # Start empty lists of failures and planned stops, and note that no event is open.
    fails, planned, open_event = [], [], False
    # Start the counts of events and intervals at zero.
    n_events, n_intervals = 0, 0
    # Go through each event with its type, start and end.
    for et, s, e in zip(ev["EVENT_TYPE"], pd.to_datetime(ev["STARTED_AT"]), pd.to_datetime(ev["ENDED_AT"])):
        # If the event has no start time, do the next line.
        if pd.isna(s):
            # Skip it.
            continue
        # If the event has no type, do the next line.
        if et is None or pd.isna(et) or not str(et).strip():
            # Refuse because planned and unplanned stops cannot be told apart.
            raise InvalidInput("an event has no type: planned and unplanned stops cannot be told apart")
        # If the event ends before it starts, do the next line.
        if pd.notna(e) and e < s:
            # Refuse because the duration would be negative.
            raise InvalidInput("an event ends before it starts (negative duration)")
        # Use the end time, or the end of the window if the event is still open.
        end = e if pd.notna(e) else hi
        # If the event is still open and is a failure or a planned stop, do the next line.
        if pd.isna(e) and norm(et) in fail_t | plan_t:
            # Note that there is an open event.
            open_event = True
        # Cut the event to the window.
        iv = (max(s, lo), min(end, hi))
        # If nothing is left of it, do the next line.
        if iv[1] <= iv[0]:
            # Skip it.
            continue
        # If it is a planned stop, do the next lines.
        if norm(et) in plan_t:
            # Add it to the planned stops, in seconds.
            planned.append((iv[0].timestamp(), iv[1].timestamp()))
            # Count the event.
            n_events += 1
        # Otherwise, if it is a failure, do the next lines.
        elif norm(et) in fail_t:
            # Add it to the failures, in seconds.
            fails.append((iv[0].timestamp(), iv[1].timestamp()))
            # Count the event.
            n_events += 1
    # Merge overlapping planned stops.
    planned_m = sp.merge_intervals(planned)
    # Merge overlapping failures.
    fails_m = sp.merge_intervals(fails)
    # Count how many intervals were merged.
    n_merged = (len(planned) - len(planned_m)) + (len(fails) - len(fails_m))
    # downtime inside a planned stop is planned, not a failure
    # Define a helper that removes planned stop time from a failure interval.
    def minus_planned(iv):
        # Start with the whole interval.
        parts = [iv]
        # Go through each planned stop.
        for a, b in planned_m:
            # Start an empty list of remaining parts.
            nxt = []
            # Go through each remaining part.
            for x, y in parts:
                # If the planned stop does not touch this part, do the next line.
                if b <= x or a >= y:
                    # Keep the part as it is.
                    nxt.append((x, y))
                # Otherwise the planned stop overlaps it.
                else:
                    # If the part starts before the planned stop, do the next line.
                    if x < a:
                        # Keep the part before the planned stop.
                        nxt.append((x, a))
                    # If the part ends after the planned stop, do the next line.
                    if b < y:
                        # Keep the part after the planned stop.
                        nxt.append((b, y))
            # Use the remaining parts for the next planned stop.
            parts = nxt
        # Return the remaining parts.
        return parts
    # Collect the failure time that is not inside a planned stop.
    unplanned = [p for iv in fails_m for p in minus_planned(iv)]
    # Convert the micro stop limit from minutes to seconds.
    micro_s = cfg["micro"] * 60
    # Keep the real failures: long enough and with some unplanned time.
    real = [iv for iv in fails_m if (iv[1] - iv[0]) >= micro_s and sum(b - a for a, b in minus_planned(iv)) > 0]
    # Keep the micro stops: shorter than the limit.
    micro = [iv for iv in fails_m if (iv[1] - iv[0]) < micro_s]
    # One hour in seconds.
    H = 3600.0
    # Work out the scheduled time in hours.
    scheduled = (hi - lo).total_seconds() / H
    # Work out the planned stop time in hours.
    planned_h = sum(b - a for a, b in planned_m) / H
    # Work out the unplanned stop time in hours.
    unplanned_h = sum(b - a for a, b in unplanned) / H
    # Work out the operating time in hours, never below zero.
    operating = max(0.0, scheduled - planned_h - unplanned_h)
    # Work out the repair time in hours.
    repair = sum(b - a for iv in real for a, b in minus_planned(iv)) / H
    # Calculate the mean time between failures and the availability.
    r = await _run(sp.mtbf_and_availability, operating, len(real), repair)
    # Return the hours, the number of micro stops and the status of events.
    return Outcome({"scheduled_h": scheduled, "planned_down_h": planned_h, "unplanned_down_h": unplanned_h, "operating_h": operating, "micro_stops": len(micro),
                    # Add the open event flag, the event counts and the calculated numbers, with the query id.
                    "open_event": open_event, "n_events": n_events, "n_merged": n_merged, **r}, res.query_id)


# Define the function that calculates overall equipment effectiveness.
def oee(req) -> Outcome:
    # Start a block that catches bad input.
    try:
        # Calculate OEE from the rows and return it; "calc" shows no database query was used.
        return Outcome(sp.oee([r.model_dump() for r in req.rows]), "calc")
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define the function that calculates the cost of poor quality.
def copq(req) -> Outcome:
    # Start a block that catches bad input.
    try:
        # Calculate the cost from the entries and the sales, and whether appraisal counts.
        r = sp.cost_of_poor_quality([e.model_dump() for e in req.entries], req.sales, appconfig.get_copq_includes_appraisal(),
                                    # Pass the largest amount allowed.
                                    appconfig.get_number("COPQ_MAX_AMOUNT", sp.COPQ_DEFAULT_MAX_AMOUNT))
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Add a message when there are no cost entries.
    r["message"] = "No cost entries in this period" if r["empty"] else None
    # Return the result; "calc" shows no database query was used.
    return Outcome(r, "calc")


# Define a helper that drops responses that are not finite numbers.
def _drop_non_finite(rows):
    # Description text: it returns the clean rows and how many were dropped.
    """Non-finite responses are dropped and counted before the calculation; returns the cleaned rows and how many were dropped."""
    # Start an empty list and the counts at zero.
    out, n_bad, total = [], 0, 0
    # Go through each row of responses.
    for r in rows:
        # Keep only the finite values.
        keep = [v for v in r if math.isfinite(v)]
        # Count the dropped values.
        n_bad += len(r) - len(keep)
        # Count all values.
        total += len(r)
        # Add the clean row to the list.
        out.append(keep)
    # Return the clean rows, the dropped count and the total count.
    return out, n_bad, total


# Define the function that calculates the effects of a designed experiment.
def doe_effects(req) -> Outcome:
    # Drop the responses that are not finite numbers.
    resp, n_bad, total = _drop_non_finite(req.responses)
    # Build the counts of dropped values, if any were dropped.
    cnt = PrepareCounts(total, 0, n_bad, total - n_bad, 0, 0) if n_bad else None
    # Start a block that catches bad input.
    try:
        # Calculate the effects and return them with the counts.
        return Outcome(sp.factorial_effects(req.levels, resp, req.names, req.centre, req.alpha), "calc", cnt)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define the function that fits a response surface model.
def doe_rsm(req) -> Outcome:
    # Start a block that catches bad input.
    try:
        # Fit the model.
        r = sp.response_surface_model(req.x, req.y, req.centre, req.half_range)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Return the result; "calc" shows no database query was used.
    return Outcome(r, "calc")


# Define the function that calculates signal-to-noise effects.
def doe_sn(req) -> Outcome:
    # If the number of levels differs from the number of responses, do the next line.
    if len(req.levels) != len(req.responses):
        # Refuse because each run needs one row.
        raise InvalidInput("levels and responses need one row per run")
    # Start an empty list of runs.
    runs = []
    # Drop the responses that are not finite numbers.
    resp, n_bad, total = _drop_non_finite(req.responses)
    # Build the counts of dropped values, if any were dropped.
    cnt = PrepareCounts(total, 0, n_bad, total - n_bad, 0, 0) if n_bad else None
    # Start a block that catches bad input.
    try:
        # Go through each run.
        for i, ys in enumerate(resp):
            # If the run has no finite response, do the next line.
            if not ys:
                # Refuse and say which run is empty.
                raise InsufficientData(0, 1, f"run {i + 1} has no finite response")
            # Calculate the signal-to-noise ratio of this run.
            r = sp.taguchi_signal_to_noise_ratio(ys, req.type, req.target)
            # Copy the reason into a reason code field.
            r["reason_code"] = r.get("reason")
            # Add the run with its number.
            runs.append({"run_no": i + 1, **r})
        # Calculate the effects of the factors on the signal-to-noise ratios.
        eff = sp.signal_to_noise_effects(req.levels, [r["sn_db"] for r in runs], req.names)
    # If the calculation says the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Return the runs and the effects with the counts.
    return Outcome({"runs": runs, **eff}, "calc", cnt)
