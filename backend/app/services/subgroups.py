# Import the datetime type, used for the start and end of the time window.
from datetime import datetime
# Import Any, a type hint that means "any kind of value".
from typing import Any

# Import pandas, a library for working with tables of data.
import pandas as pd

# Import the executor that runs heavy calculations off the main thread.
from app import executor
# Import the database helper functions.
from app.db import repo
# Import the errors this file can raise.
from app.errors import ConstantsVersionNotFound, InvalidInput, ParameterNotFound, PreconditionFailed
# Import a helper that makes a chart description with no subgroup rule.
from app.services.basic_stats import _no_subgroups
# Import the result holder and helpers that load a chart and read its time values.
from app.services.charts import Outcome, _chart_or_404, _chart_type, _ts
# Import the function that loads the readings of a chart or parameter.
from app.services.measurements import load_measurements
# Import the basic statistics and the SPC constants.
from app.spc import basic_stats, constants
# Import the subgroup calculations under the short name "sg".
from app.spc import subgroups as sg


# Define the function that splits a parameter's readings into subgroups; it waits for the database.
async def subgroups_of_parameter(param_id: int, n: int, t_from: datetime, t_to: datetime,
                                 # It also receives the optional machine and product filters, and returns an Outcome.
                                 machine_id: Any, product_id: Any) -> Outcome:
    # If the subgroup size is less than 2, do the next line.
    if n < 2:
        # Refuse the request, because one reading alone is not a subgroup.
        raise InvalidInput("n must be at least 2: a single reading is not a subgroup (use the individuals chart, I-MR)")
    # If the parameter does not exist in the database, do the next line.
    if (await repo.fetch_parameter(param_id)).row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Load the readings in the time window, with no subgroup rule applied yet.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Take the table of readings out of the loaded result.
    frame = m.frame
    # Pull out three lists: the reading ids, the times and the values as decimal numbers.
    ids, times, values = frame["MEASUREMENT_ID"].tolist(), frame["MEASURED_AT"].tolist(), frame["VALUE"].to_numpy(dtype="float64")

    # If the source system already recorded a subgroup key for the readings, do the next line.
    if frame["SUBGROUP_KEY"].notna().any():                         # the source system recorded subgroups
        # Use those recorded subgroups; the work runs on a worker thread.
        result = await executor.run_light(sg.recorded_subgroups, ids, times, values, frame["SUBGROUP_KEY"].tolist())
    # Otherwise the subgroups must be made by counting readings.
    else:
        # Load the events (such as stoppages) of the machine in the same window.
        events = (await repo.fetch_events(machine_id, t_from, t_to)).frame
        # Collect the start times of the events that should start a new subgroup.
        breaks = [pd.Timestamp(s) for e, s in zip(events["EVENT_TYPE"], events["STARTED_AT"]) if sg.is_break_event(e) and pd.notna(s)]
        # Cut the readings into subgroups of size n, starting a new one at each break.
        result = await executor.run_light(sg.sequential_subgroups, ids, times, values, n, breaks)   # k = 0 -> 422
    # Return the subgroups and the summary numbers as an Outcome with the query id and counts.
    return Outcome(vars(result) | {"subgroups": [vars(s) for s in result.subgroups]}, m.query_ids[-1], m.counts)


# Define the function that returns subgroup statistics for a parameter; it waits for the database.
async def subgroup_stats_of_parameter(param_id: int, subgroup_size: int | None, subgroup_seconds: int | None,
                                      # It also receives the time window and the optional filters, and returns an Outcome.
                                      t_from: datetime, t_to: datetime, machine_id: Any, product_id: Any) -> Outcome:
    # Description text: subgroups come from SUBGROUP_ID when the data has it, otherwise from size or seconds.
    """Subgroups come from SUBGROUP_ID where the data has it, otherwise from exactly one of subgroup_size / subgroup_seconds."""
    # If both or neither of subgroup size and seconds were given, do the next line.
    if (subgroup_size is None) == (subgroup_seconds is None):
        # Refuse because exactly one of them is needed.
        raise InvalidInput("exactly one of subgroup_size or subgroup_seconds is required")
    # If the parameter does not exist, do the next line.
    if (await repo.fetch_parameter(param_id)).row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Start from a chart description with no subgroup rule.
    chart = _no_subgroups(param_id)
    # Set the subgroup mode to size or to time, depending on which one was given.
    chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                 # Also store the subgroup size and the subgroup seconds in the description.
                 SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    # Load the readings using that description.
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    # Take the table of readings out of the result.
    f = m.frame
    # Calculate the mean, range and standard deviation of each subgroup on a worker thread.
    r = await executor.run_light(sg.subgroup_mean_range_and_standard_deviation,      # no readings -> 422
                                 # Pass the values, the subgroup keys and the times to that calculation.
                                 f["VALUE"].to_numpy(dtype="float64"), f["SUBGROUP_KEY"].tolist(), f["MEASURED_AT"].tolist())
    # Return the subgroup points and whether the groups have different sizes.
    return Outcome({"points": [vars(p) for p in r.points], "has_unequal_n": r.has_unequal_n}, m.query_ids[-1], m.counts)


# Define the function that returns the centre lines of a chart; it waits for the database.
async def centre_lines_of_chart(chart_id: int) -> Outcome:
    # Description text: it uses the chart's baseline window and its own subgroup rule.
    """Centre lines over the chart's baseline subgroups: the BASELINE_FROM/BASELINE_TO window and the chart's own subgroup
    rule (CTRL_CHART_CONFIG). Readings are cleaned first (excluded / bad-quality / null readings are dropped), then grouped."""
    # Load the chart row, or fail with "not found".
    chart = (await _chart_or_404(chart_id)).row
    # Read the baseline start and end of the chart.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # If the chart has no baseline, do the next line.
    if b_from is None or b_to is None:
        # Refuse because the chart has no baseline window.
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    # Load the readings inside the baseline window.
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    # Take the table of readings out of the result.
    f = m.frame
    # Split the values into groups by their subgroup key.
    groups = basic_stats.split_by_key(f["VALUE"].to_numpy(dtype="float64"), f["SUBGROUP_KEY"].tolist())
    # Calculate the grand mean and the average spread of the groups on a worker thread.
    r = await executor.run_light(sg.grand_mean_and_average_spread, groups)             # k < 2 -> 422
    # Return the centre lines as an Outcome.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the function that returns the SPC constants for a subgroup size.
def constants_for(n: int, version: str | None) -> dict[str, Any]:
    # Description text: sizes outside 2 to 25 give a 400 error and an unknown version gives a 404.
    """All SPC constants for subgroup size n at full precision. n outside 2..25 -> 400; an unknown version -> 404."""
    # If the size is below the smallest size allowed, do the next line.
    if n < constants.N_MIN:
        # Refuse with a message that no range exists for this size.
        raise InvalidInput(f"n must be between {constants.N_MIN} and {constants.N_MAX}: no range exists for n = {n} "
                           # Add a hint that individuals charts use the moving range, which is size 2.
                           "(individuals charts use the moving range, which is n = 2)")
    # If the size is above the largest size allowed, do the next line.
    if n > constants.N_MAX:
        # Refuse with a message about the allowed range.
        raise InvalidInput(f"n must be between {constants.N_MIN} and {constants.N_MAX}: for subgroups larger than "
                           # Add a hint to use the S chart for larger subgroups.
                           f"{constants.N_MAX} use the S chart (S-based sigma)")
    # If a version was asked for and it is not the one in use, do the next line.
    if version is not None and version != constants.CONSTANTS_VERSION:
        # Refuse with a "version not found" error.
        raise ConstantsVersionNotFound(version, constants.CONSTANTS_VERSION)
    # Get the constants A2 and A3 for this size.
    a2, a3 = sg.a2_and_a3(n)
    # Get the factors D3 and D4 and whether the lower limit is clamped to zero.
    d3_factor, d4_factor, lcl_is_clamped = sg.d3_and_d4(n)
    # Get the factors B3 and B4 and whether the lower limit is clamped to zero.
    b3_factor, b4_factor, s_lcl_is_clamped = sg.b3_and_b4(n)
    # Start the dictionary that is returned.
    return {
        # Put in the size, the version and the constants d2, d3 and c4.
        "n": n, "version": constants.CONSTANTS_VERSION, "d2": sg.d2_n(n), "d3": sg.d3_n(n), "c4": sg.c4_n(n),
        # Put in A2, A3, D3, D4 and the clamp flag.
        "A2": a2, "A3": a3, "D3": d3_factor, "D4": d4_factor, "lcl_is_clamped": lcl_is_clamped,
        # Put in B3, B4, its clamp flag, E2 and the unused A2_median.
        "B3": b3_factor, "B4": b4_factor, "s_lcl_is_clamped": s_lcl_is_clamped, "E2": constants.E2(n), "A2_median": None,
    }


# Define the function that returns the c4 constant for any subgroup size.
def c4_for(n: int, version: str | None) -> dict[str, Any]:
    # Description text: it uses the log-gamma function, so there is no upper limit.
    """c4 for an arbitrary subgroup size n >= 2 (log-gamma, no upper limit). n < 2 -> 400; an unknown version -> 404."""
    # If the size is less than 2, do the next line.
    if n < 2:
        # Refuse because c4 needs at least two readings.
        raise InvalidInput(f"n must be an integer >= 2, got {n}: c4 needs at least two readings")
    # If a version was asked for and it is not the one in use, do the next line.
    if version is not None and version != constants.CONSTANTS_VERSION:
        # Refuse with a "version not found" error.
        raise ConstantsVersionNotFound(version, constants.CONSTANTS_VERSION)
    # Return the size, the version and the c4 value.
    return {"n": n, "version": constants.CONSTANTS_VERSION, "c4": sg.c4_n(n)}


# Define the function that estimates sigma for a parameter; it waits for the database.
async def sigma_of_parameter(param_id: int, method: str, subgroup_size: int | None, subgroup_seconds: int | None,
                             # It also receives the time window and the optional filters, and returns an Outcome.
                             t_from: datetime, t_to: datetime, machine_id: Any, product_id: Any) -> Outcome:
    # Description text: some methods need subgroups, the others use readings in time order.
    """rbar, sbar, pooled and all need exactly one of subgroup_size / subgroup_seconds (recorded SUBGROUP_ID is used where
    present); mr and overall use the readings in time order and need none."""
    # Work out whether the chosen method needs subgroups.
    needs_subgroups = method == "all" or method in sg.SIGMA_SUBGROUP_METHODS
    # If it does and not exactly one of size or seconds was given, do the next line.
    if needs_subgroups and (subgroup_size is None) == (subgroup_seconds is None):
        # Refuse with a message about which setting is missing.
        raise InvalidInput(f"method={method} needs exactly one of subgroup_size or subgroup_seconds")
    # If the parameter does not exist, do the next line.
    if (await repo.fetch_parameter(param_id)).row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Start from a chart description with no subgroup rule.
    chart = _no_subgroups(param_id)
    # If subgroups are needed, do the next lines.
    if needs_subgroups:
        # Set the subgroup mode to size or to time.
        chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                     # Store the subgroup size and seconds in the description.
                     SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    # Load the readings.
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    # Take the table of readings out of the result.
    f = m.frame
    # Get the values as decimal numbers.
    values = f["VALUE"].to_numpy(dtype="float64")
    # Split the values into groups if subgroups are needed, otherwise use nothing.
    groups = basic_stats.split_by_key(values, f["SUBGROUP_KEY"].tolist()) if needs_subgroups else None
    # Start a block that catches errors from the calculation.
    try:
        # Calculate the sigma estimates on a worker thread.
        r = await executor.run_light(sg.sigma_estimates, values, groups, method)          # no readings -> 422
    # If the method cannot be used with this data, catch that error.
    except sg.MethodNotApplicable as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Return the list of estimates and the overall-to-within ratio.
    return Outcome({"estimates": [vars(e) for e in r.estimates], "overall_over_within": r.overall_over_within},
                   # Also pass the query id and the counts to the Outcome.
                   m.query_ids[-1], m.counts)


# The share of excluded baseline readings above which the process is not shown to be stable.
PROCESS_NOT_STABLE_SHARE = 0.10      # more than this share of the baseline excluded: the process is not shown to be stable


# Define the function that calculates trial limits for a chart; it waits for the database.
async def trial_limits_of_chart(chart_id: int) -> Outcome:
    # Description text: it only reads, nothing is written; points with a documented cause are kept in the first pass.
    """Phase I trial limits for the chart's baseline window and chart type. Read-only: nothing is written. Points listed
    in CTRL_EXCLUSION with a non-empty REASON have a documented cause: they are kept in the first pass and excluded only
    if they fall beyond the limits (bad-quality and NULL readings are still dropped)."""
    # Load the chart row, or fail with "not found".
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type from its code.
    ctype = _chart_type(chart["CHART_TYPE"])
    # If this chart type has no limit formula, do the next line.
    if ctype.limits is None:
        # Refuse because trial limits are not available for this chart type.
        raise InvalidInput(f"Trial limits are not available for chart type {ctype.code}")
    # Read the baseline start and end of the chart.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # If the chart has no baseline, do the next line.
    if b_from is None or b_to is None:
        # Refuse because the chart has no baseline window.
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    # Load the baseline readings without removing excluded ones.
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), apply_exclusions=False)
    # Turn the readings into the points that the chart type plots.
    pts = ctype.plot_points(m.frame)
    # Load the exclusion reasons inside the baseline window.
    reasons = (await repo.select_exclusion_reasons(chart["PARAM_ID"], b_from.to_pydatetime(), b_to.to_pydatetime(), None, None)).frame
    # Collect the ids of readings that have a written reason.
    with_cause = {int(i) for i, r in zip(reasons["MEASUREMENT_ID"], reasons["REASON"]) if pd.notna(r) and str(r).strip()}
    # Mark each plotted point as having a documented cause or not.
    has_cause = [int(i) in with_cause for i in pts.point_ids]
    # Calculate the Phase I trial limits on a worker thread.
    r = await executor.run_light(sg.trial_limits_phase_i, pts.point_ids.tolist(), pts.values, has_cause, ctype.limits)
    # Turn the result into a dictionary and add the out-of-limit points as dictionaries.
    data = vars(r) | {"out_of_limit": [vars(o) for o in r.out_of_limit]}
    # Import the logic module only here, where it is needed.
    from app.spc import logic
    # Work out how many readings were really used.
    n_read = int(len(m.frame) - r.n_excluded * (len(m.frame) / max(1, len(pts.values))))
    # Add the "how much data" verdict and the point and reading counts.
    data |= logic.how_much_data_for_limits(int(r.n_used), n_read) | {"n_points": int(r.n_used), "n_readings": n_read}
    # Keep only the fields the caller needs, dropping the rest.
    data = {k: v for k, v in data.items() if k in ("pass_no", "cl", "ucl", "lcl", "sigma", "sigma_method", "n_used", "n_excluded", "out_of_limit", "baseline_status", "n_points",
                                                     # Add the remaining field names to that list.
                                                     "n_readings", "limit_status", "review_proposed")}
    # Start a block that catches errors in the resolution check.
    try:
        # Import the logic service only here, where it is needed.
        from app.services import logic as lsvc
        # Add a warning if the measurement resolution is not adequate, otherwise an empty list.
        data["warnings"] = ["MEASUREMENT_RESOLUTION"] if (await lsvc.resolution_check(chart_id)).data["status"] != "adequate" else []
    # If the check cannot be made for this chart type, catch the error.
    except Exception:           # noqa: BLE001  no resolution verdict for this chart type
        # Use an empty list of warnings.
        data["warnings"] = []
    # Count the points used plus the points excluded.
    total = int(r.n_used) + int(r.n_excluded)
    # If there are points and more than about 10 percent of them were excluded, do the next line.
    if total and r.n_excluded / total > PROCESS_NOT_STABLE_SHARE + 1e-12:     # more than about 10 % of the baseline had to go
        # Add a warning that the process is not stable.
        data["warnings"].append("PROCESS_NOT_STABLE")
    # Return the limits data as an Outcome.
    return Outcome(data, m.query_ids[-1], m.counts)
