# Import the datetime type, used for the time window.
from datetime import datetime

# Import numpy, a library for number calculations.
import numpy as np
# Import pandas, a library for working with tables of data.
import pandas as pd

# Import the executor that runs heavy calculations off the main thread.
from app import executor
# Import the database helper functions.
from app.db import repo
# Import the errors this file can raise.
from app.errors import InsufficientData, InvalidInput, ParameterNotFound
# Import a helper that makes a chart description with no subgroup rule.
from app.services.basic_stats import _no_subgroups
# Import helpers that read a number and a parameter's settings.
from app.services.capability import _num, _parameter
# Import the result holder used by the services.
from app.services.charts import Outcome
# Import the function that loads the readings.
from app.services.measurements import load_measurements
# Import the capability calculations under the short name "cap".
from app.spc import capability as cap
# Import the distribution check calculations under the short name "dc".
from app.spc import distribution_checks as dc
# Import the subgroup calculations under the short name "sg".
from app.spc import subgroups as sg


# Define a helper that loads the readings of a parameter, in time order.
async def _frame(param_id, t_from, t_to, machine_id=None, product_id=None):
    # If the parameter does not exist, do the next line.
    if (await repo.fetch_parameter(param_id)).row is None:
        # Refuse with a "parameter not found" error.
        raise ParameterNotFound(param_id)
    # Load the readings in the window with the optional filters.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Sort the readings by time and id so the order is always the same.
    f = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable").reset_index(drop=True)
    # Return the loaded result and the sorted table.
    return m, f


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


# Define a helper that gets the values as decimal numbers.
def _vals(f):
    # Return the VALUE column as a list of numbers.
    return f["VALUE"].to_numpy(dtype="float64")


# Define the function that builds a histogram.
async def histogram(param_id, t_from, t_to, machine_id, product_id, bins) -> Outcome:
    # Read the parameter's settings, such as its specification limits.
    spec = await _parameter(param_id)
    # Load the parameter row.
    row = (await repo.fetch_parameter(param_id)).row
    # Read the resolution (smallest step) of the measurement.
    res = _num(row.get("RESOLUTION"))
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Get the values as numbers.
    x = _vals(f)
    # If there are fewer than 2 readings, do the next line.
    if len(x) < 2:
        # Refuse because there is not enough data.
        raise InsufficientData(len(x), 2)
    # Calculate the histogram bins, using the automatic rule or the number given.
    h = await _run(dc.histogram_bins, x, "auto" if bins == "auto" else int(bins), res)
    # Calculate the overall sigma.
    so, _ = cap.overall_sigma(x)
    # Start a block that catches too little data.
    try:
        # Calculate the within sigma.
        sw = cap.within_sigma(x, None).sigma
    # If there is too little data for it, catch that error.
    except InsufficientData:
        # Use no within sigma.
        sw = None
    # Calculate the mean of the values.
    mean = float(x.mean())
    # Collect the edges of the bins from their lower and upper values.
    edges = [b["lo"] for b in h["bins"]] + [h["bins"][-1]["hi"]]
    # Calculate the normal curve to draw over the histogram.
    nc = dc.normal_curve_on_a_histogram(edges, len(x), mean, so, sw)
    # Go through each bin with its position.
    for i, b in enumerate(h["bins"]):
        # If the curve was calculated, do the next lines.
        if nc:
            # Store the expected count for this bin using the overall sigma.
            b["expected_overall"] = nc["expected_overall"][i]
            # Store the expected count using the within sigma, or None if there is none.
            b["expected_within"] = None if nc["expected_within"] is None else nc["expected_within"][i]
    # Add the specification limits, the target, the mean and the sigmas to the histogram.
    h.update(lsl=spec["lsl"], usl=spec["usl"], target=spec["target"], mean=mean, sigma_overall=so, sigma_within=sw,
             # Add the curve and the expected count outside the bins.
             curve=None if not nc else nc["curve"], expected_outside_bins=None if not nc else nc["expected_outside_bins_overall"])
    # Return the histogram as an Outcome.
    return Outcome(h, m.query_ids[-1], m.counts)


# Define the function that builds a box plot.
async def boxplot(param_id, t_from, t_to, machine_id, product_id, group_by) -> Outcome:
    # If the grouping is by shift or operator, do the next line.
    if group_by in ("shift", "operator"):
        # Refuse because the data has no such column.
        raise InvalidInput(f"group_by={group_by} is not available: the data has no {group_by} column")
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # If there are no readings, do the next line.
    if len(f) == 0:
        # Refuse because there is not enough data.
        raise InsufficientData(0, 1)
    # Make one group with all readings, or one group per machine.
    groups = [("all", f)] if group_by == "none" else [(str(k), g) for k, g in f.groupby(f["MACHINE_ID"].fillna("unknown"), sort=True)]
    # Start an empty list for the results.
    out = []
    # Go through each group.
    for key, g in groups:
        # Calculate the box plot values and the fences for the group.
        r = dc.box_plot_fences(_vals(g), [int(i) for i in g["MEASUREMENT_ID"]])
        # Add the group name and its numbers to the list.
        out.append({"key": key, **r})
    # Return the list of groups as an Outcome.
    return Outcome({"groups": out}, m.query_ids[-1], m.counts)


# The names of the normality tests that can be run.
NORMALITY_TESTS = ("shapiro", "anderson", "dagostino", "jarque_bera", "lilliefors", "ryan_joiner")


# Define the function that runs the normality tests.
async def normality(param_id, t_from, t_to, machine_id, product_id, tests) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Get the values as numbers.
    x = _vals(f)
    # Work out which tests to run: all of them, or the ones named in the list.
    want = list(NORMALITY_TESTS) if not tests else [t.strip() for t in tests.split(",") if t.strip()]
    # Find any names that are not known tests.
    bad = [t for t in want if t not in NORMALITY_TESTS]
    # If there are unknown names, do the next line.
    if bad:
        # Refuse and list the tests that can be used.
        raise InvalidInput(f"unknown tests {bad}; choose from {list(NORMALITY_TESTS)}")
    # Match each test name to the function that runs it.
    fn = {"shapiro": dc.shapiro_wilk_test, "anderson": dc.anderson_darling_test, "dagostino": dc.d_agostino_k2, "jarque_bera": dc.jarque_bera_test,
          # Add the remaining test names and functions to that list.
          "lilliefors": dc.lilliefors_test, "ryan_joiner": dc.ryan_joiner_test}
    # Start an empty list for the results.
    res = []
    # Go through each test to run.
    for t in want:
        # Start a block that catches too little data.
        try:
            # Run the test and add its result to the list.
            res.append(await _run(fn[t], x))
        # If there is too little data for this test, catch that error.
        except InsufficientData as e:
            # Add an empty result for this test and say why it was not valid.
            res.append({"name": {"shapiro": "shapiro_wilk", "anderson": "anderson_darling", "dagostino": "dagostino_k2"}.get(t, t), "statistic": None,
                        # Add the remaining fields of that empty result.
                        "p_value": None, "reject": False, "valid": False, "note": e.detail if hasattr(e, "detail") else str(e)})
    # For 3 to 19 readings, also run Shapiro-Wilk for the overall verdict if it was not asked for.
    need = [dc.shapiro_wilk_test(x)] if len(x) >= 3 and len(x) < 20 and "shapiro" not in want else []
    # For 20 or more readings, do the next line if Anderson-Darling was not asked for.
    if len(x) >= 20 and "anderson" not in want:
        # Also run Anderson-Darling for the overall verdict.
        need = [dc.anderson_darling_test(x)]
    # Work out the overall verdict from all the results.
    ov = dc.normality_overall(res + need, len(x))
    # Return the count, the test results, the verdict, and the skewness and kurtosis as an Outcome.
    return Outcome({"n": len(x), "tests": res, "overall": ov, **dc.skew_kurtosis(x)}, m.query_ids[-1], m.counts)


# Define the function that builds a probability plot.
async def probability_plot(param_id, t_from, t_to, machine_id, product_id, dist) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Calculate the probability plot for the chosen distribution and return it as an Outcome.
    return Outcome(await _run(dc.normal_probability_plot, _vals(f), dist), m.query_ids[-1], m.counts)


# Define the function that fits distributions to the readings.
async def distribution_fit(param_id, t_from, t_to, machine_id, product_id) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Compare the distributions with AIC and BIC and return the result as an Outcome.
    return Outcome(await _run(dc.aic_and_bic, _vals(f)), m.query_ids[-1], m.counts)


# Define the function that finds outliers with the modified z-score.
async def modified_z(param_id, t_from, t_to, machine_id, product_id, threshold) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Calculate the modified z-score of each reading.
    r = await _run(dc.modified_z_score, _vals(f), threshold, [int(i) for i in f["MEASUREMENT_ID"]])
    # Make a lookup from reading id to its time.
    at = dict(zip(f["MEASUREMENT_ID"].astype(int), f["MEASURED_AT"]))
    # Rewrite each point with its id, time, value, score and whether it is flagged.
    r["points"] = [{"measurement_id": p["id"], "measured_at": at[p["id"]], "value": p["value"], "m": p["m"], "flagged": p["flagged"]} for p in r["points"]]
    # Return the result as an Outcome.
    return Outcome(r, m.query_ids[-1], m.counts)


# Define the function that calculates the autocorrelation.
async def autocorrelation(param_id, t_from, t_to, machine_id, product_id, max_lag) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Calculate the autocorrelation for the lags asked for.
    r = await _run(dc.autocorrelation_function, _vals(f), max_lag, list(f["MEASURED_AT"]))
    # Start an empty list of notes.
    notes = []
    # If a significant trend was found, do the next line.
    if r["trend_detected"]:
        # Add a note that the trend makes the values too large.
        notes.append("a significant trend is present: r_k is inflated, remove the trend before judging autocorrelation")
    # If the readings were not taken at regular intervals, do the next line.
    if not r["sampling_regular"]:
        # Add a note that the intervals are irregular.
        notes.append("irregular sampling intervals: the result is flagged")
    # If the calculation gave its own note that is not in the list yet, do the next line.
    if r.get("note") and r["note"] not in notes:
        # Add that note.
        notes.append(r["note"])
    # Join the notes into one text, or None if there are none.
    r["note"] = "; ".join(notes) or None
    # Return the result as an Outcome.
    return Outcome(r, m.query_ids[-1], m.counts)


# Define the function that tests whether readings are independent.
async def independence(param_id, t_from, t_to, machine_id, product_id, lags, fitted_params) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Run the Ljung-Box test and return it as an Outcome.
    return Outcome(await _run(dc.ljung_box_test, _vals(f), lags, fitted_params), m.query_ids[-1], m.counts)


# Define the function that runs the runs test.
async def runs(param_id, t_from, t_to, machine_id, product_id) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Run the runs test and return it as an Outcome.
    return Outcome(await _run(dc.runs_test, _vals(f)), m.query_ids[-1], m.counts)


# Define the function that tests for a trend.
async def trend(param_id, t_from, t_to, machine_id, product_id, seasonal=False) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Get the values as numbers.
    x = _vals(f)
    # Start with no information about the days between readings.
    days = None
    # If there is more than one reading, do the next lines.
    if len(f) > 1:
        # Work out the time from the first to the last reading, in days.
        span = (f["MEASURED_AT"].iloc[-1] - f["MEASURED_AT"].iloc[0]).total_seconds() / 86400.0
        # Work out the average days between readings, or None if the time is zero.
        days = span / (len(f) - 1) if span > 0 else None
    # Run the Mann-Kendall trend test and return it as an Outcome.
    return Outcome(await _run(dc.mann_kendall_trend_test, x, days, 8, list(f["MEASURED_AT"]), seasonal), m.query_ids[-1], m.counts)


# A lookup from the friendly distribution names to the names the calculation uses.
KS_NAMES = {"normal": "norm", "lognormal": "lognorm", "weibull": "weibull_min", "gamma": "gamma", "exponential": "expon", "logistic": "logistic",
            # Add the remaining names to that lookup.
            "uniform": "uniform"}


# Define the function that runs the Kolmogorov-Smirnov test.
async def ks(req) -> Outcome:
    # Load the readings for the window in the request.
    m, f = await _frame(req.param_id, req.window.from_.replace(tzinfo=None), req.window.to.replace(tzinfo=None))
    # Convert the distribution name to the one the calculation uses.
    name = KS_NAMES.get(req.distribution, req.distribution)
    # Run the test and return it as an Outcome.
    return Outcome(await _run(dc.kolmogorov_smirnov, _vals(f), name, req.params, req.params_source), m.query_ids[-1], m.counts)


# Define the function that runs the Grubbs test for a request.
async def grubbs(req) -> Outcome:
    # Run the Grubbs test for the window in the request and return it.
    return await grubbs_for(req.param_id, req.window.from_.replace(tzinfo=None), req.window.to.replace(tzinfo=None), None, None, req.alpha, req.sides)


# Define the function that runs the Grubbs test for a parameter.
async def grubbs_for(param_id, t_from, t_to, machine_id, product_id, alpha, sides) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Run the Grubbs test with the reading ids.
    r = await _run(dc.grubbs_outlier_test, _vals(f), alpha, [int(i) for i in f["MEASUREMENT_ID"]], sides)
    # Read the suspect reading from the result.
    s = r["suspect"]
    # If there is a suspect, do the next line.
    if s is not None:
        # Replace it with its id, value and time.
        r["suspect"] = {"measurement_id": s["id"], "value": s["value"], "measured_at": f["MEASURED_AT"].iloc[s["index"]]}
    # Return the result as an Outcome.
    return Outcome(r, m.query_ids[-1], m.counts)


# Define the function that runs the Dixon test for a request.
async def dixon(req) -> Outcome:
    # If both or neither of the values and the parameter id were given, do the next line.
    if (req.values is None) == (req.param_id is None):
        # Refuse and say which one is needed.
        raise InvalidInput("give either values or param_id with window")
    # If numbers were sent in the request, do the next line.
    if req.values is not None:
        # Run the Dixon test on those numbers and return it as an Outcome.
        return Outcome(await _run(dc.dixon_s_q_test, req.values, req.alpha), "calc")
    # If a parameter id was given but no window, do the next line.
    if req.window is None:
        # Refuse because a window is needed with a parameter id.
        raise InvalidInput("window is required with param_id")
    # Run the Dixon test on the parameter's readings and return it.
    return await dixon_for(req.param_id, req.window.from_.replace(tzinfo=None), req.window.to.replace(tzinfo=None), None, None, req.alpha)


# Define the function that runs the Dixon test for a parameter.
async def dixon_for(param_id, t_from, t_to, machine_id, product_id, alpha) -> Outcome:
    # Load the readings.
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    # Run the Dixon test and return it as an Outcome.
    return Outcome(await _run(dc.dixon_s_q_test, _vals(f), alpha), m.query_ids[-1], m.counts)
