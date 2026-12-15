# Import numpy, a library for number calculations.
import numpy as np
# Import pandas, a library for working with tables of data.
import pandas as pd

# Import the executor that runs heavy calculations off the main thread.
from app import executor
# Import the database helper functions.
from app.db import repo
# Import the errors this file can raise.
from app.errors import InvalidInput, ParameterNotFound, PreconditionFailed, ZeroVariance
# Import the result holder and helpers that read a chart and its design settings.
from app.services.charts import Outcome, _chart_or_404, _chart_type, _cusum_design, _ewma_design, _ts
# Import the function that loads the readings of a chart.
from app.services.measurements import load_measurements
# Import the run length calculations under the short name "rl".
from app.spc import run_length as rl

# Import the datetime type, used for the two extreme dates below.
from datetime import datetime

# Two extreme dates, the year 1900 and the year 9999, meaning "any time".
_WIDE_FROM, _WIDE_TO = datetime(1900, 1, 1), datetime(9999, 12, 31)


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


# Define the function that finds the usual time gap between a chart's points; it waits for the database.
async def _observed_interval(chart) -> tuple[float | None, bool | None, dict]:
    # Description text: it returns the median gap, whether the gaps vary, and checks of the baseline data.
    """Median gap between plotted points (subgroups or readings) of the chart's baseline, whether the spacing varies (CV > 0.5), and the baseline
    checks behind the 'independent normal data' assumption (lag-1 autocorrelation, Shapiro-Wilk)."""
    # Start the extra checks as empty.
    extra = {"cv": None, "autocorrelated": None, "non_normal": None}
    # Read the baseline start and end of the chart.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # If the chart has no baseline, do the next line.
    if b_from is None or b_to is None:
        # Return nothing for the gap and the variation, and the empty checks.
        return None, None, extra
    # Load the readings inside the baseline.
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    # Take the table of readings out of the result.
    f = m.frame
    # Get the values as numbers, or an empty list if there is no VALUE column.
    v = f["VALUE"].to_numpy(dtype="float64") if "VALUE" in f else np.array([])
    # If there are at least 12 values and they are not all equal, do the next lines.
    if len(v) >= 12 and np.ptp(v) > 0:
        # Subtract the mean from every value.
        d = v - v.mean()
        # Mark the data as autocorrelated if the lag-1 autocorrelation is above 0.5.
        extra["autocorrelated"] = bool(abs(float(np.sum(d[:-1] * d[1:]) / np.sum(d * d))) > 0.5)
    # If there are 8 to 5000 values that are not all equal, do the next lines.
    if 8 <= len(v) <= 5000 and np.ptp(v) > 0:
        # Import the statistics tools here, where they are needed.
        from scipy import stats as _st
        # Mark the data as non-normal if the Shapiro-Wilk p value is below 0.01.
        extra["non_normal"] = bool(_st.shapiro(v).pvalue < 0.01)
    # If there are fewer than 3 readings, do the next line.
    if len(f) < 3:
        # Return nothing for the gap and the variation, and the checks so far.
        return None, None, extra
    # Use the subgroup key to group the readings, if there is one.
    key = f["SUBGROUP_KEY"] if "SUBGROUP_KEY" in f and f["SUBGROUP_KEY"].notna().any() else None
    # Turn the reading times into proper date and time values.
    t = pd.to_datetime(f["MEASURED_AT"])
    # Take the latest time of each subgroup, or all times, in time order.
    times = t.groupby(key).max().sort_values() if key is not None else t.sort_values()
    # Work out the gaps between neighbouring times, in seconds.
    gaps = np.diff(times.to_numpy().astype("datetime64[s]").astype("int64")).astype(float)
    # Keep only the gaps above zero.
    gaps = gaps[gaps > 0]
    # If there are fewer than 2 gaps, do the next line.
    if len(gaps) < 2:
        # Return nothing for the gap and the variation, and the checks so far.
        return None, None, extra
    # Store the variation of the gaps (standard deviation divided by mean).
    extra["cv"] = float(gaps.std() / gaps.mean())
    # Store the 90th percentile of the gaps.
    extra["p90"] = float(np.percentile(gaps, 90))
    # Return the median gap, whether the variation is above 0.5, and the checks.
    return float(np.median(gaps)), bool(extra["cv"] > 0.5), extra


# Define the function that calculates the average run length of a chart; it waits for the database.
async def chart_arl(chart_id, shift, interval_seconds, rate_per_hour, rules) -> Outcome:
    # Load the chart row, or fail with "not found".
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type from its code.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Read the subgroup size of the chart.
    n = chart.get("SUBGROUP_SIZE")
    # Use 1 if there is no size or the chart has no subgroups.
    n = 1 if n is None or pd.isna(n) or not ctype.subgroup_chart else int(n)
    # Declare that the variable d is a dictionary.
    d: dict
    # If this is an EWMA chart, do the next lines.
    if ctype.ewma:
        # Read the EWMA weight and the limit width.
        lam, L = _ewma_design(chart)
        # Calculate the average run length in control and after the shift.
        arl0, arl = await _run(rl.ewma_arl, lam, L, 0.0), await _run(rl.ewma_arl, lam, L, float(shift))
        # Build the result with the design, the run length and empty fields.
        r = {"design": {"family": "ewma", "lambda": lam, "L": L}, "arl": arl, "sdrl": None, "median_run_length": None, "false_alarm_prob_per_point": None,
             # Add the remaining empty fields and the method name.
             "detect_prob_per_point": None, "detect_within": None, "method": "markov"}
    # If this is a CUSUM chart, do the next lines.
    elif ctype.cusum:
        # Read the CUSUM reference value and the decision limit.
        k, h = _cusum_design(chart)
        # Calculate the average run length in control and after the shift.
        arl0, arl = await _run(rl.cusum_arl, k, h, 0.0), await _run(rl.cusum_arl, k, h, float(shift))
        # Build the result with the design, the run length and empty fields.
        r = {"design": {"family": "cusum", "k": k, "h": h}, "arl": arl, "sdrl": None, "median_run_length": None, "false_alarm_prob_per_point": None,
             # Add the remaining empty fields and the method name.
             "detect_prob_per_point": None, "detect_within": None, "method": "markov"}
    # If several rules were asked for, do the next lines.
    elif rules:
        # Work out the shift in sigma units for the subgroup mean.
        z = float(shift) * np.sqrt(n)
        # Calculate the run length of the rules together at that shift.
        c = await _run(rl.combined_false_alarm_rate_of_several_rules, rules, z)
        # Calculate the in-control run length of the rules together.
        arl0 = (await _run(rl.combined_false_alarm_rate_of_several_rules, rules, 0.0))["arl"]
        # Build the result with the design, the run length and the spread.
        r = {"design": {"family": "shewhart", "n": n, "L": 3.0, "rules": c["rules"]}, "arl": c["arl"], "sdrl": c["sdrl"], "median_run_length": None,
             # Add the false alarm chance (only when there is no shift) and the remaining fields.
             "false_alarm_prob_per_point": 1 / arl0 if shift == 0 else None, "detect_prob_per_point": None, "detect_within": None, "method": "markov"}
    # Otherwise use the simple limit rule.
    else:
        # Calculate the in-control run length for limits of 3 sigma.
        a0 = await _run(rl.average_run_length_in_control, 3.0)
        # Calculate the run length after the shift.
        a1 = await _run(rl.average_run_length_after_a_shift, float(shift), n, 3.0)
        # Remember the in-control run length.
        arl0 = a0["arl"]
        # Build the result with the design, the run length and the spread.
        r = {"design": {"family": "shewhart", "n": n, "L": 3.0, "rules": ["beyond_limit"]}, "arl": a1["arl"], "sdrl": a1["sdrl"],
             # Add the median and the false alarm chance.
             "median_run_length": a1["median_run_length"], "false_alarm_prob_per_point": a0["false_alarm_prob_per_point"],
             # Add the detection chances and the method name.
             "detect_prob_per_point": a1["detect_prob_per_point"], "detect_within": a1["detect_within"], "method": "closed_form"}
    # Start with no gap, no variation and empty checks.
    obs, varies, extra = (None, None, {"cv": None, "autocorrelated": None, "non_normal": None})
    # Start with no source for the gap.
    src = None
    # If the user gave a sampling interval, do the next lines.
    if interval_seconds is not None:
        # Use that interval and call it "configured".
        obs, src = interval_seconds, "configured"
        # Still look at the data for the checks.
        _, _, extra = await _observed_interval(chart)
    # Otherwise the gap must be taken from the data.
    else:
        # Read the gap, the variation and the checks from the data.
        obs, varies, extra = await _observed_interval(chart)
        # Call the source "observed" if a gap was found.
        src = "observed" if obs is not None else None
    # Start the time-to-signal results as empty.
    ats = {"ats_seconds": None, "ats_human": None, "units_at_risk": None}
    # Start the points per day and the false alarms per month as empty.
    ppd = month = None
    # If there is a usable interval, do the next lines.
    if obs:
        # Calculate the average time to signal.
        a = rl.average_time_to_signal(r["arl"], obs, rate_per_hour)
        # Keep only the fields that were asked for.
        ats = {k_: a[k_] for k_ in ats}
        # Work out the points per day.
        ppd = 86400.0 / obs
        # Work out the expected false alarms per month.
        month = ppd * 30 / arl0
    # Load the saved limits of the chart.
    lim = await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)
    # Start the list of warnings; if there are no saved limits, say the in-control run length can vary.
    caveats = ["TRIAL_LIMITS_REALISED_ARL0_VARIES"] if len(lim.frame) == 0 else []
    # Always say that independent normal data is assumed.
    caveats.append("INDEPENDENT_NORMAL_DATA_ASSUMED")
    # If the interval varies, do the next line.
    if varies:
        # Add a warning that the interval varies.
        caveats.append("INTERVAL_VARIES")
    # If the data is autocorrelated or not normal, do the next line.
    if extra["autocorrelated"] or extra["non_normal"]:
        # Add a warning that the result does not apply.
        caveats.append("NOT_APPLICABLE_AUTOCORRELATED_OR_NON_NORMAL_DATA")
    # If there are no saved limits and rules were asked for, do the next line.
    if len(lim.frame) == 0 and rules:
        # Add a warning that the real in-control run length is lower.
        caveats.append("ESTIMATED_LIMITS_REALISED_ARL0_LOWER")
    # Write a note when the interval varies.
    note = "the sampling interval varies: the median interval is used, the spread (CV) is returned" if varies else None
    # Return the result with the shift, the run length, the points per day and the false alarms.
    return Outcome({**r, "interval_cv": extra["cv"], "interval_note": note, "shift": shift, "arl0": arl0, "points_per_day": ppd, "expected_false_alarms_per_month": month, **ats, "interval_seconds": obs,
                    # Add the interval source, the variation and the warnings, with the query id.
                    "interval_source": src, "interval_varies": varies, "caveats": caveats}, lim.query_id)


# Define a helper that finds the sigma saved with the chart's limits; it waits for the database.
async def _chart_sigma(chart_id):
    # Load the chart row, or fail with "not found".
    chart = (await _chart_or_404(chart_id)).row
    # Load the saved limits of the chart.
    lim = (await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)).frame
    # If there are no limits or the last sigma is missing, do the next line.
    if len(lim) == 0 or pd.isna(lim["SIGMA"].iloc[-1]):
        # Refuse because the chart has no frozen sigma.
        raise PreconditionFailed("LIMITS_NOT_FROZEN", "The chart has no frozen sigma to convert a shift in units")
    # Return the last saved sigma.
    return float(lim["SIGMA"].iloc[-1])


# Define the function that turns the requested shift into sigma units; it waits for the database.
async def delta_of(req) -> float:
    # If both or neither of the shift in sigma and in units were given, do the next line.
    if (req.shift_sigma is None) == (req.shift_units is None):
        # Refuse because exactly one is needed.
        raise InvalidInput("give exactly one of shift_sigma or shift_units")
    # If the shift was given in sigma, do the next line.
    if req.shift_sigma is not None:
        # Return it as it is.
        return float(req.shift_sigma)
    # Take the sigma from the request, or from the chart's saved limits.
    sigma = req.sigma if req.sigma is not None else (await _chart_sigma(req.chart_id) if req.chart_id is not None else None)
    # If there is no sigma, do the next line.
    if sigma is None:
        # Refuse because a sigma is needed.
        raise InvalidInput("shift_units needs sigma or a chart with a frozen sigma")
    # If the sigma is zero, do the next line.
    if sigma == 0:
        # Refuse because a shift cannot be converted with zero sigma.
        raise ZeroVariance("sigma is 0: a shift in parameter units cannot be converted to sigmas")
    # Return the shift in units divided by sigma.
    return float(req.shift_units) / sigma


# Define the function that calculates the run length for a what-if request.
def calc_arl(req) -> Outcome:
    # Start a block that catches bad input.
    try:
        # If the chart family is Shewhart or X-bar, do the next lines.
        if req.chart_family in ("shewhart", "xbar"):
            # Use the subgroup size for X-bar, otherwise 1.
            n = req.n if req.chart_family == "xbar" else 1
            # If rules were asked for, do the next lines.
            if req.rules:
                # Calculate the run length of the rules together at the shift.
                c = rl.combined_false_alarm_rate_of_several_rules(req.rules, req.shift * n ** 0.5)
                # Build the result from it.
                r = {"arl": c["arl"], "sdrl": c["sdrl"], "median_run_length": None, "detect_prob_per_point": None, "detect_within": None, "method": "markov"}
            # Otherwise use the simple limit rule.
            else:
                # Calculate the run length after the shift.
                a = rl.average_run_length_after_a_shift(req.shift, n, req.L)
                # Pick the wanted fields from it and name the method.
                r = {k: a[k] for k in ("arl", "sdrl", "median_run_length", "detect_prob_per_point", "detect_within")} | {"method": "closed_form"}
        # Otherwise, if the family is EWMA, do the next lines.
        elif req.chart_family == "ewma":
            # If the EWMA weight is missing, do the next line.
            if req.lambda_ is None:
                # Raise an error saying lambda is needed.
                raise ValueError("an EWMA what-if needs lambda")
            # Calculate the EWMA run length and build the result.
            r = {"arl": rl.ewma_arl(req.lambda_, req.L, req.shift), "sdrl": None, "median_run_length": None, "detect_prob_per_point": None,
                 # Add the remaining empty fields and the method name.
                 "detect_within": None, "method": "markov"}
        # Otherwise the family is CUSUM.
        else:
            # If the reference value or the decision limit is missing, do the next line.
            if req.k is None or req.h is None:
                # Raise an error saying k and h are needed.
                raise ValueError("a CUSUM what-if needs k and h")
            # Calculate the CUSUM run length and build the result.
            r = {"arl": rl.cusum_arl(req.k, req.h, req.shift), "sdrl": None, "median_run_length": None, "detect_prob_per_point": None,
                 # Add the remaining empty fields and the method name.
                 "detect_within": None, "method": "markov"}
    # If any calculation said the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None
    # Return the result with the chart family and the shift; "calc" shows no database query was used.
    return Outcome({**r, "chart_family": req.chart_family, "shift": req.shift}, "calc")


# Define the function that calculates the power of an X-bar chart; it waits for the calculation.
async def xbar_power(req) -> Outcome:
    # Calculate the chance that an X-bar chart detects the shift and return it.
    return Outcome(await _run(rl.chance_an_x_bar_chart_detects_a_shift, req.n, await delta_of(req), req.L), "calc")


# Define the function that calculates the average time to signal.
def ats(req) -> Outcome:
    # Start a block that catches bad input.
    try:
        # Calculate the time to signal and return it.
        return Outcome(rl.average_time_to_signal(req.arl, req.interval, req.rate, req.fraction_nonconforming), "calc")
    # If the error is already an "invalid input" error, catch it.
    except InvalidInput:
        # Pass it on unchanged.
        raise
    # If any calculation said the input is wrong, catch that error.
    except ValueError as e:
        # Turn it into a clear "invalid input" answer.
        raise InvalidInput(str(e)) from None


# Define the function that calculates the subgroup size needed; it waits for the calculation.
async def subgroup_size(req) -> Outcome:
    # Description text: it returns the size needed, a table of sizes and the sheet's recommendation.
    """n required, the sensitivity table (the sizes around n_required plus the usual 1 ... 25) and the sheet's recommendation."""
    # Import the SPC logic tools here, where they are needed.
    from app.spc import logic
    # Work out the shift in sigma units.
    delta = await delta_of(req)
    # Calculate the sample size needed to detect the shift.
    out = await _run(rl.sample_size_to_detect_a_shift, delta, req.power, req.L, req.within_m)
    # Calculate the sheet's table and recommendation.
    sheet = await _run(logic.subgroup_size_and_sensitivity, delta, req.power, req.L)
    # Merge the two tables, by subgroup size.
    rows = {r["n"]: r for r in out["table"]} | {r["n"]: r for r in sheet["table"]}
    # Put the merged table in order of size.
    out["table"] = [rows[k] for k in sorted(rows)]
    # Add the sheet's recommendation.
    out["recommendation"] = sheet["recommendation"]
    # Start an empty list of warnings.
    out["warnings"] = []
    # If a chart was given, check its time span.
    if req.chart_id is not None:                         # a subgroup that cannot be collected inside the chart's time span is no longer rational
        # Load the chart row, or fail with "not found".
        chart = (await _chart_or_404(req.chart_id)).row
        # Read the time span of a subgroup from the chart.
        span = chart.get("SUBGROUP_SECONDS")
        # If the span exists and is a real number, do the next lines.
        if span is not None and span == span:
            # Find the usual gap between the chart's points.
            gap, _, _ = await _observed_interval(chart)
            # If the points needed cannot be collected within the span, do the next line.
            if gap and out["n_required"] * gap > float(span):
                # Add a warning that the subgroup is too big for the time window.
                out["warnings"].append("SUBGROUP_LARGER_THAN_TIME_WINDOW_NOT_RATIONAL")
    # Return the result; "calc" shows no database query was used.
    return Outcome(out, "calc")


# Define the function that calculates the run length of several rules together.
async def rule_arl(rules, shift, method="markov", n_runs=200000) -> Outcome:
    # Calculate it with the Markov method.
    c = await _run(rl.combined_false_alarm_rate_of_several_rules, rules, shift)
    # Add the warnings about estimated limits and the normal data assumption.
    c["caveats"] = ["ESTIMATED_LIMITS_REALISED_ARL0_LOWER", "INDEPENDENT_NORMAL_DATA_ASSUMED"]
    # If a simulation was asked for, do the next lines.
    if method == "simulation":
        # Run the simulation with a fixed random seed.
        s = await _run(rl.simulate_arl, rules, shift, n_runs, rl.SIM_SEED)
        # Replace the numbers with the simulation results.
        c.update(arl=s["arl"], se=s["se"], method="simulation", n_runs=s["n_runs"], seed=s["seed"], arl0=s["arl"] if shift == 0 else None, sdrl=c["sdrl"])
    # Return the result with the list of supported rules.
    return Outcome({**c, "supported_rules": sorted(rl.RULES)}, "calc")
