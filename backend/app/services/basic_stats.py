# Import math for checks such as "is this number finite".
import math
# Import date and time types used for reading windows.
from datetime import datetime, timedelta, timezone
# Import Any so some inputs can hold any type.
from typing import Any

# Import numpy, the maths library for lists of numbers.
import numpy as np
# Import pandas, the table library used for readings and time stamps.
import pandas as pd

# Import the executor that runs calculations away from the main thread.
from app import executor
# Import repo, the helper that reads data from the database.
from app.db import repo
# Import the setting for how strongly readings may follow each other before a warning is given.
from app.appconfig import get_autocorr_r1_limit
# Import the custom errors this file raises when the request or data is wrong.
from app.errors import ChartNotFound, InsufficientData, InvalidInput, LimitsNotFound, ParameterNotFound, PreconditionFailed
# Import Outcome, the standard wrapper for a result sent back to the API.
from app.services.charts import Outcome
# Import the function that loads the readings of a parameter.
from app.services.measurements import load_measurements
# Import the basic statistics formulas.
from app.spc import basic_stats
# Import the check that tells whether an event splits the stream of readings.
from app.spc.subgroups import is_break_event

# Set the hint text shown when the result rests on a single reading.
SINGLE_READING_HINT = "single reading"


# Define a helper that builds a chart setting without subgroups.
def _no_subgroups(param_id: int) -> dict[str, Any]:
    # Explain in a note that basic statistics use raw readings, so no subgroups are needed.
    """Statistics over raw readings need no chart: subgroups are not used (mode 'column')."""
    # Return a small dictionary asking for the parameter with no subgroup size or time.
    return {"PARAM_ID": param_id, "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "SUBGROUP_SECONDS": None}


# Define the async function that calculates the mean of a parameter.
async def mean_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                            # These inputs choose the machine and product.
                            machine_id: Any = None, product_id: Any = None,
                            # This optional input is a target that replaces the stored one for this call only.
                            target_override: float | None = None) -> Outcome:
    # Explain in a note that the override is never stored.
    """target_override (per call, never stored) replaces the parameter's stored TARGET when given."""
    # Fetch the parameter row from the database.
    param = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if param is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the mean of the readings in the background.
    value = await executor.run_light(basic_stats.mean, m.frame["VALUE"].to_numpy(dtype="float64"))  # n = 0 -> 422
    # Check whether a target override was given.
    if target_override is not None:
        # If so, use it as the target.
        target = float(target_override)
    # Otherwise, use the stored target.
    else:
        # Take the stored target as a number, or None when there is none.
        target = None if param["TARGET"] is None else float(param["TARGET"])
    # Start building the result dictionary.
    data = {
        # Add the parameter ID.
        "param_id": param_id,
        # Add the unit of measure, or an empty text when there is none.
        "uom": param["UOM"] or "",
        # Add the number of readings used.
        "n": m.counts.n_used,
        # Add the mean.
        "mean": value,
        # Add the target.
        "target": target,
        # Add how far the mean is from the target, rounded to 6 decimals, or None without a target.
        "deviation_from_target": None if target is None else round(value - target, 6),
        # Add a hint when only one reading was used.
        "hint": SINGLE_READING_HINT if m.counts.n_used == 1 else None,
    }
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define the async function that calculates the median of a parameter.
async def median_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                              # These inputs choose the machine and product.
                              machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Take the values as a list of numbers.
    values = m.frame["VALUE"].to_numpy(dtype="float64")
    # Calculate the median in the background.
    med = await executor.run_light(basic_stats.median, values)   # n = 0 -> 422
    # Calculate the mean in the background too.
    mean_value = await executor.run_light(basic_stats.mean, values)
    # Build the result with the count, median and mean,
    data = {"n": m.counts.n_used, "median": med, "mean": mean_value,
            # and how far the mean is from the median,
            "mean_minus_median": round(mean_value - med, 6),
            # and whether the median had to be averaged from two middle readings.
            "is_interpolated": basic_stats.median_is_interpolated(values)}
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Set the hint shown when readings are continuous, so a mode has no meaning.
NO_RESOLUTION_HINT = "continuous data, mode not meaningful"       # RESOLUTION null, 0 or negative: exact values were grouped


# Define the async function that finds the mode (the most common value) of a parameter.
async def mode_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                            # These inputs choose the machine and product.
                            machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Fetch the parameter row from the database.
    param = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if param is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Read the resolution (smallest step) of the gauge, or None when there is none.
    resolution = None if param["RESOLUTION"] is None else float(param["RESOLUTION"])
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the mode in the background, grouping readings by the resolution.
    res = await executor.run_light(basic_stats.mode, m.frame["VALUE"].to_numpy(dtype="float64"), resolution)  # n = 0 -> 422
    # Build the result with the count, the modes, how often they occur and their share,
    data = {"n": res.n, "modes": res.modes, "mode_count": res.mode_count, "mode_share": res.mode_share,
            # the number of different values, whether there are several modes and which one to display,
            "n_distinct": res.n_distinct, "is_multimodal": res.is_multimodal, "display_mode": res.display_mode,
            # whether ties were cut, the tie rule and a hint when no resolution was applied.
            "ties_truncated": res.ties_truncated, "tie_rule": basic_stats.TIE_RULE, "hint": None if res.resolution_applied else NO_RESOLUTION_HINT}
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define the async function that calculates ranges, either over all readings or by subgroup.
async def range_of_parameter(param_id: int, by: str, subgroup_size: int | None, subgroup_seconds: int | None,
                             # These inputs set the window and choose the machine.
                             t_from: datetime, t_to: datetime, machine_id: Any = None,
                             # This input chooses the product.
                             product_id: Any = None) -> Outcome:
    # Explain in a note how subgroups are chosen.
    """by='all': one range over every reading. by='subgroup': subgroups come from SUBGROUP_ID where the data has
    it, otherwise from exactly one of subgroup_size / subgroup_seconds."""
    # Check whether subgroup mode was chosen without exactly one of size or seconds.
    if by == "subgroup" and (subgroup_size is None) == (subgroup_seconds is None):
        # If so, stop with an error asking for exactly one.
        raise InvalidInput("by=subgroup needs exactly one of subgroup_size or subgroup_seconds")
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Start from a chart setting without subgroups.
    chart = _no_subgroups(param_id)
    # Check whether subgrouping was requested.
    if by == "subgroup":
        # If so, set the subgroup mode to size or time,
        chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                     # and store the size and seconds.
                     SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    # Load the readings with that setting.
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    # Take the values as a list of numbers.
    values = m.frame["VALUE"].to_numpy(dtype="float64")

    # Check whether one range over all readings was requested.
    if by == "all":
        # Calculate the range of all readings in the background.
        g = await executor.run_light(basic_stats.range_stat, values)          # n < 2 -> 422
        # Wrap it in a result with no skipped readings.
        result = basic_stats.RangeResult([g], 0, None)
    # Otherwise, work out the range of each subgroup.
    else:
        # Calculate the ranges by subgroup in the background.
        result = await executor.run_light(basic_stats.ranges_by_subgroup, values, m.frame["SUBGROUP_KEY"].tolist())
        # Check whether no subgroup has at least 2 readings.
        if not result.groups:                                                  # nothing with n >= 2
            # Count how many readings each subgroup has.
            sizes = m.frame["SUBGROUP_KEY"].dropna().value_counts()
            # Stop with an insufficient data error showing the largest size found.
            raise InsufficientData(int(sizes.max()) if len(sizes) else 0, 2)
    # Check whether any subgroup is too big for the range to be a good measure.
    big = by == "subgroup" and any(g.n > basic_stats.RANGE_MAX_SUBGROUP for g in result.groups)
    # Build the result with each group's numbers and a flag when the range is not recommended,
    data = {"groups": [{**vars(g), "range_not_recommended": by == "subgroup" and g.n > basic_stats.RANGE_MAX_SUBGROUP}
                       # for every group.
                       for g in result.groups],
            # Add the number of skipped readings and a hint.
            "n_skipped": result.n_skipped, "hint": result.hint,
            # Add the flag for big subgroups and recommend the S statistic when needed, never switching silently.
            "range_not_recommended": big, "recommended_statistic": "S" if big else None}   # the statistic is never switched silently
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define the async function that calculates the variance of a parameter.
async def variance_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                # These inputs choose the machine and product.
                                machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Fetch the parameter row from the database.
    param = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if param is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the sample variance in the background.
    variance = await executor.run_light(basic_stats.sample_variance, m.frame["VALUE"].to_numpy(dtype="float64"))  # n < 2 -> 422
    # Count the readings used.
    n = m.counts.n_used
    # Check whether the variance overflowed to a non-finite number.
    overflow = not math.isfinite(variance)                       # readings near 1e154 and above: the square overflows
    # Build the result with the count, degrees of freedom and variance (adding 0.0 so -0.0 is never shown),
    data = {"n": n, "df": n - 1, "variance": None if overflow else variance + 0.0,   # + 0.0: never report -0.0
            # a reason code when it overflowed and the squared unit of measure.
            "reason_code": "OVERFLOW" if overflow else None, "uom_squared": basic_stats.square_unit(param["UOM"])}
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define a helper that turns a value into a float, or None when it is missing.
def _opt_float(v: Any) -> float | None:
    # Return None for a missing value, otherwise the value as a float.
    return None if v is None else float(v)


# Define the async function that calculates the standard deviation of a parameter.
async def stddev_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                              # These inputs choose the machine and product and whether to include the unbiased version.
                              machine_id: Any = None, product_id: Any = None, include_unbiased: bool = False) -> Outcome:
    # Fetch the parameter row from the database.
    param = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if param is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Read the lower and upper specification limits as numbers or None.
    lsl, usl = _opt_float(param["LSL"]), _opt_float(param["USL"])
    # Check that two limits on a two-sided spec are finite and in the right order.
    if lsl is not None and usl is not None and not param["IS_ONE_SIDED"] and not (math.isfinite(lsl) and math.isfinite(usl) and lsl < usl):
        # If not, stop with an error saying the lower limit must be below the upper limit.
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "LSL must be below USL on the parameter", lsl=lsl, usl=usl)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Run the standard deviation summary in the background,
    r = await executor.run_light(                                       # n < 2 -> 422
        # giving it the values,
        basic_stats.standard_deviation_summary, m.frame["VALUE"].to_numpy(dtype="float64"),
        # the limits and whether the spec is one-sided.
        lsl, usl, param["IS_ONE_SIDED"],
    )
    # Copy the result into a dictionary.
    data = vars(r).copy()
    # Check whether the unbiased version was not asked for.
    if not include_unbiased:
        # If so, remove it so the two conventions are not mixed.
        data.pop("unbiased")                                            # absent unless asked for: no mixing of the two conventions
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define the async function that calculates the population variance of a parameter.
async def population_variance_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                           # These inputs choose the machine and product.
                                           machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the population variance and standard deviation in the background,
    r = await executor.run_light(basic_stats.population_variance_and_standard_deviation,
                                 # using the values as a list of numbers.
                                 m.frame["VALUE"].to_numpy(dtype="float64"))      # n = 0 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates the standard error of the mean.
async def sem_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                           # These inputs choose the machine and product.
                           machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the standard error in the background, using the values
    r = await executor.run_light(basic_stats.standard_error_of_the_mean,
                                 # and the setting for how related the readings may be.
                                 m.frame["VALUE"].to_numpy(dtype="float64"), get_autocorr_r1_limit())      # n < 2 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates the coefficient of variation.
async def cv_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                          # These inputs choose the machine and product.
                          machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Fetch the parameter row from the database.
    param = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if param is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the coefficient of variation in the background, using the values,
    r = await executor.run_light(basic_stats.coefficient_of_variation, m.frame["VALUE"].to_numpy(dtype="float64"),
                                 # the gauge resolution and the unit of measure.
                                 _opt_float(param["RESOLUTION"]), param["UOM"])      # n < 2 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates the skewness (how lopsided the data is).
async def skewness_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                # These inputs choose the machine and product.
                                machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the skewness in the background.
    r = await executor.run_light(basic_stats.skewness, m.frame["VALUE"].to_numpy(dtype="float64"))   # n < 3 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates the kurtosis (how heavy the tails are).
async def kurtosis_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                # These inputs choose the machine and product.
                                machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the excess kurtosis in the background.
    r = await executor.run_light(basic_stats.excess_kurtosis, m.frame["VALUE"].to_numpy(dtype="float64"))   # n < 4 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates percentiles of a parameter.
async def percentile_of_parameter(param_id: int, ps: list[float], t_from: datetime, t_to: datetime,
                                  # These inputs choose the machine and product.
                                  machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the percentiles in the background.
    r = await executor.run_light(basic_stats.percentile, m.frame["VALUE"].to_numpy(dtype="float64"), ps)   # n < 2 -> 422
    # Return the count, method and values with the query ID and counts.
    return Outcome({"n": r.n, "method": r.method, "values": [vars(v) for v in r.values]}, m.query_ids[-1], m.counts)


# Define the async function that calculates quartiles and the interquartile range.
async def quartiles_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                 # These inputs choose the machine and product.
                                 machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the quartiles in the background.
    r = await executor.run_light(basic_stats.quartiles_and_iqr, m.frame["VALUE"].to_numpy(dtype="float64"))  # n < 4 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates the median absolute deviation.
async def mad_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                           # These inputs choose the machine and product.
                           machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the median absolute deviation in the background,
    r = await executor.run_light(basic_stats.median_absolute_deviation_mad,
                                 # using the values as a list of numbers.
                                 m.frame["VALUE"].to_numpy(dtype="float64"))      # n < 4 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define a helper that reads the centre line and sigma of a chart's frozen limits.
async def _baseline_reference(chart_id: int | None, param_id: int, t_to: datetime) -> tuple[float, float]:
    # Explain in a note which limit row is chosen: the one valid at the end of the window.
    """(CL, SIGMA) of the chart's frozen limit row whose validity period [VALID_FROM, VALID_TO) contains the window end."""
    # Check whether no chart ID was given.
    if chart_id is None:
        # If so, stop with an error because baseline mode needs a chart.
        raise InvalidInput("mode=baseline needs chart_id")
    # Fetch the chart row.
    chart = (await repo.fetch_chart(chart_id)).row
    # Check whether the chart is missing or belongs to a different parameter.
    if chart is None or int(chart["PARAM_ID"]) != param_id:
        # If so, stop with a chart not found error.
        raise ChartNotFound(chart_id)
    # Fetch the limit rows valid at the end of the window.
    rows = (await repo.fetch_limits(chart_id, t_to, t_to + timedelta(microseconds=1))).frame
    # Check whether there are none.
    if len(rows) == 0:
        # If so, stop with a limits not found error.
        raise LimitsNotFound(f"Chart {chart_id} has no frozen limit row valid at {t_to.isoformat()}")
    # Take the latest limit row.
    row = rows.iloc[-1]                                      # ordered by VALID_FROM, LIMIT_ID: the latest one
    # Check whether its centre line or sigma is missing or not a number.
    if row["CL"] is None or row["SIGMA"] is None or row["CL"] != row["CL"] or row["SIGMA"] != row["SIGMA"]:
        # If so, stop with a limits not found error.
        raise LimitsNotFound(f"The frozen limit row {int(row['LIMIT_ID'])} has no CL or SIGMA")
    # Return the centre line and sigma as numbers.
    return float(row["CL"]), float(row["SIGMA"])


# Set the hint shown for descriptive Z scores, which must not be used for outlier tests.
DESCRIPTIVE_Z_HINT = "not valid for outlier testing"


# Define the async function that calculates Z scores (distance from the centre in sigmas).
async def zscores_of_parameter(param_id: int, mode: str, chart_id: int | None, t_from: datetime, t_to: datetime,
                               # These inputs choose the machine and product.
                               machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # In baseline mode, read the centre line and sigma from the chart's frozen limits.
    ref = await _baseline_reference(chart_id, param_id, t_to) if mode == "baseline" else None
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Take the values as a list of numbers.
    values = m.frame["VALUE"].to_numpy(dtype="float64")
    # Check whether the descriptive mode was chosen.
    if mode == "descriptive":
        # If so, use the mean and standard deviation of the readings themselves.
        mean_value, sigma = await executor.run_light(basic_stats.descriptive_reference, values)   # n < 2 -> 422
    # Otherwise, use the baseline values.
    else:
        # Check whether there are no readings.
        if len(values) == 0:
            # If so, stop with an insufficient data error.
            raise InsufficientData(0, 1)
        # Use the centre line and sigma from the baseline.
        mean_value, sigma = ref
    # Calculate the Z score of each reading in the background.
    zs = await executor.run_light(basic_stats.z_score, values, mean_value, sigma)
    # If no Z scores could be calculated, use None for each reading.
    zs = zs if zs is not None else [None] * len(values)
    # Build a list of points with the measurement ID, time, value and Z score,
    points = [{"measurement_id": int(i), "measured_at": t.to_pydatetime(), "value": float(v), "z": z}
              # pairing every reading with its Z score.
              for i, t, v, z in zip(m.frame["MEASUREMENT_ID"], m.frame["MEASURED_AT"], values, zs)]
    # Build the result with the mode, mean, sigma and points,
    data = {"mode": mode, "mean": mean_value, "sigma": sigma, "points": points,
            # a reason code when sigma is zero,
            "reason_code": "ZERO_VARIANCE" if sigma == 0.0 else None,
            # and a hint when the mode is descriptive.
            "hint": DESCRIPTIVE_Z_HINT if mode == "descriptive" else None}
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define the async function that calculates the moving range of a parameter.
async def moving_range_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                    # These inputs choose the machine and product.
                                    machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings as one stream ordered by time and then by ID.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)  # one stream, ordered by time, then id
    # Start with no segments.
    segments = None
    # Check whether there are any readings.
    if len(m.frame):
        # If so, fetch the events of the machine in the window.
        ev = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        # Collect the times of events that split the stream, such as a changeover.
        breaks = sorted(pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if is_break_event(e) and pd.notna(st))
        # If there are any such events, do the next lines.
        if breaks:                                                  # a changeover / tool change splits the stream: no MR across it
            # Convert the reading times to date and time numbers.
            times = pd.to_datetime(m.frame["MEASURED_AT"]).to_numpy(dtype="datetime64[ns]")
            # Work out which segment each reading falls into.
            segments = np.searchsorted(np.array([b.to_datetime64() for b in breaks], dtype="datetime64[ns]"), times, side="right")
    # Calculate the moving range in the background, not crossing between segments.
    r = await executor.run_light(basic_stats.moving_range, m.frame["VALUE"].to_numpy(dtype="float64"), segments)   # n < 2 -> 422
    # Build a list of points with the measurement ID, time and moving range,
    points = [{"measurement_id": int(i), "measured_at": t.to_pydatetime(), "mr": mr}
              # pairing every reading with its moving range.
              for i, t, mr in zip(m.frame["MEASUREMENT_ID"], m.frame["MEASURED_AT"], r.mr)]
    # Build the result with the counts, the average moving range, sigma, the points and a hint,
    data = {"n": r.n, "n_mr": r.n_mr, "mr_bar": r.mr_bar, "sigma_mr": r.sigma_mr, "points": points, "hint": r.hint,
            # and the number of gaps.
            "n_gaps": r.n_gaps}
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define the async function that calculates the pooled standard deviation of subgroups.
async def pooled_of_parameter(param_id: int, subgroup_size: int | None, subgroup_seconds: int | None,
                              # These inputs set the subgroup size or seconds, and the window.
                              t_from: datetime, t_to: datetime, machine_id: Any = None,
                              # This input chooses the product.
                              product_id: Any = None) -> Outcome:
    # Explain in a note how subgroups are chosen.
    """Subgroups come from SUBGROUP_ID where the data has it, otherwise from exactly one of subgroup_size / subgroup_seconds."""
    # Check whether not exactly one of size or seconds was given.
    if (subgroup_size is None) == (subgroup_seconds is None):
        # If so, stop with an error asking for exactly one.
        raise InvalidInput("exactly one of subgroup_size or subgroup_seconds is required")
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Start from a chart setting without subgroups.
    chart = _no_subgroups(param_id)
    # Set the subgroup mode to size or time,
    chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                 # and store the size and seconds.
                 SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    # Load the readings with that setting.
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    # Split the values into one list per subgroup.
    groups = basic_stats.split_by_key(m.frame["VALUE"].to_numpy(dtype="float64"), m.frame["SUBGROUP_KEY"].tolist())
    # Calculate the pooled standard deviation in the background.
    r = await executor.run_light(basic_stats.pooled_standard_deviation, groups)       # nu = 0 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates the grand mean of subgroups.
async def grand_mean_of_parameter(param_id: int, subgroup_size: int | None, subgroup_seconds: int | None,
                                  # These inputs set the subgroup size or seconds, and the window.
                                  t_from: datetime, t_to: datetime, machine_id: Any = None,
                                  # This input chooses the product.
                                  product_id: Any = None) -> Outcome:
    # Explain in a note how subgroups are chosen.
    """Subgroups come from SUBGROUP_ID where the data has it, otherwise from exactly one of subgroup_size / subgroup_seconds."""
    # Check whether not exactly one of size or seconds was given.
    if (subgroup_size is None) == (subgroup_seconds is None):
        # If so, stop with an error asking for exactly one.
        raise InvalidInput("exactly one of subgroup_size or subgroup_seconds is required")
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Start from a chart setting without subgroups.
    chart = _no_subgroups(param_id)
    # Set the subgroup mode to size or time,
    chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                 # and store the size and seconds.
                 SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    # Load the readings with that setting.
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    # Split the values into one list per subgroup.
    groups = basic_stats.split_by_key(m.frame["VALUE"].to_numpy(dtype="float64"), m.frame["SUBGROUP_KEY"].tolist())
    # Calculate the weighted grand mean in the background.
    r = await executor.run_light(basic_stats.weighted_grand_mean, groups)           # n_total = 0 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates a confidence interval for the mean.
async def mean_ci_of_parameter(param_id: int, confidence: float, t_from: datetime, t_to: datetime,
                               # These inputs choose the machine and product.
                               machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Fetch the parameter row from the database.
    param = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if param is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Read the target as a number, or None.
    target = _opt_float(param["TARGET"])
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the confidence interval in the background,
    r = await executor.run_light(basic_stats.confidence_interval_for_the_mean,
                                 # using the values, the confidence level and the target,
                                 m.frame["VALUE"].to_numpy(dtype="float64"), confidence, target,
                                 # and the setting for how related the readings may be.
                                 get_autocorr_r1_limit())    # n < 2 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates a confidence interval for the standard deviation.
async def sigma_ci_of_parameter(param_id: int, confidence: float, t_from: datetime, t_to: datetime,
                                # These inputs choose the machine and product.
                                machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the confidence interval in the background,
    r = await executor.run_light(basic_stats.confidence_interval_for_the_standard_deviation,
                                 # using the values and the confidence level.
                                 m.frame["VALUE"].to_numpy(dtype="float64"), confidence)       # n < 2 -> 422
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates a tolerance interval, the range that covers a share of all items.
async def tolerance_interval_of_parameter(param_id: int, coverage: float, confidence: float, method: str,
                                          # These inputs set the window and choose the machine.
                                          t_from: datetime, t_to: datetime, machine_id: Any = None,
                                          # This input chooses the product.
                                          product_id: Any = None) -> Outcome:
    # Fetch the parameter row from the database.
    param = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if param is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Read the lower and upper specification limits as numbers or None.
    lsl, usl = _opt_float(param["LSL"]), _opt_float(param["USL"])
    # Check that two limits on a two-sided spec are finite and in the right order.
    if lsl is not None and usl is not None and not param["IS_ONE_SIDED"] and not (math.isfinite(lsl) and math.isfinite(usl) and lsl < usl):
        # If not, stop with an error saying the lower limit must be below the upper limit.
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "LSL must be below USL on the parameter", lsl=lsl, usl=usl)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Take the values as a list of numbers.
    values = m.frame["VALUE"].to_numpy(dtype="float64")
    # Decide whether the slow exact method is needed.
    heavy = method in ("exact", "auto") and len(values) < basic_stats.TOL_EXACT_BELOW_N or method == "exact"   # the exact integration is the slow part
    # Run the tolerance interval calculation in the background or the process pool,
    r = await executor.run_auto(                                                # n < 5 -> 422
        # using the values, coverage, confidence, method and limits,
        basic_stats.tolerance_interval, values, coverage, confidence, method, lsl, usl, param["IS_ONE_SIDED"],
        # and say whether the work is heavy.
        heavy=heavy,
    )
    # Return the result with the query ID and counts.
    return Outcome(vars(r), m.query_ids[-1], m.counts)


# Define the async function that calculates a prediction interval for the next reading.
async def prediction_interval_of_parameter(param_id: int, confidence: float, t_from: datetime, t_to: datetime,
                                           # These inputs choose the machine and product.
                                           machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Fetch the parameter row from the database.
    param = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if param is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Run the prediction interval calculation in the background,
    r = await executor.run_light(                                               # n < 2 -> 422
        # using the values and the confidence level,
        basic_stats.prediction_interval, m.frame["VALUE"].to_numpy(dtype="float64"), confidence,
        # and the limits and whether the spec is one-sided.
        _opt_float(param["LSL"]), _opt_float(param["USL"]), param["IS_ONE_SIDED"],
    )
    # Import the logic service here to avoid a circular import.
    from app.services import logic as lsvc                                       # lazy: that module imports the chart services
    # Check whether the process was stable in this window.
    stab = await lsvc.stability_gate(param_id, t_from, t_to)
    # Copy the result into a dictionary.
    data = vars(r).copy()
    # Add the stability status, because the band only forecasts a stable process.
    data["stability_gate"] = stab["stability"]                                   # unless 'stable' the band is not a forecast
    # Add the full stability result,
    data["stability_result"] = {"stability": stab["stability"], "stability_ok": stab["stability_ok"],
                                # with the number of signals and their IDs,
                                "n_signals": stab["n_signals"], "signal_ids": stab["signal_ids"],
                                # and the capability flag.
                                "capability_flag": stab["capability_flag"]}
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define the async function that builds a run chart of a parameter.
async def run_chart_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                 # These inputs choose the machine and product.
                                 machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Explain in a note which readings are used and that they are in time order.
    """Run chart of the window's readings (standard fetch: bad quality, NULL and excluded readings dropped), in time order."""
    # Import the run chart calculation.
    from app.spc.charts_variables import run_chart
    # Check whether the parameter does not exist.
    if (await repo.fetch_parameter(param_id)).row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Calculate the run chart in the background.
    r = await executor.run_light(run_chart, m.frame["VALUE"].to_numpy(dtype="float64"))       # no readings -> 422
    # Build a list of points with the measurement ID, time, value and side of the median,
    points = [{"measurement_id": int(i), "t": t.to_pydatetime(), "value": float(v), "side": int(sd)}
              # pairing every reading with its side.
              for i, t, v, sd in zip(m.frame["MEASUREMENT_ID"], m.frame["MEASURED_AT"], m.frame["VALUE"], r.sides)]
    # Build the result with the points, median and the counts above, below and on the median,
    data = {"points": points, "median": r.median, "n_above": r.n_above, "n_below": r.n_below, "n_on_median": r.n_on_median,
            # the runs, expected runs, longest run, Z value and p-value,
            "runs": r.runs, "expected_runs": r.expected_runs, "longest_run": r.longest_run, "z": r.z, "p_value": r.p_value,
            # and the method, verdict and verdict reasons.
            "p_method": r.p_method, "verdict": r.verdict, "verdict_reason": r.verdict_reason, "verdict_reason_code": r.verdict_reason_code}
    # Return the result with the query ID and counts.
    return Outcome(data, m.query_ids[-1], m.counts)


# Define the async function that checks gauge stability using the readings of the window.
async def gauge_stability_of_parameter(param_id: int, t_from: datetime, t_to: datetime, machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Explain in a note that the readings are treated as repeated readings of one master part and nothing is saved.
    """Gauge stability of the readings in the window, READ ONLY: the readings are treated as repeated readings of ONE master part over time, with the parameter's
    TARGET as the master's reference value when it has one. Same calculation as the stability of a stored gauge study (spc.msa.gauge_stability)."""
    # Import the measurement system calculations.
    from app.spc import msa as msa_spc
    # Fetch the parameter row from the database.
    row = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if row is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Read the target, which serves as the master's reference value.
    target = row.get("TARGET")
    # Use the target as a number, or None when it is missing.
    reference = None if target is None or pd.isna(target) else float(target)
    # Start a try block because the calculation may reject the data.
    try:
        # Calculate the gauge stability in the background.
        out = await executor.run_light(msa_spc.gauge_stability, m.frame["VALUE"].to_numpy(dtype="float64"), reference)
    # Catch a ValueError raised by the maths code.
    except ValueError as e:
        # Turn it into the app's invalid input error with the same message.
        raise InvalidInput(str(e)) from None
    # Return the result with the reading times, the query ID and counts.
    return Outcome({**out, "times": [t.to_pydatetime() for t in m.frame["MEASURED_AT"]]}, m.query_ids[-1], m.counts)


# Define a helper that checks a specification limit.
def _spec_limit(v, name):
    # Explain in a note what is allowed: a missing value stays missing and a number must be finite.
    """A specification limit: None / NULL stays None, a number must be finite; NaN or text raises 400."""
    # Check whether the value is missing.
    if v is None or (not isinstance(v, str) and pd.isna(v) and not isinstance(v, float)):
        # If so, return None.
        return None
    # Start a try block to convert the value to a number.
    try:
        # Convert the value to a float.
        f = float(v)
    # Catch a value that is not a number or not convertible.
    except (TypeError, ValueError):
        # Stop with an error saying the limit is not a number.
        raise InvalidInput(f"{name} is not a number: {v!r}") from None
    # Check whether the number is not-a-number or infinite.
    if math.isnan(f) or math.isinf(f):
        # If so, stop with an error saying it must be finite.
        raise InvalidInput(f"{name} must be a finite number")
    # Return the limit as a number.
    return f


# Define the async function that builds a pre-control chart (green, yellow and red zones).
async def pre_control_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                   # These inputs choose the machine and product.
                                   machine_id: Any = None, product_id: Any = None) -> Outcome:
    # Explain in a note that decisions are worked out per call and not saved.
    """Pre-control (stoplight) chart of the window's readings against the parameter's specification limits. Decisions are
    computed per call; they are not written to CTRL_SIGNAL (POST .../pre-control/log writes the pre-control decision log)."""
    # Evaluate the window and return only the result, not the rows.
    return (await _pre_control_eval(param_id, t_from, t_to, machine_id, product_id))[0]


# Define the helper that evaluates the pre-control chart and returns the result and the decision rows.
async def _pre_control_eval(param_id: int, t_from: datetime, t_to: datetime, machine_id: Any, product_id: Any) -> tuple[Outcome, list[dict]]:
    # Import the precondition error.
    from app.errors import PreconditionFailed
    # Import the pre-control calculation.
    from app.spc.charts_variables import pre_control_chart
    # Fetch the parameter row from the database.
    prm = (await repo.fetch_parameter(param_id)).row
    # Check whether the parameter does not exist.
    if prm is None:
        # If so, stop with a parameter not found error.
        raise ParameterNotFound(param_id)
    # Read the lower limit, upper limit and target as checked numbers.
    lsl, usl, target = _spec_limit(prm.get("LSL"), "LSL"), _spec_limit(prm.get("USL"), "USL"), _spec_limit(prm.get("TARGET"), "TARGET")
    # Read whether the spec is one-sided, treating a missing value as False.
    one_sided = bool(prm.get("IS_ONE_SIDED")) if prm.get("IS_ONE_SIDED") is not None and not pd.isna(prm.get("IS_ONE_SIDED")) else False
    # Check whether both limits exist but are in the wrong order.
    if lsl is not None and usl is not None and not lsl < usl:
        # If so, stop with an error.
        raise InvalidInput("LSL must be below USL")                      # also covers T = USL - LSL not being positive
    # Check whether a limit is missing.
    if lsl is None or usl is None:
        # Check whether both limits are missing.
        if lsl is None and usl is None:
            # If so, stop with an error because pre-control needs a specification.
            raise PreconditionFailed("SPEC_REQUIRED", "Pre-control needs both LSL and USL, or a one-sided specification with one limit and the TARGET")
        # Check whether the spec is not marked one-sided.
        if not one_sided:
            # If so, stop with an error asking for both limits or a one-sided spec.
            raise PreconditionFailed("SPEC_REQUIRED", "Pre-control needs both LSL and USL, or a one-sided specification (IS_ONE_SIDED) with one limit and the TARGET")
        # Check whether the target is missing.
        if target is None:
            # If so, stop with an error because a one-sided chart needs the target.
            raise PreconditionFailed("TARGET_MISSING", "A one-sided pre-control chart needs the parameter's TARGET: its single line sits halfway between target and limit")
    # Load the readings for the window, machine and product.
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    # Renumber the rows of the readings table.
    f = m.frame.reset_index(drop=True)
    # Start with no segments.
    segments = None
    # Check whether there are any readings.
    if len(f):
        # Import the check for events that split the stream.
        from app.spc.subgroups import is_break_event
        # Fetch the events of the machine in the window.
        ev = (await repo.fetch_events(f["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        # Collect the times of events that split the stream.
        breaks = sorted(pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if is_break_event(e) and pd.notna(st))
        # If there are any such events, do the next lines.
        if breaks:
            # Work out which segment each reading falls into,
            segments = np.searchsorted(np.array([b.to_datetime64() for b in breaks], dtype="datetime64[ns]"),
                                       # using the reading times.
                                       pd.to_datetime(f["MEASURED_AT"]).to_numpy(dtype="datetime64[ns]"), side="right")
    # Calculate the pre-control chart in the background.
    r = await executor.run_light(pre_control_chart, f["VALUE"].to_numpy(dtype="float64"), lsl, usl, target, segments)
    # Build a list of points with the measurement ID, time,
    points = [{"measurement_id": int(f["MEASUREMENT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i].to_pydatetime(),
               # value, colour and side, for every reading.
               "value": float(f["VALUE"].iloc[i]), "colour": r.colours[i], "side": r.sides[i]} for i in range(len(f))]
    # Build a list of decisions with a number, time and decision,
    decisions = [{"subgroup_id": n, "t": f["MEASURED_AT"].iloc[i].to_pydatetime(), "decision": d, "_i": i}
                 # for every decision made.
                 for n, (i, d) in enumerate(r.decisions, start=1)]
    # Build the result with the limits, the zone lines and whether it is one-sided,
    data = {"lsl": r.lsl, "usl": r.usl, "pc_low": r.pc_low, "pc_high": r.pc_high, "one_sided": r.one_sided,
            # the label "not a control chart", the points and the decisions without the helper index.
            "label": "not a control chart", "points": points, "decisions": [{k: v for k, v in d.items() if k != "_i"} for d in decisions]}
    # Build the rows to be logged, with the measurement ID, time, colour and decision.
    rows = [{"measurement_id": points[d["_i"]]["measurement_id"], "t": d["t"], "colour": points[d["_i"]]["colour"], "decision": d["decision"]} for d in decisions]
    # Return the result and the rows.
    return Outcome(data, m.query_ids[-1], m.counts), rows


# Define the async function that evaluates the window and logs the decisions.
async def log_pre_control_decisions(param_id: int, t_from: datetime, t_to: datetime, machine_id: Any, product_id: Any, user: str) -> Outcome:
    # Explain in a note that decisions go to the pre-control log and never to the signals table.
    """Evaluate the window and write its decisions to the pre-control decision log (CTRL_PRECONTROL_DECISION), never to CTRL_SIGNAL."""
    # Evaluate the window and keep both the result and the rows.
    out, rows = await _pre_control_eval(param_id, t_from, t_to, machine_id, product_id)
    # Insert the decision rows into the pre-control log with the user and the current time.
    res = await repo.insert_precontrol_decisions(param_id, rows, user, datetime.now(timezone.utc))
    # Return the result with the number logged and the query ID.
    return Outcome({**out.data, "n_logged": len(rows)}, res.query_id, out.counts)
