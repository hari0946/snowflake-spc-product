# Describe this file: the chart use-cases (create a chart, freeze limits, build the series), with database access here and the maths in app/spc.
"""Chart use-cases: create, Phase I freeze, series. Repository I/O here; maths in app/spc/."""
# Import json, to read and write JSON text.
import json
# Import dataclass, to make simple classes that only hold values.
from dataclasses import dataclass
# Import contextvars, to keep a value that belongs to one request only.
import contextvars
# Import datetime tools for dates and time zones.
from datetime import datetime, timezone
# Import Any, the type hint for "any kind of value".
from typing import Any

# Import numpy for fast number-array work.
import numpy as np
# Import pandas for tables and timestamps.
import pandas as pd

# Import the app settings and the executor that runs heavy work off the main thread.
from app import appconfig, executor
# Import the repository, the module that talks to the database.
from app.db import repo
# Import the error types this file raises.
from app.errors import SignalNotFound, ChartNotFound, InvalidInspection, MixedStreams, InsufficientData, InvalidInput, ParameterNotFound, PreconditionFailed, UnsupportedChartType, ZeroVariance
# Import the input model used to create a chart.
from app.models.charts import ChartCreateIn
# Import the helper that loads the readings of a chart.
from app.services.measurements import load_measurements
# Import the chart types, which hold the maths of each chart.
from app.spc import charts as chart_types
# Import the warning rules.
from app.spc import rules
# Import the version number of the SPC constants.
from app.spc.constants import CONSTANTS_VERSION
# Import the counts kept while readings are prepared.
from app.spc.prepare import PrepareCounts
# Import the helpers that build the series of each chart type.
from app.spc.series import SeriesLimit, assemble_mamr_series, assemble_ewma_pred_series, assemble_lj_series, assemble_trend_series, assemble_zone_series, assemble_mr_series, assemble_residual_series, assemble_s2_series, assemble_series, assemble_spread_series, signal_records, spread_gate

# List the allowed sources of a stored limit.
LIMIT_SOURCES = ("phase1", "standard_given", "acceptance")     # the only values of CTRL_LIMITS.LIMIT_SOURCE
# Name the source used for limits calculated from a baseline.
LIMIT_SOURCE_BASELINE = "phase1"
# Set a very early date, used to ask for "all time".
_WIDE_FROM = datetime(1900, 1, 1)
# Set a very late date, used to ask for "all time".
_WIDE_TO = datetime(9999, 12, 31)


# Make the next class a simple frozen (unchangeable) data holder.
@dataclass(frozen=True)
# Define the result that the use-cases return.
class Outcome:
    # Store the data to send back.
    data: Any
    # Store the id of the database query behind it.
    query_id: str
    # Store the counts of readings kept or dropped, if any.
    counts: PrepareCounts | None = None


# Define a helper that finds the chart type for a code.
def _chart_type(code: str) -> chart_types.ChartType:
    # Start a block to catch errors.
    try:
        # Return the chart type for the code.
        return chart_types.CHART_TYPES[code]
    # If the code is unknown, handle the error.
    except KeyError:
        # Stop with an error that lists the supported codes.
        raise UnsupportedChartType(f"chart_type {code!r} is not supported; expected one of {sorted(chart_types.CHART_TYPES)}")


# Hold the two settings of a "modified" chart for one request, with their defaults.
MOD_PARAMS: contextvars.ContextVar = contextvars.ContextVar("modified_params", default=(0.01, 0.00135))     # (delta, alpha) of a MODIFIED chart, set by the route


# Define an async helper that loads a chart or stops if it does not exist.
async def _chart_or_404(chart_id: int) -> repo.DictResult:
    # Fetch the chart from the database.
    res = await repo.fetch_chart(chart_id)
    # Check whether it was not found.
    if res.row is None:
        # If so, stop with a "chart not found" error.
        raise ChartNotFound(chart_id)
    # Check whether it is a modified chart, which needs the specification.
    if str(res.row.get("CHART_TYPE", "")).upper() == "MODIFIED":          # the modified limits need the specification of the parameter
        # If so, fetch the parameter, to read its specification.
        prm = (await repo.fetch_parameter(res.row["PARAM_ID"])).row or {}
        # Add the two settings to the chart row.
        res.row["_DELTA"], res.row["_ALPHA"] = MOD_PARAMS.get()
        # Add the upper and lower specification limits, or none if they are missing.
        res.row["_USL"], res.row["_LSL"] = (None if prm.get(k) is None or pd.isna(prm.get(k)) else float(prm[k]) for k in ("USL", "LSL"))
    # Return the chart.
    return res


# Define a helper that turns a value into a timestamp or none.
def _ts(v) -> pd.Timestamp | None:
    # Return none for a missing value, otherwise the timestamp.
    return None if v is None or pd.isna(v) else pd.Timestamp(v)


# Define an async function that creates a chart.
async def create_chart(body: ChartCreateIn) -> Outcome:
    # Check that the chart type is supported.
    _chart_type(body.chart_type)
    # Fetch the parameter of the chart.
    param = await repo.fetch_parameter(body.param_id)
    # Check whether it does not exist.
    if param.row is None:
        # If so, stop with a "parameter not found" error.
        raise ParameterNotFound(body.param_id)
    # Run the checks done when a chart is created.
    warnings = await _create_checks(body, _chart_type(body.chart_type))
    # Store the chart in the database.
    res = await repo.insert_chart(
        # Pass the parameter, the machine, the product, the type and the subgroup mode.
        param_id=body.param_id, machine_id=body.machine_id, product_id=body.product_id, chart_type=body.chart_type, subgroup_mode=body.subgroup_mode,
        # Pass the subgroup size and seconds and the rule set.
        subgroup_size=body.subgroup_size, subgroup_seconds=body.subgroup_seconds, rule_set=body.rule_set,
        # Pass the baseline times and lambda.
        baseline_from=body.baseline_from, baseline_to=body.baseline_to, lambda_=body.lambda_,
        # Pass the other chart settings.
        ewma_l=body.ewma_l, cusum_k=body.cusum_k, cusum_h=body.cusum_h,
    )
    # Return the new chart id, with warnings if there are any.
    return Outcome(res.chart_id, res.query_id) if not warnings else Outcome({"chart_id": res.chart_id, "warnings": warnings}, res.query_id)


# Define an async helper that checks the data before a chart is created.
async def _create_checks(body: ChartCreateIn, ctype) -> list[str]:
    # Describe the stream check and the subgroup warning.
    """Stream and subgrouping checks at creation (APP_CONFIG.STREAM_GUARDS, default on): several machines / products in the data and no explicit stream ->
    400 MIXED_STREAMS; an individuals chart (n = 1) although the data carry SUBGROUP_ID groups of n >= 2 -> warning NATURAL_SUBGROUPS_AVAILABLE."""
    # Check whether the stream guard is switched off.
    if not appconfig.get_flag("STREAM_GUARDS", True):
        # If so, return no warnings.
        return []
    # Use the baseline as the time range, or all time if there is none.
    t0, t1 = (body.baseline_from, body.baseline_to) if body.baseline_from is not None else (_WIDE_FROM, _WIDE_TO)
    # Fetch the readings in that range.
    rows = await repo.fetch_measurements(body.param_id, _naive_dt(t0), _naive_dt(t1), body.machine_id, body.product_id, appconfig.get_app_config().max_rows + 1)
    # Take the table of readings.
    f = rows.frame
    # Check whether there are no readings.
    if len(f) == 0:
        # If so, return no warnings.
        return []
    # Check whether several machines or products are mixed and none was chosen.
    if (body.machine_id is None and f["MACHINE_ID"].nunique(dropna=True) > 1) or (body.product_id is None and f["PRODUCT_ID"].nunique(dropna=True) > 1):
        # If so, stop and ask the user to choose the stream.
        raise MixedStreams("The data hold more than one machine / product: choose the stream with machine_id / product_id, or use a between / within or short-run chart")
    # Start an empty list of warnings.
    warnings = []
    # Check whether it is an individuals chart although the data has natural subgroups.
    if ctype.individuals and "SUBGROUP_ID" in f and f["SUBGROUP_ID"].notna().any() and int(f["SUBGROUP_ID"].dropna().value_counts().max()) >= 2:
        # If so, add a warning.
        warnings.append("NATURAL_SUBGROUPS_AVAILABLE")
    # Return the warnings.
    return warnings


# Define a helper that turns a time into a plain UTC datetime.
def _naive_dt(t) -> datetime:
    # Turn the value into a timestamp.
    t = pd.Timestamp(t)
    # Convert it to UTC, drop the time zone label, and return it as a datetime.
    return (t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t).to_pydatetime()


# Define a helper that reads the span of a moving average chart.
def _span(chart) -> int:
    # Read the subgroup size, which holds the span.
    w = chart.get("SUBGROUP_SIZE")
    # Check whether it is missing, not whole, or below 2.
    if w is None or pd.isna(w) or int(w) != w or int(w) < 2:
        # If so, stop with an error.
        raise InvalidInput("A moving-average (MAMR) chart needs SUBGROUP_SIZE = the span w, an integer >= 2")
    # Check whether it is above the allowed maximum.
    if int(w) > appconfig.get_mamr_max_span():
        # If so, stop with an error that gives the maximum.
        raise InvalidInput(f"The moving-average span w = {int(w)} is above the configured maximum {appconfig.get_mamr_max_span()} (APP_CONFIG.MAMR_MAX_SPAN)")
    # Return the span as a whole number.
    return int(w)


# Define a helper that works out the extra arguments for the limit calculation.
def _method_args(ctype, sigma_method: str | None, chart=None) -> tuple:
    # Describe the helper.
    """Extra argument for ctype.limits_for: the chosen sigma method (the first listed is the default). A chart type with no
    selectable methods rejects one."""
    # Check whether it is a modified chart.
    if ctype.modified:
        # Check whether a sigma method was given.
        if sigma_method is not None:
            # If so, stop with an error, because it is not available.
            raise InvalidInput(f"sigma_method is not available for chart type {ctype.code}")
        # Return the specification limits and the two settings.
        return ((chart or {}).get("_USL"), (chart or {}).get("_LSL"), (chart or {}).get("_DELTA", 0.01), (chart or {}).get("_ALPHA", 0.00135))
    # Otherwise, check whether the chart uses a span.
    if ctype.uses_span:
        # Check whether a sigma method was given.
        if sigma_method is not None:
            # If so, stop with an error.
            raise InvalidInput(f"sigma_method is not available for chart type {ctype.code}")
        # Return the span.
        return (_span(chart),)
    # Otherwise, check whether the chart has no choice of sigma method.
    if not ctype.sigma_methods:
        # Check whether a sigma method was given.
        if sigma_method is not None:
            # If so, stop with an error.
            raise InvalidInput(f"sigma_method is not available for chart type {ctype.code}")
        # Return no extra arguments.
        return ()
    # Take the chosen method, or the first listed one.
    method = sigma_method or ctype.sigma_methods[0]
    # Check whether the method is not allowed.
    if method not in ctype.sigma_methods:
        # If so, stop with an error that lists the allowed ones.
        raise InvalidInput(f"sigma_method must be one of {list(ctype.sigma_methods)}, got {method!r}")
    # Return the method.
    return (method,)


# Define a helper that picks the rules of a chart.
def _rule_plan(chart, ctype, custom):
    # Describe the special case.
    """The chart's rule set, except that I_OVERALL runs only 'beyond_limit' (zone and run rules assume independence)."""
    # Check whether the chart uses overall limits or is modified.
    if ctype.overall_limits or ctype.modified:
        # If so, return only the "beyond limit" rule.
        return rules.CUSTOM, [{"rule_code": "beyond_limit", "enabled": True, "params": None}]
    # Otherwise, return the chart's rule set and its custom rules.
    return chart["RULE_SET"], custom


# Define a helper that checks the readings are a single stream.
def _single_stream(ctype, frame) -> None:
    # Describe the rule.
    """An individuals chart plots one stream: readings of more than one (MACHINE_ID, PRODUCT_ID) pair are rejected."""
    # Check whether this chart type plots one stream and there are readings.
    if (ctype.individuals or ctype.uses_span or ctype.trend or ctype.residual or ctype.single_stream) and len(frame):
        # If so, collect the machine and product of each reading.
        pairs = frame[["MACHINE_ID", "PRODUCT_ID"]].astype(object).where(frame[["MACHINE_ID", "PRODUCT_ID"]].notna(), None)
        # Check whether more than one pair exists.
        if len(pairs.drop_duplicates()) > 1:
            # If so, stop because the window mixes streams.
            raise MixedStreams("The window holds readings of more than one machine / product stream; an individuals chart "
                               # Finish the message.
                               "plots a single stream")


# Make the next class a simple data holder.
@dataclass
# Define the result of a baseline calculation.
class Baseline:
    # Store the chart row.
    chart: Any
    # Store the chart type.
    ctype: Any
    # Store the calculated limits.
    lim: Any
    # Store the measurements.
    m: Any
    # Store the plotted points.
    pts: Any
    # Store the baseline start.
    b_from: Any
    # Store the baseline end.
    b_to: Any


# Define an async function that calculates the limits of a chart's baseline.
async def compute_baseline_limits(chart_id: int, sigma_method: str | None = None, baseline: tuple | None = None) -> Baseline:
    # Describe the function and that nothing is stored.
    """Phase I: the candidate limits of the chart's baseline (nothing is stored). `baseline` = (from, to) overrides the chart's window (limit revisions)."""
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Read the baseline start and end of the chart.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Check whether another baseline was given.
    if baseline is not None:
        # If so, use it instead.
        b_from, b_to = _ts(baseline[0]), _ts(baseline[1])
    # Check whether there is no baseline.
    if b_from is None or b_to is None:
        # If so, stop because the baseline is not set.
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")

    # Check whether this is a cumulative count chart.
    if ctype.ccc:
        # If so, import its calculation.
        from app.spc.charts_attribute import cumulative_count_of_conforming_ccc_chart as _ccc
        # Load the events and the counts between them.
        ev, counts, _times, _f, _w = await _ccc_counts(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Keep the counts that exist.
        cc = [c for c in counts if c is not None]
        # Check whether there are none.
        if not cc:
            # If so, stop because there is too little data.
            raise InsufficientData(len(ev), 2)
        # Work out the limits.
        r = _ccc(cc)                                                         # N_bar = 0 -> 422 ZERO_VARIANCE
        # Turn them into a limit result.
        lim = chart_types.LimitResult(r.nbar, r.ucl, r.lcl, float(np.sqrt(r.nbar * (r.nbar + 1))), "ccc_geometric", len(cc))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": "q-events"})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a demerit chart.
    elif ctype.d_chart:
        # If so, import its calculation.
        from app.spc.charts_attribute import demerit_d_chart as _dc
        # Check that the defect weights have not been split.
        await _assert_weights_not_split(chart, b_from, b_to)
        # Load the counts, the weights and the sample sizes.
        f, counts, weights, _q = await _demerit_inputs(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Check whether there are no records.
        if len(f) == 0:
            # If so, stop because there is too little data.
            raise InsufficientData(0, 1)
        # Take the sample sizes.
        n_ = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        # Work out the demerit chart.
        r = _dc(weights, counts, n_, baseline_counts=counts, baseline_units=n_)       # u_D = 0 -> 422 ZERO_VARIANCE
        # Work out the half-width of the limits.
        half = 3.0 * float(np.sqrt(r.var_sum / n_.mean()))
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(r.center, r.center + half, max(0.0, r.center - half), float(np.sqrt(r.var_sum)), "demerit_poisson", len(f))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a time-between-events chart.
    elif ctype.t_chart:
        # If so, import its calculation.
        from app.spc.charts_attribute import t_chart as _tc
        # Load the events and the gaps between them.
        ev, gaps, _secs = await _g_events(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), continuous=True)
        # Keep the gaps that exist.
        gg = [g for g in gaps if g is not None]
        # Check whether there are fewer than 2.
        if len(gg) < 2:
            # If so, stop because there is too little data.
            raise InsufficientData(len(gg), 2)
        # Work out the limits.
        r = _tc(gg)                                                         # sigma_y = 0 -> 422 ZERO_VARIANCE
        # Turn them into a limit result.
        lim = chart_types.LimitResult(r.cl_y, r.ucl_y, r.lcl_y, r.sigma_y, "t_transform_mr", len(gg))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": "q-events"})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a geometric chart.
    elif ctype.g_chart:
        # If so, import its calculations.
        from app.spc.charts_attribute import g_chart as _gc, g_limits
        # Load the events and the gaps between them.
        ev, gaps, _secs = await _g_events(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Keep the gaps that exist.
        gg = [g for g in gaps if g is not None]
        # Check whether there are none.
        if not gg:
            # If so, stop because there is too little data.
            raise InsufficientData(len(ev), 2)
        # Work out the limits.
        r = _gc(gg)                                                         # g_bar = 0 -> 422 ZERO_VARIANCE
        # Turn them into a limit result.
        lim = chart_types.LimitResult(r.cl, r.ucl, r.lcl, float(np.sqrt(r.gbar * (r.gbar + 1))), "geometric", len(gg))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": "q-events"})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a standardised attribute chart.
    elif ctype.zattr:
        # If so, import its calculation.
        from app.spc.charts_attribute import standardized_p_or_u_chart_z_chart as _zc
        # Choose the count type.
        kind = "p" if ctype.zattr == "P" else "c"
        # Load the inspection records.
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), kind)
        # Check whether there are none.
        if len(f) == 0:
            # If so, stop because there is too little data.
            raise InsufficientData(0, 1)
        # Take the counts and the sample sizes.
        xb, nb = f["DEFECTIVES" if ctype.zattr == "P" else "DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        # Work out the standardised chart.
        r = _zc(ctype.zattr, xb, nb)                                          # p_bar = 0 / 1 or u_bar = 0 -> 422 ZERO_VARIANCE
        # Work out the standard error.
        se = float(np.sqrt(r.center_raw * (1 - r.center_raw) / nb.mean())) if ctype.zattr == "P" else float(np.sqrt(r.center_raw / nb.mean()))
        # Work out the sigma.
        sig = float(np.sqrt(r.center_raw * (1 - r.center_raw))) if ctype.zattr == "P" else float(np.sqrt(r.center_raw))
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(r.center_raw, r.center_raw + 3 * se, max(0.0, r.center_raw - 3 * se), sig,
                                      # Name the model used.
                                      "binomial" if ctype.zattr == "P" else "poisson", len(f))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a Laney chart.
    elif ctype.laney:
        # If so, import its calculation.
        from app.spc.charts_attribute import laney_pp_and_up as _lp
        # Choose the count type.
        kind = "p" if ctype.laney == "P" else "c"
        # Load the inspection records.
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), kind)
        # Check whether there are none.
        if len(f) == 0:
            # If so, stop because there is too little data.
            raise InsufficientData(0, 1)
        # Take the counts and the sample sizes.
        xb, nb = f["DEFECTIVES" if ctype.laney == "P" else "DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        # Work out the Laney chart.
        r = _lp(ctype.laney, xb, nb)                                          # centre 0 / 1 or sigma_z = 0 -> 422 ZERO_VARIANCE
        # Work out the standard error.
        se = float(np.sqrt(r.center * (1 - r.center) / nb.mean())) if ctype.laney == "P" else float(np.sqrt(r.center / nb.mean()))
        # Work out the half-width of the limits.
        half = 3.0 * r.sigma_z * se
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(r.center, min(1.0, r.center + half) if ctype.laney == "P" else r.center + half,
                                      # Finish the limits and name the model.
                                      max(0.0, r.center - half), r.sigma_z, "laney", len(f))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a u chart.
    elif ctype.u_chart:
        # If so, import its calculation.
        from app.spc.charts_attribute import u_chart as _uc
        # Load the inspection records.
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), "c")
        # Check whether there are none.
        if len(f) == 0:
            # If so, stop because there is too little data.
            raise InsufficientData(0, 1)
        # Take the defect counts and the sample sizes.
        cb, ub = f["DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        # Work out the u chart.
        r = _uc(cb, ub, baseline=(cb, ub))                                    # u_bar = 0 -> 422 ZERO_VARIANCE
        # Work out the half-width of the limits.
        half = 3.0 * float(np.sqrt(r.ubar / ub.mean()))
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(r.ubar, r.ubar + half, max(0.0, r.ubar - half), float(np.sqrt(r.ubar)), "poisson", len(f))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a c chart.
    elif ctype.c_chart:
        # If so, import its calculations.
        from app.spc.charts_attribute import c_chart as _cc, constant_units
        # Load the inspection records.
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), "c")
        # Check whether there are none.
        if len(f) == 0:
            # If so, stop because there is too little data.
            raise InsufficientData(0, 1)
        # Check that the sample size is constant.
        constant_units(f["SAMPLE_SIZE"].to_numpy(dtype="float64"))
        # Work out the c chart.
        r = _cc(f["DEFECTS"].to_numpy(dtype="float64"))
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(r.cl, r.ucl, r.lcl, float(np.sqrt(r.cbar)), "poisson", len(f))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is an np chart.
    elif ctype.np_chart:
        # If so, import its calculation.
        from app.spc.charts_attribute import np_chart as _npc
        # Load the inspection records.
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Check whether there are none.
        if len(f) == 0:
            # If so, stop because there is too little data.
            raise InsufficientData(0, 1)
        # Work out the np chart.
        r = _npc(f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64"))
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(r.cl, r.ucl, r.lcl, float(np.sqrt(r.n * r.pbar * (1 - r.pbar))), "binomial", len(f))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a p chart.
    elif ctype.p_chart:
        # If so, import its calculations.
        from app.spc.charts_attribute import p_chart as _pc, pbar_of
        # Load the inspection records.
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Take the defective counts and the sample sizes.
        d_, n_ = f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        # Check whether there are no records.
        if len(f) == 0:
            # If so, stop because there is too little data.
            raise InsufficientData(0, 1)
        # Work out the p chart.
        r = _pc(d_, n_, baseline=(d_, n_))                                   # p_bar = 0 or 1 -> 422 ZERO_VARIANCE
        # Work out the average sample size.
        mean_n = float(n_.mean())
        # Work out the half-width of the limits.
        half = 3.0 * float(np.sqrt(r.pbar * (1 - r.pbar) / mean_n))
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(r.pbar, min(1.0, r.pbar + half), max(0.0, r.pbar - half),
                                      # Finish the limits and name the model.
                                      float(np.sqrt(r.pbar * (1 - r.pbar))), "binomial", len(f))
        # Make a small stand-in object for the measurements.
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is an EWMA prediction chart.
    elif ctype.ewma_pred:
        # If so, import its calculation.
        from app.spc.charts_time_weighted import ewma_prediction_chart
        # Read the smoothing constant.
        lam = _pred_lambda(chart)
        # Load the readings of the baseline.
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Check that the readings are a single stream.
        _single_stream(ctype, m.frame)
        # Work out the chart on a worker thread.
        pr = await executor.run_light(ewma_prediction_chart, ctype.plot_points(m.frame).values, lam)      # < 30 readings -> 422
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(0.0, pr.ucl, pr.lcl, pr.sigma_e, "ewma_pred", len(m.frame))
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a CUSUM chart.
    elif ctype.cusum:
        # If so, read its design values.
        k_, h_ = _cusum_design(chart)
        # Load the readings of the baseline.
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Check that the readings are a single stream.
        _single_stream(ctype, m.frame)
        # Work out the target and the baseline sigma.
        mu0, b, _src = await _ewma_baseline_and_mu0(chart, ctype, m.frame)
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(mu0, mu0 + h_ * b.sigma, mu0 - h_ * b.sigma, b.sigma, b.sigma_method.replace("ewma_", "cusum_"), b.n)
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is an EWMA chart.
    elif ctype.ewma:
        # If so, read its smoothing constant and width factor.
        lam, L = _ewma_design(chart)
        # Load the readings of the baseline.
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Check that the readings are a single stream.
        _single_stream(ctype, m.frame)
        # Work out the target and the baseline sigma.
        mu0, b, _src = await _ewma_baseline_and_mu0(chart, ctype, m.frame)
        # Work out the steady-state half-width of the limits.
        half = L * b.sigma * float(np.sqrt(lam / (2.0 - lam)))           # the steady-state half width; the series uses the exact ones
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(mu0, mu0 + half, mu0 - half, b.sigma, b.sigma_method, b.n)
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a short-run chart.
    elif ctype.zmr:
        # If so, load the readings of the baseline.
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Work out the estimate of each product.
        est, _ = await _zmr_estimates(chart, ctype, m.frame)
        # Keep the products that can be evaluated.
        usable = [e for e in est.values() if e.evaluable]
        # Check whether there are none.
        if not usable:
            # If so, stop because there is too little data.
            raise InsufficientData(max((e.n for e in est.values()), default=0), 5)
        # Choose the name of the method.
        method = "zmr_historical" if appconfig.get_zmr_historical() else "zmr_by_product"
        # Turn the fixed limits into a limit result.
        lim = chart_types.LimitResult(0.0, 3.0, -3.0, 1.0, method, int(sum(e.n for e in usable)))
        # This chart has no plotted points.
        pts = None
    # Otherwise, check whether it is a residual chart.
    elif ctype.residual:
        # If so, import its calculation.
        from app.spc.charts_variables import residual_chart_for_slow_moving_data
        # Load the readings of the baseline.
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Check that the readings are a single stream.
        _single_stream(ctype, m.frame)
        # Work out the plotted points.
        pts = ctype.plot_points(m.frame)
        # Work out the chart on a worker thread.
        fit = await executor.run_light(residual_chart_for_slow_moving_data, pts.values)
        # Check whether the readings are not stationary.
        if not fit.stationary:
            # If so, stop because this model does not suit them.
            raise PreconditionFailed(
                # Give the error code.
                "MODEL_NOT_SUITABLE",
                # Say to use the trend chart instead.
                "The readings are not stationary (|phi| >= 0.95 or a significant trend): use the trend chart (TREND) instead",
                # Add the numbers behind the advice.
                advice="TREND", phi=fit.phi, trend_significant=fit.trend_significant)
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(0.0, fit.ucl, fit.lcl, fit.sigma_e, "ar1_residual", fit.n)
    # Otherwise, check whether it is a trend chart.
    elif ctype.trend:
        # If so, import its calculation.
        from app.spc.charts_variables import trend_regression_chart
        # Load the readings and the part counts.
        m, pts, ti = await _trend_load(chart, ctype, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Work out the chart on a worker thread.
        fit = await executor.run_light(trend_regression_chart, ti, pts.values)
        # Work out the centre at the end of the baseline.
        centre = fit.intercept + fit.slope * ti[-1]            # the fitted value at the end of the baseline
        # Turn the numbers into a limit result.
        lim = chart_types.LimitResult(centre, centre + 3.0 * fit.sigma, centre - 3.0 * fit.sigma, fit.sigma,
                                      # Finish the limits.
                                      fit.sigma_method, fit.n)
    # Otherwise, it is an ordinary chart.
    else:
        # Load the readings of the baseline.
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Check that the readings are a single stream.
        _single_stream(ctype, m.frame)
        # Work out the plotted points.
        pts = ctype.plot_points(m.frame)
        # Work out the limits on a worker thread.
        lim = await executor.run_light(ctype.limits_for, pts, *_method_args(ctype, sigma_method, chart))  # InsufficientData / ZeroVariance -> 422

    # Return the baseline result.
    return Baseline(chart, ctype, lim, m, pts, b_from, b_to)


# Define an async function that freezes the limits of a chart.
async def freeze_limits(chart_id: int, locked_by: str, sigma_method: str | None = None, guard=None) -> Outcome:
    # Describe the function and the guard.
    """Phase I -> frozen. `guard(baseline)` (async) may refuse the freeze (409) before the row is written."""
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Check whether the baseline is not set.
    if _ts(chart.get("BASELINE_FROM")) is None or _ts(chart.get("BASELINE_TO")) is None:
        # If so, stop because the baseline is not set.
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    # Fetch the existing limits.
    existing = await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)
    # Check whether any limit is still open-ended.
    if existing.frame["VALID_TO"].isna().any():
        # If so, stop because the chart already has frozen limits.
        raise PreconditionFailed("LIMITS_ALREADY_FROZEN", "This chart already has an open-ended frozen limit row")
    # Calculate the baseline limits.
    bl = await compute_baseline_limits(chart_id, sigma_method)
    # Check whether a guard was given.
    if guard is not None:
        # If so, run it, which may refuse the freeze.
        await guard(bl)
    # Store the limits and return the result.
    return await store_limits(chart_id, bl, locked_by)


# Define an async function that stores limits in the database.
async def store_limits(chart_id: int, bl: Baseline, locked_by: str, limit_source: str = LIMIT_SOURCE_BASELINE, valid_from: datetime | None = None) -> Outcome:
    # Check whether the source is not allowed.
    if limit_source not in LIMIT_SOURCES:
        # If so, stop with an error.
        raise ValueError(f"LIMIT_SOURCE must be one of {LIMIT_SOURCES}, got {limit_source!r}")
    # Take the limits, the measurements and the baseline times.
    lim, m, b_from, b_to = bl.lim, bl.m, bl.b_from, bl.b_to
    # Store the limit row.
    res = await repo.insert_limits(
        # Pass the chart, the limits and the sigma.
        chart_id=chart_id, cl=lim.cl, ucl=lim.ucl, lcl=lim.lcl, sigma=lim.sigma, sigma_method=lim.sigma_method,
        # Pass the number of points, the source and the start of validity.
        n_points=lim.n_points, limit_source=limit_source, valid_from=valid_from or b_to.to_pydatetime(), valid_to=None,
        # Pass who locked it, when, and the constants version.
        locked_by=locked_by, locked_at=datetime.now(timezone.utc), constants_version=CONSTANTS_VERSION,
        # Pass the source query and the baseline times.
        source_query_id=m.measurements_query_id, baseline_from=b_from.to_pydatetime(), baseline_to=b_to.to_pydatetime(),
        # Only insert if no open frozen limit exists, when this is an ordinary freeze.
        only_if_none_open=(limit_source == LIMIT_SOURCE_BASELINE and valid_from is None),
    )
    # Check whether another freeze got there first.
    if res.limit_id is None:                         # a concurrent freeze got there first
        # If so, stop because the chart already has frozen limits.
        raise PreconditionFailed("LIMITS_ALREADY_FROZEN", "This chart already has an open-ended frozen limit row")
    # Read the limits back.
    row = (await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)).frame
    # Take the row that was just stored.
    stored = row[row["LIMIT_ID"] == res.limit_id]
    # Return the stored limit row, with the query id and the counts of readings.
    return Outcome(stored.iloc[0].astype(object).where(stored.iloc[0].notna(), None).to_dict(), res.query_id, m.counts)


# Define a function that checks the frozen limit rows form one consecutive series.
def check_limit_versions(recs: list[dict]) -> None:
    # Describe the rule and the error.
    """The frozen rows of a chart are consecutive versions: each starts exactly where the previous one ended and only the last may be open-ended.
    An overlap or a gap raises 409 LIMITS_VERSION_CONFLICT (a point would have two sets of limits, or none)."""
    # Sort the rows by the time they start.
    rows = sorted(recs, key=lambda r: (pd.Timestamp(r["VALID_FROM"]), int(r["LIMIT_ID"]) if r.get("LIMIT_ID") is not None else 0))
    # Loop over each pair of neighbouring rows.
    for a, b in zip(rows, rows[1:]):
        # Read the end of the earlier row.
        a_to = a.get("VALID_TO")
        # Check whether the earlier row is open-ended although a later one exists.
        if a_to is None or pd.isna(a_to):
            # If so, stop with a "version conflict" error.
            raise PreconditionFailed("LIMITS_VERSION_CONFLICT", f"limit row {a.get('LIMIT_ID')} is open-ended but limit row {b.get('LIMIT_ID')} starts later: the versions overlap",
                                     # Add the ids of the two rows to the error.
                                     limit_ids=[a.get("LIMIT_ID"), b.get("LIMIT_ID")])
        # Turn the end of the earlier row and the start of the later one into timestamps.
        a_to, b_from = pd.Timestamp(a_to), pd.Timestamp(b["VALID_FROM"])
        # Check whether the later one starts before the earlier one ends.
        if b_from < a_to:
            # If so, stop because they overlap.
            raise PreconditionFailed("LIMITS_VERSION_CONFLICT", f"limit rows {a.get('LIMIT_ID')} and {b.get('LIMIT_ID')} overlap in time",
                                     # Add the ids of the two rows to the error.
                                     limit_ids=[a.get("LIMIT_ID"), b.get("LIMIT_ID")])
        # Check whether the later one starts after the earlier one ends.
        if b_from > a_to:
            # If so, stop because there is a gap.
            raise PreconditionFailed("LIMITS_VERSION_CONFLICT", f"there is a gap between limit rows {a.get('LIMIT_ID')} and {b.get('LIMIT_ID')}",
                                     # Add the ids of the two rows to the error.
                                     limit_ids=[a.get("LIMIT_ID"), b.get("LIMIT_ID")])


# Define an async helper that turns stored limit rows into series limits.
async def _frozen_limits(chart, ctype, lrows) -> list[SeriesLimit]:
    # Describe how pooled and scaled sigmas are handled.
    """SeriesLimit per CTRL_LIMITS row. A row whose sigma is a within sigma (pooled) scales each point by its n; a row stored
    as sigma_xbar (sbar) is scaled the same way from the baseline's subgroup size, so later subgroups of another size get
    their own limits."""
    # Turn the rows into a list of dictionaries.
    recs = lrows.frame.astype(object).where(lrows.frame.notna(), None).to_dict("records")
    # Check that the rows form one consecutive series.
    check_limit_versions(recs)
    # Phase II reads the baseline window stored on the frozen row itself (the chart's own window only for rows frozen before it was stored)
    # Collect the baseline window stored on each row.
    own = [(_ts(r.get("BASELINE_FROM")), _ts(r.get("BASELINE_TO"))) for r in recs if r.get("BASELINE_FROM") is not None and r.get("BASELINE_TO") is not None and not pd.isna(r.get("BASELINE_FROM"))]
    # Take the latest stored window, or the chart's own window.
    base_win = own[-1] if own else (_ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO")))
    # Start with no reference subgroup size.
    n_ref = None
    # Check whether any row needs a reference subgroup size.
    if any(r["SIGMA_METHOD"] in ctype.reference_n_methods for r in recs):
        # If so, read the baseline window.
        b_from, b_to = base_win
        # Check whether both ends exist.
        if b_from is not None and b_to is not None:
            # If so, work out the plotted points of the baseline.
            bp = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
            # Take the subgroup size of the first baseline point.
            n_ref = int(bp.n[0]) if bp.n is not None and len(bp.n) else None
    # Start with no baseline average range.
    base_rbar = None
    # Check whether the chart uses a range and any row is a between-subgroup midrange row.
    if ctype.range_flag and any(r["SIGMA_METHOD"] == "midrange_between" for r in recs):
        # a 'between' row stores s(M), not R_bar: take R_bar from the baseline subgroups
        # If so, read the baseline window.
        b_from, b_to = base_win
        # Check whether both ends exist.
        if b_from is not None and b_to is not None:
            # If so, work out the plotted points of the baseline.
            bp = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
            # Take the average range of the baseline subgroups.
            base_rbar = float(np.mean(bp.r)) if bp.r is not None and len(bp.r) else None
    # Start an empty list of series limits.
    out = []
    # Loop over each stored row.
    for r in recs:
        # Check whether the row uses a pooled sigma.
        pooled = r["SIGMA_METHOD"] in ctype.per_point_methods
        # Check whether the row uses a reference subgroup size.
        by_ref = r["SIGMA_METHOD"] in ctype.reference_n_methods and n_ref is not None
        # Add a series limit built from the row.
        out.append(SeriesLimit(
            # Pass the id, the limits, the sigma, the method and the start of validity.
            int(r["LIMIT_ID"]), r["CL"], r["UCL"], r["LCL"], r["SIGMA"], r["SIGMA_METHOD"], False, _ts(r["VALID_FROM"]),
            # Pass the end of validity and the source.
            _ts(r["VALID_TO"]), r.get("LIMIT_SOURCE"),
            # Pass whether the baseline had too few points.
            ctype.trial_below_k is not None and r.get("N_POINTS") is not None and r["N_POINTS"] < ctype.trial_below_k,
            # Pass whether the limits scale with the subgroup size, and the reference size.
            pooled or by_ref, n_ref if by_ref else None, range_basis=ctype.range_basis,
            # Pass the baseline average range where it is needed.
            rbar=base_rbar if r["SIGMA_METHOD"] == "midrange_between" else None))
    # Return the series limits.
    return out


# Define an async helper that checks the gauge resolution of the baseline ranges.
async def _inadequate_resolution(chart, ctype, pts) -> bool:
    # Describe the check.
    """Gauge-resolution check on the baseline subgroups' ranges (the window's own when the chart has no baseline)."""
    # Import the resolution check.
    from app.spc.charts_variables import inadequate_resolution
    # Start with the plotted points of the window.
    base = pts
    # Read the baseline window of the chart.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Check whether both ends exist.
    if b_from is not None and b_to is not None:
        # If so, work out the plotted points of the baseline.
        base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
    # Return whether the resolution is too coarse, or false if there are no ranges.
    return inadequate_resolution(base.r.tolist()) if base.r is not None else False


# Define an async helper that builds the moving range chart series.
async def _build_mr_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Describe how the centre line is chosen.
    """The moving-range chart of an individuals chart. CL = MR_bar: sigma * d2(2) of a frozen 'mr' row, otherwise the mean
    moving range of the baseline readings (median_mr and overall rows do not store it); trial MR_bar from the window.
    Excluded readings are left out, so each MR bridges the gap."""
    # Import the constants module.
    from app.spc import constants
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Start an empty list of average moving ranges.
    mrbars: list[float | None] = []
    # Start with no baseline moving range.
    base_mr = None
    # Loop over each limit.
    for l in limits:
        # Check whether the limit stores a usable sigma.
        if l.sigma_method in ("mr", "three_way") and l.sigma:
            # If so, add the average moving range worked out from it.
            mrbars.append(l.sigma * constants.d2(2))
            # Move on to the next limit.
            continue
        # Check whether the baseline moving range has not been worked out yet.
        if base_mr is None:
            # If so, read the baseline window.
            b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
            # Start with the values of the window.
            bv = pts.values
            # Check whether both ends exist.
            if b_from is not None and b_to is not None:
                # If so, use the values of the baseline instead.
                bv = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame).values
            # Work out the average moving range of those values.
            base_mr = float(np.mean(np.abs(np.diff(bv)))) if len(bv) >= 2 else 0.0
        # Add it to the list.
        mrbars.append(base_mr)
    # Check whether there is no frozen limit and at least two points.
    if not limits and len(pts.values) >= 2:        # no frozen row: trial MR chart from the window, no signals
        # If so, work out a trial average moving range from the window.
        mb = float(np.mean(np.abs(np.diff(pts.values))))
        # Make a trial limit with that value.
        limits, mrbars = [SeriesLimit(None, 0.0, 0.0, 0.0, 0.0, "mr", True, None, None)], [mb]
    # Start an empty list of break times.
    breaks = []
    # Check whether there are readings.
    if len(m.frame):
        # If so, import the helper that recognises break events.
        from app.spc.subgroups import is_break_event
        # Fetch the events of the machine in the window.
        ev = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        # Collect the start times of the break events.
        breaks = [pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if is_break_event(e) and pd.notna(st)]
    # Check whether there are at least two points.
    if len(pts.values) >= 2:
        # If so, build the series on a worker thread.
        points, rows, in_control = await executor.run_light(
            # Pass the points, the limits, the moving ranges and the breaks.
            assemble_mr_series, pts.point_ids, pts.times, pts.values, limits, mrbars, appconfig.get_limit_comparison(), breaks)
    # Otherwise.
    else:
        # Use empty results.
        points, rows, in_control = [], [], True
    # Return the series with its limits and whether it is in control.
    return Outcome({"chart_type": ctype.code, "points": points, "limits": rows, "in_control": in_control, "warnings": []},
                   # Add the query id and the counts.
                   lrows.query_id, m.counts)


# Define an async helper that works out the three-way components of the baseline.
async def _baseline_three_way(chart, ctype, pts):
    # Describe the helper.
    """The three-way components from the chart's baseline subgroups (the window's own when no baseline is set)."""
    # Import the three-way calculation under a short name.
    from app.spc.charts_variables import three_way_chart_between_and_within as tw
    # Start with the plotted points of the window.
    base = pts
    # Read the baseline window of the chart.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Check whether both ends exist.
    if b_from is not None and b_to is not None:
        # If so, work out the plotted points of the baseline.
        base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
    # Run the calculation on a worker thread and return the result.
    return await executor.run_light(tw, base.values, base.r, base.s, base.n)


# Define an async helper that builds the within-subgroup panel of the three-way chart.
async def _build_within_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Describe the panel and where sigma comes from.
    """Panel 3 of the three-way chart: the within-subgroup spread (R chart for equal n of 2..8, S chart above 8 or for
    unequal n with the pooled sigma). sigma_w comes from the baseline subgroups; the frozen means rows give the validity."""
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Check the points suit this chart.
    ctype.check(pts)
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    frozen = await _frozen_limits(chart, ctype, lrows)
    # Start a block to catch errors.
    try:
        # Work out the three-way components of the baseline.
        tw = await _baseline_three_way(chart, ctype, pts)
    # If the baseline cannot be worked out, handle the error.
    except (InsufficientData, ZeroVariance):
        # Use no components.
        tw = None
    # Choose a range or an S panel.
    kind = "range" if (tw is not None and tw.within_method == "rbar") else "s"
    # Start an empty list of limits.
    limits: list[SeriesLimit] = []
    # Check whether the components exist.
    if tw is not None:
        # If so, loop over the frozen limits or a trial limit.
        for l in (frozen or [SeriesLimit(None, 0.0, 0.0, 0.0, 0.0, "three_way", True, None, None)]):
            # Add a limit that uses the within-subgroup sigma.
            limits.append(SeriesLimit(l.limit_id, l.cl, l.ucl, l.lcl, tw.sigma_within, l.sigma_method, l.is_trial, l.valid_from,
                                      # Pass the rest of the values and the average range.
                                      l.valid_to, l.source, l.baseline_is_trial, rbar=tw.rbar if kind == "range" else None))
    # Choose the spread values.
    spread = pts.r if kind == "range" else pts.s
    # Check whether there are points.
    if len(pts.values):
        # If so, build the series on a worker thread.
        points, rows, in_control = await executor.run_light(
            # Pass the points, the spread, the sizes and the limits.
            assemble_spread_series, pts.point_ids, pts.subgroup_ids, pts.times, spread, pts.n, limits,
            # Pass the comparison setting and the kind of spread.
            appconfig.get_limit_comparison(), kind)
    # Otherwise.
    else:
        # Use empty results.
        points, rows, in_control = [], [], True
    # Return the series with its limits and whether it is in control.
    return Outcome({"chart_type": ctype.code, "panel": "within", "points": points, "limits": rows, "in_control": in_control,
                    # Add a warning when the sizes are unequal.
                    "warnings": [] if tw is None or not tw.approximate else ["APPROXIMATE_UNEQUAL_N"],
                    # Add a reason code when sigma is unavailable, with the query id and the counts.
                    "reason_code": "SIGMA_W_UNAVAILABLE" if tw is None else None}, lrows.query_id, m.counts)


# Define an async function that returns the variance components of a chart.
async def variance_components(chart_id: int) -> Outcome:
    # Describe the result.
    """GET /charts/{id}/variance-components: sigma_within, sigma_between, sigma_bw, pct_between of the baseline subgroups."""
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Check whether it is not a three-way chart.
    if not ctype.three_way:
        # If so, stop with an error.
        raise InvalidInput(f"variance components are available for THREE_WAY charts only, not {ctype.code}")
    # Read the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Check whether either end is missing.
    if b_from is None or b_to is None:
        # If so, stop because the baseline is not set.
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    # Load the readings of the baseline.
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Check the points suit this chart.
    ctype.check(pts)
    # Work out the three-way components.
    tw = await _baseline_three_way(chart, ctype, pts)
    # Return them with the query id and counts.
    return Outcome(tw, m.query_ids[-1], m.counts)


# Define an async function that builds the spread panel of a chart.
async def build_spread_series(chart_id: int, t_from: datetime, t_to: datetime, panel: str = "spread") -> Outcome:
    # Describe the function.
    """GET /series?panel=spread: the R chart of an XBAR_R chart or the S chart of an XBAR_S chart, from the same frozen limit row."""
    # Check whether the start is not before the end.
    if not t_from < t_to:
        # If so, stop with an error.
        raise InvalidInput("'from' must be before 'to'")
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Check whether it is a short-run chart.
    if ctype.zmr:
        # Check whether the panel is not "spread".
        if panel != "spread":
            # If so, stop with an error.
            raise InvalidInput("a ZMR chart has the panels main and spread (the MR chart of Z)")
        # Build and return the moving range series of the standardised values.
        return await _build_zmr_mr_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether it is a three-way chart.
    if ctype.three_way:
        # Check whether the moving range of the means was asked for.
        if panel == "mr_of_means":
            # If so, build the moving range series.
            out = await _build_mr_series(chart, ctype, chart_id, t_from, t_to)
            # Label the panel.
            out.data["panel"] = "mr_of_means"
            # Return it.
            return out
        # Check whether the within panel was asked for.
        if panel == "within":
            # If so, build and return it.
            return await _build_within_series(chart, ctype, chart_id, t_from, t_to)
        # Otherwise, stop because the panel is not valid.
        raise InvalidInput("a THREE_WAY chart has the panels main, mr_of_means and within")
    # Check whether the panel is not "spread".
    if panel != "spread":
        # If so, stop with an error.
        raise InvalidInput(f"panel={panel} is available for THREE_WAY charts only, not {ctype.code}")
    # Check whether it is an individuals chart.
    if ctype.individuals:
        # If so, build and return the moving range series.
        return await _build_mr_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether the chart has no spread panel.
    if ctype.spread_gate not in ("range", "s"):
        # If so, stop with an error.
        raise InvalidInput(f"panel=spread (the R / S / MR chart) is available for XBAR_R, XBAR_S, I_MR and I_OVERALL charts only, "
                           # Finish the message with the chart code.
                           f"not {ctype.code}")
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Check the points suit this chart.
    ctype.check(pts)                        # n = 1 -> 400, unequal sizes -> 409
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Check whether there is no frozen limit.
    if not limits:                          # no frozen row: trial R chart from the window, no signals
        # If so, start a block to catch errors.
        try:
            # Work out trial limits on a worker thread.
            tl = await executor.run_light(ctype.limits_for, pts)
            # Check whether the limits depend on a reference size.
            ref = tl.sigma_method in ctype.reference_n_methods
            # Make a trial series limit.
            limits = [SeriesLimit(None, tl.cl, tl.ucl, tl.lcl, tl.sigma, tl.sigma_method, True, None, None, None, False,
                                  # Say whether it scales with the subgroup size.
                                  tl.sigma_method in ctype.per_point_methods or ref, int(pts.n[0]) if ref else None,
                                  # Pass the range basis.
                                  range_basis=ctype.range_basis)]
        # If the trial limits cannot be worked out, handle the error.
        except (InsufficientData, ZeroVariance):
            # Leave the limits empty.
            pass
    # Choose the ranges or the standard deviations.
    spread = pts.r if ctype.spread_gate == "range" else pts.s
    # Check whether there are points.
    if len(pts.values):
        # If so, build the series on a worker thread.
        points, rows, in_control = await executor.run_light(
            # Pass the points, the spread, the sizes and the limits.
            assemble_spread_series, pts.point_ids, pts.subgroup_ids, pts.times, spread, pts.n, limits,
            # Pass the comparison setting and the kind of spread.
            appconfig.get_limit_comparison(), ctype.spread_gate)
    # Otherwise.
    else:
        # Use empty results.
        points, rows, in_control = [], [], True
    # Add a warning when the resolution is too coarse.
    warnings = ["INADEQUATE_RESOLUTION"] if (ctype.spread_gate == "range" and len(pts.values)
                                              # Finish the condition.
                                              and await _inadequate_resolution(chart, ctype, pts)) else []
    # Return the series with its limits and whether it is in control.
    return Outcome({"chart_type": ctype.code, "points": points, "limits": rows, "in_control": in_control,
                    # Add the warnings, the number of skipped subgroups, the query id and the counts.
                    "warnings": warnings, "n_skipped": int(np.sum(np.asarray(pts.n) < 2)) if len(pts.values) else 0}, lrows.query_id, m.counts)


# Define an async helper that loads readings with their part counts.
async def _trend_load(chart, ctype, lo: datetime, hi: datetime):
    # Describe the part count.
    """Readings of [lo, hi) with their t_index: the 1-based count of readings since the last tool_change event of the machine."""
    # Import the part counting helper.
    from app.spc.charts_variables import parts_since_reset
    # Import the helpers for break events.
    from app.spc.subgroups import is_break_event, normalise_event_type
    # Load the readings of the window.
    m = await load_measurements(chart, lo, hi)
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Start an empty list of reset times.
    resets = []
    # Check whether there are readings.
    if len(m.frame):
        # If so, fetch the events of the machine.
        events = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], lo, hi)).frame
        # Collect the start times of the tool change events.
        resets = [pd.Timestamp(st) for e, st in zip(events["EVENT_TYPE"], events["STARTED_AT"])
                  # Finish the list.
                  if normalise_event_type(e) == "tool_change" and pd.notna(st)]
    # Return the readings, the points and the part counts.
    return m, pts, parts_since_reset(pts.times, resets)


# Define an async helper that fits the trend line and builds the points.
async def _trend_fit_and_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, custom=None):
    # Describe the method.
    """Fit the OLS line on the baseline readings (t_index counted from the baseline start so the series continues the same
    count), then assemble the plotted points of [t_from, t_to). Returns a dict."""
    # Import the trend calculation.
    from app.spc.charts_variables import trend_regression_chart
    # Read the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Work out whether there is a baseline.
    has_base = b_from is not None and b_to is not None
    # Choose the start of the readings to load.
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    # Load the readings and the part counts.
    m, pts, ti = await _trend_load(chart, ctype, lo, t_to)
    # Turn the times into a clean series.
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    # Mark the readings inside the baseline.
    mask = ((times >= b_from) & (times < b_to)).to_numpy() if has_base else (times >= pd.Timestamp(t_from)).to_numpy()
    # Turn the part counts into an array.
    tia = np.asarray(ti)
    # Fit the trend line on the baseline readings.
    fit = await executor.run_light(trend_regression_chart, tia[mask], pts.values[mask])          # 422 on bad baselines
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether they are not.
    if not frozen:
        # If so, use a trial limit with the fitted sigma.
        limits = [SeriesLimit(None, 0.0, 0.0, 0.0, fit.sigma, fit.sigma_method, True, None, None)]
    # Check whether the rule set is custom and the limits are frozen.
    if chart["RULE_SET"] == rules.CUSTOM and frozen:
        # If so, fetch the custom rules.
        cr = await repo.fetch_chart_rules(chart_id)
        # Turn them into a list of dictionaries.
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  # Finish the list.
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
    # Build the points on a worker thread.
    points = await executor.run_light(
        # Pass the readings, the line and the limits.
        assemble_trend_series, pts.point_ids, pts.times, pts.values, tia, fit.intercept, fit.slope, limits,
        # Pass the rules and the comparison setting.
        chart["RULE_SET"], chart["CHART_TYPE"], custom, appconfig.get_limit_comparison())
    # Mark the points inside the requested window.
    keep = (times >= pd.Timestamp(t_from)).to_numpy()
    # Keep only those points.
    points = [p for p, k in zip(points, keep) if k]
    # Return the fit, the points, the limits and the counts.
    return {"fit": fit, "points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            # Add the last part count and the largest count of the fit.
            "last_t": int(tia[-1]) if len(tia) else 0, "fit_t_max": int(tia[mask].max()) if mask.any() else 0}


# Define an async helper that builds the trend chart series.
async def _build_trend_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Import the helper that finds when the line reaches a limit.
    from app.spc.charts_variables import projected_spec_crossing
    # Fit the line and build the points.
    tp = await _trend_fit_and_points(chart, ctype, chart_id, t_from, t_to)
    # Take the fit.
    fit = tp["fit"]
    # Fetch the parameter, to read its specification.
    prm = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    # Define a small function that turns a value into a number or none.
    num = lambda v: None if v is None or pd.isna(v) else float(v)
    # Work out when the line reaches a specification limit.
    t_idx, lim = projected_spec_crossing(fit.intercept, fit.slope, num(prm.get("LSL")), num(prm.get("USL")))
    # Start an empty list of warnings.
    warnings = []
    # Check whether the slope is not significant.
    if not fit.slope_significant:
        # If so, add a warning.
        warnings.append("SLOPE_NOT_SIGNIFICANT")        # |b| / se(b) < 2: an ordinary I chart is enough
    # Check whether the residuals show a pattern.
    if fit.residual_pattern:
        # If so, add a warning.
        warnings.append("RESIDUAL_PATTERN")             # runs test on the residuals fails: wear may not be linear
    # Return the points, the limits and the chart type.
    return Outcome({"points": tp["points"], "limits": tp["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields the screen expects.
                    "bad_subgroup_ids": [], "warnings": warnings, "ratio": None, "normality_warning": None,
                    # Add the empty fields for the autocorrelation and the ratios.
                    "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None,
                    # Add the line model.
                    "model": {"intercept": fit.intercept, "slope": fit.slope, "s_e": fit.s_e, "n": fit.n,
                              # Finish the line model.
                              "r_squared": fit.r_squared},
                    # Add the crossing with the specification limit.
                    "crossing": {"t_index": t_idx, "limit": lim,
                                 # Add a warning when the crossing is far beyond the fitted data.
                                 "extrapolation_warning": bool(t_idx is not None and t_idx > appconfig.get_trend_extrapolation_multiple() * max(1, tp["fit_t_max"]))}},
                   # Add the query id and the counts.
                   tp["qid"], tp["counts"])


# Define an async helper that fits the residual model and builds the points.
async def _residual_fit_and_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, custom=None):
    # Describe the method.
    """Fit x_t = c + phi x_(t-1) on the baseline readings (409 MODEL_NOT_SUITABLE when it is not stationary), then assemble the
    residual points of [t_from, t_to); the readings before t_from (from the baseline start) supply the first prediction."""
    # Import the helpers for irregular sampling and the residual model.
    from app.spc.charts_variables import irregular_sampling, residual_chart_for_slow_moving_data
    # Read the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Work out whether there is a baseline.
    has_base = b_from is not None and b_to is not None
    # Choose the start of the readings to load.
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    # Load the readings.
    m = await load_measurements(chart, lo, t_to)
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Turn the times into a clean series.
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    # Mark the readings inside the baseline.
    mask = ((times >= b_from) & (times < b_to)).to_numpy() if has_base else (times >= pd.Timestamp(t_from)).to_numpy()
    # Fit the model on the baseline readings, on a worker thread.
    fit = await executor.run_light(residual_chart_for_slow_moving_data, pts.values[mask])        # < 30 readings -> 422
    # Check whether the readings are not stationary.
    if not fit.stationary:
        # If so, stop because this model does not suit them.
        raise PreconditionFailed(
            # Give the error code.
            "MODEL_NOT_SUITABLE",
            # Add the message.
            "The readings are not stationary (|phi| >= 0.95 or a significant trend): use the trend chart (TREND) instead",
            # Add advice and the numbers behind it.
            advice="TREND", phi=fit.phi, trend_significant=fit.trend_significant)
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether they are not.
    if not frozen:
        # If so, use a trial limit from the fitted model.
        limits = [SeriesLimit(None, 0.0, fit.ucl, fit.lcl, fit.sigma_e, "ar1_residual", True, None, None)]
    # Check whether the rule set is custom and the limits are frozen.
    if chart["RULE_SET"] == rules.CUSTOM and frozen:
        # If so, fetch the custom rules.
        cr = await repo.fetch_chart_rules(chart_id)
        # Turn them into a list of dictionaries.
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  # Finish the list.
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
    # Build the points on a worker thread.
    points = await executor.run_light(
        # Pass the readings, the model and the limits.
        assemble_residual_series, pts.point_ids, pts.times, pts.values, fit.phi, fit.c, limits, chart["RULE_SET"],
        # Pass the rules and the comparison setting.
        chart["CHART_TYPE"], custom, appconfig.get_limit_comparison())
    # Mark the points inside the requested window.
    keep = (times >= pd.Timestamp(t_from)).to_numpy()
    # Keep only those points.
    points = [p for p, k in zip(points, keep) if k]
    # Check whether the baseline sampling is irregular.
    irregular = await executor.run_light(irregular_sampling, pts.times[mask])
    # Return the fit, the points, the limits and the counts.
    return {"fit": fit, "points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            # Add the irregular sampling flag.
            "irregular": irregular}


# Define an async helper that builds the residual chart series.
async def _build_residual_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Fit the model and build the points.
    rp = await _residual_fit_and_points(chart, ctype, chart_id, t_from, t_to)
    # Take the fit.
    fit = rp["fit"]
    # Return the points, the limits and the chart type.
    return Outcome({"points": rp["points"], "limits": rp["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields, and a warning for irregular sampling.
                    "bad_subgroup_ids": [], "warnings": ["IRREGULAR_SAMPLING"] if rp["irregular"] else [], "ratio": None,
                    # Add the empty fields for the autocorrelation and the ratios.
                    "normality_warning": None, "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None,
                    # Add the model numbers.
                    "model": {"phi": fit.phi, "c": fit.c, "sigma_e": fit.sigma_e, "n": fit.n,
                              # Add the residual numbers.
                              "residual_mean": fit.residual_mean, "residual_r1": fit.residual_r1,
                              # Add the stationary flag and the query id and counts.
                              "stationary": fit.stationary}, "crossing": None}, rp["qid"], rp["counts"])


# Define a helper that turns product estimates into rows.
def _estimate_rows(estimates) -> list[dict]:
    # Build one dictionary per product.
    return [{"product_id": e.product_id, "target": e.target, "sigma": e.sigma, "n": e.n, "sigma_source": e.sigma_source}
            # Loop over the estimates.
            for e in estimates.values()]


# Define an async helper that works out the estimates for each product.
async def _zmr_estimates(chart, ctype, window_frame):
    # Describe the helper.
    """Per-product T_p and sigma_p from the chart's baseline readings (the window's own when no baseline), with the
    APP_CONFIG historical values replacing them."""
    # Import the estimate calculation.
    from app.spc.charts_variables import product_estimates
    # Start with the readings of the window.
    base = window_frame
    # Read the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Check whether both ends exist.
    if b_from is not None and b_to is not None:
        # If so, use the baseline readings instead.
        base = (await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame
    # Work out the plotted values.
    vals = ctype.plot_points(base).values
    # Collect the product of each reading in time order.
    prods = base.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable")["PRODUCT_ID"].tolist() if len(base) else []
    # Work out the estimates on a worker thread and return them with the reading count.
    return await executor.run_light(product_estimates, vals, prods, appconfig.get_zmr_historical()), len(base)


# Define an async helper that gathers everything the short-run chart needs.
async def _zmr_context(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, custom=None):
    # Import the short-run calculation.
    from app.spc.charts_variables import short_run_chart_z_mr
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Work out the estimates for each product.
    est, _ = await _zmr_estimates(chart, ctype, m.frame)
    # Collect the product of each reading in time order.
    products = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable")["PRODUCT_ID"].tolist() if len(m.frame) else []
    # Work out the standardised values on a worker thread.
    zr = await executor.run_light(short_run_chart_z_mr, pts.values, products, est)
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether they are not.
    if not frozen:                                  # the Z limits are fixed (0, +/-3): shown as trial until frozen
        # If so, use fixed trial limits of zero and plus or minus three.
        limits = [SeriesLimit(None, 0.0, 3.0, -3.0, 1.0, "zmr_by_product", True, None, None)]
    # Check whether the rule set is custom and the limits are frozen.
    if chart["RULE_SET"] == rules.CUSTOM and frozen:
        # If so, fetch the custom rules.
        cr = await repo.fetch_chart_rules(chart_id)
        # Turn them into a list of dictionaries.
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  # Finish the list.
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
    # Return the points, the products, the standardised values, the estimates and the limits.
    return {"pts": pts, "products": products, "zr": zr, "est": est, "limits": limits, "frozen": frozen, "custom": custom,
            # Add the query id and the counts.
            "qid": lrows.query_id, "counts": m.counts}


# Define an async helper that builds the short-run chart series.
async def _build_zmr_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Import the series builder.
    from app.spc.series import assemble_zmr_series
    # Gather what the chart needs.
    c = await _zmr_context(chart, ctype, chart_id, t_from, t_to)
    # Take the plotted points.
    pts = c["pts"]
    # Build the points on a worker thread if there are any, otherwise use none.
    points = await executor.run_light(assemble_zmr_series, pts.point_ids, pts.times, pts.values, c["products"], c["zr"],
                                      # Pass the products, the standardised values and the limits.
                                      c["limits"], chart["RULE_SET"], chart["CHART_TYPE"], c["custom"],
                                      # Pass the rules and the comparison setting.
                                      appconfig.get_limit_comparison()) if len(pts.values) else []
    # Return the points, the limits and the chart type.
    return Outcome({"points": points, "limits": c["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the empty ratio fields and the product estimates.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "products": _estimate_rows(c["est"]),
                    # Add the products that could not be evaluated, the rejected count, the query id and the counts.
                    "products_missing": c["zr"].missing_baseline, "n_rejected_no_product": c["zr"].n_no_product}, c["qid"], c["counts"])


# Define an async helper that builds the moving range panel of the short-run chart.
async def _build_zmr_mr_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Describe the panel and its fixed limits.
    """panel=spread of a Z-MR chart: MR of Z between successive evaluated points, fixed limits CL 1.128379, UCL 3.686."""
    # Import the constants module.
    from app.spc import constants
    # Gather what the chart needs.
    c = await _zmr_context(chart, ctype, chart_id, t_from, t_to)
    # Take the plotted points and the flags of the evaluated points.
    pts, ev = c["pts"], np.asarray(c["zr"].evaluated, dtype=bool)
    # Check whether at least two points were evaluated.
    if ev.sum() >= 2:
        # If so, collect the standardised values of those points.
        z = np.array([v for v, e in zip(c["zr"].z, ev) if e], dtype="float64")
        # Build the series on a worker thread.
        points, rows, in_control = await executor.run_light(
            # Pass the evaluated points, their times and values and the limits.
            assemble_mr_series, pts.point_ids[ev], pts.times[ev].reset_index(drop=True), z, c["limits"],
            # Pass the d2 constant for each limit and the comparison setting.
            [constants.d2(2)] * len(c["limits"]), appconfig.get_limit_comparison())
    # Otherwise.
    else:
        # Use empty results.
        points, rows, in_control = [], [], True
    # Return the series with its limits and whether it is in control.
    return Outcome({"chart_type": ctype.code, "panel": "spread", "points": points, "limits": rows, "in_control": in_control,
                    # Add the warnings, the query id and the counts.
                    "warnings": []}, c["qid"], c["counts"])


# Define a helper that reads the zone chart settings.
def _zone_config(rows) -> tuple[tuple[int, ...], int]:
    # Describe where the weights and the threshold come from.
    """weights / threshold from the PARAMS of the chart's ZONE_SCORE row in CTRL_CHART_RULE; the defaults (1-2-4-8, 8) without one."""
    # Import the defaults and the check function.
    from app.spc.charts_variables import ZONE_DEFAULT_THRESHOLD, ZONE_DEFAULT_WEIGHTS, validate_zone_config
    # Start with the default weights and threshold.
    weights, threshold = ZONE_DEFAULT_WEIGHTS, ZONE_DEFAULT_THRESHOLD
    # Loop over the rule rows of the chart.
    for r in rows.frame.astype(object).where(rows.frame.notna(), None).to_dict("records"):
        # Check whether the row is the zone score rule and has settings.
        if r["RULE_CODE"] == "ZONE_SCORE" and r["PARAMS"]:
            # If so, read its settings from JSON.
            params = json.loads(r["PARAMS"]) if isinstance(r["PARAMS"], str) else dict(r["PARAMS"])
            # Use its weights and threshold where it gives them.
            weights, threshold = params.get("weights", weights), params.get("threshold", threshold)
    # Start a block to catch errors.
    try:
        # Check the settings and return them.
        return validate_zone_config(weights, threshold)
    # If they are not valid, handle the error.
    except (ValueError, TypeError) as e:
        # Stop with an error that gives the reason.
        raise InvalidInput(f"invalid ZONE_SCORE params: {e}") from None


# Define an async helper that builds the points of a zone chart.
async def _zone_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, sigma_method=None):
    # Import the average run length calculation.
    from app.spc.charts_variables import zone_chart_arl
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether they are not.
    if not frozen:                                      # no frozen row: trial limits from the window
        # If so, start a block to catch errors.
        try:
            # Work out trial limits on a worker thread.
            tl = await executor.run_light(ctype.limits_for, pts, *_method_args(ctype, sigma_method, chart))
            # Turn them into a trial series limit.
            limits = [SeriesLimit(None, tl.cl, tl.ucl, tl.lcl, tl.sigma, tl.sigma_method, True, None, None)]
        # If the trial limits cannot be worked out, handle the error.
        except (InsufficientData, ZeroVariance):
            # Leave the limits empty.
            pass
    # Read the weights and the threshold from the chart's rules.
    weights, threshold = _zone_config(await repo.fetch_chart_rules(chart_id))
    # Build the points on a worker thread.
    points = await executor.run_light(assemble_zone_series, pts.point_ids, pts.times, pts.values, limits, weights,
                                      # Pass the readings, the limits, the weights and the threshold, if there are points and limits.
                                      threshold) if len(pts.values) and limits else [
        # Otherwise, build points with no zone.
        {"point_id": int(i), "measurement_id": int(i), "t": t, "value": float(v), "z": None, "z_reason_code": "NO_LIMITS",
         # Fill the empty fields of each point.
         "zone": None, "side": None, "weight": None, "score": None, "signal": None, "signals": [], "is_excluded": False,
         # Finish the fields.
         "limit_id": None, "cl": None, "ucl": None, "lcl": None, "subgroup_id": None, "n": None, "xbar": None}
        # Loop over the readings.
        for i, t, v in zip(pts.point_ids, pts.times, pts.values)]
    # Work out the average run length of the zone chart.
    arl = await executor.run_light(zone_chart_arl, weights, threshold)
    # Return the points, the limits and the counts.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            # Add the zone settings and the average run length.
            "config": {"weights": list(weights), "threshold": threshold, "arl_in_control": arl}}


# Define an async helper that builds the zone chart series.
async def _build_zone_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, sigma_method=None) -> Outcome:
    # Build the points and the limits.
    zp = await _zone_points(chart, ctype, chart_id, t_from, t_to, sigma_method)
    # Return the points, the limits and the chart type.
    return Outcome({"points": zp["points"], "limits": zp["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the empty ratio fields, the settings, the query id and the counts.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "config": zp["config"]}, zp["qid"], zp["counts"])


# Define an async helper that builds the points of a Levey-Jennings chart.
async def _lj_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    # Import the Levey-Jennings calculation.
    from app.spc.charts_variables import levey_jennings_chart
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Check that the readings are a single control level.
    _single_stream(ctype, m.frame)                       # one control level per chart (mixed levels: 400 MIXED_STREAMS)
    # Import the error type for a missing lot id.
    from app.errors import LotIdRequired
    # Take the lot column, or empty values if there is none.
    lot_col = m.frame["LOT_ID"] if "LOT_ID" in m.frame.columns else pd.Series([None] * len(m.frame), dtype="object")
    # Check whether any reading has no lot id.
    if len(m.frame) and (lot_col.isna() | (lot_col.astype(str).str.strip() == "")).any():
        # If so, stop because every result needs a control lot id.
        raise LotIdRequired("Every result of a Levey-Jennings chart needs a control lot id (V_MEASUREMENT.LOT_ID): some results have none")
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Start with no assigned lot.
    assigned_lot = None
    # Check whether the limits are not frozen and there are readings.
    if not frozen and len(m.frame):                      # assigned values of the lot: provisional, labelled lines until 20 results of that lot exist
        # If so, sort the readings by time.
        srt = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable")
        # Read the current lot.
        cur_lot = str(srt["LOT_ID"].iloc[-1])
        # Count the results of that lot.
        n_lot = int((srt["LOT_ID"].astype(str) == cur_lot).sum())
        # Read the current control level.
        level = srt["PRODUCT_ID"].iloc[-1]
        # Fetch the control lots of the parameter.
        cl = (await repo.fetch_control_lots(chart["PARAM_ID"])).frame
        # Loop over them.
        for _, r in cl.iterrows():
            # Check whether the row is the current lot and level.
            if str(r["LOT_ID"]) == cur_lot and (level is None or pd.isna(level) or r["LEVEL_ID"] is None or str(r["LEVEL_ID"]) == str(level)):
                # If so, find the time of the first result of the lot.
                first = pd.Timestamp(srt.loc[srt["LOT_ID"].astype(str) == cur_lot, "MEASURED_AT"].iloc[0])
                # Read when the assigned values start to apply.
                vf = r["VALID_FROM"]
                # Remember the assigned mean and standard deviation of the lot.
                assigned_lot = {"id": cur_lot, "n": n_lot, "mean": float(r["ASSIGNED_MEAN"]), "sd": float(r["ASSIGNED_SD"]),
                                # Add the time they start to apply.
                                "valid_from": first if vf is None or pd.isna(vf) else pd.Timestamp(vf)}
                # Stop looking.
                break
        # Check whether an assigned lot exists with fewer than 20 results.
        if assigned_lot is not None and n_lot < 20:
            # If so, take the assigned lot.
            a = assigned_lot
            # Use limits built from its assigned values.
            limits = [SeriesLimit(None, a["mean"], a["mean"] + 3 * a["sd"], a["mean"] - 3 * a["sd"], a["sd"], "assigned", True, a["valid_from"], None)]
    # Check whether there are still no limits.
    if not frozen and not limits:                        # no frozen lot, no assigned values: provisional lines from the window, no signals
        # If so, start a block to catch errors.
        try:
            # Work out provisional lines from the window.
            r = await executor.run_light(levey_jennings_chart, pts.values)
            # Turn them into a trial limit.
            limits = [SeriesLimit(None, r.mean, r.lines["plus3"], r.lines["minus3"], r.s, "overall", True, None, None)]
        # If that cannot be done, handle the error.
        except (InsufficientData, ZeroVariance):
            # Leave the limits empty.
            pass
    # Collect the control level of each reading in time order.
    levels = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable")["PRODUCT_ID"].tolist() if len(m.frame) else []
    # Build the points on a worker thread.
    points = await executor.run_light(assemble_lj_series, pts.point_ids, pts.times, pts.values, levels, limits,
                                      # Pass the comparison setting, or use none if there are no points.
                                      appconfig.get_limit_comparison()) if len(pts.values) else []
    # Start with no lines and no lot.
    lines = lot = None
    # Start with no provisional flag.
    provisional = None
    # Check whether there are limits.
    if limits:
        # If so, take the latest.
        last = limits[-1]
        # Read its mean and sigma.
        mean, sd = last.cl, last.sigma
        # Build the lines at plus and minus 1, 2 and 3 sigma.
        lines = {"mean": mean, "s": sd, "minus3": mean - 3 * sd, "minus2": mean - 2 * sd, "minus1": mean - sd,
                 # Finish the lines.
                 "plus1": mean + sd, "plus2": mean + 2 * sd, "plus3": mean + 3 * sd}
        # Describe the lot of the lines.
        lot = {"control_lot_id": None if last.limit_id is None else str(last.limit_id),
               # Add when the lot starts to apply.
               "valid_from": None if last.valid_from is None else last.valid_from.to_pydatetime()}
        # Work out whether the lines are provisional.
        provisional = bool(last.is_trial or last.baseline_is_trial)
        # Check whether the lines come from assigned values.
        if last.sigma_method == "assigned" and assigned_lot is not None:             # a lot not yet baselined: lines from its assigned values, labelled
            # If so, show the assigned lot id.
            lot["control_lot_id"] = assigned_lot["id"]
    # Return the points, the limits and the counts.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            # Add the lines, the lot and the provisional flag.
            "lines": lines, "lot": lot, "provisional": provisional}


# Define an async helper that builds the Levey-Jennings series.
async def _build_lj_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Build the points and the limits.
    lj = await _lj_points(chart, ctype, chart_id, t_from, t_to)
    # Return the points, the limits and the chart type.
    return Outcome({"points": lj["points"], "limits": lj["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the empty ratio fields, the lines and the lot.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "lines": lj["lines"], "lot": lj["lot"],
                    # Add the provisional flag, the query id and the counts.
                    "provisional": lj["provisional"]}, lj["qid"], lj["counts"])


# Define a function that says whether lambda is at the top of its search range.
def pred_random_walk_warning(lam) -> bool:
    # Describe what it means.
    """lambda at the upper end of the search range [0.05, 0.95] (near 1): the series behaves like a random walk and the forecast errors are its first differences."""
    # Import the search range.
    from app.spc.charts_time_weighted import PRED_LAMBDA_BOUNDS
    # Return true if lambda is near the upper end.
    return lam is not None and float(lam) >= PRED_LAMBDA_BOUNDS[1] - 0.005


# Define an async function that changes the lambda and EWMA settings of a chart.
async def update_chart_config(chart_id: int, lam: float | None, ewma_l: float | None) -> Outcome:
    # Describe the function and the range rule.
    """PUT /charts/{id}/config: set LAMBDA and / or EWMA_L (validated by the request model). Frozen limit rows are untouched.
    An EWMA_PRED chart takes lambda only inside its search range [0.05, 0.95] (400 otherwise)."""
    # Check whether a lambda was given.
    if lam is not None:
        # If so, import the search range.
        from app.spc.charts_time_weighted import PRED_LAMBDA_BOUNDS
        # Load the chart or stop if it does not exist.
        chart = (await _chart_or_404(chart_id)).row
        # Check whether it is an EWMA prediction chart and lambda is outside the range.
        if _chart_type(chart["CHART_TYPE"]).ewma_pred and not PRED_LAMBDA_BOUNDS[0] <= lam <= PRED_LAMBDA_BOUNDS[1]:
            # If so, stop with an error.
            raise InvalidInput(f"lambda of an EWMA_PRED chart must lie in [{PRED_LAMBDA_BOUNDS[0]}, {PRED_LAMBDA_BOUNDS[1]}], got {lam}")
    # Store the new settings.
    res = await repo.update_chart_config(chart_id, lam, ewma_l)
    # Check whether the chart was not found.
    if res.row is None:
        # If so, stop with a "chart not found" error.
        raise ChartNotFound(chart_id)
    # Return the stored row.
    return Outcome(res.row, res.query_id)


# Define a helper that reads the lambda and L of an EWMA chart.
def _ewma_design(chart) -> tuple[float, float]:
    # Describe the helper.
    """lambda and L of an EWMA chart: CTRL_CHART_CONFIG.LAMBDA / EWMA_L, both required."""
    # Import the check function.
    from app.spc.charts_time_weighted import validate_design
    # Read lambda and L from the chart.
    lam, L = chart.get("LAMBDA"), chart.get("EWMA_L")
    # Check whether either is missing.
    if lam is None or L is None or pd.isna(lam) or pd.isna(L):
        # If so, stop with an error that tells how to set them.
        raise InvalidInput("An EWMA chart needs LAMBDA and EWMA_L (set them with PUT /charts/{chart_id}/config)")
    # Start a block to catch errors.
    try:
        # Check the values.
        validate_design(float(lam), float(L))
    # If they are not valid, handle the error.
    except ValueError as e:
        # Stop with an error that gives the reason.
        raise InvalidInput(str(e)) from None
    # Return lambda and L as numbers.
    return float(lam), float(L)


# Define a helper that works out the points of an EWMA chart.
def _ewma_points_of(chart, frame):
    # Describe the two modes.
    """Plotted points of an EWMA chart: single readings (SUBGROUP_MODE 'column') or subgroup means (constant n)."""
    # Import the chart types module under a short name.
    from app.spc import charts as ct
    # Import the subgroup size check.
    from app.spc.charts_variables import check_constant_size
    # Check whether the chart uses single readings.
    if chart["SUBGROUP_MODE"] == "column":
        # If so, return the individual points.
        return ct.imr_plot_points(frame), False
    # Otherwise, work out the subgroup mean points.
    pts = ct.xbar_r_plot_points(frame)
    # Check whether there are any.
    if len(pts.n):
        # If so, check that all subgroups have the same size.
        check_constant_size(pts.n)                  # unequal sizes -> 409, n = 1 -> 400
    # Return the points and that they are subgroups.
    return pts, True


# Define an async helper that works out the target and sigma of an EWMA chart.
async def _ewma_baseline_and_mu0(chart, ctype, window_frame):
    # Describe the helper.
    """mu0 (TARGET if set, else the baseline mean), sigma and its method from the chart's baseline (the window when none)."""
    # Import the two baseline calculations.
    from app.spc.charts_time_weighted import ewma_baseline_individuals, ewma_baseline_subgroups
    # Start with the readings of the window.
    base = window_frame
    # Read the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Check whether both ends exist.
    if b_from is not None and b_to is not None:
        # If so, use the baseline readings instead.
        base = (await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame
    # Work out the points of the readings.
    pts, sub = _ewma_points_of(chart, base)
    # Check whether they are subgroup means.
    if sub:
        # If so, work out the baseline from the subgroups, on a worker thread.
        b = await executor.run_light(ewma_baseline_subgroups, pts.values, pts.r, pts.s, pts.n)
    # Otherwise.
    else:
        # Work out the baseline from the individual readings.
        b = await executor.run_light(ewma_baseline_individuals, pts.values)
    # Fetch the parameter, to read its target.
    target = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    # Read the target.
    t = target.get("TARGET")
    # Work out whether a target is set.
    has_target = t is not None and not pd.isna(t)
    # Return the target or the baseline mean, the baseline and the name of the source.
    return (float(t) if has_target else b.mean), b, "target" if has_target else "baseline_mean"


# Define an async helper that builds the points of an EWMA chart.
async def _ewma_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, limit_form: str = "exact"):
    # Import the EWMA calculations.
    from app.spc.charts_time_weighted import ewma_arl0, ewma_chart, ewma_steady_state_limits
    # Import the event type helper.
    from app.spc.subgroups import normalise_event_type
    # Read lambda and L.
    lam, L = _ewma_design(chart)
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the points.
    pts, sub = _ewma_points_of(chart, m.frame)
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Start with the source "baseline mean".
    mu0_src = "baseline_mean"
    # Check whether the limits are frozen.
    if frozen:
        # If so, fetch the parameter.
        tgt = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
        # Read its target.
        tv = tgt.get("TARGET")
        # Say that the target is the source if it equals the centre line.
        mu0_src = "target" if tv is not None and not pd.isna(tv) and abs(float(tv) - limits[-1].cl) < 1e-9 else "baseline_mean"
    # Otherwise.
    else:                                                # no frozen row: mu0 / sigma from the baseline (trial), no signals
        # Start a block to catch errors.
        try:
            # Work out the target and the baseline sigma.
            mu0, b, mu0_src = await _ewma_baseline_and_mu0(chart, ctype, m.frame)
            # Work out the half-width of the limits.
            half = L * b.sigma * float(np.sqrt(lam / (2.0 - lam)))
            # Turn them into a trial limit.
            limits = [SeriesLimit(None, mu0, mu0 + half, mu0 - half, b.sigma, b.sigma_method, True, None, None)]
        # If that cannot be done, handle the error.
        except (InsufficientData, ZeroVariance):
            # Leave the limits empty.
            pass
    # Start an empty list of reset times.
    resets = []
    # Check whether there are readings and limits.
    if len(m.frame) and limits:
        # If so, read the event types that reset the chart.
        types = {normalise_event_type(v) for v in appconfig.get_action_reset_event_types()}
        # Fetch the events of the machine.
        ev = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        # Collect the start times of those events.
        resets = [pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"])
                  # Finish the list.
                  if normalise_event_type(e) in types and pd.notna(st)]
    # Turn the times into a clean series.
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Read the comparison setting.
    comparison = appconfig.get_limit_comparison()
    # Count the points.
    n = len(pts.values)
    # Start empty lists for the results.
    z = [None] * n; ucl = [None] * n; lcl = [None] * n; ii = [None] * n; sg = [None] * n
    # Loop over each limit.
    for k, lim in enumerate(limits):
        # Find the points that use this limit.
        idx = np.flatnonzero(owner == k)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Work out the EWMA chart for those points, on a worker thread.
        r = await executor.run_light(ewma_chart, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma, lam, L, resets, comparison, limit_form)
        # Loop over the results.
        for pos, zz, u, l, i_, s_ in zip(idx, r.z, r.ucl, r.lcl, r.i, r.signal):
            # Store each result, hiding signals on trial limits.
            z[pos], ucl[pos], lcl[pos], ii[pos], sg[pos] = zz, u, l, i_, (None if lim.is_trial else s_)
    # Start an empty list of points.
    points = []
    # Loop over each point.
    for p in range(n):
        # Start an empty list of signals.
        sigs = []
        # Check whether the point has a signal.
        if sg[p]:
            # If so, add the signal with its side.
            sigs.append({"rule_code": "EWMA", "side": "UPPER" if sg[p] == "high" else "LOWER", "severity": "high",
                         # Add the point id of the pattern.
                         "pattern_point_ids": [int(pts.point_ids[p])]})
        # Read which limit applies to the point.
        o = owner[p]
        # Add the point to the list.
        points.append({
            # Add its ids and time.
            "point_id": int(pts.point_ids[p]), "measurement_id": int(pts.point_ids[p]), "t": times.iloc[p],
            # Add its value, its EWMA value and the reason if there is none.
            "value": float(pts.values[p]), "z": z[p], "z_reason_code": None if z[p] is not None else "NO_LIMITS", "i": ii[p],
            # Add its signals and its limit id.
            "signals": sigs, "is_excluded": False, "limit_id": None if o < 0 else limits[o].limit_id,
            # Add its centre line and limits.
            "cl": None if o < 0 else limits[o].cl, "ucl": ucl[p], "lcl": lcl[p],
            # Add its subgroup information.
            "subgroup_id": int(pts.subgroup_ids[p]) if sub else None, "n": int(pts.n[p]) if sub else None,
            # Add its mean if it is a subgroup.
            "xbar": float(pts.values[p]) if sub else None})
    # Start with no design.
    design = None
    # Check whether there are limits.
    if limits:
        # If so, take the latest.
        last = limits[-1]
        # Work out the in-control average run length on a worker thread.
        arl = await executor.run_light(ewma_arl0, lam, L)
        # Work out the steady-state limits.
        ss = ewma_steady_state_limits(last.cl, last.sigma, lam, L)
        # Describe the design with lambda, L, the target and the sigma.
        design = {"lambda": lam, "L": L, "mu0": last.cl, "sigma": last.sigma, "arl0": arl, "mu0_source": mu0_src, "target_source": "target" if mu0_src == "target" else "baseline",
                  # Add the steady-state limits.
                  "steady_state_ucl": ss.ucl, "steady_state_lcl": ss.lcl, "converged_at_i": ss.converged_at_i,
                  # Add the limit form.
                  "limit_form": limit_form}
    # Return the points, the limits, the counts and the design.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts, "design": design}


# Define an async helper that builds the EWMA series.
async def _build_ewma_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, limit_form: str = "exact") -> Outcome:
    # Build the points and the limits.
    e = await _ewma_points(chart, ctype, chart_id, t_from, t_to, limit_form)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the empty ratio fields, the design, the query id and the counts.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "design": e["design"]}, e["qid"], e["counts"])


# Define a helper that reads the k and h of a CUSUM chart.
def _cusum_design(chart) -> tuple[float, float]:
    # Describe the helper.
    """k and h of a CUSUM chart: CTRL_CHART_CONFIG.CUSUM_K / CUSUM_H, both required (k >= 0, h > 0)."""
    # Import the check function.
    from app.spc.charts_time_weighted import validate_cusum
    # Read k and h from the chart.
    k, h = chart.get("CUSUM_K"), chart.get("CUSUM_H")
    # Check whether either is missing.
    if k is None or h is None or pd.isna(k) or pd.isna(h):
        # If so, stop with an error.
        raise InvalidInput("A CUSUM chart needs CUSUM_K and CUSUM_H (set when the chart is created)")
    # Start a block to catch errors.
    try:
        # Check the values.
        validate_cusum(float(k), float(h))
    # If they are not valid, handle the error.
    except ValueError as e:
        # Stop with an error that gives the reason.
        raise InvalidInput(str(e)) from None
    # Return k and h as numbers.
    return float(k), float(h)


# Define an async helper that reads the extra Shewhart limit of a CUSUM chart.
async def _shewhart_l(chart_id: int) -> float | None:
    # Describe the helper.
    """L_s of the combined Shewhart-CUSUM scheme: PARAMS.L (default 3.5) of an enabled CTRL_CHART_RULE row 'SHEWHART_CUSUM';
    None (plain CUSUM) when there is no such row."""
    # Import the default value.
    from app.spc.charts_time_weighted import DEFAULT_SHEWHART_L
    # Fetch the rules of the chart.
    rows = await repo.fetch_chart_rules(chart_id)
    # Loop over the rule rows.
    for r in rows.frame.astype(object).where(rows.frame.notna(), None).to_dict("records"):
        # Check whether the row is the enabled combined rule.
        if r["RULE_CODE"] == "SHEWHART_CUSUM" and bool(r["ENABLED"]):
            # If so, read its settings.
            params = r["PARAMS"]
            # Turn them into a dictionary from JSON if needed.
            params = json.loads(params) if isinstance(params, str) else dict(params or {})
            # Read the limit, with the default.
            L = params.get("L", DEFAULT_SHEWHART_L)
            # Check whether it is not a number above zero.
            if isinstance(L, bool) or not isinstance(L, (int, float)) or not L > 0 or L != L:
                # If so, stop with an error.
                raise InvalidInput("invalid SHEWHART_CUSUM params: L must be a number > 0")
            # Return the limit.
            return float(L)
    # Return nothing if there is no such rule.
    return None


# Define an async helper that builds the points of a CUSUM chart.
async def _cusum_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, view: str = "standard"):
    # Import the CUSUM calculations.
    from app.spc.charts_time_weighted import (combined_arl0, combined_shewhart_and_cusum, cusum_arl0, cusum_with_fast_initial_response, shewhart_code, tabular_cusum,
                                              # Finish the import.
                                              v_mask_cusum)
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Import the event type helper.
    from app.spc.subgroups import normalise_event_type
    # Read k and h.
    k, h = _cusum_design(chart)
    # Read the extra Shewhart limit, if any.
    Ls = await _shewhart_l(chart_id)
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the points.
    pts, sub = _ewma_points_of(chart, m.frame)
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Start with the source "baseline mean".
    mu0_src = "baseline_mean"
    # Check whether the limits are frozen.
    if frozen:
        # If so, fetch the parameter.
        tgt = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
        # Read its target.
        tv = tgt.get("TARGET")
        # Say that the target is the source if it equals the centre line.
        mu0_src = "target" if tv is not None and not pd.isna(tv) and abs(float(tv) - limits[-1].cl) < 1e-9 else "baseline_mean"
    # Otherwise.
    else:                                                # no frozen row: mu0 / sigma from the baseline (trial), no signals
        # Start a block to catch errors.
        try:
            # Work out the target and the baseline sigma.
            mu0, b, mu0_src = await _ewma_baseline_and_mu0(chart, ctype, m.frame)
            # Turn them into a trial limit.
            limits = [SeriesLimit(None, mu0, mu0 + h * b.sigma, mu0 - h * b.sigma, b.sigma, b.sigma_method, True, None, None)]
        # If that cannot be done, handle the error.
        except (InsufficientData, ZeroVariance):
            # Leave the limits empty.
            pass
    # Start an empty list of reset times.
    resets = []
    # Check whether there are readings and limits.
    if len(m.frame) and limits:
        # If so, read the event types that reset the chart.
        types = {normalise_event_type(v) for v in appconfig.get_action_reset_event_types()}
        # Fetch the events of the machine.
        ev = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        # Collect the start times of those events.
        resets = [pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"])
                  # Finish the list.
                  if normalise_event_type(e) in types and pd.notna(st)]
    # Turn the times into a clean series.
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Count the points.
    n = len(pts.values)
    # Start empty lists for each result column.
    cols = {c: [None] * n for c in ("cp", "cm", "np", "nm", "sg", "s", "i", "z", "sh")}
    # Start with no shift and no mask.
    shift, mask = None, None
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Find the points that use this limit.
        idx = np.flatnonzero(owner == kk)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Check whether the V-mask view was asked for.
        if view == "vmask":
            # If so, start a block to catch errors.
            try:
                # Work out the V-mask CUSUM on a worker thread.
                r = await executor.run_light(v_mask_cusum, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma, k, h, resets)
            # If the values are not valid, handle the error.
            except ValueError as e:
                # Stop with an error that gives the reason.
                raise InvalidInput(str(e)) from None
            # Loop over the results.
            for pos, a, b_, s_, sv, iv in zip(idx, r.c_plus, r.c_minus, r.signal, r.s, r.i):
                # Store the sums and the signal, hiding signals on trial limits.
                cols["cp"][pos], cols["cm"][pos], cols["sg"][pos] = a, b_, None if lim.is_trial else s_
                # Store the other values.
                cols["s"][pos], cols["i"][pos] = sv, iv
            # Remember the mask.
            mask = r.mask
            # Move on to the next limit.
            continue
        # Check whether there is no combined scheme.
        if Ls is None:
            # If so, read the fast initial response setting.
            fir = chart.get("FIR_FRACTION")                  # a preview may ask for the head start (fast initial response); a saved chart has none
            # Check whether it is not set.
            if fir is None:
                # If so, work out the ordinary tabular CUSUM.
                r = await executor.run_light(tabular_cusum, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma, k, h, resets)
            # Otherwise.
            else:
                # Work out the CUSUM with a fast initial response.
                r = (await executor.run_light(cusum_with_fast_initial_response, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma, k, h, float(fir), resets)).cusum
            # Start empty values for the Shewhart part.
            sh = [None] * len(idx)
            # Work out the standardised values.
            zz = ((pts.values[idx] - lim.cl) / lim.sigma).tolist() if lim.sigma else [None] * len(idx)
        # Otherwise, use the combined scheme.
        else:                                            # combined scheme: the Shewhart test never touches C+ / C-
            # Work out the combined Shewhart and CUSUM chart.
            cr = await executor.run_light(combined_shewhart_and_cusum, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma,
                                          # Pass the design values and the extra limit.
                                          k, h, Ls, resets)
            # Take the CUSUM part, the Shewhart part and the standardised values.
            r, sh, zz = cr.cusum, cr.shewhart, cr.z
        # Loop over the results.
        for q, (pos, a, b_, c, d, s_) in enumerate(zip(idx, r.c_plus, r.c_minus, r.n_plus, r.n_minus, r.signal)):
            # Store the sums and the counts.
            cols["cp"][pos], cols["cm"][pos], cols["np"][pos], cols["nm"][pos] = a, b_, c, d
            # Store the signal, hiding signals on trial limits.
            cols["sg"][pos] = None if lim.is_trial else s_
            # Store the standardised value.
            cols["z"][pos] = zz[q]
            # Store the Shewhart signal, hiding signals on trial limits.
            cols["sh"][pos] = None if lim.is_trial else sh[q]
        # Check whether the limit is a real one (not a trial) and a shift estimate exists.
        if not lim.is_trial and r.shift_estimate is not None:
            # If so, remember the estimated size of the shift.
            shift = r.shift_estimate
    # Start an empty list that will hold the plotted points.
    points = []
    # Loop over every point position in the window.
    for p in range(n):
        # Start an empty list of signals for this point.
        sigs = []
        # Check whether this point crossed the CUSUM limit.
        if cols["sg"][p]:
            # Pick the rule name: high or low for the combined scheme, or plain CUSUM otherwise.
            code = ("CUSUM_HIGH" if cols["sg"][p] == "high" else "CUSUM_LOW") if Ls is not None else "CUSUM"      # the combined scheme has fixed codes
            # Add a signal that says which rule fired, on which side, and how serious it is.
            sigs.append({"rule_code": code, "side": "UPPER" if cols["sg"][p] == "high" else "LOWER", "severity": "high",
                         # Include the id of the point that formed the pattern.
                         "pattern_point_ids": [int(pts.point_ids[p])]})
        # Check whether this point also crossed the extra Shewhart limit.
        if cols["sh"][p]:
            # If so, add a signal for the Shewhart rule, on the upper or lower side.
            sigs.append({"rule_code": shewhart_code(Ls), "side": "UPPER" if cols["sh"][p] == "high" else "LOWER",
                         # Mark it as serious and name the point that formed the pattern.
                         "severity": "high", "pattern_point_ids": [int(pts.point_ids[p])]})
        # Look up which limit row applies to this point.
        o = owner[p]
        # Add this point to the list as a dictionary of values.
        points.append({
            # Store its ids and its time.
            "point_id": int(pts.point_ids[p]), "measurement_id": int(pts.point_ids[p]), "t": times.iloc[p],
            # Store its value, its standardised value and the reason if there is no limit.
            "value": float(pts.values[p]), "z": cols["z"][p], "z_reason_code": None if cols["z"][p] is not None else "NO_LIMITS", "c_plus": cols["cp"][p], "c_minus": cols["cm"][p],
            # Store the upper and lower sums, the counts, its signals and whether it is excluded.
            "n_plus": cols["np"][p], "n_minus": cols["nm"][p], "cusum": cols["s"][p], "i": cols["i"][p], "signals": sigs, "is_excluded": False,
            # Store the id and centre line of the limit that applies, or none.
            "limit_id": None if o < 0 else limits[o].limit_id, "cl": None if o < 0 else limits[o].cl,
            # Store the upper and lower limits that apply, or none.
            "ucl": None if o < 0 else limits[o].ucl, "lcl": None if o < 0 else limits[o].lcl,
            # Store the subgroup id and size, only when the chart uses subgroups.
            "subgroup_id": int(pts.subgroup_ids[p]) if sub else None, "n": int(pts.n[p]) if sub else None,
            # Store the subgroup mean, only when the chart uses subgroups.
            "xbar": float(pts.values[p]) if sub else None})
    # Start with no design information.
    design = None
    # Check whether at least one limit exists.
    if limits:
        # If so, take the most recent limit.
        last = limits[-1]
        # Work out the in-control average run length on a worker thread.
        arl = await executor.run_light(cusum_arl0, k, h)
        # Describe the chart design: target, sigma, k, h and the real-unit values of K and H.
        design = {"mu0": last.cl, "sigma": last.sigma, "k": k, "h": h, "K": k * last.sigma, "H": h * last.sigma, "arl0": arl,
                  # Add where the target came from and the Shewhart limit.
                  "mu0_source": mu0_src, "target_source": "target" if mu0_src == "target" else "baseline", "shewhart_L": Ls,
                  # Add the average run length of the combined scheme, if there is one.
                  "arl0_combined": None if Ls is None else await executor.run_light(combined_arl0, k, h, Ls)}
    # Warn when the Shewhart limit is below 3, because false alarms rise sharply.
    warnings = ["SHEWHART_L_BELOW_3"] if Ls is not None and Ls < 3 else []      # false alarms rise sharply below 3
    # Return everything the caller needs: points, limits, counts, design and shift.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts, "design": design,
            # Add the shift estimate, the mask and the warnings.
            "shift": shift, "mask": mask, "warnings": warnings}


# Define an async helper that builds the full CUSUM chart series.
async def _build_cusum_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, view: str = "standard") -> Outcome:
    # Work out the CUSUM points and limits first.
    e = await _cusum_points(chart, ctype, chart_id, t_from, t_to, view)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields that the screen expects.
                    "bad_subgroup_ids": [], "warnings": e["warnings"], "ratio": None, "normality_warning": None,
                    # Add the design and the autocorrelation field.
                    "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None, "design": e["design"],
                    # Add the shift estimate.
                    "shift_estimate": e["shift"],
                    # Add the V-mask, then the query id and counts.
                    "mask": e["mask"]}, e["qid"], e["counts"])


# Define a helper that reads lambda for an EWMA prediction chart.
def _pred_lambda(chart) -> float:
    # Explain where lambda is stored and which call writes it.
    """lambda of an EWMA_PRED chart: CTRL_CHART_CONFIG.LAMBDA, written by POST /model/fit (or PUT /config)."""
    # Read the stored lambda value from the chart.
    lam = chart.get("LAMBDA")
    # Check whether lambda is missing or outside the range above 0 and up to 1.
    if lam is None or pd.isna(lam) or not 0.0 < float(lam) <= 1.0:
        # If so, stop with an error that tells the user to fit the model first.
        raise InvalidInput("An EWMA_PRED chart needs LAMBDA: fit it with POST /charts/{chart_id}/model/fit")
    # Return lambda as a number.
    return float(lam)


# Define an async function that fits lambda for an EWMA prediction chart.
async def fit_ewma_model(chart_id: int) -> Outcome:
    # Explain what the function does.
    """POST /charts/{id}/model/fit: lambda by minimum SSE on the chart's baseline readings, stored in LAMBDA."""
    # Import the function that picks lambda by the smallest squared error.
    from app.spc.charts_time_weighted import fit_ewma_lambda
    # Load the chart, or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Check whether the chart is not an EWMA prediction chart.
    if not ctype.ewma_pred:
        # If so, stop with an error because fitting is not available for it.
        raise InvalidInput(f"model/fit is available for EWMA_PRED charts only, not {ctype.code}")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Check whether either end is missing.
    if b_from is None or b_to is None:
        # If so, stop because the chart has no baseline window yet.
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    # Load the readings inside the baseline window.
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Fit lambda on a worker thread.
    fit = await executor.run_light(fit_ewma_lambda, pts.values)               # < 30 readings -> 422
    # Store the fitted lambda in the chart's settings.
    res = await repo.update_chart_config(chart_id, fit.lam, None)
    # Return the fit result with the query id and counts.
    return Outcome(fit, res.query_id, m.counts)


# Define an async helper that checks whether the model should skip updates on a signal.
async def _pred_no_update(chart_id: int) -> bool:
    # Explain that this is off unless a special rule row is enabled.
    """On for an EWMA_PRED chart with an enabled CTRL_CHART_RULE row 'EWMA_NO_UPDATE_ON_SIGNAL' (default off)."""
    # Fetch the rule rows of the chart.
    rows = await repo.fetch_chart_rules(chart_id)
    # Return true if the "no update on signal" rule exists and is enabled.
    return any(r["RULE_CODE"] == "EWMA_NO_UPDATE_ON_SIGNAL" and bool(r["ENABLED"])
               # Look through every rule row, with missing values turned into none.
               for r in rows.frame.astype(object).where(rows.frame.notna(), None).to_dict("records"))


# Define an async helper that builds the points of an EWMA prediction chart.
async def _pred_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, view: str = "standard"):
    # Import the two EWMA prediction calculations.
    from app.spc.charts_time_weighted import ewma_prediction_chart, moving_centre_line_ewma
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Read lambda of the chart.
    lam = _pred_lambda(chart)
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Work out whether a baseline window is set.
    has_base = b_from is not None and b_to is not None
    # Choose where to start loading: the baseline start if set, otherwise the window start.
    lo = b_from.to_pydatetime() if has_base else t_from              # the EWMA runs on from the start of the baseline
    # Load the readings from that start to the end.
    m = await load_measurements(chart, lo, t_to)
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Turn the point times into a clean series.
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    # Mark which points are inside the baseline window, or inside the window if no baseline.
    mask = ((times >= b_from) & (times < b_to)).to_numpy() if has_base else (times >= pd.Timestamp(t_from)).to_numpy()
    # Fit the baseline model on a worker thread.
    base = await executor.run_light(ewma_prediction_chart, pts.values[mask], lam)             # < 30 baseline readings -> 422
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether the limits are not frozen.
    if not frozen:
        # If so, use trial limits worked out from the baseline.
        limits = [SeriesLimit(None, 0.0, base.ucl, base.lcl, base.sigma_e, "ewma_pred", True, None, None)]
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Collect the sigma of each point, leaving it empty where there is no limit or only a trial limit.
    sigma = np.array([np.nan if o < 0 or limits[o].is_trial else limits[o].sigma for o in owner])    # trial rows: no signals
    # Check whether the model should skip updates on a signal.
    no_update = await _pred_no_update(chart_id)
    # Work out the moving-centre-line EWMA on a worker thread.
    run = await executor.run_light(moving_centre_line_ewma, pts.values, lam, base.z0, sigma, no_update, appconfig.get_limit_comparison())
    # Start with no custom rules.
    custom = None
    # Check whether the chart uses custom rules and has frozen limits.
    if chart["RULE_SET"] == rules.CUSTOM and frozen:
        # If so, fetch the rule rows.
        cr = await repo.fetch_chart_rules(chart_id)
        # Turn each row into a dictionary with its code, enabled flag and settings.
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  # Finish the list.
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
    # Build the final point list on a worker thread.
    points = await executor.run_light(assemble_ewma_pred_series, pts.point_ids, pts.times, pts.values, run.forecast, run.error,
                                      # Pass the limits, the rule set, the chart type, the custom rules and the comparison setting.
                                      limits, chart["RULE_SET"], chart["CHART_TYPE"], custom, appconfig.get_limit_comparison())
    # Check whether the moving centre line view was asked for.
    if view == "moving_cl":                         # the same decisions, shown in original units: CL = forecast, limits forecast +/- 3 sigma_e
        # If so, loop over the points.
        for p in points:
            # Check whether the point has an upper limit.
            if p["ucl"] is not None:
                # If so, move both limits to sit around the forecast.
                p["ucl"], p["lcl"] = p["forecast"] + p["ucl"], p["forecast"] + p["lcl"]
            # Use the forecast as the centre line.
            p["cl"] = p["forecast"]
    # Mark which points are inside the window that the user asked for.
    keep = (times >= pd.Timestamp(t_from)).to_numpy()
    # Keep only those points.
    points = [p for p, k in zip(points, keep) if k]
    # Return the points, the limits, the counts and the model details.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            # Add lambda, sigma of the error and the last smoothed level.
            "model": {"lambda": lam, "sigma_e": limits[-1].sigma}, "level_z": run.z[-1] if len(run.z) else None}


# Define an async helper that checks the level against the target.
async def _level_alert(chart, e) -> dict | None:
    # Explain how the level alert works.
    """The level-versus-TARGET alert of the moving-centre-line EWMA: slow drift of the smoothed level away from the TARGET is reported here, never as a
    signal on the forecast-error chart. alert = |level - TARGET| beyond the EWMA steady-state band 3 sigma_e sqrt(lambda / (2 - lambda)). None without a TARGET."""
    # Fetch the parameter of the chart, or an empty row if there is none.
    prm = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    # Read the target.
    t = prm.get("TARGET")
    # Check whether there is no target or no level.
    if t is None or pd.isna(t) or e.get("level_z") is None:
        # If so, return nothing.
        return None
    # Read lambda and sigma of the error.
    lam, sigma_e = e["model"]["lambda"], e["model"]["sigma_e"]
    # Work out the half-width of the allowed band around the target.
    band = 3.0 * sigma_e * float(np.sqrt(lam / (2.0 - lam)))
    # Work out how far the level is from the target.
    dev = float(e["level_z"]) - float(t)
    # Return the target, the level, the distance, the band and whether it is outside the band.
    return {"target": float(t), "level": float(e["level_z"]), "deviation": dev, "band": band, "alert": bool(abs(dev) > band)}


# Define an async helper that builds the EWMA prediction series.
async def _build_pred_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, view: str = "standard") -> Outcome:
    # Work out the points and limits first.
    e = await _pred_points(chart, ctype, chart_id, t_from, t_to, view)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add a warning when lambda is so high that the series acts like a random walk.
                    "bad_subgroup_ids": [], "warnings": ["RANDOM_WALK"] if pred_random_walk_warning(chart.get("LAMBDA")) else [], "ratio": None,
                    # Add the empty fields that the screen expects.
                    "normality_warning": None, "autocorrelation": None,
                    # Add the model details when the moving centre line view is shown.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "model": e["model"] if view == "moving_cl" else None,
                    # Add the level alert.
                    "level_alert": await _level_alert(chart, e)},
                   # Add the query id and counts.
                   e["qid"], e["counts"])


# Define an async helper that loads and checks the inspection rows.
async def _inspections(chart, t_from: datetime, t_to: datetime, kind: str = "p"):
    # Explain what the function returns and what makes a row invalid.
    """V_INSPECTION rows of the chart's parameter in [t_from, t_to), validated. kind 'p': a sample size below 1, defectives above it or
    negative / fractional counts; kind 'c': DEFECTS not a non-negative integer, or a sample size (inspection units) not above 0.
    Violations return 400 INVALID_INSPECTION naming the rows."""
    # Import the count checks and the error they raise.
    from app.spc.charts_attribute import InvalidCounts, validate_counts, validate_defect_counts
    # Fetch the inspection rows of the parameter in the window.
    res = await repo.fetch_inspections(chart["PARAM_ID"], t_from, t_to)
    # Sort the rows by time, then by id, so the order is always the same.
    f = res.frame.sort_values(["INSPECTED_AT", "INSPECTION_ID"], kind="stable").reset_index(drop=True)
    # Start a block to catch invalid counts.
    try:
        # Check whether this is the proportion chart.
        if kind == "p":
            # If so, check that defectives and sample sizes are valid.
            validate_counts(f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64"))
        # Otherwise.
        else:
            # Check whether this is the count chart.
            if kind == "c":
                # If so, check that the defect counts are valid.
                validate_defect_counts(f["DEFECTS"].to_numpy(dtype="float64"))
            # Read the inspection sizes.
            units = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
            # Find the rows where the size is not above zero.
            bad = np.flatnonzero(~(units > 0))
            # Check whether there are any.
            if len(bad):
                # If so, raise an error that lists those rows.
                raise InvalidCounts("the inspection size (SAMPLE_SIZE) must be above 0", bad.tolist())
    # If any count was invalid, handle the error here.
    except InvalidCounts as e:
        # Collect the ids of the bad rows.
        ids = [int(f["INSPECTION_ID"].iloc[i]) for i in e.rows]
        # Stop with an error that names the first ten ids.
        raise InvalidInspection(f"{e}: inspection ids {ids[:10]}", ids) from None
    # Return the checked rows and the query id.
    return f, res.query_id


# Define an async helper that builds the points of a P chart.
async def _p_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    # Import the P chart calculations.
    from app.spc.charts_attribute import dispersion_test, p_chart, pbar_of
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Load and check the inspection rows.
    f, qid = await _inspections(chart, t_from, t_to)
    # Take the defective counts and the sample sizes as numbers.
    d, n = f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Start by using the same rows as the baseline.
    bd, bn = d, n
    # Check whether a baseline window is set.
    if b_from is not None and b_to is not None:
        # If so, load the inspection rows of the baseline window.
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Use their counts and sizes as the baseline.
        bd, bn = bf["DEFECTIVES"].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Start with no baseline proportion.
    pbar_base = None
    # Check whether the baseline has any rows.
    if len(bd):
        # If so, start a block to catch errors.
        try:
            # Work out the average proportion of the baseline.
            pbar_base = pbar_of(bd, bn)
        # If that cannot be done, handle the error.
        except Exception:
            # Leave the baseline proportion empty.
            pbar_base = None
    # Check whether limits are not frozen and the proportion is between 0 and 1.
    if not frozen and pbar_base is not None and 0.0 < pbar_base < 1.0:        # no frozen row: trial limits from the baseline
        # If so, work out the average sample size.
        mean_n = float(bn.mean())
        # Work out the half-width of the limits.
        half = 3.0 * float(np.sqrt(pbar_base * (1 - pbar_base) / mean_n))
        # Build trial limits that keep the upper limit at most 1 and the lower at least 0.
        limits = [SeriesLimit(None, pbar_base, min(1.0, pbar_base + half), max(0.0, pbar_base - half),
                              # Add the standard deviation and mark them as trial.
                              float(np.sqrt(pbar_base * (1 - pbar_base))), "binomial", True, None, None)]
    # Turn the inspection times into a clean series.
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Count the rows.
    k = len(f)
    # Start empty lists for the proportions, the limits, the standardised values and the signals.
    pv, uc, lc, zz, sg = [None] * k, [None] * k, [None] * k, [None] * k, [[] for _ in range(k)]
    # Start with no sample plan.
    plan = None
    # Start with no small-count warning.
    small = False
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Find the rows that use this limit.
        idx = np.flatnonzero(owner == kk)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Work out the P chart for those rows with this limit's centre line.
        r = p_chart(d[idx], n[idx], pbar=lim.cl)
        # Remember a small-count warning if any limit gave one.
        small = small or r.small_count_warning
        # Loop over the results of those rows.
        for pos, p_, u, l, z_ in zip(idx, r.p, r.ucl, r.lcl, r.z):
            # Store the proportion, the limits and the standardised value.
            pv[pos], uc[pos], lc[pos], zz[pos] = p_, u, l, z_
        # Check whether the limit is a trial one.
        if lim.is_trial:
            # If so, skip the rules because trial limits give no signals.
            continue
        # Start with no custom rules.
        custom = None
        # Check whether the chart uses custom rules.
        if chart["RULE_SET"] == rules.CUSTOM:
            # If so, fetch the rule rows.
            cr = await repo.fetch_chart_rules(chart_id)
            # Turn each row into a dictionary with its code, enabled flag and settings.
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      # Finish the list.
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        # Apply the warning rules to the standardised values.
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 # Pass the chart type and the custom rules.
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 # Pass the comparison setting.
                                 limit_comparison=appconfig.get_limit_comparison()):
            # Add each signal to the point where it was found.
            sg[idx[s_["point_index"]]].append({
                # Store the rule name, the side and how serious it is.
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                # Store the ids of the points that formed the pattern.
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    # Build the list of points as dictionaries.
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               # Store the sample size, the number of defectives and the proportion.
               "n": int(n[i]), "defectives": int(d[i]), "value": pv[i] if pv[i] is not None else float(d[i] / n[i]),
               # Store the limits, the standardised value and the reason if there is no limit.
               "ucl": uc[i], "lcl": lc[i], "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS",
               # Store the signals, the excluded flag and the limit id.
               "signals": sg[i], "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
               # Store the centre line and the empty subgroup fields, for every row.
               "cl": None if owner[i] < 0 else limits[owner[i]].cl, "subgroup_id": None, "xbar": None} for i in range(k)]
    # Start with no dispersion result.
    disp = None
    # Check whether the baseline is large enough and the proportion is valid.
    if pbar_base is not None and 0.0 < pbar_base < 1.0 and len(bd) >= 20:                 # below 20 samples the limits are trial and no dispersion verdict is given
        # If so, test whether the data varies more or less than expected.
        dd = dispersion_test(bd, bn, pbar_base)
        # Store the test result in a dictionary.
        disp = None if dd is None else {"chi2": dd.chi2, "df": dd.df, "sigma_z": dd.sigma_z, "verdict": dd.verdict}
    # Return the points, the limits, the query id and the dispersion result.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "dispersion": disp, "small": small}


# Define an async helper that builds the full P chart series.
async def _build_p_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Work out the points and limits first.
    e = await _p_points(chart, ctype, chart_id, t_from, t_to)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields that the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the dispersion result and the small-count flag.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": e["dispersion"], "small_count": e["small"]},
                   # Add the query id and no counts.
                   e["qid"], None)


# Define an async helper that builds the points of an NP chart.
async def _np_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    # Import the NP chart calculations.
    from app.spc.charts_attribute import constant_size, np_chart, validate_counts
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Load and check the inspection rows.
    f, qid = await _inspections(chart, t_from, t_to)
    # Take the defective counts and the sample sizes as numbers.
    d, n = f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Start by using the same rows as the baseline.
    bd, bn = d, n
    # Check whether a baseline window is set.
    if b_from is not None and b_to is not None:
        # If so, load the inspection rows of the baseline window.
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Use their counts and sizes as the baseline.
        bd, bn = bf["DEFECTIVES"].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Check that every sample has the same size, as an NP chart needs.
    constant_size(np.concatenate([bn, n]))                           # 409 UNEQUAL_SAMPLE_SIZE
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether limits are not frozen and the baseline has rows.
    if not frozen and len(bd):
        # If so, start a block to catch errors.
        try:
            # Work out the NP chart from the baseline.
            r = np_chart(bd, bn)
            # Build trial limits from it.
            limits = [SeriesLimit(None, r.cl, r.ucl, r.lcl, float(np.sqrt(r.n * r.pbar * (1 - r.pbar))), "binomial", True, None, None,
                                  # Add whether the lower limit was cut at zero and the sample size.
                                  lcl_is_clamped=r.lcl_is_clamped, n=r.n)]
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Do nothing and leave the limits empty.
            pass
    # Turn the inspection times into a clean series.
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Count the rows.
    k = len(f)
    # Start empty lists for the standardised values and the signals, and no small-count warning.
    zz, sg, small = [None] * k, [[] for _ in range(k)], False
    # Read the sample size from the first row, or from the baseline if there are no rows.
    size = int(n[0]) if k else (int(bn[0]) if len(bn) else 0)
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Find the rows that use this limit.
        idx = np.flatnonzero(owner == kk)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Store the sample size on the limit.
        lim.n = size
        # Work out whether the lower limit would go below zero.
        lim.lcl_is_clamped = bool(lim.cl - 3.0 * lim.sigma < 0.0)
        # Work out the NP chart for those rows with this limit's proportion.
        r = np_chart(d[idx], n[idx], pbar=lim.cl / size)
        # Remember a small-count warning if any limit gave one.
        small = small or r.small_count_warning
        # Loop over the results of those rows.
        for pos, z_ in zip(idx, r.z):
            # Store the standardised value.
            zz[pos] = z_
        # Check whether the limit is a trial one.
        if lim.is_trial:
            # If so, skip the rules because trial limits give no signals.
            continue
        # Start with no custom rules.
        custom = None
        # Check whether the chart uses custom rules.
        if chart["RULE_SET"] == rules.CUSTOM:
            # If so, fetch the rule rows.
            cr = await repo.fetch_chart_rules(chart_id)
            # Turn each row into a dictionary with its code, enabled flag and settings.
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      # Finish the list.
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        # Apply the warning rules to the standardised values.
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 # Pass the chart type and the custom rules.
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 # Pass the comparison setting.
                                 limit_comparison=appconfig.get_limit_comparison()):
            # Add each signal to the point where it was found.
            sg[idx[s_["point_index"]]].append({
                # Store the rule name, the side and how serious it is.
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                # Store the ids of the points that formed the pattern.
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    # Build the list of points as dictionaries.
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               # Store the sample size, the number of defectives and the value.
               "n": int(n[i]), "defectives": int(d[i]), "value": float(d[i]),
               # Store the standardised value, the reason if there is no limit, the signals and the excluded flag.
               "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i], "is_excluded": False,
               # Store the limit id and the centre line.
               "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": None if owner[i] < 0 else limits[owner[i]].cl,
               # Store the upper and lower limits.
               "ucl": None if owner[i] < 0 else limits[owner[i]].ucl, "lcl": None if owner[i] < 0 else limits[owner[i]].lcl,
               # Store the empty subgroup fields, for every row.
               "subgroup_id": None, "xbar": None} for i in range(k)]
    # Return the points, the limits, the query id and the small-count flag.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "small": small}


# Define an async helper that builds the full NP chart series.
async def _build_np_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Work out the points and limits first.
    e = await _np_points(chart, ctype, chart_id, t_from, t_to)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields that the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the empty ratio fields and the small-count flag, then the query id.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": None, "small_count": e["small"]}, e["qid"], None)


# Define an async helper that builds the points of a C chart.
async def _c_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    # Import the C chart calculations.
    from app.spc.charts_attribute import c_chart, constant_units
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Load and check the inspection rows for a count chart.
    f, qid = await _inspections(chart, t_from, t_to, "c")
    # Take the defect counts and the inspection sizes as numbers.
    c, u = f["DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Start by using the same rows as the baseline.
    bc, bu = c, u
    # Check whether a baseline window is set.
    if b_from is not None and b_to is not None:
        # If so, load the inspection rows of the baseline window.
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), "c")
        # Use their counts and sizes as the baseline.
        bc, bu = bf["DEFECTS"].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Check that every inspection has the same size, as a C chart needs.
    constant_units(np.concatenate([bu, u]))                          # 409 UNEQUAL_UNITS
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Start with no dispersion values.
    disp, disp_test = None, None
    # Check whether the baseline has any rows.
    if len(bc):
        # If so, start a block to catch errors.
        try:
            # Work out the C chart from the baseline.
            base = c_chart(bc)
            # Read how spread out the counts are compared with the expected spread.
            disp = base.dispersion_ratio
            # Start with no dispersion test.
            disp_test = None
            # Check whether there are enough rows and a positive average, to test for clusters.
            if len(bc) >= 2 and base.cbar > 0:                 # clustered defects: more variation between units than the Poisson model allows
                # If so, import the statistics library.
                from scipy import stats as _st
                # Work out the chi-squared value of the baseline.
                chi2 = float(np.sum((bc - base.cbar) ** 2) / base.cbar)
                # Work out the degrees of freedom.
                dfp = len(bc) - 1
                # Decide whether the counts vary too much, too little or as expected.
                verdict = ("overdispersed" if chi2 > _st.chi2.ppf(0.975, dfp) else "underdispersed" if chi2 < _st.chi2.ppf(0.025, dfp) else "poisson_ok")
                # Store the test result in a dictionary.
                disp_test = {"chi2": chi2, "df": dfp, "sigma_z": float(np.sqrt(chi2 / dfp)), "verdict": verdict}
            # Check whether the limits are not frozen.
            if not frozen:
                # If so, build trial limits from the baseline.
                limits = [SeriesLimit(None, base.cl, base.ucl, base.lcl, float(np.sqrt(base.cbar)), "poisson", True, None, None,
                                      # Add whether the lower limit was cut at zero.
                                      lcl_is_clamped=base.lcl_is_clamped)]
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Do nothing and leave the limits empty.
            pass
    # Turn the inspection times into a clean series.
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Count the rows.
    k = len(f)
    # Start empty lists for the standardised values and the signals, and no small-count warning.
    zz, sg, small = [None] * k, [[] for _ in range(k)], False
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Find the rows that use this limit.
        idx = np.flatnonzero(owner == kk)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Work out whether the lower limit would go below zero.
        lim.lcl_is_clamped = bool(lim.cl - 3.0 * lim.sigma < 0.0)
        # Work out the C chart for those rows with this limit's average.
        r = c_chart(c[idx], cbar=lim.cl)
        # Remember a small-count warning if any limit gave one.
        small = small or r.small_count_warning
        # Loop over the results of those rows.
        for pos, z_ in zip(idx, r.z):
            # Store the standardised value.
            zz[pos] = z_
        # Check whether the limit is a trial one.
        if lim.is_trial:
            # If so, skip the rules because trial limits give no signals.
            continue
        # Start with no custom rules.
        custom = None
        # Check whether the chart uses custom rules.
        if chart["RULE_SET"] == rules.CUSTOM:
            # If so, fetch the rule rows.
            cr = await repo.fetch_chart_rules(chart_id)
            # Turn each row into a dictionary with its code, enabled flag and settings.
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      # Finish the list.
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        # Apply the warning rules to the standardised values.
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 # Pass the chart type and the custom rules.
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 # Pass the comparison setting.
                                 limit_comparison=appconfig.get_limit_comparison()):
            # Add each signal to the point where it was found.
            sg[idx[s_["point_index"]]].append({
                # Store the rule name, the side and how serious it is.
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                # Store the ids of the points that formed the pattern.
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    # Build the list of points as dictionaries, one for every inspection row.
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               # Store the number of defects, the standardised value and the reason if there is no limit, then the signals.
               "value": float(c[i]), "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i],
               # Store the excluded flag and the id of the limit that applies.
               "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
               # Store the centre line and the upper limit that apply, or none.
               "cl": None if owner[i] < 0 else limits[owner[i]].cl, "ucl": None if owner[i] < 0 else limits[owner[i]].ucl,
               # Store the lower limit and the empty subgroup fields, for every row.
               "lcl": None if owner[i] < 0 else limits[owner[i]].lcl, "subgroup_id": None, "xbar": None} for i in range(k)]
    # Return the points, the limits, the query id, the small-count flag and the dispersion values.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "small": small, "dispersion_ratio": disp, "dispersion_test": disp_test}


# Define an async helper that builds the full C chart series.
async def _build_c_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Work out the points and limits first.
    e = await _c_points(chart, ctype, chart_id, t_from, t_to)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields that the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the dispersion test result and the small-count flag.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": e.get("dispersion_test"), "small_count": e["small"],
                    # Add the dispersion ratio, then the query id and no counts.
                    "dispersion_ratio": e["dispersion_ratio"]}, e["qid"], None)


# Define an async helper that builds the points of a U chart.
async def _u_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    # Import the U chart calculation.
    from app.spc.charts_attribute import u_chart
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Load and check the inspection rows for a count chart.
    f, qid = await _inspections(chart, t_from, t_to, "c")
    # Take the defect counts and the inspection sizes as numbers.
    c, u = f["DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Start by using the same rows as the baseline.
    bc, bu = c, u
    # Check whether a baseline window is set.
    if b_from is not None and b_to is not None:
        # If so, load the inspection rows of the baseline window.
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), "c")
        # Use their counts and sizes as the baseline.
        bc, bu = bf["DEFECTS"].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Start with no dispersion result.
    disp = None
    # Check whether the baseline has any rows.
    if len(bc):
        # If so, start a block to catch errors.
        try:
            # Work out the U chart from the baseline.
            base = u_chart(bc, bu)
            # Read its dispersion test.
            d0 = base.dispersion
            # Store the test result in a dictionary, or none if there is no test.
            disp = None if d0 is None else {"chi2": d0.chi2, "df": d0.df, "sigma_z": d0.sigma_z, "verdict": d0.verdict}
            # Check whether the limits are not frozen.
            if not frozen:
                # If so, work out the half-width of the limits from the average sample size.
                half = 3.0 * float(np.sqrt(base.ubar / bu.mean()))
                # Build trial limits with the lower limit cut at zero.
                limits = [SeriesLimit(None, base.ubar, base.ubar + half, max(0.0, base.ubar - half), float(np.sqrt(base.ubar)), "poisson",
                                      # Mark them as trial.
                                      True, None, None)]
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Do nothing and leave the limits empty.
            pass
    # Turn the inspection times into a clean series.
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Count the rows.
    k = len(f)
    # Start empty lists for the values, the limits, the standardised values and the signals.
    uv, uc, lc, zz, sg = [None] * k, [None] * k, [None] * k, [None] * k, [[] for _ in range(k)]
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Find the rows that use this limit.
        idx = np.flatnonzero(owner == kk)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Work out the U chart for those rows with this limit's average.
        r = u_chart(c[idx], u[idx], ubar=lim.cl)
        # Loop over the results of those rows.
        for pos, a, b_, l_, z_ in zip(idx, r.u, r.ucl, r.lcl, r.z):
            # Store the value, the limits and the standardised value.
            uv[pos], uc[pos], lc[pos], zz[pos] = a, b_, l_, z_
        # Check whether the limit is a trial one.
        if lim.is_trial:
            # If so, skip the rules because trial limits give no signals.
            continue
        # Start with no custom rules.
        custom = None
        # Check whether the chart uses custom rules.
        if chart["RULE_SET"] == rules.CUSTOM:
            # If so, fetch the rule rows.
            cr = await repo.fetch_chart_rules(chart_id)
            # Turn each row into a dictionary with its code, enabled flag and settings.
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      # Finish the list.
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        # Apply the warning rules to the standardised values.
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 # Pass the chart type and the custom rules.
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 # Pass the comparison setting.
                                 limit_comparison=appconfig.get_limit_comparison()):
            # Add each signal to the point where it was found.
            sg[idx[s_["point_index"]]].append({
                # Store the rule name, the side and how serious it is.
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                # Store the ids of the points that formed the pattern.
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    # Build the list of points as dictionaries.
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               # Store the units, the defects, the value and the upper limit.
               "units": float(u[i]), "defects": int(c[i]), "value": uv[i] if uv[i] is not None else float(c[i] / u[i]), "ucl": uc[i],
               # Store the lower limit, the standardised value, the reason if there is no limit, and the signals.
               "lcl": lc[i], "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i],
               # Store the excluded flag and the limit id.
               "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
               # Store the centre line and the empty subgroup fields, for every row.
               "cl": None if owner[i] < 0 else limits[owner[i]].cl, "subgroup_id": None, "xbar": None} for i in range(k)]
    # Work out the expected count of each sample from its limit.
    exp = [limits[owner[i]].cl * float(u[i]) for i in range(k) if owner[i] >= 0 and limits[owner[i]].cl is not None]
    # Mark the result as small when any expected count is below 5.
    small = bool(exp and min(exp) < 5.0)                  # expected count per sample below 5: the normal limits are rough, exact (Poisson) limits are recommended
    # Mark the result as rare when any expected count is below 1.
    rare = bool(exp and min(exp) < 1.0)                   # below 1: a rare event, a U chart cannot work (G or T chart)
    # Return the points, the limits, the query id, the dispersion result and the two flags.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "dispersion": disp, "small": small, "rare": rare}


# Define an async helper that builds the full U chart series.
async def _build_u_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Work out the points and limits first.
    e = await _u_points(chart, ctype, chart_id, t_from, t_to)
    # Suggest the Laney U chart when the counts vary more than expected.
    warnings = ["USE_LANEY_U"] if e["dispersion"] and e["dispersion"]["verdict"] == "overdispersed" else []
    # Check whether the events are rare.
    if e.get("rare"):
        # If so, add a warning that suggests a G or T chart.
        warnings.append("RARE_EVENT_USE_G_OR_T_CHART")
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the warnings and the empty fields that the screen expects.
                    "bad_subgroup_ids": [], "warnings": warnings, "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the dispersion result and the small-count flag, then the query id.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": e["dispersion"], "small_count": e.get("small")}, e["qid"], None)


# Define an async helper that builds the points of a Laney chart.
async def _laney_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    # Import the Laney chart calculation.
    from app.spc.charts_attribute import laney_pp_and_up
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Read whether this is the proportion (P) or the count (U) family.
    fam = ctype.laney
    # Pick the kind of inspection rows to load.
    kind = "p" if fam == "P" else "c"
    # Load and check the inspection rows.
    f, qid = await _inspections(chart, t_from, t_to, kind)
    # Pick the column that holds the counts, and the column that holds the sample size.
    cn, sz = ("DEFECTIVES" if fam == "P" else "DEFECTS"), "SAMPLE_SIZE"
    # Take the counts and the sample sizes as numbers.
    x, n = f[cn].to_numpy(dtype="float64"), f[sz].to_numpy(dtype="float64")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Start by using the same rows as the baseline.
    bx, bn = x, n
    # Check whether a baseline window is set.
    if b_from is not None and b_to is not None:
        # If so, load the inspection rows of the baseline window.
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), kind)
        # Use their counts and sizes as the baseline.
        bx, bn = bf[cn].to_numpy(dtype="float64"), bf[sz].to_numpy(dtype="float64")
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Start with no dispersion result and treat the limits as trial.
    disp, trial = None, True
    # Start a block to catch errors.
    try:
        # Work out the Laney centre and spread from the baseline.
        base = laney_pp_and_up(fam, bx, bn)
        # Remember whether the baseline is only enough for trial limits.
        trial = base.is_trial
        # Read its dispersion test.
        d0 = base.dispersion
        # Store the test result in a dictionary, or none if there is no test.
        disp = None if d0 is None else {"chi2": d0.chi2, "df": d0.df, "sigma_z": d0.sigma_z, "chi2_low": d0.chi2_low,
                                        # Add the rest of the test values and the chart it recommends.
                                        "chi2_high": d0.chi2_high, "verdict": d0.verdict, "recommended_chart": d0.recommended_chart}
        # Check whether the limits are not frozen.
        if not frozen:
            # If so, work out the standard error of one sample.
            se = float(np.sqrt(base.center * (1 - base.center) / bn.mean())) if fam == "P" else float(np.sqrt(base.center / bn.mean()))
            # Work out the half-width of the limits, widened by the extra spread.
            half = 3.0 * base.sigma_z * se
            # Build trial limits, keeping a proportion upper limit at most 1.
            limits = [SeriesLimit(None, base.center, min(1.0, base.center + half) if fam == "P" else base.center + half,
                                  # Keep the lower limit at least 0 and mark them as trial.
                                  max(0.0, base.center - half), base.sigma_z, "laney", True, None, None)]
    # If the data has no variation or too few rows, handle the error.
    except (ZeroVariance, InsufficientData):
        # Do nothing and leave the limits empty.
        pass
    # Turn the inspection times into a clean series.
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Count the rows.
    k = len(f)
    # Start empty lists for the values, the limits, the standardised values and the signals.
    val, uc, lc, zz, sg = [None] * k, [None] * k, [None] * k, [None] * k, [[] for _ in range(k)]
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Find the rows that use this limit.
        idx = np.flatnonzero(owner == kk)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Work out the Laney chart for those rows with this limit's centre and spread.
        r = laney_pp_and_up(fam, x[idx], n[idx], center=lim.cl, sigma_z=lim.sigma)
        # Loop over the results of those rows.
        for pos, a, b_, l_, z_ in zip(idx, r.value, r.ucl, r.lcl, r.z):
            # Store the value, the limits and the standardised value.
            val[pos], uc[pos], lc[pos], zz[pos] = a, b_, l_, z_
        # Check whether the limit is a trial one.
        if lim.is_trial:
            # If so, skip the rules because trial limits give no signals.
            continue
        # Start with no custom rules.
        custom = None
        # Check whether the chart uses custom rules.
        if chart["RULE_SET"] == rules.CUSTOM:
            # If so, fetch the rule rows.
            cr = await repo.fetch_chart_rules(chart_id)
            # Turn each row into a dictionary with its code, enabled flag and settings.
            custom = [{"rule_code": q["RULE_CODE"], "enabled": bool(q["ENABLED"]), "params": q["PARAMS"]}
                      # Finish the list.
                      for q in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        # Scale the standardised values so that the limits sit at plus and minus 3.
        zs = np.asarray([zz[i] for i in idx]) / lim.sigma                   # the chart limits are +/- 3 sigma_z in z
        # Apply the warning rules to the scaled values.
        for s_ in rules.evaluate(zs, 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0, chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 # Pass the comparison setting.
                                 limit_comparison=appconfig.get_limit_comparison()):
            # Add each signal to the point where it was found.
            sg[idx[s_["point_index"]]].append({
                # Store the rule name, the side and how serious it is.
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                # Store the ids of the points that formed the pattern.
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    # Start an empty list of points.
    points = []
    # Loop over every row.
    for i in range(k):
        # Look up which limit row applies to it.
        o = owner[i]
        # Build the point as a dictionary with its ids and time.
        pt = {"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
              # Store its value, limits and standardised value.
              "value": val[i] if val[i] is not None else float(x[i] / n[i]), "ucl": uc[i], "lcl": lc[i], "z": zz[i],
              # Store the reason if there is no limit, its signals and the excluded flag.
              "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i], "is_excluded": False,
              # Store the limit id, the centre line and the empty subgroup fields.
              "limit_id": None if o < 0 else limits[o].limit_id, "cl": None if o < 0 else limits[o].cl, "subgroup_id": None, "xbar": None}
        # Add the sample size and defectives for the P family, or units and defects for the U family.
        pt.update({"n": int(n[i]), "defectives": int(x[i])} if fam == "P" else {"units": float(n[i]), "defects": int(x[i])})
        # Add the point to the list.
        points.append(pt)
    # Return the points, the limits, the query id and the dispersion result.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "dispersion": disp}


# Define an async helper that builds the full Laney chart series.
async def _build_laney_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Work out the points and limits first.
    e = await _laney_points(chart, ctype, chart_id, t_from, t_to)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields that the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the dispersion result, then the query id and no counts.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": e["dispersion"]}, e["qid"], None)


# Define an async helper that builds the points of a standardised attribute chart.
async def _zattr_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    # Import the standardised chart calculation.
    from app.spc.charts_attribute import standardized_p_or_u_chart_z_chart
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Import the fixed-limit check.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Read whether this is the proportion (P) or the count (U) family.
    fam = ctype.zattr
    # Pick the kind of inspection rows to load.
    kind = "p" if fam == "P" else "c"
    # Load and check the inspection rows.
    f, qid = await _inspections(chart, t_from, t_to, kind)
    # Pick the column that holds the counts.
    cn = "DEFECTIVES" if fam == "P" else "DEFECTS"
    # Take the counts and the sample sizes as numbers.
    x, n = f[cn].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Start by using the same rows as the baseline.
    bx, bn = x, n
    # Check whether a baseline window is set.
    if b_from is not None and b_to is not None:
        # If so, load the inspection rows of the baseline window.
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), kind)
        # Use their counts and sizes as the baseline.
        bx, bn = bf[cn].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether limits are not frozen and the baseline has rows.
    if not frozen and len(bx):
        # If so, start a block to catch errors.
        try:
            # Work out the standardised chart from the baseline.
            b = standardized_p_or_u_chart_z_chart(fam, bx, bn)
            # Work out the standard error of one sample.
            se = float(np.sqrt(b.center_raw * (1 - b.center_raw) / bn.mean())) if fam == "P" else float(np.sqrt(b.center_raw / bn.mean()))
            # Work out the spread of one reading.
            sig = float(np.sqrt(b.center_raw * (1 - b.center_raw))) if fam == "P" else float(np.sqrt(b.center_raw))
            # Build trial limits three standard errors around the centre.
            limits = [SeriesLimit(None, b.center_raw, b.center_raw + 3 * se, max(0.0, b.center_raw - 3 * se), sig,
                                  # Name the distribution (binomial or Poisson) and mark them as trial.
                                  "binomial" if fam == "P" else "poisson", True, None, None)]
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Do nothing and leave the limits empty.
            pass
    # Turn the inspection times into a clean series.
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Count the rows.
    k = len(f)
    # Start empty lists for the raw values, standardised values, expected counts, cautions and signals.
    raw, zz, ex, ca, sg = [None] * k, [None] * k, [None] * k, [None] * k, [[] for _ in range(k)]
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Find the rows that use this limit.
        idx = np.flatnonzero(owner == kk)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Work out the standardised values for those rows with this limit's centre.
        r = standardized_p_or_u_chart_z_chart(fam, x[idx], n[idx], center=lim.cl)
        # Loop over the results of those rows.
        for pos, v, z_, e_, c_ in zip(idx, r.value, r.z, r.expected_count, r.caution):
            # Store the raw value, the standardised value, the expected count and the caution flag.
            raw[pos], zz[pos], ex[pos], ca[pos] = v, z_, e_, c_
        # Check whether the limit is a trial one.
        if lim.is_trial:
            # If so, skip the rules because trial limits give no signals.
            continue
        # Pick the rows where the expected count is large enough for the zone and run rules.
        ok = [i for i in idx if not ca[i]]                              # zone and run rules only where the expected count is 5 or more
        # Start with no custom rules.
        custom = None
        # Check whether the chart uses custom rules.
        if chart["RULE_SET"] == rules.CUSTOM:
            # If so, fetch the rule rows.
            cr = await repo.fetch_chart_rules(chart_id)
            # Turn each row into a dictionary with its code, enabled flag and settings.
            custom = [{"rule_code": q["RULE_CODE"], "enabled": bool(q["ENABLED"]), "params": q["PARAMS"]}
                      # Finish the list.
                      for q in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        # Check whether there are any rows to apply the rules to.
        if ok:
            # If so, apply the warning rules to their standardised values.
            for s_ in rules.evaluate(np.asarray([zz[i] for i in ok]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0, chart_type=chart["CHART_TYPE"],
                                     # Pass the custom rules and the comparison setting.
                                     custom_rules=custom, limit_comparison=appconfig.get_limit_comparison()):
                # Add each signal to the point where it was found.
                sg[ok[s_["point_index"]]].append({
                    # Store the rule name, the side and how serious it is.
                    "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                    # Store the ids of the points that formed the pattern.
                    "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[ok[j]]) for j in s_["pattern_indices"]]})
        # Pick the rows with a small expected count, which only signal beyond the limits.
        low = [i for i in idx if ca[i]]                                 # caution points still signal beyond +/-3 (strict)
        # Check whether there are any.
        if low:
            # If so, check which of them are beyond plus or minus 3.
            sides = fixed_limits_phase_ii([zz[i] for i in low], 3.0, -3.0, appconfig.get_limit_comparison())
            # Loop over those rows and their results.
            for i, side in zip(low, sides):
                # Check whether the row is beyond a limit.
                if side:
                    # If so, add a signal on the upper or lower side.
                    sg[i].append({"rule_code": "beyond_limit", "side": "UPPER" if side == "high" else "LOWER", "severity": "high",
                                  # Mark it as serious and name the point.
                                  "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[i])]})
    # Start an empty list of points.
    points = []
    # Loop over every row.
    for i in range(k):
        # Look up which limit row applies to it.
        o = owner[i]
        # Build the point as a dictionary with its ids and time.
        pt = {"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
              # Store its count, raw value and standardised value.
              "count": int(x[i]), "raw_value": raw[i] if raw[i] is not None else float(x[i] / n[i]), "value": zz[i] if zz[i] is not None else 0.0,
              # Store the reason if there is no limit, the expected count and the caution flag.
              "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "expected_count": ex[i], "caution": ca[i],
              # Store its signals, the excluded flag, the limit id and the centre line.
              "signals": sg[i], "is_excluded": False, "limit_id": None if o < 0 else limits[o].limit_id, "cl": 0.0 if o >= 0 else None,
              # Store the fixed limits at plus and minus 3, and the empty subgroup fields.
              "ucl": 3.0 if o >= 0 else None, "lcl": -3.0 if o >= 0 else None, "subgroup_id": None, "xbar": None}
        # Add the sample size for the P family, or the units for the U family.
        pt.update({"n": int(n[i])} if fam == "P" else {"units": float(n[i])})
        # Add the point to the list.
        points.append(pt)
    # Return the points, the limits, the query id and no counts.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None}


# Define an async helper that builds the full standardised attribute chart series.
async def _build_zattr_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Work out the points and limits first.
    e = await _zattr_points(chart, ctype, chart_id, t_from, t_to)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add a caution warning if any point has a small expected count.
                    "bad_subgroup_ids": [], "warnings": ["CAUTION_SMALL_EXPECTED_COUNT"] if any(p["caution"] for p in e["points"]) else [],
                    # Add the empty fields that the screen expects.
                    "ratio": None, "normality_warning": None, "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None},
                   # Add the query id and no counts.
                   e["qid"], None)


# Define an async helper that loads the events used by a G or T chart.
async def _g_events(chart, lo: datetime, hi: datetime, continuous: bool = False, config=None):
    # Explain what the function returns and how the gaps are measured.
    """FACT_EVENT rows of the chart's machine in [lo, hi), ordered by STARTED_AT then EVENT_ID, with the gap since the previous event
    (whole configured units for the G chart, fractional units for the T chart); the first event has no gap."""
    # Read the time unit and the event types from the settings.
    unit, types = config() if config else (appconfig.get_t_chart_config() if continuous else appconfig.get_g_chart_config())
    # Import the helper that cleans event type names.
    from app.spc.subgroups import normalise_event_type
    # Look up the machine of the chart's parameter.
    machine = ((await repo.fetch_parameter(chart["PARAM_ID"])).row or {}).get("MACHINE_ID")
    # Fetch the events of that machine in the window.
    ev = (await repo.fetch_events(machine, lo, hi)).frame
    # Keep only events that started inside the window.
    ev = ev[pd.to_datetime(ev["STARTED_AT"]).between(pd.Timestamp(lo), pd.Timestamp(hi), inclusive="left")] if len(ev) else ev
    # Check whether specific event types were chosen.
    if types:
        # If so, clean their names into a set.
        want = {normalise_event_type(t) for t in types}
        # Keep only the events of those types.
        ev = ev[[normalise_event_type(t) in want for t in ev["EVENT_TYPE"]]]
    # Sort the events by start time, then by id.
    ev = ev.assign(STARTED_AT=pd.to_datetime(ev["STARTED_AT"])).sort_values(["STARTED_AT", "EVENT_ID"], kind="stable").reset_index(drop=True)
    # Look up how many seconds one gap unit is.
    secs = appconfig.GAP_UNIT_SECONDS[unit]
    # Pick how gaps are turned into numbers: whole units for G, fractional units for T.
    conv = (lambda x: float(x)) if continuous else (lambda x: int(np.floor(x)))
    # Work out the gap between each event and the one before it, with none for the first event.
    gaps = [None] + [conv((b - a).total_seconds() / secs) for a, b in zip(ev["STARTED_AT"][:-1], ev["STARTED_AT"][1:])]
    # Return the events, the gaps and the seconds per unit.
    return ev, gaps, secs


# Define an async helper that builds the points of a G chart.
async def _g_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, limit_form: str = "probability"):
    # Import the G chart calculations.
    from app.spc.charts_attribute import g_chart, g_chart_signals, g_limits
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Work out whether a baseline window is set.
    has_base = b_from is not None and b_to is not None
    # Choose where to start loading events: early enough to cover the baseline.
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    # Load the events with their gaps.
    ev, gaps, secs = await _g_events(chart, lo, t_to)
    # Turn the event start times into a clean series.
    times = pd.Series(ev["STARTED_AT"]).reset_index(drop=True)
    # Collect the gaps that fall inside the baseline window.
    base_gaps = [g for g, t in zip(gaps, times) if g is not None and (not has_base or (b_from <= t < b_to))]
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether limits are not frozen and the baseline has gaps.
    if not frozen and base_gaps:
        # If so, start a block to catch errors.
        try:
            # Work out the G chart from the baseline gaps.
            r = g_chart(base_gaps, limit_form)
            # Build trial limits from it.
            limits = [SeriesLimit(None, r.cl, r.ucl, r.lcl, float(np.sqrt(r.gbar * (r.gbar + 1))), "geometric", True, None, None)]
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Do nothing and leave the limits empty.
            pass
    # Work out which limit applies to each event.
    owner = _owners(times, limits)
    # Count the events.
    k = len(ev)
    # Start an empty list of signals for each event.
    sg = [[] for _ in range(k)]
    # Start an empty store for each limit's values.
    cache = {}
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Work out the upper and lower limits and the other values from the centre line.
        ucl, lcl, med, p_hat, p5, _ts3, _cl = g_limits(lim.cl, limit_form)
        # Store them on the limit.
        lim.ucl, lim.lcl, lim.median, lim.p_hat, lim.limit_form = ucl, lcl, med, p_hat, limit_form
        # Remember whether the lower limit was cut at zero.
        lim.lcl_is_clamped = bool(_cl)
        # Keep the limits and the fifth percentile for later.
        cache[kk] = (ucl, lcl, p5)
        # Find the events that use this limit and have a gap.
        idx = [i for i in np.flatnonzero(owner == kk) if gaps[i] is not None]
        # Check whether there are none, or the limit is a trial one.
        if not idx or lim.is_trial:
            # If so, move on because there is nothing to judge.
            continue
        # Check the gaps of those events for signals.
        for pos, flags in zip(idx, g_chart_signals([gaps[i] for i in idx], ucl, lcl, p5)):
            # Loop over each flag found for an event.
            for fl in flags:
                # Pick the rule name for the flag.
                code = {"high": "beyond_limit", "low": "beyond_limit", "two_low": "G_TWO_LOW_GAPS"}[fl]
                # Pick the upper or lower side.
                side = "UPPER" if fl == "high" else "LOWER"
                # Add the signal to the event, naming the event as the pattern.
                sg[pos].append({"rule_code": code, "side": side, "severity": "high", "pattern_point_ids": [int(ev["EVENT_ID"].iloc[pos])]})
    # Keep the events that have a gap and are inside the window the user asked for.
    keep = [i for i in range(k) if gaps[i] is not None and times.iloc[i] >= pd.Timestamp(t_from)]
    # Build the list of points as dictionaries, with ids, time and gap.
    points = [{"point_id": int(ev["EVENT_ID"].iloc[i]), "event_id": int(ev["EVENT_ID"].iloc[i]), "t": times.iloc[i], "value": float(gaps[i]),
               # Store the empty standardised fields, the signals and the excluded flag.
               "z": None, "z_reason_code": None, "signals": sg[i], "is_excluded": False,
               # Store the limit id and the centre line.
               "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": None if owner[i] < 0 else limits[owner[i]].cl,
               # Store the upper and lower limits.
               "ucl": None if owner[i] < 0 else limits[owner[i]].ucl, "lcl": None if owner[i] < 0 else limits[owner[i]].lcl,
               # Store the empty subgroup fields, for every kept event.
               "subgroup_id": None, "n": None, "xbar": None} for i in keep]
    # Start with no open gap.
    open_gap = None
    # Check whether there are events and limits.
    if k and limits:
        # If so, take the most recent limit.
        last = limits[-1]
        # Count the units since the last event until the end of the window.
        units = int(np.floor((pd.Timestamp(t_to) - times.iloc[-1]).total_seconds() / secs))
        # Store that count and whether it is already above the upper limit.
        open_gap = {"units_since_last_event": units, "above_ucl": bool(units > last.ucl)}
    # Return the points, the limits, the query id and the open gap.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": None, "open_gap": open_gap}


# Define an async helper that builds the full G chart series.
async def _build_g_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, limit_form: str = "probability") -> Outcome:
    # Work out the points and limits first.
    e = await _g_points(chart, ctype, chart_id, t_from, t_to, limit_form)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add a warning when the three sigma form was chosen, because it gives false alarms.
                    "bad_subgroup_ids": [], "warnings": ["THREE_SIGMA_FALSE_ALARM_ABOUT_1_8_PCT"] if limit_form == "three_sigma" else [], "ratio": None,
                    # Add the empty fields that the screen expects.
                    "normality_warning": None, "autocorrelation": None,
                    # Add the open gap, then the query id and no counts.
                    "sigma_mr": None, "ratio_overall_to_mr": None, "open_gap": e["open_gap"]}, e["qid"], None)


# Define a function that swaps three sigma limits for exact limits.
def _apply_exact_limits(ctype, out: Outcome) -> Outcome:
    # Explain how the exact limits work and what the function changes.
    """limit_form=probability on P / NP / C / U: replace the 3-sigma limits by exact binomial / Poisson limits. A point signals (beyond_limit)
    when its count is above the exact UCL or below the exact LCL (none when P(X=0) > alpha/2); other rules on z are kept. Plotted units
    are kept (p / u are counts over n), the integer count limits go to ucl_count / lcl_count. The limit-level ucl / lcl, achieved alphas and
    three_sigma_ucl are for the mean sample size of the owned points."""
    # Import the exact limit calculation.
    from app.spc.charts_attribute import exact_probability_limits
    # Take the series data from the result.
    d = out.data
    # Collect the real (non-trial) limits by their ids.
    by_id = {l.limit_id: l for l in d["limits"] if not l.is_trial}
    # Find the trial limit, if there is one.
    trial = next((l for l in d["limits"] if l.is_trial), None)
    # Start an empty store for the sizes of the points of each limit.
    sizes: dict[int, list[float]] = {}
    # Loop over every point.
    for p in d["points"]:
        # Check whether the point has no centre line.
        if p.get("cl") is None:
            # If so, skip it.
            continue
        # Find the limit that applies to the point, or the trial limit.
        lim = by_id.get(p["limit_id"]) if p["limit_id"] is not None else trial
        # Check whether there is no limit.
        if lim is None:
            # If so, skip the point.
            continue
        # Check whether this is a P or NP chart.
        if ctype.p_chart or ctype.np_chart:
            # If so, read the sample size and the defective count.
            n, x = int(p["n"]), float(p["defectives"])
            # Work out the expected count for this sample.
            mean_ = lim.cl * n if ctype.p_chart else lim.cl * n / (lim.n or n)
            # Work out the exact limits from the binomial model.
            r = exact_probability_limits("binomial", mean_, n)
            # Pick the scale for turning counts back into plotted units.
            scale = n if ctype.p_chart else 1
        # Otherwise this is a count chart.
        else:
            # Read the units of the point.
            units = float(p.get("units") or 1.0)
            # Read the count of the point.
            x = float(p["defects"]) if ctype.u_chart else float(p["value"])
            # Work out the exact limits from the Poisson model.
            r = exact_probability_limits("poisson", lim.cl * units if ctype.u_chart else lim.cl)
            # Pick the scale for turning counts back into plotted units.
            scale = units if ctype.u_chart else 1
        # Store the exact limits as counts.
        p["ucl_count"], p["lcl_count"] = r.ucl, r.lcl
        # Store the exact limits in plotted units, with zero when there is no lower limit.
        p["ucl"], p["lcl"] = r.ucl / scale, (0.0 if r.lcl is None else r.lcl / scale)
        # Remember the sample size or units of this point for its limit.
        sizes.setdefault(id(lim), []).append(int(p["n"]) if (ctype.p_chart or ctype.np_chart) else float(p.get("units") or 1.0))
        # Check whether the limit is a real one.
        if not lim.is_trial:
            # If so, remove the old beyond-limit signals.
            p["signals"] = [s for s in p["signals"] if s["rule_code"] != "beyond_limit"]
            # Check the count against the exact upper and lower limits.
            for flag, side in ((x > r.ucl, "UPPER"), (r.lcl is not None and x < r.lcl, "LOWER")):
                # Check whether the count is outside a limit.
                if flag:
                    # If so, add a beyond-limit signal.
                    p["signals"].append({"rule_code": "beyond_limit", "side": side, "severity": "high", "pattern_point_ids": [p["point_id"]]})
    # Loop over every limit.
    for lim in d["limits"]:
        # Look up the sizes of its points.
        sc = sizes.get(id(lim))
        # Check whether there are none.
        if not sc:
            # If so, move on.
            continue
        # Work out the average size.
        m = float(np.mean(sc))
        # Start a block to catch errors.
        try:
            # Check whether this is a P or NP chart.
            if ctype.p_chart or ctype.np_chart:
                # If so, round the average sample size to a whole number of at least 1.
                n = max(1, int(round(m)))
                # Work out the exact limits from the binomial model.
                r = exact_probability_limits("binomial", lim.cl * n if ctype.p_chart else lim.cl * n / (lim.n or n), n)
                # Pick the scale for turning counts back into plotted units.
                div = n if ctype.p_chart else 1
            # Otherwise this is a count chart.
            else:
                # Work out the exact limits from the Poisson model.
                r = exact_probability_limits("poisson", lim.cl * m if ctype.u_chart else lim.cl)
                # Pick the scale for turning counts back into plotted units.
                div = m if ctype.u_chart else 1
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Skip this limit and go to the next one.
            continue
        # Store the exact limits in plotted units, with zero when there is no lower limit.
        lim.ucl, lim.lcl = r.ucl / div, (0.0 if r.lcl is None else r.lcl / div)
        # Remember whether the lower limit was cut at zero.
        lim.lcl_is_clamped = r.lcl is None
        # Mark the limit as an exact probability limit.
        lim.limit_form = "probability"
        # Store the real alpha levels reached and the old three sigma upper limit.
        lim.achieved_alpha_upper, lim.achieved_alpha_lower, lim.three_sigma_ucl = r.achieved_alpha_upper, r.achieved_alpha_lower, r.three_sigma_ucl / div
    # Return the changed result.
    return out


# Define an async helper that counts good items between defective events.
async def _ccc_counts(chart, lo: datetime, hi: datetime):
    # Explain what the function returns and how the counts are made.
    """(events, counts, times, inspections, warnings): for each defective event (FACT_EVENT of CCC_EVENT_TYPES) the conforming items inspected
    since the previous one = sum of SAMPLE_SIZE of the inspections in (previous event, this event] minus the defective itself (floored at 0,
    flagged COUNT_FLOORED). The first event has no count. Counting by time makes lot-number resets irrelevant."""
    # Read the defective event types from the settings.
    types, _k = appconfig.get_ccc_config()
    # Load the defective events of the machine.
    ev, _g, _s = await _g_events(chart, lo, hi, config=lambda: ("days", types))
    # Load the inspection rows of the parameter.
    f, _q = await _inspections(chart, lo, hi, "d")
    # Take the inspection times as a plain array.
    it = pd.to_datetime(f["INSPECTED_AT"]).to_numpy()
    # Take the sample sizes as numbers.
    size = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Turn the event start times into a clean series.
    times = pd.Series(ev["STARTED_AT"]).reset_index(drop=True)
    # Start with an empty count for the first event and a flag that says no count was raised to zero.
    counts, floored = [None], False
    # Loop over each pair of one event and the next.
    for a, b in zip(times[:-1], times[1:]):
        # Add up the sample sizes between the two events and take off the defective item itself.
        units = float(size[(it > np.datetime64(a)) & (it <= np.datetime64(b))].sum()) - 1.0
        # Remember if any count went below zero.
        floored = floored or units < 0
        # Store the count, raised to zero if it was negative.
        counts.append(max(0, int(round(units))))
    # Return the events, counts, times, inspections and a warning if a count was raised to zero.
    return ev, counts, times, f, ["COUNT_FLOORED"] if floored else []


# Define an async helper that builds the full CCC chart series.
async def _build_ccc_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, p0: float | None) -> Outcome:
    # Import the CCC chart calculations.
    from app.spc.charts_attribute import ccc_limits, cumulative_count_of_conforming_ccc_chart as ccc
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Check whether p0 was given and is not strictly between 0 and 1.
    if p0 is not None and not (0.0 < p0 < 1.0):
        # If so, stop with an error.
        raise InvalidInput("p0 must be strictly between 0 and 1")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Work out whether a baseline window is set.
    has_base = b_from is not None and b_to is not None
    # Choose where to start loading events: early enough to cover the baseline.
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    # Load the events and the counts between them.
    ev, counts, times, f, warnings = await _ccc_counts(chart, lo, t_to)
    # Count the events.
    k = len(ev)
    # Collect the counts that fall inside the baseline window.
    base = [c for c, t in zip(counts, times) if c is not None and (not has_base or (b_from <= t < b_to))]
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Check whether p0 was given.
    if p0 is not None:
        # If so, work out the limits from p0.
        r = ccc(p0=p0)
        # Use them as the only limit and treat them as configured, not trial.
        limits = [SeriesLimit(None, 1.0 / p0 - 1.0, r.ucl, r.lcl, 0.0, "ccc_configured", False, None, None)]
    # Otherwise, check whether there are no limits and the baseline has counts.
    elif not limits and base:
        # If so, start a block to catch errors.
        try:
            # Work out the CCC chart from the baseline counts.
            r = ccc(base)
            # Build trial limits from it.
            limits = [SeriesLimit(None, r.nbar, r.ucl, r.lcl, float(np.sqrt(r.nbar * (r.nbar + 1))), "ccc_geometric", True, None, None)]
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Do nothing and leave the limits empty.
            pass
    # Work out which limit applies to each event.
    owner = _owners(times, limits)
    # Read how many counts below the median in a row make a run signal.
    run_k = appconfig.get_ccc_config()[1]
    # Start an empty list of signals for each event.
    sg = [[] for _ in range(k)]
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Work out the chance of a defective item from the centre line.
        lim.p0 = 1.0 / (lim.cl + 1.0)
        # Set the false alarm level to 0.0027.
        lim.alpha = 0.0027
        # Work out the upper limit, the median and the lower limit.
        lim.ucl, lim.median, lim.lcl = ccc_limits(lim.p0)
        # Note whether a low signal is even possible.
        lim.low_signal_possible = lim.lcl >= 1.0
        # Find the events that use this limit and have a count.
        idx = [i for i in np.flatnonzero(owner == kk) if counts[i] is not None]
        # Check whether the limit is a trial one.
        if lim.is_trial or lim.baseline_is_trial:
            # If so, move on because trial limits give no signals.
            continue
        # Start the run counter at zero.
        run = 0
        # Loop over those events in time order.
        for i in idx:
            # Read the count of this event.
            c = counts[i]
            # Keep the id of this event as the pattern.
            pid = [int(ev["EVENT_ID"].iloc[i])]
            # Check whether the count is above the upper limit.
            if c > lim.ucl:
                # If so, add an upper beyond-limit signal.
                sg[i].append({"rule_code": "beyond_limit", "side": "UPPER", "severity": "medium", "pattern_point_ids": pid})
            # Check whether a low signal is possible and the count is below the lower limit.
            if lim.low_signal_possible and c < lim.lcl:
                # If so, add a lower beyond-limit signal.
                sg[i].append({"rule_code": "beyond_limit", "side": "LOWER", "severity": "high", "pattern_point_ids": pid})
            # Add one to the run if the count is below the median, otherwise start again at zero.
            run = run + 1 if c < lim.median else 0
            # Check whether the run is long enough to signal.
            if run_k and run >= run_k:
                # If so, add a run-below-median signal on the lower side.
                sg[i].append({"rule_code": "CCC_BELOW_MEDIAN_RUN", "side": "LOWER", "severity": "high",
                              # Name all the events of the run as the pattern.
                              "pattern_point_ids": [int(ev["EVENT_ID"].iloc[j]) for j in idx[idx.index(i) - run + 1: idx.index(i) + 1]]})
    # Keep the events that have a count and are inside the window the user asked for.
    keep = [i for i in range(k) if counts[i] is not None and times.iloc[i] >= pd.Timestamp(t_from)]
    # Build the list of points as dictionaries, with ids, time and count.
    points = [{"point_id": int(ev["EVENT_ID"].iloc[i]), "event_id": int(ev["EVENT_ID"].iloc[i]), "t": times.iloc[i], "value": float(counts[i]),
               # Store the empty standardised fields, the signals and the excluded flag.
               "z": None, "z_reason_code": None, "signals": sg[i], "is_excluded": False,
               # Store the limit id and the centre line.
               "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": None if owner[i] < 0 else limits[owner[i]].cl,
               # Store the upper and lower limits.
               "ucl": None if owner[i] < 0 else limits[owner[i]].ucl, "lcl": None if owner[i] < 0 else limits[owner[i]].lcl,
               # Store the empty subgroup fields, for every kept event.
               "subgroup_id": None, "n": None, "xbar": None} for i in keep]
    # Start with no open count.
    open_count = None
    # Check whether there are events and limits.
    if k and limits:
        # If so, take the inspection times.
        it = pd.to_datetime(f["INSPECTED_AT"]).to_numpy()
        # Add up the items inspected since the last defective event.
        since = int(round(float(f["SAMPLE_SIZE"].to_numpy(dtype="float64")[it > np.datetime64(times.iloc[-1])].sum())))
        # Store that count and whether it is already above the upper limit.
        open_count = {"since_last_defective": since, "above_ucl": bool(since > limits[-1].ucl)}
    # Return the points, the limits and the chart type.
    return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": True, "bad_subgroup_ids": [],
                    # Add the warnings and the empty fields that the screen expects.
                    "warnings": warnings, "ratio": None, "normality_warning": None, "autocorrelation": None, "sigma_mr": None,
                    # Add the open count, then the query id and no counts.
                    "ratio_overall_to_mr": None, "open_count": open_count}, lrows.query_id, None)


# Define an async helper that stops a baseline that spans a weight change.
async def _assert_weights_not_split(chart, b_from, b_to) -> None:
    # Explain why such a baseline is refused.
    """A baseline that spans the moment a class weight changed mixes two weightings: 409 BASELINE_SPLIT_REQUIRED (the baseline must start after the change)."""
    # Import the JSON library to read the saved details.
    import json as _json
    # Check whether the baseline start or end is missing.
    if b_from is None or b_to is None:
        # If so, there is nothing to check, so return.
        return
    # Fetch the audit rows where defect class weights were changed.
    fr = (await repo.fetch_audit_by_action("DEFECT_CLASSES_CHANGED")).frame
    # Loop over each audit row.
    for _, r in fr.iterrows():
        # Check whether the row is not about this chart's parameter.
        if str(r["ENTITY_TYPE"]) != "PARAMETER" or str(r["ENTITY_ID"]) != str(chart["PARAM_ID"]):
            # If so, move on to the next row.
            continue
        # Read the saved details of the change.
        det = r["DETAILS"]
        # Turn the details into a dictionary if they are stored as text.
        det = _json.loads(det) if isinstance(det, str) else (det or {})
        # Work out the time the new weights started to apply.
        eff = pd.Timestamp(det.get("effective_from") or r["EVENT_AT"])
        # Check whether that time falls inside the baseline window.
        if b_from < eff <= b_to:
            # If so, stop with an error that says the baseline must be split.
            raise PreconditionFailed("BASELINE_SPLIT_REQUIRED", f"The defect-class weights changed at {eff.isoformat()} inside the baseline window: use a baseline that starts after the change",
                                     # Include the time of the change in the error.
                                     effective_from=eff.isoformat())


# Define an async helper that loads the inputs of a demerit chart.
async def _demerit_inputs(chart, lo: datetime, hi: datetime):
    # Explain what the function returns and which counts are refused.
    """(inspections, {class name: counts aligned to the inspections}, {class name: weight}, query id). Inspections are validated as for the C
    chart (DEFECTS is not used here: the per-class counts are). A class missing for an inspection counts 0; a count row of a class that is
    not in DIM_DEFECT_CLASS, or a negative / fractional count, is 400 INVALID_INSPECTION."""
    # Import the count check and the error it raises.
    from app.spc.charts_attribute import InvalidCounts, validate_defect_counts
    # Load and check the inspection rows, looking only at the sample size.
    f, qid = await _inspections(chart, lo, hi, "d")      # kind d: only the inspection size is checked
    # Fetch the defect classes of the parameter.
    cls = (await repo.fetch_defect_classes(chart["PARAM_ID"])).frame
    # Check whether there are no classes.
    if len(cls) == 0:
        # If so, stop with an error because a demerit chart needs classes.
        raise PreconditionFailed("NO_DEFECT_CLASSES", "The parameter has no defect classes (DIM_DEFECT_CLASS) for the demerit chart")
    # Build a lookup from class id to class name.
    names = {int(i): str(n) for i, n in zip(cls["DEFECT_CLASS_ID"], cls["NAME"])}
    # Build a lookup from class name to weight.
    weights = {str(n): float(w) for n, w in zip(cls["NAME"], cls["WEIGHT"])}
    # Fetch the defect count rows of the window.
    raw = (await repo.fetch_defect_counts(chart["PARAM_ID"], lo, hi)).frame
    # Collect the inspection ids in order.
    ids = [int(i) for i in f["INSPECTION_ID"]]
    # Build a lookup from inspection id to its position.
    pos = {i: k for k, i in enumerate(ids)}
    # Start a count of zeros for each class and each inspection.
    counts = {n: np.zeros(len(ids)) for n in weights}
    # Start an empty list of bad inspection ids.
    bad = []
    # Loop over each defect count row.
    for iid, cid, cnt in zip(raw["INSPECTION_ID"], raw["DEFECT_CLASS_ID"], raw["DEFECT_COUNT"]):
        # Check whether the class is not a known one.
        if int(cid) not in names:
            # If so, remember the inspection id as bad.
            bad.append(int(iid))
        # Otherwise, check whether the inspection is one of the loaded ones.
        elif int(iid) in pos:
            # If so, add the count to that class at that inspection.
            counts[names[int(cid)]][pos[int(iid)]] += float(cnt)
    # Start a block to catch invalid counts.
    try:
        # Loop over the counts of each class.
        for c in counts.values():
            # Check that they are valid.
            validate_defect_counts(c)
    # If any count was invalid, handle the error here.
    except InvalidCounts as e:
        # Remember the ids of the bad rows.
        bad += [ids[i] for i in e.rows]
    # Check whether there are any bad rows.
    if bad:
        # If so, stop with an error that names the first ten ids.
        raise InvalidInspection(f"unknown defect class or invalid count: inspection ids {sorted(set(bad))[:10]}", sorted(set(bad)))
    # Return the rows, the counts, the weights and the query id.
    return f, counts, weights, qid


# Define an async helper that builds the points of a demerit chart.
async def _d_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    # Import the demerit chart calculation.
    from app.spc.charts_attribute import demerit_d_chart
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Load the inputs of the window.
    f, counts, weights, qid = await _demerit_inputs(chart, t_from, t_to)
    # Take the sample sizes as numbers.
    n = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Start by using the same rows as the baseline.
    bcounts, bn = counts, n
    # Check whether a baseline window is set.
    if b_from is not None and b_to is not None:
        # If so, check that the weights did not change inside it.
        await _assert_weights_not_split(chart, b_from, b_to)
        # Load the inputs of the baseline window.
        bf, bcounts, _w, _q = await _demerit_inputs(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        # Take the baseline sample sizes as numbers.
        bn = bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Work out whether the limits are frozen.
    frozen = bool(limits)
    # Check whether limits are not frozen and the baseline has rows.
    if not frozen and len(bn):
        # If so, start a block to catch errors.
        try:
            # Work out the demerit chart from the baseline.
            base = demerit_d_chart(weights, bcounts, bn, baseline_counts=bcounts, baseline_units=bn)
            # Build trial limits from its centre and spread.
            limits = [SeriesLimit(None, base.center, 0.0, 0.0, float(np.sqrt(base.var_sum)), "demerit_poisson", True, None, None)]
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Do nothing and leave the limits empty.
            pass
    # Turn the inspection times into a clean series.
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    # Work out which limit applies to each point.
    owner = _owners(times, limits)
    # Count the rows.
    k = len(f)
    # Start lists for the totals, the values, the standardised values and the signals.
    total, value, zz, sg = [0.0] * k, [0.0] * k, [None] * k, [[] for _ in range(k)]
    # Start lists for the upper limits, the lower limits and the clamp flags.
    ucl, lcl, clamp = [None] * k, [None] * k, [None] * k
    # Read the classes that count as critical.
    critical = set(appconfig.get_demerit_critical_classes())
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Store the variance and the weights on the limit.
        lim.var_sum, lim.weights = float(lim.sigma ** 2), weights
        # Find the rows that use this limit.
        idx = np.flatnonzero(owner == kk)
        # Check whether there are none.
        if len(idx) == 0:
            # If so, move on.
            continue
        # Work out the demerit chart for those rows with this limit's centre.
        r = demerit_d_chart(weights, {j: c[idx] for j, c in counts.items()}, n[idx], center=lim.cl, var_sum=lim.var_sum)
        # Loop over those rows with their result position.
        for q, pos in enumerate(idx):
            # Store the total demerits, the value and the standardised value.
            total[pos], value[pos], zz[pos] = float(r.demerits_total[q]), float(r.value[q]), float(r.z[q])
            # Store the limits and whether the lower limit was cut at zero.
            ucl[pos], lcl[pos], clamp[pos] = float(r.ucl[q]), float(r.lcl[q]), bool(r.lcl_is_clamped[q])
        # Check whether the limit is a trial one.
        if lim.is_trial:
            # If so, skip the rules because trial limits give no signals.
            continue
        # Start with no custom rules.
        custom = None
        # Check whether the chart uses custom rules.
        if chart["RULE_SET"] == rules.CUSTOM:
            # If so, fetch the rule rows.
            cr = await repo.fetch_chart_rules(chart_id)
            # Turn each row into a dictionary with its code, enabled flag and settings.
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      # Finish the list.
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        # Apply the warning rules to the standardised values.
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 # Pass the chart type and the custom rules.
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 # Pass the comparison setting.
                                 limit_comparison=appconfig.get_limit_comparison()):
            # Add each signal to the point where it was found.
            sg[idx[s_["point_index"]]].append({
                # Store the rule name, the side and how serious it is.
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                # Store the ids of the points that formed the pattern.
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    # Loop over every row to look for critical defects.
    for pos in range(k):                                      # a critical defect raises its own alert, owned limits or not
        # Check whether any critical class has a count above zero.
        if any(counts[j][pos] > 0 for j in critical if j in counts):
            # If so, add a serious signal for the critical defect.
            sg[pos].append({"rule_code": "D_CRITICAL_DEFECT", "side": "UPPER", "severity": "high",
                            # Name the point as the pattern.
                            "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[pos])]})
    # Build the list of points as dictionaries.
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               # Store the units, the total demerits and the counts by class.
               "units": float(n[i]), "demerits_total": total[i], "by_class": {j: int(c[i]) for j, c in counts.items()},
               # Store the value, the standardised value, the reason if there is no limit and the signals.
               "value": value[i], "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i],
               # Store the excluded flag and the limit id.
               "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
               # Store the centre line, the limits and the empty subgroup fields.
               "cl": None if owner[i] < 0 else limits[owner[i]].cl, "ucl": ucl[i], "lcl": lcl[i], "subgroup_id": None, "xbar": None}
              # Do this for every row.
              for i in range(k)]
    # Return the points, the limits, the query id and no counts.
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None}


# Define an async helper that builds the full demerit chart series.
async def _build_d_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Work out the points and limits first.
    e = await _d_points(chart, ctype, chart_id, t_from, t_to)
    # Return the points, the limits and the chart type.
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    # Add the empty fields that the screen expects.
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    # Add the remaining empty fields, then the query id and no counts.
                    "sigma_mr": None, "ratio_overall_to_mr": None}, e["qid"], None)


# Define an async helper that builds the full T chart series.
async def _build_t_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    # Explain how the T chart values and limits are given.
    """T chart: individuals chart on y = interval^(1/3.6) between successive events. point.value is y, point.raw_value the interval in the
    configured time unit. Limits (cl / ucl / lcl) are in y, cl_time / ucl_time / lcl_time back-transformed. A beyond-limit signal needs
    y strictly beyond a limit (APP_CONFIG.LIMIT_COMPARISON); the low side is skipped when LCL_y <= 0. Intervals of 0 are kept and warned."""
    # Import the T chart calculations.
    from app.spc.charts_attribute import t_chart, t_back_transform, t_transform
    # Import the helper that tells which limit applies to each point.
    from app.spc.series import _owners
    # Read the start and end of the baseline window.
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    # Work out whether a baseline window is set.
    has_base = b_from is not None and b_to is not None
    # Choose where to start loading events: early enough to cover the baseline.
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    # Load the events with their gaps in fractional units.
    ev, gaps, secs = await _g_events(chart, lo, t_to, continuous=True)
    # Turn the event start times into a clean series.
    times = pd.Series(ev["STARTED_AT"]).reset_index(drop=True)
    # Collect the gaps that fall inside the baseline window.
    base_gaps = [g for g, t in zip(gaps, times) if g is not None and (not has_base or (b_from <= t < b_to))]
    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Turn them into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)
    # Check whether there are no limits and the baseline has at least two gaps.
    if not limits and len(base_gaps) >= 2:
        # If so, start a block to catch errors.
        try:
            # Work out the T chart from the baseline gaps.
            r = t_chart(base_gaps)
            # Build trial limits from it.
            limits = [SeriesLimit(None, r.cl_y, r.ucl_y, r.lcl_y, r.sigma_y, "t_transform_mr", True, None, None)]
        # If the data has no variation, handle the error.
        except ZeroVariance:
            # Do nothing and leave the limits empty.
            pass
    # Work out which limit applies to each event.
    owner = _owners(times, limits)
    # Check whether points on the limit count as outside it.
    strict = appconfig.get_limit_comparison() == "strict"
    # Count the events.
    k = len(ev)
    # Start an empty list of signals for each event.
    sg = [[] for _ in range(k)]
    # Loop over each limit.
    for kk, lim in enumerate(limits):
        # Turn the centre and the upper limit back into time units, with none if it cannot be done.
        lim.cl_time, lim.ucl_time, lim.lcl_time = (None if np.isnan(v) else float(v) for v in
                                                    # Do the same for the lower limit, kept at zero or above.
                                                    (t_back_transform(lim.cl), t_back_transform(lim.ucl), t_back_transform(max(lim.lcl, 0.0))))
        # Note whether the lower limit is at or below zero, and name the transform.
        lim.lcl_is_clamped, lim.transform = bool(lim.lcl <= 0.0), "t^(1/3.6)"
        # Check whether the limit is a trial one.
        if lim.is_trial or lim.baseline_is_trial:
            # If so, move on because trial limits give no signals.
            continue
        # Loop over the events that use this limit.
        for i in np.flatnonzero(owner == kk):
            # Check whether the event has no gap.
            if gaps[i] is None:
                # If so, skip it.
                continue
            # Transform the gap into the plotted value.
            y = float(t_transform([gaps[i]])[0])
            # Check whether it is above the upper limit.
            hi_ = y > lim.ucl if strict else y >= lim.ucl
            # Check whether it is below the lower limit, unless the lower limit is cut at zero.
            lo_ = (not lim.lcl_is_clamped) and (y < lim.lcl if strict else y <= lim.lcl)
            # Loop over the two possible signals.
            for flag, side in ((hi_, "UPPER"), (lo_, "LOWER")):
                # Check whether the signal applies.
                if flag:
                    # If so, add a beyond-limit signal to the event.
                    sg[i].append({"rule_code": "beyond_limit", "side": side, "severity": "high", "pattern_point_ids": [int(ev["EVENT_ID"].iloc[i])]})
    # Keep the events that have a gap and are inside the window the user asked for.
    keep = [i for i in range(k) if gaps[i] is not None and times.iloc[i] >= pd.Timestamp(t_from)]
    # Start an empty list of points.
    points = []
    # Loop over the kept events.
    for i in keep:
        # Look up which limit row applies to it.
        o = owner[i]
        # Add the point as a dictionary with its ids and time.
        points.append({"point_id": int(ev["EVENT_ID"].iloc[i]), "event_id": int(ev["EVENT_ID"].iloc[i]), "t": times.iloc[i],
                       # Store the transformed value, the raw gap and the empty standardised fields.
                       "value": float(t_transform([gaps[i]])[0]), "raw_value": float(gaps[i]), "z": None, "z_reason_code": None,
                       # Store its signals, the excluded flag and the limit id.
                       "signals": sg[i], "is_excluded": False, "limit_id": None if o < 0 else limits[o].limit_id,
                       # Store the centre line and the upper limit.
                       "cl": None if o < 0 else limits[o].cl, "ucl": None if o < 0 else limits[o].ucl,
                       # Store the lower limit and the empty subgroup fields.
                       "lcl": None if o < 0 else limits[o].lcl, "subgroup_id": None, "n": None, "xbar": None})
    # Start with no open interval.
    open_interval = None
    # Check whether there are events and limits.
    if k and limits:
        # If so, take the most recent limit.
        last = limits[-1]
        # Work out the time since the last event until the end of the window.
        since = float((pd.Timestamp(t_to) - times.iloc[-1]).total_seconds() / secs)
        # Store that time and whether it is already above the upper limit.
        open_interval = {"time_since_last": since, "above_ucl": bool(since > last.ucl_time)}
    # Collect the events with a gap of zero, which may be duplicates.
    dup = [p["event_id"] for p in points if p["raw_value"] == 0.0]
    # Import the check for data that does not look exponential.
    from app.spc.charts_attribute import exponential_fit_warning
    # Build the list of warnings.
    warnings = (["POSSIBLE_DUPLICATE_EVENT"] if dup else []) + (["NOT_EXPONENTIAL"] if exponential_fit_warning(base_gaps) else [])         + (["OVERFLOW_BACK_TRANSFORM"] if any(l.ucl_time is None for l in limits) else [])
    # Return the points, the limits and the chart type.
    return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": True, "bad_subgroup_ids": [],
                    # Add the warnings and the empty fields that the screen expects.
                    "warnings": warnings, "ratio": None, "normality_warning": None,
                    # Add the open interval.
                    "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None, "open_interval": open_interval},
                   # Add the query id and no counts.
                   lrows.query_id, None)


# Define the main async function that builds the series of any chart.
async def build_series(chart_id: int, t_from: datetime, t_to: datetime, sigma_method: str | None = None,
                       # Add the limit form, the view and the p0 setting, and say it returns an Outcome.
                       limit_form: str = "exact", view: str = "standard", p0: float | None = None) -> Outcome:
    # Check whether the start is not before the end.
    if not t_from < t_to:
        # If so, stop with an error.
        raise InvalidInput("'from' must be before 'to'")
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Check whether a special view was asked for on a chart that does not have it.
    if view != "standard" and not ((view == "vmask" and ctype.cusum) or (view == "moving_cl" and ctype.ewma_pred)):
        # If so, stop with an error.
        raise InvalidInput(f"view={view} is not available for chart type {ctype.code}")
    # Check whether this is a G chart.
    if ctype.g_chart:
        # If so, check that the limit form is one that a G chart allows.
        if limit_form not in ("exact", "probability", "three_sigma"):
            # If not, stop with an error.
            raise InvalidInput("limit_form for a G chart is 'probability' (default) or 'three_sigma'")
        # Treat the default form as the probability form.
        limit_form = "probability" if limit_form == "exact" else limit_form
    # Otherwise, check whether this is an EWMA chart.
    elif ctype.ewma:
        # If so, check that the limit form is one that an EWMA chart allows.
        if limit_form not in ("exact", "steady_state"):
            # If not, stop with an error.
            raise InvalidInput("limit_form for an EWMA chart is 'exact' or 'steady_state'")
    # Otherwise, check whether this is a P, NP, C or U chart.
    elif ctype.p_chart or ctype.np_chart or ctype.c_chart or ctype.u_chart:
        # If so, check that the limit form is one that those charts allow.
        if limit_form not in ("exact", "probability"):
            # If not, stop with an error.
            raise InvalidInput("limit_form for a P / NP / C / U chart is 'exact' (3-sigma limits, default) or 'probability' (exact binomial / Poisson limits)")
    # Otherwise, check whether another limit form was asked for.
    elif limit_form != "exact":
        # If so, stop because no other chart supports it.
        raise InvalidInput(f"limit_form is available for EWMA, G and P / NP / C / U charts only, not {ctype.code}")
    # Check whether this is a trend chart.
    if ctype.trend:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the trend series.
        return await _build_trend_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether this is a residual chart.
    if ctype.residual:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the residual series.
        return await _build_residual_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether this is a standardised moving range chart.
    if ctype.zmr:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return that series.
        return await _build_zmr_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether this is a zone chart.
    if ctype.zone:
        # If so, build and return the zone series.
        return await _build_zone_series(chart, ctype, chart_id, t_from, t_to, sigma_method)
    # Check whether this is a Levey-Jennings chart.
    if ctype.levey:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return that series.
        return await _build_lj_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether this is an EWMA chart.
    if ctype.ewma:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the EWMA series.
        return await _build_ewma_series(chart, ctype, chart_id, t_from, t_to, limit_form)
    # Check whether this is a CCC chart.
    if ctype.ccc:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the CCC series.
        return await _build_ccc_series(chart, ctype, chart_id, t_from, t_to, p0)
    # Check whether this is a demerit chart.
    if ctype.d_chart:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the demerit series.
        return await _build_d_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether this is a T chart.
    if ctype.t_chart:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the T series.
        return await _build_t_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether this is a G chart.
    if ctype.g_chart:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the G series.
        return await _build_g_series(chart, ctype, chart_id, t_from, t_to, limit_form)
    # Check whether this is a standardised attribute chart.
    if ctype.zattr:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return that series.
        return await _build_zattr_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether this is a Laney chart.
    if ctype.laney:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the Laney series.
        return await _build_laney_series(chart, ctype, chart_id, t_from, t_to)
    # Check whether this is a U chart.
    if ctype.u_chart:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build the U series.
        out = await _build_u_series(chart, ctype, chart_id, t_from, t_to)
        # Swap in exact limits if asked, then return the series.
        return _apply_exact_limits(ctype, out) if limit_form == "probability" else out
    # Check whether this is a C chart.
    if ctype.c_chart:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build the C series.
        out = await _build_c_series(chart, ctype, chart_id, t_from, t_to)
        # Swap in exact limits if asked, then return the series.
        return _apply_exact_limits(ctype, out) if limit_form == "probability" else out
    # Check whether this is an NP chart.
    if ctype.np_chart:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build the NP series.
        out = await _build_np_series(chart, ctype, chart_id, t_from, t_to)
        # Swap in exact limits if asked, then return the series.
        return _apply_exact_limits(ctype, out) if limit_form == "probability" else out
    # Check whether this is a P chart.
    if ctype.p_chart:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build the P series.
        out = await _build_p_series(chart, ctype, chart_id, t_from, t_to)
        # Swap in exact limits if asked, then return the series.
        return _apply_exact_limits(ctype, out) if limit_form == "probability" else out
    # Check whether this is an EWMA prediction chart.
    if ctype.ewma_pred:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the EWMA prediction series.
        return await _build_pred_series(chart, ctype, chart_id, t_from, t_to, view)
    # Check whether this is a CUSUM chart.
    if ctype.cusum:
        # If so, check that the settings are allowed for it.
        _method_args(ctype, sigma_method, chart)
        # Build and return the CUSUM series.
        return await _build_cusum_series(chart, ctype, chart_id, t_from, t_to, view)

    # Individuals chart: excluded points are returned, flagged. Subgroup chart: excluded readings are left out of their subgroup.
    # Load the readings of the window, leaving out excluded readings on subgroup charts.
    m = await load_measurements(chart, t_from, t_to, apply_exclusions=ctype.subgroup_chart)
    # Check that the readings are a single stream.
    _single_stream(ctype, m.frame)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Check the sigma method and read the extra arguments that the chart type needs.
    method_args = _method_args(ctype, sigma_method, chart)
    # Check whether the chart type has a check of its own.
    if ctype.check is not None:
        # If so, run it, which raises an error for single readings or unequal subgroup sizes.
        ctype.check(pts)                    # n = 1 -> 400, unequal sizes -> 409
    # Check whether this is a subgroup chart.
    if ctype.subgroup_chart:
        # If so, no point is flagged as excluded, because excluded readings are already left out.
        excluded = [False] * len(pts.values)
    # Otherwise this is an individuals chart.
    else:
        # Fetch the excluded readings of the window and the reasons for them.
        ex = (await repo.select_exclusion_reasons(chart["PARAM_ID"], t_from, t_to, None, None)).frame
        # Collect the ids of the excluded readings.
        ex_ids = {int(i) for i in ex["MEASUREMENT_ID"]}
        # Flag each point as excluded or not.
        excluded = [int(i) in ex_ids for i in pts.point_ids]

    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Remember the query id of that fetch.
    qid = lrows.query_id
    # Turn the limits into series limits.
    limits: list[SeriesLimit] = await _frozen_limits(chart, ctype, lrows)
    # Check whether no limits are frozen.
    if not limits:  # no frozen row: trial limits over the requested window, and no signals
        # If so, start a block to catch errors.
        try:
            # Work out trial limits on a worker thread.
            tl = await executor.run_light(ctype.limits_for, pts, *method_args)
            # Check whether the sigma method uses a reference sample size.
            ref = tl.sigma_method in ctype.reference_n_methods
            # Build a trial limit from the result.
            limits = [SeriesLimit(None, tl.cl, tl.ucl, tl.lcl, tl.sigma, tl.sigma_method, True, None, None, None, False,
                                  # Add whether the limits differ per point and the sample size if there is one.
                                  tl.sigma_method in ctype.per_point_methods or ref, int(pts.n[0]) if ref else None)]
        # If there are too few points or no spread, handle the error.
        except (InsufficientData, ZeroVariance):  # too few points, or no spread: no limits to show
            # Do nothing and leave the limits empty.
            pass

    # Check whether this is a moving average chart.
    if ctype.uses_span:                 # moving average chart: MA / w_eff / per-point limits, beyond_limit only
        # If so, read its span.
        w = _span(chart)
        # Build the points on a worker thread, or none if there are no readings.
        points = await executor.run_light(assemble_mamr_series, pts.point_ids, pts.times, pts.values, limits, w,
                                          # Pass the gap setting and the comparison setting.
                                          appconfig.get_mamr_gap_multiple(), appconfig.get_limit_comparison()) if len(pts.values) else []
        # Loop over the limits.
        for l in limits:
            # Store the span on each limit.
            l.span = w
        # Return the points, the limits and the chart type.
        return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": True,
                        # Add the empty fields that the screen expects.
                        "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None,
                        # Add the remaining empty fields, then the query id and counts.
                        "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None}, qid, m.counts)

    # Check whether this is an S squared chart that uses chi-square limits.
    if ctype.probability_limits:        # S^2 chart: chi-square limits per point, beyond_limit only, no z
        # If so, build the points on a worker thread, or none if there are no readings.
        points = await executor.run_light(assemble_s2_series, pts.point_ids, pts.subgroup_ids, pts.times, pts.values,
                                          # Pass the sample sizes, the limits and the comparison setting.
                                          pts.n, limits, appconfig.get_limit_comparison()) if len(pts.values) else []
        # Import the normality check.
        from app.spc.charts_variables import normality_warning
        # Read the false alarm level from the settings.
        S2_ALPHA = appconfig.get_s2_alpha()
        # Loop over the limits.
        for l in limits:
            # Store the level and the degrees of freedom on each limit.
            l.alpha, l.df = S2_ALPHA, (float(pts.n[0] - 1) if len(pts.n) else None)
        # Read the start and end of the baseline window.
        b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
        # Start with the readings already loaded.
        frame = m.frame
        # Check whether a baseline window is set.
        if b_from is not None and b_to is not None:
            # If so, load the readings of the baseline window.
            frame = (await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame
        # Keep only complete subgroups.
        frame = frame[frame["SUBGROUP_KEY"].notna() & ~frame["SUBGROUP_INCOMPLETE"].astype(bool)]
        # Check whether the baseline readings look normal, on a worker thread.
        nw = await executor.run_light(normality_warning, frame["VALUE"].to_numpy(dtype="float64"), frame["SUBGROUP_KEY"].tolist())
        # Return the points, the limits and the chart type.
        return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": True,
                        # Add the empty fields and the normality warning.
                        "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": nw,
                        # Add the remaining empty fields, then the query id and counts.
                        "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None}, qid, m.counts)

    # Start with no custom rules.
    custom = None
    # Check whether the chart uses custom rules and has a real limit.
    if chart["RULE_SET"] == rules.CUSTOM and any(not l.is_trial for l in limits):
        # If so, fetch the rule rows.
        cr = await repo.fetch_chart_rules(chart_id)
        # Use the query id of that fetch.
        qid = cr.query_id
        # Turn each row into a dictionary with its code, enabled flag and settings.
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  # Finish the list.
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]

    # Decide which rule set and custom rules apply to this chart type.
    rule_set, custom = _rule_plan(chart, ctype, custom)
    # Build the points and their signals on a worker thread.
    points = await executor.run_light(
        # Pass the readings, the limits, the rule set, the chart type and the custom rules.
        assemble_series, pts.point_ids, pts.times, pts.values, limits, rule_set, chart["CHART_TYPE"], custom,
        # Pass the comparison setting and the excluded flags.
        appconfig.get_limit_comparison(), excluded,
        # Pass the sample sizes, the subgroup ids and the subgroup spreads.
        pts.n, pts.subgroup_ids, pts.s,
    )
    # Start with the spread in control, no bad subgroups, no warnings and no ratio.
    in_control, bad_ids, warnings, ratio, ratio_reason = True, [], [], None, None
    # Start with no suspect subgroups.
    suspect = []
    # Check whether this chart only flags ranges instead of blocking.
    if ctype.range_flag and len(pts.values):    # midrange chart: flag, do not block
        # If so, check the ranges of the subgroups.
        _, flagged = await executor.run_light(spread_gate, pts.times, pts.r, pts.n, limits, appconfig.get_limit_comparison(), "range")
        # Loop over the flagged subgroups.
        for i in flagged:
            # Mark each point as having a range out of control.
            points[i]["range_out_of_control"] = True
        # Collect the ids of the flagged subgroups.
        suspect = [int(pts.subgroup_ids[i]) for i in flagged]
        # Check whether any were flagged.
        if flagged:
            # If so, add a warning.
            warnings.append("RANGE_OUTLIER_IN_SUBGROUP")
    # Check whether this is a range-based chart with readings.
    if ctype.spread_gate == "range" and len(pts.values):
        # If so, check whether the gauge resolution is too coarse.
        if await _inadequate_resolution(chart, ctype, pts):
            # If so, add a warning.
            warnings.append("INADEQUATE_RESOLUTION")
    # Check whether this is a between-subgroup chart.
    if ctype.between_diagnostics:     # between-subgroup chart: does it earn its keep? Judged on the baseline subgroups
        # If so, import its calculation.
        from app.spc.charts_variables import x_bar_chart_with_between_subgroup_limits as between
        # Start with the points already worked out.
        base = pts
        # Read the start and end of the baseline window.
        b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
        # Check whether a baseline window is set.
        if b_from is not None and b_to is not None:
            # If so, use the points of the baseline window.
            base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
        # Start a block to catch errors.
        try:
            # Work out the between and within subgroup comparison on a worker thread.
            d = await executor.run_light(between, base.values, base.s, base.n, "mr_of_means", base.r)
            # Store the ratio of between to within spread.
            ratio = d.ratio_between_to_within
            # Store the reason code for the ratio.
            ratio_reason = d.ratio_reason_code
            # Check whether the standard limits are good enough.
            if d.standard_limits_adequate:
                # If so, add a warning that says so.
                warnings.append("STANDARD_LIMITS_ADEQUATE")
            # Check whether the two sigma methods give different answers.
            if d.methods_differ:
                # If so, add a warning that says so.
                warnings.append("SIGMA_METHODS_DIFFER")
        # If there are too few points or no spread, handle the error.
        except (InsufficientData, ZeroVariance):
            # Do nothing and leave the ratio empty.
            pass
    # Check whether the chart has a spread chart and there are readings.
    if ctype.spread_gate and len(pts.values):
        # If so, pick the ranges or the standard deviations.
        spread = pts.r if ctype.spread_gate == "range" else pts.s
        # Check whether the spread chart is in control, on a worker thread.
        in_control, bad = await executor.run_light(spread_gate, pts.times, spread, pts.n, limits,
                                                   # Pass the comparison setting and the kind of spread.
                                                   appconfig.get_limit_comparison(), ctype.spread_gate)
        # Collect the ids of the bad subgroups.
        bad_ids = [int(pts.subgroup_ids[i]) for i in bad]
        # Check whether the spread chart is out of control.
        if not in_control:   # hard gate: no X-bar signals while the range chart is out of control
            # If so, loop over the points.
            for p in points:
                # Remove their signals, because the mean chart cannot be trusted.
                p["signals"] = []
        # Import the sample size above which the S chart is advised.
        from app.spc.charts_variables import XBAR_S_ADVICE_ABOVE_N
        # Check whether this is a range chart with a large sample size.
        if ctype.spread_gate == "range" and int(pts.n[0]) > XBAR_S_ADVICE_ABOVE_N:
            # If so, add a warning that suggests the X-bar S chart.
            warnings.append("USE_XBAR_S")
    # Start with no notices for the individuals chart.
    autocorr, normality, sigma_mr, ratio_o, trend_check = None, None, None, None, None
    # Keep the suspect subgroups only for charts that flag ranges.
    suspect = suspect if ctype.range_flag else None
    # Check whether this is an individuals chart.
    if ctype.individuals:       # I chart: moving ranges, and notices judged on the baseline readings
        # If so, import its notice checks.
        from app.spc.charts_variables import autocorrelation_check, readings_normality_warning
        # Start with no previous value.
        prev = None
        # Loop over the points.
        for p in points:
            # Store the measurement id.
            p["measurement_id"] = p["point_id"]
            # Work out the moving range from the previous value, or none for the first or an excluded point.
            p["mr"] = None if (prev is None or p["is_excluded"]) else abs(p["value"] - prev)
            # Check whether the point is not excluded.
            if not p["is_excluded"]:
                # If so, remember its value as the previous value.
                prev = p["value"]
        # Start with the plotted values as the baseline readings.
        base = pts.values
        # Read the start and end of the baseline window.
        b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
        # Check whether a baseline window is set.
        if b_from is not None and b_to is not None:
            # If so, use the readings of the baseline window.
            base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame).values
        # Check the baseline for autocorrelation, on a worker thread.
        r1, warn = await executor.run_light(autocorrelation_check, base)
        # Store the result and the warning.
        autocorr = {"r1": r1, "warning": warn}
        # Check whether the baseline readings look normal.
        normality = await executor.run_light(readings_normality_warning, base)
        # Check whether the chart also uses overall limits.
        if ctype.overall_limits:
            # If so, import that calculation.
            from app.spc.charts_variables import i_chart_with_overall_limits as overall
            # Start a block to catch errors.
            try:
                # Work out the overall limits on a worker thread.
                o = await executor.run_light(overall, base)
                # Store the moving range sigma and the ratio.
                sigma_mr, ratio_o = o.sigma_mr, o.ratio_overall_to_mr
                # Check whether the I-MR chart is suggested.
                if o.suggest_i_mr:
                    # If so, add a warning that says so.
                    warnings.append("USE_I_MR")
                # Check whether the runs test failed.
                if o.runs_test_failed:
                    # If so, add a warning that says so.
                    warnings.append("BASELINE_RUNS_TEST_FAILED")
                # Import the runs test.
                from app.spc.charts_variables import runs_test_median
                # Work out the runs test on the baseline.
                rt = runs_test_median(base)
                # Store whether the runs test failed and its z value.
                trend_check = {"runs_test_failed": o.runs_test_failed, "z": None if rt is None else float(rt[0]),
                               # Note that a drift or step change makes the spread too big, so the limits are too wide.
                               "s_inflated": bool(o.runs_test_failed),        # a step change or drift is inside s: the limits are too wide
                               # Add an explanation note when the runs test failed.
                               "note": "s contains the drift or step change: the chart cannot see slow drift" if o.runs_test_failed else None}
            # If there are too few points or no spread, handle the error.
            except (InsufficientData, ZeroVariance):
                # Do nothing and leave the trend check empty.
                pass
    # Return the points, the limits and the chart type.
    return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": in_control,
                    # Add the bad subgroups, the warnings and the ratio.
                    "bad_subgroup_ids": bad_ids, "warnings": warnings, "ratio": ratio, "ratio_reason": ratio_reason,
                    # Add the normality warning and the autocorrelation.
                    "normality_warning": normality, "autocorrelation": autocorr,
                    # Add the remaining notices, then the query id and counts.
                    "sigma_mr": sigma_mr, "ratio_overall_to_mr": ratio_o, "trend_check": trend_check, "suspect_subgroups": suspect}, qid, m.counts)


# Map the stored side names to the names the screen uses.
SIDE_TO_API = {"UPPER": "high", "LOWER": "low", None: None}


# Define a helper that turns empty database values into none.
def none_if_na(v):
    # Explain what values it changes.
    """None for NULL / NaN / NaT; a pandas Timestamp becomes a datetime."""
    # Check whether the value is none or a missing number or date.
    if v is None or (not isinstance(v, (str, bool)) and pd.isna(v)):
        # If so, return none.
        return None
    # Turn a pandas time into a normal datetime, and return other values unchanged.
    return v.to_pydatetime() if hasattr(v, "to_pydatetime") else v


# Define an async function that records who acknowledged a signal.
async def acknowledge_signal(chart_id: int, signal_id: int, user: str, note: str | None) -> Outcome:
    # Explain that a signal can be acknowledged only once.
    """Record who acknowledged a stored signal and when (once: a second acknowledgement is 409 SIGNAL_ALREADY_ACKNOWLEDGED)."""
    # Check that the chart exists, or stop.
    await _chart_or_404(chart_id)
    # Fetch the stored signal.
    cur = await repo.fetch_signal(chart_id, signal_id)
    # Check whether the signal was not found.
    if cur.row is None:
        # If so, stop with a "signal not found" error.
        raise SignalNotFound(signal_id)
    # Check whether someone has already acknowledged it.
    if none_if_na(cur.row.get("ACKNOWLEDGED_BY")) is not None:
        # If so, stop with an error that names who did.
        raise PreconditionFailed("SIGNAL_ALREADY_ACKNOWLEDGED", f"Signal {signal_id} was acknowledged by {cur.row['ACKNOWLEDGED_BY']}")
    # Take the current time in UTC.
    at = datetime.now(timezone.utc)
    # Save the acknowledgement with the user, the note and the time.
    res = await repo.acknowledge_signal(chart_id, signal_id, user, note, at)
    # Check whether nothing was updated.
    if not res.row or not res.row.get("updated"):
        # If so, stop because someone acknowledged it in the meantime.
        raise PreconditionFailed("SIGNAL_ALREADY_ACKNOWLEDGED", f"Signal {signal_id} was acknowledged meanwhile")
    # Return the signal id, chart id, point id and rule code.
    return Outcome({"signal_id": signal_id, "chart_id": chart_id, "point_id": str(int(cur.row["POINT_ID"])), "rule_code": cur.row["RULE_CODE"],
                    # Add who acknowledged it, when, and the note, then the query id.
                    "acknowledged_by": user, "acknowledged_at": at, "acknowledge_note": note}, res.query_id)


# Define the rule codes that apply to charts that use smoothed or cumulative values.
_VALUE_RULES = frozenset({"EWMA", "CUSUM", "CUSUM_HIGH", "CUSUM_LOW", "beyond_limit"})


# Define a function that checks whether a rule can be used on a chart type.
def check_rule_applicable(ctype, rule_code: str | None) -> None:
    # Explain why zone and run rules do not apply to EWMA and CUSUM charts.
    """Zone and run rules assume independent normal points: on an EWMA / CUSUM chart (smoothed or cumulative values) only the chart's own
    decision rule applies. Another rule code raises 400 RULE_NOT_APPLICABLE."""
    # Check whether no rule code was given.
    if rule_code is None:
        # If so, there is nothing to check, so return.
        return
    # Check whether the chart is EWMA, CUSUM or EWMA prediction and the rule is not one of its own.
    if (ctype.ewma or ctype.cusum or ctype.ewma_pred) and rule_code not in _VALUE_RULES:
        # If so, import the error type.
        from app.errors import RuleNotApplicable
        # Stop with an error that says the rule does not apply to this chart.
        raise RuleNotApplicable(f"rule {rule_code!r} is a zone / run rule and is never applied to {ctype.code} values (only {sorted(_VALUE_RULES)})")


# Define a helper that builds the "limits not frozen" error.
def _not_frozen(chart_id: int) -> PreconditionFailed:
    # Return an error that says to freeze the limits first.
    return PreconditionFailed("LIMITS_NOT_FROZEN", f"Chart {chart_id} has no frozen limits for this window: freeze limits first; no signals are evaluated or stored")


# Define an async function that works out signals without storing them.
async def evaluate_signals(chart_id: int, t_from: datetime, t_to: datetime, rule_code: str | None = None) -> tuple[dict[str, Any], list[dict], PrepareCounts]:
    # Explain that it only reads and what it returns.
    """The signals of the window against the frozen limit rows, READ ONLY: nothing is stored. Returns (chart row, signal records, prepare counts)
    and raises what get_signals raises. `rule_code` is only checked here; the records are never filtered by it."""
    # Check whether the start is not before the end.
    if not t_from < t_to:
        # If so, stop with an error.
        raise InvalidInput("'from' must be before 'to'")
    # Load the chart or stop if it does not exist.
    chart = (await _chart_or_404(chart_id)).row
    # Look up the chart type.
    ctype = _chart_type(chart["CHART_TYPE"])
    # Check that the rule code can be used on this chart type.
    check_rule_applicable(ctype, rule_code)
    # Check whether a rule code was given that does not exist.
    if rule_code is not None and rule_code not in rules.RULES:
        # If so, stop with an error.
        raise InvalidInput(f"unknown rule_code {rule_code!r}")
    # Check whether this is an attribute chart type that has no stored signals.
    if ctype.p_chart or ctype.np_chart or ctype.c_chart or ctype.u_chart or ctype.laney or ctype.zattr or ctype.g_chart or ctype.t_chart or ctype.d_chart or ctype.ccc:
        # If so, stop with an error that says the signals are in the series.
        raise InvalidInput("stored signals are not available for attribute charts yet; the signals are in /series")
    # Check whether this is a short-run chart.
    if ctype.zmr:
        # If so, import its series builder.
        from app.spc.series import assemble_zmr_series
        # Load the chart's context.
        c = await _zmr_context(chart, ctype, chart_id, t_from, t_to)
        # Check whether the limits are not frozen.
        if not c["frozen"]:
            # If so, stop with the not-frozen error.
            raise _not_frozen(chart_id)
        # Take the plotted points.
        pp = c["pts"]
        # Build the points and signals on a worker thread, or none if there are no readings.
        zp = await executor.run_light(assemble_zmr_series, pp.point_ids, pp.times, pp.values, c["products"], c["zr"],
                                      # Pass the limits, the rule set, the chart type and the custom rules.
                                      c["limits"], chart["RULE_SET"], chart["CHART_TYPE"], c["custom"],
                                      # Pass the comparison setting.
                                      appconfig.get_limit_comparison()) if len(pp.values) else []
        # Collect the points, the query id and the counts.
        tp = {"points": zp, "qid": c["qid"], "counts": c["counts"], "frozen": True}
    # Otherwise, check whether this is an EWMA prediction chart.
    elif ctype.ewma_pred:
        # If so, work out its points.
        tp = await _pred_points(chart, ctype, chart_id, t_from, t_to)
        # Check whether the limits are not frozen.
        if not tp["frozen"]:
            # If so, stop with the not-frozen error.
            raise _not_frozen(chart_id)
    # Otherwise, check whether this is a CUSUM chart.
    elif ctype.cusum:
        # If so, work out its points.
        tp = await _cusum_points(chart, ctype, chart_id, t_from, t_to)
        # Check whether the limits are not frozen.
        if not tp["frozen"]:
            # If so, stop with the not-frozen error.
            raise _not_frozen(chart_id)
    # Otherwise, check whether this is an EWMA chart.
    elif ctype.ewma:
        # If so, work out its points.
        tp = await _ewma_points(chart, ctype, chart_id, t_from, t_to)
        # Check whether the limits are not frozen.
        if not tp["frozen"]:
            # If so, stop with the not-frozen error.
            raise _not_frozen(chart_id)
    # Otherwise, check whether this is a Levey-Jennings chart.
    elif ctype.levey:
        # If so, work out its points.
        tp = await _lj_points(chart, ctype, chart_id, t_from, t_to)
        # Check whether the limits are not frozen.
        if not tp["frozen"]:
            # If so, stop with the not-frozen error.
            raise _not_frozen(chart_id)
    # Otherwise, check whether this is a zone chart.
    elif ctype.zone:
        # If so, work out its points.
        tp = await _zone_points(chart, ctype, chart_id, t_from, t_to)
        # Check whether the limits are not frozen.
        if not tp["frozen"]:
            # If so, stop with the not-frozen error.
            raise _not_frozen(chart_id)
    # Otherwise, check whether this is a trend or residual chart.
    elif ctype.trend or ctype.residual:
        # If so, fit it and work out its points.
        tp = await (_trend_fit_and_points if ctype.trend else _residual_fit_and_points)(chart, ctype, chart_id, t_from, t_to)
        # Check whether the limits are not frozen.
        if not tp["frozen"]:
            # If so, stop with the not-frozen error.
            raise _not_frozen(chart_id)
    # Otherwise this chart type uses the standard path below.
    else:
        # Start with no points.
        tp = None
    # Check whether points were worked out above.
    if tp is not None:
        # If so, build one record for each signal of each point.
        records = [{"point_id": p["point_id"], "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                    # Store the limit id and the pattern for each record.
                    "limit_id": p["limit_id"], "pattern_point_ids": sg["pattern_point_ids"]}
                   # Loop over every point and every signal.
                   for p in tp["points"] for sg in p["signals"]]
        # Return the chart, the records and the counts.
        return chart, records, tp["counts"]
    # Load the readings of the window.
    m = await load_measurements(chart, t_from, t_to)
    # Work out the plotted points.
    pts = ctype.plot_points(m.frame)
    # Check whether the chart type has a check of its own.
    if ctype.check is not None:
        # If so, run it.
        ctype.check(pts)

    # Fetch the limits of the window.
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    # Check whether there are no frozen limits.
    if len(lrows.frame) == 0:  # no frozen limits: nothing is evaluated and nothing is stored
        # If so, stop with the not-frozen error, because nothing is evaluated.
        raise _not_frozen(chart_id)
    # Turn the limits into series limits.
    limits = await _frozen_limits(chart, ctype, lrows)

    # Start with no custom rules.
    custom = None
    # Check whether the chart uses custom rules.
    if chart["RULE_SET"] == rules.CUSTOM:
        # If so, fetch the rule rows.
        cr = await repo.fetch_chart_rules(chart_id)
        # Turn each row into a dictionary with its code, enabled flag and settings.
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  # Finish the list.
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]

    # Decide which rule set and custom rules apply to this chart type.
    rule_set, custom = _rule_plan(chart, ctype, custom)
    # Check whether this is a moving average chart.
    if ctype.uses_span:
        # If so, build the points on a worker thread.
        mp = await executor.run_light(assemble_mamr_series, pts.point_ids, pts.times, pts.values, limits, _span(chart),
                                      # Pass the gap setting and the comparison setting.
                                      appconfig.get_mamr_gap_multiple(), appconfig.get_limit_comparison())
        # Build one record for each signal of each point.
        records = [{"point_id": p["point_id"], "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                    # Store the limit id and the pattern for each record.
                    "limit_id": p["limit_id"], "pattern_point_ids": sg["pattern_point_ids"]}
                   # Loop over every point and every signal.
                   for p in mp for sg in p["signals"]]
    # Otherwise.
    else:
        # Build the signal records on a worker thread.
        records = await executor.run_light(
            # Pass the readings, the limits, the rule set, the chart type and the custom rules.
            signal_records, pts.point_ids, pts.times, pts.values, limits, rule_set, chart["CHART_TYPE"], custom,
            # Pass the comparison setting and the sample sizes.
            appconfig.get_limit_comparison(), pts.n,
        )
    # Check whether the chart has a spread chart and there are readings.
    if ctype.spread_gate and len(pts.values):   # same hard gate as /series: nothing is stored while the range chart is out
        # If so, pick the ranges or the standard deviations.
        spread = pts.r if ctype.spread_gate == "range" else pts.s
        # Check whether the spread chart is out of control.
        if not (await executor.run_light(spread_gate, pts.times, spread, pts.n, limits, appconfig.get_limit_comparison(),
                                         # Pass the kind of spread.
                                         ctype.spread_gate))[0]:
            # If so, return no records, because the mean chart cannot be trusted.
            records = []
    # Return the chart, the records and the counts.
    return chart, records, m.counts


# Define an async function that works out signals and stores them.
async def get_signals(chart_id: int, t_from: datetime, t_to: datetime, rule_code: str | None) -> Outcome:
    # Explain what it does and that it replaces the old signals of the window.
    """Evaluate the window against the frozen limit rows, store the result (replacing the window's old
    signals in one transaction), then return the stored rows (filtered by rule_code)."""
    # Work out the signals of the window.
    chart, records, counts = await evaluate_signals(chart_id, t_from, t_to, rule_code)
    # Take the current time in UTC.
    detected_at = datetime.now(timezone.utc)
    # Store the signals, replacing the old ones of the window.
    await repo.insert_signals(
        # Add the detection time to each record.
        chart_id, [{**r, "detected_at": detected_at} for r in records],
        # Say which parameter and window to replace.
        window=(chart["PARAM_ID"], t_from, t_to),
    )
    # Read the stored signals back, filtered by rule code.
    stored = await repo.fetch_signals(chart_id, chart["PARAM_ID"], t_from, t_to, rule_code)
    # Return the stored rows with missing values turned into none.
    return Outcome(stored.frame.astype(object).where(stored.frame.notna(), None).to_dict("records"),
                   # Add the query id and the counts.
                   stored.query_id, counts)
