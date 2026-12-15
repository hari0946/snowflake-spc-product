# Import datetime, used for time window values in the requests.
from datetime import datetime

# Import Literal and Union to describe fixed choices and either-or response types.
from typing import Literal, Union

# Import the FastAPI tools for routes, dependencies, query inputs and the raw request.
from fastapi import APIRouter, Depends, Query, Request
# Import JSONResponse to send back a ready-made JSON answer.
from fastapi.responses import JSONResponse

# Import json to read stored JSON text.
import json
# Import ExitStack to open several temporary settings together and close them all at the end.
from contextlib import ExitStack
# Import SimpleNamespace to build a small object with named fields.
from types import SimpleNamespace

# Import the helper that builds the "meta" part of every API answer.
from app.meta import build_meta
# Import the request and response shapes used by the chart routes.
from app.models.charts import (ChartListItemOut, ChartCreateIn, ChartOut, LimitOut, LimitPeriodOut, PointOut, AutocorrelationOut, LevelAlertOut, TrendCheckOut, SeriesLimitOut, SpecCrossingOut, TrendModelOut, Ar1ModelOut, ProductOut, ZoneConfigOut, OpenGapOut, OpenIntervalOut, OpenCountOut, EwmaDesignOut, CusumDesignOut, VMaskOut, ChartConfigIn, ChartConfigOut, ModelFitOut, MovingClModelOut, DispersionOut, LjLinesOut, LjLotOut, SpreadLimitOut, VarianceComponentsOut, SpreadPointOut, SpreadSeriesOut,
                               # Import the remaining shapes, such as signals and acknowledgements.
                               SeriesOut, SignalOut, SignalsOut, StoredSignalOut, AcknowledgeIn, AcknowledgementOut)
# Import the request shape for freezing limits.
from app.models.logic import FreezeIn
# Import the answer wrapper (Envelope) and the helper that converts times to UTC.
from app.models.schemas import Envelope, to_utc
# Import the user roles and the checks that only allow the right people in.
from app.api.auth import OVERRIDE_ROLE, QUALITY_ENGINEER, require_qe_or_manager, require_quality_engineer
# Import the audit tools that record who did what.
from app.audit import Actor, audit, get_actor
# Import the error raised when the request is invalid.
from app.errors import InvalidInput
# Import the standard error answers shown in the API documentation.
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
# Import the service that builds the list of charts.
from app.services import chart_list
# Import the main chart service under the short name svc.
from app.services import charts as svc
# Import the warning rules module.
from app.spc import rules

# Map the Laney-style rule codes to a decision word shown to the user.
LJ_DECISION = {"1_3s": "reject", "1_2s_warning": "warning"}

# Create the router that groups all chart routes under /api/v1/charts.
router = APIRouter(prefix="/api/v1/charts", tags=["charts"], responses=ERROR_RESPONSES)


# Declare a GET route that returns the list of all charts.
@router.get("", response_model=Envelope[list[ChartListItemOut]])
# Define the function that handles that list request.
async def list_charts() -> Envelope[list[ChartListItemOut]]:
    # Explain in a note that this route only reads data and saves nothing.
    """Read only: saves nothing. Every configured chart with its parameter, whether it has frozen limits and the time range it can be drawn over. No chart is
    calculated here. Like the other GET routes it needs no X-User / X-Role headers."""
    # Ask the chart list service for all charts and the ID of the database query used.
    items, query_id = await chart_list.list_charts()
    # Return the charts wrapped in the standard answer with its meta information.
    return Envelope(data=[ChartListItemOut(**x) for x in items], meta=build_meta(query_id))


# Declare a POST route that creates a new chart and answers with status 201.
@router.post("", response_model=Envelope[ChartOut], status_code=201)
# Define the function that creates a chart, receiving the body and the signed-in user.
async def create_chart(body: ChartCreateIn, actor: Actor = Depends(get_actor)) -> Envelope[ChartOut]:
    # Ask the chart service to create the chart.
    out = await svc.create_chart(body)
    # Read the new chart ID and any warnings from the result.
    cid, warnings = (out.data["chart_id"], out.data["warnings"]) if isinstance(out.data, dict) else (out.data, [])
    # Write an audit entry saying who created which chart.
    await audit(actor, "CHART_CREATE", "CHART", cid, body.model_dump(mode="json"), out.query_id)
    # Build the answer from the new ID, the warnings and the settings that were sent.
    data = ChartOut(chart_id=cid, warnings=warnings, **body.model_dump())
    # Return the answer wrapped in the standard envelope.
    return Envelope(data=data, meta=build_meta(out.query_id))


# Define a helper that reads the settings of the MODIFIED chart from the request address.
async def modified_params(delta: float = Query(default=0.01, gt=0, lt=1, description="MODIFIED chart: largest acceptable fraction nonconforming, strictly between 0 and 1"),
                          # Read the type-I error setting for the same chart, which must be between 0 and 1.
                          alpha: float = Query(default=0.00135, gt=0, lt=1, description="MODIFIED chart: type-I error per side, strictly between 0 and 1")) -> None:
    # Explain that only the MODIFIED chart uses these settings.
    """Request parameters of the MODIFIED chart (ignored by every other chart type)."""
    # Store the two settings for the rest of this request.
    svc.MOD_PARAMS.set((float(delta), float(alpha)))


# Declare a POST route that freezes (saves) the control limits of a chart.
@router.post("/{chart_id}/limits/freeze", response_model=Envelope[LimitOut], status_code=201,
             # Attach the standard authorisation error answers to the route.
             responses=AUTH_RESPONSES)
# Define the function that freezes limits, needing a quality engineer or manager.
async def freeze_limits(chart_id: int, body: FreezeIn | None = None, who: tuple[str, str] = Depends(require_qe_or_manager), _mp: None = Depends(modified_params),
                        # Also accept an optional sigma method.
                        sigma_method: str | None = Query(default=None, max_length=32)) -> Envelope[LimitOut]:
    # Explain in a note which role is needed and which errors can come back.
    """Role quality_engineer (headers X-User, X-Role). locked_by is the X-User value. 409 INSUFFICIENT_BASELINE (n_found, n_required) below 20 points,
    UNEXPLAINED_OUT_OF_LIMIT_POINTS, SPREAD_NOT_IN_CONTROL, AUTOCORRELATED_BASELINE; the optional body (force, force_unstable_baseline,
    acknowledge_autocorrelation + reason) overrides the first three and the last, and the override is audited."""
    # Import the logic service that builds the freeze guard.
    from app.services import logic as lsvc
    # Split the signed-in person into user name and role.
    user, role = who
    # Check whether a sigma method was given but it is blank.
    if sigma_method is not None and not sigma_method.strip():
        # If so, stop with an invalid input error.
        raise InvalidInput("sigma_method must name a method, or be left out")
    # Use an empty freeze request if none was sent.
    body = body or FreezeIn()
    # Check whether the person is forcing a freeze below the minimum baseline without the override role.
    if body.force and role != OVERRIDE_ROLE:        # freezing below the minimum baseline is an override: the override role, a reason, and the audit entry
        # Import the Forbidden error.
        from app.errors import Forbidden
        # Stop with a forbidden error explaining the role needed.
        raise Forbidden(f"force (freezing below the minimum baseline) needs the role {OVERRIDE_ROLE!r}")
    # Start an empty list that will collect any overrides used.
    overrides: list = []
    # Import the repository helper under a private name.
    from app.db import repo as _repo
    # Fetch the limits already stored for this chart.
    old = (await _repo.fetch_limits(chart_id, datetime(1900, 1, 1), datetime(9999, 12, 31))).frame
    # Keep the latest old limit as a small record so the audit can show before and after.
    old_row = None if len(old) == 0 else {"limit_id": int(old.iloc[-1]["LIMIT_ID"]), "cl": old.iloc[-1]["CL"], "ucl": old.iloc[-1]["UCL"], "lcl": old.iloc[-1]["LCL"]}
    # Freeze the limits through the service, with a guard that applies the override choices.
    out = await svc.freeze_limits(chart_id, user, sigma_method, lsvc.make_freeze_guard(body.force, body.force_unstable_baseline, body.acknowledge_autocorrelation, body.reason, overrides))
    # Take the result data.
    r = out.data
    # Write an audit entry for the freeze with the old and new limits,
    await audit(Actor(user, role), "LIMITS_FREEZE", "CHART", chart_id,
                # including the limit ID, centre line, control limits, sigma and method,
                {"limit_id": int(r["LIMIT_ID"]), "cl": r["CL"], "ucl": r["UCL"], "lcl": r["LCL"], "sigma": r["SIGMA"], "sigma_method": r["SIGMA_METHOD"],
                 # the number of points, the baseline dates and any overrides,
                 "n_points": r["N_POINTS"], "baseline_from": r.get("BASELINE_FROM"), "baseline_to": r.get("BASELINE_TO"), "overrides": overrides,
                 # the old limits and the new limits.
                 "old_limits": old_row, "new_limits": {"limit_id": int(r["LIMIT_ID"]), "cl": r["CL"], "ucl": r["UCL"], "lcl": r["LCL"]}}, out.query_id)
    # Start building the answer with the new limit's details.
    data = LimitOut(
        # Add the IDs and the centre line and control limits.
        limit_id=int(r["LIMIT_ID"]), chart_id=int(r["CHART_ID"]), cl=r["CL"], ucl=r["UCL"], lcl=r["LCL"],
        # Add the sigma, method, points and source.
        sigma=r["SIGMA"], sigma_method=r["SIGMA_METHOD"], n_points=r["N_POINTS"], limit_source=r["LIMIT_SOURCE"],
        # Add the validity dates, who locked it and when.
        valid_from=r["VALID_FROM"], valid_to=r["VALID_TO"], locked_by=r["LOCKED_BY"], locked_at=r["LOCKED_AT"],
        # Add the constants version and the source query.
        constants_version=r["CONSTANTS_VERSION"], source_query_id=r["SOURCE_QUERY_ID"],
        # Add the baseline start and end.
        baseline_from=r.get("BASELINE_FROM"), baseline_to=r.get("BASELINE_TO"),
    )
    # Return the answer with the query ID and counts.
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))


# Define a helper that tells whether a chart type uses a spread check.
def _gate_applies(d) -> bool:
    # Import the table of chart types.
    from app.spc.charts import CHART_TYPES
    # Look up the chart type from the data.
    ct = CHART_TYPES.get(d["chart_type"])
    # Return True if the type exists and has a spread gate.
    return bool(ct and ct.spread_gate)


# Define a helper that says whether the chart is blocked by the spread chart.
def _blocked(d):
    # Explain what True, False and None mean in a note.
    """True / False from the spread chart; None when the chart has a spread gate but no frozen spread limits exist yet (cannot judge)."""
    # Check whether the spread gate applies but no frozen spread limits exist yet.
    if _gate_applies(d) and not any(not getattr(l, "is_trial", False) for l in d["limits"]):
        # If so, return None because it cannot be judged.
        return None
    # Otherwise return True when the spread is not in control.
    return not d["spread_in_control"]


# Define a helper that gives the reason a chart is blocked.
def _blocked_reason(d):
    # Check whether the spread gate applies but no frozen spread limits exist yet.
    if _gate_applies(d) and not any(not getattr(l, "is_trial", False) for l in d["limits"]):
        # If so, return the reason code saying the spread limits are missing.
        return "SPREAD_LIMITS_MISSING"
    # Otherwise return the range-out-of-control reason, or None when all is well.
    return None if d["spread_in_control"] else "RANGE_OUT_OF_CONTROL"


# Declare a GET route that draws a chart preview without saving anything.
@router.get("/preview/series", response_model=Union[Envelope[SeriesOut], Envelope[SpreadSeriesOut]], responses=ERROR_RESPONSES)
# Define the preview function, which takes all of these inputs from the address.
async def preview_series(
    # Receive the raw request, used later to call the series route.
    request: Request,
    # Read the parameter ID.
    param_id: int = Query(),
    # Read the chart type name.
    chart_type: str = Query(min_length=1, max_length=64),
    # Read the start of the time window, called "from" in the address.
    from_: datetime = Query(alias="from"),
    # Read the end of the time window.
    to: datetime = Query(),
    # Read the machine ID.
    machine_id: str = Query(min_length=1, max_length=256),
    # Read the optional product ID.
    product_id: str | None = Query(default=None, min_length=1, max_length=256),
    # Read how to build subgroups: from a column or by a fixed size.
    subgroup_mode: Literal["column", "size"] = Query(default="column"),
    # Read the subgroup size, if any.
    subgroup_size: int | None = Query(default=None, ge=1),
    # Read which set of warning rules to use.
    rule_set: Literal["WE", "NELSON", "AIAG", "WESTGARD"] = Query(default="WE"),
    # Read the lambda value used by some charts.
    lambda_: float | None = Query(default=None, alias="lambda", allow_inf_nan=False),
    # Read the EWMA L value.
    ewma_l: float | None = Query(default=None, allow_inf_nan=False),
    # Read the CUSUM k value.
    cusum_k: float | None = Query(default=None, allow_inf_nan=False),
    # Read the CUSUM h value.
    cusum_h: float | None = Query(default=None, allow_inf_nan=False),
    # Read which panel of the chart to show.
    panel: Literal["main", "spread", "mr_of_means", "within"] = Query(default="main"),
    # Read which form of the limits to draw.
    limit_form: Literal["exact", "steady_state", "probability", "three_sigma"] = Query(default="exact"),
    # Read which view of the chart to show.
    view: Literal["standard", "vmask", "moving_cl"] = Query(default="standard"),
    # Read an optional lower specification limit typed by the person, used only for this request.
    lsl: float | None = Query(default=None, allow_inf_nan=False, description="specification limit typed by the person, used for this request only; nothing is saved"),
    # Read an optional upper specification limit typed by the person, used only for this request.
    usl: float | None = Query(default=None, allow_inf_nan=False, description="specification limit typed by the person, used for this request only; nothing is saved"),
    # Read the optional Shewhart setting for the combined CUSUM chart.
    shewhart_l: float | None = Query(default=None, gt=0, allow_inf_nan=False, description="CUSUM only: turns the combined Shewhart and CUSUM scheme on for this preview, with this Shewhart limit L"),
    # Read the optional head start for the fast initial response CUSUM.
    fir_fraction: float | None = Query(default=None, ge=0, lt=1, allow_inf_nan=False, description="CUSUM only: the head start f (0 <= f < 1) of the fast initial response CUSUM, for this preview"),
    # Read the optional baseline start for a Phase II preview.
    baseline_from: datetime | None = Query(default=None, description="Phase II preview: where the baseline starts (default: `from`); only with baseline_to"),
    # Read the optional baseline end for a Phase II preview.
    baseline_to: datetime | None = Query(default=None, description="Phase II preview: the limits are fixed from the readings from `baseline_from` to this time (as freezing them would), and the later readings are judged against them. Nothing is saved."),
    # Read whether wide lines should be drawn when the readings drift.
    widen_drift: bool = Query(default=False, description="when the readings drift (lag-1 autocorrelation above 0.5), draw the lines of this preview from the spread of all plotted points (centre +/- 3 s); not standard control limits"),
# Close the inputs and say the function returns a ready-made JSON answer.
) -> JSONResponse:
    # Explain in a note that this route saves nothing.
    """Read only: SAVES NOTHING. The chart that these settings would give, from the real readings, with trial limits. No chart, limit or signal is stored.
    The answer is that of GET /api/v1/charts/{chart_id}/series itself, run inside the server for a chart that exists only during this request."""
    # Import the database helper.
    from app.db import repo
    # Import the chart service under another name.
    from app.services import charts as chart_service
    # Import the helper that calls another route inside this same server.
    from app.services.page_statistics import _call
    # Import the wide-limits helper.
    from app.spc import drift_limits
    # Check that the chart type name is valid.
    chart_service._chart_type(chart_type)
    # Check whether the size mode was chosen without a size.
    if subgroup_mode == "size" and subgroup_size is None:
        # If so, stop with an error asking for the size.
        raise InvalidInput("subgroup_size is required when subgroup_mode is 'size'")
    # Build a temporary chart setting from the request values.
    row = {"PARAM_ID": param_id, "CHART_TYPE": chart_type, "SUBGROUP_MODE": subgroup_mode, "SUBGROUP_SIZE": subgroup_size, "SUBGROUP_SECONDS": None,
           # Add the rule set, baseline placeholders and the chart design numbers.
           "RULE_SET": rule_set, "BASELINE_FROM": None, "BASELINE_TO": None, "LAMBDA": lambda_, "EWMA_L": ewma_l, "CUSUM_K": cusum_k, "CUSUM_H": cusum_h,
           # Mark the chart active, not critical, and give it the machine and product.
           "IS_ACTIVE": True, "IS_CRITICAL": False, "MACHINE_ID": machine_id, "PRODUCT_ID": product_id}
    # Check whether a Shewhart value was given.
    if shewhart_l is not None:
        # If so, add the combined Shewhart and CUSUM rule to the settings.
        row["RULES"] = [{"RULE_CODE": "SHEWHART_CUSUM", "ENABLED": True, "PARAMS": {"L": shewhart_l}}]
    # Check whether a head start was given.
    if fir_fraction is not None:
        # If so, add it to the settings.
        row["FIR_FRACTION"] = fir_fraction
    # Check whether a baseline start was given without a baseline end.
    if baseline_from is not None and baseline_to is None:
        # If so, stop with an error saying the end is needed.
        raise InvalidInput("'baseline_from' needs 'baseline_to'")
    # Check whether a baseline end was given.
    if baseline_to is not None:
        # Check that it lies between the start and end of the window.
        if not from_ < baseline_to < to:
            # If not, stop with an error.
            raise InvalidInput("'baseline_to' must be after 'from' and before 'to'")
        # Use the window start when no baseline start was given.
        start = from_ if baseline_from is None else baseline_from
        # Check that a given baseline start is inside the window and before the baseline end.
        if baseline_from is not None and not from_ <= baseline_from < baseline_to:
            # If not, stop with an error.
            raise InvalidInput("'baseline_from' must not be before 'from', and must be before 'baseline_to'")
        # Put the baseline start and end into the temporary chart settings.
        row["BASELINE_FROM"], row["BASELINE_TO"] = start, baseline_to
    # the same stream rule as when a chart is created: several machines or products need an explicit choice
    # Run the same checks as creating a real chart, such as needing a clear machine or product,
    await chart_service._create_checks(SimpleNamespace(param_id=param_id, machine_id=machine_id, product_id=product_id, baseline_from=from_, baseline_to=to),
                                       # using the chart type that was chosen.
                                       chart_service._chart_type(chart_type))
    # Keep only the time, panel and view settings from the request address.
    query = {k: v for k, v in request.query_params.items() if k in ("from", "to", "panel", "limit_form", "view")}
    # Open a scope that will undo all temporary changes when it ends.
    with ExitStack() as scope:
        # Make the database layer pretend the temporary chart exists.
        scope.enter_context(repo.preview_chart(row))
        # Use the typed specification limits for this request only.
        scope.enter_context(repo.typed_limits(param_id, {"LSL": lsl, "USL": usl}))
        # If a baseline was chosen, do the next lines.
        if baseline_to is not None:                                   # Phase II: freeze the baseline in memory, then judge the window against it
            # Switch on in-memory preview limits.
            scope.enter_context(repo.preview_limits())
            # Import the logic service for the freeze guard.
            from app.services import logic as lsvc          # the same refusals as a real freeze: too few readings, unexplained out-of-limit points, ...
            # Freeze the baseline limits in memory only, with the same checks as a real freeze.
            await chart_service.freeze_limits(repo.PREVIEW_CHART_ID, "preview", None, lsvc.make_freeze_guard(False, False, False, None, []))
        # Call the series route for the temporary chart and keep its answer.
        answer = await _call(request.app, "GET", f"/api/v1/charts/{repo.PREVIEW_CHART_ID}/series", query)
        # If wide lines were asked for, the answer is fine and the chart type supports them, do the next line.
        if widen_drift and baseline_to is None and answer["status"] == 200 and chart_type in drift_limits.WIDE_CHARTS:
            # Make the lines wide if the readings drift.
            await _widen_if_drifting(answer["body"]["data"], row, from_, to, panel, view)
    # Return the answer as JSON with the same status code.
    return JSONResponse(answer["body"], status_code=answer["status"])


# Define a helper that draws wide lines on an answer when the readings drift.
async def _widen_if_drifting(data: dict, row: dict, from_: datetime, to: datetime, panel: str, view: str) -> None:
    # Explain in a note that only the answer is changed and nothing is saved.
    """Draw wide lines on one series answer when the chart's readings drift. Changes the answer only; nothing is saved."""
    # Import the chart service.
    from app.services import charts as chart_service
    # Import the wide-limits helper.
    from app.spc import drift_limits
    # Import the check for related readings.
    from app.spc.charts_variables import autocorrelation_check
    # Load the readings for the window and take their values.
    readings = (await chart_service.load_measurements(row, from_, to)).frame["VALUE"].to_numpy(dtype="float64")
    # Check how strongly each reading follows the previous one.
    r1, linked = autocorrelation_check(readings)
    # If they are strongly and positively linked, do the next line.
    if linked and r1 > 0:
        # Widen the lines in the answer.
        drift_limits.widen(data, row["CHART_TYPE"], panel, view)


# Declare a GET route that returns the chart series, which is the points and limits.
@router.get("/{chart_id}/series", response_model=Union[Envelope[SeriesOut], Envelope[SpreadSeriesOut]])
# Define the function that builds the series, with these inputs from the address.
async def get_series(
    # Receive the raw request.
    request: Request,
    # Read the chart ID.
    chart_id: int,
    # Read the settings of the MODIFIED chart.
    _mp: None = Depends(modified_params),
    # Read the start of the window.
    from_: datetime = Query(alias="from"),
    # Read the end of the window.
    to: datetime = Query(),
    # Read the optional sigma method.
    sigma_method: str | None = Query(default=None, max_length=32),
    # Read which panel of the chart to show.
    panel: Literal["main", "spread", "mr_of_means", "within"] = Query(default="main"),
    # Read the optional in-control fraction for the CCC chart.
    p0: float | None = Query(default=None, description="CCC chart: configured in-control defective fraction (0 < p0 < 1); overrides the baseline estimate"),
    # Read which form of the limits to draw.
    limit_form: Literal["exact", "steady_state", "probability", "three_sigma"] = Query(default="exact", description="EWMA: exact time-varying or steady-state limits; G chart: probability (default) or three_sigma limits"),
    # Read which view of the chart to show.
    view: Literal["standard", "vmask", "moving_cl"] = Query(default="standard", description="CUSUM: 'vmask' adds the cumulative sum and the V-mask; EWMA_PRED: 'moving_cl' shows the forecast as the centre line in original units"),
    # Read the optional rule to evaluate.
    rule_code: str | None = Query(default=None, max_length=40, description="a rule to evaluate on the panel; a spread panel (R, S, MR) accepts beyond_limit only"),
    # Read the spread gate override, which is always refused.
    override_spread_gate: str | None = Query(default=None, description="refused for every role (403): the spread gate is not a per-user setting"),
    # Read whether specification lines are wanted.
    spec_lines: bool = Query(default=False, description="ask for the specification lines; 400 on a chart of statistics (X-bar, R, S, P ...)"),
    # Read whether zone lines are wanted.
    zones: bool = Query(default=False, description="ask for the zone lines; 400 RULE_NOT_APPLICABLE on charts without meaningful zones (MR, EWMA, CUSUM, moving average), 409 without frozen limits"),
    # Read whether wide lines should be drawn for drifting readings.
    widen_drift: bool = Query(default=False, description="a chart WITHOUT fixed limits whose readings drift is drawn with wide lines (centre +/- 3 s); fixed limits are never changed"),
# Say that the function returns either a normal series or a spread series.
) -> Envelope[SeriesOut] | Envelope[SpreadSeriesOut]:
    # Explain in a note what the panel setting does.
    """panel=main (default): the plotted chart. panel=spread: the R chart of an XBAR_R chart (SpreadSeriesOut)."""
    # Check whether wide lines were requested.
    if widen_drift:
        # Import the helper that finds a chart or fails with not found.
        from app.services.charts import _chart_or_404
        # Import the helper that calls another route inside this server.
        from app.services.page_statistics import _call
        # Import the wide-limits helper.
        from app.spc import drift_limits
        # Load the chart's stored settings.
        row = (await _chart_or_404(chart_id)).row
        # Call this same route again without the wide setting.
        answer = await _call(request.app, "GET", f"/api/v1/charts/{chart_id}/series", {k: v for k, v in request.query_params.items() if k != "widen_drift"})
        # Take the data from the answer if it succeeded.
        data = answer["body"].get("data") if answer["status"] == 200 else None
        # If the chart type supports wide lines and has no fixed limits, do the next line.
        if data and row["CHART_TYPE"] in drift_limits.WIDE_CHARTS and all(l.get("limit_id") is None for l in data["limits"]):
            # Widen the lines if the readings drift.
            await _widen_if_drifting(data, row, from_, to, panel, view)
        # Return the answer as JSON with the same status code.
        return JSONResponse(answer["body"], status_code=answer["status"])
    # Check whether zone lines were requested.
    if zones:
        # Import the errors used for this check.
        from app.errors import PreconditionFailed as _PF, RuleNotApplicable as _RNA
        # Import the helpers to find the chart and its type.
        from app.services.charts import _chart_or_404, _chart_type
        # Import the database helper.
        from app.db import repo as _r
        # Load the chart's stored settings.
        _row = (await _chart_or_404(chart_id)).row
        # Look up the chart type.
        _zt = _chart_type(_row["CHART_TYPE"])
        # Check whether this chart does not have meaningful zones.
        if panel != "main" or _zt.ewma or _zt.cusum or _zt.ewma_pred or _zt.uses_span:
            # If so, stop with an error explaining why zones do not apply.
            raise _RNA(f"zones are not meaningful on a {panel if panel != 'main' else _row['CHART_TYPE']} chart (a spread, smoothed or cumulative statistic has no symmetric one-sigma zones)")
        # Load the stored limits for the chart.
        _lim = (await _r.fetch_limits(chart_id, datetime(1900, 1, 1), datetime(9999, 12, 31))).frame
        # Check whether there are no frozen limits.
        if not len(_lim) or not _lim["LOCKED_BY"].notna().any():
            # If so, stop with an error because zones need frozen limits.
            raise _PF("LIMITS_NOT_FROZEN", f"Chart {chart_id} has no frozen limits: no zones are drawn")
    # Check whether specification lines were requested.
    if spec_lines:
        # Import the helpers to find the chart and its type.
        from app.services.charts import _chart_or_404, _chart_type
        # Import the logic module that lists charts allowed to show specification lines.
        from app.spc import logic as _logic
        # Read the chart's type name.
        _ct = (await _chart_or_404(chart_id)).row["CHART_TYPE"]
        # Check that the type is valid.
        _chart_type(_ct)
        # Check whether the panel or type does not allow specification lines.
        if panel != "main" or _ct not in _logic.SPEC_LINE_CHARTS:
            # If so, stop with an error saying they belong on charts of single readings only.
            raise InvalidInput(f"specification lines are not drawn on a {panel if panel != 'main' else _ct} chart: they belong on charts of individual values only", reason_code="SPEC_LINES_NOT_ALLOWED")
    # Check whether an override of the spread gate was requested.
    if override_spread_gate is not None:
        # Import the Forbidden error.
        from app.errors import Forbidden
        # Stop with an error because the spread gate is a deployment setting, not a per-user one.
        raise Forbidden("The spread gate cannot be overridden per user: it is a deployment setting (APP_CONFIG.SPREAD_GATE) and its use is audited")
    # Check whether a rule was asked for on the main panel.
    if panel == "main" and rule_code is not None:
        # Import the helpers to find the chart and check a rule.
        from app.services.charts import _chart_or_404, _chart_type, check_rule_applicable
        # Check that the rule can be used on this chart type.
        check_rule_applicable(_chart_type((await _chart_or_404(chart_id)).row["CHART_TYPE"]), rule_code)
    # Check whether a rule other than beyond_limit was asked for on a spread panel.
    if panel != "main" and rule_code is not None and rule_code != "beyond_limit":
        # Import the rule error.
        from app.errors import RuleNotApplicable
        # Stop with an error because only beyond_limit applies to spread panels.
        raise RuleNotApplicable(f"rule {rule_code!r} is a normal-theory zone / run rule and does not apply to the {panel} panel (R, S and MR charts use beyond_limit only)")
    # Check whether a spread panel was requested.
    if panel != "main":
        # Build the spread series for the window.
        sp = await svc.build_spread_series(chart_id, to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None), panel)
        # Take its data.
        d = sp.data
        # Start building the spread answer,
        data = SpreadSeriesOut(
            # starting with the chart type, panel, control status and warnings.
            chart_type=d["chart_type"], panel=d.get("panel", "spread"), in_control=d["in_control"], warnings=d["warnings"], n_skipped=d.get("n_skipped", 0), reason_code=d.get("reason_code"),
            # Add the points, each with its IDs, time,
            points=[SpreadPointOut(subgroup_id=p["subgroup_id"], point_id=p["point_id"], measurement_id=p.get("measurement_id"), t=p["t"].to_pydatetime(),
                                   # size, value and limits,
                                   n=p["n"], value=p["value"], cl=p["cl"], ucl=p["ucl"], lcl=p["lcl"],
                                   # whether the lower limit was raised to zero,
                                   lcl_is_clamped=p["lcl_is_clamped"],
                                   # and any signals.
                                   signals=[SignalOut(**{**x, "side": svc.SIDE_TO_API[x["side"]]}) for x in p["signals"]])
                    # Do this for every point.
                    for p in d["points"]],
            # Add the limits, converting the times for each one.
            limits=[SpreadLimitOut(**{**l, "valid_from": None if l["valid_from"] is None else l["valid_from"].to_pydatetime(),
                                      # Convert the end time too.
                                      "valid_to": None if l["valid_to"] is None else l["valid_to"].to_pydatetime()})
                    # Do this for every limit.
                    for l in d["limits"]],
        )
        # Return the spread answer with the query ID and counts.
        return Envelope(data=data, meta=build_meta(sp.query_id, sp.counts))
    # Build the main chart series for the window.
    out = await svc.build_series(chart_id, to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None), sigma_method, limit_form, view, p0)
    # Import the logic service.
    from app.services import logic as lsvc
    # Add the extra checks and details to the series.
    d = await lsvc.enrich_series(chart_id, out.data)
    # Collect the subgroup sizes.
    sizes = [p.get("n") for p in d["points"] if p.get("n")]
    # Mark whether this is a standardised chart whose limits are shown as Z values.
    std = d["chart_type"] in ("XBAR_Z", "Z_P", "Z_U")          # standardised chart: the limits are shown as Z (0, +3, -3)
    # Start building the series answer,
    data = SeriesOut(
        # starting with the chart type and whether the spread chart is in control.
        chart_type=d["chart_type"], spread_chart_in_control=d["spread_in_control"],
        # Add whether interpretation is blocked.
        interpretation_blocked=_blocked(d),
        # Add the reason for the block.
        interpretation_blocked_reason=_blocked_reason(d),
        # Add the blocked reason, specification lines and gates.
        blocked_reason=None if d["spread_in_control"] else "RANGE_OUT_OF_CONTROL", spec_lines=d.get("spec_lines"), allows_spec_lines=d.get("allows_spec_lines", False), gates=d.get("gates"),
        # Add the subgroups that are out of control, warnings, the between-to-within ratio and the normality warning.
        out_of_control_subgroup_ids=d["bad_subgroup_ids"], warnings=d["warnings"], ratio_between_to_within=d["ratio"], ratio_reason_code=d.get("ratio_reason"), normality_warning=d["normality_warning"], sigma_mr=d["sigma_mr"], suspect_subgroups=d.get("suspect_subgroups"), level_alert=None if d.get("level_alert") is None else LevelAlertOut(**d["level_alert"]), n_rejected_no_product=d.get("n_rejected_no_product"), trend_check=None if d.get("trend_check") is None else TrendCheckOut(**d["trend_check"]), ratio_overall_to_mr=d["ratio_overall_to_mr"],
        # Add the dispersion details if they exist.
        dispersion=None if d.get("dispersion") is None else DispersionOut(**d["dispersion"]),
        # Add the small count warning.
        small_count_warning=d.get("small_count"),
        # Add the open gap details if they exist.
        open_gap=None if d.get("open_gap") is None else OpenGapOut(**d["open_gap"]),
        # Add the open count details if they exist.
        open_count=None if d.get("open_count") is None else OpenCountOut(**d["open_count"]),
        # Add the open interval details if they exist.
        open_interval=None if d.get("open_interval") is None else OpenIntervalOut(**d["open_interval"]),
        # Add the dispersion ratio.
        dispersion_ratio=d.get("dispersion_ratio"),
        # Add the design of the CUSUM or EWMA chart if it exists.
        design=None if d.get("design") is None else (CusumDesignOut(**d["design"]) if "k" in d["design"] else EwmaDesignOut(**d["design"])),
        # Add the V-mask if it exists.
        mask=None if d.get("mask") is None else VMaskOut(**d["mask"]),
        # Add the estimate of the shift.
        shift_estimate=d.get("shift_estimate"),
        # Add the lot lines if they exist.
        lines=None if d.get("lines") is None else LjLinesOut(**d["lines"]),
        # Add the lot details if they exist.
        lot=None if d.get("lot") is None else LjLotOut(**d["lot"]),
        # Add whether the result is provisional.
        provisional=d.get("provisional"),
        # Add the zone settings if they exist.
        config=None if d.get("config") is None else ZoneConfigOut(**d["config"]),
        # Add the product list if it exists.
        products=None if d.get("products") is None else [ProductOut(**x) for x in d["products"]],
        # Add the products that are missing a baseline.
        products_missing_baseline=d.get("products_missing"),
        # Add the fitted model if it exists.
        model=None if d.get("model") is None else (Ar1ModelOut(**d["model"]) if "phi" in d["model"] else MovingClModelOut(**d["model"]) if "sigma_e" in d["model"] and "slope" not in d["model"] else TrendModelOut(**d["model"])),
        # Add the projected crossing of a specification limit if it exists.
        projected_spec_crossing=None if d.get("crossing") is None else SpecCrossingOut(**d["crossing"]),
        # Add the autocorrelation details if they exist.
        autocorrelation=None if d["autocorrelation"] is None else AutocorrelationOut(**d["autocorrelation"]),
        # Build the list of points, each with its ID, time, value and Z value,
        points=[PointOut(point_id=p["point_id"], t=p["t"].to_pydatetime(), value=p["value"], z=p["z"],
                         # and the reason code when the Z value is missing,
                         z_reason_code=p["z_reason_code"] if p["z"] is None else None,
                         # plus its signals with the side and decision,
                         signals=[SignalOut(**{**s, "side": svc.SIDE_TO_API[s["side"]], "decision": LJ_DECISION.get(s["rule_code"])})
                 # for every signal of the point.
                 for s in p["signals"]],
                         # Add the limit ID and the limits that apply to the point.
                         id=p["point_id"], limit_id=p["limit_id"], cl=p["cl"], ucl=p["ucl"], lcl=p["lcl"],
                         # Add whether it is excluded, its subgroup, size, average and whether it is a single reading.
                         is_excluded=p["is_excluded"], subgroup_id=p["subgroup_id"], n=p.get("n"), xbar=p["xbar"], hollow=p.get("n") == 1,
                         # Add the measurement ID and moving range.
                         measurement_id=p.get("measurement_id"), mr=p.get("mr"),
                         # Add the range status, raw value and the other chart-specific numbers.
                         range_out_of_control=p.get("range_out_of_control"), raw=p.get("raw"), w_eff=p.get("w_eff"), t_index=p.get("t_index"), fitted=p.get("fitted"),
                         # Add the residual, predicted value, product and other chart-specific numbers.
                         residual=p.get("residual"), predicted=p.get("predicted"), product_id=p.get("product_id"), i=p.get("i"), event_id=p.get("event_id"), demerits_total=p.get("demerits_total"), ucl_count=p.get("ucl_count"), lcl_count=p.get("lcl_count"), by_class=p.get("by_class"), inspection_id=p.get("inspection_id"), defectives=p.get("defectives"), units=p.get("units"), defects=p.get("defects"), count=p.get("count"), raw_value=p.get("raw_value"),
                         # Add the expected count and the forecast and cumulative numbers.
                         expected_count=p.get("expected_count"), caution=p.get("caution"), forecast=p.get("forecast"), error=p.get("error"), cusum=p.get("cusum"), c_plus=p.get("c_plus"), c_minus=p.get("c_minus"),
                         # Add the counts, run ID and level.
                         n_plus=p.get("n_plus"), n_minus=p.get("n_minus"), run_id=p.get("run_id"), level=p.get("level"),
                         # Add the target, zone and side.
                         target=p.get("target"), sigma_p=p.get("sigma_p"), zone=p.get("zone"), side=p.get("side"),
                         # Add the weight, score and signal details.
                         weight=p.get("weight"), score=p.get("score"), signal=p.get("signal"), mr_z=p.get("mr_z"), evaluated=p.get("evaluated"))
                # Do this for every point.
                for p in d["points"]],
        # Warn when the largest subgroup is more than twice the smallest.
        size_ratio_warning=bool(sizes and max(sizes) / min(sizes) > 2),
        # Build the list of limit periods,
        limit_periods=[LimitPeriodOut(limit_id=l.limit_id, source=l.source,
                                      # with the start time of each,
                                      valid_from=None if l.valid_from is None else l.valid_from.to_pydatetime(),
                                      # and the end time of each,
                                      valid_to=None if l.valid_to is None else l.valid_to.to_pydatetime())
                       # only for frozen limits.
                       for l in d["limits"] if not l.is_trial and l.limit_id is not None],
        # Build the list of limits with their basis, centre line and control limits,
        limits=[SeriesLimitOut(limit_id=l.limit_id, sigma_basis=("within" if l.sigma_method == "midrange_within" else "scatter of midranges" if l.sigma_method == "midrange_between" else None), cl=0.0 if std else l.cl, ucl=3.0 if std else l.ucl,
                               # the lower limit shown as -3 for standardised charts, and the zones, mean and raw centre,
                               lcl=-3.0 if std else l.lcl, zones=getattr(l, "zones", None), mu=l.cl if d["chart_type"] == "XBAR_Z" else None, center_raw=l.cl if d["chart_type"] in ("Z_P", "Z_U") else None,
                               # the within sigma and the sigma,
                               sigma_within=l.sigma if d["chart_type"] == "XBAR_Z" else None, sigma=l.sigma,
                               # the method, trial status and the chart-specific rates,
                               sigma_method=l.sigma_method, is_trial=l.is_trial or l.baseline_is_trial, pbar=(l.cl if d["chart_type"] == "P_CHART" else l.cl / l.n if d["chart_type"] == "NP_CHART" and l.n else None),
                               # whether the lower limit was raised, the size and other numbers,
                               lcl_is_clamped=l.lcl_is_clamped, n=l.n, ubar=l.cl if d["chart_type"] == "U_CHART" else None, median=l.median, p_hat=l.p_hat, limit_form=l.limit_form, cl_time=l.cl_time, ucl_time=l.ucl_time, lcl_time=l.lcl_time, transform=l.transform,
                               # the centre and the alpha values,
                               center=l.cl if d["chart_type"] in ("LANEY_P", "LANEY_U", "D_CHART") else None, achieved_alpha_upper=l.achieved_alpha_upper, achieved_alpha_lower=l.achieved_alpha_lower, three_sigma_ucl=l.three_sigma_ucl, p0=l.p0, low_signal_possible=l.low_signal_possible, var_sum=l.var_sum, weights=l.weights,
                               # the sigma for Z charts, alpha, degrees of freedom and span,
                               sigma_z=l.sigma if d["chart_type"] in ("LANEY_P", "LANEY_U") else None, alpha=l.alpha, df=l.df, span=l.span,
                               # and the start and end times.
                               valid_from=None if l.valid_from is None else l.valid_from.to_pydatetime(),
                               # Close the list of limits with the end time.
                               valid_to=None if l.valid_to is None else l.valid_to.to_pydatetime())
                # Do this for every limit.
                for l in d["limits"]],
    )
    # Return the series with the query ID and counts.
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))


# Declare a GET route that returns the variance components of a chart.
@router.get("/{chart_id}/variance-components", response_model=Envelope[VarianceComponentsOut])
# Define the function that does it.
async def get_variance_components(chart_id: int) -> Envelope[VarianceComponentsOut]:
    # Explain in a note what the components are.
    """Between / within variance components of a THREE_WAY chart, from its baseline subgroups."""
    # Calculate the variance components with the service.
    out = await svc.variance_components(chart_id)
    # Take the result data.
    r = out.data
    # Build the answer,
    data = VarianceComponentsOut(
        # with the within and between sigma, the combined sigma and the percentage between,
        sigma_within=r.sigma_within, sigma_between=r.sigma_between, sigma_bw=r.sigma_bw, pct_between=r.pct_between,
        # whether the between value was set to zero, whether it is approximate and the method used,
        between_clamped=r.between_clamped, approximate=r.approximate, within_method=r.within_method,
        # the sigma of the averages and the number of subgroups.
        sigma_xbar=r.sigma_xbar, n_subgroups=r.k)
    # Return the answer with the query ID and counts.
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))


# Declare a PUT route that changes the design settings of a chart.
@router.put("/{chart_id}/config", response_model=Envelope[ChartConfigOut])
# Define the function that does it, with the signed-in user.
async def put_chart_config(chart_id: int, body: ChartConfigIn, actor: Actor = Depends(get_actor)) -> Envelope[ChartConfigOut]:
    # Explain in a note which settings can be changed and their allowed values.
    """Set the EWMA design parameters lambda (0.01 <= lambda <= 1) and / or L (> 0) of a chart."""
    # Update the chart settings through the service.
    out = await svc.update_chart_config(chart_id, body.lambda_, body.L)
    # Take the result data.
    r = out.data
    # Build the answer with the chart ID, lambda and L.
    data = ChartConfigOut(chart_id=int(r["CHART_ID"]), lambda_=r["LAMBDA"], L=r["EWMA_L"])
    # Write an audit entry saying who changed the settings.
    await audit(actor, "CHART_CONFIG_UPDATE", "CHART", chart_id, {"lambda": r["LAMBDA"], "L": r["EWMA_L"]}, out.query_id)
    # Return the answer with the query ID.
    return Envelope(data=data, meta=build_meta(out.query_id))


# Declare a POST route that fits the model of a prediction chart.
@router.post("/{chart_id}/model/fit", response_model=Envelope[ModelFitOut])
# Define the function that does it, with the signed-in user.
async def fit_model(chart_id: int, actor: Actor = Depends(get_actor)) -> Envelope[ModelFitOut]:
    # Explain in a note how lambda is fitted and stored.
    """Fit lambda of an EWMA_PRED chart on its baseline (minimum SSE over [0.05, 0.95]) and store it in the chart config."""
    # Fit the model with the service.
    out = await svc.fit_ewma_model(chart_id)
    # Take the fit result.
    f = out.data
    # Write an audit entry saying a model was fitted.
    await audit(actor, "MODEL_FIT", "CHART", chart_id, {"lambda": f.lam, "sse": f.sse, "n": f.n}, out.query_id)
    # Build the answer with lambda, error numbers and whether it hit its limit,
    data = ModelFitOut(lambda_=f.lam, sse=f.sse, sigma_e=f.sigma_e, n=f.n, at_bound=f.at_bound, bound=f.bound,
                       # the recommendation and a warning if the model is nearly a random walk.
                       recommendation=f.recommendation, warnings=["RANDOM_WALK"] if svc.pred_random_walk_warning(f.lam) else [])
    # Return the answer with the query ID and counts.
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))


# Define a helper that turns stored point IDs into a list of text IDs.
def _pattern_ids(v) -> list[str]:
    # Read the stored JSON text if needed and convert each ID to text.
    return [str(int(i)) for i in (json.loads(v) if isinstance(v, str) else (v or []))]


# Declare a POST route that records that a signal was acknowledged.
@router.post("/{chart_id}/signals/{signal_id}/acknowledge", response_model=Envelope[AcknowledgementOut], responses=AUTH_RESPONSES)
# Define the function that does it, receiving the chart ID, signal ID and an optional note,
async def acknowledge_signal(chart_id: int, signal_id: int, body: AcknowledgeIn | None = None,
                             # and requiring a quality engineer.
                             user: str = Depends(require_quality_engineer)) -> Envelope[AcknowledgementOut]:
    # Explain in a note that it records who acknowledged and when.
    """Role quality_engineer. Records who acknowledged the signal and when; a signal is acknowledged once."""
    # Take the note if one was given.
    note = body.note if body else None
    # Record the acknowledgement through the service.
    out = await svc.acknowledge_signal(chart_id, signal_id, user, note)
    # Write an audit entry saying who acknowledged which signal,
    await audit(Actor(user, QUALITY_ENGINEER), "SIGNAL_ACKNOWLEDGE", "SIGNAL", signal_id,
                # with the chart, the point, the rule and the note.
                {"chart_id": chart_id, "point_id": out.data["point_id"], "rule_code": out.data["rule_code"], "note": note}, out.query_id)
    # Return the acknowledgement with the query ID.
    return Envelope(data=AcknowledgementOut(**out.data), meta=build_meta(out.query_id))


# Declare a GET route that lists the stored signals of a chart.
@router.get("/{chart_id}/signals", response_model=Envelope[SignalsOut])
# Define the function that does it, with these inputs from the address.
async def get_signals(
    # Read the chart ID.
    chart_id: int,
    # Read the start of the window.
    from_: datetime = Query(alias="from"),
    # Read the end of the window.
    to: datetime = Query(),
    # Read an optional rule code to filter by.
    rule_code: str | None = Query(default=None, min_length=1, max_length=64),
# Say that the function returns the list of signals.
) -> Envelope[SignalsOut]:
    # Fetch the stored signals for the window and rule.
    out = await svc.get_signals(chart_id, to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None), rule_code)
    # Build the answer as a list of signals,
    data = SignalsOut(signals=[
        # each with its details,
        StoredSignalOut(
            # starting with the signal ID, point ID, time and rule code,
            signal_id=int(r["SIGNAL_ID"]), point_id=str(int(r["POINT_ID"])), t=r["MEASURED_AT"].to_pydatetime(), rule_code=r["RULE_CODE"],
            # the rule name, side and severity,
            rule_name=rules.rule_name(r["RULE_CODE"]), side=svc.SIDE_TO_API[r["SIDE"]], severity=r["SEVERITY"],
            # the IDs of the points in the pattern,
            pattern_point_ids=_pattern_ids(r["PATTERN_POINT_IDS"]),
            # the limit ID if there is one,
            limit_id=None if r["LIMIT_ID"] is None else int(r["LIMIT_ID"]),
            # who acknowledged it and when,
            acknowledged_by=svc.none_if_na(r.get("ACKNOWLEDGED_BY")), acknowledged_at=svc.none_if_na(r.get("ACKNOWLEDGED_AT")),
            # and the acknowledgement note,
            acknowledge_note=svc.none_if_na(r.get("ACKNOWLEDGE_NOTE")),
        # for every stored signal.
        ) for r in out.data
    ])
    # Return the signals with the query ID and counts.
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))
