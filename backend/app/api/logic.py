# File description: the routes for the SPC logic sheet, such as chart status, signal life cycle, limits history and sampling frequency.
"""SPC logic sheet routes: status, signal life cycle, limit history / trial / manual / revise, subgroup and stream audits, MSA status, sampling frequency."""
# Import the datetime type, used for the time windows.
from datetime import datetime

# Import the tools that build routes, read query settings and set the answer status.
from fastapi import APIRouter, Depends, Query, Response

# Import the role names and the checks that decide who may call each route.
from app.api.auth import OVERRIDE_ROLE, QUALITY_ENGINEER, require_operator_or_above, require_qe_or_manager, require_quality_engineer
# Import the error used when someone is not allowed to do something.
from app.errors import Forbidden
# Import the audit helpers that record who did what.
from app.audit import Actor, audit
# Import the helper that builds the "meta" part of every answer.
from app.meta import build_meta
# Import the answer and request shapes for these routes; "M" is a short name for them.
from app.models import logic as M
# Import the standard envelope and the helper that converts a time to UTC.
from app.models.schemas import Envelope, to_utc
# Import the lists of error answers shown in the API documentation.
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
# Import the logic service functions; "svc" is a short name for them.
from app.services import logic as svc
# Import the history and machine health services.
from app.services import history_health, machine_health

# Create the group of routes for charts, under /api/v1/charts.
charts = APIRouter(prefix="/api/v1/charts", tags=["spc-logic"], responses=ERROR_RESPONSES)
# Create the group of routes for signals (warnings), including the login error answers.
signals = APIRouter(prefix="/api/v1/signals", tags=["spc-logic"], responses={**ERROR_RESPONSES, **AUTH_RESPONSES})
# Create the group of routes for production lines.
lines = APIRouter(prefix="/api/v1/lines", tags=["spc-logic"], responses=ERROR_RESPONSES)
# Create the group of routes for parameters.
params = APIRouter(prefix="/api/v1/parameters", tags=["spc-logic"], responses=ERROR_RESPONSES)
# Create the group of routes for calculators.
calc = APIRouter(prefix="/api/v1/calculators", tags=["spc-logic"], responses=ERROR_RESPONSES)


# Define a helper that wraps a service result in the standard envelope.
def _env(out, model=None, status_counts=True):
    # Take the data out of the result.
    d = out.data
    # Fill the answer model with the data when it is a dictionary, and attach the meta information.
    return Envelope(data=model(**d) if model and isinstance(d, dict) else d, meta=build_meta(out.query_id, out.counts))


# ---- 1 status and signal life cycle ---------------------------------------------------------------------------------------------------

# Register a GET route that returns the status of one chart.
@charts.get("/{chart_id}/status", response_model=Envelope[M.ChartStatusOut])
# Define the function; it takes the chart id and an optional number of recent points to look at.
async def get_chart_status(chart_id: int, window_points: int | None = Query(default=None, ge=1, le=1000, description="default APP_CONFIG.STATUS_WINDOW_POINTS (25)")):
    # Description text: trial, signal or in_control, depending on the limits and unacknowledged warnings.
    """'trial' without frozen limits; 'signal' while a signal in the last window_points points is unacknowledged; else 'in_control'."""
    # Import the app settings here, where they are needed.
    from app import appconfig
    # Ask the service for the chart status, using the default window if none was given, and return it.
    return _env(await svc.chart_status(chart_id, window_points or appconfig.get_status_window_points()), M.ChartStatusOut)


# Register a GET route that returns the status of one line.
@lines.get("/{line_id}/status", response_model=Envelope[M.LineStatusOut])
# Define the function; it takes the line id.
async def get_line_status(line_id: str):
    # Ask the service for the line status and return it in an envelope.
    return _env(await svc.line_status(line_id), M.LineStatusOut)


# Register a GET route that checks the health of a machine.
@lines.get("/{line_id}/health-check", response_model=Envelope[M.MachineHealthOut])
# Define the function; it takes the line id.
async def get_machine_health(line_id: str):
    # Description text: it only reads and stores nothing; it returns healthy, unhealthy or not_checked.
    """READ ONLY, stores nothing. healthy / unhealthy / not_checked from the machine's saved charts; see app.services.machine_health for the rule."""
    # Run the health check, which gives back the data and the query id.
    data, query_id = await machine_health.health_check(line_id)
    # Return the data in an envelope with the meta information.
    return Envelope(data=M.MachineHealthOut(**data), meta=build_meta(query_id))


# Register a GET route that compares a new period with a base period of the stored readings.
@lines.get("/{line_id}/history-check", response_model=Envelope[M.HistoryHealthOut])
# Define the function; it takes the line id and an optional base period start and end.
async def get_history_health(line_id: str, base_from: datetime | None = None, base_to: datetime | None = None,
                             # Also take the optional start and end of the new period.
                             new_from: datetime | None = None, new_to: datetime | None = None):
    # Description text: it only reads and stores nothing.
    """READ ONLY, stores nothing. The new period compared with the base period of the stored readings; see app.services.history_health for the rule."""
    # Define a small helper that converts a time to UTC without a time zone, and keeps None as None.
    naive = lambda t: None if t is None else to_utc(t).replace(tzinfo=None)
    # Run the history check with the four converted times.
    data, query_id = await history_health.history_check(line_id, naive(base_from), naive(base_to), naive(new_from), naive(new_to))
    # Return the data in an envelope with the meta information.
    return Envelope(data=M.HistoryHealthOut(**data), meta=build_meta(query_id))


# Register a GET route that returns the reaction metrics of a line.
@lines.get("/{line_id}/reaction-metrics", response_model=Envelope[M.ReactionMetricsOut])
# Define the function; it takes the line id.
async def get_reaction_metrics(line_id: str):
    # Ask the service for the metrics and return them in an envelope.
    return _env(await svc.reaction_metrics(line_id), M.ReactionMetricsOut)


# Register a GET route that lists signals (cases).
@signals.get("", response_model=Envelope[list[M.SignalCaseOut]])
# Define the function; it takes a status filter that may only be one of the allowed words.
async def list_signals(status: str | None = Query(default="open", pattern="^(open|acknowledged|in_action|closed|closed_no_cause|any)$"),
                       # Also take an optional line id filter and an optional chart id filter.
                       line_id: str | None = Query(default=None, max_length=64), chart_id: int | None = Query(default=None)):
    # Description text: one case per point; several rules on the same point share one case.
    """Cases (one per point: several rules on the same point share one case) of a line or chart, filtered by life-cycle status."""
    # Ask the service for the signals and return them in an envelope.
    return _env(await svc.list_signals(status, line_id, chart_id))


# Register a POST route that acknowledges a signal.
@signals.post("/{signal_id}/acknowledge", response_model=Envelope[M.SignalCaseOut])
# Define the function; it takes the signal id, an optional body and the user, who must be an operator or above.
async def acknowledge_signal(signal_id: int, body: M.SignalAckIn | None = None, who: tuple[str, str] = Depends(require_operator_or_above)):
    # Description text: open becomes acknowledged, and with an action text becomes in_action; nothing is deleted.
    """Role operator or above (X-User, X-Role). open -> acknowledged; with action_text -> in_action. The signal is never deleted."""
    # Use an empty body if none was sent.
    body = body or M.SignalAckIn()
    # Ask the service to acknowledge the signal and keep the result.
    out = await svc.acknowledge(signal_id, who[0], body.cause_code, body.action_text)
    # Write an audit record with the cause, the action and the new status.
    await audit(Actor(*who), "SIGNAL_ACKNOWLEDGE", "SIGNAL", signal_id, {"cause_code": body.cause_code, "action_text": body.action_text, "status": out.data["status"]}, out.query_id)
    # Return the signal in an envelope.
    return _env(out, M.SignalCaseOut)


# Register a POST route that closes a signal.
@signals.post("/{signal_id}/close", response_model=Envelope[M.SignalCaseOut])
# Define the function; it takes the signal id, the body and the user, who must be an operator or above.
async def close_signal(signal_id: int, body: M.SignalCloseIn, who: tuple[str, str] = Depends(require_operator_or_above)):
    # Description text: it needs a cause, an action and a verification, or the no-cause flag; incomplete input gives 400.
    """acknowledged / in_action -> closed (cause_code, action_text, verification required) or closed_no_cause (no_cause_found = true). 400 when incomplete."""
    # Ask the service to close the signal and keep the result.
    out = await svc.close(signal_id, who[0], body.cause_code, body.action_text, body.verification, body.no_cause_found)
    # Write an audit record with the request details and the new status.
    await audit(Actor(*who), "SIGNAL_CLOSE", "SIGNAL", signal_id, {**body.model_dump(), "status": out.data["status"]}, out.query_id)
    # Return the signal in an envelope.
    return _env(out, M.SignalCaseOut)


# Register a GET route that returns the reaction plan of a chart.
@charts.get("/{chart_id}/reaction-plan", response_model=Envelope[M.ReactionPlanOut])
# Define the function; it takes the chart id.
async def get_reaction_plan(chart_id: int):
    # Ask the service for the plan and return it in an envelope.
    return _env(await svc.get_reaction_plan(chart_id), M.ReactionPlanOut)


# Register a PUT route that saves the reaction plan of a chart.
@charts.put("/{chart_id}/reaction-plan", response_model=Envelope[M.ReactionPlanOut], responses=AUTH_RESPONSES)
# Define the function; it takes the chart id, the plan and the user, who must be a quality engineer.
async def put_reaction_plan(chart_id: int, body: M.ReactionPlanIn, user: str = Depends(require_quality_engineer)):
    # Ask the service to save the steps of the plan.
    out = await svc.put_reaction_plan(chart_id, body.steps)
    # Write an audit record saying the plan was set, with its steps.
    await audit(Actor(user, QUALITY_ENGINEER), "REACTION_PLAN_SET", "CHART", chart_id, {"steps": out.data["steps"]}, out.query_id)
    # Return the plan in an envelope.
    return _env(out, M.ReactionPlanOut)


# Register a POST route that activates a chart.
@charts.post("/{chart_id}/activate", response_model=Envelope[M.ActivateOut], responses=AUTH_RESPONSES)
# Define the function; it takes the chart id and the user, who must be a quality engineer.
async def activate_chart(chart_id: int, user: str = Depends(require_quality_engineer)):
    # Description text: it gives a 409 error while the chart has no reaction plan.
    """409 REACTION_PLAN_REQUIRED while the chart has no reaction plan."""
    # Ask the service to activate the chart.
    out = await svc.activate_chart(chart_id)
    # Write an audit record saying the chart was activated.
    await audit(Actor(user, QUALITY_ENGINEER), "CHART_ACTIVATE", "CHART", chart_id, {"plan_steps": out.data["plan_steps"]}, out.query_id)
    # Return the result in an envelope.
    return _env(out, M.ActivateOut)


# ---- 2 subgroups, 16 resolution, 18 streams, 21 sample size, 11 adjustments ---------------------------------------------------------------

# Register a GET route that audits the subgroups of a chart.
@charts.get("/{chart_id}/subgroup-audit", response_model=Envelope[M.SubgroupAuditOut])
# Define the function; it takes the chart id.
async def get_subgroup_audit(chart_id: int):
    # Ask the service for the audit and return it in an envelope.
    return _env(await svc.subgroup_audit(chart_id), M.SubgroupAuditOut)


# Register a GET route that checks the measurement resolution of a chart.
@charts.get("/{chart_id}/resolution-check", response_model=Envelope[M.ResolutionOut])
# Define the function; it takes the chart id.
async def get_resolution_check(chart_id: int):
    # Ask the service for the check and return it in an envelope.
    return _env(await svc.resolution_check(chart_id), M.ResolutionOut)


# Register a GET route that checks the data streams of a chart.
@charts.get("/{chart_id}/stream-check", response_model=Envelope[M.StreamCheckOut])
# Define the function; it takes the chart id.
async def get_stream_check(chart_id: int):
    # Ask the service for the check and return it in an envelope.
    return _env(await svc.stream_check(chart_id), M.StreamCheckOut)


# Register a GET route that checks the sample size of a chart.
@charts.get("/{chart_id}/sample-size-check", response_model=Envelope[M.SampleSizeOut])
# Define the function; it takes the chart id.
async def get_sample_size_check(chart_id: int):
    # Ask the service for the check and return it in an envelope.
    return _env(await svc.sample_size_check(chart_id), M.SampleSizeOut)


# Register a GET route that audits the adjustments made on a chart.
@charts.get("/{chart_id}/adjustment-audit", response_model=Envelope[M.AdjustmentAuditOut])
# Define the function; it takes the chart id, the time window and an optional look-back number of points.
async def get_adjustment_audit(chart_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), lookback_points: int | None = Query(default=None, ge=1, le=1000, description="default APP_CONFIG.ADJUSTMENT_LOOKBACK_POINTS (10)")):
    # Ask the service for the audit with the times converted to UTC, and return it in an envelope.
    return _env(await svc.adjustment_audit(chart_id, to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None), lookback_points), M.AdjustmentAuditOut)


# ---- 4 / 5 / 14 / 23 limits -----------------------------------------------------------------------------------------------------------

# Register a GET route that returns the history of a chart's limits.
@charts.get("/{chart_id}/limits", response_model=Envelope[list[M.LimitVersionOut]])
# Define the function; it takes the chart id.
async def get_limits_history(chart_id: int):
    # Description text: trial, frozen and superseded versions, oldest first; they are replaced, never deleted.
    """Version history of the chart's limits: trial / frozen / superseded rows, oldest first. Rows are superseded (VALID_TO), never deleted."""
    # Ask the service for the history and return it in an envelope.
    return _env(await svc.limits_history(chart_id))


# Register a POST route that saves limits given by the user.
@charts.post("/{chart_id}/limits/manual", response_model=Envelope[M.ManualLimitsOut], status_code=201, responses=AUTH_RESPONSES)
# Define the function; it takes the chart id, the limit values and the user, who must be a quality engineer.
async def post_manual_limits(chart_id: int, body: M.ManualLimitsIn, user: str = Depends(require_quality_engineer)):
    # Description text: limits from a known mean and sigma with a justification; limits equal to the specification are refused.
    """Standards-given limits from mu0 and sigma0 with a justification (LIMIT_SOURCE standard_given). 400 LIMITS_EQUAL_SPEC when they coincide with the specification."""
    # Ask the service to save the manual limits.
    out = await svc.manual_limits(chart_id, user, body.mu0, body.sigma0, body.justification, body.k)
    # Write an audit record with the request details.
    await audit(Actor(user, QUALITY_ENGINEER), "LIMITS_MANUAL", "CHART", chart_id, body.model_dump(), out.query_id)
    # Take the data out of the result.
    d = out.data
    # Return the saved limits (id, centre, upper, lower, sigma, source and justification) in an envelope.
    return Envelope(data=M.ManualLimitsOut(limit_id=int(d["LIMIT_ID"]), cl=d["CL"], ucl=d["UCL"], lcl=d["LCL"], sigma=d["SIGMA"], limit_source=d["LIMIT_SOURCE"], justification=d["justification"]),
                    # Add the meta information to that envelope.
                    meta=build_meta(out.query_id))


# Register a POST route that makes a new version of the limits after a real change.
@charts.post("/{chart_id}/limits/revise", response_model=Envelope[M.ReviseOut], status_code=201, responses=AUTH_RESPONSES)
# Define the function; it takes the chart id, the request, the response object and the user with their role.
async def post_revise_limits(chart_id: int, body: M.ReviseIn, response: Response, who: tuple[str, str] = Depends(require_qe_or_manager)):
    # Description text: it lists the possible 409, 422 and 202 answers and when approval is needed.
    """New limit version after a real change: 409 CHANGE_RECORD_REQUIRED / BASELINE_PREDATES_CHANGE, 422 INSUFFICIENT_DATA, 202 pending_approval for critical charts.
    emergency_override (a revision without a change record) needs the role quality_manager (403 otherwise); every use is listed by GET /exceptions."""
    # Split the user and the role.
    user, role = who
    # If an emergency override was asked for and the role is not allowed to use it, do the next line.
    if body.emergency_override and role != OVERRIDE_ROLE:
        # Refuse because only the quality manager role may use the emergency override.
        raise Forbidden(f"emergency_override needs the role {OVERRIDE_ROLE!r}")
    # Ask the service to revise the limits; it gives back the result and a status code.
    out, code = await svc.revise_limits(chart_id, user, role, body.change_event_id, body.justification, body.baseline_from, body.baseline_to, body.emergency_override)
    # Set the answer status code to what the service said.
    response.status_code = code
    # Collect the request details and the result for the audit record.
    details = {**body.model_dump(mode="json"), "status": out.data["status"], "revision_id": out.data["revision_id"], "exception": body.emergency_override}
    # Write an audit record for the limit revision.
    await audit(Actor(user, role), "LIMITS_REVISE", "CHART", chart_id, details, out.query_id)
    # If an emergency override was used, do the next line.
    if body.emergency_override:
        # Write a second audit record, so every override is listed in the exceptions report.
        await audit(Actor(user, role), "LIMITS_REVISE_EXCEPTION", "CHART", chart_id, details, out.query_id)
    # Return the revision in an envelope.
    return _env(out, M.ReviseOut)


# Register a POST route that approves a limits revision.
@charts.post("/{chart_id}/limits/revisions/{revision_id}/approve", response_model=Envelope[M.ApproveOut], responses=AUTH_RESPONSES)
# Define the function; it takes the chart id, the revision id and the user, who must be a quality engineer.
async def approve_revision(chart_id: int, revision_id: int, user: str = Depends(require_quality_engineer)):
    # Description text: a critical chart's revision must be approved by someone other than the person who asked.
    """A critical chart's revision is applied by an approver who is not the requester."""
    # Ask the service to approve the revision.
    out = await svc.approve_revision(chart_id, revision_id, user)
    # Write an audit record for the approval.
    await audit(Actor(user, QUALITY_ENGINEER), "LIMITS_REVISION_APPROVE", "CHART", chart_id, out.data, out.query_id)
    # Return the result in an envelope.
    return _env(out, M.ApproveOut)


# ---- 17 measurement system, 13 sampling frequency ----------------------------------------------------------------------------------------

# Register a GET route that returns the measurement system status of a parameter.
@params.get("/{param_id}/msa-status", response_model=Envelope[M.MsaStatusOut])
# Define the function; it takes the parameter id and the basis (tv or tolerance).
async def get_msa_status(param_id: int, basis: str = Query(default="tv", pattern="^(tv|tolerance)$")):
    # Ask the service for the status and return it in an envelope.
    return _env(await svc.msa_status(param_id, basis), M.MsaStatusOut)


# Register a POST route for the sampling frequency calculator.
@calc.post("/sampling-frequency", response_model=Envelope[M.SamplingFrequencyOut])
# Define the function; the request body is read into the SamplingFrequencyIn model.
async def post_sampling_frequency(body: M.SamplingFrequencyIn):
    # Ask the service to calculate the frequency from the body and return it in an envelope.
    return _env(await svc.sampling_frequency(body.chart_id, body.design, body.shift_sigma, body.interval_s, body.rate_per_h), M.SamplingFrequencyOut)


# Create the group of routes for exceptions, under /api/v1/exceptions.
exceptions = APIRouter(prefix="/api/v1/exceptions", tags=["spc-logic"], responses=ERROR_RESPONSES)


# Register a GET route that lists the exceptions.
@exceptions.get("", response_model=Envelope[list[M.ExceptionOut]])
# Define the function that handles it.
async def get_exceptions():
    # Description text: every limit revision made with the emergency override, newest first.
    """The exceptions report: every limit revision made with emergency_override (no change record), newest first."""
    # Ask the service for the list and return it in an envelope.
    return _env(await svc.exceptions_list())
