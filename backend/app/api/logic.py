"""SPC logic sheet routes: status, signal life cycle, limit history / trial / manual / revise, subgroup and stream audits, MSA status, sampling frequency."""
from datetime import datetime

from fastapi import APIRouter, Depends, Query, Response

from app.api.auth import OVERRIDE_ROLE, QUALITY_ENGINEER, require_operator_or_above, require_qe_or_manager, require_quality_engineer
from app.errors import Forbidden
from app.audit import Actor, audit
from app.meta import build_meta
from app.models import logic as M
from app.models.schemas import Envelope, to_utc
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
from app.services import logic as svc
from app.services import history_health, machine_health

charts = APIRouter(prefix="/api/v1/charts", tags=["spc-logic"], responses=ERROR_RESPONSES)
signals = APIRouter(prefix="/api/v1/signals", tags=["spc-logic"], responses={**ERROR_RESPONSES, **AUTH_RESPONSES})
lines = APIRouter(prefix="/api/v1/lines", tags=["spc-logic"], responses=ERROR_RESPONSES)
params = APIRouter(prefix="/api/v1/parameters", tags=["spc-logic"], responses=ERROR_RESPONSES)
calc = APIRouter(prefix="/api/v1/calculators", tags=["spc-logic"], responses=ERROR_RESPONSES)


def _env(out, model=None, status_counts=True):
    d = out.data
    return Envelope(data=model(**d) if model and isinstance(d, dict) else d, meta=build_meta(out.query_id, out.counts))


# ---- 1 status and signal life cycle ---------------------------------------------------------------------------------------------------

@charts.get("/{chart_id}/status", response_model=Envelope[M.ChartStatusOut])
async def get_chart_status(chart_id: int, window_points: int | None = Query(default=None, ge=1, le=1000, description="default APP_CONFIG.STATUS_WINDOW_POINTS (25)")):
    """'trial' without frozen limits; 'signal' while a signal in the last window_points points is unacknowledged; else 'in_control'."""
    from app import appconfig
    return _env(await svc.chart_status(chart_id, window_points or appconfig.get_status_window_points()), M.ChartStatusOut)


@lines.get("/{line_id}/status", response_model=Envelope[M.LineStatusOut])
async def get_line_status(line_id: str):
    return _env(await svc.line_status(line_id), M.LineStatusOut)


@lines.get("/{line_id}/health-check", response_model=Envelope[M.MachineHealthOut])
async def get_machine_health(line_id: str):
    """READ ONLY, stores nothing. healthy / unhealthy / not_checked from the machine's saved charts; see app.services.machine_health for the rule."""
    data, query_id = await machine_health.health_check(line_id)
    return Envelope(data=M.MachineHealthOut(**data), meta=build_meta(query_id))


@lines.get("/{line_id}/history-check", response_model=Envelope[M.HistoryHealthOut])
async def get_history_health(line_id: str, base_from: datetime | None = None, base_to: datetime | None = None,
                             new_from: datetime | None = None, new_to: datetime | None = None):
    """READ ONLY, stores nothing. The new period compared with the base period of the stored readings; see app.services.history_health for the rule."""
    naive = lambda t: None if t is None else to_utc(t).replace(tzinfo=None)
    data, query_id = await history_health.history_check(line_id, naive(base_from), naive(base_to), naive(new_from), naive(new_to))
    return Envelope(data=M.HistoryHealthOut(**data), meta=build_meta(query_id))


@lines.get("/{line_id}/reaction-metrics", response_model=Envelope[M.ReactionMetricsOut])
async def get_reaction_metrics(line_id: str):
    return _env(await svc.reaction_metrics(line_id), M.ReactionMetricsOut)


@signals.get("", response_model=Envelope[list[M.SignalCaseOut]])
async def list_signals(status: str | None = Query(default="open", pattern="^(open|acknowledged|in_action|closed|closed_no_cause|any)$"),
                       line_id: str | None = Query(default=None, max_length=64), chart_id: int | None = Query(default=None)):
    """Cases (one per point: several rules on the same point share one case) of a line or chart, filtered by life-cycle status."""
    return _env(await svc.list_signals(status, line_id, chart_id))


@signals.post("/{signal_id}/acknowledge", response_model=Envelope[M.SignalCaseOut])
async def acknowledge_signal(signal_id: int, body: M.SignalAckIn | None = None, who: tuple[str, str] = Depends(require_operator_or_above)):
    """Role operator or above (X-User, X-Role). open -> acknowledged; with action_text -> in_action. The signal is never deleted."""
    body = body or M.SignalAckIn()
    out = await svc.acknowledge(signal_id, who[0], body.cause_code, body.action_text)
    await audit(Actor(*who), "SIGNAL_ACKNOWLEDGE", "SIGNAL", signal_id, {"cause_code": body.cause_code, "action_text": body.action_text, "status": out.data["status"]}, out.query_id)
    return _env(out, M.SignalCaseOut)


@signals.post("/{signal_id}/close", response_model=Envelope[M.SignalCaseOut])
async def close_signal(signal_id: int, body: M.SignalCloseIn, who: tuple[str, str] = Depends(require_operator_or_above)):
    """acknowledged / in_action -> closed (cause_code, action_text, verification required) or closed_no_cause (no_cause_found = true). 400 when incomplete."""
    out = await svc.close(signal_id, who[0], body.cause_code, body.action_text, body.verification, body.no_cause_found)
    await audit(Actor(*who), "SIGNAL_CLOSE", "SIGNAL", signal_id, {**body.model_dump(), "status": out.data["status"]}, out.query_id)
    return _env(out, M.SignalCaseOut)


@charts.get("/{chart_id}/reaction-plan", response_model=Envelope[M.ReactionPlanOut])
async def get_reaction_plan(chart_id: int):
    return _env(await svc.get_reaction_plan(chart_id), M.ReactionPlanOut)


@charts.put("/{chart_id}/reaction-plan", response_model=Envelope[M.ReactionPlanOut], responses=AUTH_RESPONSES)
async def put_reaction_plan(chart_id: int, body: M.ReactionPlanIn, user: str = Depends(require_quality_engineer)):
    out = await svc.put_reaction_plan(chart_id, body.steps)
    await audit(Actor(user, QUALITY_ENGINEER), "REACTION_PLAN_SET", "CHART", chart_id, {"steps": out.data["steps"]}, out.query_id)
    return _env(out, M.ReactionPlanOut)


@charts.post("/{chart_id}/activate", response_model=Envelope[M.ActivateOut], responses=AUTH_RESPONSES)
async def activate_chart(chart_id: int, user: str = Depends(require_quality_engineer)):
    """409 REACTION_PLAN_REQUIRED while the chart has no reaction plan."""
    out = await svc.activate_chart(chart_id)
    await audit(Actor(user, QUALITY_ENGINEER), "CHART_ACTIVATE", "CHART", chart_id, {"plan_steps": out.data["plan_steps"]}, out.query_id)
    return _env(out, M.ActivateOut)


# ---- 2 subgroups, 16 resolution, 18 streams, 21 sample size, 11 adjustments ---------------------------------------------------------------

@charts.get("/{chart_id}/subgroup-audit", response_model=Envelope[M.SubgroupAuditOut])
async def get_subgroup_audit(chart_id: int):
    return _env(await svc.subgroup_audit(chart_id), M.SubgroupAuditOut)


@charts.get("/{chart_id}/resolution-check", response_model=Envelope[M.ResolutionOut])
async def get_resolution_check(chart_id: int):
    return _env(await svc.resolution_check(chart_id), M.ResolutionOut)


@charts.get("/{chart_id}/stream-check", response_model=Envelope[M.StreamCheckOut])
async def get_stream_check(chart_id: int):
    return _env(await svc.stream_check(chart_id), M.StreamCheckOut)


@charts.get("/{chart_id}/sample-size-check", response_model=Envelope[M.SampleSizeOut])
async def get_sample_size_check(chart_id: int):
    return _env(await svc.sample_size_check(chart_id), M.SampleSizeOut)


@charts.get("/{chart_id}/adjustment-audit", response_model=Envelope[M.AdjustmentAuditOut])
async def get_adjustment_audit(chart_id: int, from_: datetime = Query(alias="from"), to: datetime = Query(), lookback_points: int | None = Query(default=None, ge=1, le=1000, description="default APP_CONFIG.ADJUSTMENT_LOOKBACK_POINTS (10)")):
    return _env(await svc.adjustment_audit(chart_id, to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None), lookback_points), M.AdjustmentAuditOut)


# ---- 4 / 5 / 14 / 23 limits -----------------------------------------------------------------------------------------------------------

@charts.get("/{chart_id}/limits", response_model=Envelope[list[M.LimitVersionOut]])
async def get_limits_history(chart_id: int):
    """Version history of the chart's limits: trial / frozen / superseded rows, oldest first. Rows are superseded (VALID_TO), never deleted."""
    return _env(await svc.limits_history(chart_id))


@charts.post("/{chart_id}/limits/manual", response_model=Envelope[M.ManualLimitsOut], status_code=201, responses=AUTH_RESPONSES)
async def post_manual_limits(chart_id: int, body: M.ManualLimitsIn, user: str = Depends(require_quality_engineer)):
    """Standards-given limits from mu0 and sigma0 with a justification (LIMIT_SOURCE standard_given). 400 LIMITS_EQUAL_SPEC when they coincide with the specification."""
    out = await svc.manual_limits(chart_id, user, body.mu0, body.sigma0, body.justification, body.k)
    await audit(Actor(user, QUALITY_ENGINEER), "LIMITS_MANUAL", "CHART", chart_id, body.model_dump(), out.query_id)
    d = out.data
    return Envelope(data=M.ManualLimitsOut(limit_id=int(d["LIMIT_ID"]), cl=d["CL"], ucl=d["UCL"], lcl=d["LCL"], sigma=d["SIGMA"], limit_source=d["LIMIT_SOURCE"], justification=d["justification"]),
                    meta=build_meta(out.query_id))


@charts.post("/{chart_id}/limits/revise", response_model=Envelope[M.ReviseOut], status_code=201, responses=AUTH_RESPONSES)
async def post_revise_limits(chart_id: int, body: M.ReviseIn, response: Response, who: tuple[str, str] = Depends(require_qe_or_manager)):
    """New limit version after a real change: 409 CHANGE_RECORD_REQUIRED / BASELINE_PREDATES_CHANGE, 422 INSUFFICIENT_DATA, 202 pending_approval for critical charts.
    emergency_override (a revision without a change record) needs the role quality_manager (403 otherwise); every use is listed by GET /exceptions."""
    user, role = who
    if body.emergency_override and role != OVERRIDE_ROLE:
        raise Forbidden(f"emergency_override needs the role {OVERRIDE_ROLE!r}")
    out, code = await svc.revise_limits(chart_id, user, role, body.change_event_id, body.justification, body.baseline_from, body.baseline_to, body.emergency_override)
    response.status_code = code
    details = {**body.model_dump(mode="json"), "status": out.data["status"], "revision_id": out.data["revision_id"], "exception": body.emergency_override}
    await audit(Actor(user, role), "LIMITS_REVISE", "CHART", chart_id, details, out.query_id)
    if body.emergency_override:
        await audit(Actor(user, role), "LIMITS_REVISE_EXCEPTION", "CHART", chart_id, details, out.query_id)
    return _env(out, M.ReviseOut)


@charts.post("/{chart_id}/limits/revisions/{revision_id}/approve", response_model=Envelope[M.ApproveOut], responses=AUTH_RESPONSES)
async def approve_revision(chart_id: int, revision_id: int, user: str = Depends(require_quality_engineer)):
    """A critical chart's revision is applied by an approver who is not the requester."""
    out = await svc.approve_revision(chart_id, revision_id, user)
    await audit(Actor(user, QUALITY_ENGINEER), "LIMITS_REVISION_APPROVE", "CHART", chart_id, out.data, out.query_id)
    return _env(out, M.ApproveOut)


# ---- 17 measurement system, 13 sampling frequency ----------------------------------------------------------------------------------------

@params.get("/{param_id}/msa-status", response_model=Envelope[M.MsaStatusOut])
async def get_msa_status(param_id: int, basis: str = Query(default="tv", pattern="^(tv|tolerance)$")):
    return _env(await svc.msa_status(param_id, basis), M.MsaStatusOut)


@calc.post("/sampling-frequency", response_model=Envelope[M.SamplingFrequencyOut])
async def post_sampling_frequency(body: M.SamplingFrequencyIn):
    return _env(await svc.sampling_frequency(body.chart_id, body.design, body.shift_sigma, body.interval_s, body.rate_per_h), M.SamplingFrequencyOut)


exceptions = APIRouter(prefix="/api/v1/exceptions", tags=["spc-logic"], responses=ERROR_RESPONSES)


@exceptions.get("", response_model=Envelope[list[M.ExceptionOut]])
async def get_exceptions():
    """The exceptions report: every limit revision made with emergency_override (no change record), newest first."""
    return _env(await svc.exceptions_list())
