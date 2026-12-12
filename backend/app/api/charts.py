from datetime import datetime

from typing import Literal, Union

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse

import json
from contextlib import ExitStack
from types import SimpleNamespace

from app.meta import build_meta
from app.models.charts import (ChartListItemOut, ChartCreateIn, ChartOut, LimitOut, LimitPeriodOut, PointOut, AutocorrelationOut, LevelAlertOut, TrendCheckOut, SeriesLimitOut, SpecCrossingOut, TrendModelOut, Ar1ModelOut, ProductOut, ZoneConfigOut, OpenGapOut, OpenIntervalOut, OpenCountOut, EwmaDesignOut, CusumDesignOut, VMaskOut, ChartConfigIn, ChartConfigOut, ModelFitOut, MovingClModelOut, DispersionOut, LjLinesOut, LjLotOut, SpreadLimitOut, VarianceComponentsOut, SpreadPointOut, SpreadSeriesOut,
                               SeriesOut, SignalOut, SignalsOut, StoredSignalOut, AcknowledgeIn, AcknowledgementOut)
from app.models.logic import FreezeIn
from app.models.schemas import Envelope, to_utc
from app.api.auth import OVERRIDE_ROLE, QUALITY_ENGINEER, require_qe_or_manager, require_quality_engineer
from app.audit import Actor, audit, get_actor
from app.errors import InvalidInput
from app.responses import AUTH_RESPONSES, ERROR_RESPONSES
from app.services import chart_list
from app.services import charts as svc
from app.spc import rules

LJ_DECISION = {"1_3s": "reject", "1_2s_warning": "warning"}

router = APIRouter(prefix="/api/v1/charts", tags=["charts"], responses=ERROR_RESPONSES)


@router.get("", response_model=Envelope[list[ChartListItemOut]])
async def list_charts() -> Envelope[list[ChartListItemOut]]:
    """Read only: saves nothing. Every configured chart with its parameter, whether it has frozen limits and the time range it can be drawn over. No chart is
    calculated here. Like the other GET routes it needs no X-User / X-Role headers."""
    items, query_id = await chart_list.list_charts()
    return Envelope(data=[ChartListItemOut(**x) for x in items], meta=build_meta(query_id))


@router.post("", response_model=Envelope[ChartOut], status_code=201)
async def create_chart(body: ChartCreateIn, actor: Actor = Depends(get_actor)) -> Envelope[ChartOut]:
    out = await svc.create_chart(body)
    cid, warnings = (out.data["chart_id"], out.data["warnings"]) if isinstance(out.data, dict) else (out.data, [])
    await audit(actor, "CHART_CREATE", "CHART", cid, body.model_dump(mode="json"), out.query_id)
    data = ChartOut(chart_id=cid, warnings=warnings, **body.model_dump())
    return Envelope(data=data, meta=build_meta(out.query_id))


async def modified_params(delta: float = Query(default=0.01, gt=0, lt=1, description="MODIFIED chart: largest acceptable fraction nonconforming, strictly between 0 and 1"),
                          alpha: float = Query(default=0.00135, gt=0, lt=1, description="MODIFIED chart: type-I error per side, strictly between 0 and 1")) -> None:
    """Request parameters of the MODIFIED chart (ignored by every other chart type)."""
    svc.MOD_PARAMS.set((float(delta), float(alpha)))


@router.post("/{chart_id}/limits/freeze", response_model=Envelope[LimitOut], status_code=201,
             responses=AUTH_RESPONSES)
async def freeze_limits(chart_id: int, body: FreezeIn | None = None, who: tuple[str, str] = Depends(require_qe_or_manager), _mp: None = Depends(modified_params),
                        sigma_method: str | None = Query(default=None, max_length=32)) -> Envelope[LimitOut]:
    """Role quality_engineer (headers X-User, X-Role). locked_by is the X-User value. 409 INSUFFICIENT_BASELINE (n_found, n_required) below 20 points,
    UNEXPLAINED_OUT_OF_LIMIT_POINTS, SPREAD_NOT_IN_CONTROL, AUTOCORRELATED_BASELINE; the optional body (force, force_unstable_baseline,
    acknowledge_autocorrelation + reason) overrides the first three and the last, and the override is audited."""
    from app.services import logic as lsvc
    user, role = who
    if sigma_method is not None and not sigma_method.strip():
        raise InvalidInput("sigma_method must name a method, or be left out")
    body = body or FreezeIn()
    if body.force and role != OVERRIDE_ROLE:        # freezing below the minimum baseline is an override: the override role, a reason, and the audit entry
        from app.errors import Forbidden
        raise Forbidden(f"force (freezing below the minimum baseline) needs the role {OVERRIDE_ROLE!r}")
    overrides: list = []
    from app.db import repo as _repo
    old = (await _repo.fetch_limits(chart_id, datetime(1900, 1, 1), datetime(9999, 12, 31))).frame
    old_row = None if len(old) == 0 else {"limit_id": int(old.iloc[-1]["LIMIT_ID"]), "cl": old.iloc[-1]["CL"], "ucl": old.iloc[-1]["UCL"], "lcl": old.iloc[-1]["LCL"]}
    out = await svc.freeze_limits(chart_id, user, sigma_method, lsvc.make_freeze_guard(body.force, body.force_unstable_baseline, body.acknowledge_autocorrelation, body.reason, overrides))
    r = out.data
    await audit(Actor(user, role), "LIMITS_FREEZE", "CHART", chart_id,
                {"limit_id": int(r["LIMIT_ID"]), "cl": r["CL"], "ucl": r["UCL"], "lcl": r["LCL"], "sigma": r["SIGMA"], "sigma_method": r["SIGMA_METHOD"],
                 "n_points": r["N_POINTS"], "baseline_from": r.get("BASELINE_FROM"), "baseline_to": r.get("BASELINE_TO"), "overrides": overrides,
                 "old_limits": old_row, "new_limits": {"limit_id": int(r["LIMIT_ID"]), "cl": r["CL"], "ucl": r["UCL"], "lcl": r["LCL"]}}, out.query_id)
    data = LimitOut(
        limit_id=int(r["LIMIT_ID"]), chart_id=int(r["CHART_ID"]), cl=r["CL"], ucl=r["UCL"], lcl=r["LCL"],
        sigma=r["SIGMA"], sigma_method=r["SIGMA_METHOD"], n_points=r["N_POINTS"], limit_source=r["LIMIT_SOURCE"],
        valid_from=r["VALID_FROM"], valid_to=r["VALID_TO"], locked_by=r["LOCKED_BY"], locked_at=r["LOCKED_AT"],
        constants_version=r["CONSTANTS_VERSION"], source_query_id=r["SOURCE_QUERY_ID"],
        baseline_from=r.get("BASELINE_FROM"), baseline_to=r.get("BASELINE_TO"),
    )
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))


def _gate_applies(d) -> bool:
    from app.spc.charts import CHART_TYPES
    ct = CHART_TYPES.get(d["chart_type"])
    return bool(ct and ct.spread_gate)


def _blocked(d):
    """True / False from the spread chart; None when the chart has a spread gate but no frozen spread limits exist yet (cannot judge)."""
    if _gate_applies(d) and not any(not getattr(l, "is_trial", False) for l in d["limits"]):
        return None
    return not d["spread_in_control"]


def _blocked_reason(d):
    if _gate_applies(d) and not any(not getattr(l, "is_trial", False) for l in d["limits"]):
        return "SPREAD_LIMITS_MISSING"
    return None if d["spread_in_control"] else "RANGE_OUT_OF_CONTROL"


@router.get("/preview/series", response_model=Union[Envelope[SeriesOut], Envelope[SpreadSeriesOut]], responses=ERROR_RESPONSES)
async def preview_series(
    request: Request,
    param_id: int = Query(),
    chart_type: str = Query(min_length=1, max_length=64),
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    machine_id: str = Query(min_length=1, max_length=256),
    product_id: str | None = Query(default=None, min_length=1, max_length=256),
    subgroup_mode: Literal["column", "size"] = Query(default="column"),
    subgroup_size: int | None = Query(default=None, ge=1),
    rule_set: Literal["WE", "NELSON", "AIAG", "WESTGARD"] = Query(default="WE"),
    lambda_: float | None = Query(default=None, alias="lambda", allow_inf_nan=False),
    ewma_l: float | None = Query(default=None, allow_inf_nan=False),
    cusum_k: float | None = Query(default=None, allow_inf_nan=False),
    cusum_h: float | None = Query(default=None, allow_inf_nan=False),
    panel: Literal["main", "spread", "mr_of_means", "within"] = Query(default="main"),
    limit_form: Literal["exact", "steady_state", "probability", "three_sigma"] = Query(default="exact"),
    view: Literal["standard", "vmask", "moving_cl"] = Query(default="standard"),
    lsl: float | None = Query(default=None, allow_inf_nan=False, description="specification limit typed by the person, used for this request only; nothing is saved"),
    usl: float | None = Query(default=None, allow_inf_nan=False, description="specification limit typed by the person, used for this request only; nothing is saved"),
    shewhart_l: float | None = Query(default=None, gt=0, allow_inf_nan=False, description="CUSUM only: turns the combined Shewhart and CUSUM scheme on for this preview, with this Shewhart limit L"),
    fir_fraction: float | None = Query(default=None, ge=0, lt=1, allow_inf_nan=False, description="CUSUM only: the head start f (0 <= f < 1) of the fast initial response CUSUM, for this preview"),
    baseline_from: datetime | None = Query(default=None, description="Phase II preview: where the baseline starts (default: `from`); only with baseline_to"),
    baseline_to: datetime | None = Query(default=None, description="Phase II preview: the limits are fixed from the readings from `baseline_from` to this time (as freezing them would), and the later readings are judged against them. Nothing is saved."),
    widen_drift: bool = Query(default=False, description="when the readings drift (lag-1 autocorrelation above 0.5), draw the lines of this preview from the spread of all plotted points (centre +/- 3 s); not standard control limits"),
) -> JSONResponse:
    """Read only: SAVES NOTHING. The chart that these settings would give, from the real readings, with trial limits. No chart, limit or signal is stored.
    The answer is that of GET /api/v1/charts/{chart_id}/series itself, run inside the server for a chart that exists only during this request."""
    from app.db import repo
    from app.services import charts as chart_service
    from app.services.page_statistics import _call
    from app.spc import drift_limits
    chart_service._chart_type(chart_type)
    if subgroup_mode == "size" and subgroup_size is None:
        raise InvalidInput("subgroup_size is required when subgroup_mode is 'size'")
    row = {"PARAM_ID": param_id, "CHART_TYPE": chart_type, "SUBGROUP_MODE": subgroup_mode, "SUBGROUP_SIZE": subgroup_size, "SUBGROUP_SECONDS": None,
           "RULE_SET": rule_set, "BASELINE_FROM": None, "BASELINE_TO": None, "LAMBDA": lambda_, "EWMA_L": ewma_l, "CUSUM_K": cusum_k, "CUSUM_H": cusum_h,
           "IS_ACTIVE": True, "IS_CRITICAL": False, "MACHINE_ID": machine_id, "PRODUCT_ID": product_id}
    if shewhart_l is not None:
        row["RULES"] = [{"RULE_CODE": "SHEWHART_CUSUM", "ENABLED": True, "PARAMS": {"L": shewhart_l}}]
    if fir_fraction is not None:
        row["FIR_FRACTION"] = fir_fraction
    if baseline_from is not None and baseline_to is None:
        raise InvalidInput("'baseline_from' needs 'baseline_to'")
    if baseline_to is not None:
        if not from_ < baseline_to < to:
            raise InvalidInput("'baseline_to' must be after 'from' and before 'to'")
        start = from_ if baseline_from is None else baseline_from
        if baseline_from is not None and not from_ <= baseline_from < baseline_to:
            raise InvalidInput("'baseline_from' must not be before 'from', and must be before 'baseline_to'")
        row["BASELINE_FROM"], row["BASELINE_TO"] = start, baseline_to
    # the same stream rule as when a chart is created: several machines or products need an explicit choice
    await chart_service._create_checks(SimpleNamespace(param_id=param_id, machine_id=machine_id, product_id=product_id, baseline_from=from_, baseline_to=to),
                                       chart_service._chart_type(chart_type))
    query = {k: v for k, v in request.query_params.items() if k in ("from", "to", "panel", "limit_form", "view")}
    with ExitStack() as scope:
        scope.enter_context(repo.preview_chart(row))
        scope.enter_context(repo.typed_limits(param_id, {"LSL": lsl, "USL": usl}))
        if baseline_to is not None:                                   # Phase II: freeze the baseline in memory, then judge the window against it
            scope.enter_context(repo.preview_limits())
            from app.services import logic as lsvc          # the same refusals as a real freeze: too few readings, unexplained out-of-limit points, ...
            await chart_service.freeze_limits(repo.PREVIEW_CHART_ID, "preview", None, lsvc.make_freeze_guard(False, False, False, None, []))
        answer = await _call(request.app, "GET", f"/api/v1/charts/{repo.PREVIEW_CHART_ID}/series", query)
        if widen_drift and baseline_to is None and answer["status"] == 200 and chart_type in drift_limits.WIDE_CHARTS:
            await _widen_if_drifting(answer["body"]["data"], row, from_, to, panel, view)
    return JSONResponse(answer["body"], status_code=answer["status"])


async def _widen_if_drifting(data: dict, row: dict, from_: datetime, to: datetime, panel: str, view: str) -> None:
    """Draw wide lines on one series answer when the chart's readings drift. Changes the answer only; nothing is saved."""
    from app.services import charts as chart_service
    from app.spc import drift_limits
    from app.spc.charts_variables import autocorrelation_check
    readings = (await chart_service.load_measurements(row, from_, to)).frame["VALUE"].to_numpy(dtype="float64")
    r1, linked = autocorrelation_check(readings)
    if linked and r1 > 0:
        drift_limits.widen(data, row["CHART_TYPE"], panel, view)


@router.get("/{chart_id}/series", response_model=Union[Envelope[SeriesOut], Envelope[SpreadSeriesOut]])
async def get_series(
    request: Request,
    chart_id: int,
    _mp: None = Depends(modified_params),
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    sigma_method: str | None = Query(default=None, max_length=32),
    panel: Literal["main", "spread", "mr_of_means", "within"] = Query(default="main"),
    p0: float | None = Query(default=None, description="CCC chart: configured in-control defective fraction (0 < p0 < 1); overrides the baseline estimate"),
    limit_form: Literal["exact", "steady_state", "probability", "three_sigma"] = Query(default="exact", description="EWMA: exact time-varying or steady-state limits; G chart: probability (default) or three_sigma limits"),
    view: Literal["standard", "vmask", "moving_cl"] = Query(default="standard", description="CUSUM: 'vmask' adds the cumulative sum and the V-mask; EWMA_PRED: 'moving_cl' shows the forecast as the centre line in original units"),
    rule_code: str | None = Query(default=None, max_length=40, description="a rule to evaluate on the panel; a spread panel (R, S, MR) accepts beyond_limit only"),
    override_spread_gate: str | None = Query(default=None, description="refused for every role (403): the spread gate is not a per-user setting"),
    spec_lines: bool = Query(default=False, description="ask for the specification lines; 400 on a chart of statistics (X-bar, R, S, P ...)"),
    zones: bool = Query(default=False, description="ask for the zone lines; 400 RULE_NOT_APPLICABLE on charts without meaningful zones (MR, EWMA, CUSUM, moving average), 409 without frozen limits"),
    widen_drift: bool = Query(default=False, description="a chart WITHOUT fixed limits whose readings drift is drawn with wide lines (centre +/- 3 s); fixed limits are never changed"),
) -> Envelope[SeriesOut] | Envelope[SpreadSeriesOut]:
    """panel=main (default): the plotted chart. panel=spread: the R chart of an XBAR_R chart (SpreadSeriesOut)."""
    if widen_drift:
        from app.services.charts import _chart_or_404
        from app.services.page_statistics import _call
        from app.spc import drift_limits
        row = (await _chart_or_404(chart_id)).row
        answer = await _call(request.app, "GET", f"/api/v1/charts/{chart_id}/series", {k: v for k, v in request.query_params.items() if k != "widen_drift"})
        data = answer["body"].get("data") if answer["status"] == 200 else None
        if data and row["CHART_TYPE"] in drift_limits.WIDE_CHARTS and all(l.get("limit_id") is None for l in data["limits"]):
            await _widen_if_drifting(data, row, from_, to, panel, view)
        return JSONResponse(answer["body"], status_code=answer["status"])
    if zones:
        from app.errors import PreconditionFailed as _PF, RuleNotApplicable as _RNA
        from app.services.charts import _chart_or_404, _chart_type
        from app.db import repo as _r
        _row = (await _chart_or_404(chart_id)).row
        _zt = _chart_type(_row["CHART_TYPE"])
        if panel != "main" or _zt.ewma or _zt.cusum or _zt.ewma_pred or _zt.uses_span:
            raise _RNA(f"zones are not meaningful on a {panel if panel != 'main' else _row['CHART_TYPE']} chart (a spread, smoothed or cumulative statistic has no symmetric one-sigma zones)")
        _lim = (await _r.fetch_limits(chart_id, datetime(1900, 1, 1), datetime(9999, 12, 31))).frame
        if not len(_lim) or not _lim["LOCKED_BY"].notna().any():
            raise _PF("LIMITS_NOT_FROZEN", f"Chart {chart_id} has no frozen limits: no zones are drawn")
    if spec_lines:
        from app.services.charts import _chart_or_404, _chart_type
        from app.spc import logic as _logic
        _ct = (await _chart_or_404(chart_id)).row["CHART_TYPE"]
        _chart_type(_ct)
        if panel != "main" or _ct not in _logic.SPEC_LINE_CHARTS:
            raise InvalidInput(f"specification lines are not drawn on a {panel if panel != 'main' else _ct} chart: they belong on charts of individual values only", reason_code="SPEC_LINES_NOT_ALLOWED")
    if override_spread_gate is not None:
        from app.errors import Forbidden
        raise Forbidden("The spread gate cannot be overridden per user: it is a deployment setting (APP_CONFIG.SPREAD_GATE) and its use is audited")
    if panel == "main" and rule_code is not None:
        from app.services.charts import _chart_or_404, _chart_type, check_rule_applicable
        check_rule_applicable(_chart_type((await _chart_or_404(chart_id)).row["CHART_TYPE"]), rule_code)
    if panel != "main" and rule_code is not None and rule_code != "beyond_limit":
        from app.errors import RuleNotApplicable
        raise RuleNotApplicable(f"rule {rule_code!r} is a normal-theory zone / run rule and does not apply to the {panel} panel (R, S and MR charts use beyond_limit only)")
    if panel != "main":
        sp = await svc.build_spread_series(chart_id, to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None), panel)
        d = sp.data
        data = SpreadSeriesOut(
            chart_type=d["chart_type"], panel=d.get("panel", "spread"), in_control=d["in_control"], warnings=d["warnings"], n_skipped=d.get("n_skipped", 0), reason_code=d.get("reason_code"),
            points=[SpreadPointOut(subgroup_id=p["subgroup_id"], point_id=p["point_id"], measurement_id=p.get("measurement_id"), t=p["t"].to_pydatetime(),
                                   n=p["n"], value=p["value"], cl=p["cl"], ucl=p["ucl"], lcl=p["lcl"],
                                   lcl_is_clamped=p["lcl_is_clamped"],
                                   signals=[SignalOut(**{**x, "side": svc.SIDE_TO_API[x["side"]]}) for x in p["signals"]])
                    for p in d["points"]],
            limits=[SpreadLimitOut(**{**l, "valid_from": None if l["valid_from"] is None else l["valid_from"].to_pydatetime(),
                                      "valid_to": None if l["valid_to"] is None else l["valid_to"].to_pydatetime()})
                    for l in d["limits"]],
        )
        return Envelope(data=data, meta=build_meta(sp.query_id, sp.counts))
    out = await svc.build_series(chart_id, to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None), sigma_method, limit_form, view, p0)
    from app.services import logic as lsvc
    d = await lsvc.enrich_series(chart_id, out.data)
    sizes = [p.get("n") for p in d["points"] if p.get("n")]
    std = d["chart_type"] in ("XBAR_Z", "Z_P", "Z_U")          # standardised chart: the limits are shown as Z (0, +3, -3)
    data = SeriesOut(
        chart_type=d["chart_type"], spread_chart_in_control=d["spread_in_control"],
        interpretation_blocked=_blocked(d),
        interpretation_blocked_reason=_blocked_reason(d),
        blocked_reason=None if d["spread_in_control"] else "RANGE_OUT_OF_CONTROL", spec_lines=d.get("spec_lines"), allows_spec_lines=d.get("allows_spec_lines", False), gates=d.get("gates"),
        out_of_control_subgroup_ids=d["bad_subgroup_ids"], warnings=d["warnings"], ratio_between_to_within=d["ratio"], ratio_reason_code=d.get("ratio_reason"), normality_warning=d["normality_warning"], sigma_mr=d["sigma_mr"], suspect_subgroups=d.get("suspect_subgroups"), level_alert=None if d.get("level_alert") is None else LevelAlertOut(**d["level_alert"]), n_rejected_no_product=d.get("n_rejected_no_product"), trend_check=None if d.get("trend_check") is None else TrendCheckOut(**d["trend_check"]), ratio_overall_to_mr=d["ratio_overall_to_mr"],
        dispersion=None if d.get("dispersion") is None else DispersionOut(**d["dispersion"]),
        small_count_warning=d.get("small_count"),
        open_gap=None if d.get("open_gap") is None else OpenGapOut(**d["open_gap"]),
        open_count=None if d.get("open_count") is None else OpenCountOut(**d["open_count"]),
        open_interval=None if d.get("open_interval") is None else OpenIntervalOut(**d["open_interval"]),
        dispersion_ratio=d.get("dispersion_ratio"),
        design=None if d.get("design") is None else (CusumDesignOut(**d["design"]) if "k" in d["design"] else EwmaDesignOut(**d["design"])),
        mask=None if d.get("mask") is None else VMaskOut(**d["mask"]),
        shift_estimate=d.get("shift_estimate"),
        lines=None if d.get("lines") is None else LjLinesOut(**d["lines"]),
        lot=None if d.get("lot") is None else LjLotOut(**d["lot"]),
        provisional=d.get("provisional"),
        config=None if d.get("config") is None else ZoneConfigOut(**d["config"]),
        products=None if d.get("products") is None else [ProductOut(**x) for x in d["products"]],
        products_missing_baseline=d.get("products_missing"),
        model=None if d.get("model") is None else (Ar1ModelOut(**d["model"]) if "phi" in d["model"] else MovingClModelOut(**d["model"]) if "sigma_e" in d["model"] and "slope" not in d["model"] else TrendModelOut(**d["model"])),
        projected_spec_crossing=None if d.get("crossing") is None else SpecCrossingOut(**d["crossing"]),
        autocorrelation=None if d["autocorrelation"] is None else AutocorrelationOut(**d["autocorrelation"]),
        points=[PointOut(point_id=p["point_id"], t=p["t"].to_pydatetime(), value=p["value"], z=p["z"],
                         z_reason_code=p["z_reason_code"] if p["z"] is None else None,
                         signals=[SignalOut(**{**s, "side": svc.SIDE_TO_API[s["side"]], "decision": LJ_DECISION.get(s["rule_code"])})
                 for s in p["signals"]],
                         id=p["point_id"], limit_id=p["limit_id"], cl=p["cl"], ucl=p["ucl"], lcl=p["lcl"],
                         is_excluded=p["is_excluded"], subgroup_id=p["subgroup_id"], n=p.get("n"), xbar=p["xbar"], hollow=p.get("n") == 1,
                         measurement_id=p.get("measurement_id"), mr=p.get("mr"),
                         range_out_of_control=p.get("range_out_of_control"), raw=p.get("raw"), w_eff=p.get("w_eff"), t_index=p.get("t_index"), fitted=p.get("fitted"),
                         residual=p.get("residual"), predicted=p.get("predicted"), product_id=p.get("product_id"), i=p.get("i"), event_id=p.get("event_id"), demerits_total=p.get("demerits_total"), ucl_count=p.get("ucl_count"), lcl_count=p.get("lcl_count"), by_class=p.get("by_class"), inspection_id=p.get("inspection_id"), defectives=p.get("defectives"), units=p.get("units"), defects=p.get("defects"), count=p.get("count"), raw_value=p.get("raw_value"),
                         expected_count=p.get("expected_count"), caution=p.get("caution"), forecast=p.get("forecast"), error=p.get("error"), cusum=p.get("cusum"), c_plus=p.get("c_plus"), c_minus=p.get("c_minus"),
                         n_plus=p.get("n_plus"), n_minus=p.get("n_minus"), run_id=p.get("run_id"), level=p.get("level"),
                         target=p.get("target"), sigma_p=p.get("sigma_p"), zone=p.get("zone"), side=p.get("side"),
                         weight=p.get("weight"), score=p.get("score"), signal=p.get("signal"), mr_z=p.get("mr_z"), evaluated=p.get("evaluated"))
                for p in d["points"]],
        size_ratio_warning=bool(sizes and max(sizes) / min(sizes) > 2),
        limit_periods=[LimitPeriodOut(limit_id=l.limit_id, source=l.source,
                                      valid_from=None if l.valid_from is None else l.valid_from.to_pydatetime(),
                                      valid_to=None if l.valid_to is None else l.valid_to.to_pydatetime())
                       for l in d["limits"] if not l.is_trial and l.limit_id is not None],
        limits=[SeriesLimitOut(limit_id=l.limit_id, sigma_basis=("within" if l.sigma_method == "midrange_within" else "scatter of midranges" if l.sigma_method == "midrange_between" else None), cl=0.0 if std else l.cl, ucl=3.0 if std else l.ucl,
                               lcl=-3.0 if std else l.lcl, zones=getattr(l, "zones", None), mu=l.cl if d["chart_type"] == "XBAR_Z" else None, center_raw=l.cl if d["chart_type"] in ("Z_P", "Z_U") else None,
                               sigma_within=l.sigma if d["chart_type"] == "XBAR_Z" else None, sigma=l.sigma,
                               sigma_method=l.sigma_method, is_trial=l.is_trial or l.baseline_is_trial, pbar=(l.cl if d["chart_type"] == "P_CHART" else l.cl / l.n if d["chart_type"] == "NP_CHART" and l.n else None),
                               lcl_is_clamped=l.lcl_is_clamped, n=l.n, ubar=l.cl if d["chart_type"] == "U_CHART" else None, median=l.median, p_hat=l.p_hat, limit_form=l.limit_form, cl_time=l.cl_time, ucl_time=l.ucl_time, lcl_time=l.lcl_time, transform=l.transform,
                               center=l.cl if d["chart_type"] in ("LANEY_P", "LANEY_U", "D_CHART") else None, achieved_alpha_upper=l.achieved_alpha_upper, achieved_alpha_lower=l.achieved_alpha_lower, three_sigma_ucl=l.three_sigma_ucl, p0=l.p0, low_signal_possible=l.low_signal_possible, var_sum=l.var_sum, weights=l.weights,
                               sigma_z=l.sigma if d["chart_type"] in ("LANEY_P", "LANEY_U") else None, alpha=l.alpha, df=l.df, span=l.span,
                               valid_from=None if l.valid_from is None else l.valid_from.to_pydatetime(),
                               valid_to=None if l.valid_to is None else l.valid_to.to_pydatetime())
                for l in d["limits"]],
    )
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))


@router.get("/{chart_id}/variance-components", response_model=Envelope[VarianceComponentsOut])
async def get_variance_components(chart_id: int) -> Envelope[VarianceComponentsOut]:
    """Between / within variance components of a THREE_WAY chart, from its baseline subgroups."""
    out = await svc.variance_components(chart_id)
    r = out.data
    data = VarianceComponentsOut(
        sigma_within=r.sigma_within, sigma_between=r.sigma_between, sigma_bw=r.sigma_bw, pct_between=r.pct_between,
        between_clamped=r.between_clamped, approximate=r.approximate, within_method=r.within_method,
        sigma_xbar=r.sigma_xbar, n_subgroups=r.k)
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))


@router.put("/{chart_id}/config", response_model=Envelope[ChartConfigOut])
async def put_chart_config(chart_id: int, body: ChartConfigIn, actor: Actor = Depends(get_actor)) -> Envelope[ChartConfigOut]:
    """Set the EWMA design parameters lambda (0.01 <= lambda <= 1) and / or L (> 0) of a chart."""
    out = await svc.update_chart_config(chart_id, body.lambda_, body.L)
    r = out.data
    data = ChartConfigOut(chart_id=int(r["CHART_ID"]), lambda_=r["LAMBDA"], L=r["EWMA_L"])
    await audit(actor, "CHART_CONFIG_UPDATE", "CHART", chart_id, {"lambda": r["LAMBDA"], "L": r["EWMA_L"]}, out.query_id)
    return Envelope(data=data, meta=build_meta(out.query_id))


@router.post("/{chart_id}/model/fit", response_model=Envelope[ModelFitOut])
async def fit_model(chart_id: int, actor: Actor = Depends(get_actor)) -> Envelope[ModelFitOut]:
    """Fit lambda of an EWMA_PRED chart on its baseline (minimum SSE over [0.05, 0.95]) and store it in the chart config."""
    out = await svc.fit_ewma_model(chart_id)
    f = out.data
    await audit(actor, "MODEL_FIT", "CHART", chart_id, {"lambda": f.lam, "sse": f.sse, "n": f.n}, out.query_id)
    data = ModelFitOut(lambda_=f.lam, sse=f.sse, sigma_e=f.sigma_e, n=f.n, at_bound=f.at_bound, bound=f.bound,
                       recommendation=f.recommendation, warnings=["RANDOM_WALK"] if svc.pred_random_walk_warning(f.lam) else [])
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))


def _pattern_ids(v) -> list[str]:
    return [str(int(i)) for i in (json.loads(v) if isinstance(v, str) else (v or []))]


@router.post("/{chart_id}/signals/{signal_id}/acknowledge", response_model=Envelope[AcknowledgementOut], responses=AUTH_RESPONSES)
async def acknowledge_signal(chart_id: int, signal_id: int, body: AcknowledgeIn | None = None,
                             user: str = Depends(require_quality_engineer)) -> Envelope[AcknowledgementOut]:
    """Role quality_engineer. Records who acknowledged the signal and when; a signal is acknowledged once."""
    note = body.note if body else None
    out = await svc.acknowledge_signal(chart_id, signal_id, user, note)
    await audit(Actor(user, QUALITY_ENGINEER), "SIGNAL_ACKNOWLEDGE", "SIGNAL", signal_id,
                {"chart_id": chart_id, "point_id": out.data["point_id"], "rule_code": out.data["rule_code"], "note": note}, out.query_id)
    return Envelope(data=AcknowledgementOut(**out.data), meta=build_meta(out.query_id))


@router.get("/{chart_id}/signals", response_model=Envelope[SignalsOut])
async def get_signals(
    chart_id: int,
    from_: datetime = Query(alias="from"),
    to: datetime = Query(),
    rule_code: str | None = Query(default=None, min_length=1, max_length=64),
) -> Envelope[SignalsOut]:
    out = await svc.get_signals(chart_id, to_utc(from_).replace(tzinfo=None), to_utc(to).replace(tzinfo=None), rule_code)
    data = SignalsOut(signals=[
        StoredSignalOut(
            signal_id=int(r["SIGNAL_ID"]), point_id=str(int(r["POINT_ID"])), t=r["MEASURED_AT"].to_pydatetime(), rule_code=r["RULE_CODE"],
            rule_name=rules.rule_name(r["RULE_CODE"]), side=svc.SIDE_TO_API[r["SIDE"]], severity=r["SEVERITY"],
            pattern_point_ids=_pattern_ids(r["PATTERN_POINT_IDS"]),
            limit_id=None if r["LIMIT_ID"] is None else int(r["LIMIT_ID"]),
            acknowledged_by=svc.none_if_na(r.get("ACKNOWLEDGED_BY")), acknowledged_at=svc.none_if_na(r.get("ACKNOWLEDGED_AT")),
            acknowledge_note=svc.none_if_na(r.get("ACKNOWLEDGE_NOTE")),
        ) for r in out.data
    ])
    return Envelope(data=data, meta=build_meta(out.query_id, out.counts))
