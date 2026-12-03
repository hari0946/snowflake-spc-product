"""SPC logic sheet: use-cases around the pure decision functions of app.spc.logic (repository I/O here, maths there)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from app import appconfig, executor
from app.db import repo
from app.errors import InvalidInput, NotFound, PreconditionFailed, InsufficientData
from app.services import charts as ch
from app.services.charts import Outcome, _chart_or_404, _chart_type, none_if_na
from app.services.measurements import load_measurements
from app.spc import constants, logic

_WIDE_FROM, _WIDE_TO = datetime(1900, 1, 1), datetime(9999, 12, 31)
SEVERITIES = ("high", "medium", "low")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _naive(t) -> datetime:
    t = pd.Timestamp(t)
    return (t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t).to_pydatetime()


def _records(frame: pd.DataFrame) -> list[dict]:
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


async def _frozen_rows(chart_id: int) -> list[dict]:
    return [r for r in _records((await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)).frame) if r.get("LOCKED_BY")]


# ------------------------------------------------------------------ signals: status, life cycle, reaction plan (items 1, 22)

def signal_status(row: dict) -> str:
    """Life-cycle status of a stored signal; rows written before the life cycle existed derive it from the acknowledgement."""
    st = none_if_na(row.get("STATUS"))
    if st:
        return st
    return "acknowledged" if none_if_na(row.get("ACKNOWLEDGED_BY")) else "open"


def signal_view(row: dict, rule_names: dict | None = None) -> dict:
    from app.spc import rules
    return {"signal_id": int(row["SIGNAL_ID"]), "chart_id": int(row["CHART_ID"]), "point_id": str(int(row["POINT_ID"])), "rule_code": row["RULE_CODE"],
            "rule_codes": [row["RULE_CODE"]], "side": ch.SIDE_TO_API.get(none_if_na(row.get("SIDE")), none_if_na(row.get("SIDE"))), "severity": row.get("SEVERITY"),
            "status": signal_status(row), "detected_at": none_if_na(row.get("DETECTED_AT")), "acknowledged_by": none_if_na(row.get("ACKNOWLEDGED_BY")),
            "acknowledged_at": none_if_na(row.get("ACKNOWLEDGED_AT")), "cause_code": none_if_na(row.get("CAUSE_CODE")), "action_text": none_if_na(row.get("ACTION_TEXT")),
            "verification": none_if_na(row.get("VERIFICATION")), "closed_by": none_if_na(row.get("CLOSED_BY")), "closed_at": none_if_na(row.get("CLOSED_AT")),
            "rule_name": rules.rule_name(row["RULE_CODE"]) if row["RULE_CODE"] in rules.RULES else row["RULE_CODE"],
            **logic.signal_escalation(row.get("SEVERITY"), signal_status(row), _py(row.get("DETECTED_AT")), _now().replace(tzinfo=None))}


def _group_cases(views: list[dict]) -> list[dict]:
    """Several rules firing on the same point open one case carrying all rule codes (the first signal's id)."""
    cases: dict[tuple, dict] = {}
    for v in views:
        k = (v["chart_id"], v["point_id"])
        if k in cases:
            cases[k]["rule_codes"].append(v["rule_code"])
            cases[k]["signal_ids"].append(v["signal_id"])
            cases[k]["escalation_level"] = max(cases[k]["escalation_level"], v["escalation_level"])
            cases[k]["is_overdue"] = cases[k]["escalation_level"] > 0
            order = ("open", "acknowledged", "in_action", "closed_no_cause", "closed")       # the case is as far along as its least advanced signal
            if order.index(v["status"]) < order.index(cases[k]["status"]):
                cases[k]["status"] = v["status"]
            if SEVERITIES.index(v["severity"] or "low") < SEVERITIES.index(cases[k]["severity"] or "low"):
                cases[k]["severity"] = v["severity"]
        else:
            cases[k] = {**v, "rule_codes": [v["rule_code"]], "signal_ids": [v["signal_id"]]}
    return list(cases.values())


async def _window_point_ids(chart, ctype, window_points: int) -> tuple[list[str] | None, Any, Any]:
    """The last `window_points` plotted points of the chart: (point ids, first time, last time), or (None, ...) when the chart has no plot of its own."""
    try:
        m = await load_measurements(chart, _WIDE_FROM, _WIDE_TO)
        pts = ctype.plot_points(m.frame)
    except Exception:           # noqa: BLE001  chart types that do not plot measurements
        return None, None, None
    if len(pts.values) == 0:
        return [], None, None
    ids = [str(int(i)) for i in pts.point_ids[-window_points:]]
    t = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    return ids, t.iloc[-len(ids)], t.iloc[-1]


async def chart_status(chart_id: int, window_points: int = 25) -> Outcome:
    """'trial' without frozen limits; else 'signal' while any signal of the last W points is unacknowledged, otherwise 'in_control'. The window is
    (re-)evaluated first, so late-arriving data only re-evaluate the affected window."""
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    frozen = await _frozen_rows(chart_id)
    notices = await _notices(chart_id)
    if not frozen:
        return Outcome({"chart_id": chart_id, **logic.common_cause_and_special_cause(False, [], window_points), "notices": notices}, "q-status")
    ids, t0, t1 = await _window_point_ids(chart, ctype, window_points)
    if ids:
        try:
            await ch.get_signals(chart_id, t0.to_pydatetime(), (t1 + pd.Timedelta(seconds=1)).to_pydatetime(), None)
        except (InvalidInput, PreconditionFailed):
            pass
    res = await repo.fetch_signals_of_charts([chart_id])
    rows = _records(res.frame)
    if ids is not None:
        keep = set(ids)
        rows = [r for r in rows if str(int(r["POINT_ID"])) in keep]
    out = logic.common_cause_and_special_cause(True, [{"status": signal_status(r), "detected_at": none_if_na(r.get("DETECTED_AT"))} for r in rows], window_points)
    return Outcome({"chart_id": chart_id, **out, "notices": notices}, res.query_id)


async def _notices(chart_id: int) -> list[dict]:
    rows = _records((await repo.fetch_notices(chart_id)).frame)
    import json as _j
    return [{"notice_id": int(r["NOTICE_ID"]), "kind": r["KIND"], "limit_id": None if r["LIMIT_ID"] is None else int(r["LIMIT_ID"]), "created_at": none_if_na(r["CREATED_AT"]),
             "created_by": r["CREATED_BY"], "details": _j.loads(r["DETAILS"]) if isinstance(r["DETAILS"], str) else (r["DETAILS"] or {})} for r in rows]


async def note_baseline_change(param_id, measured_at, measurement_id: int, user: str, is_excluded: bool, action: str | None = None) -> int:
    """Editing or excluding baseline data after a freeze does not change the frozen limits: it stores a BASELINE_CHANGED notice on each chart whose frozen
    baseline window holds the reading. Returns the number of notices stored."""
    n, t = 0, pd.Timestamp(measured_at)
    for chart in _records((await repo.fetch_charts_of_param(param_id)).frame):
        cid = int(chart["CHART_ID"])
        for r in await _frozen_rows(cid):
            bf, bt = none_if_na(r.get("BASELINE_FROM")), none_if_na(r.get("BASELINE_TO"))
            if bf is None or bt is None or none_if_na(r["VALID_TO"]) is not None or not (pd.Timestamp(bf) <= t <= pd.Timestamp(bt)):
                continue
            await repo.insert_notice(cid, int(r["LIMIT_ID"]), "BASELINE_CHANGED", {"measurement_id": str(measurement_id), "action": action or ("excluded" if is_excluded else "re-included"),
                                     "note": "frozen limits are unchanged; recalculate deliberately (limits/revise) if the change matters"}, user, _now())
            n += 1
    return n


async def exceptions_list() -> Outcome:
    res = await repo.fetch_audit_by_action("LIMITS_REVISE_EXCEPTION")
    out = [{"at": none_if_na(r["EVENT_AT"]), "actor": r["ACTOR"], "role": r["ACTOR_ROLE"], "chart_id": str(r["ENTITY_ID"]),
            "details": __import__("json").loads(r["DETAILS"]) if isinstance(r["DETAILS"], str) else (r["DETAILS"] or {})} for r in _records(res.frame)]
    return Outcome(out, res.query_id)


async def line_status(line_id: str) -> Outcome:
    """A line is a MACHINE_ID: the status of each of its charts and the aggregate ('signal' when any chart signals, 'trial' when none has frozen limits)."""
    charts = _records((await repo.fetch_charts_of_machine(line_id)).frame)
    per = [(await chart_status(int(c["CHART_ID"]))).data for c in charts]
    if not per:
        raise NotFound(f"No chart on line {line_id!r}")
    states = [p["status"] for p in per]
    agg = "signal" if "signal" in states else "in_control" if "in_control" in states else "trial"
    times = [p["last_signal_at"] for p in per if p["last_signal_at"] is not None]
    return Outcome({"line_id": line_id, "status": agg, "open_signals": sum(p["open_signals"] for p in per), "last_signal_at": max(times) if times else None,
                    "charts": per}, "q-line-status")


async def _signal_or_404(signal_id: int) -> dict:
    row = (await repo.fetch_signal_any(signal_id)).row
    if row is None:
        from app.errors import SignalNotFound
        raise SignalNotFound(signal_id)
    return row


async def list_signals(status: str | None, line_id: str | None, chart_id: int | None) -> Outcome:
    if chart_id is not None:
        chart_ids = [chart_id]
    elif line_id is not None:
        chart_ids = [int(c["CHART_ID"]) for c in _records((await repo.fetch_charts_of_machine(line_id)).frame)]
    else:
        raise InvalidInput("give line_id or chart_id")
    res = await repo.fetch_signals_of_charts(chart_ids, None if status in (None, "any") else status)
    views = [signal_view(r) for r in _records(res.frame)]
    if status == "open":
        views = [v for v in views if v["status"] == "open"]
    return Outcome(_group_cases(views), res.query_id)


async def _update_siblings(row: dict, signal_id: int, fields: dict, require: tuple) -> list[int]:
    """Several rules on the same point are one case: the other signals of the point follow the life-cycle step of the one the user acted on."""
    done = []
    for r in _records((await repo.fetch_signals_of_charts([int(row["CHART_ID"])])).frame):
        if int(r["SIGNAL_ID"]) != signal_id and int(r["POINT_ID"]) == int(row["POINT_ID"]) and (signal_status(r) in [x or "open" for x in require]):
            if (await repo.update_signal(int(r["SIGNAL_ID"]), fields, require)).row.get("updated"):
                done.append(int(r["SIGNAL_ID"]))
    return done


async def acknowledge(signal_id: int, user: str, cause_code: str | None, action_text: str | None) -> Outcome:
    """open -> acknowledged (who, when); with an action text the case goes straight to in_action. The signal is never deleted."""
    row = await _signal_or_404(signal_id)
    nxt = logic.signal_transition(signal_status(row), "acknowledge_with_action" if action_text and action_text.strip() else "acknowledge")
    at = _now()
    fields = {"STATUS": nxt, "ACKNOWLEDGED_BY": user, "ACKNOWLEDGED_AT": _naive(at), "CAUSE_CODE": cause_code, "ACTION_TEXT": action_text, "ACKNOWLEDGE_NOTE": action_text}
    res = await repo.update_signal(signal_id, fields, ("open", None))
    if not (res.row or {}).get("updated"):
        raise PreconditionFailed("INVALID_SIGNAL_TRANSITION", f"Signal {signal_id} changed meanwhile")
    ids = await _update_siblings(row, signal_id, fields, ("open", None))
    return Outcome({**signal_view({**row, **fields}), "acknowledged_at": at, "signal_ids": [signal_id, *ids]}, "q-ack")


async def close(signal_id: int, user: str, cause_code: str | None, action_text: str | None, verification: str | None, no_cause_found: bool) -> Outcome:
    """acknowledged / in_action -> closed (cause, action, verification) or closed_no_cause (investigated, none found; counted in the metrics)."""
    row = await _signal_or_404(signal_id)
    try:
        logic.can_close(cause_code, action_text, verification, no_cause_found)
    except ValueError as e:
        raise InvalidInput(str(e), code_missing=str(e)) from None
    nxt = logic.signal_transition(signal_status(row), "close_no_cause" if no_cause_found else "close")
    at = _now()
    fields = {"STATUS": nxt, "CAUSE_CODE": cause_code, "ACTION_TEXT": action_text, "VERIFICATION": verification, "CLOSED_BY": user, "CLOSED_AT": _naive(at)}
    res = await repo.update_signal(signal_id, fields, ("acknowledged", "in_action"))
    if not (res.row or {}).get("updated"):
        raise PreconditionFailed("INVALID_SIGNAL_TRANSITION", f"Signal {signal_id} changed meanwhile")
    ids = await _update_siblings(row, signal_id, fields, ("acknowledged", "in_action"))
    return Outcome({**signal_view({**row, **fields}), "closed_at": at, "signal_ids": [signal_id, *ids]}, "q-close")


async def reaction_metrics(line_id: str) -> Outcome:
    charts = [int(c["CHART_ID"]) for c in _records((await repo.fetch_charts_of_machine(line_id)).frame)]
    if not charts:
        raise NotFound(f"No chart on line {line_id!r}")
    rows = _records((await repo.fetch_signals_of_charts(charts)).frame)
    sig = [{"severity": r.get("SEVERITY"), "status": signal_status(r), "detected_at": _py(r.get("DETECTED_AT")), "acknowledged_at": _py(r.get("ACKNOWLEDGED_AT")),
            "closed_at": _py(r.get("CLOSED_AT")), "cause_code": none_if_na(r.get("CAUSE_CODE"))} for r in rows]
    now = _now().replace(tzinfo=None)
    return Outcome({"line_id": line_id, **logic.reaction_metrics(sig, now)}, "q-metrics")


def _py(v):
    v = none_if_na(v)
    return None if v is None else _naive(v)


async def get_reaction_plan(chart_id: int) -> Outcome:
    await _chart_or_404(chart_id)
    res = await repo.fetch_reaction_plan(chart_id)
    plan: dict[str, list[str]] = {s: [] for s in SEVERITIES}
    for r in sorted(_records(res.frame), key=lambda r: (r["SEVERITY"], int(r["STEP_NO"]))):
        plan.setdefault(r["SEVERITY"], []).append(r["STEP_TEXT"])
    return Outcome({"chart_id": chart_id, "steps": plan}, res.query_id)


async def put_reaction_plan(chart_id: int, steps: dict[str, list[str]]) -> Outcome:
    await _chart_or_404(chart_id)
    bad = [k for k in steps if k not in SEVERITIES]
    if bad:
        raise InvalidInput(f"severity must be one of {list(SEVERITIES)}; got {bad}")
    rows = [(sev, i + 1, t.strip()) for sev, texts in steps.items() for i, t in enumerate(texts) if t and t.strip()]
    res = await repo.replace_reaction_plan(chart_id, rows)
    return Outcome({"chart_id": chart_id, "steps": {s: [t for sv, _, t in rows if sv == s] for s in SEVERITIES}}, res.query_id)


async def activate_chart(chart_id: int) -> Outcome:
    """409 REACTION_PLAN_REQUIRED unless the chart has a reaction plan with at least one step."""
    await _chart_or_404(chart_id)
    plan = await repo.fetch_reaction_plan(chart_id)
    if len(plan.frame) == 0:
        raise PreconditionFailed("REACTION_PLAN_REQUIRED", "A chart needs a reaction plan (PUT /charts/{id}/reaction-plan) before it is activated")
    res = await repo.set_chart_active(chart_id, True)
    return Outcome({"chart_id": chart_id, "is_active": True, "plan_steps": len(plan.frame)}, res.query_id)


# ------------------------------------------------------------------ rational subgrouping (item 2)

CHANGE_RECORD_TYPES = ("PROCESS_CHANGE", "CORRECTIVE_ACTION")      # a recorded corrective action is the evidence of a verified improvement (e.g. 15 points within 1 sigma after it)


def shift_of(ts: pd.Timestamp) -> str:
    """Shift label from the hour of day: APP_CONFIG.SHIFT_START_HOURS (default 6, 14, 22 = three eight-hour shifts)."""
    import json, os
    raw = os.environ.get("APP_CONFIG")
    starts = sorted((json.loads(raw) if raw else {}).get("SHIFT_START_HOURS", [6, 14, 22]))
    h = ts.hour + ts.minute / 60
    cur = starts[-1]
    for s in starts:
        if h >= s:
            cur = s
    return f"S{cur:02d}"


async def subgroup_audit(chart_id: int) -> Outcome:
    chart = (await _chart_or_404(chart_id)).row
    b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
    t0, t1 = (b_from.to_pydatetime(), b_to.to_pydatetime()) if b_from is not None and b_to is not None else (_WIDE_FROM, _WIDE_TO)
    m = await load_measurements(chart, t0, t1)
    f = m.frame
    groups: dict[str, dict] = {}
    for key, g in f.groupby("SUBGROUP_KEY", sort=False):
        groups[str(key)] = {"keys": {"machine": [None if pd.isna(v) else v for v in g["MACHINE_ID"]], "product": [None if pd.isna(v) else v for v in g["PRODUCT_ID"]],
                                     "shift": [shift_of(pd.Timestamp(t)) for t in g["MEASURED_AT"]], "operator": None},
                            "times": [pd.Timestamp(t).timestamp() for t in g["MEASURED_AT"]]}
    secs = none_if_na(chart.get("SUBGROUP_SECONDS"))
    span = 2.0 * float(secs) if secs else appconfig.get_subgroup_max_span_s()
    out = logic.rational_subgrouping(groups, span)
    out["subgroups_excluded_from_rbar"] = [x["subgroup_id"] for x in out["mixed"]]
    out["max_span_s"] = span
    return Outcome(out, m.measurements_query_id, m.counts)


# ------------------------------------------------------------------ Phase I trial limits and history (items 4, 14, 16)

def _limit_view(r: dict) -> dict:
    return {"limit_id": int(r["LIMIT_ID"]), "state": logic.limit_state(r), "cl": r["CL"], "ucl": r["UCL"], "lcl": r["LCL"], "sigma": r["SIGMA"], "sigma_method": r["SIGMA_METHOD"],
            "n_points": r["N_POINTS"], "limit_source": r["LIMIT_SOURCE"], "valid_from": none_if_na(r["VALID_FROM"]), "valid_to": none_if_na(r["VALID_TO"]),
            "locked_by": none_if_na(r.get("LOCKED_BY")), "locked_at": none_if_na(r.get("LOCKED_AT")), "baseline_from": none_if_na(r.get("BASELINE_FROM")),
            "baseline_to": none_if_na(r.get("BASELINE_TO"))}


async def limits_history(chart_id: int) -> Outcome:
    await _chart_or_404(chart_id)
    res = await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)
    return Outcome([_limit_view(r) for r in _records(res.frame)], res.query_id)


async def resolution_check(chart_id: int) -> Outcome:
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
    t0, t1 = (b_from.to_pydatetime(), b_to.to_pydatetime()) if b_from is not None and b_to is not None else (_WIDE_FROM, _WIDE_TO)
    m = await load_measurements(chart, t0, t1)
    pts = ctype.plot_points(m.frame)
    vals = m.frame["VALUE"].to_numpy(dtype="float64")
    if len(vals) and set(np.unique(vals)) <= {0.0, 1.0}:
        raise InvalidInput("The readings are 0/1: use an attribute chart")
    if pts.r is not None and len(pts.r) and np.isfinite(pts.r).any():
        ranges = pts.r[np.isfinite(pts.r)]
        sigma = float(np.nanmean(ranges) / np.mean([_d2(int(k)) for k in pts.n[np.isfinite(pts.r)]]))
        rucl = float(np.mean([constants.D4(int(k)) for k in pts.n[np.isfinite(pts.r)]]) * np.mean(ranges))
    else:
        ranges = np.abs(np.diff(pts.values))
        sigma = float(np.mean(ranges) / constants.d2(2)) if len(ranges) else 0.0
        rucl = 3.267 * float(np.mean(ranges)) if len(ranges) else None
    param = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    res = logic.measurement_resolution(ranges, vals, sigma, none_if_na(param.get("RESOLUTION")), rucl)
    res["resolution_declared"] = None if res["resolution_declared"] is None else float(res["resolution_declared"])
    if len(ranges) < 5:
        res["warnings"] = ["TOO_FEW_SUBGROUPS"]
    return Outcome(res, m.measurements_query_id, m.counts)


def _d2(n: int) -> float:
    from app.spc import constants
    return constants.d2(max(2, n))


# ------------------------------------------------------------------ manual (standards-given) limits and revisions (items 5, 23)

async def manual_limits(chart_id: int, user: str, mu0: float, sigma0: float, justification: str, k: float = 3.0) -> Outcome:
    """Standards-given limits: CL = mu0, +/- k sigma0 (/ sqrt(n) on a subgroup chart). 409 when the chart already has open limits; 400 LIMITS_EQUAL_SPEC when they coincide
    with the specification."""
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    if not (justification and len(justification.strip()) >= 10):
        raise InvalidInput("a justification (at least 10 characters) is required")
    if not sigma0 > 0:
        raise InvalidInput("sigma0 must be above 0")
    existing = await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)
    if existing.frame["VALID_TO"].isna().any():
        raise PreconditionFailed("LIMITS_ALREADY_FROZEN", "This chart already has an open-ended frozen limit row; revise it instead")
    n = none_if_na(chart.get("SUBGROUP_SIZE")) if ctype.subgroup_chart else None
    half = k * sigma0 / (float(np.sqrt(n)) if n else 1.0)
    lcl, ucl = mu0 - half, mu0 + half
    param = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    try:
        logic.check_manual_limits(lcl, ucl, none_if_na(param.get("LSL")), none_if_na(param.get("USL")))
    except ValueError as e:
        from app.errors import AppError
        if str(e) == "LIMITS_EQUAL_SPEC":
            class LimitsEqualSpec(InvalidInput):
                code = "LIMITS_EQUAL_SPEC"
            raise LimitsEqualSpec("The limits coincide with the specification limits: control limits describe the process, not the customer's requirement") from None
        raise InvalidInput(str(e)) from None
    b_to = ch._ts(chart.get("BASELINE_TO"))
    valid_from = b_to.to_pydatetime() if b_to is not None else _naive(_now())
    from app.spc import charts as chart_types
    lim = chart_types.LimitResult(mu0, ucl, lcl, sigma0, "standard_given", 0)
    bl = ch.Baseline(chart, ctype, lim, type("M", (), {"counts": None, "measurements_query_id": "q-manual"})(), None, b_to or pd.Timestamp(valid_from), b_to or pd.Timestamp(valid_from))
    out = await ch.store_limits(chart_id, bl, user, limit_source="standard_given", valid_from=valid_from)
    return Outcome({**out.data, "justification": justification.strip(), "mu0": mu0, "sigma0": sigma0}, out.query_id)


async def revise_limits(chart_id: int, user: str, role: str, change_event_id: int | None, justification: str | None, baseline_from, baseline_to,
                        override: bool = False) -> tuple[Outcome, int]:
    """A new limit version needs a process-change record, a justification, a baseline entirely after the change with 20 subgroups; critical charts wait for a
    different approver. Returns (outcome, http status 201 | 202)."""
    chart = (await _chart_or_404(chart_id)).row
    event = None
    if change_event_id is not None:
        ev = (await repo.fetch_event(change_event_id)).row
        if ev is None or str(ev.get("EVENT_TYPE", "")).upper() not in CHANGE_RECORD_TYPES:
            raise PreconditionFailed("CHANGE_RECORD_REQUIRED", f"event {change_event_id} is not a PROCESS_CHANGE or CORRECTIVE_ACTION record")
        event = {"started_at": none_if_na(ev["STARTED_AT"])}
    bf, bt = pd.Timestamp(baseline_from), pd.Timestamp(baseline_to)
    if bf.tzinfo is not None:
        bf, bt = bf.tz_convert("UTC").tz_localize(None), bt.tz_convert("UTC").tz_localize(None)
    open_rows = [r for r in await _frozen_rows(chart_id) if none_if_na(r["VALID_TO"]) is None]
    n_sub = None
    bl = None
    verdict = None
    # the cheap checks first (change record, justification, baseline after the change), then the data
    try:
        logic.recalculate_limits_only_after_a_real_change(event, justification, bf, bt, 10 ** 6, bool(chart.get("IS_CRITICAL")), user, None, override)
    except InsufficientData:
        pass
    bl = await ch.compute_baseline_limits(chart_id, None, (bf.to_pydatetime(), bt.to_pydatetime()))
    n_sub = int(bl.lim.n_points)
    verdict = logic.recalculate_limits_only_after_a_real_change(event, justification, bf, bt, n_sub, bool(chart.get("IS_CRITICAL")), user, None, override)
    valid_from = pd.Timestamp(event["started_at"]) if event else bf
    status = "pending_approval" if verdict["status"] == "pending_approval" else "approved"
    rev = await repo.insert_revision(chart_id=chart_id, requested_by=user, requested_at=_now(), status=status, change_event_id=change_event_id,
                                     justification=justification.strip(), baseline_from=bf.to_pydatetime(), baseline_to=bt.to_pydatetime())
    rid = int(rev.row["revision_id"])
    widened = False                      # a revision that only widens the limits after signals is highlighted for review
    if open_rows:
        old_w = float(open_rows[0]["UCL"]) - float(open_rows[0]["LCL"])
        sigs = _records((await repo.fetch_signals_of_charts([chart_id])).frame)
        widened = bool(sigs) and (bl.lim.ucl - bl.lim.lcl) > old_w + 1e-12
    data: dict[str, Any] = {"revision_id": rid, "status": status, "chart_id": chart_id, "exception": verdict["exception"], "n_points": n_sub,
                            "valid_from": valid_from.to_pydatetime(), "widened_after_signals": widened}
    if status == "pending_approval":
        return Outcome(data, rev.query_id), 202
    new = await _apply_revision(chart_id, bl, open_rows, user, valid_from.to_pydatetime())
    await repo.update_revision(rid, {"APPROVED_BY": user, "APPROVED_AT": _naive(_now()), "LIMIT_ID": new["limit_id"]})
    return Outcome({**data, "limit_id": new["limit_id"], "old_limit_id": new.get("old_limit_id"), "limit_status": logic.how_much_data_for_limits(n_sub, len(bl.m.frame))["limit_status"]},
                   rev.query_id), 201


async def _apply_revision(chart_id: int, bl: ch.Baseline, open_rows: list[dict], user: str, valid_from: datetime) -> dict:
    old_id = None
    for r in open_rows:
        await repo.close_limit(r["LIMIT_ID"], valid_from)      # the old row is closed with VALID_TO = the change time, never edited otherwise
        old_id = int(r["LIMIT_ID"])
    out = await ch.store_limits(chart_id, bl, user, valid_from=valid_from)
    return {"limit_id": int(out.data["LIMIT_ID"]), "old_limit_id": old_id}


async def approve_revision(chart_id: int, revision_id: int, user: str) -> Outcome:
    rev = (await repo.fetch_revision(revision_id)).row
    if rev is None or int(rev["CHART_ID"]) != chart_id:
        raise NotFound(f"No revision {revision_id} on chart {chart_id}")
    if rev["STATUS"] != "pending_approval":
        raise PreconditionFailed("REVISION_NOT_PENDING", f"Revision {revision_id} is {rev['STATUS']}")
    if rev["REQUESTED_BY"] == user:
        from app.errors import ApproverMustDiffer
        raise ApproverMustDiffer("The approver must be a different person than the requester")
    ev = (await repo.fetch_event(rev["CHANGE_EVENT_ID"])).row if rev.get("CHANGE_EVENT_ID") is not None else None
    valid_from = pd.Timestamp(ev["STARTED_AT"]) if ev else pd.Timestamp(rev["BASELINE_FROM"])
    bl = await ch.compute_baseline_limits(chart_id, None, (rev["BASELINE_FROM"], rev["BASELINE_TO"]))
    open_rows = [r for r in await _frozen_rows(chart_id) if none_if_na(r["VALID_TO"]) is None]
    new = await _apply_revision(chart_id, bl, open_rows, user, valid_from.to_pydatetime())
    await repo.update_revision(revision_id, {"STATUS": "approved", "APPROVED_BY": user, "APPROVED_AT": _naive(_now()), "LIMIT_ID": new["limit_id"]})
    return Outcome({"revision_id": revision_id, "status": "approved", **new}, "q-approve")


# ------------------------------------------------------------------ stream check, sample size, adjustment audit (items 11, 18, 21)

async def _baseline_frame(chart):
    b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
    t0, t1 = (b_from.to_pydatetime(), b_to.to_pydatetime()) if b_from is not None and b_to is not None else (_WIDE_FROM, _WIDE_TO)
    return await load_measurements(chart, t0, t1)


async def stream_check(chart_id: int) -> Outcome:
    from app.spc import rules as R
    chart = (await _chart_or_404(chart_id)).row
    m = await _baseline_frame(chart)
    f = m.frame
    keys, recs, checked = [], [], 0
    for name, col in (("machine", "MACHINE_ID"), ("product", "PRODUCT_ID")):
        if col not in f or f[col].isna().all():
            continue
        groups = {str(k): g["VALUE"].to_numpy(dtype="float64") for k, g in f.groupby(col) if len(g) >= 2}
        if len(groups) < 2:
            continue
        checked += 1
        r = logic.stratification_and_mixed_streams(groups)
        keys.append({"key": name, "n_levels": r["n_levels"], "f": r["f"], "p_value": r["p_value"], "between_share": r["between_share"], "verdict": r["verdict"]})
        if r["recommendation"]:
            recs.append(f"{name}: {r['recommendation']}")
    x = f["VALUE"].to_numpy(dtype="float64")
    strat = mix = 0
    if len(x) >= 15 and np.ptp(x) > 0:
        ctx = R.build_context(x, float(x.mean()), float(x.std(ddof=1)))
        strat, mix = len(R.RULES["R8_STRATIFICATION_15"](ctx, None)), len(R.RULES["R9_MIXTURE_8"](ctx, None))
    if checked == 0:
        verdict, rec = "cannot_check", "no stream key (machine, product) has two or more levels with data: the stream cannot be checked"
    elif any(k["verdict"] == "mixed" for k in keys):
        verdict, rec = "mixed", "; ".join(recs)
    else:
        verdict, rec = "single_stream", "; ".join(recs) or None
    return Outcome({"keys": [{k: v for k, v in e.items() if k != "verdict"} for e in keys], "rule_signals": {"stratification": strat, "mixture": mix}, "verdict": verdict,
                    "recommendation": rec}, m.measurements_query_id, m.counts)


async def sample_size_check(chart_id: int) -> Outcome:
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    if not (ctype.p_chart or ctype.np_chart or ctype.c_chart or ctype.u_chart):
        raise InvalidInput("the sample-size check applies to p, np, c and u charts")
    b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
    t0, t1 = (b_from.to_pydatetime(), b_to.to_pydatetime()) if b_from is not None and b_to is not None else (_WIDE_FROM, _WIDE_TO)
    kind = "p" if (ctype.p_chart or ctype.np_chart) else "c"
    f, qid = await ch._inspections(chart, t0, t1, kind)
    if len(f) == 0:
        raise InsufficientData(0, 1)
    n = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    if kind == "p":
        rate = float(f["DEFECTIVES"].sum() / n.sum())
        model = "binomial"
    else:
        rate = float(f["DEFECTS"].sum() / n.sum())
        model = "poisson"
    r = logic.attribute_chart_sample_size(model, rate, n)
    laney, verdict = False, None
    if kind == "p" and 0 < rate < 1 and len(n) >= 2:                  # a separate check from the sizing: more variation between samples than the binomial allows -> Laney P'
        from app.spc.charts_attribute import dispersion_test
        disp = dispersion_test(f["DEFECTIVES"].to_numpy(dtype=float), n, rate)
        verdict = None if disp is None else disp.verdict
        laney = verdict == "overdispersed"
    return Outcome({"laney_suggested": laney, "dispersion_verdict": verdict, **{k: r[k] for k in ("model", "rate", "n_min", "expected_count_min", "share_zero_samples", "status", "recommended_n_for_lcl", "recommended_chart")}
                   | {"n_for_half_chance": r.get("n_for_half_chance"), "n_for_expected_5": r.get("n_for_expected_5")}}, qid)


async def adjustment_audit(chart_id: int, t_from: datetime, t_to: datetime, lookback_points: int | None = None) -> Outcome:
    lookback_points = lookback_points or appconfig.get_adjustment_lookback_points()
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    param = (await repo.fetch_parameter(chart["PARAM_ID"])).row
    ev = _records((await repo.fetch_events(param["MACHINE_ID"], t_from, t_to)).frame)
    adj = [e for e in ev if str(e["EVENT_TYPE"]).upper() == "ADJUSTMENT" and t_from <= _naive(e["STARTED_AT"]) < t_to]
    m = await load_measurements(chart, t_from, t_to)
    pts = ctype.plot_points(m.frame)
    try:
        await ch.get_signals(chart_id, t_from, t_to, None)
    except (InvalidInput, PreconditionFailed):
        pass
    rows = _records((await repo.fetch_signals_of_charts([chart_id])).frame)
    t_by_id = {int(i): pd.Timestamp(t) for i, t in zip(pts.point_ids, pts.times)}
    sig_t = [t_by_id[int(r["POINT_ID"])] for r in rows if int(r["POINT_ID"]) in t_by_id]
    res = logic.over_adjustment([_naive(e["STARTED_AT"]) for e in adj], sig_t, list(pts.times), pts.values, lookback_points)
    res["warnings"] = [] if ev else ["ADJUSTMENTS_NOT_RECORDED"]
    res["reason_code"] = None
    if not ev:                                        # no event was logged at all: 'no tampering' cannot be claimed, the audit says the adjustments are not recorded
        res["verdict"] = None
        res["reason_code"] = "ADJUSTMENTS_NOT_RECORDED"
    res["advisory"] = "the verdict is advisory: nothing is changed or written because of it"
    res["engineered_adjustments_excluded"] = len([e for e in ev if str(e["EVENT_TYPE"]).upper() == "ENGINEERED_ADJUSTMENT"])
    return Outcome(res, m.measurements_query_id, m.counts)


# ------------------------------------------------------------------ measurement system first (item 17)

async def msa_status(param_id: int, basis: str = "tv") -> Outcome:
    from app.services import msa as msa_svc
    if (await repo.fetch_parameter(param_id)).row is None:
        from app.errors import ParameterNotFound
        raise ParameterNotFound(param_id)
    if basis not in ("tv", "tolerance"):
        raise InvalidInput("basis must be 'tv' or 'tolerance'")
    prow = (await repo.fetch_parameter(param_id)).row
    studies = _records((await repo.fetch_msa_studies_of_param(param_id)).frame)
    attr_studies = [int(s["STUDY_ID"]) for s in studies if any(w in str(s.get("STUDY_TYPE", "")).upper() for w in ("ATTRIBUTE", "AGREEMENT"))]
    if attr_studies or bool(none_if_na(prow.get("IS_ATTRIBUTE"))):
        # attribute characteristics have no %GRR: the status comes from an attribute-agreement study (no acceptance thresholds were supplied, so none is judged here)
        return Outcome({"status": "unknown", "basis": basis, "pct_grr_tv": None, "pct_grr_tol": None, "ndc": None, "study_id": attr_studies[0] if attr_studies else None, "study_date": None,
                        "expired": False, "studies": [], "study_kind": "attribute_agreement", "attribute_study_ids": attr_studies, "part_range": None, "process_range": None,
                        "warnings": ["USE_ATTRIBUTE_AGREEMENT_STUDY"] if not attr_studies else ["ATTRIBUTE_AGREEMENT_RESULT_IN_STUDY_ROUTE"]}, "q-msa-status")
    today = _now().replace(tzinfo=None)
    months = int(appconfig.get_number("MSA_VALIDITY_MONTHS", 12))
    process_range = await _process_range(param_id, prow, today)
    listed = []
    for s in studies:
        if "GRR" not in str(s.get("STUDY_TYPE", "")).upper():
            continue
        try:
            g = (await msa_svc.grr(int(s["STUDY_ID"]), "anova", 0.25, None)).data
        except Exception:           # noqa: BLE001  an unbalanced or empty study cannot be judged
            continue
        d = none_if_na(s.get("STUDY_DATE"))
        r = logic.measurement_system_first(g.get("pct_grr_tv"), g.get("pct_grr_tol"), g.get("ndc"), None if d is None else pd.Timestamp(d), pd.Timestamp(today), months, basis)
        part_range = await _study_part_range(int(s["STUDY_ID"]))
        warns = ["PARTS_DO_NOT_SPAN_PROCESS_RANGE"] if part_range is not None and process_range is not None and part_range < process_range else []
        listed.append({**r, "study_id": int(s["STUDY_ID"]), "study_date": None if d is None else pd.Timestamp(d).date().isoformat(), "part_range": part_range,
                       "process_range": process_range, "warnings": warns})
    if not listed:
        return Outcome({**logic.measurement_system_first(None, None, None, basis=basis), "study_id": None, "study_date": None, "studies": [], "study_kind": "gauge_rr", "part_range": None,
                        "process_range": process_range, "warnings": []}, "q-msa-status")
    order = {"unacceptable": 0, "expired": 1, "conditional": 2, "unknown": 3, "acceptable": 4}
    worst = min(listed, key=lambda r: order[r["status"]])
    return Outcome({**worst, "studies": listed, "study_kind": "gauge_rr"}, "q-msa-status")


async def _study_part_range(study_id: int) -> float | None:
    """Range (max - min) of the part means of a study: the spread of the parts the study actually used."""
    rd = (await repo.fetch_msa_study(study_id)).readings
    if rd is None or len(rd) == 0:
        return None
    v = pd.to_numeric(rd["VALUE"], errors="coerce")
    means = v.groupby(rd["PART_NO"]).mean().dropna()
    return float(means.max() - means.min()) if len(means) >= 2 else None


async def _process_range(param_id: int, prow, today) -> float | None:
    """Observed range of the parameter's readings over the last MSA_PROCESS_WINDOW_DAYS days (default 90, chosen); with fewer than 2 readings the specification width USL - LSL."""
    days = int(appconfig.get_number("MSA_PROCESS_WINDOW_DAYS", 90))
    try:
        fr = (await repo.fetch_measurements(param_id, today - timedelta(days=days), today + timedelta(days=1), limit=10000)).frame
        v = pd.to_numeric(fr["VALUE"], errors="coerce").dropna() if len(fr) else pd.Series(dtype="float64")
    except Exception:       # noqa: BLE001  no readings view access: fall back to the specification
        v = pd.Series(dtype="float64")
    if len(v) >= 2 and float(v.max() - v.min()) > 0:
        return float(v.max() - v.min())
    lsl, usl = none_if_na(prow.get("LSL")), none_if_na(prow.get("USL"))
    return float(usl) - float(lsl) if lsl is not None and usl is not None and usl > lsl else None


# ------------------------------------------------------------------ sampling frequency (item 13)

async def sampling_frequency(chart_id: int | None, design: dict | None, shift_sigma: float | None, interval_s: int | None, rate_per_h: float | None) -> Outcome:
    from app.spc import run_length as rl
    from app.services.run_length import _observed_interval
    from app.services.rules import effective_codes
    warnings: list[str] = []
    n, keys, source, lsl, usl, mu, sigma = 1, ["WE1"], "given", None, None, None, None
    if chart_id is not None:
        chart = (await _chart_or_404(chart_id)).row
        ctype = _chart_type(chart["CHART_TYPE"])
        sn = none_if_na(chart.get("SUBGROUP_SIZE"))
        n = int(sn) if sn and ctype.subgroup_chart else 1
        plan = effective_codes(chart["RULE_SET"], None, chart["CHART_TYPE"]) if chart["RULE_SET"] != "CUSTOM" else []
        keys = list(dict.fromkeys(rl.ENGINE_TO_ARL[c] for c, _ in plan if c in rl.ENGINE_TO_ARL)) or ["WE1"]
        if interval_s is not None and interval_s <= 0:
            from app.errors import InvalidInterval
            raise InvalidInterval("the sampling interval must be above 0")
        if interval_s is None:
            gap, varies, ex = await _observed_interval(chart)
            if gap is None:
                from app.errors import InvalidInterval
                raise InvalidInterval("the sampling interval is missing: give interval_s, the chart has no baseline to observe it from")
            interval_s, source = int(round(gap)), "observed"
            if varies:                                       # irregular or missed sampling: the 90th-percentile gap is the realistic wait, and it is flagged
                interval_s, source = int(round(ex.get("p90") or gap)), "observed_p90"
                warnings.append("IRREGULAR_SAMPLING")
            if ex.get("autocorrelated"):
                warnings.append("AUTOCORRELATED_SAMPLING_TOO_FREQUENT")
        lim = (await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)).frame
        if len(lim):
            sigma, mu = float(lim["SIGMA"].iloc[-1]), float(lim["CL"].iloc[-1])
        param = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
        lsl, usl = none_if_na(param.get("LSL")), none_if_na(param.get("USL"))
    elif design:
        n = int(design.get("n", 1))
        keys = design.get("rules") or ["WE1"]
    else:
        raise InvalidInput("give chart_id or design")
    if not interval_s or interval_s <= 0:
        from app.errors import InvalidInterval
        raise InvalidInterval("the sampling interval is missing, zero or negative")
    shifts = [float(shift_sigma)] if shift_sigma is not None else [1.0, 1.5, 2.0]
    arl0 = await executor.run_light(rl.combined_false_alarm_rate_of_several_rules, keys, 0.0)
    rows = []
    for d in shifts:
        a1 = (await executor.run_light(rl.combined_false_alarm_rate_of_several_rules, keys, d * float(np.sqrt(n))))["arl"]
        p = None if None in (lsl, usl) and (lsl is None and usl is None) or sigma is None else logic.fraction_nonconforming_after_shift(lsl, usl, mu, sigma, d)
        rows.append(logic.sampling_frequency(arl0["arl"], a1, float(interval_s), rate_per_h, p, [interval_s / 2, interval_s, interval_s * 2]) | {"shift_sigma": d})
    main = rows[0]
    if rate_per_h is None:
        main = {**main, "units_before_detection": None, "expected_nonconforming_units": None}
    out = {"interval_s": float(interval_s), "interval_source": source, "arl0": main["arl0"], "arl1": main["arl1"], "hours_between_false_alarms": main["hours_between_false_alarms"],
           "hours_to_detect": main["hours_to_detect"], "hours_to_detect_without_correction": main["hours_to_detect_without_correction"],
           "units_before_detection": main["units_before_detection"], "expected_nonconforming_units": main["expected_nonconforming_units"], "false_alarms_per_day": main["false_alarms_per_day"],
           "table": main["table"], "by_shift": [{"shift_sigma": r["shift_sigma"], "arl1": r["arl1"], "hours_to_detect": r["hours_to_detect"]} for r in rows], "warnings": warnings,
           "nonconforming_reason": None if (lsl is not None or usl is not None) and sigma is not None else ("SPEC_LIMITS_MISSING" if (lsl is None and usl is None) else "SIGMA_MISSING")}
    return Outcome(out, "calc")


# ------------------------------------------------------------------ freeze guards (items 3, 4, 8, 14)

def spread_signals_in(pts, ctype) -> int:
    """Beyond-limit points of the spread panel (R, S, or the moving range of an individuals chart) of a set of plotted points, against their own limits."""
    from app.spc import constants
    if pts is None:
        return 0
    if ctype.spread_gate in ("range", "s") and pts.n is not None:
        kind = ctype.spread_gate
        spread = pts.r if kind == "range" else pts.s
        ok = np.isfinite(spread) & (pts.n >= 2)
        if ok.sum() == 0:
            return 0
        n = pts.n[ok].astype(int)
        if kind == "range":
            sw = float(np.mean([r / constants.d2(k) for r, k in zip(spread[ok], n)]))
            hi = np.array([constants.D4(k) * constants.d2(k) * sw for k in n])
        else:
            sw = float(np.mean([s / constants.c4(k) for s, k in zip(spread[ok], n)]))
            hi = np.array([constants.B4(k) * constants.c4(k) * sw for k in n])
        return int((spread[ok] > hi).sum())
    if ctype.code in ("I_MR", "I_OVERALL") and len(pts.values) >= 3:
        mr = np.abs(np.diff(pts.values))
        return int((mr > 3.267 * mr.mean()).sum()) if mr.mean() > 0 else 0
    return 0


ASSUMES_INDEPENDENCE_EXCLUDED = ("residual", "trend", "ewma_pred", "cusum", "ewma")


def make_freeze_guard(force: bool, force_unstable: bool, ack_autocorrelation: bool, reason: str | None, overrides: list):
    """The pre-freeze checks of the logic sheet. Overrides (force / force_unstable_baseline / acknowledge_autocorrelation) need a reason and are returned in
    `overrides` for the audit entry. Switched off wholesale by APP_CONFIG.FREEZE_GUARDS = false; the spread gate alone by SPREAD_GATE = false (audited downgrade)."""
    ok_reason = bool(reason and len(reason.strip()) >= 10)

    def need_reason(name):
        if not ok_reason:
            from app.errors import ReasonRequired
            raise ReasonRequired(f"{name} needs a reason of at least 10 characters")
        overrides.append({"override": name, "reason": reason.strip()})

    async def guard(bl: ch.Baseline) -> None:
        if not appconfig.get_flag("FREEZE_GUARDS", True):
            return
        pts, lim = bl.pts, bl.lim
        n_sub = int(lim.n_points)
        n_read = int(len(bl.m.frame)) if hasattr(bl.m, "frame") else n_sub
        data = logic.how_much_data_for_limits(n_sub, n_read)
        if data["limit_status"] == "trial":
            if not force:
                raise PreconditionFailed("INSUFFICIENT_BASELINE", f"The baseline has {n_sub} points; {data['n_required']} are needed before limits are frozen",
                                         n_found=n_sub, n_required=data["n_required"])
            need_reason("force")
        if pts is not None and len(pts.values):
            bad = [int(pts.point_ids[i]) for i, v in enumerate(pts.values) if v > lim.ucl or v < lim.lcl]
            if bad:
                if not force_unstable:
                    raise PreconditionFailed("UNEXPLAINED_OUT_OF_LIMIT_POINTS", f"{len(bad)} baseline point(s) are beyond the trial limits without a recorded exclusion: exclude them "
                                             "with a cause, or freeze with force_unstable_baseline and a reason", point_ids=[str(b) for b in bad])
                need_reason("force_unstable_baseline")
            n_spread = spread_signals_in(pts, bl.ctype)
            if n_spread:
                if appconfig.get_flag("SPREAD_GATE", True):
                    raise PreconditionFailed("SPREAD_NOT_IN_CONTROL", f"The spread chart has {n_spread} unresolved point(s) beyond its limits in the baseline: limits from this baseline "
                                             "cannot be frozen until the cause is recorded and the subgroup excluded", n_signals=n_spread)
                overrides.append({"override": "SPREAD_GATE_DOWNGRADED_TO_WARNING", "n_signals": n_spread})
            if not any(getattr(bl.ctype, a, False) for a in ASSUMES_INDEPENDENCE_EXCLUDED):
                ind = logic.independence_assumption(pts.values)
                if ind["classification"] == "strong":
                    if not ack_autocorrelation:
                        raise PreconditionFailed("AUTOCORRELATED_BASELINE", f"The baseline is strongly autocorrelated (r1 = {ind['r1']:.2f}): standard limits are not recommended. "
                                                 f"{ind['recommendation']}", r1=ind["r1"], n=ind["n"], recommendation=ind["recommendation"])
                    need_reason("acknowledge_autocorrelation")
    return guard


# ------------------------------------------------------------------ series enrichment (items 5, 8, 10)

ZONE_CHARTS = frozenset({"XBAR_R", "XBAR_S", "XBAR_S_VARIABLE", "I_MR", "I_OVERALL", "XBAR_Z", "Z_P", "Z_U", "LEVEY_JENNINGS", "MEDIAN_XR", "THREE_WAY", "XBAR_BETWEEN"})


async def enrich_series(chart_id: int, d: dict) -> dict:
    """Adds to a built series: spec_lines / allows_spec_lines (individual-value charts only), zones on the limits and zone / side on each point (zone charts),
    and the autocorrelation classification of the baseline. Pure additions; nothing existing is changed."""
    chart = (await _chart_or_404(chart_id)).row
    code = d["chart_type"]
    param = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    sl = logic.control_limits_are_not_specification_limits(code, none_if_na(param.get("LSL")), none_if_na(param.get("USL")), none_if_na(param.get("TARGET")))
    d["allows_spec_lines"], d["spec_lines"] = sl["allows_spec_lines"], sl["spec_lines"]
    if code in ZONE_CHARTS:
        for p in d["points"]:
            if p.get("zone") is None and None not in (p.get("cl"), p.get("ucl"), p.get("lcl")) and not p.get("is_excluded"):
                z = logic.zones(p["cl"], p["ucl"], p["lcl"], [p["value"]], lcl_is_clamped=p["lcl"] <= 0 < p["cl"] and p["lcl"] == 0)
                if z["points"]:
                    p["zone"], p["side"] = z["points"][0]["zone"], z["points"][0]["side"]
        for l in d["limits"]:
            if None not in (l.cl, l.ucl, l.lcl):
                l.zones = logic.zones(l.cl, l.ucl, l.lcl, lcl_is_clamped=bool(l.lcl_is_clamped))["zones"]
    try:
        d["gates"] = {"msa_status": (await msa_status(chart["PARAM_ID"])).data["status"]}
    except Exception:           # noqa: BLE001  the badge is advice; it must not break the series
        d["gates"] = None
    ac = d.get("autocorrelation")
    if ac is not None:
        base = None
        b_from, b_to = ch._ts(chart.get("BASELINE_FROM")), ch._ts(chart.get("BASELINE_TO"))
        if b_from is not None and b_to is not None:
            ctype = _chart_type(code)
            base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame).values
        if base is not None:
            ind = logic.independence_assumption(base)
            ac.update({"n": ind["n"], "classification": ind["classification"], "recommendation": ind["recommendation"], "warnings": ind["warnings"]})
    return d


# ------------------------------------------------------------------ stability before capability (item 6)

def _resolved(row: dict) -> bool:
    """A signal no longer counts against stability once closed or acknowledged with a recorded cause (its point excluded or the cause removed)."""
    return signal_status(row) in ("closed", "closed_no_cause") or (signal_status(row) != "open" and bool(none_if_na(row.get("CAUSE_CODE"))))


async def _signals_as_reevaluated(chart_id: int, t_from: datetime, t_to: datetime) -> list[dict]:
    """The chart's signals as they would stand after re-evaluating the window, without storing anything: the stored signals outside the window,
    plus the new evaluation of the window with the life-cycle fields it would keep. When the window cannot be evaluated (InvalidInput /
    PreconditionFailed), the stored signals as they are."""
    try:
        chart, records, _ = await ch.evaluate_signals(chart_id, t_from, t_to, None)
    except (InvalidInput, PreconditionFailed):
        return _records((await repo.fetch_signals_of_charts([chart_id])).frame)
    stored = _records((await repo.fetch_signals_of_charts([chart_id])).frame)
    in_window = {int(i) for i in (await repo.fetch_signals(chart_id, chart["PARAM_ID"], t_from, t_to)).frame["SIGNAL_ID"]}
    outside = [r for r in stored if int(r["SIGNAL_ID"]) not in in_window]
    return outside + repo.signals_after_window_replace([r for r in stored if int(r["SIGNAL_ID"]) in in_window], records)


async def stability_gate(param_id: int, t_from: datetime, t_to: datetime) -> dict:
    """READ ONLY: stores nothing (the Statistics page calls this through two GET routes).
    Stability of the parameter for a capability window: a chart of the parameter has frozen (not trial) limits covering the window, none of its
    enabled rules left an unresolved signal in the window and its spread panel is in control. No chart or only trial limits -> 'unknown'."""
    charts = _records((await repo.fetch_charts_of_param(param_id)).frame)
    covering, n_sig, ids, spread_ok = [], 0, [], True
    for chart in charts:
        cid = int(chart["CHART_ID"])
        rows = [r for r in await _frozen_rows(cid) if _naive(r["VALID_FROM"]) < t_to and (none_if_na(r["VALID_TO"]) is None or _naive(r["VALID_TO"]) > t_from)]
        if not rows:
            continue
        covering.append(cid)
        ctype = _chart_type(chart["CHART_TYPE"])
        pts = None
        try:
            m = await load_measurements(chart, t_from, t_to)
            pts = ctype.plot_points(m.frame)
            if spread_signals_in(pts, ctype) and ctype.spread_gate:
                spread_ok = False
        except Exception:               # noqa: BLE001
            pass
        window_ids = {str(int(i)) for i in pts.point_ids} if pts is not None else None
        for r in await _signals_as_reevaluated(cid, t_from, t_to):
            if (window_ids is None or str(int(r["POINT_ID"])) in window_ids) and not _resolved(r):
                n_sig += 1
                if r["SIGNAL_ID"] is not None:                    # a signal that was never stored has no id
                    ids.append(int(r["SIGNAL_ID"]))
    any_frozen = False
    for chart in charts:
        frozen = await _frozen_rows(int(chart["CHART_ID"]))
        if not frozen:
            continue
        any_frozen = True
        first = min(_naive(r["VALID_FROM"]) for r in frozen)
        last_to = None if any(none_if_na(r["VALID_TO"]) is None for r in frozen) else max(_naive(r["VALID_TO"]) for r in frozen)
        if first <= t_from and (last_to is None or last_to >= t_to):
            break
    else:
        if any_frozen:
            raise PreconditionFailed("WINDOW_NOT_COVERED", "The capability window is not inside the validity of the chart's frozen limits: choose a window the limits cover, or freeze limits for it",
                                     window_from=str(t_from), window_to=str(t_to))
    out = logic.in_control_is_not_the_same_as_capable(bool(covering) or None, n_sig, spread_ok)
    return {**out, "signal_ids": ids, "chart_ids": covering}
