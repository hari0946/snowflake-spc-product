import math
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from app import appconfig, executor
from app.db import repo
from app.errors import InsufficientData, InvalidInput, ParameterNotFound
from app.spc.prepare import PrepareCounts
from app.services.basic_stats import _no_subgroups
from app.services.charts import Outcome
from app.services.measurements import load_measurements
from app.spc import subgroups as sg
from app.spc import supporting as sp


async def _run(fn, *a, **k):
    try:
        return await executor.run_light(fn, *a, **k)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def _n(dt):
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


async def variables_decide(req) -> Outcome:
    q = "calc"
    if (req.values is None) == (req.param_id is None):
        raise InvalidInput("give either values or param_id with window")
    values = req.values
    n_bad = 0
    if values is not None:                           # NaN / Inf readings are dropped and counted before the decision
        fin = [v for v in values if math.isfinite(v)]
        n_bad, values = len(values) - len(fin), fin
    if values is None:
        if req.window is None:
            raise InvalidInput("window is required with param_id")
        if (await repo.fetch_parameter(req.param_id)).row is None:
            raise ParameterNotFound(req.param_id)
        m = await load_measurements(_no_subgroups(req.param_id), _n(req.window.from_), _n(req.window.to))
        values, q = m.frame["VALUE"].tolist(), m.query_ids[-1]
    k, n_plan = req.k, req.n
    if req.aql is not None or req.code_letter is not None:
        if req.aql is None or req.code_letter is None:
            raise InvalidInput("give both aql and code_letter to select a stored plan")
        plan = await _run(sp.plan_from_table, req.aql, req.code_letter)
        k, n_plan = float(plan["k"]), int(plan["n"])
    if k is None:
        raise InvalidInput("give k, or aql and code_letter for a stored plan")
    r = await _run(sp.variables_sampling_plan, values, k, req.lsl, req.usl, n_plan, req.side)
    r["plan_table_version"] = sp.VARIABLES_PLAN_TABLE_VERSION if req.aql is not None else None
    x = np.asarray(values, dtype="float64")
    r["normality_p"] = float(stats.shapiro(x).pvalue) if 3 <= len(x) <= 5000 and np.ptp(x) > 0 else None
    if r["normality_p"] is not None and r["normality_p"] < 0.05:
        r["warnings"].append("NON_NORMAL_SAMPLE_USE_AN_ATTRIBUTE_PLAN")
    cnt = PrepareCounts(len(values) + n_bad, 0, n_bad, len(values), 0, 0) if n_bad else None
    return Outcome(r, q, cnt)


async def sprt_evaluate(req) -> Outcome:
    d = await _run(sp.sequential_sampling_sprt, req.design.p0, req.design.p1, req.design.alpha, req.design.beta, req.design.truncation,
                   appconfig.get_sprt_truncation_multiple())
    if (req.results is None) == (req.param_id is None):
        raise InvalidInput("give either results or param_id with window")
    if req.results is not None:
        return Outcome({**await _run(sp.sprt_evaluate, d, req.results), "source": "request", "ordered_by": None}, "calc")
    if req.window is None:
        raise InvalidInput("window is required with param_id")
    if (await repo.fetch_parameter(req.param_id)).row is None:
        raise ParameterNotFound(req.param_id)
    res = await repo.fetch_inspections(req.param_id, _n(req.window.from_), _n(req.window.to))
    f = res.frame.sort_values(["INSPECTED_AT", "INSPECTION_ID"], kind="stable")          # true inspection order, ties by INSPECTION_ID
    if (f["SAMPLE_SIZE"] != 1).any() or not f["DEFECTIVES"].isin([0, 1]).all():
        raise InvalidInput("the sequential plan needs one item per inspection with a 0 / 1 result (SAMPLE_SIZE = 1, DEFECTIVES 0 or 1)")
    return Outcome({**await _run(sp.sprt_evaluate, d, [int(v) for v in f["DEFECTIVES"]]), "source": "inspections", "ordered_by": "INSPECTED_AT, INSPECTION_ID"}, res.query_id)


async def weibull_fit(req) -> Outcome:
    if (req.failures is None) == (req.observations is None):
        raise InvalidInput("give either failures (with suspensions) or observations with a status for every time")
    if req.observations is not None:
        failures = [o.time for o in req.observations if o.status == "failed"]
        suspensions = [o.time for o in req.observations if o.status == "suspended"]
    else:
        failures, suspensions = req.failures, req.suspensions
    # the search can take a while: the process pool when it runs, the thread pool otherwise
    try:
        r = await executor.run_auto(sp.weibull_reliability, failures, suspensions, heavy=True)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Outcome(r, "calc")


async def reliability(machine_id, t_from, t_to) -> Outcome:
    cfg = appconfig.get_reliability_config()
    norm = sg.normalise_event_type
    fail_t, plan_t = {norm(t) for t in cfg["failure"]}, {norm(t) for t in cfg["planned"]}
    res = await repo.fetch_events(machine_id, t_from, t_to)
    ev = res.frame
    lo, hi = pd.Timestamp(t_from), pd.Timestamp(t_to)
    fails, planned, open_event = [], [], False
    n_events, n_intervals = 0, 0
    for et, s, e in zip(ev["EVENT_TYPE"], pd.to_datetime(ev["STARTED_AT"]), pd.to_datetime(ev["ENDED_AT"])):
        if pd.isna(s):
            continue
        if et is None or pd.isna(et) or not str(et).strip():
            raise InvalidInput("an event has no type: planned and unplanned stops cannot be told apart")
        if pd.notna(e) and e < s:
            raise InvalidInput("an event ends before it starts (negative duration)")
        end = e if pd.notna(e) else hi
        if pd.isna(e) and norm(et) in fail_t | plan_t:
            open_event = True
        iv = (max(s, lo), min(end, hi))
        if iv[1] <= iv[0]:
            continue
        if norm(et) in plan_t:
            planned.append((iv[0].timestamp(), iv[1].timestamp()))
            n_events += 1
        elif norm(et) in fail_t:
            fails.append((iv[0].timestamp(), iv[1].timestamp()))
            n_events += 1
    planned_m = sp.merge_intervals(planned)
    fails_m = sp.merge_intervals(fails)
    n_merged = (len(planned) - len(planned_m)) + (len(fails) - len(fails_m))
    # downtime inside a planned stop is planned, not a failure
    def minus_planned(iv):
        parts = [iv]
        for a, b in planned_m:
            nxt = []
            for x, y in parts:
                if b <= x or a >= y:
                    nxt.append((x, y))
                else:
                    if x < a:
                        nxt.append((x, a))
                    if b < y:
                        nxt.append((b, y))
            parts = nxt
        return parts
    unplanned = [p for iv in fails_m for p in minus_planned(iv)]
    micro_s = cfg["micro"] * 60
    real = [iv for iv in fails_m if (iv[1] - iv[0]) >= micro_s and sum(b - a for a, b in minus_planned(iv)) > 0]
    micro = [iv for iv in fails_m if (iv[1] - iv[0]) < micro_s]
    H = 3600.0
    scheduled = (hi - lo).total_seconds() / H
    planned_h = sum(b - a for a, b in planned_m) / H
    unplanned_h = sum(b - a for a, b in unplanned) / H
    operating = max(0.0, scheduled - planned_h - unplanned_h)
    repair = sum(b - a for iv in real for a, b in minus_planned(iv)) / H
    r = await _run(sp.mtbf_and_availability, operating, len(real), repair)
    return Outcome({"scheduled_h": scheduled, "planned_down_h": planned_h, "unplanned_down_h": unplanned_h, "operating_h": operating, "micro_stops": len(micro),
                    "open_event": open_event, "n_events": n_events, "n_merged": n_merged, **r}, res.query_id)


def oee(req) -> Outcome:
    try:
        return Outcome(sp.oee([r.model_dump() for r in req.rows]), "calc")
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def copq(req) -> Outcome:
    try:
        r = sp.cost_of_poor_quality([e.model_dump() for e in req.entries], req.sales, appconfig.get_copq_includes_appraisal(),
                                    appconfig.get_number("COPQ_MAX_AMOUNT", sp.COPQ_DEFAULT_MAX_AMOUNT))
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    r["message"] = "No cost entries in this period" if r["empty"] else None
    return Outcome(r, "calc")


def _drop_non_finite(rows):
    """Non-finite responses are dropped and counted before the calculation; returns the cleaned rows and how many were dropped."""
    out, n_bad, total = [], 0, 0
    for r in rows:
        keep = [v for v in r if math.isfinite(v)]
        n_bad += len(r) - len(keep)
        total += len(r)
        out.append(keep)
    return out, n_bad, total


def doe_effects(req) -> Outcome:
    resp, n_bad, total = _drop_non_finite(req.responses)
    cnt = PrepareCounts(total, 0, n_bad, total - n_bad, 0, 0) if n_bad else None
    try:
        return Outcome(sp.factorial_effects(req.levels, resp, req.names, req.centre, req.alpha), "calc", cnt)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def doe_rsm(req) -> Outcome:
    try:
        r = sp.response_surface_model(req.x, req.y, req.centre, req.half_range)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Outcome(r, "calc")


def doe_sn(req) -> Outcome:
    if len(req.levels) != len(req.responses):
        raise InvalidInput("levels and responses need one row per run")
    runs = []
    resp, n_bad, total = _drop_non_finite(req.responses)
    cnt = PrepareCounts(total, 0, n_bad, total - n_bad, 0, 0) if n_bad else None
    try:
        for i, ys in enumerate(resp):
            if not ys:
                raise InsufficientData(0, 1, f"run {i + 1} has no finite response")
            r = sp.taguchi_signal_to_noise_ratio(ys, req.type, req.target)
            r["reason_code"] = r.get("reason")
            runs.append({"run_no": i + 1, **r})
        eff = sp.signal_to_noise_effects(req.levels, [r["sn_db"] for r in runs], req.names)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Outcome({"runs": runs, **eff}, "calc", cnt)
