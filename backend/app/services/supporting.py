from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from app import appconfig, executor
from app.db import repo
from app.errors import InsufficientData, InvalidInput, ParameterNotFound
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
    if values is None:
        if req.window is None:
            raise InvalidInput("window is required with param_id")
        if (await repo.fetch_parameter(req.param_id)).row is None:
            raise ParameterNotFound(req.param_id)
        m = await load_measurements(_no_subgroups(req.param_id), _n(req.window.from_), _n(req.window.to))
        values, q = m.frame["VALUE"].tolist(), m.query_ids[-1]
    r = await _run(sp.variables_sampling_plan, values, req.k, req.lsl, req.usl, req.n)
    x = np.asarray(values, dtype="float64")
    r["normality_p"] = float(stats.shapiro(x).pvalue) if 3 <= len(x) <= 5000 and np.ptp(x) > 0 else None
    if r["normality_p"] is not None and r["normality_p"] < 0.05:
        r["warnings"].append("NON_NORMAL_SAMPLE_USE_AN_ATTRIBUTE_PLAN")
    return Outcome(r, q)


async def reliability(machine_id, t_from, t_to) -> Outcome:
    cfg = appconfig.get_reliability_config()
    norm = sg.normalise_event_type
    fail_t, plan_t = {norm(t) for t in cfg["failure"]}, {norm(t) for t in cfg["planned"]}
    res = await repo.fetch_events(machine_id, t_from, t_to)
    ev = res.frame
    lo, hi = pd.Timestamp(t_from), pd.Timestamp(t_to)
    fails, planned, open_event = [], [], False
    for et, s, e in zip(ev["EVENT_TYPE"], pd.to_datetime(ev["STARTED_AT"]), pd.to_datetime(ev["ENDED_AT"])):
        if pd.isna(s):
            continue
        end = e if pd.notna(e) else hi
        if pd.isna(e) and norm(et) in fail_t | plan_t:
            open_event = True
        iv = (max(s, lo), min(end, hi))
        if iv[1] <= iv[0]:
            continue
        if norm(et) in plan_t:
            planned.append((iv[0].timestamp(), iv[1].timestamp()))
        elif norm(et) in fail_t:
            fails.append((iv[0].timestamp(), iv[1].timestamp()))
    planned_m = sp.merge_intervals(planned)
    fails_m = sp.merge_intervals(fails)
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
                    "open_event": open_event, **r}, res.query_id)


def oee(req) -> Outcome:
    try:
        return Outcome(sp.oee([r.model_dump() for r in req.rows]), "calc")
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def copq(req) -> Outcome:
    try:
        r = sp.cost_of_poor_quality([e.model_dump() for e in req.entries], req.sales, appconfig.get_copq_includes_appraisal())
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    r["message"] = "No cost entries in this period" if r["empty"] else None
    return Outcome(r, "calc")


def doe_effects(req) -> Outcome:
    try:
        return Outcome(sp.factorial_effects(req.levels, req.responses, req.names, req.centre, req.alpha), "calc")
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
    try:
        for i, ys in enumerate(req.responses):
            r = sp.taguchi_signal_to_noise_ratio(ys, req.type, req.target)
            runs.append({"run_no": i + 1, **r})
        eff = sp.signal_to_noise_effects(req.levels, [r["sn_db"] for r in runs], req.names)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Outcome({"runs": runs, **eff}, "calc")
