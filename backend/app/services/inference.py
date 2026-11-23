from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from app import executor
from app.db import repo
from app.errors import InsufficientData, InvalidInput, ParameterNotFound, PreconditionFailed
from app.services.basic_stats import _no_subgroups
from app.services.capability import _num
from app.services.charts import Outcome
from app.services.measurements import load_measurements
from app.spc import inference as inf


def _n(dt):
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


async def _run(fn, *a, **k):
    try:
        return await executor.run_light(fn, *a, **k)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def _load(param_id, window, machine_id=None, product_id=None):
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), _n(window.from_), _n(window.to), machine_id, product_id)
    f = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable").reset_index(drop=True)
    return m, f


def _vals(f):
    return f["VALUE"].to_numpy(dtype="float64")


async def _group_values(param_id, g):
    m, f = await _load(param_id, g.window, g.machine_id, g.product_id)
    return m, f


def _non_normal(*arrs) -> bool:
    for a in arrs:
        if len(a) >= 3 and np.ptp(a) > 0 and stats.shapiro(a).pvalue < 0.05:
            return True
    return False


async def one_sample(req) -> Outcome:
    mu0 = req.mu0
    if mu0 is None:
        mu0 = _num(((await repo.fetch_parameter(req.param_id)).row or {}).get("TARGET"))
        if mu0 is None:
            raise PreconditionFailed("TARGET_REQUIRED", "No mu0 given and the parameter has no TARGET")
    m, f = await _load(req.param_id, req.window)
    x = _vals(f)
    r = await _run(inf.one_sample_t_test, x, mu0, req.alternative, req.alpha)
    w = []
    if len(x) >= 12 and np.ptp(x) > 0:
        r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        if abs(r1) > 0.5:
            w.append("AUTOCORRELATED_P_VALUE_TOO_SMALL")
    if len(x) < 30 and _non_normal(x):
        w.append("NON_NORMAL_SMALL_N_CONSIDER_WILCOXON")
    r["warnings"] = w
    return Outcome(r, m.query_ids[-1], m.counts)


async def two_sample(req) -> Outcome:
    ma, fa = await _group_values(req.param_id, req.group_a)
    mb, fb = await _group_values(req.param_id, req.group_b)
    if set(fa["MEASUREMENT_ID"]) & set(fb["MEASUREMENT_ID"]):
        raise InvalidInput("the two groups overlap (the same readings are in both)")
    a, b = _vals(fa), _vals(fb)
    r = await _run(inf.two_sample_t_test, a, b, req.equal_var, req.alternative, req.alpha)
    if _non_normal(a, b) and min(len(a), len(b)) < 30:
        r["warnings"].append("NON_NORMAL_SMALL_N_CONSIDER_MANN_WHITNEY")
    return Outcome(r, mb.query_ids[-1], mb.counts)


async def paired(req) -> Outcome:
    ma, fa = await _group_values(req.param_id, req.condition_a)
    mb, fb = await _group_values(req.param_id, req.condition_b)
    a, b = _vals(fa), _vals(fb)
    n = min(len(a), len(b))
    if n < 2:
        raise InsufficientData(n, 2)
    r = await _run(inf.paired_t_test, a[:n], b[:n], req.alternative, req.alpha)
    r["n_unmatched_a"], r["n_unmatched_b"] = len(a) - n, len(b) - n
    return Outcome(r, mb.query_ids[-1], mb.counts)


async def f_test(req) -> Outcome:
    ma, fa = await _group_values(req.param_id, req.group_a)
    mb, fb = await _group_values(req.param_id, req.group_b)
    a, b = _vals(fa), _vals(fb)
    r = await _run(inf.f_test_for_two_variances, a, b, req.alpha)
    r["normality_warning"] = _non_normal(a, b)
    return Outcome(r, mb.query_ids[-1], mb.counts)


async def grouped(req) -> tuple[dict, Outcome]:
    m, f = await _load(req.param_id, req.window, req.machine_id, req.product_id)
    key = {"machine": f["MACHINE_ID"], "product": f["PRODUCT_ID"], "subgroup": f["SUBGROUP_ID"] if "SUBGROUP_ID" in f else None,
           "day": f["MEASURED_AT"].dt.strftime("%Y-%m-%d")}[req.group_by]
    if key is None or key.isna().all():
        raise InvalidInput(f"group_by={req.group_by}: the readings carry no such grouping")
    groups = {str(k): _vals(g) for k, g in f.groupby(key.fillna("(none)"), sort=True)}
    return groups, Outcome(None, m.query_ids[-1], m.counts)


async def levene(req) -> Outcome:
    g, o = await grouped(req)
    return Outcome(await _run(inf.levene_s_test, g, req.alpha), o.query_id, o.counts)


async def bartlett(req) -> Outcome:
    g, o = await grouped(req)
    r = await _run(inf.bartlett_s_test, g, req.alpha)
    r["normality_warning"] = _non_normal(*g.values())
    return Outcome(r, o.query_id, o.counts)


async def anova(req) -> Outcome:
    g, o = await grouped(req)
    r = await _run(inf.one_way_anova, g, req.alpha)
    if req.group_by in ("day", "subgroup"):
        r["warnings"].append("TIME_BASED_GROUPS_NOT_INDEPENDENT_IF_PROCESS_DRIFTS")
    return Outcome(r, o.query_id, o.counts)


async def tukey(req) -> Outcome:
    g, o = await grouped(req)
    return Outcome(await _run(inf.tukey_comparison, g, req.alpha), o.query_id, o.counts)


async def kruskal(req) -> Outcome:
    g, o = await grouped(req)
    return Outcome(await _run(inf.kruskal_wallis, g, req.alpha), o.query_id, o.counts)


async def mann_whitney(req) -> Outcome:
    ma, fa = await _group_values(req.param_id, req.group_a)
    mb, fb = await _group_values(req.param_id, req.group_b)
    return Outcome(await _run(inf.mann_whitney, _vals(fa), _vals(fb), req.alternative, req.alpha), mb.query_ids[-1], mb.counts)


async def _insp(g):
    if g.defectives is not None and g.n is not None:
        return g.defectives, g.n, "direct"
    if g.param_id is None or g.window is None:
        raise InvalidInput("a group needs defectives and n, or param_id with window")
    res = await repo.fetch_inspections(g.param_id, _n(g.window.from_), _n(g.window.to))
    f = res.frame
    if len(f) == 0:
        raise InsufficientData(0, 1)
    return int(f["DEFECTIVES"].sum()), int(f["SAMPLE_SIZE"].sum()), res.query_id


async def proportions(req) -> Outcome:
    d1, n1, q = await _insp(req.group_a)
    d2 = n2 = None
    if req.mode == "two":
        if req.group_b is None:
            raise InvalidInput("mode two needs group_b")
        d2, n2, q = await _insp(req.group_b)
    return Outcome(await _run(inf.tests_for_proportions, req.mode, d1, n1, d2, n2, req.p0, req.alternative, req.alpha), q)


async def independence(req) -> Outcome:
    return Outcome(await _run(inf.chi_square_test_of_independence, req.table, req.yates, req.alpha), "calc")


async def _pairs(px, py, window, pairing, tol):
    """Pairs readings of two parameters: exact timestamp for pairing 'unit', nearest within time_tolerance_s (default 0) for 'time'."""
    mx, fx = await _load(px, window)
    my, fy = await _load(py, window)
    tolerance = pd.Timedelta(seconds=tol or 0)
    left = fx[["MEASURED_AT", "VALUE"]].rename(columns={"VALUE": "x"}).sort_values("MEASURED_AT")
    right = fy[["MEASURED_AT", "VALUE"]].rename(columns={"VALUE": "y"}).sort_values("MEASURED_AT")
    if pairing == "unit" or not tol:
        j = left.merge(right, on="MEASURED_AT", how="inner")
    else:
        j = pd.merge_asof(left, right, on="MEASURED_AT", tolerance=tolerance, direction="nearest").dropna()
    n_unpaired = max(len(fx), len(fy)) - len(j)
    return j, n_unpaired, my.query_ids[-1], my.counts


async def correlation(req) -> Outcome:
    j, unp, q, c = await _pairs(req.param_x, req.param_y, req.window, req.pairing, req.time_tolerance_s)
    x, y = j["x"].to_numpy(), j["y"].to_numpy()
    if req.method == "pearson":
        r = await _run(inf.pearson_correlation, x, y, req.alpha)
        out = {**r, "method": "pearson", "rho": None, "p_method": "t"}
    else:
        r = await _run(inf.spearman_correlation, x, y)
        out = {**r, "method": "spearman", "r": None, "r_squared": None, "ci_lower": None, "ci_upper": None}
    w = []
    if req.pairing == "time" and len(x) > 12:
        if all(abs(np.corrcoef(v[:-1], v[1:])[0, 1]) > 0.5 for v in (x, y) if np.ptp(v) > 0):
            w.append("AUTOCORRELATED_SERIES_SPURIOUS_CORRELATION_POSSIBLE")
    out.update(n_unpaired=unp, warnings=w)
    return Outcome(out, q, c)


async def correlation_matrix(param_ids, window) -> Outcome:
    cells, q = [], "calc"
    for i, a in enumerate(param_ids):
        for b in param_ids[i:]:
            if a == b:
                cells.append({"param_x": a, "param_y": b, "n_pairs": 0, "r": 1.0})
                continue
            j, _, q, _c = await _pairs(a, b, window, "time", 0)
            r = None
            if len(j) >= 3 and np.ptp(j["x"]) > 0 and np.ptp(j["y"]) > 0:
                r = float(np.corrcoef(j["x"], j["y"])[0, 1])
            cells.append({"param_x": a, "param_y": b, "n_pairs": len(j), "r": r})
            cells.append({"param_x": b, "param_y": a, "n_pairs": len(j), "r": r})
    return Outcome({"param_ids": list(param_ids), "cells": cells}, q)


async def simple_regression(req) -> Outcome:
    j, unp, q, c = await _pairs(req.param_x, req.param_y, req.window, req.pairing, req.time_tolerance_s)
    r = await _run(inf.simple_regression, j["x"].to_numpy(), j["y"].to_numpy(), req.predict_at)
    r["n_unpaired"] = unp
    return Outcome(r, q, c)


async def multiple_regression(req) -> Outcome:
    ids = [req.param_y] + list(req.params_x)
    if len(set(ids)) != len(ids):
        raise InvalidInput("param_y and params_x must be distinct")
    tol = pd.Timedelta(seconds=req.time_tolerance_s or 0)
    j, q = None, "calc"
    for pid in ids:
        _, f = await _load(pid, req.window)
        d = f[["MEASURED_AT", "VALUE"]].rename(columns={"VALUE": f"p{pid}"}).sort_values("MEASURED_AT")
        j = d if j is None else (j.merge(d, on="MEASURED_AT", how="inner") if not req.time_tolerance_s else pd.merge_asof(j, d, on="MEASURED_AT", tolerance=tol, direction="nearest"))
    before = len(j)
    j = j.dropna()
    r = await _run(inf.multiple_regression, j[[f"p{p}" for p in req.params_x]].to_numpy(), j[f"p{req.param_y}"].to_numpy(), [f"param_{p}" for p in req.params_x])
    r["n_dropped"] = before - len(j)
    return Outcome(r, q)


def sample_size(req) -> Outcome:
    try:
        return Outcome(inf.power_and_sample_size(req.design, req.sigma, req.delta, req.alpha, req.power), "calc")
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def power(req) -> Outcome:
    try:
        return Outcome(inf.power_and_sample_size(req.design, req.sigma, req.delta, req.alpha, n=req.n), "calc")
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def variance_components(req) -> Outcome:
    m, f = await _load(req.param_id, req.window)
    cols = {"day": f["MEASURED_AT"].dt.strftime("%Y-%m-%d"), "subgroup": f["SUBGROUP_ID"] if "SUBGROUP_ID" in f else None, "machine": f["MACHINE_ID"]}
    for n_ in req.nesting:
        if cols[n_] is None or cols[n_].isna().all():
            raise InvalidInput(f"nesting factor {n_!r} is not available in the readings")
    if len(req.nesting) == 1:
        groups = [_vals(g) for _, g in f.groupby(cols[req.nesting[0]].fillna("(none)"), sort=True)]
        r = await _run(inf.variance_components, groups)
    else:
        outer, inner = req.nesting
        lots = []
        for _, g in f.groupby(cols[outer].fillna("(none)"), sort=True):
            lots.append([_vals(p) for _, p in g.groupby(cols[inner][g.index].fillna("(none)"), sort=True)])
        r = await _run(inf.variance_components, [{"nested": lots}])
        names = {"lot": outer, "part(lot)": f"{inner}({outer})", "repeat": "reading"}
        for c in r["components"]:
            c["source"] = names.get(c["source"], c["source"])
    return Outcome(r, m.query_ids[-1], m.counts)


async def pareto(param_id, dimension, weight, top, t_from, t_to) -> Outcome:
    row = (await repo.fetch_parameter(param_id)).row
    if row is None:
        raise ParameterNotFound(param_id)
    if dimension == "defect_class":
        if weight != "count":
            raise InvalidInput("weight must be count for defect_class (no cost data is stored)")
        cls = (await repo.fetch_defect_classes(param_id)).frame
        raw = await repo.fetch_defect_counts(param_id, t_from, t_to)
        name = dict(zip(cls["DEFECT_CLASS_ID"].astype(int), cls["NAME"]))
        tot = raw.frame.groupby("DEFECT_CLASS_ID")["DEFECT_COUNT"].sum()
        counts = {name.get(int(k), str(k)): float(v) for k, v in tot.items()}
        q = raw.query_id
    elif dimension == "downtime_reason":
        if weight not in ("count", "duration"):
            raise InvalidInput("weight must be count or duration for downtime_reason")
        res = await repo.fetch_events(row.get("MACHINE_ID"), t_from, t_to)
        ev = res.frame
        q = res.query_id
        counts = {}
        for et, s, e in zip(ev["EVENT_TYPE"], pd.to_datetime(ev["STARTED_AT"]), pd.to_datetime(ev["ENDED_AT"])):
            end = e if pd.notna(e) else pd.Timestamp(t_to)
            v = 1.0 if weight == "count" else max(0.0, (min(end, pd.Timestamp(t_to)) - max(s, pd.Timestamp(t_from))).total_seconds() / 3600.0)
            counts[str(et)] = counts.get(str(et), 0.0) + v
    else:
        raise InvalidInput("dimension must be defect_class or downtime_reason")
    r = await _run(inf.pareto_analysis, counts, top)
    r.update(weight=weight, message="No defects recorded in this period" if r["empty"] else None)
    return Outcome(r, q)
