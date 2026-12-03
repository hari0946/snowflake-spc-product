from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

from app import executor
from app.db import repo
from app.errors import InsufficientData, InvalidInput, OverlappingGroups, PairingKeyRequired, ParameterNotFound, PreconditionFailed, TargetRequired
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


def _merge_counts(*cs):
    """The counts of every group added together (a NaN / Inf reading dropped from either group is counted once)."""
    cs = [c for c in cs if c is not None]
    if not cs:
        return None
    from app.spc.prepare import PrepareCounts
    return PrepareCounts(*[sum(getattr(c, f) for c in cs) for f in PrepareCounts.__dataclass_fields__])


def _check_overlap(fa, fb):
    shared = set(fa["MEASUREMENT_ID"]) & set(fb["MEASUREMENT_ID"])
    if shared:
        raise OverlappingGroups(f"the two groups overlap: {len(shared)} readings are in both")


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
            raise TargetRequired("No mu0 given and the parameter has no TARGET")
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
    _check_overlap(fa, fb)
    a, b = _vals(fa), _vals(fb)
    r = await _run(inf.two_sample_t_test, a, b, req.equal_var, req.alternative, req.alpha)
    if _non_normal(a, b) and min(len(a), len(b)) < 30:
        r["warnings"].append("NON_NORMAL_SMALL_N_CONSIDER_MANN_WHITNEY")
    return Outcome(r, mb.query_ids[-1], _merge_counts(ma.counts, mb.counts))


async def paired(req) -> Outcome:
    ma, fa = await _group_values(req.param_id, req.condition_a)
    mb, fb = await _group_values(req.param_id, req.condition_b)
    warnings = []
    if req.pairs is not None:                                          # explicit MEASUREMENT_ID pairs
        if len(req.pairs) == 0:
            raise PairingKeyRequired("pairs is empty: give at least two MEASUREMENT_ID pairs or omit it")
        va = dict(zip(fa["MEASUREMENT_ID"].astype(int), _vals(fa)))
        vb = dict(zip(fb["MEASUREMENT_ID"].astype(int), _vals(fb)))
        a = [va.get(p.a_measurement_id, float("nan")) for p in req.pairs]
        b = [vb.get(p.b_measurement_id, float("nan")) for p in req.pairs]
        used_a = {p.a_measurement_id for p in req.pairs if p.a_measurement_id in va}
        used_b = {p.b_measurement_id for p in req.pairs if p.b_measurement_id in vb}
        un_a, un_b, pairing = len(va) - len(used_a), len(vb) - len(used_b), "explicit"
    else:
        a, b = _vals(fa), _vals(fb)
        if len(a) != len(b):
            raise PairingKeyRequired(f"the conditions have {len(a)} and {len(b)} readings: give explicit pairs (a_measurement_id, b_measurement_id), "
                                     "pairing is never done by position when the counts differ")
        un_a = un_b = 0
        pairing = "position"
        warnings.append("PAIRED_BY_POSITION")
    n_ok = int(np.sum(np.isfinite(np.asarray(a, float)) & np.isfinite(np.asarray(b, float))))
    if n_ok < 2:
        raise InsufficientData(n_ok, 2)
    r = await _run(inf.paired_t_test, a, b, req.alternative, req.alpha)
    r["n_unmatched_a"], r["n_unmatched_b"], r["pairing"] = un_a, un_b, pairing
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[np.isfinite(d)]
    if len(d) < 30 and len(d) >= 3 and np.ptp(d) > 0 and stats.shapiro(d).pvalue < 0.05:
        warnings.append("NON_NORMAL_DIFFERENCES_CONSIDER_WILCOXON")
    r["warnings"] = warnings
    return Outcome(r, mb.query_ids[-1], _merge_counts(ma.counts, mb.counts))


async def f_test(req) -> Outcome:
    ma, fa = await _group_values(req.param_id, req.group_a)
    mb, fb = await _group_values(req.param_id, req.group_b)
    _check_overlap(fa, fb)
    a, b = _vals(fa), _vals(fb)
    r = await _run(inf.f_test_for_two_variances, a, b, req.alpha)
    r["normality_warning"] = _non_normal(a, b)
    r["highlight_levene"] = bool(r["normality_warning"])                 # the F-test is sensitive to non-normality: read Levene's p instead
    r["gate_note"] = "do not use this test as the only gate for the pooled t-test: Welch's test is the default and needs no variance gate"
    return Outcome(r, mb.query_ids[-1], _merge_counts(ma.counts, mb.counts))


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
    # permutations are the heavy part: the process pool when it runs; Dunn's test with Holm adjustment is the only follow-up offered
    try:
        r = await executor.run_auto(inf.kruskal_wallis, g, req.alpha, 10000, 12345, "auto", "holm", inf.KW_MAX_SECONDS, heavy=True)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    r["follow_up"] = "dunn"
    return Outcome(r, o.query_id, o.counts)


async def mann_whitney(req) -> Outcome:
    ma, fa = await _group_values(req.param_id, req.group_a)
    mb, fb = await _group_values(req.param_id, req.group_b)
    _check_overlap(fa, fb)
    return Outcome(await _run(inf.mann_whitney, _vals(fa), _vals(fb), req.alternative, req.alpha), mb.query_ids[-1], _merge_counts(ma.counts, mb.counts))


async def _insp(g):
    if g.defectives is not None and g.n is not None:
        return g.defectives, g.n, "direct", None
    if g.param_id is None or g.window is None:
        raise InvalidInput("a group needs defectives and n, or param_id with window")
    res = await repo.fetch_inspections(g.param_id, _n(g.window.from_), _n(g.window.to))
    f = res.frame
    if len(f) == 0:
        raise InsufficientData(0, 1)
    d, n = f["DEFECTIVES"].to_numpy(dtype=float), f["SAMPLE_SIZE"].to_numpy(dtype=float)
    verdict = None
    if len(f) >= 2 and 0 < d.sum() < n.sum():                  # many samples are pooled: binomial variation is assumed, so check it first
        from app.spc.charts_attribute import dispersion_test
        disp = dispersion_test(d, n, float(d.sum() / n.sum()))
        verdict = None if disp is None else disp.verdict
    return int(d.sum()), int(n.sum()), res.query_id, verdict


async def proportions(req) -> Outcome:
    d1, n1, q, v1 = await _insp(req.group_a)
    d2 = n2 = None
    v2 = None
    if req.mode == "two":
        if req.group_b is None:
            raise InvalidInput("mode two needs group_b")
        d2, n2, q, v2 = await _insp(req.group_b)
    r = await _run(inf.tests_for_proportions, req.mode, d1, n1, d2, n2, req.p0, req.alternative, req.alpha)
    verdicts = [v for v in (v1, v2) if v is not None]
    r["dispersion_verdict"] = "overdispersed" if "overdispersed" in verdicts else (verdicts[0] if verdicts else None)
    r["warnings"] = ["OVERDISPERSED_SAMPLES_AGGREGATED"] if "overdispersed" in verdicts else []
    return Outcome(r, q)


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
    return j, n_unpaired, my.query_ids[-1], _merge_counts(mx.counts, my.counts)


async def correlation(req) -> Outcome:
    j, unp, q, c = await _pairs(req.param_x, req.param_y, req.window, req.pairing, req.time_tolerance_s)
    x, y = j["x"].to_numpy(), j["y"].to_numpy()
    if req.method == "pearson":
        r = await _run(inf.pearson_correlation, x, y, req.alpha)
        out = {**r, "method": "pearson", "rho": None, "p_method": "t" if r["valid"] else None}
    else:
        r = await _run(inf.spearman_correlation, x, y)
        out = {**r, "method": "spearman", "r": None, "r_squared": None, "ci_lower": None, "ci_upper": None, "spearman_rho": None, "high_leverage": False}
    w = []
    if len(x) > 12:
        if all(abs(np.corrcoef(v[:-1], v[1:])[0, 1]) > 0.5 for v in (x, y) if np.ptp(v) > 0) and any(np.ptp(v) > 0 for v in (x, y)):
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
    j, q, cs = None, "calc", []
    for pid in ids:
        mm, f = await _load(pid, req.window)
        cs.append(mm.counts)
        d = f[["MEASURED_AT", "VALUE"]].rename(columns={"VALUE": f"p{pid}"}).sort_values("MEASURED_AT")
        j = d if j is None else (j.merge(d, on="MEASURED_AT", how="inner") if not req.time_tolerance_s else pd.merge_asof(j, d, on="MEASURED_AT", tolerance=tol, direction="nearest"))
    before = len(j)
    j = j.dropna()
    r = await _run(inf.multiple_regression, j[[f"p{p}" for p in req.params_x]].to_numpy(), j[f"p{req.param_y}"].to_numpy(), [f"param_{p}" for p in req.params_x],
                   req.vif_threshold)
    r["n_dropped"] = before - len(j)
    return Outcome(r, q, _merge_counts(*cs))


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
        if cols[n_].fillna("(none)").nunique() < 2:
            raise InsufficientData(int(cols[n_].fillna("(none)").nunique()), 2, f"factor {n_!r} has only one level: at least two levels are needed")
    if len(req.nesting) == 2:
        outer_c, inner_c = cols[req.nesting[0]].fillna("(none)"), cols[req.nesting[1]].fillna("(none)")
        if (pd.crosstab(inner_c, outer_c) > 0).sum(axis=1).max() > 1:
            raise InvalidInput(f"{req.nesting[1]!r} is crossed with {req.nesting[0]!r} (the same levels occur in several): this is not a nested design; "
                               "use the gauge R&R (crossed) model instead")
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


PARETO_NAME_MAX = 100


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
        cnt = raw.frame["DEFECT_COUNT"].astype(float)
        if (cnt < 0).any() or (cnt != np.floor(cnt)).any():
            raise InvalidInput("defect counts must be non-negative whole numbers")
        tot = raw.frame.groupby("DEFECT_CLASS_ID")["DEFECT_COUNT"].sum()
        counts = {str(name.get(int(k), str(k)))[:PARETO_NAME_MAX]: float(v) for k, v in tot.items()}
        q = raw.query_id
        insp = (await repo.fetch_inspections(param_id, t_from, t_to)).frame
        volume = float(insp["SAMPLE_SIZE"].sum()) if len(insp) else 0.0
    elif dimension == "downtime_reason":
        if weight not in ("count", "duration"):
            raise InvalidInput("weight must be count or duration for downtime_reason")
        res = await repo.fetch_events(row.get("MACHINE_ID"), t_from, t_to)
        ev = res.frame
        q = res.query_id
        counts, volume = {}, None
        for et, s, e in zip(ev["EVENT_TYPE"], pd.to_datetime(ev["STARTED_AT"]), pd.to_datetime(ev["ENDED_AT"])):
            end = e if pd.notna(e) else pd.Timestamp(t_to)
            v = 1.0 if weight == "count" else max(0.0, (min(end, pd.Timestamp(t_to)) - max(s, pd.Timestamp(t_from))).total_seconds() / 3600.0)
            key = str(et)[:PARETO_NAME_MAX]
            counts[key] = counts.get(key, 0.0) + v
    else:
        raise InvalidInput("dimension must be defect_class or downtime_reason")
    r = await _run(inf.pareto_analysis, counts, top)
    other_value = sum(x["value"] for x in r["rows"] if x["is_other"] or x["category"].strip().lower() in ("other", "uncoded", "unknown", "none", ""))
    other_share = (other_value / r["total"]) if r["total"] else 0.0
    r["warnings"] = ["OTHER_OVER_30_PERCENT"] if other_share > 0.30 else []
    r["other_share"] = other_share
    r["other_share_warning"] = other_share > 0.30
    missing = bool(volume is not None and volume <= 0)
    r.update(weight=weight, message="No defects recorded in this period" if r["empty"] else None,
             volume=volume, volume_missing=missing, per_unit_rates=None if (volume is None or missing) else {x["category"]: x["value"] / volume for x in r["rows"]},
             volume_note="no inspection volume in the period: periods can be compared only as rates per unit inspected" if missing else None,
             refine_categories=bool(r.get("other_larger_than_top")),
             suggestion="'Other' is larger than the top bar: refine the categories" if r.get("other_larger_than_top") else None)
    return Outcome(r, q)
