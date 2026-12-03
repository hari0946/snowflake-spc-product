"""Chart advisor service: builds the data profile (server side only) and the context the rule table reads, then asks the rules. Read-only: nothing is written."""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app import appconfig, executor
from app.db import repo
from app.errors import InvalidInput, ParameterNotFound, PreconditionFailed
from app.services.charts import Outcome
from app.services.measurements import load_inspections, load_measurements
from app.spc import advisor

_WIDE_FROM, _WIDE_TO = datetime(1900, 1, 1), datetime(9999, 12, 31)
RESET_EVENT_TYPES = ("TOOL_CHANGE", "RESET", "CORRECTIVE_ACTION", "CHANGEOVER")


def _flag(row, name) -> bool:
    v = row.get(name)
    return bool(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else False


def _num(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)


def _public(ctx: dict) -> dict:
    """The context returned to the client: JSON-friendly values, no raw arrays."""
    out = {}
    for k, v in ctx.items():
        if k.startswith("_"):
            continue
        if isinstance(v, (np.floating, np.integer, np.bool_)):
            v = v.item()
        if isinstance(v, float) and not math.isfinite(v):
            v = None
        out[k] = v
    return out


async def _variable_context(param_id: int, row: dict, t_from, t_to, profile: dict, req) -> tuple[dict, Any, str, Any]:
    chart = {"PARAM_ID": param_id, "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "SUBGROUP_SECONDS": None}
    loaded = await load_measurements(chart, t_from, t_to)
    f = loaded.frame.sort_values("MEASURED_AT", kind="stable").reset_index(drop=True)
    x = f["VALUE"].to_numpy(dtype="float64")
    ctx: dict[str, Any] = {"_values": x.tolist()}
    if "SUBGROUP_KEY" in f and f["SUBGROUP_KEY"].notna().any():
        groups = [g["VALUE"].to_numpy(dtype="float64") for _, g in f[f["SUBGROUP_KEY"].notna()].groupby("SUBGROUP_KEY", sort=False)]
        ctx["_subgroups"] = [g.tolist() for g in groups]
        ctx["n_subgroups"] = len(groups)
        sizes = np.array([len(g) for g in groups])
        pos = sizes[sizes >= 1]
        ctx["n_min_positive"] = int(pos.min()) if len(pos) else None
    ctx["mixed_streams"] = bool((profile.get("n_streams") or 0) > 1)
    ctx["all_positive"] = bool(len(x) and (x > 0).all())
    ctx["coarse_resolution"] = bool(len(x) >= 30 and len(np.unique(x)) < 10)
    ctx["sigma_available"] = bool(len(x) >= 2 and float(np.ptp(x)) > 0)
    if len(x) >= 10 and float(np.ptp(x)) > 0:
        med = float(np.median(x))
        mad = float(np.median(np.abs(x - med)))
        ctx["outliers_flagged"] = bool(mad > 0 and np.any(np.abs(0.6745 * (x - med) / mad) > 3.5))
    # products (short runs)
    if "PRODUCT_ID" in f and f["PRODUCT_ID"].notna().any():
        per = f[f["PRODUCT_ID"].notna()].groupby("PRODUCT_ID")["VALUE"].apply(lambda s: s.to_numpy(dtype="float64"))
        ctx["n_products"] = int(len(per))
        ctx["median_readings_per_product"] = float(np.median([len(v) for v in per]))
        ctx["products_excluded"] = [str(k) for k, v in per.items() if len(v) < 5 and row.get("TARGET") is None]
        ok = [v for v in per if len(v) >= 3 and float(np.ptp(v)) > 0]
        if len(ok) >= 2:
            try:
                ctx["levene_p_products"] = float(stats.levene(*ok, center="median").pvalue)
            except Exception:           # noqa: BLE001
                pass
    # groups for comparisons
    for col in ("MACHINE_ID", "PRODUCT_ID"):
        if col in f and f[col].nunique(dropna=True) >= 2:
            sizes = f.groupby(col)["VALUE"].size()
            ctx["n_groups"], ctx["min_group_n"], ctx["group_by"] = int(len(sizes)), int(sizes.min()), col
            break
    # nested factors
    if "_subgroups" in ctx and len(ctx["_subgroups"]) >= 2 and min(len(g) for g in ctx["_subgroups"]) >= 2:
        ctx["n_nested_factors"] = 2
        ctx["unbalanced"] = len({len(g) for g in ctx["_subgroups"]}) > 1
    # specification, capability
    lsl, usl, tgt = _num(row.get("LSL")), _num(row.get("USL")), _num(row.get("TARGET"))
    ctx.update(lsl=lsl, usl=usl, target=tgt)
    ctx["normality_ok"] = None if profile.get("normality_p") is None else bool(profile["normality_p"] >= 0.05)
    if lsl is not None and usl is not None and ctx["sigma_available"] and usl > lsl:
        from app.spc import capability as cap
        groups_arr = [np.asarray(g) for g in ctx.get("_subgroups", [])] or None
        try:
            w = cap.within_sigma(x, groups_arr)
            ctx["sigma_within"] = float(w.sigma)
            ctx["cp"] = (usl - lsl) / (6 * w.sigma) if w.sigma > 0 else None
            m = float(np.mean(x))
            ctx["cpk"] = min(usl - m, m - lsl) / (3 * w.sigma) if w.sigma > 0 else None
        except Exception:           # noqa: BLE001
            pass
    sn = ctx.get("_subgroups")
    ctx["subgroup_n"] = int(np.median([len(g) for g in sn])) if sn else 1
    ctx["cp_threshold"] = appconfig.get_number("ACCEPTANCE_CP_MIN", 2.0)
    ctx["spread_in_control"] = True
    # events: reset events and trending segments
    ev = (await repo.fetch_events(row.get("MACHINE_ID"), t_from, t_to)).frame if row.get("MACHINE_ID") is not None else pd.DataFrame(columns=["EVENT_TYPE", "STARTED_AT"])
    resets = sorted(pd.Timestamp(s) for e, s in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if str(e).upper() in RESET_EVENT_TYPES and pd.notna(s))
    ctx["reset_events"] = len(resets) > 0
    if resets and len(f) >= 6:
        from app.spc import distribution_checks as dc
        cuts = [pd.Timestamp(t) for t in f["MEASURED_AT"]]
        seg_p = []
        bounds = [pd.Timestamp.min] + resets + [pd.Timestamp.max]
        for a, b in zip(bounds, bounds[1:]):
            seg = [v for v, t in zip(x, cuts) if a <= t < b]
            if len(seg) >= 8:
                seg_p.append(dc.mann_kendall_trend_test(seg, min_n=8)["p_value"])
        ctx["segments_trending"] = bool(seg_p and sum(p < 0.01 for p in seg_p) > len(seg_p) / 2)
    ctx["expected_drift"] = _flag(row, "EXPECTED_DRIFT")
    ctx["_values_for_trend"] = x.tolist()
    return ctx, loaded, loaded.query_ids[-1], f


async def _attribute_context(param_id: int, t_from, t_to, profile: dict, req) -> tuple[dict, Any, str]:
    loaded = await load_inspections(param_id, t_from, t_to)
    f = loaded.frame.sort_values("INSPECTED_AT", kind="stable").reset_index(drop=True)
    n = pd.to_numeric(f["SAMPLE_SIZE"], errors="coerce")
    if len(f) and (n.isna().any() or (n <= 0).any()):
        raise InvalidInput("the sample size (SAMPLE_SIZE) is missing or not above 0 on some inspections: proportions cannot be charted")
    ctx: dict[str, Any] = {"_n": n.to_numpy(dtype="float64").tolist(), "n_samples": len(f)}
    if profile.get("attribute_kind") == "defectives" and len(f) and float(n.sum()) > 0:
        d = pd.to_numeric(f["DEFECTIVES"], errors="coerce").fillna(0).to_numpy(dtype="float64")
        if (d > n.to_numpy(dtype="float64")).any() or (d < 0).any():
            raise InvalidInput("defectives exceed the sample size on some inspections: a data error")
        pb = float(d.sum() / n.sum())
        ctx["p_bar"] = pb
        ctx["zero_share"] = float(np.mean(d == 0))
        if 0 < pb < 1 and len(f) >= 2:
            from app.spc.charts_attribute import dispersion_test
            disp = dispersion_test(d, n.to_numpy(dtype="float64"), pb)
            if disp is not None and len(f) >= 20:
                ctx["dispersion_verdict"], ctx["dispersion_sigma_z"] = disp.verdict, disp.sigma_z
    if profile.get("attribute_kind") == "defects" and len(f):
        c = pd.to_numeric(f["DEFECTS"], errors="coerce").fillna(0).to_numpy(dtype="float64")
        u = n.to_numpy(dtype="float64")
        ctx["_c"] = c.tolist()
        ctx["c_bar"] = float(c.mean())
        ctx["zero_share"] = float(np.mean(c == 0))
        ctx["variance_to_mean"] = float(c.var(ddof=1) / c.mean()) if len(c) > 1 and c.mean() > 0 else None
        ctx["mean_units"] = float(u.mean())
        # class weights for the demerit chart
        cls = (await repo.fetch_defect_classes(param_id)).frame
        if len(cls):
            counts = (await repo.fetch_defect_counts(param_id, t_from, t_to)).frame
            tot_units = float(u.sum())
            names = dict(zip(cls["DEFECT_CLASS_ID"].astype(int), cls["NAME"]))
            wts = dict(zip(cls["DEFECT_CLASS_ID"].astype(int), cls["WEIGHT"].astype(float)))
            if all(math.isfinite(w) and w >= 0 for w in wts.values()):
                ctx["weights"] = {str(names[k]): float(v) for k, v in wts.items()}
                tot = counts.groupby("DEFECT_CLASS_ID")["DEFECT_COUNT"].sum() if len(counts) else pd.Series(dtype=float)
                ctx["class_rates"] = {str(names[k]): float(tot.get(k, 0.0)) / tot_units for k in wts}
    return ctx, loaded, loaded.query_ids[-1]


async def _events_context(row: dict, t_from, t_to) -> tuple[dict, str]:
    res = await repo.fetch_events(row.get("MACHINE_ID"), t_from, t_to)
    ts = sorted(pd.Timestamp(s) for s in res.frame["STARTED_AT"] if pd.notna(s))
    ctx: dict[str, Any] = {"n_events": len(ts), "has_counter": False}
    if len(ts) >= 2:
        gaps = np.diff(np.array([t.value for t in ts], dtype="float64")) / 1e9
        ctx["events_clustered"] = bool(len(gaps) >= 10 and float(np.std(gaps) / np.mean(gaps)) > 2.0)
        ctx["duplicate_timestamps"] = bool((gaps == 0).any())
    return ctx, res.query_id


async def _categories_context(param_id: int, t_from, t_to) -> tuple[dict, str]:
    cls = (await repo.fetch_defect_classes(param_id)).frame
    raw = await repo.fetch_defect_counts(param_id, t_from, t_to)
    names = dict(zip(cls["DEFECT_CLASS_ID"].astype(int), cls["NAME"]))
    tot = raw.frame.groupby("DEFECT_CLASS_ID")["DEFECT_COUNT"].sum() if len(raw.frame) else pd.Series(dtype=float)
    cats = {str(names.get(int(k), k))[:100]: float(v) for k, v in tot.items()}
    total = sum(cats.values())
    other = sum(v for k, v in cats.items() if k.strip().lower() in ("other", "uncoded", "unknown"))
    return {"categories": cats, "n_categories": len(cats), "total": total, "other_share": (other / total) if total else 0.0}, raw.query_id


async def _multivariate_context(req, t_from, t_to) -> tuple[dict, str]:
    from app.models.multivariate import WindowIn as MvWindow
    from app.services.multivariate import load_vectors
    ids = list(req.subject.param_ids)
    units = []
    for pid in ids:
        r = (await repo.fetch_parameter(pid)).row
        if r is None:
            raise ParameterNotFound(pid)
        units.append(r.get("UOM"))
    merged, dropped, qid = await load_vectors(ids, MvWindow(**{"from": req.window.from_, "to": req.window.to}))
    if len(merged) < 2:
        raise PreconditionFailed("UNALIGNED_UNITS", "The parameters cannot be lined up on the same units: no reading time is shared by all of them (the multivariate routes pair on identical MEASURED_AT)",
                                 param_ids=ids, units_shared=len(merged))
    x = merged[[f"v{p}" for p in ids]].to_numpy(dtype="float64")
    corr = np.corrcoef(x, rowvar=False)
    off = np.abs(corr[np.triu_indices(len(ids), 1)])
    try:
        cond = float(np.linalg.cond(corr))
    except np.linalg.LinAlgError:
        cond = math.inf
    if not math.isfinite(cond) or np.linalg.matrix_rank(corr) < len(ids):
        raise PreconditionFailed("SINGULAR_COVARIANCE", "The covariance of the parameters is singular (derived or duplicate parameters): remove the redundant parameters or use PCA charts")
    return {"n_parameters": len(ids), "m_units": int(len(merged)), "max_abs_correlation": float(off.max()), "condition_number": cond, "units_dropped": int(dropped)}, qid


async def recommend(req) -> Outcome:
    param_id, t_from, t_to = req.subject.param_id, req.window.from_.replace(tzinfo=None), req.window.to.replace(tzinfo=None)
    row = (await repo.fetch_parameter(param_id)).row
    if row is None:
        raise ParameterNotFound(param_id)
    kind = "multivariate" if req.subject.param_ids else req.subject.kind
    intent = req.intent
    qid, counts = "q-advisor", None
    ctx: dict[str, Any] = {}
    if kind in ("variable", "attribute"):
        if kind == "attribute":
            loaded = await load_inspections(param_id, t_from, t_to)
            frame = loaded.frame
        else:
            chart = {"PARAM_ID": param_id, "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "SUBGROUP_SECONDS": None}
            loaded = await load_measurements(chart, t_from, t_to)
            frame = loaded.frame
        profile = await executor.run_light(advisor.build_data_profile, frame, intent)
        if kind == "attribute":
            ctx, loaded, qid = await _attribute_context(param_id, t_from, t_to, profile, req)
        else:
            ctx, loaded, qid, _f = await _variable_context(param_id, row, t_from, t_to, profile, req)
        counts = loaded.counts
    elif kind == "events":
        ectx, qid = await _events_context(row, t_from, t_to)
        profile = {"data_kind": "events", "intent": intent, "n_points": ectx["n_events"], "n_min": None, "n_max": None, "n_mode": None, "equal_n": None, "n_streams": None}
        ctx = ectx
    elif kind == "categories":
        cctx, qid = await _categories_context(param_id, t_from, t_to)
        profile = {"data_kind": "categories", "intent": intent, "n_points": cctx["n_categories"], "n_min": None, "n_max": None, "n_mode": None, "equal_n": None, "n_streams": None}
        ctx = cctx
    else:
        mctx, qid = await _multivariate_context(req, t_from, t_to)
        profile = {"data_kind": "multivariate", "intent": intent, "n_points": mctx["m_units"], "n_min": None, "n_max": None, "n_mode": None, "equal_n": None, "n_streams": None}
        ctx = mctx
    for k in ("lag1_autocorr", "mann_kendall_p", "normality_p", "skewness", "expected_count_per_sample"):
        profile.setdefault(k, None)
        profile.setdefault(k + "_reason_code", "NOT_DEFINED_FOR_THIS_DATA_KIND" if profile[k] is None else None)
    # context common to every kind
    ctx.update(is_control_material=_flag(row, "IS_CONTROL_MATERIAL"), is_customer_critical=_flag(row, "IS_CUSTOMER_CRITICAL"), shift_of_interest=req.shift_of_interest, delta=req.delta, alpha=req.alpha,
               intent=intent)
    ctx.setdefault("expected_drift", _flag(row, "EXPECTED_DRIFT"))
    ctx.setdefault("lsl", _num(row.get("LSL")))
    ctx.setdefault("usl", _num(row.get("USL")))
    from app.services import logic as lsvc
    try:
        ctx["msa_status"] = (await lsvc.msa_status(param_id)).data["status"]
    except Exception:           # noqa: BLE001  advice must not break because the gauge badge failed
        ctx["msa_status"] = "unknown"
    charts = (await repo.fetch_charts_of_param(param_id)).frame
    for _, c in charts.iterrows():
        cid = int(c["CHART_ID"])
        fr = (await repo.fetch_limits(cid, _WIDE_FROM, _WIDE_TO)).frame
        if len(fr) and fr["LOCKED_BY"].notna().any():
            ctx["frozen_chart_type"] = str(c["CHART_TYPE"])
            break
    if req.candidate_factors is not None:
        ctx["n_factors"] = len(set(req.candidate_factors))
        ctx["n_known_important"] = len(set(req.known_important_factors or []))
    if intent == "optimise_settings":
        ctx["historical_data"] = bool(req.candidate_factors is None)
    if intent == "qualify_measurement" and kind == "attribute":
        ctx["measurement_kind"] = "attribute"
    merged = {**profile, **ctx}
    if intent in ("detect_small_shift",) or (req.shift_of_interest is not None and req.shift_of_interest < 1.5):
        if merged.get("data_kind") == "variable" and not merged.get("sigma_available", False):
            raise PreconditionFailed("BASELINE_REQUIRED", "No sigma is available yet: collect a baseline first, no recommendation is made", n_points=int(merged.get("n_points", 0)))
    advice = await executor.run_light(advisor.advise, merged)
    public = {k: v for k, v in profile.items()}
    public["context"] = _public({k: v for k, v in ctx.items()})
    return Outcome({"profile": public, **advice}, qid, counts)
