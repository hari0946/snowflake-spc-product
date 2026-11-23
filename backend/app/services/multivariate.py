from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from app import executor
from app.db import repo
from app.errors import InvalidInput, ParameterNotFound
from app.services.basic_stats import _no_subgroups
from app.services.charts import Outcome
from app.services.measurements import load_measurements
from app.spc import multivariate as mv


def _naive(dt: datetime) -> datetime:
    return dt.replace(tzinfo=None) if dt.tzinfo else dt


async def load_vectors(param_ids: list[int], w) -> tuple[pd.DataFrame, int, str]:
    """Readings of the parameters aligned on identical MEASURED_AT. Returns (frame: MEASURED_AT, MEASUREMENT_ID, one column per parameter,
    units dropped because a parameter had no reading at that time, last query id)."""
    if len(set(param_ids)) != len(param_ids):
        raise InvalidInput("param_ids must be distinct")
    merged, total, qid = None, 0, ""
    for pid in param_ids:
        if (await repo.fetch_parameter(pid)).row is None:
            raise ParameterNotFound(pid)
        m = await load_measurements(_no_subgroups(pid), _naive(w.from_), _naive(w.to), None, None)
        qid = m.query_ids[-1]
        f = m.frame[["MEASURED_AT", "MEASUREMENT_ID", "VALUE"]].drop_duplicates("MEASURED_AT").rename(columns={"VALUE": f"v{pid}"})
        if merged is None:
            merged = f.rename(columns={"MEASUREMENT_ID": "UNIT_ID"})
        else:
            merged = merged.merge(f.drop(columns="MEASUREMENT_ID"), on="MEASURED_AT", how="outer")
        total = max(total, len(f))
    union = len(merged)
    merged = merged.dropna().sort_values("MEASURED_AT").reset_index(drop=True)
    return merged, union - len(merged), qid


def _values(f: pd.DataFrame, param_ids) -> np.ndarray:
    return f[[f"v{p}" for p in param_ids]].to_numpy(dtype="float64")


async def _run(fn, *a, **k):
    try:
        return await executor.run_light(fn, *a, **k)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def _contribs(param_ids, d, t2):
    return [{"param_id": p, "d": None if not np.isfinite(x) else float(x), "share": None if not (np.isfinite(x) and t2 > 0) else float(x / t2)}
            for p, x in zip(param_ids, d)]


async def _load_both(req):
    base, drop_b, q = await load_vectors(req.param_ids, req.baseline)
    score, drop_s = None, 0
    if req.score is not None:
        score, drop_s, q = await load_vectors(req.param_ids, req.score)
    return base, score, drop_b + drop_s, q


async def t2_individual(req) -> Outcome:
    base, score, dropped, q = await _load_both(req)
    r = await _run(mv.hotelling_t2_individual_readings, _values(base, req.param_ids),
                   None if score is None else _values(score, req.param_ids), req.alpha, req.cov_method)
    pts = []
    for f, t2s, phase, ucl, cons in ((base, r.t2_baseline, "I", r.ucl_phase1, None),
                                     (score, r.t2_new, "II", r.ucl_phase2, r.contributions_new)):
        if f is None:
            continue
        vals = _values(f, req.param_ids)
        for i in range(len(f)):
            c = cons[i] if cons is not None else mv.t2_contributions(vals[i] - r.mean, r.cov, float(t2s[i]))
            pts.append({"unit_id": int(f["UNIT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i], "values": vals[i].tolist(), "t2": float(t2s[i]),
                        "phase": phase, "ucl": ucl, "signal": bool(t2s[i] > ucl), "contributions": _contribs(req.param_ids, c, float(t2s[i]))})
    return Outcome({"baseline": {"m": r.m, "p": r.p, "mean": r.mean.tolist(), "cov": r.cov.tolist(), "cond_number": r.cond_number,
                                 "ucl_phase1": r.ucl_phase1, "ucl_phase2": r.ucl_phase2, "dropped_units": dropped, "cov_method": r.cov_method},
                    "points": pts}, q)


def _groups(f: pd.DataFrame, param_ids, n: int):
    v = _values(f, param_ids)
    k = len(v) // n
    return [v[i * n:(i + 1) * n] for i in range(k)], [f["MEASURED_AT"].iloc[(i + 1) * n - 1] for i in range(k)]


async def t2_subgroups(req) -> Outcome:
    base, score, dropped, q = await _load_both(req)
    bg, bt = _groups(base, req.param_ids, req.subgroup_size)
    sg, st = ([], []) if score is None else _groups(score, req.param_ids, req.subgroup_size)
    r = await _run(mv.hotelling_t2_subgroups_phase_ii, bg, sg or None, req.alpha, req.target)
    pts, sid = [], 0
    for groups, times, t2s, phase, ucl, cons in ((bg, bt, r.t2_baseline, "I", r.ucl_phase1, None), (sg, st, r.t2_new, "II", r.ucl_phase2, r.contributions_new)):
        for i, g in enumerate(groups):
            sid += 1
            c = cons[i] if cons is not None else [x * len(g) for x in mv.t2_contributions(g.mean(axis=0) - r.grand_mean, r.cov, float(t2s[i]) / len(g))]
            pts.append({"subgroup_id": sid, "t": times[i], "n": len(g), "mean_vec": g.mean(axis=0).tolist(), "t2": float(t2s[i]), "phase": phase,
                        "ucl": ucl, "signal": bool(t2s[i] > ucl), "contributions": _contribs(req.param_ids, c, float(t2s[i]))})
    return Outcome({"baseline": {"m": r.m, "n": r.n, "p": r.p, "df2": r.df2, "ucl_phase1": r.ucl_phase1, "ucl_phase2": r.ucl_phase2,
                                 "cond_number": r.cond_number, "approximate": r.approximate, "dropped_units": dropped}, "points": pts}, q)


def _moments(base: pd.DataFrame, param_ids):
    x = _values(base, param_ids)
    if len(x) < len(param_ids) + 2:
        from app.errors import InsufficientData
        raise InsufficientData(len(x), len(param_ids) + 2)
    return x.mean(axis=0), np.cov(x, rowvar=False, ddof=1)


async def _restarts(req, f: pd.DataFrame):
    """Row indices at which a recorded corrective action restarts the chart (ACTION_RESET_EVENT_TYPES events of the first parameter's machine)."""
    from app import appconfig
    from app.spc.subgroups import normalise_event_type
    if f is None or not len(f):
        return []
    machine = ((await repo.fetch_parameter(req.param_ids[0])).row or {}).get("MACHINE_ID")
    ev = (await repo.fetch_events(machine, f["MEASURED_AT"].iloc[0].to_pydatetime(), f["MEASURED_AT"].iloc[-1].to_pydatetime())).frame
    want = {normalise_event_type(t) for t in (getattr(req, "restart_event_types", None) or appconfig.get_action_reset_event_types())}
    ts = [pd.Timestamp(s) for e, s in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if normalise_event_type(e) in want and pd.notna(s)]
    times = f["MEASURED_AT"].to_numpy()
    return sorted({int(np.searchsorted(times, np.datetime64(t))) for t in ts if f["MEASURED_AT"].iloc[0] <= t <= f["MEASURED_AT"].iloc[-1]})


async def mewma(req) -> Outcome:
    base, score, dropped, q = await _load_both(req)
    mu, cov = _moments(base, req.param_ids)
    f = score if score is not None else base
    r = await _run(mv.mewma, _values(f, req.param_ids), mu, cov, req.lambda_, req.arl0, await _restarts(req, f))
    vals = _values(f, req.param_ids)
    pts = [{"unit_id": int(f["UNIT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i], "values": vals[i].tolist(), "z": r.z[i].tolist(),
            "t2": float(r.t2[i]), "signal": bool(r.signal[i])} for i in range(len(f))]
    return Outcome({"design": {"p": r.p, "lambda_": r.lam, "H": r.H, "arl0": r.arl0, "h_source": r.h_source}, "points": pts, "dropped_units": dropped}, q)


async def mcusum(req) -> Outcome:
    base, score, dropped, q = await _load_both(req)
    mu, cov = _moments(base, req.param_ids)
    f = score if score is not None else base
    r = await _run(mv.mcusum_crosier, _values(f, req.param_ids), mu, cov, req.k, req.arl0, await _restarts(req, f))
    vals = _values(f, req.param_ids)
    pts = [{"unit_id": int(f["UNIT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i], "values": vals[i].tolist(), "c": float(r.c[i]),
            "s": r.s[i].tolist(), "y": float(r.y[i]), "signal": bool(r.signal[i])} for i in range(len(f))]
    return Outcome({"design": {"p": r.p, "k": r.k, "h": r.h, "arl0": r.arl0}, "points": pts, "direction_estimate": r.direction_estimate,
                    "dropped_units": dropped}, q)


async def pca(req) -> Outcome:
    base, score, dropped, q = await _load_both(req)
    f = score if score is not None else base
    model, sc = await _run(mv.pca_charts_t2_and_spe, _values(base, req.param_ids), _values(f, req.param_ids), req.scaling, req.a, req.var_target, req.alpha)
    kept = [req.param_ids[j] for j in model.kept]
    excluded = [req.param_ids[j] for j in model.excluded]
    pts = []
    for i in range(len(f)):
        spe = None if model.spe_ucl is None and model.a == model.p else float(sc["spe"][i])
        pts.append({"unit_id": int(f["UNIT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i], "t2": float(sc["t2"][i]), "spe": spe,
                    "t2_signal": bool(sc["t2"][i] > model.t2_ucl), "spe_signal": bool(model.spe_ucl is not None and sc["spe"][i] > model.spe_ucl),
                    "scores": sc["scores"][i].tolist(), "spe_contrib": [{"param_id": p, "value": float(v)} for p, v in zip(kept, sc["spe_contrib"][i])]})
    return Outcome({"a": model.a, "explained_variance": model.explained_variance, "t2_ucl": model.t2_ucl, "spe_ucl": model.spe_ucl, "m": model.m,
                    "p": model.p, "scaling": model.scaling, "excluded_param_ids": excluded,
                    "warnings": ["ZERO_VARIANCE_PARAMETER_EXCLUDED"] if excluded else [], "points": pts, "dropped_units": dropped}, q)


async def generalized_variance(req) -> Outcome:
    base, dropped, q = await load_vectors(req.param_ids, req.baseline)
    g, times = _groups(base, req.param_ids, req.subgroup_size)
    r = await _run(mv.generalized_variance_chart, g, req.limit_form, req.alpha)
    L = r.limits
    pts = [{"subgroup_id": i + 1, "t": times[i], "n": req.subgroup_size, "det_s": float(d),
            "signals": (["beyond_limit_high"] if d > L.ucl else []) + (["beyond_limit_low"] if d < L.lcl else [])} for i, d in enumerate(r.det_s)]
    return Outcome({"points": pts, "limits": {"cl": L.cl, "ucl": L.ucl, "lcl": L.lcl, "lcl_is_clamped": L.lcl_is_clamped, "det_sigma": L.det_sigma,
                                              "b1": L.b1, "b2": L.b2, "n": L.n, "p": L.p, "limit_form": L.form},
                    "in_control": r.in_control, "dropped_units": dropped}, q)


async def mahalanobis(req) -> Outcome:
    if req.robust:
        raise InvalidInput("robust = true (minimum covariance determinant) is not available yet")
    ref, dropped, q = await load_vectors(req.param_ids, req.reference)
    score, ids = None, [int(i) for i in ref["UNIT_ID"]]
    if isinstance(req.score, list):
        score = np.asarray(req.score, dtype="float64")
        ids += [None] * len(score)
    elif req.score is not None:
        sf, d2, q = await load_vectors(req.param_ids, req.score)
        dropped += d2
        score = _values(sf, req.param_ids)
        ids += [int(i) for i in sf["UNIT_ID"]]
    mom, pts = await _run(mv.mahalanobis_distance, _values(ref, req.param_ids), score, req.alpha, req.cutoff)
    return Outcome({"m": mom["m"], "p": mom["p"], "mean": mom["mean"].tolist(), "cov": mom["cov"].tolist(), "cond_number": mom["cond_number"],
                    "dropped_units": dropped,
                    "points": [{"unit_id": u, "d2": p.d2, "in_reference": p.in_reference, "cutoff": p.cutoff, "cutoff_type": p.cutoff_type,
                                "is_outlier": p.is_outlier} for u, p in zip(ids, pts)]}, q)


async def capability(req) -> Outcome:
    f, dropped, q = await load_vectors(req.param_ids, req.window)
    lsl, usl = [], []
    for pid in req.param_ids:
        row = (await repo.fetch_parameter(pid)).row
        l, u = row.get("LSL"), row.get("USL")
        lsl.append(None if l is None or pd.isna(l) else float(l))
        usl.append(None if u is None or pd.isna(u) else float(u))
    r = await _run(mv.multivariate_capability_mcp, _values(f, req.param_ids), lsl, usl)
    return Outcome({"m": r.m, "p": r.p, "mcp": r.mcp, "mcpm": r.mcpm, "expected_ppm_joint": r.expected_ppm_joint,
                    "per_param": [{"param_id": req.param_ids[d["index"]], "pp": d["pp"], "ppk": d["ppk"]} for d in r.per_param],
                    "method": r.method, "stability_ok": None, "normality_warning": r.normality_warning, "warnings": r.warnings,
                    "dropped_units": dropped}, q)
