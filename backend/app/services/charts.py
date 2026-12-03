"""Chart use-cases: create, Phase I freeze, series. Repository I/O here; maths in app/spc/."""
import json
from dataclasses import dataclass
import contextvars
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app import appconfig, executor
from app.db import repo
from app.errors import SignalNotFound, ChartNotFound, InvalidInspection, MixedStreams, InsufficientData, InvalidInput, ParameterNotFound, PreconditionFailed, UnsupportedChartType, ZeroVariance
from app.models.charts import ChartCreateIn
from app.services.measurements import load_measurements
from app.spc import charts as chart_types
from app.spc import rules
from app.spc.constants import CONSTANTS_VERSION
from app.spc.prepare import PrepareCounts
from app.spc.series import SeriesLimit, assemble_mamr_series, assemble_ewma_pred_series, assemble_lj_series, assemble_trend_series, assemble_zone_series, assemble_mr_series, assemble_residual_series, assemble_s2_series, assemble_series, assemble_spread_series, signal_records, spread_gate

LIMIT_SOURCES = ("phase1", "standard_given", "acceptance")     # the only values of CTRL_LIMITS.LIMIT_SOURCE
LIMIT_SOURCE_BASELINE = "phase1"
_WIDE_FROM = datetime(1900, 1, 1)
_WIDE_TO = datetime(9999, 12, 31)


@dataclass(frozen=True)
class Outcome:
    data: Any
    query_id: str
    counts: PrepareCounts | None = None


def _chart_type(code: str) -> chart_types.ChartType:
    try:
        return chart_types.CHART_TYPES[code]
    except KeyError:
        raise UnsupportedChartType(f"chart_type {code!r} is not supported; expected one of {sorted(chart_types.CHART_TYPES)}")


MOD_PARAMS: contextvars.ContextVar = contextvars.ContextVar("modified_params", default=(0.01, 0.00135))     # (delta, alpha) of a MODIFIED chart, set by the route


async def _chart_or_404(chart_id: int) -> repo.DictResult:
    res = await repo.fetch_chart(chart_id)
    if res.row is None:
        raise ChartNotFound(chart_id)
    if str(res.row.get("CHART_TYPE", "")).upper() == "MODIFIED":          # the modified limits need the specification of the parameter
        prm = (await repo.fetch_parameter(res.row["PARAM_ID"])).row or {}
        res.row["_DELTA"], res.row["_ALPHA"] = MOD_PARAMS.get()
        res.row["_USL"], res.row["_LSL"] = (None if prm.get(k) is None or pd.isna(prm.get(k)) else float(prm[k]) for k in ("USL", "LSL"))
    return res


def _ts(v) -> pd.Timestamp | None:
    return None if v is None or pd.isna(v) else pd.Timestamp(v)


async def create_chart(body: ChartCreateIn) -> Outcome:
    _chart_type(body.chart_type)
    param = await repo.fetch_parameter(body.param_id)
    if param.row is None:
        raise ParameterNotFound(body.param_id)
    warnings = await _create_checks(body, _chart_type(body.chart_type))
    res = await repo.insert_chart(
        param_id=body.param_id, machine_id=body.machine_id, product_id=body.product_id, chart_type=body.chart_type, subgroup_mode=body.subgroup_mode,
        subgroup_size=body.subgroup_size, subgroup_seconds=body.subgroup_seconds, rule_set=body.rule_set,
        baseline_from=body.baseline_from, baseline_to=body.baseline_to, lambda_=body.lambda_,
        ewma_l=body.ewma_l, cusum_k=body.cusum_k, cusum_h=body.cusum_h,
    )
    return Outcome(res.chart_id, res.query_id) if not warnings else Outcome({"chart_id": res.chart_id, "warnings": warnings}, res.query_id)


async def _create_checks(body: ChartCreateIn, ctype) -> list[str]:
    """Stream and subgrouping checks at creation (APP_CONFIG.STREAM_GUARDS, default on): several machines / products in the data and no explicit stream ->
    400 MIXED_STREAMS; an individuals chart (n = 1) although the data carry SUBGROUP_ID groups of n >= 2 -> warning NATURAL_SUBGROUPS_AVAILABLE."""
    if not appconfig.get_flag("STREAM_GUARDS", True):
        return []
    t0, t1 = (body.baseline_from, body.baseline_to) if body.baseline_from is not None else (_WIDE_FROM, _WIDE_TO)
    rows = await repo.fetch_measurements(body.param_id, _naive_dt(t0), _naive_dt(t1), body.machine_id, body.product_id, appconfig.get_app_config().max_rows + 1)
    f = rows.frame
    if len(f) == 0:
        return []
    if (body.machine_id is None and f["MACHINE_ID"].nunique(dropna=True) > 1) or (body.product_id is None and f["PRODUCT_ID"].nunique(dropna=True) > 1):
        raise MixedStreams("The data hold more than one machine / product: choose the stream with machine_id / product_id, or use a between / within or short-run chart")
    warnings = []
    if ctype.individuals and "SUBGROUP_ID" in f and f["SUBGROUP_ID"].notna().any() and int(f["SUBGROUP_ID"].dropna().value_counts().max()) >= 2:
        warnings.append("NATURAL_SUBGROUPS_AVAILABLE")
    return warnings


def _naive_dt(t) -> datetime:
    t = pd.Timestamp(t)
    return (t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t).to_pydatetime()


def _span(chart) -> int:
    w = chart.get("SUBGROUP_SIZE")
    if w is None or pd.isna(w) or int(w) != w or int(w) < 2:
        raise InvalidInput("A moving-average (MAMR) chart needs SUBGROUP_SIZE = the span w, an integer >= 2")
    if int(w) > appconfig.get_mamr_max_span():
        raise InvalidInput(f"The moving-average span w = {int(w)} is above the configured maximum {appconfig.get_mamr_max_span()} (APP_CONFIG.MAMR_MAX_SPAN)")
    return int(w)


def _method_args(ctype, sigma_method: str | None, chart=None) -> tuple:
    """Extra argument for ctype.limits_for: the chosen sigma method (the first listed is the default). A chart type with no
    selectable methods rejects one."""
    if ctype.modified:
        if sigma_method is not None:
            raise InvalidInput(f"sigma_method is not available for chart type {ctype.code}")
        return ((chart or {}).get("_USL"), (chart or {}).get("_LSL"), (chart or {}).get("_DELTA", 0.01), (chart or {}).get("_ALPHA", 0.00135))
    if ctype.uses_span:
        if sigma_method is not None:
            raise InvalidInput(f"sigma_method is not available for chart type {ctype.code}")
        return (_span(chart),)
    if not ctype.sigma_methods:
        if sigma_method is not None:
            raise InvalidInput(f"sigma_method is not available for chart type {ctype.code}")
        return ()
    method = sigma_method or ctype.sigma_methods[0]
    if method not in ctype.sigma_methods:
        raise InvalidInput(f"sigma_method must be one of {list(ctype.sigma_methods)}, got {method!r}")
    return (method,)


def _rule_plan(chart, ctype, custom):
    """The chart's rule set, except that I_OVERALL runs only 'beyond_limit' (zone and run rules assume independence)."""
    if ctype.overall_limits or ctype.modified:
        return rules.CUSTOM, [{"rule_code": "beyond_limit", "enabled": True, "params": None}]
    return chart["RULE_SET"], custom


def _single_stream(ctype, frame) -> None:
    """An individuals chart plots one stream: readings of more than one (MACHINE_ID, PRODUCT_ID) pair are rejected."""
    if (ctype.individuals or ctype.uses_span or ctype.trend or ctype.residual or ctype.single_stream) and len(frame):
        pairs = frame[["MACHINE_ID", "PRODUCT_ID"]].astype(object).where(frame[["MACHINE_ID", "PRODUCT_ID"]].notna(), None)
        if len(pairs.drop_duplicates()) > 1:
            raise MixedStreams("The window holds readings of more than one machine / product stream; an individuals chart "
                               "plots a single stream")


@dataclass
class Baseline:
    chart: Any
    ctype: Any
    lim: Any
    m: Any
    pts: Any
    b_from: Any
    b_to: Any


async def compute_baseline_limits(chart_id: int, sigma_method: str | None = None, baseline: tuple | None = None) -> Baseline:
    """Phase I: the candidate limits of the chart's baseline (nothing is stored). `baseline` = (from, to) overrides the chart's window (limit revisions)."""
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if baseline is not None:
        b_from, b_to = _ts(baseline[0]), _ts(baseline[1])
    if b_from is None or b_to is None:
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")

    if ctype.ccc:
        from app.spc.charts_attribute import cumulative_count_of_conforming_ccc_chart as _ccc
        ev, counts, _times, _f, _w = await _ccc_counts(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        cc = [c for c in counts if c is not None]
        if not cc:
            raise InsufficientData(len(ev), 2)
        r = _ccc(cc)                                                         # N_bar = 0 -> 422 ZERO_VARIANCE
        lim = chart_types.LimitResult(r.nbar, r.ucl, r.lcl, float(np.sqrt(r.nbar * (r.nbar + 1))), "ccc_geometric", len(cc))
        m = type("M", (), {"counts": None, "measurements_query_id": "q-events"})()
        pts = None
    elif ctype.d_chart:
        from app.spc.charts_attribute import demerit_d_chart as _dc
        await _assert_weights_not_split(chart, b_from, b_to)
        f, counts, weights, _q = await _demerit_inputs(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        if len(f) == 0:
            raise InsufficientData(0, 1)
        n_ = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        r = _dc(weights, counts, n_, baseline_counts=counts, baseline_units=n_)       # u_D = 0 -> 422 ZERO_VARIANCE
        half = 3.0 * float(np.sqrt(r.var_sum / n_.mean()))
        lim = chart_types.LimitResult(r.center, r.center + half, max(0.0, r.center - half), float(np.sqrt(r.var_sum)), "demerit_poisson", len(f))
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        pts = None
    elif ctype.t_chart:
        from app.spc.charts_attribute import t_chart as _tc
        ev, gaps, _secs = await _g_events(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), continuous=True)
        gg = [g for g in gaps if g is not None]
        if len(gg) < 2:
            raise InsufficientData(len(gg), 2)
        r = _tc(gg)                                                         # sigma_y = 0 -> 422 ZERO_VARIANCE
        lim = chart_types.LimitResult(r.cl_y, r.ucl_y, r.lcl_y, r.sigma_y, "t_transform_mr", len(gg))
        m = type("M", (), {"counts": None, "measurements_query_id": "q-events"})()
        pts = None
    elif ctype.g_chart:
        from app.spc.charts_attribute import g_chart as _gc, g_limits
        ev, gaps, _secs = await _g_events(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        gg = [g for g in gaps if g is not None]
        if not gg:
            raise InsufficientData(len(ev), 2)
        r = _gc(gg)                                                         # g_bar = 0 -> 422 ZERO_VARIANCE
        lim = chart_types.LimitResult(r.cl, r.ucl, r.lcl, float(np.sqrt(r.gbar * (r.gbar + 1))), "geometric", len(gg))
        m = type("M", (), {"counts": None, "measurements_query_id": "q-events"})()
        pts = None
    elif ctype.zattr:
        from app.spc.charts_attribute import standardized_p_or_u_chart_z_chart as _zc
        kind = "p" if ctype.zattr == "P" else "c"
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), kind)
        if len(f) == 0:
            raise InsufficientData(0, 1)
        xb, nb = f["DEFECTIVES" if ctype.zattr == "P" else "DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        r = _zc(ctype.zattr, xb, nb)                                          # p_bar = 0 / 1 or u_bar = 0 -> 422 ZERO_VARIANCE
        se = float(np.sqrt(r.center_raw * (1 - r.center_raw) / nb.mean())) if ctype.zattr == "P" else float(np.sqrt(r.center_raw / nb.mean()))
        sig = float(np.sqrt(r.center_raw * (1 - r.center_raw))) if ctype.zattr == "P" else float(np.sqrt(r.center_raw))
        lim = chart_types.LimitResult(r.center_raw, r.center_raw + 3 * se, max(0.0, r.center_raw - 3 * se), sig,
                                      "binomial" if ctype.zattr == "P" else "poisson", len(f))
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        pts = None
    elif ctype.laney:
        from app.spc.charts_attribute import laney_pp_and_up as _lp
        kind = "p" if ctype.laney == "P" else "c"
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), kind)
        if len(f) == 0:
            raise InsufficientData(0, 1)
        xb, nb = f["DEFECTIVES" if ctype.laney == "P" else "DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        r = _lp(ctype.laney, xb, nb)                                          # centre 0 / 1 or sigma_z = 0 -> 422 ZERO_VARIANCE
        se = float(np.sqrt(r.center * (1 - r.center) / nb.mean())) if ctype.laney == "P" else float(np.sqrt(r.center / nb.mean()))
        half = 3.0 * r.sigma_z * se
        lim = chart_types.LimitResult(r.center, min(1.0, r.center + half) if ctype.laney == "P" else r.center + half,
                                      max(0.0, r.center - half), r.sigma_z, "laney", len(f))
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        pts = None
    elif ctype.u_chart:
        from app.spc.charts_attribute import u_chart as _uc
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), "c")
        if len(f) == 0:
            raise InsufficientData(0, 1)
        cb, ub = f["DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        r = _uc(cb, ub, baseline=(cb, ub))                                    # u_bar = 0 -> 422 ZERO_VARIANCE
        half = 3.0 * float(np.sqrt(r.ubar / ub.mean()))
        lim = chart_types.LimitResult(r.ubar, r.ubar + half, max(0.0, r.ubar - half), float(np.sqrt(r.ubar)), "poisson", len(f))
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        pts = None
    elif ctype.c_chart:
        from app.spc.charts_attribute import c_chart as _cc, constant_units
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), "c")
        if len(f) == 0:
            raise InsufficientData(0, 1)
        constant_units(f["SAMPLE_SIZE"].to_numpy(dtype="float64"))
        r = _cc(f["DEFECTS"].to_numpy(dtype="float64"))
        lim = chart_types.LimitResult(r.cl, r.ucl, r.lcl, float(np.sqrt(r.cbar)), "poisson", len(f))
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        pts = None
    elif ctype.np_chart:
        from app.spc.charts_attribute import np_chart as _npc
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        if len(f) == 0:
            raise InsufficientData(0, 1)
        r = _npc(f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64"))
        lim = chart_types.LimitResult(r.cl, r.ucl, r.lcl, float(np.sqrt(r.n * r.pbar * (1 - r.pbar))), "binomial", len(f))
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        pts = None
    elif ctype.p_chart:
        from app.spc.charts_attribute import p_chart as _pc, pbar_of
        f, _q = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        d_, n_ = f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
        if len(f) == 0:
            raise InsufficientData(0, 1)
        r = _pc(d_, n_, baseline=(d_, n_))                                   # p_bar = 0 or 1 -> 422 ZERO_VARIANCE
        mean_n = float(n_.mean())
        half = 3.0 * float(np.sqrt(r.pbar * (1 - r.pbar) / mean_n))
        lim = chart_types.LimitResult(r.pbar, min(1.0, r.pbar + half), max(0.0, r.pbar - half),
                                      float(np.sqrt(r.pbar * (1 - r.pbar))), "binomial", len(f))
        m = type("M", (), {"counts": None, "measurements_query_id": _q})()
        pts = None
    elif ctype.ewma_pred:
        from app.spc.charts_time_weighted import ewma_prediction_chart
        lam = _pred_lambda(chart)
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        _single_stream(ctype, m.frame)
        pr = await executor.run_light(ewma_prediction_chart, ctype.plot_points(m.frame).values, lam)      # < 30 readings -> 422
        lim = chart_types.LimitResult(0.0, pr.ucl, pr.lcl, pr.sigma_e, "ewma_pred", len(m.frame))
        pts = None
    elif ctype.cusum:
        k_, h_ = _cusum_design(chart)
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        _single_stream(ctype, m.frame)
        mu0, b, _src = await _ewma_baseline_and_mu0(chart, ctype, m.frame)
        lim = chart_types.LimitResult(mu0, mu0 + h_ * b.sigma, mu0 - h_ * b.sigma, b.sigma, b.sigma_method.replace("ewma_", "cusum_"), b.n)
        pts = None
    elif ctype.ewma:
        lam, L = _ewma_design(chart)
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        _single_stream(ctype, m.frame)
        mu0, b, _src = await _ewma_baseline_and_mu0(chart, ctype, m.frame)
        half = L * b.sigma * float(np.sqrt(lam / (2.0 - lam)))           # the steady-state half width; the series uses the exact ones
        lim = chart_types.LimitResult(mu0, mu0 + half, mu0 - half, b.sigma, b.sigma_method, b.n)
        pts = None
    elif ctype.zmr:
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        est, _ = await _zmr_estimates(chart, ctype, m.frame)
        usable = [e for e in est.values() if e.evaluable]
        if not usable:
            raise InsufficientData(max((e.n for e in est.values()), default=0), 5)
        method = "zmr_historical" if appconfig.get_zmr_historical() else "zmr_by_product"
        lim = chart_types.LimitResult(0.0, 3.0, -3.0, 1.0, method, int(sum(e.n for e in usable)))
        pts = None
    elif ctype.residual:
        from app.spc.charts_variables import residual_chart_for_slow_moving_data
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        _single_stream(ctype, m.frame)
        pts = ctype.plot_points(m.frame)
        fit = await executor.run_light(residual_chart_for_slow_moving_data, pts.values)
        if not fit.stationary:
            raise PreconditionFailed(
                "MODEL_NOT_SUITABLE",
                "The readings are not stationary (|phi| >= 0.95 or a significant trend): use the trend chart (TREND) instead",
                advice="TREND", phi=fit.phi, trend_significant=fit.trend_significant)
        lim = chart_types.LimitResult(0.0, fit.ucl, fit.lcl, fit.sigma_e, "ar1_residual", fit.n)
    elif ctype.trend:
        from app.spc.charts_variables import trend_regression_chart
        m, pts, ti = await _trend_load(chart, ctype, b_from.to_pydatetime(), b_to.to_pydatetime())
        fit = await executor.run_light(trend_regression_chart, ti, pts.values)
        centre = fit.intercept + fit.slope * ti[-1]            # the fitted value at the end of the baseline
        lim = chart_types.LimitResult(centre, centre + 3.0 * fit.sigma, centre - 3.0 * fit.sigma, fit.sigma,
                                      fit.sigma_method, fit.n)
    else:
        m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        _single_stream(ctype, m.frame)
        pts = ctype.plot_points(m.frame)
        lim = await executor.run_light(ctype.limits_for, pts, *_method_args(ctype, sigma_method, chart))  # InsufficientData / ZeroVariance -> 422

    return Baseline(chart, ctype, lim, m, pts, b_from, b_to)


async def freeze_limits(chart_id: int, locked_by: str, sigma_method: str | None = None, guard=None) -> Outcome:
    """Phase I -> frozen. `guard(baseline)` (async) may refuse the freeze (409) before the row is written."""
    chart = (await _chart_or_404(chart_id)).row
    if _ts(chart.get("BASELINE_FROM")) is None or _ts(chart.get("BASELINE_TO")) is None:
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    existing = await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)
    if existing.frame["VALID_TO"].isna().any():
        raise PreconditionFailed("LIMITS_ALREADY_FROZEN", "This chart already has an open-ended frozen limit row")
    bl = await compute_baseline_limits(chart_id, sigma_method)
    if guard is not None:
        await guard(bl)
    return await store_limits(chart_id, bl, locked_by)


async def store_limits(chart_id: int, bl: Baseline, locked_by: str, limit_source: str = LIMIT_SOURCE_BASELINE, valid_from: datetime | None = None) -> Outcome:
    if limit_source not in LIMIT_SOURCES:
        raise ValueError(f"LIMIT_SOURCE must be one of {LIMIT_SOURCES}, got {limit_source!r}")
    lim, m, b_from, b_to = bl.lim, bl.m, bl.b_from, bl.b_to
    res = await repo.insert_limits(
        chart_id=chart_id, cl=lim.cl, ucl=lim.ucl, lcl=lim.lcl, sigma=lim.sigma, sigma_method=lim.sigma_method,
        n_points=lim.n_points, limit_source=limit_source, valid_from=valid_from or b_to.to_pydatetime(), valid_to=None,
        locked_by=locked_by, locked_at=datetime.now(timezone.utc), constants_version=CONSTANTS_VERSION,
        source_query_id=m.measurements_query_id, baseline_from=b_from.to_pydatetime(), baseline_to=b_to.to_pydatetime(),
        only_if_none_open=(limit_source == LIMIT_SOURCE_BASELINE and valid_from is None),
    )
    if res.limit_id is None:                         # a concurrent freeze got there first
        raise PreconditionFailed("LIMITS_ALREADY_FROZEN", "This chart already has an open-ended frozen limit row")
    row = (await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)).frame
    stored = row[row["LIMIT_ID"] == res.limit_id]
    return Outcome(stored.iloc[0].astype(object).where(stored.iloc[0].notna(), None).to_dict(), res.query_id, m.counts)


def check_limit_versions(recs: list[dict]) -> None:
    """The frozen rows of a chart are consecutive versions: each starts exactly where the previous one ended and only the last may be open-ended.
    An overlap or a gap raises 409 LIMITS_VERSION_CONFLICT (a point would have two sets of limits, or none)."""
    rows = sorted(recs, key=lambda r: (pd.Timestamp(r["VALID_FROM"]), int(r["LIMIT_ID"]) if r.get("LIMIT_ID") is not None else 0))
    for a, b in zip(rows, rows[1:]):
        a_to = a.get("VALID_TO")
        if a_to is None or pd.isna(a_to):
            raise PreconditionFailed("LIMITS_VERSION_CONFLICT", f"limit row {a.get('LIMIT_ID')} is open-ended but limit row {b.get('LIMIT_ID')} starts later: the versions overlap",
                                     limit_ids=[a.get("LIMIT_ID"), b.get("LIMIT_ID")])
        a_to, b_from = pd.Timestamp(a_to), pd.Timestamp(b["VALID_FROM"])
        if b_from < a_to:
            raise PreconditionFailed("LIMITS_VERSION_CONFLICT", f"limit rows {a.get('LIMIT_ID')} and {b.get('LIMIT_ID')} overlap in time",
                                     limit_ids=[a.get("LIMIT_ID"), b.get("LIMIT_ID")])
        if b_from > a_to:
            raise PreconditionFailed("LIMITS_VERSION_CONFLICT", f"there is a gap between limit rows {a.get('LIMIT_ID')} and {b.get('LIMIT_ID')}",
                                     limit_ids=[a.get("LIMIT_ID"), b.get("LIMIT_ID")])


async def _frozen_limits(chart, ctype, lrows) -> list[SeriesLimit]:
    """SeriesLimit per CTRL_LIMITS row. A row whose sigma is a within sigma (pooled) scales each point by its n; a row stored
    as sigma_xbar (sbar) is scaled the same way from the baseline's subgroup size, so later subgroups of another size get
    their own limits."""
    recs = lrows.frame.astype(object).where(lrows.frame.notna(), None).to_dict("records")
    check_limit_versions(recs)
    # Phase II reads the baseline window stored on the frozen row itself (the chart's own window only for rows frozen before it was stored)
    own = [(_ts(r.get("BASELINE_FROM")), _ts(r.get("BASELINE_TO"))) for r in recs if r.get("BASELINE_FROM") is not None and r.get("BASELINE_TO") is not None and not pd.isna(r.get("BASELINE_FROM"))]
    base_win = own[-1] if own else (_ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO")))
    n_ref = None
    if any(r["SIGMA_METHOD"] in ctype.reference_n_methods for r in recs):
        b_from, b_to = base_win
        if b_from is not None and b_to is not None:
            bp = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
            n_ref = int(bp.n[0]) if bp.n is not None and len(bp.n) else None
    base_rbar = None
    if ctype.range_flag and any(r["SIGMA_METHOD"] == "midrange_between" for r in recs):
        # a 'between' row stores s(M), not R_bar: take R_bar from the baseline subgroups
        b_from, b_to = base_win
        if b_from is not None and b_to is not None:
            bp = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
            base_rbar = float(np.mean(bp.r)) if bp.r is not None and len(bp.r) else None
    out = []
    for r in recs:
        pooled = r["SIGMA_METHOD"] in ctype.per_point_methods
        by_ref = r["SIGMA_METHOD"] in ctype.reference_n_methods and n_ref is not None
        out.append(SeriesLimit(
            int(r["LIMIT_ID"]), r["CL"], r["UCL"], r["LCL"], r["SIGMA"], r["SIGMA_METHOD"], False, _ts(r["VALID_FROM"]),
            _ts(r["VALID_TO"]), r.get("LIMIT_SOURCE"),
            ctype.trial_below_k is not None and r.get("N_POINTS") is not None and r["N_POINTS"] < ctype.trial_below_k,
            pooled or by_ref, n_ref if by_ref else None, range_basis=ctype.range_basis,
            rbar=base_rbar if r["SIGMA_METHOD"] == "midrange_between" else None))
    return out


async def _inadequate_resolution(chart, ctype, pts) -> bool:
    """Gauge-resolution check on the baseline subgroups' ranges (the window's own when the chart has no baseline)."""
    from app.spc.charts_variables import inadequate_resolution
    base = pts
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is not None and b_to is not None:
        base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
    return inadequate_resolution(base.r.tolist()) if base.r is not None else False


async def _build_mr_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    """The moving-range chart of an individuals chart. CL = MR_bar: sigma * d2(2) of a frozen 'mr' row, otherwise the mean
    moving range of the baseline readings (median_mr and overall rows do not store it); trial MR_bar from the window.
    Excluded readings are left out, so each MR bridges the gap."""
    from app.spc import constants
    m = await load_measurements(chart, t_from, t_to)
    _single_stream(ctype, m.frame)
    pts = ctype.plot_points(m.frame)
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    mrbars: list[float | None] = []
    base_mr = None
    for l in limits:
        if l.sigma_method in ("mr", "three_way") and l.sigma:
            mrbars.append(l.sigma * constants.d2(2))
            continue
        if base_mr is None:
            b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
            bv = pts.values
            if b_from is not None and b_to is not None:
                bv = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame).values
            base_mr = float(np.mean(np.abs(np.diff(bv)))) if len(bv) >= 2 else 0.0
        mrbars.append(base_mr)
    if not limits and len(pts.values) >= 2:        # no frozen row: trial MR chart from the window, no signals
        mb = float(np.mean(np.abs(np.diff(pts.values))))
        limits, mrbars = [SeriesLimit(None, 0.0, 0.0, 0.0, 0.0, "mr", True, None, None)], [mb]
    breaks = []
    if len(m.frame):
        from app.spc.subgroups import is_break_event
        ev = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        breaks = [pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if is_break_event(e) and pd.notna(st)]
    if len(pts.values) >= 2:
        points, rows, in_control = await executor.run_light(
            assemble_mr_series, pts.point_ids, pts.times, pts.values, limits, mrbars, appconfig.get_limit_comparison(), breaks)
    else:
        points, rows, in_control = [], [], True
    return Outcome({"chart_type": ctype.code, "points": points, "limits": rows, "in_control": in_control, "warnings": []},
                   lrows.query_id, m.counts)


async def _baseline_three_way(chart, ctype, pts):
    """The three-way components from the chart's baseline subgroups (the window's own when no baseline is set)."""
    from app.spc.charts_variables import three_way_chart_between_and_within as tw
    base = pts
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is not None and b_to is not None:
        base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
    return await executor.run_light(tw, base.values, base.r, base.s, base.n)


async def _build_within_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    """Panel 3 of the three-way chart: the within-subgroup spread (R chart for equal n of 2..8, S chart above 8 or for
    unequal n with the pooled sigma). sigma_w comes from the baseline subgroups; the frozen means rows give the validity."""
    m = await load_measurements(chart, t_from, t_to)
    pts = ctype.plot_points(m.frame)
    ctype.check(pts)
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    frozen = await _frozen_limits(chart, ctype, lrows)
    try:
        tw = await _baseline_three_way(chart, ctype, pts)
    except (InsufficientData, ZeroVariance):
        tw = None
    kind = "range" if (tw is not None and tw.within_method == "rbar") else "s"
    limits: list[SeriesLimit] = []
    if tw is not None:
        for l in (frozen or [SeriesLimit(None, 0.0, 0.0, 0.0, 0.0, "three_way", True, None, None)]):
            limits.append(SeriesLimit(l.limit_id, l.cl, l.ucl, l.lcl, tw.sigma_within, l.sigma_method, l.is_trial, l.valid_from,
                                      l.valid_to, l.source, l.baseline_is_trial, rbar=tw.rbar if kind == "range" else None))
    spread = pts.r if kind == "range" else pts.s
    if len(pts.values):
        points, rows, in_control = await executor.run_light(
            assemble_spread_series, pts.point_ids, pts.subgroup_ids, pts.times, spread, pts.n, limits,
            appconfig.get_limit_comparison(), kind)
    else:
        points, rows, in_control = [], [], True
    return Outcome({"chart_type": ctype.code, "panel": "within", "points": points, "limits": rows, "in_control": in_control,
                    "warnings": [] if tw is None or not tw.approximate else ["APPROXIMATE_UNEQUAL_N"],
                    "reason_code": "SIGMA_W_UNAVAILABLE" if tw is None else None}, lrows.query_id, m.counts)


async def variance_components(chart_id: int) -> Outcome:
    """GET /charts/{id}/variance-components: sigma_within, sigma_between, sigma_bw, pct_between of the baseline subgroups."""
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    if not ctype.three_way:
        raise InvalidInput(f"variance components are available for THREE_WAY charts only, not {ctype.code}")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is None or b_to is None:
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    pts = ctype.plot_points(m.frame)
    ctype.check(pts)
    tw = await _baseline_three_way(chart, ctype, pts)
    return Outcome(tw, m.query_ids[-1], m.counts)


async def build_spread_series(chart_id: int, t_from: datetime, t_to: datetime, panel: str = "spread") -> Outcome:
    """GET /series?panel=spread: the R chart of an XBAR_R chart or the S chart of an XBAR_S chart, from the same frozen limit row."""
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    if ctype.zmr:
        if panel != "spread":
            raise InvalidInput("a ZMR chart has the panels main and spread (the MR chart of Z)")
        return await _build_zmr_mr_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.three_way:
        if panel == "mr_of_means":
            out = await _build_mr_series(chart, ctype, chart_id, t_from, t_to)
            out.data["panel"] = "mr_of_means"
            return out
        if panel == "within":
            return await _build_within_series(chart, ctype, chart_id, t_from, t_to)
        raise InvalidInput("a THREE_WAY chart has the panels main, mr_of_means and within")
    if panel != "spread":
        raise InvalidInput(f"panel={panel} is available for THREE_WAY charts only, not {ctype.code}")
    if ctype.individuals:
        return await _build_mr_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.spread_gate not in ("range", "s"):
        raise InvalidInput(f"panel=spread (the R / S / MR chart) is available for XBAR_R, XBAR_S, I_MR and I_OVERALL charts only, "
                           f"not {ctype.code}")
    m = await load_measurements(chart, t_from, t_to)
    pts = ctype.plot_points(m.frame)
    ctype.check(pts)                        # n = 1 -> 400, unequal sizes -> 409
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    if not limits:                          # no frozen row: trial R chart from the window, no signals
        try:
            tl = await executor.run_light(ctype.limits_for, pts)
            ref = tl.sigma_method in ctype.reference_n_methods
            limits = [SeriesLimit(None, tl.cl, tl.ucl, tl.lcl, tl.sigma, tl.sigma_method, True, None, None, None, False,
                                  tl.sigma_method in ctype.per_point_methods or ref, int(pts.n[0]) if ref else None,
                                  range_basis=ctype.range_basis)]
        except (InsufficientData, ZeroVariance):
            pass
    spread = pts.r if ctype.spread_gate == "range" else pts.s
    if len(pts.values):
        points, rows, in_control = await executor.run_light(
            assemble_spread_series, pts.point_ids, pts.subgroup_ids, pts.times, spread, pts.n, limits,
            appconfig.get_limit_comparison(), ctype.spread_gate)
    else:
        points, rows, in_control = [], [], True
    warnings = ["INADEQUATE_RESOLUTION"] if (ctype.spread_gate == "range" and len(pts.values)
                                              and await _inadequate_resolution(chart, ctype, pts)) else []
    return Outcome({"chart_type": ctype.code, "points": points, "limits": rows, "in_control": in_control,
                    "warnings": warnings, "n_skipped": int(np.sum(np.asarray(pts.n) < 2)) if len(pts.values) else 0}, lrows.query_id, m.counts)


async def _trend_load(chart, ctype, lo: datetime, hi: datetime):
    """Readings of [lo, hi) with their t_index: the 1-based count of readings since the last tool_change event of the machine."""
    from app.spc.charts_variables import parts_since_reset
    from app.spc.subgroups import is_break_event, normalise_event_type
    m = await load_measurements(chart, lo, hi)
    _single_stream(ctype, m.frame)
    pts = ctype.plot_points(m.frame)
    resets = []
    if len(m.frame):
        events = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], lo, hi)).frame
        resets = [pd.Timestamp(st) for e, st in zip(events["EVENT_TYPE"], events["STARTED_AT"])
                  if normalise_event_type(e) == "tool_change" and pd.notna(st)]
    return m, pts, parts_since_reset(pts.times, resets)


async def _trend_fit_and_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, custom=None):
    """Fit the OLS line on the baseline readings (t_index counted from the baseline start so the series continues the same
    count), then assemble the plotted points of [t_from, t_to). Returns a dict."""
    from app.spc.charts_variables import trend_regression_chart
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    has_base = b_from is not None and b_to is not None
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    m, pts, ti = await _trend_load(chart, ctype, lo, t_to)
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    mask = ((times >= b_from) & (times < b_to)).to_numpy() if has_base else (times >= pd.Timestamp(t_from)).to_numpy()
    tia = np.asarray(ti)
    fit = await executor.run_light(trend_regression_chart, tia[mask], pts.values[mask])          # 422 on bad baselines
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen:
        limits = [SeriesLimit(None, 0.0, 0.0, 0.0, fit.sigma, fit.sigma_method, True, None, None)]
    if chart["RULE_SET"] == rules.CUSTOM and frozen:
        cr = await repo.fetch_chart_rules(chart_id)
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
    points = await executor.run_light(
        assemble_trend_series, pts.point_ids, pts.times, pts.values, tia, fit.intercept, fit.slope, limits,
        chart["RULE_SET"], chart["CHART_TYPE"], custom, appconfig.get_limit_comparison())
    keep = (times >= pd.Timestamp(t_from)).to_numpy()
    points = [p for p, k in zip(points, keep) if k]
    return {"fit": fit, "points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            "last_t": int(tia[-1]) if len(tia) else 0, "fit_t_max": int(tia[mask].max()) if mask.any() else 0}


async def _build_trend_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    from app.spc.charts_variables import projected_spec_crossing
    tp = await _trend_fit_and_points(chart, ctype, chart_id, t_from, t_to)
    fit = tp["fit"]
    prm = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    num = lambda v: None if v is None or pd.isna(v) else float(v)
    t_idx, lim = projected_spec_crossing(fit.intercept, fit.slope, num(prm.get("LSL")), num(prm.get("USL")))
    warnings = []
    if not fit.slope_significant:
        warnings.append("SLOPE_NOT_SIGNIFICANT")        # |b| / se(b) < 2: an ordinary I chart is enough
    if fit.residual_pattern:
        warnings.append("RESIDUAL_PATTERN")             # runs test on the residuals fails: wear may not be linear
    return Outcome({"points": tp["points"], "limits": tp["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": warnings, "ratio": None, "normality_warning": None,
                    "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None,
                    "model": {"intercept": fit.intercept, "slope": fit.slope, "s_e": fit.s_e, "n": fit.n,
                              "r_squared": fit.r_squared},
                    "crossing": {"t_index": t_idx, "limit": lim,
                                 "extrapolation_warning": bool(t_idx is not None and t_idx > appconfig.get_trend_extrapolation_multiple() * max(1, tp["fit_t_max"]))}},
                   tp["qid"], tp["counts"])


async def _residual_fit_and_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, custom=None):
    """Fit x_t = c + phi x_(t-1) on the baseline readings (409 MODEL_NOT_SUITABLE when it is not stationary), then assemble the
    residual points of [t_from, t_to); the readings before t_from (from the baseline start) supply the first prediction."""
    from app.spc.charts_variables import irregular_sampling, residual_chart_for_slow_moving_data
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    has_base = b_from is not None and b_to is not None
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    m = await load_measurements(chart, lo, t_to)
    _single_stream(ctype, m.frame)
    pts = ctype.plot_points(m.frame)
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    mask = ((times >= b_from) & (times < b_to)).to_numpy() if has_base else (times >= pd.Timestamp(t_from)).to_numpy()
    fit = await executor.run_light(residual_chart_for_slow_moving_data, pts.values[mask])        # < 30 readings -> 422
    if not fit.stationary:
        raise PreconditionFailed(
            "MODEL_NOT_SUITABLE",
            "The readings are not stationary (|phi| >= 0.95 or a significant trend): use the trend chart (TREND) instead",
            advice="TREND", phi=fit.phi, trend_significant=fit.trend_significant)
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen:
        limits = [SeriesLimit(None, 0.0, fit.ucl, fit.lcl, fit.sigma_e, "ar1_residual", True, None, None)]
    if chart["RULE_SET"] == rules.CUSTOM and frozen:
        cr = await repo.fetch_chart_rules(chart_id)
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
    points = await executor.run_light(
        assemble_residual_series, pts.point_ids, pts.times, pts.values, fit.phi, fit.c, limits, chart["RULE_SET"],
        chart["CHART_TYPE"], custom, appconfig.get_limit_comparison())
    keep = (times >= pd.Timestamp(t_from)).to_numpy()
    points = [p for p, k in zip(points, keep) if k]
    irregular = await executor.run_light(irregular_sampling, pts.times[mask])
    return {"fit": fit, "points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            "irregular": irregular}


async def _build_residual_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    rp = await _residual_fit_and_points(chart, ctype, chart_id, t_from, t_to)
    fit = rp["fit"]
    return Outcome({"points": rp["points"], "limits": rp["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": ["IRREGULAR_SAMPLING"] if rp["irregular"] else [], "ratio": None,
                    "normality_warning": None, "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None,
                    "model": {"phi": fit.phi, "c": fit.c, "sigma_e": fit.sigma_e, "n": fit.n,
                              "residual_mean": fit.residual_mean, "residual_r1": fit.residual_r1,
                              "stationary": fit.stationary}, "crossing": None}, rp["qid"], rp["counts"])


def _estimate_rows(estimates) -> list[dict]:
    return [{"product_id": e.product_id, "target": e.target, "sigma": e.sigma, "n": e.n, "sigma_source": e.sigma_source}
            for e in estimates.values()]


async def _zmr_estimates(chart, ctype, window_frame):
    """Per-product T_p and sigma_p from the chart's baseline readings (the window's own when no baseline), with the
    APP_CONFIG historical values replacing them."""
    from app.spc.charts_variables import product_estimates
    base = window_frame
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is not None and b_to is not None:
        base = (await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame
    vals = ctype.plot_points(base).values
    prods = base.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable")["PRODUCT_ID"].tolist() if len(base) else []
    return await executor.run_light(product_estimates, vals, prods, appconfig.get_zmr_historical()), len(base)


async def _zmr_context(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, custom=None):
    from app.spc.charts_variables import short_run_chart_z_mr
    m = await load_measurements(chart, t_from, t_to)
    pts = ctype.plot_points(m.frame)
    est, _ = await _zmr_estimates(chart, ctype, m.frame)
    products = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable")["PRODUCT_ID"].tolist() if len(m.frame) else []
    zr = await executor.run_light(short_run_chart_z_mr, pts.values, products, est)
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen:                                  # the Z limits are fixed (0, +/-3): shown as trial until frozen
        limits = [SeriesLimit(None, 0.0, 3.0, -3.0, 1.0, "zmr_by_product", True, None, None)]
    if chart["RULE_SET"] == rules.CUSTOM and frozen:
        cr = await repo.fetch_chart_rules(chart_id)
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
    return {"pts": pts, "products": products, "zr": zr, "est": est, "limits": limits, "frozen": frozen, "custom": custom,
            "qid": lrows.query_id, "counts": m.counts}


async def _build_zmr_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    from app.spc.series import assemble_zmr_series
    c = await _zmr_context(chart, ctype, chart_id, t_from, t_to)
    pts = c["pts"]
    points = await executor.run_light(assemble_zmr_series, pts.point_ids, pts.times, pts.values, c["products"], c["zr"],
                                      c["limits"], chart["RULE_SET"], chart["CHART_TYPE"], c["custom"],
                                      appconfig.get_limit_comparison()) if len(pts.values) else []
    return Outcome({"points": points, "limits": c["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "products": _estimate_rows(c["est"]),
                    "products_missing": c["zr"].missing_baseline, "n_rejected_no_product": c["zr"].n_no_product}, c["qid"], c["counts"])


async def _build_zmr_mr_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    """panel=spread of a Z-MR chart: MR of Z between successive evaluated points, fixed limits CL 1.128379, UCL 3.686."""
    from app.spc import constants
    c = await _zmr_context(chart, ctype, chart_id, t_from, t_to)
    pts, ev = c["pts"], np.asarray(c["zr"].evaluated, dtype=bool)
    if ev.sum() >= 2:
        z = np.array([v for v, e in zip(c["zr"].z, ev) if e], dtype="float64")
        points, rows, in_control = await executor.run_light(
            assemble_mr_series, pts.point_ids[ev], pts.times[ev].reset_index(drop=True), z, c["limits"],
            [constants.d2(2)] * len(c["limits"]), appconfig.get_limit_comparison())
    else:
        points, rows, in_control = [], [], True
    return Outcome({"chart_type": ctype.code, "panel": "spread", "points": points, "limits": rows, "in_control": in_control,
                    "warnings": []}, c["qid"], c["counts"])


def _zone_config(rows) -> tuple[tuple[int, ...], int]:
    """weights / threshold from the PARAMS of the chart's ZONE_SCORE row in CTRL_CHART_RULE; the defaults (1-2-4-8, 8) without one."""
    from app.spc.charts_variables import ZONE_DEFAULT_THRESHOLD, ZONE_DEFAULT_WEIGHTS, validate_zone_config
    weights, threshold = ZONE_DEFAULT_WEIGHTS, ZONE_DEFAULT_THRESHOLD
    for r in rows.frame.astype(object).where(rows.frame.notna(), None).to_dict("records"):
        if r["RULE_CODE"] == "ZONE_SCORE" and r["PARAMS"]:
            params = json.loads(r["PARAMS"]) if isinstance(r["PARAMS"], str) else dict(r["PARAMS"])
            weights, threshold = params.get("weights", weights), params.get("threshold", threshold)
    try:
        return validate_zone_config(weights, threshold)
    except (ValueError, TypeError) as e:
        raise InvalidInput(f"invalid ZONE_SCORE params: {e}") from None


async def _zone_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, sigma_method=None):
    from app.spc.charts_variables import zone_chart_arl
    m = await load_measurements(chart, t_from, t_to)
    _single_stream(ctype, m.frame)
    pts = ctype.plot_points(m.frame)
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen:                                      # no frozen row: trial limits from the window
        try:
            tl = await executor.run_light(ctype.limits_for, pts, *_method_args(ctype, sigma_method, chart))
            limits = [SeriesLimit(None, tl.cl, tl.ucl, tl.lcl, tl.sigma, tl.sigma_method, True, None, None)]
        except (InsufficientData, ZeroVariance):
            pass
    weights, threshold = _zone_config(await repo.fetch_chart_rules(chart_id))
    points = await executor.run_light(assemble_zone_series, pts.point_ids, pts.times, pts.values, limits, weights,
                                      threshold) if len(pts.values) and limits else [
        {"point_id": int(i), "measurement_id": int(i), "t": t, "value": float(v), "z": None, "z_reason_code": "NO_LIMITS",
         "zone": None, "side": None, "weight": None, "score": None, "signal": None, "signals": [], "is_excluded": False,
         "limit_id": None, "cl": None, "ucl": None, "lcl": None, "subgroup_id": None, "n": None, "xbar": None}
        for i, t, v in zip(pts.point_ids, pts.times, pts.values)]
    arl = await executor.run_light(zone_chart_arl, weights, threshold)
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            "config": {"weights": list(weights), "threshold": threshold, "arl_in_control": arl}}


async def _build_zone_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, sigma_method=None) -> Outcome:
    zp = await _zone_points(chart, ctype, chart_id, t_from, t_to, sigma_method)
    return Outcome({"points": zp["points"], "limits": zp["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "config": zp["config"]}, zp["qid"], zp["counts"])


async def _lj_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    from app.spc.charts_variables import levey_jennings_chart
    m = await load_measurements(chart, t_from, t_to)
    _single_stream(ctype, m.frame)                       # one control level per chart (mixed levels: 400 MIXED_STREAMS)
    from app.errors import LotIdRequired
    lot_col = m.frame["LOT_ID"] if "LOT_ID" in m.frame.columns else pd.Series([None] * len(m.frame), dtype="object")
    if len(m.frame) and (lot_col.isna() | (lot_col.astype(str).str.strip() == "")).any():
        raise LotIdRequired("Every result of a Levey-Jennings chart needs a control lot id (V_MEASUREMENT.LOT_ID): some results have none")
    pts = ctype.plot_points(m.frame)
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    assigned_lot = None
    if not frozen and len(m.frame):                      # assigned values of the lot: provisional, labelled lines until 20 results of that lot exist
        srt = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable")
        cur_lot = str(srt["LOT_ID"].iloc[-1])
        n_lot = int((srt["LOT_ID"].astype(str) == cur_lot).sum())
        level = srt["PRODUCT_ID"].iloc[-1]
        cl = (await repo.fetch_control_lots(chart["PARAM_ID"])).frame
        for _, r in cl.iterrows():
            if str(r["LOT_ID"]) == cur_lot and (level is None or pd.isna(level) or r["LEVEL_ID"] is None or str(r["LEVEL_ID"]) == str(level)):
                first = pd.Timestamp(srt.loc[srt["LOT_ID"].astype(str) == cur_lot, "MEASURED_AT"].iloc[0])
                vf = r["VALID_FROM"]
                assigned_lot = {"id": cur_lot, "n": n_lot, "mean": float(r["ASSIGNED_MEAN"]), "sd": float(r["ASSIGNED_SD"]),
                                "valid_from": first if vf is None or pd.isna(vf) else pd.Timestamp(vf)}
                break
        if assigned_lot is not None and n_lot < 20:
            a = assigned_lot
            limits = [SeriesLimit(None, a["mean"], a["mean"] + 3 * a["sd"], a["mean"] - 3 * a["sd"], a["sd"], "assigned", True, a["valid_from"], None)]
    if not frozen and not limits:                        # no frozen lot, no assigned values: provisional lines from the window, no signals
        try:
            r = await executor.run_light(levey_jennings_chart, pts.values)
            limits = [SeriesLimit(None, r.mean, r.lines["plus3"], r.lines["minus3"], r.s, "overall", True, None, None)]
        except (InsufficientData, ZeroVariance):
            pass
    levels = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable")["PRODUCT_ID"].tolist() if len(m.frame) else []
    points = await executor.run_light(assemble_lj_series, pts.point_ids, pts.times, pts.values, levels, limits,
                                      appconfig.get_limit_comparison()) if len(pts.values) else []
    lines = lot = None
    provisional = None
    if limits:
        last = limits[-1]
        mean, sd = last.cl, last.sigma
        lines = {"mean": mean, "s": sd, "minus3": mean - 3 * sd, "minus2": mean - 2 * sd, "minus1": mean - sd,
                 "plus1": mean + sd, "plus2": mean + 2 * sd, "plus3": mean + 3 * sd}
        lot = {"control_lot_id": None if last.limit_id is None else str(last.limit_id),
               "valid_from": None if last.valid_from is None else last.valid_from.to_pydatetime()}
        provisional = bool(last.is_trial or last.baseline_is_trial)
        if last.sigma_method == "assigned" and assigned_lot is not None:             # a lot not yet baselined: lines from its assigned values, labelled
            lot["control_lot_id"] = assigned_lot["id"]
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            "lines": lines, "lot": lot, "provisional": provisional}


async def _build_lj_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    lj = await _lj_points(chart, ctype, chart_id, t_from, t_to)
    return Outcome({"points": lj["points"], "limits": lj["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "lines": lj["lines"], "lot": lj["lot"],
                    "provisional": lj["provisional"]}, lj["qid"], lj["counts"])


def pred_random_walk_warning(lam) -> bool:
    """lambda at the upper end of the search range [0.05, 0.95] (near 1): the series behaves like a random walk and the forecast errors are its first differences."""
    from app.spc.charts_time_weighted import PRED_LAMBDA_BOUNDS
    return lam is not None and float(lam) >= PRED_LAMBDA_BOUNDS[1] - 0.005


async def update_chart_config(chart_id: int, lam: float | None, ewma_l: float | None) -> Outcome:
    """PUT /charts/{id}/config: set LAMBDA and / or EWMA_L (validated by the request model). Frozen limit rows are untouched.
    An EWMA_PRED chart takes lambda only inside its search range [0.05, 0.95] (400 otherwise)."""
    if lam is not None:
        from app.spc.charts_time_weighted import PRED_LAMBDA_BOUNDS
        chart = (await _chart_or_404(chart_id)).row
        if _chart_type(chart["CHART_TYPE"]).ewma_pred and not PRED_LAMBDA_BOUNDS[0] <= lam <= PRED_LAMBDA_BOUNDS[1]:
            raise InvalidInput(f"lambda of an EWMA_PRED chart must lie in [{PRED_LAMBDA_BOUNDS[0]}, {PRED_LAMBDA_BOUNDS[1]}], got {lam}")
    res = await repo.update_chart_config(chart_id, lam, ewma_l)
    if res.row is None:
        raise ChartNotFound(chart_id)
    return Outcome(res.row, res.query_id)


def _ewma_design(chart) -> tuple[float, float]:
    """lambda and L of an EWMA chart: CTRL_CHART_CONFIG.LAMBDA / EWMA_L, both required."""
    from app.spc.charts_time_weighted import validate_design
    lam, L = chart.get("LAMBDA"), chart.get("EWMA_L")
    if lam is None or L is None or pd.isna(lam) or pd.isna(L):
        raise InvalidInput("An EWMA chart needs LAMBDA and EWMA_L (set them with PUT /charts/{chart_id}/config)")
    try:
        validate_design(float(lam), float(L))
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return float(lam), float(L)


def _ewma_points_of(chart, frame):
    """Plotted points of an EWMA chart: single readings (SUBGROUP_MODE 'column') or subgroup means (constant n)."""
    from app.spc import charts as ct
    from app.spc.charts_variables import check_constant_size
    if chart["SUBGROUP_MODE"] == "column":
        return ct.imr_plot_points(frame), False
    pts = ct.xbar_r_plot_points(frame)
    if len(pts.n):
        check_constant_size(pts.n)                  # unequal sizes -> 409, n = 1 -> 400
    return pts, True


async def _ewma_baseline_and_mu0(chart, ctype, window_frame):
    """mu0 (TARGET if set, else the baseline mean), sigma and its method from the chart's baseline (the window when none)."""
    from app.spc.charts_time_weighted import ewma_baseline_individuals, ewma_baseline_subgroups
    base = window_frame
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is not None and b_to is not None:
        base = (await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame
    pts, sub = _ewma_points_of(chart, base)
    if sub:
        b = await executor.run_light(ewma_baseline_subgroups, pts.values, pts.r, pts.s, pts.n)
    else:
        b = await executor.run_light(ewma_baseline_individuals, pts.values)
    target = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    t = target.get("TARGET")
    has_target = t is not None and not pd.isna(t)
    return (float(t) if has_target else b.mean), b, "target" if has_target else "baseline_mean"


async def _ewma_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, limit_form: str = "exact"):
    from app.spc.charts_time_weighted import ewma_arl0, ewma_chart, ewma_steady_state_limits
    from app.spc.subgroups import normalise_event_type
    lam, L = _ewma_design(chart)
    m = await load_measurements(chart, t_from, t_to)
    _single_stream(ctype, m.frame)
    pts, sub = _ewma_points_of(chart, m.frame)
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    mu0_src = "baseline_mean"
    if frozen:
        tgt = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
        tv = tgt.get("TARGET")
        mu0_src = "target" if tv is not None and not pd.isna(tv) and abs(float(tv) - limits[-1].cl) < 1e-9 else "baseline_mean"
    else:                                                # no frozen row: mu0 / sigma from the baseline (trial), no signals
        try:
            mu0, b, mu0_src = await _ewma_baseline_and_mu0(chart, ctype, m.frame)
            half = L * b.sigma * float(np.sqrt(lam / (2.0 - lam)))
            limits = [SeriesLimit(None, mu0, mu0 + half, mu0 - half, b.sigma, b.sigma_method, True, None, None)]
        except (InsufficientData, ZeroVariance):
            pass
    resets = []
    if len(m.frame) and limits:
        types = {normalise_event_type(v) for v in appconfig.get_action_reset_event_types()}
        ev = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        resets = [pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"])
                  if normalise_event_type(e) in types and pd.notna(st)]
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    from app.spc.series import _owners
    owner = _owners(times, limits)
    comparison = appconfig.get_limit_comparison()
    n = len(pts.values)
    z = [None] * n; ucl = [None] * n; lcl = [None] * n; ii = [None] * n; sg = [None] * n
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if len(idx) == 0:
            continue
        r = await executor.run_light(ewma_chart, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma, lam, L, resets, comparison, limit_form)
        for pos, zz, u, l, i_, s_ in zip(idx, r.z, r.ucl, r.lcl, r.i, r.signal):
            z[pos], ucl[pos], lcl[pos], ii[pos], sg[pos] = zz, u, l, i_, (None if lim.is_trial else s_)
    points = []
    for p in range(n):
        sigs = []
        if sg[p]:
            sigs.append({"rule_code": "EWMA", "side": "UPPER" if sg[p] == "high" else "LOWER", "severity": "high",
                         "pattern_point_ids": [int(pts.point_ids[p])]})
        o = owner[p]
        points.append({
            "point_id": int(pts.point_ids[p]), "measurement_id": int(pts.point_ids[p]), "t": times.iloc[p],
            "value": float(pts.values[p]), "z": z[p], "z_reason_code": None if z[p] is not None else "NO_LIMITS", "i": ii[p],
            "signals": sigs, "is_excluded": False, "limit_id": None if o < 0 else limits[o].limit_id,
            "cl": None if o < 0 else limits[o].cl, "ucl": ucl[p], "lcl": lcl[p],
            "subgroup_id": int(pts.subgroup_ids[p]) if sub else None, "n": int(pts.n[p]) if sub else None,
            "xbar": float(pts.values[p]) if sub else None})
    design = None
    if limits:
        last = limits[-1]
        arl = await executor.run_light(ewma_arl0, lam, L)
        ss = ewma_steady_state_limits(last.cl, last.sigma, lam, L)
        design = {"lambda": lam, "L": L, "mu0": last.cl, "sigma": last.sigma, "arl0": arl, "mu0_source": mu0_src, "target_source": "target" if mu0_src == "target" else "baseline",
                  "steady_state_ucl": ss.ucl, "steady_state_lcl": ss.lcl, "converged_at_i": ss.converged_at_i,
                  "limit_form": limit_form}
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts, "design": design}


async def _build_ewma_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, limit_form: str = "exact") -> Outcome:
    e = await _ewma_points(chart, ctype, chart_id, t_from, t_to, limit_form)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "design": e["design"]}, e["qid"], e["counts"])


def _cusum_design(chart) -> tuple[float, float]:
    """k and h of a CUSUM chart: CTRL_CHART_CONFIG.CUSUM_K / CUSUM_H, both required (k >= 0, h > 0)."""
    from app.spc.charts_time_weighted import validate_cusum
    k, h = chart.get("CUSUM_K"), chart.get("CUSUM_H")
    if k is None or h is None or pd.isna(k) or pd.isna(h):
        raise InvalidInput("A CUSUM chart needs CUSUM_K and CUSUM_H (set when the chart is created)")
    try:
        validate_cusum(float(k), float(h))
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return float(k), float(h)


async def _shewhart_l(chart_id: int) -> float | None:
    """L_s of the combined Shewhart-CUSUM scheme: PARAMS.L (default 3.5) of an enabled CTRL_CHART_RULE row 'SHEWHART_CUSUM';
    None (plain CUSUM) when there is no such row."""
    from app.spc.charts_time_weighted import DEFAULT_SHEWHART_L
    rows = await repo.fetch_chart_rules(chart_id)
    for r in rows.frame.astype(object).where(rows.frame.notna(), None).to_dict("records"):
        if r["RULE_CODE"] == "SHEWHART_CUSUM" and bool(r["ENABLED"]):
            params = r["PARAMS"]
            params = json.loads(params) if isinstance(params, str) else dict(params or {})
            L = params.get("L", DEFAULT_SHEWHART_L)
            if isinstance(L, bool) or not isinstance(L, (int, float)) or not L > 0 or L != L:
                raise InvalidInput("invalid SHEWHART_CUSUM params: L must be a number > 0")
            return float(L)
    return None


async def _cusum_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, view: str = "standard"):
    from app.spc.charts_time_weighted import (combined_arl0, combined_shewhart_and_cusum, cusum_arl0, cusum_with_fast_initial_response, shewhart_code, tabular_cusum,
                                              v_mask_cusum)
    from app.spc.series import _owners
    from app.spc.subgroups import normalise_event_type
    k, h = _cusum_design(chart)
    Ls = await _shewhart_l(chart_id)
    m = await load_measurements(chart, t_from, t_to)
    _single_stream(ctype, m.frame)
    pts, sub = _ewma_points_of(chart, m.frame)
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    mu0_src = "baseline_mean"
    if frozen:
        tgt = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
        tv = tgt.get("TARGET")
        mu0_src = "target" if tv is not None and not pd.isna(tv) and abs(float(tv) - limits[-1].cl) < 1e-9 else "baseline_mean"
    else:                                                # no frozen row: mu0 / sigma from the baseline (trial), no signals
        try:
            mu0, b, mu0_src = await _ewma_baseline_and_mu0(chart, ctype, m.frame)
            limits = [SeriesLimit(None, mu0, mu0 + h * b.sigma, mu0 - h * b.sigma, b.sigma, b.sigma_method, True, None, None)]
        except (InsufficientData, ZeroVariance):
            pass
    resets = []
    if len(m.frame) and limits:
        types = {normalise_event_type(v) for v in appconfig.get_action_reset_event_types()}
        ev = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        resets = [pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"])
                  if normalise_event_type(e) in types and pd.notna(st)]
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    owner = _owners(times, limits)
    n = len(pts.values)
    cols = {c: [None] * n for c in ("cp", "cm", "np", "nm", "sg", "s", "i", "z", "sh")}
    shift, mask = None, None
    for kk, lim in enumerate(limits):
        idx = np.flatnonzero(owner == kk)
        if len(idx) == 0:
            continue
        if view == "vmask":
            try:
                r = await executor.run_light(v_mask_cusum, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma, k, h, resets)
            except ValueError as e:
                raise InvalidInput(str(e)) from None
            for pos, a, b_, s_, sv, iv in zip(idx, r.c_plus, r.c_minus, r.signal, r.s, r.i):
                cols["cp"][pos], cols["cm"][pos], cols["sg"][pos] = a, b_, None if lim.is_trial else s_
                cols["s"][pos], cols["i"][pos] = sv, iv
            mask = r.mask
            continue
        if Ls is None:
            fir = chart.get("FIR_FRACTION")                  # a preview may ask for the head start (fast initial response); a saved chart has none
            if fir is None:
                r = await executor.run_light(tabular_cusum, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma, k, h, resets)
            else:
                r = (await executor.run_light(cusum_with_fast_initial_response, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma, k, h, float(fir), resets)).cusum
            sh = [None] * len(idx)
            zz = ((pts.values[idx] - lim.cl) / lim.sigma).tolist() if lim.sigma else [None] * len(idx)
        else:                                            # combined scheme: the Shewhart test never touches C+ / C-
            cr = await executor.run_light(combined_shewhart_and_cusum, pts.values[idx], times.iloc[idx], lim.cl, lim.sigma,
                                          k, h, Ls, resets)
            r, sh, zz = cr.cusum, cr.shewhart, cr.z
        for q, (pos, a, b_, c, d, s_) in enumerate(zip(idx, r.c_plus, r.c_minus, r.n_plus, r.n_minus, r.signal)):
            cols["cp"][pos], cols["cm"][pos], cols["np"][pos], cols["nm"][pos] = a, b_, c, d
            cols["sg"][pos] = None if lim.is_trial else s_
            cols["z"][pos] = zz[q]
            cols["sh"][pos] = None if lim.is_trial else sh[q]
        if not lim.is_trial and r.shift_estimate is not None:
            shift = r.shift_estimate
    points = []
    for p in range(n):
        sigs = []
        if cols["sg"][p]:
            code = ("CUSUM_HIGH" if cols["sg"][p] == "high" else "CUSUM_LOW") if Ls is not None else "CUSUM"      # the combined scheme has fixed codes
            sigs.append({"rule_code": code, "side": "UPPER" if cols["sg"][p] == "high" else "LOWER", "severity": "high",
                         "pattern_point_ids": [int(pts.point_ids[p])]})
        if cols["sh"][p]:
            sigs.append({"rule_code": shewhart_code(Ls), "side": "UPPER" if cols["sh"][p] == "high" else "LOWER",
                         "severity": "high", "pattern_point_ids": [int(pts.point_ids[p])]})
        o = owner[p]
        points.append({
            "point_id": int(pts.point_ids[p]), "measurement_id": int(pts.point_ids[p]), "t": times.iloc[p],
            "value": float(pts.values[p]), "z": cols["z"][p], "z_reason_code": None if cols["z"][p] is not None else "NO_LIMITS", "c_plus": cols["cp"][p], "c_minus": cols["cm"][p],
            "n_plus": cols["np"][p], "n_minus": cols["nm"][p], "cusum": cols["s"][p], "i": cols["i"][p], "signals": sigs, "is_excluded": False,
            "limit_id": None if o < 0 else limits[o].limit_id, "cl": None if o < 0 else limits[o].cl,
            "ucl": None if o < 0 else limits[o].ucl, "lcl": None if o < 0 else limits[o].lcl,
            "subgroup_id": int(pts.subgroup_ids[p]) if sub else None, "n": int(pts.n[p]) if sub else None,
            "xbar": float(pts.values[p]) if sub else None})
    design = None
    if limits:
        last = limits[-1]
        arl = await executor.run_light(cusum_arl0, k, h)
        design = {"mu0": last.cl, "sigma": last.sigma, "k": k, "h": h, "K": k * last.sigma, "H": h * last.sigma, "arl0": arl,
                  "mu0_source": mu0_src, "target_source": "target" if mu0_src == "target" else "baseline", "shewhart_L": Ls,
                  "arl0_combined": None if Ls is None else await executor.run_light(combined_arl0, k, h, Ls)}
    warnings = ["SHEWHART_L_BELOW_3"] if Ls is not None and Ls < 3 else []      # false alarms rise sharply below 3
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts, "design": design,
            "shift": shift, "mask": mask, "warnings": warnings}


async def _build_cusum_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, view: str = "standard") -> Outcome:
    e = await _cusum_points(chart, ctype, chart_id, t_from, t_to, view)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": e["warnings"], "ratio": None, "normality_warning": None,
                    "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None, "design": e["design"],
                    "shift_estimate": e["shift"],
                    "mask": e["mask"]}, e["qid"], e["counts"])


def _pred_lambda(chart) -> float:
    """lambda of an EWMA_PRED chart: CTRL_CHART_CONFIG.LAMBDA, written by POST /model/fit (or PUT /config)."""
    lam = chart.get("LAMBDA")
    if lam is None or pd.isna(lam) or not 0.0 < float(lam) <= 1.0:
        raise InvalidInput("An EWMA_PRED chart needs LAMBDA: fit it with POST /charts/{chart_id}/model/fit")
    return float(lam)


async def fit_ewma_model(chart_id: int) -> Outcome:
    """POST /charts/{id}/model/fit: lambda by minimum SSE on the chart's baseline readings, stored in LAMBDA."""
    from app.spc.charts_time_weighted import fit_ewma_lambda
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    if not ctype.ewma_pred:
        raise InvalidInput(f"model/fit is available for EWMA_PRED charts only, not {ctype.code}")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is None or b_to is None:
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    _single_stream(ctype, m.frame)
    pts = ctype.plot_points(m.frame)
    fit = await executor.run_light(fit_ewma_lambda, pts.values)               # < 30 readings -> 422
    res = await repo.update_chart_config(chart_id, fit.lam, None)
    return Outcome(fit, res.query_id, m.counts)


async def _pred_no_update(chart_id: int) -> bool:
    """On for an EWMA_PRED chart with an enabled CTRL_CHART_RULE row 'EWMA_NO_UPDATE_ON_SIGNAL' (default off)."""
    rows = await repo.fetch_chart_rules(chart_id)
    return any(r["RULE_CODE"] == "EWMA_NO_UPDATE_ON_SIGNAL" and bool(r["ENABLED"])
               for r in rows.frame.astype(object).where(rows.frame.notna(), None).to_dict("records"))


async def _pred_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, view: str = "standard"):
    from app.spc.charts_time_weighted import ewma_prediction_chart, moving_centre_line_ewma
    from app.spc.series import _owners
    lam = _pred_lambda(chart)
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    has_base = b_from is not None and b_to is not None
    lo = b_from.to_pydatetime() if has_base else t_from              # the EWMA runs on from the start of the baseline
    m = await load_measurements(chart, lo, t_to)
    _single_stream(ctype, m.frame)
    pts = ctype.plot_points(m.frame)
    times = pd.Series(pd.to_datetime(pts.times)).reset_index(drop=True)
    mask = ((times >= b_from) & (times < b_to)).to_numpy() if has_base else (times >= pd.Timestamp(t_from)).to_numpy()
    base = await executor.run_light(ewma_prediction_chart, pts.values[mask], lam)             # < 30 baseline readings -> 422
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen:
        limits = [SeriesLimit(None, 0.0, base.ucl, base.lcl, base.sigma_e, "ewma_pred", True, None, None)]
    owner = _owners(times, limits)
    sigma = np.array([np.nan if o < 0 or limits[o].is_trial else limits[o].sigma for o in owner])    # trial rows: no signals
    no_update = await _pred_no_update(chart_id)
    run = await executor.run_light(moving_centre_line_ewma, pts.values, lam, base.z0, sigma, no_update, appconfig.get_limit_comparison())
    custom = None
    if chart["RULE_SET"] == rules.CUSTOM and frozen:
        cr = await repo.fetch_chart_rules(chart_id)
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
    points = await executor.run_light(assemble_ewma_pred_series, pts.point_ids, pts.times, pts.values, run.forecast, run.error,
                                      limits, chart["RULE_SET"], chart["CHART_TYPE"], custom, appconfig.get_limit_comparison())
    if view == "moving_cl":                         # the same decisions, shown in original units: CL = forecast, limits forecast +/- 3 sigma_e
        for p in points:
            if p["ucl"] is not None:
                p["ucl"], p["lcl"] = p["forecast"] + p["ucl"], p["forecast"] + p["lcl"]
            p["cl"] = p["forecast"]
    keep = (times >= pd.Timestamp(t_from)).to_numpy()
    points = [p for p, k in zip(points, keep) if k]
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": m.counts,
            "model": {"lambda": lam, "sigma_e": limits[-1].sigma}, "level_z": run.z[-1] if len(run.z) else None}


async def _level_alert(chart, e) -> dict | None:
    """The level-versus-TARGET alert of the moving-centre-line EWMA: slow drift of the smoothed level away from the TARGET is reported here, never as a
    signal on the forecast-error chart. alert = |level - TARGET| beyond the EWMA steady-state band 3 sigma_e sqrt(lambda / (2 - lambda)). None without a TARGET."""
    prm = (await repo.fetch_parameter(chart["PARAM_ID"])).row or {}
    t = prm.get("TARGET")
    if t is None or pd.isna(t) or e.get("level_z") is None:
        return None
    lam, sigma_e = e["model"]["lambda"], e["model"]["sigma_e"]
    band = 3.0 * sigma_e * float(np.sqrt(lam / (2.0 - lam)))
    dev = float(e["level_z"]) - float(t)
    return {"target": float(t), "level": float(e["level_z"]), "deviation": dev, "band": band, "alert": bool(abs(dev) > band)}


async def _build_pred_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, view: str = "standard") -> Outcome:
    e = await _pred_points(chart, ctype, chart_id, t_from, t_to, view)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": ["RANDOM_WALK"] if pred_random_walk_warning(chart.get("LAMBDA")) else [], "ratio": None,
                    "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "model": e["model"] if view == "moving_cl" else None,
                    "level_alert": await _level_alert(chart, e)},
                   e["qid"], e["counts"])


async def _inspections(chart, t_from: datetime, t_to: datetime, kind: str = "p"):
    """V_INSPECTION rows of the chart's parameter in [t_from, t_to), validated. kind 'p': a sample size below 1, defectives above it or
    negative / fractional counts; kind 'c': DEFECTS not a non-negative integer, or a sample size (inspection units) not above 0.
    Violations return 400 INVALID_INSPECTION naming the rows."""
    from app.spc.charts_attribute import InvalidCounts, validate_counts, validate_defect_counts
    res = await repo.fetch_inspections(chart["PARAM_ID"], t_from, t_to)
    f = res.frame.sort_values(["INSPECTED_AT", "INSPECTION_ID"], kind="stable").reset_index(drop=True)
    try:
        if kind == "p":
            validate_counts(f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64"))
        else:
            if kind == "c":
                validate_defect_counts(f["DEFECTS"].to_numpy(dtype="float64"))
            units = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
            bad = np.flatnonzero(~(units > 0))
            if len(bad):
                raise InvalidCounts("the inspection size (SAMPLE_SIZE) must be above 0", bad.tolist())
    except InvalidCounts as e:
        ids = [int(f["INSPECTION_ID"].iloc[i]) for i in e.rows]
        raise InvalidInspection(f"{e}: inspection ids {ids[:10]}", ids) from None
    return f, res.query_id


async def _p_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    from app.spc.charts_attribute import dispersion_test, p_chart, pbar_of
    from app.spc.series import _owners
    f, qid = await _inspections(chart, t_from, t_to)
    d, n = f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    bd, bn = d, n
    if b_from is not None and b_to is not None:
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        bd, bn = bf["DEFECTIVES"].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    pbar_base = None
    if len(bd):
        try:
            pbar_base = pbar_of(bd, bn)
        except Exception:
            pbar_base = None
    if not frozen and pbar_base is not None and 0.0 < pbar_base < 1.0:        # no frozen row: trial limits from the baseline
        mean_n = float(bn.mean())
        half = 3.0 * float(np.sqrt(pbar_base * (1 - pbar_base) / mean_n))
        limits = [SeriesLimit(None, pbar_base, min(1.0, pbar_base + half), max(0.0, pbar_base - half),
                              float(np.sqrt(pbar_base * (1 - pbar_base))), "binomial", True, None, None)]
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    owner = _owners(times, limits)
    k = len(f)
    pv, uc, lc, zz, sg = [None] * k, [None] * k, [None] * k, [None] * k, [[] for _ in range(k)]
    plan = None
    small = False
    for kk, lim in enumerate(limits):
        idx = np.flatnonzero(owner == kk)
        if len(idx) == 0:
            continue
        r = p_chart(d[idx], n[idx], pbar=lim.cl)
        small = small or r.small_count_warning
        for pos, p_, u, l, z_ in zip(idx, r.p, r.ucl, r.lcl, r.z):
            pv[pos], uc[pos], lc[pos], zz[pos] = p_, u, l, z_
        if lim.is_trial:
            continue
        custom = None
        if chart["RULE_SET"] == rules.CUSTOM:
            cr = await repo.fetch_chart_rules(chart_id)
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 limit_comparison=appconfig.get_limit_comparison()):
            sg[idx[s_["point_index"]]].append({
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               "n": int(n[i]), "defectives": int(d[i]), "value": pv[i] if pv[i] is not None else float(d[i] / n[i]),
               "ucl": uc[i], "lcl": lc[i], "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS",
               "signals": sg[i], "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
               "cl": None if owner[i] < 0 else limits[owner[i]].cl, "subgroup_id": None, "xbar": None} for i in range(k)]
    disp = None
    if pbar_base is not None and 0.0 < pbar_base < 1.0 and len(bd) >= 20:                 # below 20 samples the limits are trial and no dispersion verdict is given
        dd = dispersion_test(bd, bn, pbar_base)
        disp = None if dd is None else {"chi2": dd.chi2, "df": dd.df, "sigma_z": dd.sigma_z, "verdict": dd.verdict}
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "dispersion": disp, "small": small}


async def _build_p_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    e = await _p_points(chart, ctype, chart_id, t_from, t_to)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": e["dispersion"], "small_count": e["small"]},
                   e["qid"], None)


async def _np_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    from app.spc.charts_attribute import constant_size, np_chart, validate_counts
    from app.spc.series import _owners
    f, qid = await _inspections(chart, t_from, t_to)
    d, n = f["DEFECTIVES"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    bd, bn = d, n
    if b_from is not None and b_to is not None:
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        bd, bn = bf["DEFECTIVES"].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    constant_size(np.concatenate([bn, n]))                           # 409 UNEQUAL_SAMPLE_SIZE
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen and len(bd):
        try:
            r = np_chart(bd, bn)
            limits = [SeriesLimit(None, r.cl, r.ucl, r.lcl, float(np.sqrt(r.n * r.pbar * (1 - r.pbar))), "binomial", True, None, None,
                                  lcl_is_clamped=r.lcl_is_clamped, n=r.n)]
        except ZeroVariance:
            pass
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    owner = _owners(times, limits)
    k = len(f)
    zz, sg, small = [None] * k, [[] for _ in range(k)], False
    size = int(n[0]) if k else (int(bn[0]) if len(bn) else 0)
    for kk, lim in enumerate(limits):
        idx = np.flatnonzero(owner == kk)
        if len(idx) == 0:
            continue
        lim.n = size
        lim.lcl_is_clamped = bool(lim.cl - 3.0 * lim.sigma < 0.0)
        r = np_chart(d[idx], n[idx], pbar=lim.cl / size)
        small = small or r.small_count_warning
        for pos, z_ in zip(idx, r.z):
            zz[pos] = z_
        if lim.is_trial:
            continue
        custom = None
        if chart["RULE_SET"] == rules.CUSTOM:
            cr = await repo.fetch_chart_rules(chart_id)
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 limit_comparison=appconfig.get_limit_comparison()):
            sg[idx[s_["point_index"]]].append({
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               "n": int(n[i]), "defectives": int(d[i]), "value": float(d[i]),
               "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i], "is_excluded": False,
               "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": None if owner[i] < 0 else limits[owner[i]].cl,
               "ucl": None if owner[i] < 0 else limits[owner[i]].ucl, "lcl": None if owner[i] < 0 else limits[owner[i]].lcl,
               "subgroup_id": None, "xbar": None} for i in range(k)]
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "small": small}


async def _build_np_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    e = await _np_points(chart, ctype, chart_id, t_from, t_to)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": None, "small_count": e["small"]}, e["qid"], None)


async def _c_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    from app.spc.charts_attribute import c_chart, constant_units
    from app.spc.series import _owners
    f, qid = await _inspections(chart, t_from, t_to, "c")
    c, u = f["DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    bc, bu = c, u
    if b_from is not None and b_to is not None:
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), "c")
        bc, bu = bf["DEFECTS"].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    constant_units(np.concatenate([bu, u]))                          # 409 UNEQUAL_UNITS
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    disp, disp_test = None, None
    if len(bc):
        try:
            base = c_chart(bc)
            disp = base.dispersion_ratio
            disp_test = None
            if len(bc) >= 2 and base.cbar > 0:                 # clustered defects: more variation between units than the Poisson model allows
                from scipy import stats as _st
                chi2 = float(np.sum((bc - base.cbar) ** 2) / base.cbar)
                dfp = len(bc) - 1
                verdict = ("overdispersed" if chi2 > _st.chi2.ppf(0.975, dfp) else "underdispersed" if chi2 < _st.chi2.ppf(0.025, dfp) else "poisson_ok")
                disp_test = {"chi2": chi2, "df": dfp, "sigma_z": float(np.sqrt(chi2 / dfp)), "verdict": verdict}
            if not frozen:
                limits = [SeriesLimit(None, base.cl, base.ucl, base.lcl, float(np.sqrt(base.cbar)), "poisson", True, None, None,
                                      lcl_is_clamped=base.lcl_is_clamped)]
        except ZeroVariance:
            pass
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    from app.spc.series import _owners
    owner = _owners(times, limits)
    k = len(f)
    zz, sg, small = [None] * k, [[] for _ in range(k)], False
    for kk, lim in enumerate(limits):
        idx = np.flatnonzero(owner == kk)
        if len(idx) == 0:
            continue
        lim.lcl_is_clamped = bool(lim.cl - 3.0 * lim.sigma < 0.0)
        r = c_chart(c[idx], cbar=lim.cl)
        small = small or r.small_count_warning
        for pos, z_ in zip(idx, r.z):
            zz[pos] = z_
        if lim.is_trial:
            continue
        custom = None
        if chart["RULE_SET"] == rules.CUSTOM:
            cr = await repo.fetch_chart_rules(chart_id)
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 limit_comparison=appconfig.get_limit_comparison()):
            sg[idx[s_["point_index"]]].append({
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               "value": float(c[i]), "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i],
               "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
               "cl": None if owner[i] < 0 else limits[owner[i]].cl, "ucl": None if owner[i] < 0 else limits[owner[i]].ucl,
               "lcl": None if owner[i] < 0 else limits[owner[i]].lcl, "subgroup_id": None, "xbar": None} for i in range(k)]
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "small": small, "dispersion_ratio": disp, "dispersion_test": disp_test}


async def _build_c_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    e = await _c_points(chart, ctype, chart_id, t_from, t_to)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": e.get("dispersion_test"), "small_count": e["small"],
                    "dispersion_ratio": e["dispersion_ratio"]}, e["qid"], None)


async def _u_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    from app.spc.charts_attribute import u_chart
    from app.spc.series import _owners
    f, qid = await _inspections(chart, t_from, t_to, "c")
    c, u = f["DEFECTS"].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    bc, bu = c, u
    if b_from is not None and b_to is not None:
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), "c")
        bc, bu = bf["DEFECTS"].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    disp = None
    if len(bc):
        try:
            base = u_chart(bc, bu)
            d0 = base.dispersion
            disp = None if d0 is None else {"chi2": d0.chi2, "df": d0.df, "sigma_z": d0.sigma_z, "verdict": d0.verdict}
            if not frozen:
                half = 3.0 * float(np.sqrt(base.ubar / bu.mean()))
                limits = [SeriesLimit(None, base.ubar, base.ubar + half, max(0.0, base.ubar - half), float(np.sqrt(base.ubar)), "poisson",
                                      True, None, None)]
        except ZeroVariance:
            pass
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    owner = _owners(times, limits)
    k = len(f)
    uv, uc, lc, zz, sg = [None] * k, [None] * k, [None] * k, [None] * k, [[] for _ in range(k)]
    for kk, lim in enumerate(limits):
        idx = np.flatnonzero(owner == kk)
        if len(idx) == 0:
            continue
        r = u_chart(c[idx], u[idx], ubar=lim.cl)
        for pos, a, b_, l_, z_ in zip(idx, r.u, r.ucl, r.lcl, r.z):
            uv[pos], uc[pos], lc[pos], zz[pos] = a, b_, l_, z_
        if lim.is_trial:
            continue
        custom = None
        if chart["RULE_SET"] == rules.CUSTOM:
            cr = await repo.fetch_chart_rules(chart_id)
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 limit_comparison=appconfig.get_limit_comparison()):
            sg[idx[s_["point_index"]]].append({
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               "units": float(u[i]), "defects": int(c[i]), "value": uv[i] if uv[i] is not None else float(c[i] / u[i]), "ucl": uc[i],
               "lcl": lc[i], "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i],
               "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
               "cl": None if owner[i] < 0 else limits[owner[i]].cl, "subgroup_id": None, "xbar": None} for i in range(k)]
    exp = [limits[owner[i]].cl * float(u[i]) for i in range(k) if owner[i] >= 0 and limits[owner[i]].cl is not None]
    small = bool(exp and min(exp) < 5.0)                  # expected count per sample below 5: the normal limits are rough, exact (Poisson) limits are recommended
    rare = bool(exp and min(exp) < 1.0)                   # below 1: a rare event, a U chart cannot work (G or T chart)
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "dispersion": disp, "small": small, "rare": rare}


async def _build_u_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    e = await _u_points(chart, ctype, chart_id, t_from, t_to)
    warnings = ["USE_LANEY_U"] if e["dispersion"] and e["dispersion"]["verdict"] == "overdispersed" else []
    if e.get("rare"):
        warnings.append("RARE_EVENT_USE_G_OR_T_CHART")
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": warnings, "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": e["dispersion"], "small_count": e.get("small")}, e["qid"], None)


async def _laney_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    from app.spc.charts_attribute import laney_pp_and_up
    from app.spc.series import _owners
    fam = ctype.laney
    kind = "p" if fam == "P" else "c"
    f, qid = await _inspections(chart, t_from, t_to, kind)
    cn, sz = ("DEFECTIVES" if fam == "P" else "DEFECTS"), "SAMPLE_SIZE"
    x, n = f[cn].to_numpy(dtype="float64"), f[sz].to_numpy(dtype="float64")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    bx, bn = x, n
    if b_from is not None and b_to is not None:
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), kind)
        bx, bn = bf[cn].to_numpy(dtype="float64"), bf[sz].to_numpy(dtype="float64")
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    disp, trial = None, True
    try:
        base = laney_pp_and_up(fam, bx, bn)
        trial = base.is_trial
        d0 = base.dispersion
        disp = None if d0 is None else {"chi2": d0.chi2, "df": d0.df, "sigma_z": d0.sigma_z, "chi2_low": d0.chi2_low,
                                        "chi2_high": d0.chi2_high, "verdict": d0.verdict, "recommended_chart": d0.recommended_chart}
        if not frozen:
            se = float(np.sqrt(base.center * (1 - base.center) / bn.mean())) if fam == "P" else float(np.sqrt(base.center / bn.mean()))
            half = 3.0 * base.sigma_z * se
            limits = [SeriesLimit(None, base.center, min(1.0, base.center + half) if fam == "P" else base.center + half,
                                  max(0.0, base.center - half), base.sigma_z, "laney", True, None, None)]
    except (ZeroVariance, InsufficientData):
        pass
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    owner = _owners(times, limits)
    k = len(f)
    val, uc, lc, zz, sg = [None] * k, [None] * k, [None] * k, [None] * k, [[] for _ in range(k)]
    for kk, lim in enumerate(limits):
        idx = np.flatnonzero(owner == kk)
        if len(idx) == 0:
            continue
        r = laney_pp_and_up(fam, x[idx], n[idx], center=lim.cl, sigma_z=lim.sigma)
        for pos, a, b_, l_, z_ in zip(idx, r.value, r.ucl, r.lcl, r.z):
            val[pos], uc[pos], lc[pos], zz[pos] = a, b_, l_, z_
        if lim.is_trial:
            continue
        custom = None
        if chart["RULE_SET"] == rules.CUSTOM:
            cr = await repo.fetch_chart_rules(chart_id)
            custom = [{"rule_code": q["RULE_CODE"], "enabled": bool(q["ENABLED"]), "params": q["PARAMS"]}
                      for q in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        zs = np.asarray([zz[i] for i in idx]) / lim.sigma                   # the chart limits are +/- 3 sigma_z in z
        for s_ in rules.evaluate(zs, 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0, chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 limit_comparison=appconfig.get_limit_comparison()):
            sg[idx[s_["point_index"]]].append({
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    points = []
    for i in range(k):
        o = owner[i]
        pt = {"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
              "value": val[i] if val[i] is not None else float(x[i] / n[i]), "ucl": uc[i], "lcl": lc[i], "z": zz[i],
              "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i], "is_excluded": False,
              "limit_id": None if o < 0 else limits[o].limit_id, "cl": None if o < 0 else limits[o].cl, "subgroup_id": None, "xbar": None}
        pt.update({"n": int(n[i]), "defectives": int(x[i])} if fam == "P" else {"units": float(n[i]), "defects": int(x[i])})
        points.append(pt)
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None, "dispersion": disp}


async def _build_laney_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    e = await _laney_points(chart, ctype, chart_id, t_from, t_to)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "dispersion": e["dispersion"]}, e["qid"], None)


async def _zattr_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    from app.spc.charts_attribute import standardized_p_or_u_chart_z_chart
    from app.spc.series import _owners
    from app.spc.subgroups import fixed_limits_phase_ii
    fam = ctype.zattr
    kind = "p" if fam == "P" else "c"
    f, qid = await _inspections(chart, t_from, t_to, kind)
    cn = "DEFECTIVES" if fam == "P" else "DEFECTS"
    x, n = f[cn].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    bx, bn = x, n
    if b_from is not None and b_to is not None:
        bf, _ = await _inspections(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), kind)
        bx, bn = bf[cn].to_numpy(dtype="float64"), bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen and len(bx):
        try:
            b = standardized_p_or_u_chart_z_chart(fam, bx, bn)
            se = float(np.sqrt(b.center_raw * (1 - b.center_raw) / bn.mean())) if fam == "P" else float(np.sqrt(b.center_raw / bn.mean()))
            sig = float(np.sqrt(b.center_raw * (1 - b.center_raw))) if fam == "P" else float(np.sqrt(b.center_raw))
            limits = [SeriesLimit(None, b.center_raw, b.center_raw + 3 * se, max(0.0, b.center_raw - 3 * se), sig,
                                  "binomial" if fam == "P" else "poisson", True, None, None)]
        except ZeroVariance:
            pass
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    owner = _owners(times, limits)
    k = len(f)
    raw, zz, ex, ca, sg = [None] * k, [None] * k, [None] * k, [None] * k, [[] for _ in range(k)]
    for kk, lim in enumerate(limits):
        idx = np.flatnonzero(owner == kk)
        if len(idx) == 0:
            continue
        r = standardized_p_or_u_chart_z_chart(fam, x[idx], n[idx], center=lim.cl)
        for pos, v, z_, e_, c_ in zip(idx, r.value, r.z, r.expected_count, r.caution):
            raw[pos], zz[pos], ex[pos], ca[pos] = v, z_, e_, c_
        if lim.is_trial:
            continue
        ok = [i for i in idx if not ca[i]]                              # zone and run rules only where the expected count is 5 or more
        custom = None
        if chart["RULE_SET"] == rules.CUSTOM:
            cr = await repo.fetch_chart_rules(chart_id)
            custom = [{"rule_code": q["RULE_CODE"], "enabled": bool(q["ENABLED"]), "params": q["PARAMS"]}
                      for q in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        if ok:
            for s_ in rules.evaluate(np.asarray([zz[i] for i in ok]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0, chart_type=chart["CHART_TYPE"],
                                     custom_rules=custom, limit_comparison=appconfig.get_limit_comparison()):
                sg[ok[s_["point_index"]]].append({
                    "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                    "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[ok[j]]) for j in s_["pattern_indices"]]})
        low = [i for i in idx if ca[i]]                                 # caution points still signal beyond +/-3 (strict)
        if low:
            sides = fixed_limits_phase_ii([zz[i] for i in low], 3.0, -3.0, appconfig.get_limit_comparison())
            for i, side in zip(low, sides):
                if side:
                    sg[i].append({"rule_code": "beyond_limit", "side": "UPPER" if side == "high" else "LOWER", "severity": "high",
                                  "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[i])]})
    points = []
    for i in range(k):
        o = owner[i]
        pt = {"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
              "count": int(x[i]), "raw_value": raw[i] if raw[i] is not None else float(x[i] / n[i]), "value": zz[i] if zz[i] is not None else 0.0,
              "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "expected_count": ex[i], "caution": ca[i],
              "signals": sg[i], "is_excluded": False, "limit_id": None if o < 0 else limits[o].limit_id, "cl": 0.0 if o >= 0 else None,
              "ucl": 3.0 if o >= 0 else None, "lcl": -3.0 if o >= 0 else None, "subgroup_id": None, "xbar": None}
        pt.update({"n": int(n[i])} if fam == "P" else {"units": float(n[i])})
        points.append(pt)
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None}


async def _build_zattr_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    e = await _zattr_points(chart, ctype, chart_id, t_from, t_to)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": ["CAUTION_SMALL_EXPECTED_COUNT"] if any(p["caution"] for p in e["points"]) else [],
                    "ratio": None, "normality_warning": None, "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None},
                   e["qid"], None)


async def _g_events(chart, lo: datetime, hi: datetime, continuous: bool = False, config=None):
    """FACT_EVENT rows of the chart's machine in [lo, hi), ordered by STARTED_AT then EVENT_ID, with the gap since the previous event
    (whole configured units for the G chart, fractional units for the T chart); the first event has no gap."""
    unit, types = config() if config else (appconfig.get_t_chart_config() if continuous else appconfig.get_g_chart_config())
    from app.spc.subgroups import normalise_event_type
    machine = ((await repo.fetch_parameter(chart["PARAM_ID"])).row or {}).get("MACHINE_ID")
    ev = (await repo.fetch_events(machine, lo, hi)).frame
    ev = ev[pd.to_datetime(ev["STARTED_AT"]).between(pd.Timestamp(lo), pd.Timestamp(hi), inclusive="left")] if len(ev) else ev
    if types:
        want = {normalise_event_type(t) for t in types}
        ev = ev[[normalise_event_type(t) in want for t in ev["EVENT_TYPE"]]]
    ev = ev.assign(STARTED_AT=pd.to_datetime(ev["STARTED_AT"])).sort_values(["STARTED_AT", "EVENT_ID"], kind="stable").reset_index(drop=True)
    secs = appconfig.GAP_UNIT_SECONDS[unit]
    conv = (lambda x: float(x)) if continuous else (lambda x: int(np.floor(x)))
    gaps = [None] + [conv((b - a).total_seconds() / secs) for a, b in zip(ev["STARTED_AT"][:-1], ev["STARTED_AT"][1:])]
    return ev, gaps, secs


async def _g_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, limit_form: str = "probability"):
    from app.spc.charts_attribute import g_chart, g_chart_signals, g_limits
    from app.spc.series import _owners
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    has_base = b_from is not None and b_to is not None
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    ev, gaps, secs = await _g_events(chart, lo, t_to)
    times = pd.Series(ev["STARTED_AT"]).reset_index(drop=True)
    base_gaps = [g for g, t in zip(gaps, times) if g is not None and (not has_base or (b_from <= t < b_to))]
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen and base_gaps:
        try:
            r = g_chart(base_gaps, limit_form)
            limits = [SeriesLimit(None, r.cl, r.ucl, r.lcl, float(np.sqrt(r.gbar * (r.gbar + 1))), "geometric", True, None, None)]
        except ZeroVariance:
            pass
    owner = _owners(times, limits)
    k = len(ev)
    sg = [[] for _ in range(k)]
    cache = {}
    for kk, lim in enumerate(limits):
        ucl, lcl, med, p_hat, p5, _ts3, _cl = g_limits(lim.cl, limit_form)
        lim.ucl, lim.lcl, lim.median, lim.p_hat, lim.limit_form = ucl, lcl, med, p_hat, limit_form
        lim.lcl_is_clamped = bool(_cl)
        cache[kk] = (ucl, lcl, p5)
        idx = [i for i in np.flatnonzero(owner == kk) if gaps[i] is not None]
        if not idx or lim.is_trial:
            continue
        for pos, flags in zip(idx, g_chart_signals([gaps[i] for i in idx], ucl, lcl, p5)):
            for fl in flags:
                code = {"high": "beyond_limit", "low": "beyond_limit", "two_low": "G_TWO_LOW_GAPS"}[fl]
                side = "UPPER" if fl == "high" else "LOWER"
                sg[pos].append({"rule_code": code, "side": side, "severity": "high", "pattern_point_ids": [int(ev["EVENT_ID"].iloc[pos])]})
    keep = [i for i in range(k) if gaps[i] is not None and times.iloc[i] >= pd.Timestamp(t_from)]
    points = [{"point_id": int(ev["EVENT_ID"].iloc[i]), "event_id": int(ev["EVENT_ID"].iloc[i]), "t": times.iloc[i], "value": float(gaps[i]),
               "z": None, "z_reason_code": None, "signals": sg[i], "is_excluded": False,
               "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": None if owner[i] < 0 else limits[owner[i]].cl,
               "ucl": None if owner[i] < 0 else limits[owner[i]].ucl, "lcl": None if owner[i] < 0 else limits[owner[i]].lcl,
               "subgroup_id": None, "n": None, "xbar": None} for i in keep]
    open_gap = None
    if k and limits:
        last = limits[-1]
        units = int(np.floor((pd.Timestamp(t_to) - times.iloc[-1]).total_seconds() / secs))
        open_gap = {"units_since_last_event": units, "above_ucl": bool(units > last.ucl)}
    return {"points": points, "limits": limits, "frozen": frozen, "qid": lrows.query_id, "counts": None, "open_gap": open_gap}


async def _build_g_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, limit_form: str = "probability") -> Outcome:
    e = await _g_points(chart, ctype, chart_id, t_from, t_to, limit_form)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": ["THREE_SIGMA_FALSE_ALARM_ABOUT_1_8_PCT"] if limit_form == "three_sigma" else [], "ratio": None,
                    "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None, "open_gap": e["open_gap"]}, e["qid"], None)


def _apply_exact_limits(ctype, out: Outcome) -> Outcome:
    """limit_form=probability on P / NP / C / U: replace the 3-sigma limits by exact binomial / Poisson limits. A point signals (beyond_limit)
    when its count is above the exact UCL or below the exact LCL (none when P(X=0) > alpha/2); other rules on z are kept. Plotted units
    are kept (p / u are counts over n), the integer count limits go to ucl_count / lcl_count. The limit-level ucl / lcl, achieved alphas and
    three_sigma_ucl are for the mean sample size of the owned points."""
    from app.spc.charts_attribute import exact_probability_limits
    d = out.data
    by_id = {l.limit_id: l for l in d["limits"] if not l.is_trial}
    trial = next((l for l in d["limits"] if l.is_trial), None)
    sizes: dict[int, list[float]] = {}
    for p in d["points"]:
        if p.get("cl") is None:
            continue
        lim = by_id.get(p["limit_id"]) if p["limit_id"] is not None else trial
        if lim is None:
            continue
        if ctype.p_chart or ctype.np_chart:
            n, x = int(p["n"]), float(p["defectives"])
            mean_ = lim.cl * n if ctype.p_chart else lim.cl * n / (lim.n or n)
            r = exact_probability_limits("binomial", mean_, n)
            scale = n if ctype.p_chart else 1
        else:
            units = float(p.get("units") or 1.0)
            x = float(p["defects"]) if ctype.u_chart else float(p["value"])
            r = exact_probability_limits("poisson", lim.cl * units if ctype.u_chart else lim.cl)
            scale = units if ctype.u_chart else 1
        p["ucl_count"], p["lcl_count"] = r.ucl, r.lcl
        p["ucl"], p["lcl"] = r.ucl / scale, (0.0 if r.lcl is None else r.lcl / scale)
        sizes.setdefault(id(lim), []).append(int(p["n"]) if (ctype.p_chart or ctype.np_chart) else float(p.get("units") or 1.0))
        if not lim.is_trial:
            p["signals"] = [s for s in p["signals"] if s["rule_code"] != "beyond_limit"]
            for flag, side in ((x > r.ucl, "UPPER"), (r.lcl is not None and x < r.lcl, "LOWER")):
                if flag:
                    p["signals"].append({"rule_code": "beyond_limit", "side": side, "severity": "high", "pattern_point_ids": [p["point_id"]]})
    for lim in d["limits"]:
        sc = sizes.get(id(lim))
        if not sc:
            continue
        m = float(np.mean(sc))
        try:
            if ctype.p_chart or ctype.np_chart:
                n = max(1, int(round(m)))
                r = exact_probability_limits("binomial", lim.cl * n if ctype.p_chart else lim.cl * n / (lim.n or n), n)
                div = n if ctype.p_chart else 1
            else:
                r = exact_probability_limits("poisson", lim.cl * m if ctype.u_chart else lim.cl)
                div = m if ctype.u_chart else 1
        except ZeroVariance:
            continue
        lim.ucl, lim.lcl = r.ucl / div, (0.0 if r.lcl is None else r.lcl / div)
        lim.lcl_is_clamped = r.lcl is None
        lim.limit_form = "probability"
        lim.achieved_alpha_upper, lim.achieved_alpha_lower, lim.three_sigma_ucl = r.achieved_alpha_upper, r.achieved_alpha_lower, r.three_sigma_ucl / div
    return out


async def _ccc_counts(chart, lo: datetime, hi: datetime):
    """(events, counts, times, inspections, warnings): for each defective event (FACT_EVENT of CCC_EVENT_TYPES) the conforming items inspected
    since the previous one = sum of SAMPLE_SIZE of the inspections in (previous event, this event] minus the defective itself (floored at 0,
    flagged COUNT_FLOORED). The first event has no count. Counting by time makes lot-number resets irrelevant."""
    types, _k = appconfig.get_ccc_config()
    ev, _g, _s = await _g_events(chart, lo, hi, config=lambda: ("days", types))
    f, _q = await _inspections(chart, lo, hi, "d")
    it = pd.to_datetime(f["INSPECTED_AT"]).to_numpy()
    size = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    times = pd.Series(ev["STARTED_AT"]).reset_index(drop=True)
    counts, floored = [None], False
    for a, b in zip(times[:-1], times[1:]):
        units = float(size[(it > np.datetime64(a)) & (it <= np.datetime64(b))].sum()) - 1.0
        floored = floored or units < 0
        counts.append(max(0, int(round(units))))
    return ev, counts, times, f, ["COUNT_FLOORED"] if floored else []


async def _build_ccc_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime, p0: float | None) -> Outcome:
    from app.spc.charts_attribute import ccc_limits, cumulative_count_of_conforming_ccc_chart as ccc
    from app.spc.series import _owners
    if p0 is not None and not (0.0 < p0 < 1.0):
        raise InvalidInput("p0 must be strictly between 0 and 1")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    has_base = b_from is not None and b_to is not None
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    ev, counts, times, f, warnings = await _ccc_counts(chart, lo, t_to)
    k = len(ev)
    base = [c for c, t in zip(counts, times) if c is not None and (not has_base or (b_from <= t < b_to))]
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    if p0 is not None:
        r = ccc(p0=p0)
        limits = [SeriesLimit(None, 1.0 / p0 - 1.0, r.ucl, r.lcl, 0.0, "ccc_configured", False, None, None)]
    elif not limits and base:
        try:
            r = ccc(base)
            limits = [SeriesLimit(None, r.nbar, r.ucl, r.lcl, float(np.sqrt(r.nbar * (r.nbar + 1))), "ccc_geometric", True, None, None)]
        except ZeroVariance:
            pass
    owner = _owners(times, limits)
    run_k = appconfig.get_ccc_config()[1]
    sg = [[] for _ in range(k)]
    for kk, lim in enumerate(limits):
        lim.p0 = 1.0 / (lim.cl + 1.0)
        lim.alpha = 0.0027
        lim.ucl, lim.median, lim.lcl = ccc_limits(lim.p0)
        lim.low_signal_possible = lim.lcl >= 1.0
        idx = [i for i in np.flatnonzero(owner == kk) if counts[i] is not None]
        if lim.is_trial or lim.baseline_is_trial:
            continue
        run = 0
        for i in idx:
            c = counts[i]
            pid = [int(ev["EVENT_ID"].iloc[i])]
            if c > lim.ucl:
                sg[i].append({"rule_code": "beyond_limit", "side": "UPPER", "severity": "medium", "pattern_point_ids": pid})
            if lim.low_signal_possible and c < lim.lcl:
                sg[i].append({"rule_code": "beyond_limit", "side": "LOWER", "severity": "high", "pattern_point_ids": pid})
            run = run + 1 if c < lim.median else 0
            if run_k and run >= run_k:
                sg[i].append({"rule_code": "CCC_BELOW_MEDIAN_RUN", "side": "LOWER", "severity": "high",
                              "pattern_point_ids": [int(ev["EVENT_ID"].iloc[j]) for j in idx[idx.index(i) - run + 1: idx.index(i) + 1]]})
    keep = [i for i in range(k) if counts[i] is not None and times.iloc[i] >= pd.Timestamp(t_from)]
    points = [{"point_id": int(ev["EVENT_ID"].iloc[i]), "event_id": int(ev["EVENT_ID"].iloc[i]), "t": times.iloc[i], "value": float(counts[i]),
               "z": None, "z_reason_code": None, "signals": sg[i], "is_excluded": False,
               "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": None if owner[i] < 0 else limits[owner[i]].cl,
               "ucl": None if owner[i] < 0 else limits[owner[i]].ucl, "lcl": None if owner[i] < 0 else limits[owner[i]].lcl,
               "subgroup_id": None, "n": None, "xbar": None} for i in keep]
    open_count = None
    if k and limits:
        it = pd.to_datetime(f["INSPECTED_AT"]).to_numpy()
        since = int(round(float(f["SAMPLE_SIZE"].to_numpy(dtype="float64")[it > np.datetime64(times.iloc[-1])].sum())))
        open_count = {"since_last_defective": since, "above_ucl": bool(since > limits[-1].ucl)}
    return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": True, "bad_subgroup_ids": [],
                    "warnings": warnings, "ratio": None, "normality_warning": None, "autocorrelation": None, "sigma_mr": None,
                    "ratio_overall_to_mr": None, "open_count": open_count}, lrows.query_id, None)


async def _assert_weights_not_split(chart, b_from, b_to) -> None:
    """A baseline that spans the moment a class weight changed mixes two weightings: 409 BASELINE_SPLIT_REQUIRED (the baseline must start after the change)."""
    import json as _json
    if b_from is None or b_to is None:
        return
    fr = (await repo.fetch_audit_by_action("DEFECT_CLASSES_CHANGED")).frame
    for _, r in fr.iterrows():
        if str(r["ENTITY_TYPE"]) != "PARAMETER" or str(r["ENTITY_ID"]) != str(chart["PARAM_ID"]):
            continue
        det = r["DETAILS"]
        det = _json.loads(det) if isinstance(det, str) else (det or {})
        eff = pd.Timestamp(det.get("effective_from") or r["EVENT_AT"])
        if b_from < eff <= b_to:
            raise PreconditionFailed("BASELINE_SPLIT_REQUIRED", f"The defect-class weights changed at {eff.isoformat()} inside the baseline window: use a baseline that starts after the change",
                                     effective_from=eff.isoformat())


async def _demerit_inputs(chart, lo: datetime, hi: datetime):
    """(inspections, {class name: counts aligned to the inspections}, {class name: weight}, query id). Inspections are validated as for the C
    chart (DEFECTS is not used here: the per-class counts are). A class missing for an inspection counts 0; a count row of a class that is
    not in DIM_DEFECT_CLASS, or a negative / fractional count, is 400 INVALID_INSPECTION."""
    from app.spc.charts_attribute import InvalidCounts, validate_defect_counts
    f, qid = await _inspections(chart, lo, hi, "d")      # kind d: only the inspection size is checked
    cls = (await repo.fetch_defect_classes(chart["PARAM_ID"])).frame
    if len(cls) == 0:
        raise PreconditionFailed("NO_DEFECT_CLASSES", "The parameter has no defect classes (DIM_DEFECT_CLASS) for the demerit chart")
    names = {int(i): str(n) for i, n in zip(cls["DEFECT_CLASS_ID"], cls["NAME"])}
    weights = {str(n): float(w) for n, w in zip(cls["NAME"], cls["WEIGHT"])}
    raw = (await repo.fetch_defect_counts(chart["PARAM_ID"], lo, hi)).frame
    ids = [int(i) for i in f["INSPECTION_ID"]]
    pos = {i: k for k, i in enumerate(ids)}
    counts = {n: np.zeros(len(ids)) for n in weights}
    bad = []
    for iid, cid, cnt in zip(raw["INSPECTION_ID"], raw["DEFECT_CLASS_ID"], raw["DEFECT_COUNT"]):
        if int(cid) not in names:
            bad.append(int(iid))
        elif int(iid) in pos:
            counts[names[int(cid)]][pos[int(iid)]] += float(cnt)
    try:
        for c in counts.values():
            validate_defect_counts(c)
    except InvalidCounts as e:
        bad += [ids[i] for i in e.rows]
    if bad:
        raise InvalidInspection(f"unknown defect class or invalid count: inspection ids {sorted(set(bad))[:10]}", sorted(set(bad)))
    return f, counts, weights, qid


async def _d_points(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime):
    from app.spc.charts_attribute import demerit_d_chart
    from app.spc.series import _owners
    f, counts, weights, qid = await _demerit_inputs(chart, t_from, t_to)
    n = f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    bcounts, bn = counts, n
    if b_from is not None and b_to is not None:
        await _assert_weights_not_split(chart, b_from, b_to)
        bf, bcounts, _w, _q = await _demerit_inputs(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
        bn = bf["SAMPLE_SIZE"].to_numpy(dtype="float64")
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    frozen = bool(limits)
    if not frozen and len(bn):
        try:
            base = demerit_d_chart(weights, bcounts, bn, baseline_counts=bcounts, baseline_units=bn)
            limits = [SeriesLimit(None, base.center, 0.0, 0.0, float(np.sqrt(base.var_sum)), "demerit_poisson", True, None, None)]
        except ZeroVariance:
            pass
    times = pd.Series(pd.to_datetime(f["INSPECTED_AT"])).reset_index(drop=True)
    owner = _owners(times, limits)
    k = len(f)
    total, value, zz, sg = [0.0] * k, [0.0] * k, [None] * k, [[] for _ in range(k)]
    ucl, lcl, clamp = [None] * k, [None] * k, [None] * k
    critical = set(appconfig.get_demerit_critical_classes())
    for kk, lim in enumerate(limits):
        lim.var_sum, lim.weights = float(lim.sigma ** 2), weights
        idx = np.flatnonzero(owner == kk)
        if len(idx) == 0:
            continue
        r = demerit_d_chart(weights, {j: c[idx] for j, c in counts.items()}, n[idx], center=lim.cl, var_sum=lim.var_sum)
        for q, pos in enumerate(idx):
            total[pos], value[pos], zz[pos] = float(r.demerits_total[q]), float(r.value[q]), float(r.z[q])
            ucl[pos], lcl[pos], clamp[pos] = float(r.ucl[q]), float(r.lcl[q]), bool(r.lcl_is_clamped[q])
        if lim.is_trial:
            continue
        custom = None
        if chart["RULE_SET"] == rules.CUSTOM:
            cr = await repo.fetch_chart_rules(chart_id)
            custom = [{"rule_code": x["RULE_CODE"], "enabled": bool(x["ENABLED"]), "params": x["PARAMS"]}
                      for x in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]
        for s_ in rules.evaluate(np.asarray([zz[i] for i in idx]), 0.0, 1.0, chart["RULE_SET"], 3.0, -3.0,
                                 chart_type=chart["CHART_TYPE"], custom_rules=custom,
                                 limit_comparison=appconfig.get_limit_comparison()):
            sg[idx[s_["point_index"]]].append({
                "rule_code": s_["rule_code"], "side": s_["side"], "severity": s_["severity"],
                "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[idx[j]]) for j in s_["pattern_indices"]]})
    for pos in range(k):                                      # a critical defect raises its own alert, owned limits or not
        if any(counts[j][pos] > 0 for j in critical if j in counts):
            sg[pos].append({"rule_code": "D_CRITICAL_DEFECT", "side": "UPPER", "severity": "high",
                            "pattern_point_ids": [int(f["INSPECTION_ID"].iloc[pos])]})
    points = [{"point_id": int(f["INSPECTION_ID"].iloc[i]), "inspection_id": int(f["INSPECTION_ID"].iloc[i]), "t": times.iloc[i],
               "units": float(n[i]), "demerits_total": total[i], "by_class": {j: int(c[i]) for j, c in counts.items()},
               "value": value[i], "z": zz[i], "z_reason_code": None if zz[i] is not None else "NO_LIMITS", "signals": sg[i],
               "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
               "cl": None if owner[i] < 0 else limits[owner[i]].cl, "ucl": ucl[i], "lcl": lcl[i], "subgroup_id": None, "xbar": None}
              for i in range(k)]
    return {"points": points, "limits": limits, "frozen": frozen, "qid": qid, "counts": None}


async def _build_d_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    e = await _d_points(chart, ctype, chart_id, t_from, t_to)
    return Outcome({"points": e["points"], "limits": e["limits"], "chart_type": ctype.code, "spread_in_control": True,
                    "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None, "autocorrelation": None,
                    "sigma_mr": None, "ratio_overall_to_mr": None}, e["qid"], None)


async def _build_t_series(chart, ctype, chart_id: int, t_from: datetime, t_to: datetime) -> Outcome:
    """T chart: individuals chart on y = interval^(1/3.6) between successive events. point.value is y, point.raw_value the interval in the
    configured time unit. Limits (cl / ucl / lcl) are in y, cl_time / ucl_time / lcl_time back-transformed. A beyond-limit signal needs
    y strictly beyond a limit (APP_CONFIG.LIMIT_COMPARISON); the low side is skipped when LCL_y <= 0. Intervals of 0 are kept and warned."""
    from app.spc.charts_attribute import t_chart, t_back_transform, t_transform
    from app.spc.series import _owners
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    has_base = b_from is not None and b_to is not None
    lo = min(b_from.to_pydatetime(), t_from) if has_base else t_from
    ev, gaps, secs = await _g_events(chart, lo, t_to, continuous=True)
    times = pd.Series(ev["STARTED_AT"]).reset_index(drop=True)
    base_gaps = [g for g, t in zip(gaps, times) if g is not None and (not has_base or (b_from <= t < b_to))]
    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    limits = await _frozen_limits(chart, ctype, lrows)
    if not limits and len(base_gaps) >= 2:
        try:
            r = t_chart(base_gaps)
            limits = [SeriesLimit(None, r.cl_y, r.ucl_y, r.lcl_y, r.sigma_y, "t_transform_mr", True, None, None)]
        except ZeroVariance:
            pass
    owner = _owners(times, limits)
    strict = appconfig.get_limit_comparison() == "strict"
    k = len(ev)
    sg = [[] for _ in range(k)]
    for kk, lim in enumerate(limits):
        lim.cl_time, lim.ucl_time, lim.lcl_time = (None if np.isnan(v) else float(v) for v in
                                                    (t_back_transform(lim.cl), t_back_transform(lim.ucl), t_back_transform(max(lim.lcl, 0.0))))
        lim.lcl_is_clamped, lim.transform = bool(lim.lcl <= 0.0), "t^(1/3.6)"
        if lim.is_trial or lim.baseline_is_trial:
            continue
        for i in np.flatnonzero(owner == kk):
            if gaps[i] is None:
                continue
            y = float(t_transform([gaps[i]])[0])
            hi_ = y > lim.ucl if strict else y >= lim.ucl
            lo_ = (not lim.lcl_is_clamped) and (y < lim.lcl if strict else y <= lim.lcl)
            for flag, side in ((hi_, "UPPER"), (lo_, "LOWER")):
                if flag:
                    sg[i].append({"rule_code": "beyond_limit", "side": side, "severity": "high", "pattern_point_ids": [int(ev["EVENT_ID"].iloc[i])]})
    keep = [i for i in range(k) if gaps[i] is not None and times.iloc[i] >= pd.Timestamp(t_from)]
    points = []
    for i in keep:
        o = owner[i]
        points.append({"point_id": int(ev["EVENT_ID"].iloc[i]), "event_id": int(ev["EVENT_ID"].iloc[i]), "t": times.iloc[i],
                       "value": float(t_transform([gaps[i]])[0]), "raw_value": float(gaps[i]), "z": None, "z_reason_code": None,
                       "signals": sg[i], "is_excluded": False, "limit_id": None if o < 0 else limits[o].limit_id,
                       "cl": None if o < 0 else limits[o].cl, "ucl": None if o < 0 else limits[o].ucl,
                       "lcl": None if o < 0 else limits[o].lcl, "subgroup_id": None, "n": None, "xbar": None})
    open_interval = None
    if k and limits:
        last = limits[-1]
        since = float((pd.Timestamp(t_to) - times.iloc[-1]).total_seconds() / secs)
        open_interval = {"time_since_last": since, "above_ucl": bool(since > last.ucl_time)}
    dup = [p["event_id"] for p in points if p["raw_value"] == 0.0]
    from app.spc.charts_attribute import exponential_fit_warning
    warnings = (["POSSIBLE_DUPLICATE_EVENT"] if dup else []) + (["NOT_EXPONENTIAL"] if exponential_fit_warning(base_gaps) else [])         + (["OVERFLOW_BACK_TRANSFORM"] if any(l.ucl_time is None for l in limits) else [])
    return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": True, "bad_subgroup_ids": [],
                    "warnings": warnings, "ratio": None, "normality_warning": None,
                    "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None, "open_interval": open_interval},
                   lrows.query_id, None)


async def build_series(chart_id: int, t_from: datetime, t_to: datetime, sigma_method: str | None = None,
                       limit_form: str = "exact", view: str = "standard", p0: float | None = None) -> Outcome:
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    if view != "standard" and not ((view == "vmask" and ctype.cusum) or (view == "moving_cl" and ctype.ewma_pred)):
        raise InvalidInput(f"view={view} is not available for chart type {ctype.code}")
    if ctype.g_chart:
        if limit_form not in ("exact", "probability", "three_sigma"):
            raise InvalidInput("limit_form for a G chart is 'probability' (default) or 'three_sigma'")
        limit_form = "probability" if limit_form == "exact" else limit_form
    elif ctype.ewma:
        if limit_form not in ("exact", "steady_state"):
            raise InvalidInput("limit_form for an EWMA chart is 'exact' or 'steady_state'")
    elif ctype.p_chart or ctype.np_chart or ctype.c_chart or ctype.u_chart:
        if limit_form not in ("exact", "probability"):
            raise InvalidInput("limit_form for a P / NP / C / U chart is 'exact' (3-sigma limits, default) or 'probability' (exact binomial / Poisson limits)")
    elif limit_form != "exact":
        raise InvalidInput(f"limit_form is available for EWMA, G and P / NP / C / U charts only, not {ctype.code}")
    if ctype.trend:
        _method_args(ctype, sigma_method, chart)
        return await _build_trend_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.residual:
        _method_args(ctype, sigma_method, chart)
        return await _build_residual_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.zmr:
        _method_args(ctype, sigma_method, chart)
        return await _build_zmr_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.zone:
        return await _build_zone_series(chart, ctype, chart_id, t_from, t_to, sigma_method)
    if ctype.levey:
        _method_args(ctype, sigma_method, chart)
        return await _build_lj_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.ewma:
        _method_args(ctype, sigma_method, chart)
        return await _build_ewma_series(chart, ctype, chart_id, t_from, t_to, limit_form)
    if ctype.ccc:
        _method_args(ctype, sigma_method, chart)
        return await _build_ccc_series(chart, ctype, chart_id, t_from, t_to, p0)
    if ctype.d_chart:
        _method_args(ctype, sigma_method, chart)
        return await _build_d_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.t_chart:
        _method_args(ctype, sigma_method, chart)
        return await _build_t_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.g_chart:
        _method_args(ctype, sigma_method, chart)
        return await _build_g_series(chart, ctype, chart_id, t_from, t_to, limit_form)
    if ctype.zattr:
        _method_args(ctype, sigma_method, chart)
        return await _build_zattr_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.laney:
        _method_args(ctype, sigma_method, chart)
        return await _build_laney_series(chart, ctype, chart_id, t_from, t_to)
    if ctype.u_chart:
        _method_args(ctype, sigma_method, chart)
        out = await _build_u_series(chart, ctype, chart_id, t_from, t_to)
        return _apply_exact_limits(ctype, out) if limit_form == "probability" else out
    if ctype.c_chart:
        _method_args(ctype, sigma_method, chart)
        out = await _build_c_series(chart, ctype, chart_id, t_from, t_to)
        return _apply_exact_limits(ctype, out) if limit_form == "probability" else out
    if ctype.np_chart:
        _method_args(ctype, sigma_method, chart)
        out = await _build_np_series(chart, ctype, chart_id, t_from, t_to)
        return _apply_exact_limits(ctype, out) if limit_form == "probability" else out
    if ctype.p_chart:
        _method_args(ctype, sigma_method, chart)
        out = await _build_p_series(chart, ctype, chart_id, t_from, t_to)
        return _apply_exact_limits(ctype, out) if limit_form == "probability" else out
    if ctype.ewma_pred:
        _method_args(ctype, sigma_method, chart)
        return await _build_pred_series(chart, ctype, chart_id, t_from, t_to, view)
    if ctype.cusum:
        _method_args(ctype, sigma_method, chart)
        return await _build_cusum_series(chart, ctype, chart_id, t_from, t_to, view)

    # Individuals chart: excluded points are returned, flagged. Subgroup chart: excluded readings are left out of their subgroup.
    m = await load_measurements(chart, t_from, t_to, apply_exclusions=ctype.subgroup_chart)
    _single_stream(ctype, m.frame)
    pts = ctype.plot_points(m.frame)
    method_args = _method_args(ctype, sigma_method, chart)
    if ctype.check is not None:
        ctype.check(pts)                    # n = 1 -> 400, unequal sizes -> 409
    if ctype.subgroup_chart:
        excluded = [False] * len(pts.values)
    else:
        ex = (await repo.select_exclusion_reasons(chart["PARAM_ID"], t_from, t_to, None, None)).frame
        ex_ids = {int(i) for i in ex["MEASUREMENT_ID"]}
        excluded = [int(i) in ex_ids for i in pts.point_ids]

    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    qid = lrows.query_id
    limits: list[SeriesLimit] = await _frozen_limits(chart, ctype, lrows)
    if not limits:  # no frozen row: trial limits over the requested window, and no signals
        try:
            tl = await executor.run_light(ctype.limits_for, pts, *method_args)
            ref = tl.sigma_method in ctype.reference_n_methods
            limits = [SeriesLimit(None, tl.cl, tl.ucl, tl.lcl, tl.sigma, tl.sigma_method, True, None, None, None, False,
                                  tl.sigma_method in ctype.per_point_methods or ref, int(pts.n[0]) if ref else None)]
        except (InsufficientData, ZeroVariance):  # too few points, or no spread: no limits to show
            pass

    if ctype.uses_span:                 # moving average chart: MA / w_eff / per-point limits, beyond_limit only
        w = _span(chart)
        points = await executor.run_light(assemble_mamr_series, pts.point_ids, pts.times, pts.values, limits, w,
                                          appconfig.get_mamr_gap_multiple(), appconfig.get_limit_comparison()) if len(pts.values) else []
        for l in limits:
            l.span = w
        return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": True,
                        "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": None,
                        "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None}, qid, m.counts)

    if ctype.probability_limits:        # S^2 chart: chi-square limits per point, beyond_limit only, no z
        points = await executor.run_light(assemble_s2_series, pts.point_ids, pts.subgroup_ids, pts.times, pts.values,
                                          pts.n, limits, appconfig.get_limit_comparison()) if len(pts.values) else []
        from app.spc.charts_variables import normality_warning
        S2_ALPHA = appconfig.get_s2_alpha()
        for l in limits:
            l.alpha, l.df = S2_ALPHA, (float(pts.n[0] - 1) if len(pts.n) else None)
        b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
        frame = m.frame
        if b_from is not None and b_to is not None:
            frame = (await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame
        frame = frame[frame["SUBGROUP_KEY"].notna() & ~frame["SUBGROUP_INCOMPLETE"].astype(bool)]
        nw = await executor.run_light(normality_warning, frame["VALUE"].to_numpy(dtype="float64"), frame["SUBGROUP_KEY"].tolist())
        return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": True,
                        "bad_subgroup_ids": [], "warnings": [], "ratio": None, "normality_warning": nw,
                        "autocorrelation": None, "sigma_mr": None, "ratio_overall_to_mr": None}, qid, m.counts)

    custom = None
    if chart["RULE_SET"] == rules.CUSTOM and any(not l.is_trial for l in limits):
        cr = await repo.fetch_chart_rules(chart_id)
        qid = cr.query_id
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]

    rule_set, custom = _rule_plan(chart, ctype, custom)
    points = await executor.run_light(
        assemble_series, pts.point_ids, pts.times, pts.values, limits, rule_set, chart["CHART_TYPE"], custom,
        appconfig.get_limit_comparison(), excluded,
        pts.n, pts.subgroup_ids, pts.s,
    )
    in_control, bad_ids, warnings, ratio, ratio_reason = True, [], [], None, None
    suspect = []
    if ctype.range_flag and len(pts.values):    # midrange chart: flag, do not block
        _, flagged = await executor.run_light(spread_gate, pts.times, pts.r, pts.n, limits, appconfig.get_limit_comparison(), "range")
        for i in flagged:
            points[i]["range_out_of_control"] = True
        suspect = [int(pts.subgroup_ids[i]) for i in flagged]
        if flagged:
            warnings.append("RANGE_OUTLIER_IN_SUBGROUP")
    if ctype.spread_gate == "range" and len(pts.values):
        if await _inadequate_resolution(chart, ctype, pts):
            warnings.append("INADEQUATE_RESOLUTION")
    if ctype.between_diagnostics:     # between-subgroup chart: does it earn its keep? Judged on the baseline subgroups
        from app.spc.charts_variables import x_bar_chart_with_between_subgroup_limits as between
        base = pts
        b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
        if b_from is not None and b_to is not None:
            base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame)
        try:
            d = await executor.run_light(between, base.values, base.s, base.n, "mr_of_means", base.r)
            ratio = d.ratio_between_to_within
            ratio_reason = d.ratio_reason_code
            if d.standard_limits_adequate:
                warnings.append("STANDARD_LIMITS_ADEQUATE")
            if d.methods_differ:
                warnings.append("SIGMA_METHODS_DIFFER")
        except (InsufficientData, ZeroVariance):
            pass
    if ctype.spread_gate and len(pts.values):
        spread = pts.r if ctype.spread_gate == "range" else pts.s
        in_control, bad = await executor.run_light(spread_gate, pts.times, spread, pts.n, limits,
                                                   appconfig.get_limit_comparison(), ctype.spread_gate)
        bad_ids = [int(pts.subgroup_ids[i]) for i in bad]
        if not in_control:   # hard gate: no X-bar signals while the range chart is out of control
            for p in points:
                p["signals"] = []
        from app.spc.charts_variables import XBAR_S_ADVICE_ABOVE_N
        if ctype.spread_gate == "range" and int(pts.n[0]) > XBAR_S_ADVICE_ABOVE_N:
            warnings.append("USE_XBAR_S")
    autocorr, normality, sigma_mr, ratio_o, trend_check = None, None, None, None, None
    suspect = suspect if ctype.range_flag else None
    if ctype.individuals:       # I chart: moving ranges, and notices judged on the baseline readings
        from app.spc.charts_variables import autocorrelation_check, readings_normality_warning
        prev = None
        for p in points:
            p["measurement_id"] = p["point_id"]
            p["mr"] = None if (prev is None or p["is_excluded"]) else abs(p["value"] - prev)
            if not p["is_excluded"]:
                prev = p["value"]
        base = pts.values
        b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
        if b_from is not None and b_to is not None:
            base = ctype.plot_points((await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())).frame).values
        r1, warn = await executor.run_light(autocorrelation_check, base)
        autocorr = {"r1": r1, "warning": warn}
        normality = await executor.run_light(readings_normality_warning, base)
        if ctype.overall_limits:
            from app.spc.charts_variables import i_chart_with_overall_limits as overall
            try:
                o = await executor.run_light(overall, base)
                sigma_mr, ratio_o = o.sigma_mr, o.ratio_overall_to_mr
                if o.suggest_i_mr:
                    warnings.append("USE_I_MR")
                if o.runs_test_failed:
                    warnings.append("BASELINE_RUNS_TEST_FAILED")
                from app.spc.charts_variables import runs_test_median
                rt = runs_test_median(base)
                trend_check = {"runs_test_failed": o.runs_test_failed, "z": None if rt is None else float(rt[0]),
                               "s_inflated": bool(o.runs_test_failed),        # a step change or drift is inside s: the limits are too wide
                               "note": "s contains the drift or step change: the chart cannot see slow drift" if o.runs_test_failed else None}
            except (InsufficientData, ZeroVariance):
                pass
    return Outcome({"points": points, "limits": limits, "chart_type": ctype.code, "spread_in_control": in_control,
                    "bad_subgroup_ids": bad_ids, "warnings": warnings, "ratio": ratio, "ratio_reason": ratio_reason,
                    "normality_warning": normality, "autocorrelation": autocorr,
                    "sigma_mr": sigma_mr, "ratio_overall_to_mr": ratio_o, "trend_check": trend_check, "suspect_subgroups": suspect}, qid, m.counts)


SIDE_TO_API = {"UPPER": "high", "LOWER": "low", None: None}


def none_if_na(v):
    """None for NULL / NaN / NaT; a pandas Timestamp becomes a datetime."""
    if v is None or (not isinstance(v, (str, bool)) and pd.isna(v)):
        return None
    return v.to_pydatetime() if hasattr(v, "to_pydatetime") else v


async def acknowledge_signal(chart_id: int, signal_id: int, user: str, note: str | None) -> Outcome:
    """Record who acknowledged a stored signal and when (once: a second acknowledgement is 409 SIGNAL_ALREADY_ACKNOWLEDGED)."""
    await _chart_or_404(chart_id)
    cur = await repo.fetch_signal(chart_id, signal_id)
    if cur.row is None:
        raise SignalNotFound(signal_id)
    if none_if_na(cur.row.get("ACKNOWLEDGED_BY")) is not None:
        raise PreconditionFailed("SIGNAL_ALREADY_ACKNOWLEDGED", f"Signal {signal_id} was acknowledged by {cur.row['ACKNOWLEDGED_BY']}")
    at = datetime.now(timezone.utc)
    res = await repo.acknowledge_signal(chart_id, signal_id, user, note, at)
    if not res.row or not res.row.get("updated"):
        raise PreconditionFailed("SIGNAL_ALREADY_ACKNOWLEDGED", f"Signal {signal_id} was acknowledged meanwhile")
    return Outcome({"signal_id": signal_id, "chart_id": chart_id, "point_id": str(int(cur.row["POINT_ID"])), "rule_code": cur.row["RULE_CODE"],
                    "acknowledged_by": user, "acknowledged_at": at, "acknowledge_note": note}, res.query_id)


_VALUE_RULES = frozenset({"EWMA", "CUSUM", "CUSUM_HIGH", "CUSUM_LOW", "beyond_limit"})


def check_rule_applicable(ctype, rule_code: str | None) -> None:
    """Zone and run rules assume independent normal points: on an EWMA / CUSUM chart (smoothed or cumulative values) only the chart's own
    decision rule applies. Another rule code raises 400 RULE_NOT_APPLICABLE."""
    if rule_code is None:
        return
    if (ctype.ewma or ctype.cusum or ctype.ewma_pred) and rule_code not in _VALUE_RULES:
        from app.errors import RuleNotApplicable
        raise RuleNotApplicable(f"rule {rule_code!r} is a zone / run rule and is never applied to {ctype.code} values (only {sorted(_VALUE_RULES)})")


def _not_frozen(chart_id: int) -> PreconditionFailed:
    return PreconditionFailed("LIMITS_NOT_FROZEN", f"Chart {chart_id} has no frozen limits for this window: freeze limits first; no signals are evaluated or stored")


async def evaluate_signals(chart_id: int, t_from: datetime, t_to: datetime, rule_code: str | None = None) -> tuple[dict[str, Any], list[dict], PrepareCounts]:
    """The signals of the window against the frozen limit rows, READ ONLY: nothing is stored. Returns (chart row, signal records, prepare counts)
    and raises what get_signals raises. `rule_code` is only checked here; the records are never filtered by it."""
    if not t_from < t_to:
        raise InvalidInput("'from' must be before 'to'")
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    check_rule_applicable(ctype, rule_code)
    if rule_code is not None and rule_code not in rules.RULES:
        raise InvalidInput(f"unknown rule_code {rule_code!r}")
    if ctype.p_chart or ctype.np_chart or ctype.c_chart or ctype.u_chart or ctype.laney or ctype.zattr or ctype.g_chart or ctype.t_chart or ctype.d_chart or ctype.ccc:
        raise InvalidInput("stored signals are not available for attribute charts yet; the signals are in /series")
    if ctype.zmr:
        from app.spc.series import assemble_zmr_series
        c = await _zmr_context(chart, ctype, chart_id, t_from, t_to)
        if not c["frozen"]:
            raise _not_frozen(chart_id)
        pp = c["pts"]
        zp = await executor.run_light(assemble_zmr_series, pp.point_ids, pp.times, pp.values, c["products"], c["zr"],
                                      c["limits"], chart["RULE_SET"], chart["CHART_TYPE"], c["custom"],
                                      appconfig.get_limit_comparison()) if len(pp.values) else []
        tp = {"points": zp, "qid": c["qid"], "counts": c["counts"], "frozen": True}
    elif ctype.ewma_pred:
        tp = await _pred_points(chart, ctype, chart_id, t_from, t_to)
        if not tp["frozen"]:
            raise _not_frozen(chart_id)
    elif ctype.cusum:
        tp = await _cusum_points(chart, ctype, chart_id, t_from, t_to)
        if not tp["frozen"]:
            raise _not_frozen(chart_id)
    elif ctype.ewma:
        tp = await _ewma_points(chart, ctype, chart_id, t_from, t_to)
        if not tp["frozen"]:
            raise _not_frozen(chart_id)
    elif ctype.levey:
        tp = await _lj_points(chart, ctype, chart_id, t_from, t_to)
        if not tp["frozen"]:
            raise _not_frozen(chart_id)
    elif ctype.zone:
        tp = await _zone_points(chart, ctype, chart_id, t_from, t_to)
        if not tp["frozen"]:
            raise _not_frozen(chart_id)
    elif ctype.trend or ctype.residual:
        tp = await (_trend_fit_and_points if ctype.trend else _residual_fit_and_points)(chart, ctype, chart_id, t_from, t_to)
        if not tp["frozen"]:
            raise _not_frozen(chart_id)
    else:
        tp = None
    if tp is not None:
        records = [{"point_id": p["point_id"], "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                    "limit_id": p["limit_id"], "pattern_point_ids": sg["pattern_point_ids"]}
                   for p in tp["points"] for sg in p["signals"]]
        return chart, records, tp["counts"]
    m = await load_measurements(chart, t_from, t_to)
    pts = ctype.plot_points(m.frame)
    if ctype.check is not None:
        ctype.check(pts)

    lrows = await repo.fetch_limits(chart_id, t_from, t_to)
    if len(lrows.frame) == 0:  # no frozen limits: nothing is evaluated and nothing is stored
        raise _not_frozen(chart_id)
    limits = await _frozen_limits(chart, ctype, lrows)

    custom = None
    if chart["RULE_SET"] == rules.CUSTOM:
        cr = await repo.fetch_chart_rules(chart_id)
        custom = [{"rule_code": r["RULE_CODE"], "enabled": bool(r["ENABLED"]), "params": r["PARAMS"]}
                  for r in cr.frame.astype(object).where(cr.frame.notna(), None).to_dict("records")]

    rule_set, custom = _rule_plan(chart, ctype, custom)
    if ctype.uses_span:
        mp = await executor.run_light(assemble_mamr_series, pts.point_ids, pts.times, pts.values, limits, _span(chart),
                                      appconfig.get_mamr_gap_multiple(), appconfig.get_limit_comparison())
        records = [{"point_id": p["point_id"], "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                    "limit_id": p["limit_id"], "pattern_point_ids": sg["pattern_point_ids"]}
                   for p in mp for sg in p["signals"]]
    else:
        records = await executor.run_light(
            signal_records, pts.point_ids, pts.times, pts.values, limits, rule_set, chart["CHART_TYPE"], custom,
            appconfig.get_limit_comparison(), pts.n,
        )
    if ctype.spread_gate and len(pts.values):   # same hard gate as /series: nothing is stored while the range chart is out
        spread = pts.r if ctype.spread_gate == "range" else pts.s
        if not (await executor.run_light(spread_gate, pts.times, spread, pts.n, limits, appconfig.get_limit_comparison(),
                                         ctype.spread_gate))[0]:
            records = []
    return chart, records, m.counts


async def get_signals(chart_id: int, t_from: datetime, t_to: datetime, rule_code: str | None) -> Outcome:
    """Evaluate the window against the frozen limit rows, store the result (replacing the window's old
    signals in one transaction), then return the stored rows (filtered by rule_code)."""
    chart, records, counts = await evaluate_signals(chart_id, t_from, t_to, rule_code)
    detected_at = datetime.now(timezone.utc)
    await repo.insert_signals(
        chart_id, [{**r, "detected_at": detected_at} for r in records],
        window=(chart["PARAM_ID"], t_from, t_to),
    )
    stored = await repo.fetch_signals(chart_id, chart["PARAM_ID"], t_from, t_to, rule_code)
    return Outcome(stored.frame.astype(object).where(stored.frame.notna(), None).to_dict("records"),
                   stored.query_id, counts)
