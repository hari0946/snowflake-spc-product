from datetime import datetime
from typing import Any

import pandas as pd

from app import executor
from app.db import repo
from app.errors import ConstantsVersionNotFound, InvalidInput, ParameterNotFound, PreconditionFailed
from app.services.basic_stats import _no_subgroups
from app.services.charts import Outcome, _chart_or_404, _chart_type, _ts
from app.services.measurements import load_measurements
from app.spc import basic_stats, constants
from app.spc import subgroups as sg


async def subgroups_of_parameter(param_id: int, n: int, t_from: datetime, t_to: datetime,
                                 machine_id: Any, product_id: Any) -> Outcome:
    if n < 2:
        raise InvalidInput("n must be at least 2: a single reading is not a subgroup (use the individuals chart, I-MR)")
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    frame = m.frame
    ids, times, values = frame["MEASUREMENT_ID"].tolist(), frame["MEASURED_AT"].tolist(), frame["VALUE"].to_numpy(dtype="float64")

    if frame["SUBGROUP_KEY"].notna().any():                         # the source system recorded subgroups
        result = await executor.run_light(sg.recorded_subgroups, ids, times, values, frame["SUBGROUP_KEY"].tolist())
    else:
        events = (await repo.fetch_events(machine_id, t_from, t_to)).frame
        breaks = [pd.Timestamp(s) for e, s in zip(events["EVENT_TYPE"], events["STARTED_AT"]) if sg.is_break_event(e) and pd.notna(s)]
        result = await executor.run_light(sg.sequential_subgroups, ids, times, values, n, breaks)   # k = 0 -> 422
    return Outcome(vars(result) | {"subgroups": [vars(s) for s in result.subgroups]}, m.query_ids[-1], m.counts)


async def subgroup_stats_of_parameter(param_id: int, subgroup_size: int | None, subgroup_seconds: int | None,
                                      t_from: datetime, t_to: datetime, machine_id: Any, product_id: Any) -> Outcome:
    """Subgroups come from SUBGROUP_ID where the data has it, otherwise from exactly one of subgroup_size / subgroup_seconds."""
    if (subgroup_size is None) == (subgroup_seconds is None):
        raise InvalidInput("exactly one of subgroup_size or subgroup_seconds is required")
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    chart = _no_subgroups(param_id)
    chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                 SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    f = m.frame
    r = await executor.run_light(sg.subgroup_mean_range_and_standard_deviation,      # no readings -> 422
                                 f["VALUE"].to_numpy(dtype="float64"), f["SUBGROUP_KEY"].tolist(), f["MEASURED_AT"].tolist())
    return Outcome({"points": [vars(p) for p in r.points], "has_unequal_n": r.has_unequal_n}, m.query_ids[-1], m.counts)


async def centre_lines_of_chart(chart_id: int) -> Outcome:
    """Centre lines over the chart's baseline subgroups: the BASELINE_FROM/BASELINE_TO window and the chart's own subgroup
    rule (CTRL_CHART_CONFIG). Readings are cleaned first (excluded / bad-quality / null readings are dropped), then grouped."""
    chart = (await _chart_or_404(chart_id)).row
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is None or b_to is None:
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    f = m.frame
    groups = basic_stats.split_by_key(f["VALUE"].to_numpy(dtype="float64"), f["SUBGROUP_KEY"].tolist())
    r = await executor.run_light(sg.grand_mean_and_average_spread, groups)             # k < 2 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


def constants_for(n: int, version: str | None) -> dict[str, Any]:
    """All SPC constants for subgroup size n at full precision. n outside 2..25 -> 400; an unknown version -> 404."""
    if n < constants.N_MIN:
        raise InvalidInput(f"n must be between {constants.N_MIN} and {constants.N_MAX}: no range exists for n = {n} "
                           "(individuals charts use the moving range, which is n = 2)")
    if n > constants.N_MAX:
        raise InvalidInput(f"n must be between {constants.N_MIN} and {constants.N_MAX}: for subgroups larger than "
                           f"{constants.N_MAX} use the S chart (S-based sigma)")
    if version is not None and version != constants.CONSTANTS_VERSION:
        raise ConstantsVersionNotFound(version, constants.CONSTANTS_VERSION)
    a2, a3 = sg.a2_and_a3(n)
    d3_factor, d4_factor, lcl_is_clamped = sg.d3_and_d4(n)
    b3_factor, b4_factor, s_lcl_is_clamped = sg.b3_and_b4(n)
    return {
        "n": n, "version": constants.CONSTANTS_VERSION, "d2": sg.d2_n(n), "d3": sg.d3_n(n), "c4": sg.c4_n(n),
        "A2": a2, "A3": a3, "D3": d3_factor, "D4": d4_factor, "lcl_is_clamped": lcl_is_clamped,
        "B3": b3_factor, "B4": b4_factor, "s_lcl_is_clamped": s_lcl_is_clamped, "E2": constants.E2(n), "A2_median": None,
    }


def c4_for(n: int, version: str | None) -> dict[str, Any]:
    """c4 for an arbitrary subgroup size n >= 2 (log-gamma, no upper limit). n < 2 -> 400; an unknown version -> 404."""
    if n < 2:
        raise InvalidInput(f"n must be an integer >= 2, got {n}: c4 needs at least two readings")
    if version is not None and version != constants.CONSTANTS_VERSION:
        raise ConstantsVersionNotFound(version, constants.CONSTANTS_VERSION)
    return {"n": n, "version": constants.CONSTANTS_VERSION, "c4": sg.c4_n(n)}


async def sigma_of_parameter(param_id: int, method: str, subgroup_size: int | None, subgroup_seconds: int | None,
                             t_from: datetime, t_to: datetime, machine_id: Any, product_id: Any) -> Outcome:
    """rbar, sbar, pooled and all need exactly one of subgroup_size / subgroup_seconds (recorded SUBGROUP_ID is used where
    present); mr and overall use the readings in time order and need none."""
    needs_subgroups = method == "all" or method in sg.SIGMA_SUBGROUP_METHODS
    if needs_subgroups and (subgroup_size is None) == (subgroup_seconds is None):
        raise InvalidInput(f"method={method} needs exactly one of subgroup_size or subgroup_seconds")
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    chart = _no_subgroups(param_id)
    if needs_subgroups:
        chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                     SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    f = m.frame
    values = f["VALUE"].to_numpy(dtype="float64")
    groups = basic_stats.split_by_key(values, f["SUBGROUP_KEY"].tolist()) if needs_subgroups else None
    try:
        r = await executor.run_light(sg.sigma_estimates, values, groups, method)          # no readings -> 422
    except sg.MethodNotApplicable as e:
        raise InvalidInput(str(e)) from None
    return Outcome({"estimates": [vars(e) for e in r.estimates], "overall_over_within": r.overall_over_within},
                   m.query_ids[-1], m.counts)


PROCESS_NOT_STABLE_SHARE = 0.10      # more than this share of the baseline excluded: the process is not shown to be stable


async def trial_limits_of_chart(chart_id: int) -> Outcome:
    """Phase I trial limits for the chart's baseline window and chart type. Read-only: nothing is written. Points listed
    in CTRL_EXCLUSION with a non-empty REASON have a documented cause: they are kept in the first pass and excluded only
    if they fall beyond the limits (bad-quality and NULL readings are still dropped)."""
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    if ctype.limits is None:
        raise InvalidInput(f"Trial limits are not available for chart type {ctype.code}")
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is None or b_to is None:
        raise PreconditionFailed("BASELINE_NOT_SET", "The chart has no baseline window (BASELINE_FROM/BASELINE_TO)")
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime(), apply_exclusions=False)
    pts = ctype.plot_points(m.frame)
    reasons = (await repo.select_exclusion_reasons(chart["PARAM_ID"], b_from.to_pydatetime(), b_to.to_pydatetime(), None, None)).frame
    with_cause = {int(i) for i, r in zip(reasons["MEASUREMENT_ID"], reasons["REASON"]) if pd.notna(r) and str(r).strip()}
    has_cause = [int(i) in with_cause for i in pts.point_ids]
    r = await executor.run_light(sg.trial_limits_phase_i, pts.point_ids.tolist(), pts.values, has_cause, ctype.limits)
    data = vars(r) | {"out_of_limit": [vars(o) for o in r.out_of_limit]}
    from app.spc import logic
    n_read = int(len(m.frame) - r.n_excluded * (len(m.frame) / max(1, len(pts.values))))
    data |= logic.how_much_data_for_limits(int(r.n_used), n_read) | {"n_points": int(r.n_used), "n_readings": n_read}
    data = {k: v for k, v in data.items() if k in ("pass_no", "cl", "ucl", "lcl", "sigma", "sigma_method", "n_used", "n_excluded", "out_of_limit", "baseline_status", "n_points",
                                                     "n_readings", "limit_status", "review_proposed")}
    try:
        from app.services import logic as lsvc
        data["warnings"] = ["MEASUREMENT_RESOLUTION"] if (await lsvc.resolution_check(chart_id)).data["status"] != "adequate" else []
    except Exception:           # noqa: BLE001  no resolution verdict for this chart type
        data["warnings"] = []
    total = int(r.n_used) + int(r.n_excluded)
    if total and r.n_excluded / total > PROCESS_NOT_STABLE_SHARE + 1e-12:     # more than about 10 % of the baseline had to go
        data["warnings"].append("PROCESS_NOT_STABLE")
    return Outcome(data, m.query_ids[-1], m.counts)
