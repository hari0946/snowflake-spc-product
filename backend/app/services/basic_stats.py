import math
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from app import executor
from app.db import repo
from app.appconfig import get_autocorr_r1_limit
from app.errors import ChartNotFound, InsufficientData, InvalidInput, LimitsNotFound, ParameterNotFound, PreconditionFailed
from app.services.charts import Outcome
from app.services.measurements import load_measurements
from app.spc import basic_stats
from app.spc.subgroups import is_break_event

SINGLE_READING_HINT = "single reading"


def _no_subgroups(param_id: int) -> dict[str, Any]:
    """Statistics over raw readings need no chart: subgroups are not used (mode 'column')."""
    return {"PARAM_ID": param_id, "SUBGROUP_MODE": "column", "SUBGROUP_SIZE": None, "SUBGROUP_SECONDS": None}


async def mean_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                            machine_id: Any = None, product_id: Any = None,
                            target_override: float | None = None) -> Outcome:
    """target_override (per call, never stored) replaces the parameter's stored TARGET when given."""
    param = (await repo.fetch_parameter(param_id)).row
    if param is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    value = await executor.run_light(basic_stats.mean, m.frame["VALUE"].to_numpy(dtype="float64"))  # n = 0 -> 422
    if target_override is not None:
        target = float(target_override)
    else:
        target = None if param["TARGET"] is None else float(param["TARGET"])
    data = {
        "param_id": param_id,
        "uom": param["UOM"] or "",
        "n": m.counts.n_used,
        "mean": value,
        "target": target,
        "deviation_from_target": None if target is None else round(value - target, 6),
        "hint": SINGLE_READING_HINT if m.counts.n_used == 1 else None,
    }
    return Outcome(data, m.query_ids[-1], m.counts)


async def median_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                              machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    values = m.frame["VALUE"].to_numpy(dtype="float64")
    med = await executor.run_light(basic_stats.median, values)   # n = 0 -> 422
    mean_value = await executor.run_light(basic_stats.mean, values)
    data = {"n": m.counts.n_used, "median": med, "mean": mean_value,
            "mean_minus_median": round(mean_value - med, 6),
            "is_interpolated": basic_stats.median_is_interpolated(values)}
    return Outcome(data, m.query_ids[-1], m.counts)


NO_RESOLUTION_HINT = "continuous data, mode not meaningful"       # RESOLUTION null, 0 or negative: exact values were grouped


async def mode_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                            machine_id: Any = None, product_id: Any = None) -> Outcome:
    param = (await repo.fetch_parameter(param_id)).row
    if param is None:
        raise ParameterNotFound(param_id)
    resolution = None if param["RESOLUTION"] is None else float(param["RESOLUTION"])
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    res = await executor.run_light(basic_stats.mode, m.frame["VALUE"].to_numpy(dtype="float64"), resolution)  # n = 0 -> 422
    data = {"n": res.n, "modes": res.modes, "mode_count": res.mode_count, "mode_share": res.mode_share,
            "n_distinct": res.n_distinct, "is_multimodal": res.is_multimodal, "display_mode": res.display_mode,
            "ties_truncated": res.ties_truncated, "tie_rule": basic_stats.TIE_RULE, "hint": None if res.resolution_applied else NO_RESOLUTION_HINT}
    return Outcome(data, m.query_ids[-1], m.counts)


async def range_of_parameter(param_id: int, by: str, subgroup_size: int | None, subgroup_seconds: int | None,
                             t_from: datetime, t_to: datetime, machine_id: Any = None,
                             product_id: Any = None) -> Outcome:
    """by='all': one range over every reading. by='subgroup': subgroups come from SUBGROUP_ID where the data has
    it, otherwise from exactly one of subgroup_size / subgroup_seconds."""
    if by == "subgroup" and (subgroup_size is None) == (subgroup_seconds is None):
        raise InvalidInput("by=subgroup needs exactly one of subgroup_size or subgroup_seconds")
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    chart = _no_subgroups(param_id)
    if by == "subgroup":
        chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                     SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    values = m.frame["VALUE"].to_numpy(dtype="float64")

    if by == "all":
        g = await executor.run_light(basic_stats.range_stat, values)          # n < 2 -> 422
        result = basic_stats.RangeResult([g], 0, None)
    else:
        result = await executor.run_light(basic_stats.ranges_by_subgroup, values, m.frame["SUBGROUP_KEY"].tolist())
        if not result.groups:                                                  # nothing with n >= 2
            sizes = m.frame["SUBGROUP_KEY"].dropna().value_counts()
            raise InsufficientData(int(sizes.max()) if len(sizes) else 0, 2)
    big = by == "subgroup" and any(g.n > basic_stats.RANGE_MAX_SUBGROUP for g in result.groups)
    data = {"groups": [{**vars(g), "range_not_recommended": by == "subgroup" and g.n > basic_stats.RANGE_MAX_SUBGROUP}
                       for g in result.groups],
            "n_skipped": result.n_skipped, "hint": result.hint,
            "range_not_recommended": big, "recommended_statistic": "S" if big else None}   # the statistic is never switched silently
    return Outcome(data, m.query_ids[-1], m.counts)


async def variance_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                machine_id: Any = None, product_id: Any = None) -> Outcome:
    param = (await repo.fetch_parameter(param_id)).row
    if param is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    variance = await executor.run_light(basic_stats.sample_variance, m.frame["VALUE"].to_numpy(dtype="float64"))  # n < 2 -> 422
    n = m.counts.n_used
    overflow = not math.isfinite(variance)                       # readings near 1e154 and above: the square overflows
    data = {"n": n, "df": n - 1, "variance": None if overflow else variance + 0.0,   # + 0.0: never report -0.0
            "reason_code": "OVERFLOW" if overflow else None, "uom_squared": basic_stats.square_unit(param["UOM"])}
    return Outcome(data, m.query_ids[-1], m.counts)


def _opt_float(v: Any) -> float | None:
    return None if v is None else float(v)


async def stddev_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                              machine_id: Any = None, product_id: Any = None, include_unbiased: bool = False) -> Outcome:
    param = (await repo.fetch_parameter(param_id)).row
    if param is None:
        raise ParameterNotFound(param_id)
    lsl, usl = _opt_float(param["LSL"]), _opt_float(param["USL"])
    if lsl is not None and usl is not None and not param["IS_ONE_SIDED"] and not (math.isfinite(lsl) and math.isfinite(usl) and lsl < usl):
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "LSL must be below USL on the parameter", lsl=lsl, usl=usl)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(                                       # n < 2 -> 422
        basic_stats.standard_deviation_summary, m.frame["VALUE"].to_numpy(dtype="float64"),
        lsl, usl, param["IS_ONE_SIDED"],
    )
    data = vars(r).copy()
    if not include_unbiased:
        data.pop("unbiased")                                            # absent unless asked for: no mixing of the two conventions
    return Outcome(data, m.query_ids[-1], m.counts)


async def population_variance_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                           machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.population_variance_and_standard_deviation,
                                 m.frame["VALUE"].to_numpy(dtype="float64"))      # n = 0 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def sem_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                           machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.standard_error_of_the_mean,
                                 m.frame["VALUE"].to_numpy(dtype="float64"), get_autocorr_r1_limit())      # n < 2 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def cv_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                          machine_id: Any = None, product_id: Any = None) -> Outcome:
    param = (await repo.fetch_parameter(param_id)).row
    if param is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.coefficient_of_variation, m.frame["VALUE"].to_numpy(dtype="float64"),
                                 _opt_float(param["RESOLUTION"]), param["UOM"])      # n < 2 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def skewness_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.skewness, m.frame["VALUE"].to_numpy(dtype="float64"))   # n < 3 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def kurtosis_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.excess_kurtosis, m.frame["VALUE"].to_numpy(dtype="float64"))   # n < 4 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def percentile_of_parameter(param_id: int, ps: list[float], t_from: datetime, t_to: datetime,
                                  machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.percentile, m.frame["VALUE"].to_numpy(dtype="float64"), ps)   # n < 2 -> 422
    return Outcome({"n": r.n, "method": r.method, "values": [vars(v) for v in r.values]}, m.query_ids[-1], m.counts)


async def quartiles_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                 machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.quartiles_and_iqr, m.frame["VALUE"].to_numpy(dtype="float64"))  # n < 4 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def mad_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                           machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.median_absolute_deviation_mad,
                                 m.frame["VALUE"].to_numpy(dtype="float64"))      # n < 4 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def _baseline_reference(chart_id: int | None, param_id: int, t_to: datetime) -> tuple[float, float]:
    """(CL, SIGMA) of the chart's frozen limit row whose validity period [VALID_FROM, VALID_TO) contains the window end."""
    if chart_id is None:
        raise InvalidInput("mode=baseline needs chart_id")
    chart = (await repo.fetch_chart(chart_id)).row
    if chart is None or int(chart["PARAM_ID"]) != param_id:
        raise ChartNotFound(chart_id)
    rows = (await repo.fetch_limits(chart_id, t_to, t_to + timedelta(microseconds=1))).frame
    if len(rows) == 0:
        raise LimitsNotFound(f"Chart {chart_id} has no frozen limit row valid at {t_to.isoformat()}")
    row = rows.iloc[-1]                                      # ordered by VALID_FROM, LIMIT_ID: the latest one
    if row["CL"] is None or row["SIGMA"] is None or row["CL"] != row["CL"] or row["SIGMA"] != row["SIGMA"]:
        raise LimitsNotFound(f"The frozen limit row {int(row['LIMIT_ID'])} has no CL or SIGMA")
    return float(row["CL"]), float(row["SIGMA"])


DESCRIPTIVE_Z_HINT = "not valid for outlier testing"


async def zscores_of_parameter(param_id: int, mode: str, chart_id: int | None, t_from: datetime, t_to: datetime,
                               machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    ref = await _baseline_reference(chart_id, param_id, t_to) if mode == "baseline" else None
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    values = m.frame["VALUE"].to_numpy(dtype="float64")
    if mode == "descriptive":
        mean_value, sigma = await executor.run_light(basic_stats.descriptive_reference, values)   # n < 2 -> 422
    else:
        if len(values) == 0:
            raise InsufficientData(0, 1)
        mean_value, sigma = ref
    zs = await executor.run_light(basic_stats.z_score, values, mean_value, sigma)
    zs = zs if zs is not None else [None] * len(values)
    points = [{"measurement_id": int(i), "measured_at": t.to_pydatetime(), "value": float(v), "z": z}
              for i, t, v, z in zip(m.frame["MEASUREMENT_ID"], m.frame["MEASURED_AT"], values, zs)]
    data = {"mode": mode, "mean": mean_value, "sigma": sigma, "points": points,
            "reason_code": "ZERO_VARIANCE" if sigma == 0.0 else None,
            "hint": DESCRIPTIVE_Z_HINT if mode == "descriptive" else None}
    return Outcome(data, m.query_ids[-1], m.counts)


async def moving_range_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                    machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)  # one stream, ordered by time, then id
    segments = None
    if len(m.frame):
        ev = (await repo.fetch_events(m.frame["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        breaks = sorted(pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if is_break_event(e) and pd.notna(st))
        if breaks:                                                  # a changeover / tool change splits the stream: no MR across it
            times = pd.to_datetime(m.frame["MEASURED_AT"]).to_numpy(dtype="datetime64[ns]")
            segments = np.searchsorted(np.array([b.to_datetime64() for b in breaks], dtype="datetime64[ns]"), times, side="right")
    r = await executor.run_light(basic_stats.moving_range, m.frame["VALUE"].to_numpy(dtype="float64"), segments)   # n < 2 -> 422
    points = [{"measurement_id": int(i), "measured_at": t.to_pydatetime(), "mr": mr}
              for i, t, mr in zip(m.frame["MEASUREMENT_ID"], m.frame["MEASURED_AT"], r.mr)]
    data = {"n": r.n, "n_mr": r.n_mr, "mr_bar": r.mr_bar, "sigma_mr": r.sigma_mr, "points": points, "hint": r.hint,
            "n_gaps": r.n_gaps}
    return Outcome(data, m.query_ids[-1], m.counts)


async def pooled_of_parameter(param_id: int, subgroup_size: int | None, subgroup_seconds: int | None,
                              t_from: datetime, t_to: datetime, machine_id: Any = None,
                              product_id: Any = None) -> Outcome:
    """Subgroups come from SUBGROUP_ID where the data has it, otherwise from exactly one of subgroup_size / subgroup_seconds."""
    if (subgroup_size is None) == (subgroup_seconds is None):
        raise InvalidInput("exactly one of subgroup_size or subgroup_seconds is required")
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    chart = _no_subgroups(param_id)
    chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                 SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    groups = basic_stats.split_by_key(m.frame["VALUE"].to_numpy(dtype="float64"), m.frame["SUBGROUP_KEY"].tolist())
    r = await executor.run_light(basic_stats.pooled_standard_deviation, groups)       # nu = 0 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def grand_mean_of_parameter(param_id: int, subgroup_size: int | None, subgroup_seconds: int | None,
                                  t_from: datetime, t_to: datetime, machine_id: Any = None,
                                  product_id: Any = None) -> Outcome:
    """Subgroups come from SUBGROUP_ID where the data has it, otherwise from exactly one of subgroup_size / subgroup_seconds."""
    if (subgroup_size is None) == (subgroup_seconds is None):
        raise InvalidInput("exactly one of subgroup_size or subgroup_seconds is required")
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    chart = _no_subgroups(param_id)
    chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time",
                 SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id)
    groups = basic_stats.split_by_key(m.frame["VALUE"].to_numpy(dtype="float64"), m.frame["SUBGROUP_KEY"].tolist())
    r = await executor.run_light(basic_stats.weighted_grand_mean, groups)           # n_total = 0 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def mean_ci_of_parameter(param_id: int, confidence: float, t_from: datetime, t_to: datetime,
                               machine_id: Any = None, product_id: Any = None) -> Outcome:
    param = (await repo.fetch_parameter(param_id)).row
    if param is None:
        raise ParameterNotFound(param_id)
    target = _opt_float(param["TARGET"])
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.confidence_interval_for_the_mean,
                                 m.frame["VALUE"].to_numpy(dtype="float64"), confidence, target,
                                 get_autocorr_r1_limit())    # n < 2 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def sigma_ci_of_parameter(param_id: int, confidence: float, t_from: datetime, t_to: datetime,
                                machine_id: Any = None, product_id: Any = None) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(basic_stats.confidence_interval_for_the_standard_deviation,
                                 m.frame["VALUE"].to_numpy(dtype="float64"), confidence)       # n < 2 -> 422
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def tolerance_interval_of_parameter(param_id: int, coverage: float, confidence: float, method: str,
                                          t_from: datetime, t_to: datetime, machine_id: Any = None,
                                          product_id: Any = None) -> Outcome:
    param = (await repo.fetch_parameter(param_id)).row
    if param is None:
        raise ParameterNotFound(param_id)
    lsl, usl = _opt_float(param["LSL"]), _opt_float(param["USL"])
    if lsl is not None and usl is not None and not param["IS_ONE_SIDED"] and not (math.isfinite(lsl) and math.isfinite(usl) and lsl < usl):
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "LSL must be below USL on the parameter", lsl=lsl, usl=usl)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    values = m.frame["VALUE"].to_numpy(dtype="float64")
    heavy = method in ("exact", "auto") and len(values) < basic_stats.TOL_EXACT_BELOW_N or method == "exact"   # the exact integration is the slow part
    r = await executor.run_auto(                                                # n < 5 -> 422
        basic_stats.tolerance_interval, values, coverage, confidence, method, lsl, usl, param["IS_ONE_SIDED"],
        heavy=heavy,
    )
    return Outcome(vars(r), m.query_ids[-1], m.counts)


async def prediction_interval_of_parameter(param_id: int, confidence: float, t_from: datetime, t_to: datetime,
                                           machine_id: Any = None, product_id: Any = None) -> Outcome:
    param = (await repo.fetch_parameter(param_id)).row
    if param is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(                                               # n < 2 -> 422
        basic_stats.prediction_interval, m.frame["VALUE"].to_numpy(dtype="float64"), confidence,
        _opt_float(param["LSL"]), _opt_float(param["USL"]), param["IS_ONE_SIDED"],
    )
    from app.services import logic as lsvc                                       # lazy: that module imports the chart services
    stab = await lsvc.stability_gate(param_id, t_from, t_to)
    data = vars(r).copy()
    data["stability_gate"] = stab["stability"]                                   # unless 'stable' the band is not a forecast
    data["stability_result"] = {"stability": stab["stability"], "stability_ok": stab["stability_ok"],
                                "n_signals": stab["n_signals"], "signal_ids": stab["signal_ids"],
                                "capability_flag": stab["capability_flag"]}
    return Outcome(data, m.query_ids[-1], m.counts)


async def run_chart_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                 machine_id: Any = None, product_id: Any = None) -> Outcome:
    """Run chart of the window's readings (standard fetch: bad quality, NULL and excluded readings dropped), in time order."""
    from app.spc.charts_variables import run_chart
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    r = await executor.run_light(run_chart, m.frame["VALUE"].to_numpy(dtype="float64"))       # no readings -> 422
    points = [{"measurement_id": int(i), "t": t.to_pydatetime(), "value": float(v), "side": int(sd)}
              for i, t, v, sd in zip(m.frame["MEASUREMENT_ID"], m.frame["MEASURED_AT"], m.frame["VALUE"], r.sides)]
    data = {"points": points, "median": r.median, "n_above": r.n_above, "n_below": r.n_below, "n_on_median": r.n_on_median,
            "runs": r.runs, "expected_runs": r.expected_runs, "longest_run": r.longest_run, "z": r.z, "p_value": r.p_value,
            "p_method": r.p_method, "verdict": r.verdict, "verdict_reason": r.verdict_reason, "verdict_reason_code": r.verdict_reason_code}
    return Outcome(data, m.query_ids[-1], m.counts)


async def gauge_stability_of_parameter(param_id: int, t_from: datetime, t_to: datetime, machine_id: Any = None, product_id: Any = None) -> Outcome:
    """Gauge stability of the readings in the window, READ ONLY: the readings are treated as repeated readings of ONE master part over time, with the parameter's
    TARGET as the master's reference value when it has one. Same calculation as the stability of a stored gauge study (spc.msa.gauge_stability)."""
    from app.spc import msa as msa_spc
    row = (await repo.fetch_parameter(param_id)).row
    if row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    target = row.get("TARGET")
    reference = None if target is None or pd.isna(target) else float(target)
    try:
        out = await executor.run_light(msa_spc.gauge_stability, m.frame["VALUE"].to_numpy(dtype="float64"), reference)
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Outcome({**out, "times": [t.to_pydatetime() for t in m.frame["MEASURED_AT"]]}, m.query_ids[-1], m.counts)


def _spec_limit(v, name):
    """A specification limit: None / NULL stays None, a number must be finite; NaN or text raises 400."""
    if v is None or (not isinstance(v, str) and pd.isna(v) and not isinstance(v, float)):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise InvalidInput(f"{name} is not a number: {v!r}") from None
    if math.isnan(f) or math.isinf(f):
        raise InvalidInput(f"{name} must be a finite number")
    return f


async def pre_control_of_parameter(param_id: int, t_from: datetime, t_to: datetime,
                                   machine_id: Any = None, product_id: Any = None) -> Outcome:
    """Pre-control (stoplight) chart of the window's readings against the parameter's specification limits. Decisions are
    computed per call; they are not written to CTRL_SIGNAL (POST .../pre-control/log writes the pre-control decision log)."""
    return (await _pre_control_eval(param_id, t_from, t_to, machine_id, product_id))[0]


async def _pre_control_eval(param_id: int, t_from: datetime, t_to: datetime, machine_id: Any, product_id: Any) -> tuple[Outcome, list[dict]]:
    from app.errors import PreconditionFailed
    from app.spc.charts_variables import pre_control_chart
    prm = (await repo.fetch_parameter(param_id)).row
    if prm is None:
        raise ParameterNotFound(param_id)
    lsl, usl, target = _spec_limit(prm.get("LSL"), "LSL"), _spec_limit(prm.get("USL"), "USL"), _spec_limit(prm.get("TARGET"), "TARGET")
    one_sided = bool(prm.get("IS_ONE_SIDED")) if prm.get("IS_ONE_SIDED") is not None and not pd.isna(prm.get("IS_ONE_SIDED")) else False
    if lsl is not None and usl is not None and not lsl < usl:
        raise InvalidInput("LSL must be below USL")                      # also covers T = USL - LSL not being positive
    if lsl is None or usl is None:
        if lsl is None and usl is None:
            raise PreconditionFailed("SPEC_REQUIRED", "Pre-control needs both LSL and USL, or a one-sided specification with one limit and the TARGET")
        if not one_sided:
            raise PreconditionFailed("SPEC_REQUIRED", "Pre-control needs both LSL and USL, or a one-sided specification (IS_ONE_SIDED) with one limit and the TARGET")
        if target is None:
            raise PreconditionFailed("TARGET_MISSING", "A one-sided pre-control chart needs the parameter's TARGET: its single line sits halfway between target and limit")
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    f = m.frame.reset_index(drop=True)
    segments = None
    if len(f):
        from app.spc.subgroups import is_break_event
        ev = (await repo.fetch_events(f["MACHINE_ID"].iloc[0], t_from, t_to)).frame
        breaks = sorted(pd.Timestamp(st) for e, st in zip(ev["EVENT_TYPE"], ev["STARTED_AT"]) if is_break_event(e) and pd.notna(st))
        if breaks:
            segments = np.searchsorted(np.array([b.to_datetime64() for b in breaks], dtype="datetime64[ns]"),
                                       pd.to_datetime(f["MEASURED_AT"]).to_numpy(dtype="datetime64[ns]"), side="right")
    r = await executor.run_light(pre_control_chart, f["VALUE"].to_numpy(dtype="float64"), lsl, usl, target, segments)
    points = [{"measurement_id": int(f["MEASUREMENT_ID"].iloc[i]), "t": f["MEASURED_AT"].iloc[i].to_pydatetime(),
               "value": float(f["VALUE"].iloc[i]), "colour": r.colours[i], "side": r.sides[i]} for i in range(len(f))]
    decisions = [{"subgroup_id": n, "t": f["MEASURED_AT"].iloc[i].to_pydatetime(), "decision": d, "_i": i}
                 for n, (i, d) in enumerate(r.decisions, start=1)]
    data = {"lsl": r.lsl, "usl": r.usl, "pc_low": r.pc_low, "pc_high": r.pc_high, "one_sided": r.one_sided,
            "label": "not a control chart", "points": points, "decisions": [{k: v for k, v in d.items() if k != "_i"} for d in decisions]}
    rows = [{"measurement_id": points[d["_i"]]["measurement_id"], "t": d["t"], "colour": points[d["_i"]]["colour"], "decision": d["decision"]} for d in decisions]
    return Outcome(data, m.query_ids[-1], m.counts), rows


async def log_pre_control_decisions(param_id: int, t_from: datetime, t_to: datetime, machine_id: Any, product_id: Any, user: str) -> Outcome:
    """Evaluate the window and write its decisions to the pre-control decision log (CTRL_PRECONTROL_DECISION), never to CTRL_SIGNAL."""
    out, rows = await _pre_control_eval(param_id, t_from, t_to, machine_id, product_id)
    res = await repo.insert_precontrol_decisions(param_id, rows, user, datetime.now(timezone.utc))
    return Outcome({**out.data, "n_logged": len(rows)}, res.query_id, out.counts)
