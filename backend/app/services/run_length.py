import numpy as np
import pandas as pd

from app import executor
from app.db import repo
from app.errors import InvalidInput, ParameterNotFound, PreconditionFailed
from app.services.charts import Outcome, _chart_or_404, _chart_type, _cusum_design, _ewma_design, _ts
from app.services.measurements import load_measurements
from app.spc import run_length as rl

from datetime import datetime

_WIDE_FROM, _WIDE_TO = datetime(1900, 1, 1), datetime(9999, 12, 31)


async def _run(fn, *a, **k):
    try:
        return await executor.run_light(fn, *a, **k)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def _observed_interval(chart) -> tuple[float | None, bool | None]:
    """Median gap between plotted points (subgroups or readings) of the chart's baseline, and whether the spacing varies (CV > 0.5)."""
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is None or b_to is None:
        return None, None
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    f = m.frame
    if len(f) < 3:
        return None, None
    key = f["SUBGROUP_KEY"] if "SUBGROUP_KEY" in f and f["SUBGROUP_KEY"].notna().any() else None
    t = pd.to_datetime(f["MEASURED_AT"])
    times = t.groupby(key).max().sort_values() if key is not None else t.sort_values()
    gaps = np.diff(times.to_numpy().astype("datetime64[s]").astype("int64")).astype(float)
    gaps = gaps[gaps > 0]
    if len(gaps) < 2:
        return None, None
    return float(np.median(gaps)), bool(gaps.std() / gaps.mean() > 0.5)


async def chart_arl(chart_id, shift, interval_seconds, rate_per_hour, rules) -> Outcome:
    chart = (await _chart_or_404(chart_id)).row
    ctype = _chart_type(chart["CHART_TYPE"])
    n = chart.get("SUBGROUP_SIZE")
    n = 1 if n is None or pd.isna(n) or not ctype.subgroup_chart else int(n)
    d: dict
    if ctype.ewma:
        lam, L = _ewma_design(chart)
        arl0, arl = await _run(rl.ewma_arl, lam, L, 0.0), await _run(rl.ewma_arl, lam, L, float(shift))
        r = {"design": {"family": "ewma", "lambda": lam, "L": L}, "arl": arl, "sdrl": None, "median_run_length": None, "false_alarm_prob_per_point": None,
             "detect_prob_per_point": None, "detect_within": None, "method": "markov"}
    elif ctype.cusum:
        k, h = _cusum_design(chart)
        arl0, arl = await _run(rl.cusum_arl, k, h, 0.0), await _run(rl.cusum_arl, k, h, float(shift))
        r = {"design": {"family": "cusum", "k": k, "h": h}, "arl": arl, "sdrl": None, "median_run_length": None, "false_alarm_prob_per_point": None,
             "detect_prob_per_point": None, "detect_within": None, "method": "markov"}
    elif rules:
        z = float(shift) * np.sqrt(n)
        c = await _run(rl.combined_false_alarm_rate_of_several_rules, rules, z)
        arl0 = (await _run(rl.combined_false_alarm_rate_of_several_rules, rules, 0.0))["arl"]
        r = {"design": {"family": "shewhart", "n": n, "L": 3.0, "rules": c["rules"]}, "arl": c["arl"], "sdrl": c["sdrl"], "median_run_length": None,
             "false_alarm_prob_per_point": 1 / arl0 if shift == 0 else None, "detect_prob_per_point": None, "detect_within": None, "method": "markov"}
    else:
        a0 = await _run(rl.average_run_length_in_control, 3.0)
        a1 = await _run(rl.average_run_length_after_a_shift, float(shift), n, 3.0)
        arl0 = a0["arl"]
        r = {"design": {"family": "shewhart", "n": n, "L": 3.0, "rules": ["beyond_limit"]}, "arl": a1["arl"], "sdrl": a1["sdrl"],
             "median_run_length": a1["median_run_length"], "false_alarm_prob_per_point": a0["false_alarm_prob_per_point"],
             "detect_prob_per_point": a1["detect_prob_per_point"], "detect_within": a1["detect_within"], "method": "closed_form"}
    obs, varies = (None, None)
    src = None
    if interval_seconds is not None:
        obs, src = interval_seconds, "configured"
    else:
        obs, varies = await _observed_interval(chart)
        src = "observed" if obs is not None else None
    ats = {"ats_seconds": None, "ats_human": None, "units_at_risk": None}
    ppd = month = None
    if obs:
        a = rl.average_time_to_signal(r["arl"], obs, rate_per_hour)
        ats = {k_: a[k_] for k_ in ats}
        ppd = 86400.0 / obs
        month = ppd * 30 / arl0
    lim = await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)
    caveats = ["TRIAL_LIMITS_REALISED_ARL0_VARIES"] if len(lim.frame) == 0 else []
    caveats.append("INDEPENDENT_NORMAL_DATA_ASSUMED")
    if varies:
        caveats.append("INTERVAL_VARIES")
    return Outcome({**r, "shift": shift, "arl0": arl0, "points_per_day": ppd, "expected_false_alarms_per_month": month, **ats, "interval_seconds": obs,
                    "interval_source": src, "interval_varies": varies, "caveats": caveats}, lim.query_id)


async def _chart_sigma(chart_id):
    chart = (await _chart_or_404(chart_id)).row
    lim = (await repo.fetch_limits(chart_id, _WIDE_FROM, _WIDE_TO)).frame
    if len(lim) == 0 or pd.isna(lim["SIGMA"].iloc[-1]):
        raise PreconditionFailed("LIMITS_NOT_FROZEN", "The chart has no frozen sigma to convert a shift in units")
    return float(lim["SIGMA"].iloc[-1])


async def delta_of(req) -> float:
    if (req.shift_sigma is None) == (req.shift_units is None):
        raise InvalidInput("give exactly one of shift_sigma or shift_units")
    if req.shift_sigma is not None:
        return float(req.shift_sigma)
    sigma = req.sigma if req.sigma else (await _chart_sigma(req.chart_id) if req.chart_id is not None else None)
    if not sigma:
        raise InvalidInput("shift_units needs sigma or a chart with a frozen sigma")
    return float(req.shift_units) / sigma


def calc_arl(req) -> Outcome:
    try:
        if req.chart_family in ("shewhart", "xbar"):
            n = req.n if req.chart_family == "xbar" else 1
            if req.rules:
                c = rl.combined_false_alarm_rate_of_several_rules(req.rules, req.shift * n ** 0.5)
                r = {"arl": c["arl"], "sdrl": c["sdrl"], "median_run_length": None, "detect_prob_per_point": None, "detect_within": None, "method": "markov"}
            else:
                a = rl.average_run_length_after_a_shift(req.shift, n, req.L)
                r = {k: a[k] for k in ("arl", "sdrl", "median_run_length", "detect_prob_per_point", "detect_within")} | {"method": "closed_form"}
        elif req.chart_family == "ewma":
            if req.lambda_ is None:
                raise ValueError("an EWMA what-if needs lambda")
            r = {"arl": rl.ewma_arl(req.lambda_, req.L, req.shift), "sdrl": None, "median_run_length": None, "detect_prob_per_point": None,
                 "detect_within": None, "method": "markov"}
        else:
            if req.k is None or req.h is None:
                raise ValueError("a CUSUM what-if needs k and h")
            r = {"arl": rl.cusum_arl(req.k, req.h, req.shift), "sdrl": None, "median_run_length": None, "detect_prob_per_point": None,
                 "detect_within": None, "method": "markov"}
    except ValueError as e:
        raise InvalidInput(str(e)) from None
    return Outcome({**r, "chart_family": req.chart_family, "shift": req.shift}, "calc")


async def xbar_power(req) -> Outcome:
    return Outcome(await _run(rl.chance_an_x_bar_chart_detects_a_shift, req.n, await delta_of(req), req.L), "calc")


def ats(req) -> Outcome:
    try:
        return Outcome(rl.average_time_to_signal(req.arl, req.interval, req.rate, req.fraction_nonconforming), "calc")
    except ValueError as e:
        raise InvalidInput(str(e)) from None


async def subgroup_size(req) -> Outcome:
    """n required, the sensitivity table (the sizes around n_required plus the usual 1 ... 25) and the sheet's recommendation."""
    from app.spc import logic
    delta = await delta_of(req)
    out = await _run(rl.sample_size_to_detect_a_shift, delta, req.power, req.L, req.within_m)
    sheet = await _run(logic.subgroup_size_and_sensitivity, delta, req.power, req.L)
    rows = {r["n"]: r for r in out["table"]} | {r["n"]: r for r in sheet["table"]}
    out["table"] = [rows[k] for k in sorted(rows)]
    out["recommendation"] = sheet["recommendation"]
    return Outcome(out, "calc")


async def rule_arl(rules, shift) -> Outcome:
    c = await _run(rl.combined_false_alarm_rate_of_several_rules, rules, shift)
    return Outcome({**c, "supported_rules": sorted(rl.RULES)}, "calc")
