import numpy as np
import pandas as pd

from app import executor
from app.db import repo
from app.errors import InvalidInput, ParameterNotFound, PreconditionFailed, ZeroVariance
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


async def _observed_interval(chart) -> tuple[float | None, bool | None, dict]:
    """Median gap between plotted points (subgroups or readings) of the chart's baseline, whether the spacing varies (CV > 0.5), and the baseline
    checks behind the 'independent normal data' assumption (lag-1 autocorrelation, Shapiro-Wilk)."""
    extra = {"cv": None, "autocorrelated": None, "non_normal": None}
    b_from, b_to = _ts(chart.get("BASELINE_FROM")), _ts(chart.get("BASELINE_TO"))
    if b_from is None or b_to is None:
        return None, None, extra
    m = await load_measurements(chart, b_from.to_pydatetime(), b_to.to_pydatetime())
    f = m.frame
    v = f["VALUE"].to_numpy(dtype="float64") if "VALUE" in f else np.array([])
    if len(v) >= 12 and np.ptp(v) > 0:
        d = v - v.mean()
        extra["autocorrelated"] = bool(abs(float(np.sum(d[:-1] * d[1:]) / np.sum(d * d))) > 0.5)
    if 8 <= len(v) <= 5000 and np.ptp(v) > 0:
        from scipy import stats as _st
        extra["non_normal"] = bool(_st.shapiro(v).pvalue < 0.01)
    if len(f) < 3:
        return None, None, extra
    key = f["SUBGROUP_KEY"] if "SUBGROUP_KEY" in f and f["SUBGROUP_KEY"].notna().any() else None
    t = pd.to_datetime(f["MEASURED_AT"])
    times = t.groupby(key).max().sort_values() if key is not None else t.sort_values()
    gaps = np.diff(times.to_numpy().astype("datetime64[s]").astype("int64")).astype(float)
    gaps = gaps[gaps > 0]
    if len(gaps) < 2:
        return None, None, extra
    extra["cv"] = float(gaps.std() / gaps.mean())
    extra["p90"] = float(np.percentile(gaps, 90))
    return float(np.median(gaps)), bool(extra["cv"] > 0.5), extra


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
    obs, varies, extra = (None, None, {"cv": None, "autocorrelated": None, "non_normal": None})
    src = None
    if interval_seconds is not None:
        obs, src = interval_seconds, "configured"
        _, _, extra = await _observed_interval(chart)
    else:
        obs, varies, extra = await _observed_interval(chart)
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
    if extra["autocorrelated"] or extra["non_normal"]:
        caveats.append("NOT_APPLICABLE_AUTOCORRELATED_OR_NON_NORMAL_DATA")
    if len(lim.frame) == 0 and rules:
        caveats.append("ESTIMATED_LIMITS_REALISED_ARL0_LOWER")
    note = "the sampling interval varies: the median interval is used, the spread (CV) is returned" if varies else None
    return Outcome({**r, "interval_cv": extra["cv"], "interval_note": note, "shift": shift, "arl0": arl0, "points_per_day": ppd, "expected_false_alarms_per_month": month, **ats, "interval_seconds": obs,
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
    sigma = req.sigma if req.sigma is not None else (await _chart_sigma(req.chart_id) if req.chart_id is not None else None)
    if sigma is None:
        raise InvalidInput("shift_units needs sigma or a chart with a frozen sigma")
    if sigma == 0:
        raise ZeroVariance("sigma is 0: a shift in parameter units cannot be converted to sigmas")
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
    except InvalidInput:
        raise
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
    out["warnings"] = []
    if req.chart_id is not None:                         # a subgroup that cannot be collected inside the chart's time span is no longer rational
        chart = (await _chart_or_404(req.chart_id)).row
        span = chart.get("SUBGROUP_SECONDS")
        if span is not None and span == span:
            gap, _, _ = await _observed_interval(chart)
            if gap and out["n_required"] * gap > float(span):
                out["warnings"].append("SUBGROUP_LARGER_THAN_TIME_WINDOW_NOT_RATIONAL")
    return Outcome(out, "calc")


async def rule_arl(rules, shift, method="markov", n_runs=200000) -> Outcome:
    c = await _run(rl.combined_false_alarm_rate_of_several_rules, rules, shift)
    c["caveats"] = ["ESTIMATED_LIMITS_REALISED_ARL0_LOWER", "INDEPENDENT_NORMAL_DATA_ASSUMED"]
    if method == "simulation":
        s = await _run(rl.simulate_arl, rules, shift, n_runs, rl.SIM_SEED)
        c.update(arl=s["arl"], se=s["se"], method="simulation", n_runs=s["n_runs"], seed=s["seed"], arl0=s["arl"] if shift == 0 else None, sdrl=c["sdrl"])
    return Outcome({**c, "supported_rules": sorted(rl.RULES)}, "calc")
