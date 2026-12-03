from datetime import datetime

import numpy as np
import pandas as pd

from app import executor
from app.db import repo
from app.errors import InsufficientData, InvalidInput, ParameterNotFound
from app.services.basic_stats import _no_subgroups
from app.services.capability import _num, _parameter
from app.services.charts import Outcome
from app.services.measurements import load_measurements
from app.spc import capability as cap
from app.spc import distribution_checks as dc
from app.spc import subgroups as sg


async def _frame(param_id, t_from, t_to, machine_id=None, product_id=None):
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    m = await load_measurements(_no_subgroups(param_id), t_from, t_to, machine_id, product_id)
    f = m.frame.sort_values(["MEASURED_AT", "MEASUREMENT_ID"], kind="stable").reset_index(drop=True)
    return m, f


async def _run(fn, *a, **k):
    try:
        return await executor.run_light(fn, *a, **k)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def _vals(f):
    return f["VALUE"].to_numpy(dtype="float64")


async def histogram(param_id, t_from, t_to, machine_id, product_id, bins) -> Outcome:
    spec = await _parameter(param_id)
    row = (await repo.fetch_parameter(param_id)).row
    res = _num(row.get("RESOLUTION"))
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    x = _vals(f)
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    h = await _run(dc.histogram_bins, x, "auto" if bins == "auto" else int(bins), res)
    so, _ = cap.overall_sigma(x)
    try:
        sw = cap.within_sigma(x, None).sigma
    except InsufficientData:
        sw = None
    mean = float(x.mean())
    edges = [b["lo"] for b in h["bins"]] + [h["bins"][-1]["hi"]]
    nc = dc.normal_curve_on_a_histogram(edges, len(x), mean, so, sw)
    for i, b in enumerate(h["bins"]):
        if nc:
            b["expected_overall"] = nc["expected_overall"][i]
            b["expected_within"] = None if nc["expected_within"] is None else nc["expected_within"][i]
    h.update(lsl=spec["lsl"], usl=spec["usl"], target=spec["target"], mean=mean, sigma_overall=so, sigma_within=sw,
             curve=None if not nc else nc["curve"], expected_outside_bins=None if not nc else nc["expected_outside_bins_overall"])
    return Outcome(h, m.query_ids[-1], m.counts)


async def boxplot(param_id, t_from, t_to, machine_id, product_id, group_by) -> Outcome:
    if group_by in ("shift", "operator"):
        raise InvalidInput(f"group_by={group_by} is not available: the data has no {group_by} column")
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    if len(f) == 0:
        raise InsufficientData(0, 1)
    groups = [("all", f)] if group_by == "none" else [(str(k), g) for k, g in f.groupby(f["MACHINE_ID"].fillna("unknown"), sort=True)]
    out = []
    for key, g in groups:
        r = dc.box_plot_fences(_vals(g), [int(i) for i in g["MEASUREMENT_ID"]])
        out.append({"key": key, **r})
    return Outcome({"groups": out}, m.query_ids[-1], m.counts)


NORMALITY_TESTS = ("shapiro", "anderson", "dagostino", "jarque_bera", "lilliefors", "ryan_joiner")


async def normality(param_id, t_from, t_to, machine_id, product_id, tests) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    x = _vals(f)
    want = list(NORMALITY_TESTS) if not tests else [t.strip() for t in tests.split(",") if t.strip()]
    bad = [t for t in want if t not in NORMALITY_TESTS]
    if bad:
        raise InvalidInput(f"unknown tests {bad}; choose from {list(NORMALITY_TESTS)}")
    fn = {"shapiro": dc.shapiro_wilk_test, "anderson": dc.anderson_darling_test, "dagostino": dc.d_agostino_k2, "jarque_bera": dc.jarque_bera_test,
          "lilliefors": dc.lilliefors_test, "ryan_joiner": dc.ryan_joiner_test}
    res = []
    for t in want:
        try:
            res.append(await _run(fn[t], x))
        except InsufficientData as e:
            res.append({"name": {"shapiro": "shapiro_wilk", "anderson": "anderson_darling", "dagostino": "dagostino_k2"}.get(t, t), "statistic": None,
                        "p_value": None, "reject": False, "valid": False, "note": e.detail if hasattr(e, "detail") else str(e)})
    need = [dc.shapiro_wilk_test(x)] if len(x) >= 3 and len(x) < 20 and "shapiro" not in want else []
    if len(x) >= 20 and "anderson" not in want:
        need = [dc.anderson_darling_test(x)]
    ov = dc.normality_overall(res + need, len(x))
    return Outcome({"n": len(x), "tests": res, "overall": ov, **dc.skew_kurtosis(x)}, m.query_ids[-1], m.counts)


async def probability_plot(param_id, t_from, t_to, machine_id, product_id, dist) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    return Outcome(await _run(dc.normal_probability_plot, _vals(f), dist), m.query_ids[-1], m.counts)


async def distribution_fit(param_id, t_from, t_to, machine_id, product_id) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    return Outcome(await _run(dc.aic_and_bic, _vals(f)), m.query_ids[-1], m.counts)


async def modified_z(param_id, t_from, t_to, machine_id, product_id, threshold) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    r = await _run(dc.modified_z_score, _vals(f), threshold, [int(i) for i in f["MEASUREMENT_ID"]])
    at = dict(zip(f["MEASUREMENT_ID"].astype(int), f["MEASURED_AT"]))
    r["points"] = [{"measurement_id": p["id"], "measured_at": at[p["id"]], "value": p["value"], "m": p["m"], "flagged": p["flagged"]} for p in r["points"]]
    return Outcome(r, m.query_ids[-1], m.counts)


async def autocorrelation(param_id, t_from, t_to, machine_id, product_id, max_lag) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    r = await _run(dc.autocorrelation_function, _vals(f), max_lag, list(f["MEASURED_AT"]))
    notes = []
    if r["trend_detected"]:
        notes.append("a significant trend is present: r_k is inflated, remove the trend before judging autocorrelation")
    if not r["sampling_regular"]:
        notes.append("irregular sampling intervals: the result is flagged")
    if r.get("note") and r["note"] not in notes:
        notes.append(r["note"])
    r["note"] = "; ".join(notes) or None
    return Outcome(r, m.query_ids[-1], m.counts)


async def independence(param_id, t_from, t_to, machine_id, product_id, lags, fitted_params) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    return Outcome(await _run(dc.ljung_box_test, _vals(f), lags, fitted_params), m.query_ids[-1], m.counts)


async def runs(param_id, t_from, t_to, machine_id, product_id) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    return Outcome(await _run(dc.runs_test, _vals(f)), m.query_ids[-1], m.counts)


async def trend(param_id, t_from, t_to, machine_id, product_id, seasonal=False) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    x = _vals(f)
    days = None
    if len(f) > 1:
        span = (f["MEASURED_AT"].iloc[-1] - f["MEASURED_AT"].iloc[0]).total_seconds() / 86400.0
        days = span / (len(f) - 1) if span > 0 else None
    return Outcome(await _run(dc.mann_kendall_trend_test, x, days, 8, list(f["MEASURED_AT"]), seasonal), m.query_ids[-1], m.counts)


KS_NAMES = {"normal": "norm", "lognormal": "lognorm", "weibull": "weibull_min", "gamma": "gamma", "exponential": "expon", "logistic": "logistic",
            "uniform": "uniform"}


async def ks(req) -> Outcome:
    m, f = await _frame(req.param_id, req.window.from_.replace(tzinfo=None), req.window.to.replace(tzinfo=None))
    name = KS_NAMES.get(req.distribution, req.distribution)
    return Outcome(await _run(dc.kolmogorov_smirnov, _vals(f), name, req.params, req.params_source), m.query_ids[-1], m.counts)


async def grubbs(req) -> Outcome:
    return await grubbs_for(req.param_id, req.window.from_.replace(tzinfo=None), req.window.to.replace(tzinfo=None), None, None, req.alpha, req.sides)


async def grubbs_for(param_id, t_from, t_to, machine_id, product_id, alpha, sides) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    r = await _run(dc.grubbs_outlier_test, _vals(f), alpha, [int(i) for i in f["MEASUREMENT_ID"]], sides)
    s = r["suspect"]
    if s is not None:
        r["suspect"] = {"measurement_id": s["id"], "value": s["value"], "measured_at": f["MEASURED_AT"].iloc[s["index"]]}
    return Outcome(r, m.query_ids[-1], m.counts)


async def dixon(req) -> Outcome:
    if (req.values is None) == (req.param_id is None):
        raise InvalidInput("give either values or param_id with window")
    if req.values is not None:
        return Outcome(await _run(dc.dixon_s_q_test, req.values, req.alpha), "calc")
    if req.window is None:
        raise InvalidInput("window is required with param_id")
    return await dixon_for(req.param_id, req.window.from_.replace(tzinfo=None), req.window.to.replace(tzinfo=None), None, None, req.alpha)


async def dixon_for(param_id, t_from, t_to, machine_id, product_id, alpha) -> Outcome:
    m, f = await _frame(param_id, t_from, t_to, machine_id, product_id)
    return Outcome(await _run(dc.dixon_s_q_test, _vals(f), alpha), m.query_ids[-1], m.counts)
