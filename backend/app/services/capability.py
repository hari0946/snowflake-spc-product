from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app import appconfig, executor
from app.db import repo
from app.errors import InsufficientData, InvalidInput, ParameterNotFound, PreconditionFailed
from app.services.basic_stats import _no_subgroups
from app.services.charts import Outcome
from app.services.measurements import load_measurements
from app.spc import basic_stats
from app.spc import capability as cap
from app.spc import logic
from app.spc import constants

MIN_N = 30


def _num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v) else float(v)


async def _parameter(param_id: int) -> dict:
    row = (await repo.fetch_parameter(param_id)).row
    if row is None:
        raise ParameterNotFound(param_id)
    lsl, usl, tgt = _num(row.get("LSL")), _num(row.get("USL")), _num(row.get("TARGET"))
    if lsl is not None and usl is not None and not usl > lsl:
        raise PreconditionFailed("INVALID_SPEC_LIMITS", "LSL must be below USL on the parameter", lsl=lsl, usl=usl)
    if tgt is not None and ((lsl is not None and tgt < lsl) or (usl is not None and tgt > usl)):
        raise InvalidInput("TARGET must lie inside the specification")
    return {"lsl": lsl, "usl": usl, "target": tgt}


async def _readings(param_id, t_from, t_to, machine_id, product_id, subgroup_size=None, subgroup_seconds=None, exclusions=True):
    chart = _no_subgroups(param_id)
    if subgroup_size is not None or subgroup_seconds is not None:
        if (subgroup_size is None) == (subgroup_seconds is None):
            raise InvalidInput("give at most one of subgroup_size or subgroup_seconds")
        chart.update(SUBGROUP_MODE="size" if subgroup_size is not None else "time", SUBGROUP_SIZE=subgroup_size, SUBGROUP_SECONDS=subgroup_seconds)
    m = await load_measurements(chart, t_from, t_to, machine_id, product_id, apply_exclusions=exclusions)
    f = m.frame
    values = f["VALUE"].to_numpy(dtype="float64")
    groups = basic_stats.split_by_key(values, f["SUBGROUP_KEY"].tolist()) if "SUBGROUP_KEY" in f and f["SUBGROUP_KEY"].notna().any() else None
    return m, values, groups


def _stable(values: np.ndarray) -> bool:
    """Stability gate: no individual reading beyond mean +- 3 MR-bar/d2(2) (time order)."""
    if len(values) < 3:
        return True
    s = float(np.mean(np.abs(np.diff(values))) / constants.d2(2))
    return bool(s == 0 or np.all(np.abs(values - values.mean()) <= 3 * s))


def _normal(values: np.ndarray) -> bool:
    return bool(len(values) >= 3 and values.std() > 0 and len(values) <= 5000 and stats.shapiro(values).pvalue >= 0.05)


async def _run(fn, *a, **k):
    try:
        return await executor.run_light(fn, *a, **k)
    except ValueError as e:
        raise InvalidInput(str(e)) from None


def _indices(values, groups, lsl, usl, target, confidence, interval, cpm_sigma, overall_unbiased, shift) -> dict:
    n = len(values)
    w = cap.within_sigma(values, groups)
    so, dfo = cap.overall_sigma(values, overall_unbiased)
    mean = float(values.mean())
    d: dict[str, Any] = {"n": n, "mean": mean, "lsl": lsl, "usl": usl, "target": target, "sigma_within": w.sigma, "sigma_within_method": w.method,
                         "sigma_overall": so, "df_within": w.df, "df_overall": dfo, "overall_over_within": w.overall_over_within,
                         "confidence": confidence, "interval_type": interval, "low_n": n < MIN_N, "shift_convention": shift,
                         "reason_codes": [], "warnings": []}
    d["warnings"].extend(w.warnings or [])
    zero_w, zero_o = not w.sigma > 0, not so > 0
    if zero_w or zero_o:
        d["reason_codes"].append("ZERO_VARIANCE")
    d["cpu"], d["cpl"] = cap.cpu_and_cpl(mean, w.sigma, lsl, usl)
    d["cp"] = cap.cp(w.sigma, lsl, usl)
    if lsl is None or usl is None:
        d["reason_codes"].append("ONE_SIDED_SPEC")
    if lsl is None and usl is None:
        raise PreconditionFailed("SPEC_REQUIRED", "The parameter has no specification limit (DIM_PARAMETER.LSL / USL)")
    d["cpk"], d["cpk_side"] = cap.cpk(mean, w.sigma, lsl, usl)
    pp = cap.ppu_ppl_pp_ppk(mean, so, lsl, usl)
    d.update(ppu=pp["ppu"], ppl=pp["ppl"], pp=pp["pp"], ppk=pp["ppk"])
    d["ppk_over_cpk"] = None if d["ppk"] is None or not d["cpk"] else d["ppk"] / d["cpk"]
    for key, kind, val, nu in (("cp", "cp", d["cp"], w.df), ("cpk", "cpk", d["cpk"], w.df), ("pp", "cp", d["pp"], dfo), ("ppk", "cpk", d["ppk"], dfo)):
        if val is not None and nu >= 1:                                       # nu < 1: no interval
            ci = cap.capability_confidence_intervals(val, kind, n, nu, confidence, interval)
            d[f"{key}_lower"], d[f"{key}_upper"] = ci["lower"], ci["upper"]
    d["cp_df"] = w.df
    d["cr"] = cap.capability_ratio_cr(w.sigma, lsl, usl)
    d["pr"] = cap.capability_ratio_cr(so, lsl, usl)
    k = cap.centring_index_k(mean, lsl, usl)
    if k:
        d.update(k=k["k"], k_signed=k["k_signed"], capability_lost_pct=k["capability_lost_pct"], cpk_potential_if_centred=d["cp"])
        if k["mean_outside"]:
            d["warnings"].append("MEAN_OUTSIDE_SPECIFICATION")
        if target is not None:
            d["target_offset"] = mean - target
    ks = w.sigma if cpm_sigma == "within" else so
    d["cpm_sigma_kind"] = cpm_sigma
    if target is None:
        d["cpm_target_reason"] = "TARGET_REQUIRED"
    d["cpm"], d["cpmk"] = cap.cpm_taguchi(mean, ks, target, lsl, usl), cap.cpmk(mean, ks, target, lsl, usl)
    d["cpmk_side"] = "both" if lsl is not None and usl is not None else "upper" if usl is not None else "lower"       # which side(s) the Cpmk used
    if lsl is not None and usl is not None and target is not None:
        d["target_is_midpoint"] = abs(target - (lsl + usl) / 2) < 1e-12
    zw, zo = cap.z_usl_z_lsl_z_bench(mean, w.sigma, lsl, usl), cap.z_usl_z_lsl_z_bench(mean, so, lsl, usl)
    for tag, z in (("within", zw), ("overall", zo)):
        if z:
            d[f"z_usl_{tag}"], d[f"z_lsl_{tag}"], d[f"z_bench_{tag}"], d[f"p_total_{tag}"] = z["z_usl"], z["z_lsl"], z["z_bench"], z["p_total"]
    d["z_bench_capped"] = bool(zo and zo["z_bench_capped"])
    sl = cap.sigma_level(zo["z_bench"] if zo else None, zw["z_bench"] if zw else None, shift)
    d.update(sigma_level=sl["sigma_level"], sigma_level_basis=sl["sigma_level_basis"], z_shift_actual=sl["z_shift_actual"])
    d["sigma_level_st"] = cap.sigma_level_short_term(d["cpk"])
    if zw and zw["z_bench"] is not None:
        zs = cap.z_shift(zw["z_bench"], shift, zo["z_bench"] if zo and zo["z_bench"] is not None else None)
        d.update(z_st=zs["z_st"], z_lt_conventional=zs["z_lt_conventional"], z_lt_measured=zs["z_lt_measured"],
                 ppm_lt_conventional=zs["ppm_lt_conventional"], ppm_lt_measured=zs["ppm_lt_measured"])
    d["expected"] = {
        **{f"{k_}_within": None if zero_w else v for k_, v in cap.expected_parts_per_million(mean, w.sigma, lsl, usl).items() if k_ != "zero_sigma"},
        **{f"{k_}_overall": v for k_, v in cap.expected_parts_per_million(mean, so, lsl, usl).items() if k_ != "zero_sigma"}, "distribution": "normal"}
    y = cap.yield_stat(values, mean, so, None if zero_w else w.sigma, lsl, usl)
    d.update(y)
    nrm = logic.normality_assumption(values)
    d["normality"] = {k_: nrm[k_] for k_ in ("test", "statistic", "p_value", "n")} | {"skewness": nrm.get("skewness"), "kurtosis": nrm.get("kurtosis"), "status": nrm["status"], "next_steps": nrm.get("next_steps", [])}
    d["warnings"].extend(w_ for w_ in nrm["warnings"] if w_ not in d["warnings"])
    d["gates"] = {"normality_ok": nrm["normality_ok"], **{k_: v_ for k_, v_ in logic.how_much_data_for_capability(n, None if groups is None else len(groups)).items() if k_ in ("n_ok", "n_preferred")}}
    d["expected"]["normality_ok"] = nrm["normality_ok"]                                    # the normality gate travels with the expected figures
    d["expected"]["sides_missing"] = [name for name, v in (("lower", lsl), ("upper", usl)) if v is None]     # a missing side contributes 0 and is labelled
    d["yield_expected_normality_ok"] = nrm["normality_ok"]
    return d


async def capability(param_id, t_from, t_to, machine_id, product_id, subgroup_size, subgroup_seconds, confidence, interval, cpm_sigma,
                     transform, overall_unbiased, strict=False, non_normal=None, min_n=None) -> Outcome:
    spec = await _parameter(param_id)
    m, values, groups = await _readings(param_id, t_from, t_to, machine_id, product_id, subgroup_size, subgroup_seconds)
    need = MIN_N if min_n is None else int(min_n)
    if len(values) < need:
        raise InsufficientData(len(values), need)
    lsl, usl, target = spec["lsl"], spec["usl"], spec["target"]
    tinfo = {}
    obs_values = values
    if transform != "none":
        if transform == "boxcox":
            fit = await executor.run_light(cap.box_cox_transformation, values)
            lam = fit["lambda_hat"]
            tf = lambda v: None if v is None else float(cap.box_cox([v], lam)[0])
            values_t = cap.box_cox(values, lam)
            groups = None if groups is None else [cap.box_cox(g, lam) for g in groups]
            tinfo = {"lsl_t": tf(lsl), "usl_t": tf(usl), "target_t": tf(target)}
        else:
            fit = await executor.run_light(cap.johnson_transformation, values, lsl, usl, target)
            values_t = cap.johnson_transform(values, fit["family"], fit["gamma"], fit["eta"], fit["epsilon"], fit["lambda"])
            if not fit["transformable"]:
                raise PreconditionFailed("NOT_TRANSFORMABLE", "A specification limit lies outside the fitted Johnson range")
            groups = None if groups is None else [cap.johnson_transform(g, fit["family"], fit["gamma"], fit["eta"], fit["epsilon"], fit["lambda"]) for g in groups]
            tinfo = {"lsl_t": fit["lsl_t"], "usl_t": fit["usl_t"], "target_t": fit["target_t"]}
        values, lsl, usl, target = values_t, tinfo["lsl_t"], tinfo["usl_t"], tinfo["target_t"]
    d = await _run(_indices, values, groups, lsl, usl, target, confidence, interval, cpm_sigma, overall_unbiased or appconfig.get_sigma_convention() == "c4",
                   appconfig.get_sigma_shift())
    d.update(tinfo)
    if groups is not None and len(groups) == 1:        # one subgroup holds all the readings: no within-subgroup estimate, only Pp / Ppk describe the process
        for k_ in ("cp", "cpk", "cpu", "cpl", "cr", "sigma_within", "df_within", "overall_over_within", "cp_lower", "cp_upper", "cpk_lower", "cpk_upper", "cp_df",
                   "cpk_potential_if_centred", "k", "k_signed", "z_usl_within", "z_lsl_within", "z_bench_within", "p_total_within"):
            if k_ in d:
                d[k_] = None
        d["reason_codes"] = list(d.get("reason_codes", [])) + ["SINGLE_SUBGROUP_NO_WITHIN"]
    from app.services.logic import shift_of
    ts = pd.to_datetime(m.frame["MEASURED_AT"]) if len(m.frame) else pd.Series([], dtype="datetime64[ns]")
    d["coverage"] = {"from": None if ts.empty else ts.min().isoformat(), "to": None if ts.empty else ts.max().isoformat(),
                     "n_subgroups": None if groups is None else len(groups), "n_shifts": len({shift_of(t) for t in ts}),
                     "n_lots": int(m.frame["LOT_ID"].nunique()) if "LOT_ID" in m.frame else None}      # what the capability numbers cover
    span_h = 0.0 if ts.empty else float((ts.max() - ts.min()).total_seconds() / 3600.0)
    min_span = appconfig.get_number("CAPABILITY_MIN_SPAN_HOURS", 8.0)                    # chosen default (not supplied); APP_CONFIG overrides
    d["coverage"]["span_hours"], d["coverage"]["span_ok"] = span_h, bool(span_h >= min_span)
    if not d["coverage"]["span_ok"]:
        d.setdefault("warnings", []).append("NOT_REPRESENTATIVE_SHORT_SPAN")
    d["transform"] = None if transform == "none" else transform
    if transform == "none" or True:
        d["observed"] = {**cap.observed_parts_per_million(obs_values, spec["lsl"], spec["usl"]), "n_excluded_out_of_spec": 0}
    # excluded readings that are out of specification are counted separately so exclusion cannot launder nonconforming product
    _, all_vals, _ = await _readings(param_id, t_from, t_to, machine_id, product_id, exclusions=False)    # the same window, exclusions switched off
    if len(all_vals) > len(obs_values):
        full = cap.observed_parts_per_million(all_vals, spec["lsl"], spec["usl"])
        d["observed"]["n_excluded_out_of_spec"] = max(0, (full["n_below"] + full["n_above"]) - (d["observed"]["n_below"] + d["observed"]["n_above"]))
        if d["observed"]["n_excluded_out_of_spec"]:                                          # list the excluded readings that are out of specification
            ids = m.frame["MEASUREMENT_ID"].tolist() if "MEASUREMENT_ID" in m.frame else []
            _m_all, _v_all, _g = await _readings(param_id, t_from, t_to, machine_id, product_id, exclusions=False)
            kept = set(ids)
            bad = (_v_all < spec["lsl"]) if spec["lsl"] is not None else np.zeros(len(_v_all), bool)
            bad = bad | ((_v_all > spec["usl"]) if spec["usl"] is not None else np.zeros(len(_v_all), bool))
            d["observed"]["excluded_out_of_spec_ids"] = [int(i) for i, b in zip(_m_all.frame["MEASUREMENT_ID"], bad) if b and int(i) not in kept]
    from app.services import logic as lsvc
    stab = await lsvc.stability_gate(param_id, t_from, t_to)
    if not stab["stability_ok"]:           # normality is judged only on a stable process: otherwise the test would mix the shifts it should find
        d["gates"]["normality_ok"] = None
        d["normality"]["status"], d["normality"]["reason"] = "not_assessed", "PROCESS_NOT_STABLE"
        d["warnings"] = [w_ for w_ in d["warnings"] if not w_.startswith("NORMALITY_REJECTED")] + ["NORMALITY_NOT_ASSESSED_PROCESS_NOT_STABLE"]
    elif d["gates"]["normality_ok"] is False:
        d["warnings"].append("NORMALITY_REJECTED")
    msa = (await lsvc.msa_status(param_id)).data
    d["gates"] |= {"stability": stab["stability"], "stability_ok": stab["stability_ok"], "n_signals": stab["n_signals"], "signal_ids": stab["signal_ids"], "msa_status": msa["status"]}
    acc = await _normality_acceptance(param_id)
    if acc is not None and d["gates"]["normality_ok"] is False:       # an engineer accepted normality with a recorded reason (audited): the gate holds, the test result stays visible
        d["normality"]["accepted"] = acc
        d["gates"]["normality_ok"] = True
        d["warnings"] = [w_ for w_ in d["warnings"] if w_ != "NORMALITY_REJECTED"] + ["NORMALITY_ACCEPTED_BY_ENGINEER"]
    d["gates"]["gates_passed"] = bool(stab["stability_ok"] and d["gates"]["normality_ok"])      # false: the numbers are returned but shown greyed
    d["intervals_valid"] = d["gates"]["normality_ok"] is not False                           # the interval formulas assume normal data
    if d["expected"].get("normality_ok") is False:
        d["expected"]["non_normal_method"] = f"/api/v1/parameters/{param_id}/capability/non-normal"       # the normal-model figure is never silent
    if strict:
        if not stab["stability_ok"]:
            raise PreconditionFailed("PROCESS_NOT_STABLE", f"The process is not shown to be stable (stability {stab['stability']!r}, {stab['n_signals']} unresolved signal(s)): capability indices are not predictive",
                                     stability=stab["stability"], n_signals=stab["n_signals"], signal_ids=stab["signal_ids"])
        if d["gates"]["normality_ok"] is False:
            raise PreconditionFailed("NON_NORMAL", "The readings are not normal: the normal-theory indices do not apply; use ?non_normal=auto or a transformation", normality=d["normality"])
        if msa["status"] == "unacceptable":
            raise PreconditionFailed("MSA_NOT_ACCEPTABLE", "The measurement system is not acceptable: the gauge cannot see this process", msa_status=msa)
    if not stab["stability_ok"]:
        d["capability_flag"] = "not_predictive"
        d["not_predictive"] = ["cp", "cpk", "cpu", "cpl", "expected_ppm"]          # Pp / Ppk and the observed PPM stay valid descriptions of the past
        d["warnings"].append("PROCESS_NOT_SHOWN_STABLE")
    if d["gates"]["normality_ok"] is False and non_normal == "auto":
        d["alternatives"] = {"fitted": None, "boxcox": None}
        try:
            fit = await executor.run_light(cap.box_cox_transformation, obs_values)
            d["alternatives"]["boxcox"] = {"lambda_hat": fit["lambda_hat"]}
            nn = await non_normal_fit(param_id, t_from, t_to, machine_id, product_id)
            d["alternatives"]["fitted"] = nn
        except Exception:               # noqa: BLE001  the alternatives are advice; their failure must not hide the indices
            pass
    thr, rule = appconfig.get_number("CAPABILITY_MIN", 1.33), ("point" if not appconfig.get_flag("CAPABILITY_JUDGE_LOWER", True) else "lower")
    d["verdicts"] = {k_: logic.capability_verdict(d.get(k_), d.get(f"{k_}_lower"), thr, rule) for k_ in ("cp", "cpk", "pp", "ppk")}
    d["verdict_rule"] = rule
    if d["sigma_within"] is None:                        # no within estimate (a single subgroup): there are no natural process limits either
        d["natural_process_limits"] = {"lower": None, "upper": None}
        return Outcome(d, m.query_ids[-1], m.counts)
    lo_, hi_ = logic.natural_process_limits(d["mean"], d["sigma_within"])
    d["natural_process_limits"] = {"lower": lo_, "upper": hi_}          # mean +/- 3 sigma_within: compare with the specification (not the X-bar limits)
    return Outcome(d, m.query_ids[-1], m.counts)


async def non_normal_fit(param_id, t_from, t_to, machine_id, product_id):
    out = await non_normal(param_id, t_from, t_to, machine_id, product_id, "percentile")
    return out.data if isinstance(out.data, dict) else None


async def non_normal(param_id, t_from, t_to, machine_id, product_id, method) -> Outcome:
    spec = await _parameter(param_id)
    m, values, _ = await _readings(param_id, t_from, t_to, machine_id, product_id)
    r = await _run(cap.percentile_method_non_normal, values, spec["lsl"], spec["usl"], method)
    r["warnings"] = ["POOR_FIT"] if r["gof_p"] is not None and r["gof_p"] < 0.05 else []
    return Outcome(r, m.query_ids[-1], m.counts)


async def box_cox_fit(param_id, t_from, t_to, machine_id, product_id, shift) -> Outcome:
    spec = await _parameter(param_id)
    m, values, _ = await _readings(param_id, t_from, t_to, machine_id, product_id)
    r = await _run(cap.box_cox_transformation, values, shift, MIN_N)
    lam = r["lambda_hat"]
    tf = lambda v: None if v is None else float(cap.box_cox([v + shift], lam)[0])
    r.update(lsl_t=tf(spec["lsl"]), usl_t=tf(spec["usl"]), target_t=tf(spec["target"]))
    return Outcome(r, m.query_ids[-1], m.counts)


async def johnson_fit(param_id, t_from, t_to, machine_id, product_id) -> Outcome:
    spec = await _parameter(param_id)
    m, values, _ = await _readings(param_id, t_from, t_to, machine_id, product_id)
    r = await _run(cap.johnson_transformation, values, spec["lsl"], spec["usl"], spec["target"])
    r["lambda_"] = r.pop("lambda")
    return Outcome(r, m.query_ids[-1], m.counts)


async def attribute(param_id, t_from, t_to, model) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    res = await repo.fetch_inspections(param_id, t_from, t_to)
    f = res.frame.sort_values(["INSPECTED_AT", "INSPECTION_ID"], kind="stable")
    if len(f) == 0:
        raise InsufficientData(0, 1)
    col = "DEFECTIVES" if model == "binomial" else "DEFECTS"
    c, s = f[col].to_numpy(dtype="float64"), f["SAMPLE_SIZE"].to_numpy(dtype="float64")
    r = await _run(cap.capability_for_count_data, model, c, s, 0.95, appconfig.get_sigma_shift())
    # gates: stability (no sample beyond 3-sigma limits of the pooled rate) and dispersion (chi-square test, as for the P / U charts)
    rate = c.sum() / s.sum()
    se = np.sqrt(rate * (1 - rate) / s) if model == "binomial" else np.sqrt(rate / s)
    z = (c / s - rate) / np.where(se > 0, se, np.inf)
    stable = bool(np.all(np.abs(z) <= 3))
    chi = float(np.sum(z ** 2))
    disp = None if len(c) < 2 else bool(chi <= stats.chi2.ppf(0.95, len(c) - 1))
    r["gates"] = {"stability_ok": stable, "dispersion_ok": disp}
    return Outcome(r, res.query_id, None)


async def dpmo(param_id, t_from, t_to) -> Outcome:
    if (await repo.fetch_parameter(param_id)).row is None:
        raise ParameterNotFound(param_id)
    res = await repo.fetch_inspections(param_id, t_from, t_to)
    f = res.frame
    if len(f) == 0:
        raise InsufficientData(0, 1)
    shift = appconfig.get_sigma_shift()
    rows = []
    # one row per distinct opportunity count: the count must not change inside a row (split the period)
    f = f.assign(_o=f["OPPORTUNITIES"].where(f["OPPORTUNITIES"].notna(), -1))
    for o, g in f.groupby("_o", sort=True):
        opp = None if o == -1 else float(o)
        units = float((g["UNITS"].where(g["UNITS"].notna(), g["SAMPLE_SIZE"])).sum())
        defects = float(g["DEFECTS"].fillna(0).sum())
        r = await _run(cap.dpu_dpo_dpmo, defects, units, opp, shift)
        rows.append({"key": "unspecified" if opp is None else f"opportunities={opp:g}", "defects": int(defects), "units": units,
                     "opportunities_per_unit": opp, **{k: r[k] for k in ("dpu", "dpo", "dpmo", "z_lt", "sigma_level", "fpy_poisson", "reason_code", "dpmo_upper_95")}})
    return Outcome({"rows": rows, "shift_convention": shift}, res.query_id, None)


async def taguchi_param(param_id, t_from, t_to, machine_id, product_id, cost_low, cost_high, currency) -> Outcome:
    spec = await _parameter(param_id)
    if spec["target"] is None:
        raise PreconditionFailed("TARGET_REQUIRED", "The parameter has no TARGET")
    m, values, _ = await _readings(param_id, t_from, t_to, machine_id, product_id)
    r = await _run(cap.taguchi_loss_function, spec["target"], spec["lsl"], spec["usl"], cost_low, cost_high, values)
    return Outcome({**r, "currency": currency}, m.query_ids[-1], m.counts)


async def _normality_acceptance(param_id: int):
    """The latest recorded acceptance of normality for the parameter (an audit entry NORMALITY_ACCEPTED), or None."""
    import json as _json
    rows = (await repo.fetch_audit_by_action("NORMALITY_ACCEPTED")).frame
    best = None
    for _, r in rows.iterrows():
        if str(r["ENTITY_TYPE"]) == "PARAMETER" and str(r["ENTITY_ID"]) == str(param_id):
            det = r["DETAILS"]
            det = _json.loads(det) if isinstance(det, str) else (det or {})
            cand = {"by": r["ACTOR"], "at": str(r["EVENT_AT"]), "reason": det.get("reason")}
            if best is None or cand["at"] >= best["at"]:
                best = cand
    return best
