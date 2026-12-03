"""Assemble the plotted series: assign limit rows to points, compute z, run the rule engine per limit
segment (so a pattern never spans a limit change). Pure, synchronous, no I/O, no clock."""
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from app.spc import rules
from app.spc.numeric import finite_or_none


@dataclass
class SeriesLimit:
    limit_id: int | None
    cl: float
    ucl: float
    lcl: float
    sigma: float
    sigma_method: str | None
    is_trial: bool
    valid_from: pd.Timestamp | None
    valid_to: pd.Timestamp | None
    source: str | None = None   # CTRL_LIMITS.LIMIT_SOURCE
    baseline_is_trial: bool = False   # frozen from fewer baseline subgroups than the chart type requires
    per_point_n: bool = False   # limits and z depend on each point's subgroup size n
    n_ref: int | None = None    # with per_point_n: sigma is sigma_xbar at this n, so within sigma = sigma * sqrt(n_ref)
    rbar: float | None = None   # explicit R_bar (rows that do not store it: baseline value)
    range_basis: str = "xbar"    # R_bar from the stored sigma: sigma_xbar d2 sqrt(n) ('xbar') or 3 sigma / A2~(n) ('median')
    lcl_is_clamped: bool | None = None   # NP chart: the computed LCL was below 0
    median: float | None = None  # G chart: median line
    p_hat: float | None = None   # G chart: 1 / (g_bar + 1)
    limit_form: str | None = None   # G chart: 'probability' | 'three_sigma'
    n: int | None = None        # NP chart: the constant sample size
    alpha: float | None = None  # S^2 chart: probability-limit alpha
    df: float | None = None     # S^2 chart: degrees of freedom of the limits shown
    span: int | None = None     # MAMR chart: the moving-average span w
    cl_time: float | None = None   # T chart: limits back-transformed (y ** 3.6)
    ucl_time: float | None = None
    lcl_time: float | None = None
    transform: str | None = None
    p0: float | None = None        # CCC chart
    median_ccc: float | None = None
    low_signal_possible: bool | None = None
    achieved_alpha_upper: float | None = None
    achieved_alpha_lower: float | None = None
    three_sigma_ucl: float | None = None
    var_sum: float | None = None   # D chart: sum_j w_j^2 u_j
    weights: dict | None = None    # D chart: class weights


def rbar_of(lim: "SeriesLimit", n: int) -> float:
    """The mean range behind a frozen X-bar/R or median row."""
    from app.spc import constants
    from app.spc.charts_variables import A2_MEDIAN
    if lim.rbar is not None:
        return lim.rbar
    if lim.range_basis == "midrange":                    # sigma = e_M(n) R_bar / d2(n)
        return lim.sigma * constants.d2(n) / constants.midrange_sd(n)
    if lim.range_basis == "median":
        return 3.0 * lim.sigma / constants.A2_median(n)
    return lim.sigma * constants.d2(n) * float(np.sqrt(n))


def within_sigma(lim: "SeriesLimit") -> float:
    """The sigma of one reading: the stored sigma, or sigma_xbar * sqrt(n_ref) when it was stored as sigma_xbar."""
    return lim.sigma * float(np.sqrt(lim.n_ref)) if lim.n_ref else lim.sigma


def _owners(t: pd.Series, limits: Sequence[SeriesLimit]) -> np.ndarray:
    """Index of the limit row that applies to each point (-1 = none); later rows override earlier ones."""
    owner = np.full(len(t), -1, dtype="int64")
    for k, lim in enumerate(limits):
        mask = np.ones(len(t), dtype=bool)
        if lim.valid_from is not None:
            mask &= (t >= lim.valid_from).to_numpy()
        if lim.valid_to is not None:
            mask &= (t < lim.valid_to).to_numpy()
        owner[mask] = k
    return owner


def _uses_n(lim: SeriesLimit, sizes_seg) -> bool:
    """Scale by each point's n? Not when every point of an sbar row has the baseline's n: the stored sigma_xbar and the
    stored UCL/LCL then apply as they are, with no rounding noise at the limit."""
    if not lim.per_point_n or sizes_seg is None:
        return False
    return not (lim.n_ref is not None and bool(np.all(np.asarray(sizes_seg) == lim.n_ref)))


def _evaluate(x, lim, n, rule_set, chart_type, custom_rules, limit_comparison):
    """rules.evaluate over one segment. With per-point subgroup sizes the rules run on z = (xbar - cl) / (sigma / sqrt(n))
    against CL 0, sigma 1 and limits +/-3, never on the raw means with one sigma."""
    if n is None:
        return rules.evaluate(x, lim.cl, lim.sigma, rule_set, lim.ucl, lim.lcl, chart_type=chart_type,
                              custom_rules=custom_rules, limit_comparison=limit_comparison)
    z = (x - lim.cl) / (within_sigma(lim) / np.sqrt(np.asarray(n, dtype="float64")))
    return rules.evaluate(z, 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type, custom_rules=custom_rules,
                          limit_comparison=limit_comparison)


def signal_records(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    limits: Sequence[SeriesLimit],
    rule_set: str,
    chart_type: str | None = None,
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    limit_comparison: str = "strict",
    n: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Flat signals from rules.evaluate(), one evaluation per non-trial limit row (a pattern never spans
    a limit change). Each record: point_id, rule_code, side, severity, pattern_point_ids, limit_id."""
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    owner = _owners(t, limits)
    out: list[dict[str, Any]] = []
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if lim.is_trial or len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0)                 or not (lim.lcl < lim.cl < lim.ucl):
            continue
        for s in _evaluate(values[idx], lim, n[idx] if (n is not None and _uses_n(lim, n[idx])) else None, rule_set, chart_type, custom_rules,
                           limit_comparison):
            out.append({
                "point_id": int(point_ids[idx[s["point_index"]]]), "rule_code": s["rule_code"], "side": s["side"],
                "severity": s["severity"], "limit_id": lim.limit_id,
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in s["pattern_indices"]],
            })
    return out


def assemble_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    limits: Sequence[SeriesLimit],
    rule_set: str,
    chart_type: str | None = None,
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    limit_comparison: str = "strict",
    excluded: Sequence[bool] | None = None,
    sizes: np.ndarray | None = None,
    subgroup_ids: np.ndarray | None = None,
    sds: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Returns one dict per point: point_id, t, value, z, z_reason_code, signals, is_excluded, limit_id, cl, ucl, lcl.
    Excluded points (excluded[i]) keep z and their limit row but are not evaluated and do not take part in any
    rule pattern.
    Trial limits (is_trial=True) give z but never signals. A point covered by several limit rows uses
    the latest one (ordered by valid_from, limit_id); a point covered by none gets z=None/NO_LIMITS."""
    n = len(values)
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    owner = _owners(t, limits)

    z: list[float | None] = [None] * n
    reason: list[str | None] = ["NO_LIMITS"] * n
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    skip = np.zeros(n, dtype=bool) if excluded is None else np.asarray(excluded, dtype=bool)

    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if len(idx) == 0:
            continue
        x = values[idx]
        if lim.sigma is None or not np.isfinite(lim.sigma) or lim.sigma <= 0:
            for i in idx:
                reason[i] = "ZERO_SIGMA"
            continue
        use_n = sizes is not None and _uses_n(lim, sizes[idx])
        denom = lim.sigma if not use_n else within_sigma(lim) / np.sqrt(sizes[idx].astype("float64"))
        for i, zi in zip(idx, (x - lim.cl) / denom):
            z[i], reason[i] = finite_or_none(float(zi), "Z_NOT_FINITE")
        if lim.is_trial or not (lim.lcl < lim.cl < lim.ucl):
            continue
        ev = idx[~skip[idx]]
        for sig in _evaluate(values[ev], lim, sizes[ev] if use_n else None, rule_set, chart_type, custom_rules,
                             limit_comparison):
            signals[ev[sig["point_index"]]].append({
                "rule_code": sig["rule_code"], "side": sig["side"], "severity": sig["severity"],
                "pattern_point_ids": [int(point_ids[ev[j]]) for j in sig["pattern_indices"]],
            })

    def band(i: int) -> tuple[float | None, float | None, float | None]:
        if owner[i] < 0:
            return None, None, None
        lim = limits[owner[i]]
        if (sizes is None or not lim.per_point_n or lim.sigma is None or not np.isfinite(lim.sigma)
                or (lim.n_ref is not None and sizes[i] == lim.n_ref)):
            return lim.cl, lim.ucl, lim.lcl
        half = 3.0 * within_sigma(lim) / float(np.sqrt(sizes[i]))
        return lim.cl, lim.cl + half, lim.cl - half

    return [
        {"point_id": int(point_ids[i]), "t": t.iloc[i], "value": float(values[i]), "z": z[i],
         "z_reason_code": reason[i], "signals": signals[i], "is_excluded": bool(skip[i]),
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         "cl": band(i)[0], "ucl": band(i)[1], "lcl": band(i)[2],
         "subgroup_id": None if subgroup_ids is None else int(subgroup_ids[i]),
         "n": None if sizes is None else int(sizes[i]),
         "xbar": None if sizes is None else float(values[i])}
        for i in range(n)
    ]


def spread_gate(times: pd.Series, spread: np.ndarray, sizes: np.ndarray, limits: Sequence[SeriesLimit],
                comparison: str = "strict", kind: str = "range") -> tuple[bool, list[int]]:
    """Spread-chart gate of the X-bar charts. For each frozen limit row and each point of size n:
      kind 'range': R_bar = sigma_xbar d2(n) sqrt(n) (sigma stored as R_bar / (d2 sqrt(n))); limits D3 R_bar, D4 R_bar;
      kind 's':     S_bar = c4(n) * within sigma;  limits B3(n) S_bar, B4(n) S_bar (B3 = 0 is a floor, not a limit).
    spread is the subgroup range / standard deviation (NaN for n = 1: skipped). Returns (in_control, indices beyond)."""
    from app.spc import constants
    from app.spc.subgroups import b3_and_b4, c4_n, d3_and_d4, fixed_limits_phase_ii
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    owner = _owners(t, limits)
    bad: list[int] = []
    for i in np.flatnonzero(owner >= 0):
        lim = limits[owner[i]]
        if lim.is_trial or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0) or not np.isfinite(spread[i]):
            continue
        n = int(sizes[i])
        if kind == "range":
            centre = rbar_of(lim, n)
            lo, hi, clamped = d3_and_d4(n)
        else:
            centre = c4_n(n) * within_sigma(lim)
            lo, hi, clamped = b3_and_b4(n)
        side = fixed_limits_phase_ii([spread[i]], hi * centre, -np.inf if clamped else lo * centre, comparison)[0]
        if side is not None:
            bad.append(int(i))
    return (not bad), bad


def assemble_spread_series(
    point_ids: np.ndarray,
    subgroup_ids: np.ndarray,
    times: pd.Series,
    ranges: np.ndarray,
    sizes: np.ndarray,
    limits: Sequence[SeriesLimit],
    comparison: str = "strict",
    kind: str = "range",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """The spread panel of an X-bar chart: kind 'range' = R chart (XBAR_R), 's' = S chart (XBAR_S), whose fixed sigma hat is
    the row's within sigma (S_bar / c4, or pooled), each point CL_i = c4(n_i) sigma hat, UCL_i = B4 CL_i, LCL_i = B3 CL_i.
    The R chart panel of an X-bar/R chart. The frozen row stores sigma_xbar = R_bar / (d2 sqrt(n)), so the fixed sigma hat
    is sigma_xbar * sqrt(n); each point then has CL = d2(n) sigma hat, UCL = D4 CL, LCL = D3 CL (charts_variables.r_chart).
    Only 'beyond_limit' is evaluated, and a clamped LCL (D3 = 0) never signals low. Trial limits give no signals.
    Returns (points, limit rows, in_control)."""
    from app.spc import constants
    from app.spc.charts_variables import r_chart, s_chart
    chart_fn = r_chart if kind == "range" else s_chart
    from app.spc.subgroups import fixed_limits_phase_ii
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    owner = _owners(t, limits)
    n_pts = len(ranges)
    cl = np.full(n_pts, np.nan); ucl = np.full(n_pts, np.nan); lcl = np.full(n_pts, np.nan)
    clamped = np.zeros(n_pts, dtype=bool)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n_pts)]
    rows: list[dict[str, Any]] = []
    in_control = True
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        ok = bool(lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0)
        ref = int(sizes[idx[0]]) if len(idx) else (int(sizes[0]) if n_pts else None)
        if not ok or ref is None or ref < 2:
            continue
        sigma_hat = rbar_of(lim, ref) / constants.d2(ref) if kind == "range" else within_sigma(lim)
        if len(idx):
            res = chart_fn(ranges[idx], sizes[idx], sigma_hat)
            cl[idx], ucl[idx], lcl[idx] = res.cl, res.ucl, res.lcl
            clamped[idx] = res.lcl_is_clamped
            if not lim.is_trial:
                lo = np.where(res.lcl_is_clamped, -np.inf, res.lcl)
                for pos, side in zip(idx, fixed_limits_phase_ii(ranges[idx], res.ucl, lo, comparison)):
                    if side is not None and np.isfinite(ranges[pos]):
                        signals[pos].append({"rule_code": "beyond_limit", "side": "UPPER" if side == "high" else "LOWER",
                                             "severity": "high", "pattern_point_ids": [int(point_ids[pos])]})
                        in_control = False
        one = chart_fn([0.0, 0.0], [ref, ref], sigma_hat)
        rows.append({"limit_id": lim.limit_id, "valid_from": lim.valid_from, "valid_to": lim.valid_to,
                     "cl": one.cl[0], "ucl": one.ucl[0], "lcl": one.lcl[0], "sigma": sigma_hat,
                     "lcl_is_clamped": one.lcl_is_clamped[0], "is_trial": lim.is_trial or lim.baseline_is_trial})
    points = [
        {"subgroup_id": int(subgroup_ids[i]), "point_id": int(point_ids[i]), "t": t.iloc[i], "n": int(sizes[i]),
         "value": None if not np.isfinite(ranges[i]) else float(ranges[i]), "signals": signals[i],
         "cl": None if np.isnan(cl[i]) else float(cl[i]), "ucl": None if np.isnan(ucl[i]) else float(ucl[i]),
         "lcl": None if np.isnan(lcl[i]) else float(lcl[i]), "lcl_is_clamped": bool(clamped[i])}
        for i in range(n_pts) if np.isfinite(ranges[i])
    ]
    return points, rows, in_control


def assemble_s2_series(
    point_ids: np.ndarray,
    subgroup_ids: np.ndarray,
    times: pd.Series,
    variances: np.ndarray,
    sizes: np.ndarray,
    limits: Sequence[SeriesLimit],
    comparison: str = "strict",
) -> list[dict[str, Any]]:
    """Points of the S^2 chart. The frozen row stores CL = pooled variance; each point's limits come from its own df = n - 1
    (s2_variance_chart). Probability limits: no z, no zone rules; only 'beyond_limit' runs (a point below the positive LCL
    is a low-side signal). Trial limits give no signals. One dict per point, shaped like assemble_series."""
    from app.spc.charts_variables import s2_variance_chart
    from app.spc.subgroups import fixed_limits_phase_ii
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    owner = _owners(t, limits)
    n_pts = len(variances)
    cl = np.full(n_pts, np.nan); ucl = np.full(n_pts, np.nan); lcl = np.full(n_pts, np.nan)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n_pts)]
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if len(idx) == 0 or not (lim.cl and np.isfinite(lim.cl) and lim.cl > 0):
            continue
        res = s2_variance_chart(np.full(len(idx), lim.cl), sizes[idx])    # pooled variance = the frozen CL
        cl[idx], ucl[idx], lcl[idx] = res.cl, res.point_ucl, res.point_lcl
        if lim.is_trial:
            continue
        for pos, side in zip(idx, fixed_limits_phase_ii(variances[idx], ucl[idx], lcl[idx], comparison)):
            if side is not None:
                signals[pos].append({"rule_code": "beyond_limit", "side": "UPPER" if side == "high" else "LOWER",
                                     "severity": "high", "pattern_point_ids": [int(point_ids[pos])]})
    return [
        {"point_id": int(point_ids[i]), "t": t.iloc[i], "value": float(variances[i]), "z": None,
         "z_reason_code": "NOT_APPLICABLE" if not np.isnan(cl[i]) else "NO_LIMITS", "signals": signals[i],
         "is_excluded": False, "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         "cl": None if np.isnan(cl[i]) else float(cl[i]), "ucl": None if np.isnan(ucl[i]) else float(ucl[i]),
         "lcl": None if np.isnan(lcl[i]) else float(lcl[i]), "subgroup_id": int(subgroup_ids[i]), "n": int(sizes[i]),
         "xbar": None}
        for i in range(n_pts)
    ]


def assemble_mr_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    limits: Sequence[SeriesLimit],
    mrbars: Sequence[float | None],
    comparison: str = "strict",
    breaks: Sequence = (),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """The moving-range chart of an individuals chart: point i >= 2 plots MR_i = |x_i - x_(i-1)| at the time of x_i. Each limit
    row has CL = its MR_bar (mrbars, aligned with limits), UCL = D4(2) MR_bar, LCL = 0 (a clamp: never a low signal). Only
    'beyond_limit' (above the UCL) runs; trial limits give no signals. Returns (points, limit rows, in_control)."""
    from app.spc.charts_variables import moving_range_mr_chart
    from app.spc.subgroups import fixed_limits_phase_ii
    x = np.asarray(values, dtype="float64")
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    mr = np.abs(np.diff(x))
    ids, mt = point_ids[1:], t.iloc[1:].reset_index(drop=True)
    keep = np.ones(len(mr), dtype=bool)
    tp = t.iloc[:-1].reset_index(drop=True)
    for b in breaks:                                    # an MR never spans a changeover / tool change
        b = pd.Timestamp(b)
        keep &= ~((tp < b) & (b <= mt)).to_numpy()
    owner = _owners(mt, limits)
    cl = np.full(len(mr), np.nan); ucl = np.full(len(mr), np.nan)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(len(mr))]
    rows: list[dict[str, Any]] = []
    in_control = True
    for k, (lim, mbar) in enumerate(zip(limits, mrbars)):
        if not (mbar and np.isfinite(mbar) and mbar > 0):
            continue
        res = moving_range_mr_chart([0.0, mbar], mbar)
        rows.append({"limit_id": lim.limit_id, "valid_from": lim.valid_from, "valid_to": lim.valid_to, "cl": res.cl,
                     "ucl": res.ucl, "lcl": 0.0, "sigma": res.sigma, "lcl_is_clamped": True,
                     "is_trial": lim.is_trial or lim.baseline_is_trial})
        idx = np.flatnonzero((owner == k) & keep)
        cl[idx], ucl[idx] = res.cl, res.ucl
        if lim.is_trial:
            continue
        for pos, side in zip(idx, fixed_limits_phase_ii(mr[idx], res.ucl, -np.inf, comparison)):
            if side is not None:
                signals[pos].append({"rule_code": "beyond_limit", "side": "UPPER", "severity": "high",
                                     "pattern_point_ids": [int(ids[pos])]})
                in_control = False
    points = [
        {"subgroup_id": None, "n": None, "measurement_id": int(ids[i]), "point_id": int(ids[i]), "t": mt.iloc[i],
         "value": float(mr[i]), "signals": signals[i], "cl": None if np.isnan(cl[i]) else float(cl[i]),
         "ucl": None if np.isnan(ucl[i]) else float(ucl[i]), "lcl": None if np.isnan(cl[i]) else 0.0, "lcl_is_clamped": True}
        for i in range(len(mr)) if keep[i]
    ]
    return points, rows, in_control


def assemble_mamr_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    limits: Sequence[SeriesLimit],
    w: int,
    gap_multiple: float = 3.0,
    comparison: str = "strict",
) -> list[dict[str, Any]]:
    """Points of the moving average (MAMR) chart. Each limit row stores CL and sigma = MR_bar / d2(2) of single readings; point i
    has MA_i (w_eff readings), limits CL +/- 3 sigma / sqrt(w_eff), z = (MA - CL) / (sigma / sqrt(w_eff)). Successive averages
    share readings, so only 'beyond_limit' runs; trial limits give no signals."""
    from app.spc.charts_variables import moving_average_chart_mamr
    from app.spc.subgroups import fixed_limits_phase_ii
    x = np.asarray(values, dtype="float64")
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    res = moving_average_chart_mamr(x, t, w, gap_multiple)
    ma, weff = np.asarray(res.ma, dtype="float64"), np.asarray(res.w_eff, dtype="float64")
    owner = _owners(t, limits)
    n = len(x)
    cl = np.full(n, np.nan); ucl = np.full(n, np.nan); lcl = np.full(n, np.nan); z = np.full(n, np.nan)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            continue
        half = 3.0 * lim.sigma / np.sqrt(weff[idx])
        cl[idx], ucl[idx], lcl[idx] = lim.cl, lim.cl + half, lim.cl - half
        z[idx] = (ma[idx] - lim.cl) / (lim.sigma / np.sqrt(weff[idx]))
        if lim.is_trial:
            continue
        for pos, side in zip(idx, fixed_limits_phase_ii(ma[idx], ucl[idx], lcl[idx], comparison)):
            if side is not None:
                signals[pos].append({"rule_code": "beyond_limit", "side": "UPPER" if side == "high" else "LOWER",
                                     "severity": "high", "pattern_point_ids": [int(point_ids[pos])]})
    return [
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(ma[i]),
         "raw": float(x[i]), "w_eff": int(weff[i]), "z": None if np.isnan(z[i]) else float(z[i]),
         "z_reason_code": None if not np.isnan(z[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         "cl": None if np.isnan(cl[i]) else float(cl[i]), "ucl": None if np.isnan(ucl[i]) else float(ucl[i]),
         "lcl": None if np.isnan(lcl[i]) else float(lcl[i]), "subgroup_id": None, "n": None, "xbar": None}
        for i in range(n)
    ]


def assemble_trend_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    t_index: Sequence[int],
    intercept: float,
    slope: float,
    limits: Sequence[SeriesLimit],
    rule_set: str,
    chart_type: str | None = None,
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    limit_comparison: str = "strict",
) -> list[dict[str, Any]]:
    """Points of the trend (regression) chart: fitted = a + b t_index, residual = value - fitted, sloped limits
    fitted +/- 3 sigma (sigma of the limit row valid at the point). Rules run on the standardised residuals
    (CL 0, sigma 1, limits +/-3) per limit row; trial limits give no signals. One dict per point."""
    x = np.asarray(values, dtype="float64")
    ti = np.asarray(t_index, dtype="float64")
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    fitted = intercept + slope * ti
    resid = x - fitted
    owner = _owners(t, limits)
    n = len(x)
    sig = np.full(n, np.nan)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            continue
        sig[idx] = lim.sigma
        if lim.is_trial:
            continue
        for sg in rules.evaluate(resid[idx] / lim.sigma, 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type,
                                 custom_rules=custom_rules, limit_comparison=limit_comparison):
            signals[idx[sg["point_index"]]].append({
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    return [
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "t_index": int(ti[i]),
         "value": float(x[i]), "fitted": float(fitted[i]), "residual": float(resid[i]),
         "z": None if np.isnan(sig[i]) else float(resid[i] / sig[i]),
         "z_reason_code": None if not np.isnan(sig[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         "cl": float(fitted[i]), "ucl": None if np.isnan(sig[i]) else float(fitted[i] + 3.0 * sig[i]),
         "lcl": None if np.isnan(sig[i]) else float(fitted[i] - 3.0 * sig[i]),
         "subgroup_id": None, "n": None, "xbar": None}
        for i in range(n)
    ]


def assemble_residual_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    phi: float,
    c: float,
    limits: Sequence[SeriesLimit],
    rule_set: str,
    chart_type: str | None = None,
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    limit_comparison: str = "strict",
) -> list[dict[str, Any]]:
    """Points of the residual chart: predicted_t = c + phi x_(t-1), residual_t = x_t - predicted_t (the first reading has
    neither). Limits CL 0, +/- 3 sigma_e of the limit row valid at the point. Rules run on the standardised residuals per limit
    row; trial limits give no signals."""
    x = np.asarray(values, dtype="float64")
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    n = len(x)
    pred = np.full(n, np.nan)
    pred[1:] = c + phi * x[:-1]
    resid = x - pred
    owner = _owners(t, limits)
    sig = np.full(n, np.nan)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for k, lim in enumerate(limits):
        idx = np.flatnonzero((owner == k) & ~np.isnan(resid))
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            continue
        sig[idx] = lim.sigma
        if lim.is_trial:
            continue
        for sg in rules.evaluate(resid[idx] / lim.sigma, 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type,
                                 custom_rules=custom_rules, limit_comparison=limit_comparison):
            signals[idx[sg["point_index"]]].append({
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    nn = lambda v: None if np.isnan(v) else float(v)
    return [
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
         "predicted": nn(pred[i]), "residual": nn(resid[i]), "z": None if np.isnan(sig[i]) else float(resid[i] / sig[i]),
         "z_reason_code": None if not np.isnan(sig[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": 0.0 if not np.isnan(resid[i]) else None,
         "ucl": None if np.isnan(sig[i]) else float(3.0 * sig[i]), "lcl": None if np.isnan(sig[i]) else float(-3.0 * sig[i]),
         "subgroup_id": None, "n": None, "xbar": None}
        for i in range(n)
    ]


def assemble_zmr_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    products: Sequence[Any],
    zr: Any,
    limits: Sequence[SeriesLimit],
    rule_set: str,
    chart_type: str | None = None,
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    limit_comparison: str = "strict",
) -> list[dict[str, Any]]:
    """Points of the short-run Z-MR chart (zr: charts_variables.ZmrResult). Evaluated points have Z against the fixed limits
    CL 0, +/-3; the rules run on the evaluated Z in time order per limit row; trial limits give no signals. Points of a product
    without a usable baseline (or sigma_p = 0) are shown but not evaluated (evaluated False)."""
    x = np.asarray(values, dtype="float64")
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    n = len(x)
    ev = np.asarray(zr.evaluated, dtype=bool)
    z = np.array([np.nan if v is None else v for v in zr.z], dtype="float64")
    owner = _owners(t, limits)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for k, lim in enumerate(limits):
        idx = np.flatnonzero((owner == k) & ev)
        if lim.is_trial or len(idx) == 0:
            continue
        for sg in rules.evaluate(z[idx], 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type, custom_rules=custom_rules,
                                 limit_comparison=limit_comparison):
            signals[idx[sg["point_index"]]].append({
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    prod = [None if p is None or (isinstance(p, float) and np.isnan(p)) or p is pd.NA else str(p) for p in products]
    return [
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
         "product_id": prod[i], "target": zr.target[i], "sigma_p": zr.sigma_p[i], "z": zr.z[i], "mr_z": zr.mr_z[i],
         "z_reason_code": zr.reason[i], "evaluated": bool(ev[i]), "signals": signals[i], "is_excluded": False,
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         "cl": 0.0 if ev[i] else None, "ucl": 3.0 if ev[i] else None, "lcl": -3.0 if ev[i] else None,
         "subgroup_id": None, "n": None, "xbar": None}
        for i in range(n)
    ]


def assemble_zone_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    limits: Sequence[SeriesLimit],
    weights: Sequence[int],
    threshold: int,
) -> list[dict[str, Any]]:
    """Points of the zone chart: per limit row (CL, sigma) the Jaehn score restarts at the row's first point. Points before the
    first row have no zone. Signals ('ZONE_SCORE', side by the run's side) are listed for frozen rows only."""
    from app.spc.charts_variables import zone_chart
    x = np.asarray(values, dtype="float64")
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    owner = _owners(t, limits)
    n = len(x)
    zp: list[Any] = [None] * n
    start: list[int] = [0] * n
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if len(idx) == 0:
            continue
        for pos, zr in zip(idx, zone_chart(x[idx], lim.cl, lim.sigma, weights, threshold)):
            zp[pos] = zr
            start[pos] = int(idx[zr.start])
    out = []
    for i in range(n):
        zr = zp[i]
        sigs = []
        if zr is not None and zr.signal and not limits[owner[i]].is_trial:
            sigs.append({"rule_code": "ZONE_SCORE", "side": "UPPER" if zr.side == "above" else "LOWER", "severity": "high",
                         "pattern_point_ids": [int(point_ids[j]) for j in range(start[i], i + 1)
                                               if owner[j] == owner[i]]})
        out.append({
            "point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
            "z": None if zr is None else zr.z, "z_reason_code": None if zr is not None else "NO_LIMITS",
            "zone": None if zr is None else zr.zone, "side": None if zr is None else zr.side,
            "weight": None if zr is None else zr.weight, "score": None if zr is None else zr.score,
            "signal": None if zr is None else zr.signal, "signals": sigs, "is_excluded": False,
            "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
            "cl": None if owner[i] < 0 else limits[owner[i]].cl,
            "ucl": None if owner[i] < 0 else limits[owner[i]].ucl, "lcl": None if owner[i] < 0 else limits[owner[i]].lcl,
            "subgroup_id": None, "n": None, "xbar": None})
    return out


def assemble_lj_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    levels: Sequence[Any],
    limits: Sequence[SeriesLimit],
    comparison: str = "strict",
) -> list[dict[str, Any]]:
    """Points of the Levey-Jennings chart. Each limit row is a control lot (CL = mean, sigma = s); the rules 1_3s (reject) and
    1_2s_warning (warning) run on z = (x - mean) / s within the row only, so nothing carries across a lot change. Trial rows
    (no frozen lot) give no signals."""
    x = np.asarray(values, dtype="float64")
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    owner = _owners(t, limits)
    n = len(x)
    z = np.full(n, np.nan)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    plan = [{"rule_code": "1_3s", "enabled": True, "params": None}, {"rule_code": "1_2s_warning", "enabled": True, "params": None}]
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            continue
        z[idx] = (x[idx] - lim.cl) / lim.sigma
        if lim.is_trial:
            continue
        for sg in rules.evaluate(x[idx], lim.cl, lim.sigma, rules.CUSTOM, lim.cl + 3 * lim.sigma, lim.cl - 3 * lim.sigma,
                                 custom_rules=plan, limit_comparison=comparison):
            signals[idx[sg["point_index"]]].append({
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    lv = [None if l is None or (isinstance(l, float) and np.isnan(l)) or l is pd.NA else str(l) for l in levels]
    return [
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
         "run_id": None, "level": lv[i], "z": None if np.isnan(z[i]) else float(z[i]),
         "z_reason_code": None if not np.isnan(z[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id,
         "cl": None if owner[i] < 0 else limits[owner[i]].cl, "ucl": None if owner[i] < 0 else limits[owner[i]].ucl,
         "lcl": None if owner[i] < 0 else limits[owner[i]].lcl, "subgroup_id": None, "n": None, "xbar": None}
        for i in range(n)
    ]


def assemble_ewma_pred_series(
    point_ids: np.ndarray,
    times: pd.Series,
    values: np.ndarray,
    forecast: Sequence[float],
    error: Sequence[float],
    limits: Sequence[SeriesLimit],
    rule_set: str,
    chart_type: str | None = None,
    custom_rules: Sequence[Mapping[str, Any]] | None = None,
    limit_comparison: str = "strict",
) -> list[dict[str, Any]]:
    """Points of the EWMA prediction chart: the plotted statistic is the forecast error e_t = x_t - z_(t-1) with CL 0 and limits
    +/- 3 sigma_e of the limit row valid at the point. Rules run on the standardised errors per limit row; trial limits give no signals."""
    x = np.asarray(values, dtype="float64")
    e = np.asarray(error, dtype="float64")
    t = pd.Series(pd.to_datetime(times)).reset_index(drop=True)
    owner = _owners(t, limits)
    n = len(x)
    sig = np.full(n, np.nan)
    signals: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    for k, lim in enumerate(limits):
        idx = np.flatnonzero(owner == k)
        if len(idx) == 0 or not (lim.sigma and np.isfinite(lim.sigma) and lim.sigma > 0):
            continue
        sig[idx] = lim.sigma
        if lim.is_trial:
            continue
        for sg in rules.evaluate(e[idx] / lim.sigma, 0.0, 1.0, rule_set, 3.0, -3.0, chart_type=chart_type,
                                 custom_rules=custom_rules, limit_comparison=limit_comparison):
            signals[idx[sg["point_index"]]].append({
                "rule_code": sg["rule_code"], "side": sg["side"], "severity": sg["severity"],
                "pattern_point_ids": [int(point_ids[idx[j]]) for j in sg["pattern_indices"]]})
    return [
        {"point_id": int(point_ids[i]), "measurement_id": int(point_ids[i]), "t": t.iloc[i], "value": float(x[i]),
         "forecast": float(forecast[i]), "error": float(e[i]), "z": None if np.isnan(sig[i]) else float(e[i] / sig[i]),
         "z_reason_code": None if not np.isnan(sig[i]) else "NO_LIMITS", "signals": signals[i], "is_excluded": False,
         "limit_id": None if owner[i] < 0 else limits[owner[i]].limit_id, "cl": 0.0,
         "ucl": None if np.isnan(sig[i]) else float(3.0 * sig[i]), "lcl": None if np.isnan(sig[i]) else float(-3.0 * sig[i]),
         "subgroup_id": None, "n": None, "xbar": None}
        for i in range(n)
    ]
