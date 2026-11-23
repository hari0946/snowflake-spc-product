"""Measurement system analysis (float64, no I/O): gauge R&R (ANOVA, average and range), % tolerance, bias, linearity, Type 1 study, attribute
agreement, measurement uncertainty and gauge stability. Study data arrive as complete balanced arrays; the service rejects unbalanced studies."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from app.errors import InsufficientData, PreconditionFailed, ZeroVariance
from app.spc import constants
from app.spc import subgroups as sg

SPREAD_MULTIPLIER = 6.0
SQRT2 = 1.41            # AIAG ndc constant (prompt: 1.41)


class UnbalancedStudy(PreconditionFailed):
    """422-style precondition: missing cells in a crossed study."""
    status_code = 422

    def __init__(self, missing: list) -> None:
        super().__init__("UNBALANCED_STUDY", f"The study is unbalanced: {len(missing)} missing cell(s)", missing_cells=missing[:50])


def verdict_of(pct: float | None) -> str | None:
    """< 10 % acceptable, 10-30 % conditional, > 30 % unacceptable."""
    if pct is None:
        return None
    return "acceptable" if pct < 10 else "conditional" if pct <= 30 else "unacceptable"


# ------------------------------------------------------------------ 86 % of tolerance

def of_tolerance(grr: float, lsl=None, usl=None, multiplier: float = SPREAD_MULTIPLIER, process_mean: float | None = None) -> dict:
    """%Tolerance = 100 multiplier GRR / (USL - LSL). One-sided: 100 (multiplier / 2) GRR / |limit - process mean| (flagged one_sided; needs the mean).
    No tolerance: value None, reason TOLERANCE_REQUIRED. USL <= LSL -> ValueError. multiplier must be 6 or 5.15."""
    if multiplier not in (6, 6.0, 5.15):
        raise ValueError("the spread multiplier is 6 or 5.15")
    out = {"pct_grr_tol": None, "spread_multiplier": float(multiplier), "tolerance": None, "one_sided": False, "reason": None, "verdict": None}
    if lsl is not None and usl is not None:
        if not usl > lsl:
            raise ValueError("USL must be above LSL")
        out.update(tolerance=usl - lsl, pct_grr_tol=100 * multiplier * grr / (usl - lsl))
    elif (lsl is None) != (usl is None):
        if process_mean is None:
            out["reason"] = "TOLERANCE_REQUIRED"
            return out
        lim = usl if usl is not None else lsl
        d = abs(lim - process_mean)
        out.update(one_sided=True, tolerance=d, pct_grr_tol=100 * (multiplier / 2) * grr / d if d > 0 else None)
    else:
        out["reason"] = "TOLERANCE_REQUIRED"
    out["verdict"] = verdict_of(out["pct_grr_tol"])
    return out


def _finish(ev2: float, av2: float, pv2: float, flags: dict, lsl, usl, multiplier, ndc_const=SQRT2, mean=None, hist_sigma=None) -> dict:
    grr = math.sqrt(ev2 + av2)
    pv = math.sqrt(pv2)
    tv = math.sqrt(grr ** 2 + pv2) if hist_sigma is None else float(hist_sigma)
    tol = of_tolerance(grr, lsl, usl, multiplier, mean)
    pct_tv = 100 * grr / tv if tv > 0 else None
    pv_zero = pv == 0
    basis = "tolerance" if (pv_zero and tol["pct_grr_tol"] is not None) else "tv"
    pct_basis = tol["pct_grr_tol"] if basis == "tolerance" else pct_tv
    return {"ev": math.sqrt(ev2), "av": math.sqrt(av2), "grr": grr, "pv": pv, "tv": tv, "pct_grr_tv": pct_tv, "pct_contribution": 100 * grr ** 2 / (grr ** 2 + pv2) if grr ** 2 + pv2 > 0 else None,
            "pct_grr_tol": tol["pct_grr_tol"], "spread_multiplier": tol["spread_multiplier"], "tolerance": tol["tolerance"], "tolerance_one_sided": tol["one_sided"],
            "tolerance_reason": tol["reason"], "ndc": int(math.floor(ndc_const * pv / grr)) if grr > 0 else None, "verdict": verdict_of(pct_basis),
            "verdict_basis": basis, "pv_zero": pv_zero, **flags}


# ------------------------------------------------------------------ 84 ANOVA method

def gauge_r_r_anova_method(data, lsl=None, usl=None, pool_p: float = 0.05, multiplier: float = SPREAD_MULTIPLIER, historical_sigma: float | None = None,
                           process_mean: float | None = None) -> dict:
    """Crossed study y[part, operator, trial] by two-way ANOVA with interaction. If the interaction F-test p > pool_p (use 1.0 to never pool; AIAG uses 0.25) the interaction
    is pooled into the error. EV^2 = MS_E (or MS_E'), AV^2 = sigma_op^2 + sigma_int^2 (negative components clamped at 0 and listed), PV^2, GRR =
    sqrt(EV^2 + AV^2), TV = sqrt(GRR^2 + PV^2) (or `historical_sigma`), %GRR(TV), %GRR(tolerance), % contribution and ndc = floor(1.41 PV / GRR).
    r = 1 -> InsufficientData; fewer than 2 parts or operators -> InsufficientData. Zero repeatability variance and zero reproducibility
    -> ZeroVariance."""
    y = np.asarray(data, dtype="float64")
    if y.ndim != 3 or not np.all(np.isfinite(y)):
        raise ValueError("data must be a complete parts x operators x trials array")
    p, o, r = y.shape
    if r < 2:
        raise InsufficientData(r, 2, "at least 2 trials are needed to estimate repeatability")
    if p < 2 or o < 2:
        raise InsufficientData(min(p, o), 2, "at least 2 parts and 2 operators are needed")
    g = y.mean()
    pm, om, cm = y.mean(axis=(1, 2)), y.mean(axis=(0, 2)), y.mean(axis=2)
    ss_part = o * r * np.sum((pm - g) ** 2)
    ss_op = p * r * np.sum((om - g) ** 2)
    ss_int = r * np.sum((cm - pm[:, None] - om[None, :] + g) ** 2)
    ss_e = np.sum((y - cm[:, :, None]) ** 2)
    df_part, df_op, df_int, df_e = p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)
    ms_part, ms_op, ms_int, ms_e = ss_part / df_part, ss_op / df_op, ss_int / df_int, ss_e / df_e
    if ms_e == 0:
        raise ZeroVariance("no repeatability variation (MS_E = 0): the gauge resolution is too coarse for a variance-components study")
    f_int = ms_int / ms_e
    p_int = float(stats.f.sf(f_int, df_int, df_e))
    pooled = bool(p_int > pool_p)
    rows = [{"source": "part", "df": df_part, "ss": float(ss_part), "ms": float(ms_part), "f": float(ms_part / ms_int) if ms_int > 0 else None,
             "p_value": float(stats.f.sf(ms_part / ms_int, df_part, df_int)) if ms_int > 0 else None},
            {"source": "operator", "df": df_op, "ss": float(ss_op), "ms": float(ms_op), "f": float(ms_op / ms_int) if ms_int > 0 else None,
             "p_value": float(stats.f.sf(ms_op / ms_int, df_op, df_int)) if ms_int > 0 else None},
            {"source": "part*operator", "df": df_int, "ss": float(ss_int), "ms": float(ms_int), "f": float(f_int), "p_value": p_int},
            {"source": "repeatability", "df": df_e, "ss": float(ss_e), "ms": float(ms_e), "f": None, "p_value": None}]
    clamped = []

    def cl(name, v):
        if v < 0:
            clamped.append(name)
        return max(0.0, float(v))
    if pooled:
        ms_ep = (ss_int + ss_e) / (p * o * r - p - o + 1)
        ev2, op2, int2 = ms_ep, cl("operator", (ms_op - ms_ep) / (p * r)), 0.0
        pv2 = cl("part", (ms_part - ms_ep) / (o * r))
    else:
        ev2, op2, int2 = ms_e, cl("operator", (ms_op - ms_int) / (p * r)), cl("interaction", (ms_int - ms_e) / r)
        pv2 = cl("part", (ms_part - ms_int) / (o * r))
    out = _finish(ev2, op2 + int2, pv2, {}, lsl, usl, multiplier, mean=process_mean if process_mean is not None else float(g), hist_sigma=historical_sigma)
    out.update(p=p, o=o, r=r, anova=rows, pooled=pooled, interaction=math.sqrt(int2), reproducibility_operator=math.sqrt(op2), clamped_components=clamped,
               interaction_p=p_int, method="anova")
    if out["pv_zero"]:
        out["note"] = "parts do not vary: judge the gauge against the tolerance, not against process variation"
    return out


# ------------------------------------------------------------------ 85 average and range method

K1 = {2: 0.8862, 3: 0.5908}
K2 = {2: 0.7071, 3: 0.5231}
K3 = {2: 0.7071, 3: 0.5231, 4: 0.4467, 5: 0.4030, 6: 0.3742, 7: 0.3534, 8: 0.3375, 9: 0.3249, 10: 0.3146}


def gauge_r_r_average_and_range_method(data, lsl=None, usl=None, multiplier: float = SPREAD_MULTIPLIER, process_mean: float | None = None) -> dict:
    """AIAG hand method on y[part, operator, trial]: R-bar of the cell ranges, X-diff of the operator averages, R_p of the part averages;
    EV = R-bar K1, AV = sqrt(max(0, (X-diff K2)^2 - EV^2 / (n r))), PV = R_p K3, TV and the percentages as in the ANOVA method. K1 / K2 / K3
    come from the study's r (2 or 3), k (2 or 3) and n (2..10); other sizes -> ValueError. A cell range above D4 R-bar marks the study
    provisional. R_p = 0 -> PV = 0 (tolerance basis only)."""
    y = np.asarray(data, dtype="float64")
    if y.ndim != 3 or not np.all(np.isfinite(y)):
        raise ValueError("data must be a complete parts x operators x trials array")
    n, k, r = y.shape
    if r not in K1 or k not in K2 or n not in K3:
        raise ValueError(f"constants exist for 2-3 trials, 2-3 operators and 2-10 parts (study has r = {r}, k = {k}, n = {n})")
    ranges = y.max(axis=2) - y.min(axis=2)
    rbar = float(ranges.mean())
    om = y.mean(axis=(0, 2))
    xdiff = float(om.max() - om.min())
    rp = float(y.mean(axis=(1, 2)).max() - y.mean(axis=(1, 2)).min())
    ev = rbar * K1[r]
    av_raw = (xdiff * K2[k]) ** 2 - ev ** 2 / (n * r)
    av2 = max(0.0, av_raw)
    pv = rp * K3[n]
    d4 = sg.d3_and_d4(r)[1]
    oc = [{"part_no": int(i + 1), "operator_index": int(j + 1), "range": float(ranges[i, j])} for i in range(n) for j in range(k) if ranges[i, j] > d4 * rbar and rbar > 0]
    out = _finish(ev ** 2, av2, pv ** 2, {}, lsl, usl, multiplier, mean=process_mean if process_mean is not None else float(y.mean()))
    tv = out["tv"]
    out.update(n=n, k=k, r=r, r_bar=rbar, xbar_diff=xdiff, r_p=rp, k1=K1[r], k2=K2[k], k3=K3[n], av_clamped=bool(av_raw < 0), range_out_of_control=oc,
               provisional=bool(oc), pct_ev=100 * ev / tv if tv > 0 else None, pct_av=100 * math.sqrt(av2) / tv if tv > 0 else None,
               pct_pv=100 * pv / tv if tv > 0 else None, method="xbar_r")
    return out


# ------------------------------------------------------------------ 87 bias

def bias(values, reference: float, tolerance: float | None = None, alpha: float = 0.05) -> dict:
    """bias = xbar - reference, t = bias / (s / sqrt(n)), df n - 1, CI bias +- t s / sqrt(n); %bias = 100 |bias| / tolerance. s = 0: t undefined with a
    note. n < 10 sets low_n; n < 2 -> InsufficientData."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    n = len(x)
    if n < 2:
        raise InsufficientData(n, 2)
    mean, s = float(x.mean()), float(x.std(ddof=1))
    b = mean - reference
    out = {"n": n, "reference": reference, "mean": mean, "bias": b, "s": s, "df": n - 1, "low_n": n < 10,
           "pct_bias_tolerance": None if not tolerance else 100 * abs(b) / tolerance}
    if s == 0:
        return {**out, "t": None, "p_value": None, "ci_lower": b, "ci_upper": b, "significant": b != 0,
                "note": "no bias detected" if b == 0 else "no repeatability variation observed (check resolution)"}
    se = s / math.sqrt(n)
    t = b / se
    h = stats.t.ppf(1 - alpha / 2, n - 1) * se
    p = float(2 * stats.t.sf(abs(t), n - 1))
    return {**out, "t": float(t), "p_value": p, "ci_lower": b - h, "ci_upper": b + h, "significant": bool(p < alpha), "note": None}


# ------------------------------------------------------------------ 88 linearity

def linearity(references, readings, process_variation: float, tolerance: float | None = None, alpha: float = 0.05) -> dict:
    """Individual biases b = y - x_ref regressed on x_ref (all g m points, error df = g m - 2). linearity = |slope| x process variation (or tolerance);
    %linearity = 100 |slope|; slope / intercept t-tests; confidence band of the fitted line over the range; acceptable when the band contains 0
    everywhere. Fewer than 3 distinct references -> InsufficientData; averages-only input (one reading per reference) is flagged."""
    x = np.asarray(references, dtype="float64")
    yv = np.asarray(readings, dtype="float64")
    if x.shape != yv.shape or x.ndim != 1 or not np.all(np.isfinite(x)) or not np.all(np.isfinite(yv)):
        raise ValueError("references and readings must be finite 1-D arrays of the same length")
    refs = np.unique(x)
    if len(refs) < 3:
        raise InsufficientData(len(refs), 3, "linearity needs at least 3 distinct reference values")
    if not process_variation > 0:
        raise ValueError("process_variation must be above 0")
    b = yv - x
    n = len(x)
    df = n - 2
    sxx = float(np.sum((x - x.mean()) ** 2))
    slope = float(np.sum((x - x.mean()) * (b - b.mean())) / sxx)
    icpt = float(b.mean() - slope * x.mean())
    res = b - (icpt + slope * x)
    sse, sst = float(np.sum(res ** 2)), float(np.sum((b - b.mean()) ** 2))
    se_e = math.sqrt(sse / df) if df > 0 else None
    r2 = 1 - sse / sst if sst > 0 else None
    sp = ip = None
    if se_e and se_e > 0:
        t_s = slope / (se_e / math.sqrt(sxx))
        t_i = icpt / (se_e * math.sqrt(1 / n + x.mean() ** 2 / sxx))
        sp, ip = float(2 * stats.t.sf(abs(t_s), df)), float(2 * stats.t.sf(abs(t_i), df))
    grid = np.linspace(x.min(), x.max(), 21)
    tc = stats.t.ppf(1 - alpha / 2, df) if df > 0 else float("nan")
    band = []
    for g in grid:
        fit = icpt + slope * g
        h = tc * (se_e or 0.0) * math.sqrt(1 / n + (g - x.mean()) ** 2 / sxx)
        band.append({"x": float(g), "lo": float(fit - h), "hi": float(fit + h)})
    by = []
    for rv in refs:
        m = b[x == rv]
        by.append({"reference": float(rv), "n": int(len(m)), "mean_bias": float(m.mean()), "pct_bias": float(100 * abs(m.mean()) / process_variation)})
    basis = "process_variation"
    lin = abs(slope) * process_variation
    return {"g": len(refs), "n_total": n, "slope": slope, "intercept": icpt, "r_squared": r2, "slope_p": sp, "intercept_p": ip, "linearity": lin,
            "pct_linearity": 100 * abs(slope), "basis": basis, "by_reference": by, "band": band,
            "acceptable": bool(all(p["lo"] <= 0 <= p["hi"] for p in band)) if df > 0 else False, "averages_only": bool(n == len(refs)),
            "note": "averages only: the tests have g - 2 degrees of freedom" if n == len(refs) else (
                "a straight line does not describe the bias well" if r2 is not None and r2 < 0.5 else None)}


# ------------------------------------------------------------------ 89 Type 1

def type_1_gauge_study(values, reference: float, tolerance: float, k_pct: float = 20.0, l_sigma: float = 6.0, resolution: float | None = None,
                       alpha: float = 0.05) -> dict:
    """Cg = (K/100 T) / (L s), Cgk = (K/200 T - |xbar - ref|) / ((L/2) s). pass = both >= 1.33 (and resolution <= 5 % of T when given). s = 0 ->
    indices None with a note; n < 25 low_n; tolerance <= 0 -> ValueError; n < 2 -> InsufficientData. bias significance by the t-test."""
    if not tolerance > 0:
        raise ValueError("tolerance must be above 0")
    b = bias(values, reference, tolerance, alpha)
    n, s, mean = b["n"], b["s"], b["mean"]
    out = {"n": n, "reference": reference, "tolerance": tolerance, "mean": mean, "s": s, "bias": b["bias"], "k_pct": k_pct, "l_sigma": l_sigma,
           "bias_t": b["t"], "bias_p": b["p_value"], "resolution_pct_tol": None if resolution is None else 100 * resolution / tolerance, "low_n": n < 25}
    if s == 0:
        return {**out, "cg": None, "cgk": None, "pass_": False, "note": "no variation observed: resolution too coarse for this study"}
    cg = (k_pct / 100 * tolerance) / (l_sigma * s)
    cgk = (k_pct / 200 * tolerance - abs(mean - reference)) / ((l_sigma / 2) * s)
    ok = cg >= 1.33 and cgk >= 1.33 and (out["resolution_pct_tol"] is None or out["resolution_pct_tol"] <= 5)
    return {**out, "cg": float(cg), "cgk": float(cgk), "pass_": bool(ok), "note": None}


# ------------------------------------------------------------------ 90 attribute agreement

def cohen_kappa(r1, r2) -> dict:
    """kappa = (p_o - p_e) / (1 - p_e), se = sqrt(p_o (1 - p_o) / (N (1 - p_e)^2)), 95 % CI kappa +- 1.96 se. p_e = 1 -> kappa None with a note
    ('study parts lack variety')."""
    a, b = np.asarray(r1), np.asarray(r2)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("ratings must be equal-length non-empty 1-D arrays")
    n = len(a)
    cats = np.union1d(a, b)
    po = float(np.mean(a == b))
    pe = float(sum(np.mean(a == c) * np.mean(b == c) for c in cats))
    if pe >= 1:
        return {"kappa": None, "p_o": po, "p_e": pe, "se": None, "ci": None, "n": n, "note": "study parts lack variety: kappa is undefined"}
    k = (po - pe) / (1 - pe)
    se = math.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
    return {"kappa": float(k), "p_o": po, "p_e": pe, "se": float(se), "ci": [float(k - 1.96 * se), float(k + 1.96 * se)], "n": n, "note": None}


def fleiss_kappa(table) -> dict:
    """Fleiss' kappa for subjects x categories counts (every row sums to the same number of raters m >= 2)."""
    t = np.asarray(table, dtype="float64")
    if t.ndim != 2 or len(t) < 2 or np.any(t < 0):
        raise ValueError("table must be subjects x categories counts")
    m = t.sum(axis=1)
    if len(set(m)) != 1 or m[0] < 2:
        raise ValueError("every subject needs the same number (>= 2) of ratings")
    N, m = len(t), m[0]
    pi = t.sum(axis=0) / (N * m)
    Pi = (np.sum(t ** 2, axis=1) - m) / (m * (m - 1))
    po, pe = float(Pi.mean()), float(np.sum(pi ** 2))
    if pe >= 1:
        return {"fleiss_kappa": None, "ci": None, "note": "study parts lack variety"}
    k = (po - pe) / (1 - pe)
    se = math.sqrt(2 / (N * m * (m - 1))) * math.sqrt(max(0.0, (pe - (2 * m - 3) * pe ** 2 + 2 * (m - 2) * np.sum(pi ** 3)) / (1 - pe) ** 2)) if m > 2 else math.sqrt(po * (1 - po) / (N * (1 - pe) ** 2))
    return {"fleiss_kappa": float(k), "ci": [float(k - 1.96 * se), float(k + 1.96 * se)], "note": None}


def attribute_agreement_kappa(ratings: dict, standard=None, good=1) -> dict:
    """ratings: {appraiser: array parts x trials}; standard: known true category per part. Convention: the category `good` (default 1) is
    acceptable product. Per appraiser: vs standard (kappa over all trials pooled, effectiveness = agreement, miss rate = bad called good,
    false-alarm rate = good called bad) and within appraiser (mean pairwise kappa and % agreement over the trials); between appraisers: Fleiss' kappa
    on each appraiser's first trial. Fewer than 30 parts is flagged. Verdict from the smallest kappa: > 0.75 good, < 0.40 poor."""
    if not ratings:
        raise InsufficientData(0, 2)
    arr = {k: np.asarray(v) for k, v in ratings.items()}
    shapes = {v.shape for v in arr.values()}
    if len(shapes) != 1 or next(iter(shapes))[0] < 2 or any(v.ndim != 2 for v in arr.values()):
        raise ValueError("every appraiser needs the same parts x trials matrix with at least 2 parts")
    parts, trials = next(iter(shapes))
    std = None if standard is None else np.asarray(standard)
    out = []
    for name, m in arr.items():
        row = {"id": str(name), "vs_standard": None, "within": None}
        if std is not None:
            if len(std) != parts:
                raise ValueError("standard needs one value per part")
            x, s = m.reshape(-1), np.repeat(std, trials)
            ck = cohen_kappa(x, s)
            bad, ok = s != good, s == good
            row["vs_standard"] = {"kappa": ck["kappa"], "ci": ck["ci"], "effectiveness": float(np.mean(x == s)),
                                  "miss_rate": float(np.mean(x[bad] == good)) if bad.any() else None,
                                  "false_alarm_rate": float(np.mean(x[ok] != good)) if ok.any() else None, "note": ck["note"]}
        if trials >= 2:
            ks = [cohen_kappa(m[:, i], m[:, j]) for i in range(trials) for j in range(i + 1, trials)]
            kv = [k["kappa"] for k in ks if k["kappa"] is not None]
            row["within"] = {"kappa": float(np.mean(kv)) if kv else None, "pct_agreement": float(100 * np.mean([k["p_o"] for k in ks]))}
        out.append(row)
    between = None
    if len(arr) >= 2:
        cats = np.unique(np.concatenate([v.reshape(-1) for v in arr.values()]))
        tbl = np.array([[sum(int(v[p, 0] == c) for v in arr.values()) for c in cats] for p in range(parts)])
        between = fleiss_kappa(tbl) if len(arr) > 2 else {**{"fleiss_kappa": None, "ci": None}, **{
            k_: v_ for k_, v_ in (lambda c: {"fleiss_kappa": c["kappa"], "ci": c["ci"], "note": c["note"]})(cohen_kappa(*[v[:, 0] for v in arr.values()])).items()}}
    ks_all = [r["vs_standard"]["kappa"] for r in out if r["vs_standard"] and r["vs_standard"]["kappa"] is not None] + \
             [r["within"]["kappa"] for r in out if r["within"] and r["within"]["kappa"] is not None] + \
             ([between["fleiss_kappa"]] if between and between.get("fleiss_kappa") is not None else [])
    verdict = None if not ks_all else "good" if min(ks_all) > 0.75 else "poor" if min(ks_all) < 0.40 else "marginal"
    return {"n_parts": parts, "appraisers": out, "between": between, "verdict": verdict, "few_parts": parts < 30}


# ------------------------------------------------------------------ 91 uncertainty

DIVISORS = {"standard": 1.0, "rectangular": math.sqrt(3), "triangular": math.sqrt(6)}


def measurement_uncertainty(sources, tolerance: float | None = None) -> dict:
    """GUM budget. Each source: {source, type 'A'|'B', value, distribution, sensitivity (1), n (type A), k (normal), df (type B, optional)}.
    Type A: u = s / sqrt(n) (df n - 1); Type B: u = a / divisor with rectangular sqrt(3), triangular sqrt(6), normal k, standard 1 (a missing
    divisor or unknown distribution -> ValueError). u_c = sqrt(sum (c u)^2) (uncorrelated), nu_eff by Welch-Satterthwaite when every source has a
    df (Type B without df counts as infinite), k = 2 unless nu_eff < 30 (then t(0.975, nu_eff)), U = k u_c; pct_of_tolerance = 100 U / tolerance."""
    if not sources:
        raise InsufficientData(0, 1)
    rows = []
    for s in sources:
        typ, val, c = s.get("type"), float(s["value"]), float(s.get("sensitivity", 1.0))
        dist = s.get("distribution", "standard")
        if typ == "A":
            n = s.get("n")
            if not n or n < 2:
                raise ValueError("a Type A source needs n >= 2 readings")
            u, div, dfi = val / math.sqrt(n), math.sqrt(n), float(n - 1)
        elif typ == "B":
            if dist == "normal":
                div = s.get("k")
            else:
                div = DIVISORS.get(dist)
            if not div or div <= 0:
                raise ValueError(f"source {s.get('source')!r}: a divisor is required (distribution {dist!r})")
            u, dfi = val / div, s.get("df") if s.get("df") else math.inf
        else:
            raise ValueError("type must be A or B")
        rows.append({"source": s.get("source", "?"), "type": typ, "value": val, "distribution": dist if typ == "B" else "normal (mean of n)", "divisor": float(div),
                     "sensitivity": c, "standard_uncertainty": u, "_cu": c * u, "_df": dfi})
    uc2 = sum(r["_cu"] ** 2 for r in rows)
    uc = math.sqrt(uc2)
    for r in rows:
        r["contribution_pct"] = 100 * r["_cu"] ** 2 / uc2 if uc2 > 0 else 0.0
    denom = sum(r["_cu"] ** 4 / r["_df"] for r in rows if math.isfinite(r["_df"]))
    nu = None if denom == 0 else uc ** 4 / denom
    k = 2.0 if nu is None or nu >= 30 else float(stats.t.ppf(0.975, nu))
    U = k * uc
    for r in rows:
        r.pop("_cu"), r.pop("_df")
    return {"sources": rows, "u_combined": uc, "nu_eff": nu, "k": k, "u_expanded": U, "pct_of_tolerance": None if not tolerance else 100 * U / tolerance}


# ------------------------------------------------------------------ 92 stability

def _nelson(values: np.ndarray, cl: float, sigma: float) -> list[list[str]]:
    n = len(values)
    out: list[list[str]] = [[] for _ in range(n)]
    side = np.sign(values - cl)
    for i in range(n):
        if abs(values[i] - cl) > 3 * sigma:
            out[i].append("N1_beyond_limits")
        if i >= 8 and side[i] != 0 and np.all(side[i - 8:i + 1] == side[i]):
            out[i].append("N2_nine_same_side")
        if i >= 5:
            w = np.diff(values[i - 5:i + 1])
            if np.all(w > 0) or np.all(w < 0):
                out[i].append("N3_six_trending")
    return out


def gauge_stability(values, reference: float | None = None, days_per_reading: float | None = None, baseline_n: int = 20) -> dict:
    """Individuals chart of the master readings: CL = mean, sigma = MR-bar / d2(2) (1.128379), limits CL +- 3 sigma, MR chart UCL = 3.2665 MR-bar;
    Nelson N1 (beyond limits), N2 (9 on one side) and N3 (6 trending). Fewer than `baseline_n` points -> trial limits. A significant Mann-Kendall
    trend (p < 0.05, needs >= 8 points) is reported as drift; with 20 or more baseline points a drifting baseline sets can_freeze False. Constant
    readings -> ZeroVariance. bias_estimate = CL - reference."""
    from app.spc import distribution_checks as dc
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if len(x) < 3:
        raise InsufficientData(len(x), 3)
    mr = np.abs(np.diff(x))
    mrbar = float(mr.mean())
    if mrbar == 0:
        raise ZeroVariance("the master readings do not vary: no limits can be set (check resolution)")
    cl = float(x.mean())
    sigma = mrbar / constants.d2(2)
    sig = _nelson(x, cl, sigma)
    mk = dc.mann_kendall_trend_test(x, days_per_reading, min_n=min(8, len(x))) if len(x) >= 8 else None
    drifting = bool(mk and mk["p_value"] < 0.05)
    any_sig = any(sig)
    return {"points": [{"index": i, "value": float(v), "mr": None if i == 0 else float(mr[i - 1]), "signals": sig[i]} for i, v in enumerate(x)],
            "limits": {"cl": cl, "ucl": cl + 3 * sigma, "lcl": cl - 3 * sigma, "sigma": sigma, "mr_bar": mrbar, "mr_ucl": 3.2665 * mrbar, "is_trial": len(x) < baseline_n},
            "reference": reference, "bias_estimate": None if reference is None else cl - reference,
            "drift": {"mann_kendall_p": None if mk is None else mk["p_value"], "sen_slope_per_day": None if mk is None else mk["sen_slope_per_day"],
                      "sen_slope_per_reading": None if mk is None else mk["sen_slope_per_reading"], "s": None if mk is None else mk["s"]},
            "status": "signal" if any_sig else "drifting" if drifting else "stable",
            "can_freeze": bool(len(x) >= baseline_n and not drifting)}
