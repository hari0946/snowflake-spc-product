"""Statistical inference: tests, correlation, regression, power, variance components, Pareto (float64, no I/O). Tests whose statistic is undefined
(zero spread) return p_value None with a note, never a made-up number."""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy import stats

import time

from app.errors import BadArgument, InsufficientData, PreconditionFailed

ALPHA = 0.05
ALTERNATIVES = ("two-sided", "greater", "less")


def _x(values, min_n: int = 1) -> np.ndarray:
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise BadArgument("values must be a finite 1-D sequence")
    if len(x) < min_n:
        raise InsufficientData(len(x), min_n)
    return x


def _alt(alternative: str) -> str:
    if alternative not in ALTERNATIVES:
        raise BadArgument(f"alternative must be one of {ALTERNATIVES} (got {alternative!r})")
    return alternative


def _p_from_t(t: float, df: float, alternative: str) -> float:
    if alternative == "two-sided":
        return float(2 * stats.t.sf(abs(t), df))
    return float(stats.t.sf(t, df) if alternative == "greater" else stats.t.cdf(t, df))


def _t_ci(est: float, se: float, df: float, alpha: float, alternative: str):
    if alternative == "two-sided":
        h = stats.t.ppf(1 - alpha / 2, df) * se
        return est - h, est + h
    h = stats.t.ppf(1 - alpha, df) * se
    return (est - h, None) if alternative == "greater" else (None, est + h)


def _alpha(a: float) -> float:
    if not 0 < a < 1:
        raise BadArgument("alpha must be in (0, 1)")
    return a


# ------------------------------------------------------------------ 64 one-sample t

def one_sample_t_test(values, mu0: float, alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    """t = (xbar - mu0) / (s / sqrt(n)), df n - 1, CI of the mean, effect size d = (xbar - mu0) / s. n = 1 -> InsufficientData. s = 0: no p; note says
    'no difference' when xbar = mu0, else 'all readings identical and different from target'."""
    if isinstance(mu0, bool) or not isinstance(mu0, (int, float)) or not math.isfinite(mu0):
        raise BadArgument("mu0 must be a finite number")
    x = _x(values, 2)
    _alt(alternative), _alpha(alpha)
    n, mean, s = len(x), float(x.mean()), float(x.std(ddof=1))
    base = {"n": n, "df": n - 1, "mean": mean, "s": s, "mu0": mu0}
    if s == 0:
        same = mean == mu0
        return {**base, "t": 0.0 if same else None, "p_value": 1.0 if same else None, "ci_lower": mean, "ci_upper": mean, "effect_size_d": None,
                "reject": False if same else None, "note": "no difference" if same else "all readings identical and different from target"}
    se = s / math.sqrt(n)
    t = (mean - mu0) / se
    lo, hi = _t_ci(mean, se, n - 1, alpha, alternative)
    p = _p_from_t(t, n - 1, alternative)
    return {**base, "t": float(t), "p_value": p, "ci_lower": lo, "ci_upper": hi, "effect_size_d": float((mean - mu0) / s), "reject": bool(p < alpha), "note": None}


# ------------------------------------------------------------------ 65 / 66 two-sample t

def _levene_p(a, b) -> float | None:
    try:
        return float(stats.levene(a, b, center="median").pvalue)
    except Exception:
        return None


def two_sample_t_test(a, b, equal_var: bool = False, alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    """The pooled test is only run on request (equal_var True); when the pooled result is flagged unreliable (unequal variances with unequal sizes) Welch's
    result is attached (`welch`, `welch_promoted` True) and is the one to read. The default is Welch."""
    res = _two_sample_core(a, b, equal_var, alternative, alpha)
    promoted = bool(equal_var and "POOLED_UNRELIABLE_UNEQUAL_VARIANCES_OR_SIZES" in res["warnings"])
    res["welch_promoted"] = promoted
    res["welch"] = None
    if promoted:
        w = _two_sample_core(a, b, False, alternative, alpha)
        res["welch"] = {k: w[k] for k in ("t", "df", "p_value", "ci_lower", "ci_upper", "reject")}
    return res


def _two_sample_core(a, b, equal_var: bool = False, alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    """Pooled (equal_var) or Welch two-sample t-test; diff = mean_a - mean_b. Welch df is not rounded. Either group n < 2 -> InsufficientData.
    Both spreads 0: no p (raw difference reported)."""
    x, y = _x(a, 2), _x(b, 2)
    _alt(alternative), _alpha(alpha)
    n1, n2 = len(x), len(y)
    m1, m2, v1, v2 = float(x.mean()), float(y.mean()), float(x.var(ddof=1)), float(y.var(ddof=1))
    diff = m1 - m2
    out = {"method": "pooled" if equal_var else "welch", "n1": n1, "n2": n2, "mean1": m1, "mean2": m2, "s1": math.sqrt(v1), "s2": math.sqrt(v2),
           "s_pooled": None, "diff": diff, "levene_p": _levene_p(x, y), "warnings": []}
    if equal_var:
        df = n1 + n2 - 2
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
        out["s_pooled"] = math.sqrt(sp2)
        se = math.sqrt(sp2 * (1 / n1 + 1 / n2))
        if max(n1, n2) / min(n1, n2) > 1.5 or (out["levene_p"] is not None and out["levene_p"] < alpha):
            out["warnings"].append("POOLED_UNRELIABLE_UNEQUAL_VARIANCES_OR_SIZES")
    else:
        a_, b_ = v1 / n1, v2 / n2
        se = math.sqrt(a_ + b_)
        df = (a_ + b_) ** 2 / (a_ ** 2 / (n1 - 1) + b_ ** 2 / (n2 - 1)) if se > 0 else float(n1 + n2 - 2)
        if v1 == 0 or v2 == 0:
            df = float(n2 - 1 if v1 == 0 else n1 - 1) if (v1 == 0) != (v2 == 0) else df
    if se == 0:
        same = diff == 0
        return {**out, "t": 0.0 if same else None, "df": float(df), "p_value": 1.0 if same else None, "ci_lower": diff, "ci_upper": diff,
                "reject": False if same else None, "warnings": out["warnings"] + ["ZERO_VARIANCE_BOTH_GROUPS"]}
    t = diff / se
    lo, hi = _t_ci(diff, se, df, alpha, alternative)
    p = _p_from_t(t, df, alternative)
    return {**out, "t": float(t), "df": float(df), "p_value": p, "ci_lower": lo, "ci_upper": hi, "reject": bool(p < alpha)}


def two_sample_t_test_pooled(a, b, alternative="two-sided", alpha=ALPHA) -> dict:
    return two_sample_t_test(a, b, True, alternative, alpha)


def welch_t_test(a, b, alternative="two-sided", alpha=ALPHA) -> dict:
    return two_sample_t_test(a, b, False, alternative, alpha)


# ------------------------------------------------------------------ 67 paired

def paired_t_test(before, after, alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    """d_i = a_i - b_i (condition A minus condition B), t = dbar / (s_d / sqrt(n)), df n - 1. Fewer than 2 pairs -> InsufficientData; s_d = 0:
    the common shift is reported without a p-value."""
    a = np.asarray([np.nan if v is None else v for v in before], dtype="float64")
    b = np.asarray([np.nan if v is None else v for v in after], dtype="float64")
    if a.ndim != 1 or len(a) != len(b):
        raise ValueError("paired samples need the same length")
    _alt(alternative), _alpha(alpha)
    keep = np.isfinite(a) & np.isfinite(b)                      # a pair with a missing member is dropped and counted
    n_dropped = int(len(a) - keep.sum())
    d = a[keep] - b[keep]
    n = len(d)
    if n < 2:
        raise InsufficientData(n, 2)
    dbar, sd = float(d.mean()), float(d.std(ddof=1))
    base = {"n_pairs": n, "n_pairs_dropped": n_dropped, "mean_diff": dbar, "s_diff": sd, "df": n - 1, "direction": "a_minus_b"}
    if sd == 0:
        return {**base, "t": None, "p_value": None, "ci_lower": dbar, "ci_upper": dbar, "reject": None, "note": f"every pair changed by the same amount ({dbar:g})"}
    se = sd / math.sqrt(n)
    t = dbar / se
    lo, hi = _t_ci(dbar, se, n - 1, alpha, alternative)
    p = _p_from_t(t, n - 1, alternative)
    return {**base, "t": float(t), "p_value": p, "ci_lower": lo, "ci_upper": hi, "reject": bool(p < alpha), "note": None}


# ------------------------------------------------------------------ 68-70 variance tests

def f_test_for_two_variances(a, b, alpha: float = ALPHA) -> dict:
    """F = s1^2 / s2^2, df (n1 - 1, n2 - 1); two-sided p = 2 min(cdf, sf); ratio CI [F / F(1 - a/2), F / F(a/2)]. A zero variance gives no p."""
    x, y = _x(a, 2), _x(b, 2)
    _alpha(alpha)
    v1, v2 = float(x.var(ddof=1)), float(y.var(ddof=1))
    d1, d2 = len(x) - 1, len(y) - 1
    out = {"n1": len(x), "n2": len(y), "var1": v1, "var2": v2, "df1": d1, "df2": d2, "levene_p": _levene_p(x, y)}
    if v1 == 0 or v2 == 0:
        return {**out, "f": None, "p_value": None, "ratio_ci_lower": None, "ratio_ci_upper": None, "reject": None, "note": "one group has no variation"}
    f = v1 / v2
    p = float(min(1.0, 2 * min(stats.f.cdf(f, d1, d2), stats.f.sf(f, d1, d2))))
    return {**out, "f": f, "p_value": p, "ratio_ci_lower": float(f / stats.f.ppf(1 - alpha / 2, d1, d2)), "ratio_ci_upper": float(f / stats.f.ppf(alpha / 2, d1, d2)),
            "reject": bool(p < alpha), "note": None}


def _groups(groups: dict, min_n: int):
    kept, dropped = {}, []
    for k, v in groups.items():
        x = _x(v)
        if len(x) >= min_n:
            kept[k] = x
        else:
            dropped.append(k)
    return kept, dropped


def levene_s_test(groups: dict, alpha: float = ALPHA, center: str = "median") -> dict:
    """Brown-Forsythe: one-way ANOVA F on Z_ij = |x_ij - median_i|, df (k - 1, N - k). Groups with fewer than 3 readings are excluded and listed;
    fewer than 2 groups left -> InsufficientData; all Z equal -> W undefined."""
    if center not in ("median", "mean"):
        raise ValueError("center must be 'median' (Brown-Forsythe, the default) or 'mean' (Levene's original form, on request)")
    kept, dropped = _groups(groups, 3)
    if len(kept) < 2:
        raise InsufficientData(len(kept), 2, "Levene's test needs at least two groups of three or more readings")
    mid = np.median if center == "median" else np.mean
    zs = [np.abs(v - mid(v)) for v in kept.values()]
    k, N = len(kept), sum(len(v) for v in kept.values())
    info = [{"key": str(key), "n": len(v), "median": float(np.median(v)), "s": float(v.std(ddof=1)), "mean_abs_dev": float(z.mean())}
            for (key, v), z in zip(kept.items(), zs)]
    out = {"k": k, "n_total": N, "center": center, "groups": info, "excluded": [str(d) for d in dropped], "df1": k - 1, "df2": N - k,
           "note": "groups with fewer than 7 readings make the test conservative" if min(len(v) for v in kept.values()) < 7 else None}
    allz = np.concatenate(zs)
    if np.ptp(allz) == 0:
        return {**out, "w": None, "p_value": None, "reject": None}
    w = float(stats.f_oneway(*zs).statistic)
    w = 0.0 if np.isnan(w) else w
    p = float(stats.f.sf(w, k - 1, N - k))
    return {**out, "w": w, "p_value": p, "reject": bool(p < alpha)}


def bartlett_s_test(groups: dict, alpha: float = ALPHA) -> dict:
    """chi2 = [(N - k) ln s_p^2 - sum (n_i - 1) ln s_i^2] / C, C = 1 + [sum 1/(n_i - 1) - 1/(N - k)] / (3 (k - 1)), df k - 1. Groups of one reading are
    excluded and listed; a group with zero variance makes the test invalid (reason ZERO_VARIANCE_GROUP)."""
    kept, dropped = _groups(groups, 2)
    if len(kept) < 2:
        raise InsufficientData(len(kept), 2)
    ns = np.array([len(v) for v in kept.values()], dtype=float)
    vs = np.array([v.var(ddof=1) for v in kept.values()])
    k, N = len(kept), float(ns.sum())
    info = [{"key": str(key), "n": int(n), "variance": float(v)} for key, n, v in zip(kept, ns, vs)]
    out = {"k": k, "n_total": int(N), "groups": info, "excluded": [str(d) for d in dropped], "df": k - 1}
    if np.any(vs == 0):
        return {**out, "pooled_variance": None, "chi2": None, "correction_c": None, "p_value": None, "reject": None, "valid": False,
                "reason": "ZERO_VARIANCE_GROUP"}
    sp2 = float(np.sum((ns - 1) * vs) / (N - k))
    c = 1 + (np.sum(1 / (ns - 1)) - 1 / (N - k)) / (3 * (k - 1))
    chi2 = float(((N - k) * math.log(sp2) - np.sum((ns - 1) * np.log(vs))) / c)
    chi2 = max(chi2, 0.0)
    p = float(stats.chi2.sf(chi2, k - 1))
    return {**out, "pooled_variance": sp2, "correction_c": float(c), "chi2": chi2, "p_value": p, "reject": bool(p < alpha), "valid": True, "reason": None}


# ------------------------------------------------------------------ 71 / 72 ANOVA, Tukey

def one_way_anova(groups: dict, alpha: float = ALPHA) -> dict:
    """SSB = sum n_i (xbar_i - xbarbar)^2, SSW = sum (x - xbar_i)^2, F = MSB / MSW with (k - 1, N - k) df, eta^2 = SSB / (SSB + SSW). Welch's ANOVA is
    reported alongside (and `welch_promoted` set) when Levene rejects equal variances. At least 2 groups and N > k are required; MSW = 0 -> F
    undefined."""
    if len(groups) < 2:
        raise InsufficientData(len(groups), 2)
    xs = {k: _x(v, 1) for k, v in groups.items()}
    k, N = len(xs), sum(len(v) for v in xs.values())
    if N <= k:
        raise InsufficientData(N, k + 1)
    grand = float(np.concatenate(list(xs.values())).mean())
    ssb = float(sum(len(v) * (v.mean() - grand) ** 2 for v in xs.values()))
    ssw = float(sum(np.sum((v - v.mean()) ** 2) for v in xs.values()))
    dfb, dfw = k - 1, N - k
    msb, msw = ssb / dfb, ssw / dfw
    info = [{"key": str(key), "n": len(v), "mean": float(v.mean()), "s": float(v.std(ddof=1)) if len(v) > 1 else None} for key, v in xs.items()]
    out = {"k": k, "n_total": N, "groups": info, "ssb": ssb, "ssw": ssw, "df_between": dfb, "df_within": dfw, "msb": msb, "msw": msw,
           "warnings": ["GROUP_WITH_ONE_READING"] if any(len(v) == 1 for v in xs.values()) else []}
    lev = None
    try:
        lev = levene_s_test(groups, alpha)["p_value"]
    except InsufficientData:
        pass
    out["levene_p"] = lev
    if msw == 0:
        return {**out, "f": None, "p_value": None, "eta_squared": None, "welch": None, "reject": None, "welch_promoted": False}
    f = msb / msw
    p = float(stats.f.sf(f, dfb, dfw))
    welch = None
    if all(len(v) >= 2 and v.var(ddof=1) > 0 for v in xs.values()):
        n_ = np.array([len(v) for v in xs.values()], float)
        m_ = np.array([v.mean() for v in xs.values()])
        s2 = np.array([v.var(ddof=1) for v in xs.values()])
        w = n_ / s2
        W = w.sum()
        mt = np.sum(w * m_) / W
        lam = np.sum((1 - w / W) ** 2 / (n_ - 1))
        num = np.sum(w * (m_ - mt) ** 2) / (k - 1)
        den = 1 + 2 * (k - 2) / (k ** 2 - 1) * lam
        wf = float(num / den)
        d2 = float((k ** 2 - 1) / (3 * lam))
        welch = {"f": wf, "df1": k - 1, "df2": d2, "p_value": float(stats.f.sf(wf, k - 1, d2))}
    promoted = bool(lev is not None and lev < alpha and welch is not None)
    reject = bool((welch["p_value"] if promoted else p) < alpha)
    return {**out, "f": f, "p_value": p, "eta_squared": ssb / (ssb + ssw), "welch": welch, "reject": reject, "welch_promoted": promoted}


def _letters(names: list[str], means: list[float], sig: set[frozenset]) -> dict[str, str]:
    """Compact letter display: every maximal set of groups with no significant pair among them gets a letter (Bron-Kerbosch on the graph of
    non-significant pairs), letters assigned in order of the highest mean."""
    idx = range(len(names))
    adj = {i: {j for j in idx if j != i and frozenset((names[i], names[j])) not in sig} for i in idx}
    cliques: list[set[int]] = []

    def bk(r, p, x):
        if not p and not x:
            cliques.append(set(r))
            return
        for v in list(p):
            bk(r | {v}, p & adj[v], x & adj[v])
            p = p - {v}
            x = x | {v}
    bk(set(), set(idx), set())
    cliques.sort(key=lambda c: (-max(means[i] for i in c), sorted(c)))
    out = {nm: "" for nm in names}
    for li, c in enumerate(cliques):
        for i in sorted(c):
            out[names[i]] += chr(ord("a") + li)
    return out


TUKEY_MAX_GROUPS = 50


def tukey_comparison(groups: dict, alpha: float = ALPHA) -> dict:
    """Tukey-Kramer: q_ij = |diff| / sqrt((MSE/2)(1/n_i + 1/n_j)); significant when q > q(1 - a; k, nu), adjusted p = studentized_range.sf(q).
    Simultaneous CI diff +- q_crit sqrt((MSE/2)(1/n_i + 1/n_j)). Fewer than 3 groups -> ValueError; MSE = 0 -> undefined. `letters` = compact
    letter display."""
    if len(groups) < 3:
        raise BadArgument("Tukey comparison needs at least 3 groups (use a t-test for 2)")
    if len(groups) > TUKEY_MAX_GROUPS:
        raise BadArgument(f"Tukey comparison is capped at {TUKEY_MAX_GROUPS} groups ({len(groups)} given): {len(groups) * (len(groups) - 1) // 2} comparisons")
    xs = {str(k): _x(v, 1) for k, v in groups.items()}
    k, N = len(xs), sum(len(v) for v in xs.values())
    if N <= k:
        raise InsufficientData(N, k + 1)
    nu = N - k
    mse = float(sum(np.sum((v - v.mean()) ** 2) for v in xs.values()) / nu)
    multi = [v for v in xs.values() if len(v) >= 2 and np.ptp(v) > 0]
    gh = False
    if len(multi) >= 2:
        try:
            gh = bool(stats.levene(*multi, center="median").pvalue < alpha)
        except Exception:
            gh = False
    extra = {"games_howell_suggested": gh, "max_groups": TUKEY_MAX_GROUPS,
             "note": "the group variances differ: Games-Howell is the suitable comparison" if gh else None}
    if mse == 0:
        return {"k": k, "df_error": nu, "mse": 0.0, "q_critical": None, "pairs": [], "groupings": [], "n_comparisons": k * (k - 1) // 2, "valid": False, **extra}
    qc = float(stats.studentized_range.ppf(1 - alpha, k, nu))
    names = list(xs)
    pairs, sig = [], set()
    for a, b in itertools.combinations(names, 2):
        d = float(xs[a].mean() - xs[b].mean())
        se = math.sqrt(mse / 2 * (1 / len(xs[a]) + 1 / len(xs[b])))
        q = abs(d) / se
        s = q > qc
        if s:
            sig.add(frozenset((a, b)))
        pairs.append({"a": a, "b": b, "diff": d, "q": float(q), "p_adjusted": float(stats.studentized_range.sf(q, k, nu)), "ci_lower": d - qc * se,
                      "ci_upper": d + qc * se, "significant": bool(s)})
    letters = _letters(names, [float(xs[n].mean()) for n in names], sig)
    return {"k": k, "df_error": nu, "mse": mse, "q_critical": qc, "pairs": pairs, "groupings": [{"key": n, "letters": letters[n]} for n in names],
            "n_comparisons": len(pairs), "valid": True, **extra}


# ------------------------------------------------------------------ 73 / 74 rank tests

KW_MAX_SECONDS = 30.0


def kruskal_wallis(groups: dict, alpha: float = ALPHA, n_perm: int = 10000, seed: int = 12345, method: str = "auto", dunn: str | None = None,
                   max_seconds: float = KW_MAX_SECONDS) -> dict:
    """H = 12/(N(N+1)) sum R_i^2/n_i - 3(N+1), tie-corrected H_c, chi-square p when every group has >= 5 readings, otherwise a permutation p
    (10 000 permutations, fixed seed). method 'permutation' / 'chi2' forces one of them. dunn = 'bonferroni' or 'holm' adds Dunn's pairwise
    follow-up with adjusted p-values (returned only on request). All readings tied -> undefined. The permutation loop stops after `max_seconds`
    (time_capped True, permutations_run says how many were used); the service runs it in the process pool."""
    if method not in ("auto", "permutation", "chi2") or dunn not in (None, "bonferroni", "holm"):
        raise BadArgument("method is auto, permutation or chi2; dunn is bonferroni or holm")
    xs = {str(k): _x(v, 1) for k, v in groups.items()}
    if len(xs) < 2:
        raise InsufficientData(len(xs), 2)
    allv = np.concatenate(list(xs.values()))
    N, k = len(allv), len(xs)
    ranks = stats.rankdata(allv)
    _, tc = np.unique(allv, return_counts=True)
    corr = 1 - float(np.sum(tc ** 3 - tc)) / (N ** 3 - N)
    sizes = [len(v) for v in xs.values()]
    idx = np.cumsum([0] + sizes)
    rs = [ranks[idx[i]:idx[i + 1]] for i in range(k)]
    info = [{"key": key, "n": len(v), "median": float(np.median(v)), "mean_rank": float(r.mean())} for (key, v), r in zip(xs.items(), rs)]
    out = {"k": k, "n_total": N, "groups": info, "tie_correction": corr, "df": k - 1}
    if corr <= 0:
        return {**out, "h": None, "h_tie_corrected": None, "p_value": None, "p_method": None, "reject": None}
    h = 12.0 / (N * (N + 1)) * sum(float(np.sum(r)) ** 2 / len(r) for r in rs) - 3 * (N + 1)
    hc = h / corr
    if method == "chi2" or (method == "auto" and min(sizes) >= 5):
        p, method = float(stats.chi2.sf(hc, k - 1)), "chi2"
    else:
        rng = np.random.default_rng(seed)
        ge, done, t0, capped = 0, 0, time.monotonic(), False
        for _ in range(n_perm):
            if time.monotonic() - t0 > max_seconds:
                capped = True
                break
            done += 1
            pr = rng.permutation(ranks)
            hp = 12.0 / (N * (N + 1)) * sum(float(np.sum(pr[idx[i]:idx[i + 1]])) ** 2 / sizes[i] for i in range(k)) - 3 * (N + 1)
            ge += hp / corr >= hc - 1e-12
        p, method = (ge + 1) / (done + 1), "permutation"
    res = {**out, "h": float(h), "h_tie_corrected": float(hc), "p_value": p, "p_method": method, "reject": bool(p < alpha), "seed": seed if method == "permutation" else None,
           "permutations_run": done if method == "permutation" else None, "time_capped": bool(method == "permutation" and capped)}
    if dunn:
        keys = list(xs)
        tie = float(np.sum(tc ** 3 - tc)) / (12.0 * (N - 1))
        pairs = []
        for i in range(k):
            for j in range(i + 1, k):
                se = math.sqrt((N * (N + 1) / 12.0 - tie) * (1.0 / sizes[i] + 1.0 / sizes[j]))
                z = float((rs[i].mean() - rs[j].mean()) / se)
                pairs.append({"a": keys[i], "b": keys[j], "z": z, "p": float(2 * stats.norm.sf(abs(z)))})
        m = len(pairs)
        if dunn == "bonferroni":
            for q in pairs:
                q["p_adjusted"] = min(1.0, q["p"] * m)
        else:
            order = sorted(range(m), key=lambda t: pairs[t]["p"])
            run = 0.0
            for rank, t in enumerate(order):
                run = max(run, (m - rank) * pairs[t]["p"])
                pairs[t]["p_adjusted"] = min(1.0, run)
        res["dunn"] = {"adjustment": dunn, "pairs": pairs}
    return res


def mann_whitney(a, b, alternative: str = "two-sided", alpha: float = ALPHA, method: str = "auto", n_perm: int = 10000, seed: int = 12345) -> dict:
    """U1 = R1 - n1(n1+1)/2, U2 = n1 n2 - U1; probability of superiority U1/(n1 n2). method 'auto': exact (scipy) for N <= 50 without ties,
    otherwise normal with continuity correction and tie-corrected variance ('normal_cc'); 'permutation' (seeded) on request. A group
    with fewer than 4 readings -> InsufficientData; all readings tied -> undefined."""
    x, y = _x(a, 1), _x(b, 1)
    _alt(alternative), _alpha(alpha)
    if min(len(x), len(y)) < 4:
        raise InsufficientData(min(len(x), len(y)), 4)
    n1, n2 = len(x), len(y)
    allv = np.concatenate([x, y])
    N = n1 + n2
    ranks = stats.rankdata(allv)
    r1 = float(ranks[:n1].sum())
    u1 = r1 - n1 * (n1 + 1) / 2
    u2 = n1 * n2 - u1
    ties = len(np.unique(allv)) < N
    out = {"n1": n1, "n2": n2, "rank_sum_1": r1, "u1": float(u1), "u2": float(u2), "prob_superiority": float(u1 / (n1 * n2)),
           "median_1": float(np.median(x)), "median_2": float(np.median(y))}
    if np.ptp(allv) == 0:
        return {**out, "z": None, "p_value": None, "p_method": None, "reject": None, "interpretation": "all readings are tied: the test is undefined"}
    if method == "auto":
        method = "exact" if (N <= 50 and not ties) else "normal_cc"
    if method == "exact":
        p = float(stats.mannwhitneyu(x, y, alternative=alternative, method="exact").pvalue)
    elif method == "permutation":
        res = stats.mannwhitneyu(x, y, alternative=alternative, method=stats.PermutationMethod(n_resamples=n_perm, rng=np.random.default_rng(seed)))
        p = float(res.pvalue)
    elif method == "normal_cc":
        p = float(stats.mannwhitneyu(x, y, alternative=alternative, method="asymptotic", use_continuity=True).pvalue)
    else:
        raise ValueError("method must be auto, exact, permutation or normal_cc")
    _, tc = np.unique(allv, return_counts=True)
    var = n1 * n2 / 12 * ((N + 1) - float(np.sum(tc ** 3 - tc)) / (N * (N - 1)))
    z = (abs(u1 - n1 * n2 / 2) - 0.5) / math.sqrt(var) if var > 0 else None
    shape = "similar" if min(x.std(ddof=1), y.std(ddof=1)) > 0 and max(x.std(ddof=1), y.std(ddof=1)) / min(x.std(ddof=1), y.std(ddof=1)) < 1.5 else "different"
    reject = bool(p < alpha)
    interp = ("one group tends to give larger readings than the other (stochastic ordering, probability of superiority "
              f"{u1 / (n1 * n2):.3f})" if reject else "no stochastic ordering shown between the groups")
    if shape == "different":
        interp += "; the spreads differ, so this is a statement about stochastic ordering, not about the medians"
    return {**out, "z": z, "p_value": p, "p_method": method, "reject": reject, "interpretation": interp, "spreads": shape}


# ------------------------------------------------------------------ 75 proportions, 76 chi-square independence

def tests_for_proportions(mode: str, d1: int, n1: int, d2: int | None = None, n2: int | None = None, p0: float | None = None,
                          alternative: str = "two-sided", alpha: float = ALPHA) -> dict:
    """One proportion: z = (p - p0) / sqrt(p0 (1 - p0) / n), exact binomial when n p0 < 10 or n (1 - p0) < 10. Two proportions: pooled z, Fisher's exact
    test when any expected cell is below 5; the difference CI uses the unpooled standard error. d > n, p0 outside (0, 1) -> ValueError."""
    _alt(alternative), _alpha(alpha)
    for v in (d1, n1, d2, n2):
        if v is not None and (isinstance(v, bool) or v != int(v)):
            raise BadArgument("counts must be whole numbers")
    if n1 == 0:
        raise InsufficientData(0, 1)
    if d1 < 0 or n1 < 1 or d1 > n1:
        raise BadArgument("require 0 <= d <= n and n >= 1")
    z975 = stats.norm.ppf(1 - alpha / 2)
    if mode == "one":
        if p0 is None or not 0 < p0 < 1:
            raise ValueError("p0 must be strictly between 0 and 1")
        p1 = d1 / n1
        se0 = math.sqrt(p0 * (1 - p0) / n1)
        z = (p1 - p0) / se0
        exact = n1 * p0 < 10 or n1 * (1 - p0) < 10
        if exact:
            p = float(stats.binomtest(d1, n1, p0, alternative=alternative).pvalue)
        else:
            p = float(2 * stats.norm.sf(abs(z)) if alternative == "two-sided" else stats.norm.sf(z) if alternative == "greater" else stats.norm.cdf(z))
        se = math.sqrt(p1 * (1 - p1) / n1)
        return {"mode": mode, "d1": d1, "n1": n1, "p1": p1, "d2": None, "n2": None, "p2": None, "p_pooled": None, "z": float(z), "p_value": p,
                "method": "exact_binomial" if exact else "z", "diff": p1 - p0, "diff_ci_lower": p1 - p0 - z975 * se, "diff_ci_upper": p1 - p0 + z975 * se,
                "reject": bool(p < alpha), "note": None}
    if mode != "two":
        raise ValueError("mode must be one or two")
    if n2 == 0:
        raise InsufficientData(0, 1)
    if d2 is None or n2 is None or d2 < 0 or n2 < 1 or d2 > n2:
        raise BadArgument("require 0 <= d2 <= n2 and n2 >= 1")
    p1, p2 = d1 / n1, d2 / n2
    pp = (d1 + d2) / (n1 + n2)
    base = {"mode": mode, "d1": d1, "n1": n1, "p1": p1, "d2": d2, "n2": n2, "p2": p2, "p_pooled": pp, "diff": p1 - p2}
    se_u = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    ci = {"diff_ci_lower": p1 - p2 - z975 * se_u, "diff_ci_upper": p1 - p2 + z975 * se_u}
    if pp in (0.0, 1.0):
        return {**base, "z": None, "p_value": None, "method": "z", **ci, "reject": None, "note": "no defects in either group" if pp == 0 else "all units defective in both groups"}
    exp = [n1 * pp, n1 * (1 - pp), n2 * pp, n2 * (1 - pp)]
    if min(exp) < 5:
        p = float(stats.fisher_exact([[d1, n1 - d1], [d2, n2 - d2]], alternative=alternative).pvalue)
        z = (p1 - p2) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
        return {**base, "z": float(z), "p_value": p, "method": "fisher", **ci, "reject": bool(p < alpha), "note": None}
    z = (p1 - p2) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    p = float(2 * stats.norm.sf(abs(z)) if alternative == "two-sided" else stats.norm.sf(z) if alternative == "greater" else stats.norm.cdf(z))
    return {**base, "z": float(z), "p_value": p, "method": "z", **ci, "reject": bool(p < alpha), "note": None}


CHI_MAX_DIM = 20


def chi_square_test_of_independence(table, yates: bool = False, alpha: float = ALPHA) -> dict:
    """E_ij = R_i C_j / N, chi2 = sum (O - E)^2 / E (no Yates correction unless asked), df (r-1)(c-1), Cramer's V = sqrt(chi2 / (N min(r-1, c-1))),
    standardised residuals. Rows / columns with a zero total are dropped and reported. valid False (Fisher suggested for 2x2) unless every
    E >= 1 and 80 % of E >= 5; a 2x2 table with E < 5 is tested with Fisher's exact test."""
    o = np.asarray(table, dtype="float64")
    if o.ndim != 2 or not np.all(np.isfinite(o)) or np.any(o < 0) or np.any(o != np.floor(o)):
        raise BadArgument("table must be a 2-D array of non-negative integer counts (units, not percentages)")
    if o.shape[0] > CHI_MAX_DIM or o.shape[1] > CHI_MAX_DIM:
        raise BadArgument(f"the table is capped at {CHI_MAX_DIM} x {CHI_MAX_DIM} ({o.shape[0]} x {o.shape[1]} given)")
    rows = [i for i in range(o.shape[0]) if o[i].sum() > 0]
    cols = [j for j in range(o.shape[1]) if o[:, j].sum() > 0]
    dropped = {"rows": [i for i in range(o.shape[0]) if i not in rows], "cols": [j for j in range(o.shape[1]) if j not in cols]}
    o = o[np.ix_(rows, cols)]
    r, c = o.shape
    if r < 2 or c < 2:
        raise InsufficientData(min(r, c), 2, "need at least 2 rows and 2 columns with data")
    N = o.sum()
    e = np.outer(o.sum(1), o.sum(0)) / N
    d = np.abs(o - e) - (0.5 if yates else 0.0)
    chi2 = float(np.sum(np.maximum(d, 0) ** 2 / e))
    df = (r - 1) * (c - 1)
    p = float(stats.chi2.sf(chi2, df))
    valid = bool(np.all(e >= 1) and np.mean(e >= 5) >= 0.8)
    method = "chi2_yates" if yates else "chi2"
    if r == 2 and c == 2 and e.min() < 5:
        p, method = float(stats.fisher_exact(o.astype(int)).pvalue), "fisher"
    cells = [{"row": rows[i], "col": cols[j], "observed": float(o[i, j]), "expected": float(e[i, j]), "std_residual": float((o[i, j] - e[i, j]) / math.sqrt(e[i, j]))}
             for i in range(r) for j in range(c)]
    return {"r": r, "c": c, "n": float(N), "chi2": chi2, "df": df, "p_value": p, "cramers_v": float(math.sqrt(chi2 / (N * min(r - 1, c - 1)))), "method": method,
            "cells": cells, "valid": valid, "min_expected": float(e.min()), "reject": bool(p < alpha), "dropped": dropped,
            "note": None if valid else "expected counts too small: merge categories or use Fisher's exact test" + ("; Fisher's exact test used" if method == "fisher" else ""),
            "independence_note": "each unit must be counted in one cell only: the same unit in several cells breaks the independence the test assumes"}


# ------------------------------------------------------------------ 77 / 78 correlation

def pearson_correlation(x, y, alpha: float = ALPHA) -> dict:
    """r, t = r sqrt((n-2)/(1-r^2)) with n - 2 df, two-sided p and the Fisher-z interval. n < 3 -> InsufficientData; a constant variable -> valid False
    (r undefined, reason ZERO_VARIANCE). |r| = 1 gives a degenerate interval and p = 0. Beside r: Spearman's rho and `high_leverage` (a point whose
    hat value exceeds 4 / n), because one outlying pair can create or hide a correlation."""
    a, b = _x(x), _x(y)
    if len(a) != len(b):
        raise BadArgument("x and y need the same length")
    n = len(a)
    if n < 3:
        raise InsufficientData(n, 3)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return {"n_pairs": n, "r": None, "r_squared": None, "t": None, "df": n - 2, "p_value": None, "ci_lower": None, "ci_upper": None, "valid": False,
                "reason_code": "ZERO_VARIANCE", "spearman_rho": None, "high_leverage": False}
    r = float(np.corrcoef(a, b)[0, 1])
    r = max(-1.0, min(1.0, r))
    df = n - 2
    rho = float(np.corrcoef(stats.rankdata(a), stats.rankdata(b))[0, 1])
    lev = 1 / n + (a - a.mean()) ** 2 / float(np.sum((a - a.mean()) ** 2))
    extra = {"valid": True, "reason_code": None, "spearman_rho": rho, "high_leverage": bool(lev.max() > 4.0 / n)}
    if abs(r) >= 1 - 1e-15:
        return {"n_pairs": n, "r": r, "r_squared": 1.0, "t": None, "df": df, "p_value": 0.0, "ci_lower": r, "ci_upper": r, **extra}
    t = r * math.sqrt(df / (1 - r * r))
    z = math.atanh(r)
    h = stats.norm.ppf(1 - alpha / 2) / math.sqrt(n - 3) if n > 3 else None
    return {"n_pairs": n, "r": r, "r_squared": r * r, "t": t, "df": df, "p_value": float(2 * stats.t.sf(abs(t), df)),
            "ci_lower": None if h is None else math.tanh(z - h), "ci_upper": None if h is None else math.tanh(z + h), **extra}


def spearman_correlation(x, y) -> dict:
    """rho = Pearson correlation of the average ranks (never the 1 - 6 sum d^2 shortcut), t-test p for n >= 10, exact permutation p for n < 10.
    n < 4 -> InsufficientData; a constant variable -> ValueError."""
    a, b = _x(x), _x(y)
    if len(a) != len(b):
        raise BadArgument("x and y need the same length")
    n = len(a)
    if n < 4:
        raise InsufficientData(n, 4)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return {"n_pairs": n, "rho": None, "t": None, "df": n - 2, "p_value": None, "p_method": None, "ties_x": 0, "ties_y": 0, "valid": False,
                "reason_code": "ZERO_VARIANCE"}
    ra, rb = stats.rankdata(a), stats.rankdata(b)
    rho = float(np.corrcoef(ra, rb)[0, 1])
    ties_x, ties_y = n - len(np.unique(a)), n - len(np.unique(b))
    df = n - 2
    t = None if abs(rho) >= 1 - 1e-15 else rho * math.sqrt(df / (1 - rho ** 2))
    if n < 10:
        perms = np.array(list(itertools.permutations(range(n))))
        rbp = rb[perms]
        rav = ra - ra.mean()
        cors = (rbp - rb.mean()) @ rav / (np.sqrt(np.sum((rbp - rb.mean()) ** 2, axis=1)) * np.sqrt(np.sum(rav ** 2)))
        p, method = float(np.mean(np.abs(cors) >= abs(rho) - 1e-12)), "exact"
    else:
        if t is None:                                     # rho = +-1: 1 - rho^2 = 0 in the t form, so the exact permutation value 2 / n! is used
            p, method = (2.0 * math.exp(-float(np.sum(np.log(np.arange(2, n + 1))))) if ties_x == 0 and ties_y == 0 else 0.0), "exact"
        else:
            p, method = float(2 * stats.t.sf(abs(t), df)), "t"
    return {"n_pairs": n, "rho": rho, "t": t, "df": df, "p_value": p, "p_method": method, "ties_x": int(ties_x), "ties_y": int(ties_y), "valid": True,
            "reason_code": None}


# ------------------------------------------------------------------ 79 / 80 regression

ATTENUATION_NOTE = ("ordinary least squares assumes x is exact: when both variables carry measurement error (a gauge comparison) the slope is biased "
                    "toward zero (attenuation); use a method for errors in both variables")


def simple_regression(x, y, predict_at=None, alpha: float = ALPHA) -> dict:
    """OLS of y on x: slope b = Sxy/Sxx, intercept, R^2, s_e = sqrt(SSE/(n-2)), se(b), t, p, slope CI, prediction intervals at x0, and diagnostics
    (Durbin-Watson, Shapiro p of the residuals, maximum leverage, x range). Constant x -> InsufficientData-style 422; n < 3 -> 422."""
    from app.spc import distribution_checks as dc
    a, b = _x(x), _x(y)
    if len(a) != len(b):
        raise BadArgument("x and y need the same length")
    n = len(a)
    if n < 2:
        raise InsufficientData(n, 2)
    sxx = float(np.sum((a - a.mean()) ** 2))
    if sxx == 0:
        raise InsufficientData(n, n, "all x values are equal: the slope is undefined")
    sxy = float(np.sum((a - a.mean()) * (b - b.mean())))
    slope = sxy / sxx
    icpt = float(b.mean() - slope * a.mean())
    fit = icpt + slope * a
    res = b - fit
    sse, sst = float(np.sum(res ** 2)), float(np.sum((b - b.mean()) ** 2))
    df = n - 2
    if df == 0:                                         # two points fit exactly: no residual degrees of freedom, s_e and every interval are undefined
        preds = [{"x0": float(x0), "y_hat": float(icpt + slope * x0), "pi_lower": None, "pi_upper": None,
                  "extrapolated": bool(x0 < a.min() or x0 > a.max())} for x0 in (predict_at or [])]
        return {"n": n, "slope": slope, "intercept": icpt, "r_squared": 1.0 if sst > 0 else None, "s_e": None, "slope_se": None, "slope_t": None, "slope_p": None,
                "slope_ci": [None, None], "predictions": preds, "high_leverage": False, "sse": sse, "sst": sst, "note": "n = 2: the line passes through both points, s_e is undefined",
                "attenuation_note": ATTENUATION_NOTE,
                "diagnostics": {"durbin_watson": None, "residual_normality_p": None, "max_leverage": 1.0, "x_range": [float(a.min()), float(a.max())],
                                "leverage_threshold": 4.0 / n, "high_leverage_points": []}}
    se_e = math.sqrt(sse / df)
    se_b = se_e / math.sqrt(sxx)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    t = slope / se_b if se_b > 0 else None
    preds = []
    for x0 in (predict_at or []):
        yh = icpt + slope * x0
        h = tcrit * se_e * math.sqrt(1 + 1 / n + (x0 - a.mean()) ** 2 / sxx)
        preds.append({"x0": float(x0), "y_hat": float(yh), "pi_lower": float(yh - h), "pi_upper": float(yh + h), "extrapolated": bool(x0 < a.min() or x0 > a.max())})
    lev = 1 / n + (a - a.mean()) ** 2 / sxx
    diag = {"durbin_watson": dc.durbin_watson(res)["d"] if np.any(res != 0) else None,
            "residual_normality_p": float(stats.shapiro(res).pvalue) if n >= 3 and np.ptp(res) > 0 else None,
            "max_leverage": float(lev.max()), "x_range": [float(a.min()), float(a.max())],
            "leverage_threshold": 4.0 / n, "high_leverage_points": [int(i) for i in np.flatnonzero(lev > 4.0 / n)]}      # hat value above 2 (p + 1) / n
    return {"n": n, "slope": slope, "intercept": icpt, "r_squared": 1 - sse / sst if sst > 0 else None, "s_e": se_e, "slope_se": se_b, "slope_t": t,
            "slope_p": None if t is None else float(2 * stats.t.sf(abs(t), df)), "slope_ci": [slope - tcrit * se_b, slope + tcrit * se_b],
            "predictions": preds, "diagnostics": diag, "high_leverage": bool(lev.max() > max(0.5, 3 * 2 / n)), "sse": sse, "sst": sst, "note": None,
            "attenuation_note": ATTENUATION_NOTE}


def multiple_regression(X, y, names=None, vif_threshold: float = 5.0) -> dict:
    """OLS y = X b via numpy.linalg.lstsq (never inv(X'X) for the fit). X is n x p (no intercept column: it is added). Rank-deficient design ->
    PreconditionFailed COLLINEAR naming the columns; n <= p + 1 -> InsufficientData. Returns coefficients with se, t, p, VIF, R^2, adjusted R^2, F and
    the condition number of X."""
    xm = np.asarray(X, dtype="float64")
    yv = _x(y)
    if xm.ndim != 2 or len(xm) != len(yv) or not np.all(np.isfinite(xm)):
        raise BadArgument("X must be a finite n x p array matching y")
    n, p = xm.shape
    if n <= p + 1:
        raise InsufficientData(n, p + 2)
    names = list(names) if names is not None else [f"x{j + 1}" for j in range(p)]
    D = np.column_stack([np.ones(n), xm])
    if np.linalg.matrix_rank(D) < p + 1:
        const = [names[j] for j in range(p) if np.ptp(xm[:, j]) == 0]
        raise PreconditionFailed("COLLINEAR", "The predictors are collinear (rank-deficient design): " + ", ".join(const or names), columns=const or names)
    beta, *_ = np.linalg.lstsq(D, yv, rcond=None)
    res = yv - D @ beta
    sse, sst = float(res @ res), float(np.sum((yv - yv.mean()) ** 2))
    df = n - p - 1
    s2 = sse / df
    q, rmat = np.linalg.qr(D)                           # (D'D)^-1 = R^-1 R^-T from the QR factors: no explicit inversion of D'D
    rinv = np.linalg.solve(rmat, np.eye(p + 1))
    se = np.sqrt(s2 * np.sum(rinv ** 2, axis=1))
    vif = []
    for j in range(p):
        others = np.delete(xm, j, axis=1)
        if p == 1:
            vif.append(1.0)
            continue
        Dj = np.column_stack([np.ones(n), others])
        bj, *_ = np.linalg.lstsq(Dj, xm[:, j], rcond=None)
        rj = xm[:, j] - Dj @ bj
        r2 = 1 - float(rj @ rj) / float(np.sum((xm[:, j] - xm[:, j].mean()) ** 2))
        vif.append(float(1 / (1 - r2)) if r2 < 1 else math.inf)
    coef = []
    for j, term in enumerate(["intercept"] + names):
        t = beta[j] / se[j] if se[j] > 0 else None
        coef.append({"term": term, "estimate": float(beta[j]), "std_error": float(se[j]), "t": None if t is None else float(t),
                     "p_value": None if t is None else float(2 * stats.t.sf(abs(t), df)), "vif": None if j == 0 else vif[j - 1]})
    r2 = 1 - sse / sst if sst > 0 else None
    f = None if r2 is None or sse == 0 else ((sst - sse) / p) / (sse / df)
    return {"n": n, "p": p, "coefficients": coef, "r_squared": r2, "adj_r_squared": None if r2 is None else 1 - (1 - r2) * (n - 1) / df, "s_e": math.sqrt(s2),
            "f": f, "f_p_value": None if f is None else float(stats.f.sf(f, p, df)), "condition_number": float(np.linalg.cond(D)),
            "collinearity_warning": bool(any(v > vif_threshold for v in vif)), "vif_threshold": vif_threshold}


# ------------------------------------------------------------------ 81 power and sample size

def _power_t(n: int, sigma: float, delta: float, alpha: float, design: str) -> float:
    df = 2 * n - 2 if design == "two_sample" else n - 1
    d = delta / (sigma * math.sqrt(2 / n)) if design == "two_sample" else delta / (sigma / math.sqrt(n))
    tc = stats.t.ppf(1 - alpha / 2, df)
    return float(1 - stats.nct.cdf(tc, df, d) + stats.nct.cdf(-tc, df, d))


def power_and_sample_size(design: str, sigma: float, delta: float, alpha: float = ALPHA, power: float = 0.8, n: int | None = None) -> dict:
    """Two-sample (per group), one-sample and paired (sigma of differences) designs. Normal approximation n = k ((z_a/2 + z_b) sigma / delta)^2 with
    k = 2 (two-sample) or 1, rounded up; the exact size is the smallest n with noncentral-t power >= target (minimum 2). With `n` given, returns
    the power at that n. delta = 0, sigma <= 0 or power <= alpha -> ValueError."""
    if design not in ("two_sample", "one_sample", "paired"):
        raise ValueError("design must be two_sample, one_sample or paired")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (sigma, delta, alpha, power)):
        raise BadArgument("sigma, delta, alpha and power must be finite numbers")
    if not sigma > 0 or delta == 0 or not 0 < alpha < 1:
        raise BadArgument("sigma must be above 0, delta non-zero and alpha in (0, 1)")
    delta = abs(delta)
    if n is not None:
        if n < 2:
            raise ValueError("n must be at least 2")
        return {"power": _power_t(int(n), sigma, delta, alpha, design)}
    if not alpha < power < 1:
        raise ValueError("power must be above alpha and below 1")
    k = 2 if design == "two_sample" else 1
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    raw = k * ((za + zb) * sigma / delta) ** 2
    n_norm = max(2, math.ceil(raw - 1e-9))
    if n_norm > 100000:                                  # no exact search at this size: the normal-approximation size is returned with a note
        return {"n_per_group_raw": raw, "n_per_group_normal": n_norm, "n_per_group_exact": n_norm, "achieved_power": float(power),
                "total_n": n_norm * (2 if design == "two_sample" else 1),
                "note": "above 100 000 per group: the normal-approximation size is reported (no exact search); check delta and sigma"}
    m = max(2, n_norm - 3)
    while _power_t(m, sigma, delta, alpha, design) < power and m < 10 ** 6:
        m += 1
    while m > 2 and _power_t(m - 1, sigma, delta, alpha, design) >= power:
        m -= 1
    return {"n_per_group_raw": raw, "n_per_group_normal": n_norm, "n_per_group_exact": m, "achieved_power": _power_t(m, sigma, delta, alpha, design),
            "total_n": m * (2 if design == "two_sample" else 1), "note": "above 100 000" if m > 100000 else None}


# ------------------------------------------------------------------ 82 variance components

def variance_components(levels: list[dict | list]) -> dict:
    """Balanced designs by ANOVA estimators, unbalanced one-way by REML (statsmodels).
    One factor: pass groups as a list of arrays. Two-stage nested: pass {"nested": [[array per part] per lot]}.
    Negative estimates are clamped at 0 and flagged; df < 6 flags an imprecise component."""
    if levels and isinstance(levels[0], dict):
        lots = levels[0]["nested"]
        a, b = len(lots), len(lots[0])
        n = len(lots[0][0])
        if any(len(l) != b for l in lots) or any(len(p) != n for l in lots for p in l):
            raise InsufficientData(a, a, "two-stage nested components need a balanced design")
        if a < 2 or b < 2 or n < 2:
            raise InsufficientData(min(a, b, n), 2, "each factor needs at least two levels")
        arr = np.array([[np.asarray(p, dtype="float64") for p in l] for l in lots])
        g = arr.mean()
        lm, pm = arr.mean(axis=(1, 2)), arr.mean(axis=2)
        ms_a = b * n * np.sum((lm - g) ** 2) / (a - 1)
        ms_b = n * np.sum((pm - lm[:, None]) ** 2) / (a * (b - 1))
        ms_e = np.sum((arr - pm[:, :, None]) ** 2) / (a * b * (n - 1))
        raw = {"lot": (ms_a - ms_b) / (b * n), "part(lot)": (ms_b - ms_e) / n, "repeat": ms_e}
        dfs = {"lot": a - 1, "part(lot)": a * (b - 1), "repeat": a * b * (n - 1)}
        mss = {"lot": ms_a, "part(lot)": ms_b, "repeat": ms_e}
        method, balanced = "anova", True
    else:
        gs = [_x(v, 1) for v in levels]
        a = len(gs)
        if a < 2:
            raise InsufficientData(a, 2)
        sizes = {len(v) for v in gs}
        balanced = len(sizes) == 1
        if min(sizes) < 2:
            raise InsufficientData(min(sizes), 2, "each group needs at least two readings to estimate the within component")
        if balanced:
            n = sizes.pop()
            m = np.array([v.mean() for v in gs])
            g = m.mean()
            ms_b = n * np.sum((m - g) ** 2) / (a - 1)
            ms_w = sum(np.sum((v - v.mean()) ** 2) for v in gs) / (a * (n - 1))
            raw = {"between": (ms_b - ms_w) / n, "within": ms_w}
            dfs = {"between": a - 1, "within": a * (n - 1)}
            mss = {"between": ms_b, "within": ms_w}
            method = "anova"
        else:
            import pandas as pd
            import statsmodels.formula.api as smf
            df_ = pd.DataFrame({"y": np.concatenate(gs), "g": np.repeat(np.arange(a), [len(v) for v in gs])})
            r = smf.mixedlm("y ~ 1", df_, groups=df_["g"]).fit(reml=True)
            raw = {"between": float(r.cov_re.iloc[0, 0]), "within": float(r.scale)}
            N = sum(len(v) for v in gs)
            dfs = {"between": a - 1, "within": N - a}
            mss = {"between": None, "within": None}
            method = "reml"
    comps = {k: max(0.0, float(v)) for k, v in raw.items()}
    total = sum(comps.values())
    return {"balanced": balanced, "method": method, "total_variance": total,
            "components": [{"source": k, "df": dfs[k], "mean_square": None if mss[k] is None else float(mss[k]), "variance": comps[k],
                            "std_dev": math.sqrt(comps[k]), "pct_contribution": 100 * comps[k] / total if total > 0 else 0.0,
                            "clamped_at_zero": bool(raw[k] < 0), "imprecise": bool(dfs[k] < 6)} for k in raw]}


# ------------------------------------------------------------------ 83 Pareto

def pareto_analysis(counts: dict, top: int = 10, threshold: float = 0.8) -> dict:
    """Sort by value descending (ties by category name), share and cumulative %, categories beyond the top N merged into 'Other' (always last).
    vital_few = the leading categories up to the first cumulative share >= `threshold` (80 %). Total 0 -> empty rows."""
    items = {str(k): float(v) for k, v in counts.items()}
    if any(v < 0 for v in items.values()):
        raise ValueError("values must be non-negative")
    total = sum(items.values())
    if total == 0:
        return {"total": 0.0, "rows": [], "vital_few": [], "empty": True}
    order = sorted(items.items(), key=lambda kv: (-kv[1], kv[0]))
    head, tail = order[:top], order[top:]
    rows = [{"category": k, "value": v, "is_other": False} for k, v in head]
    if tail:
        rows.append({"category": "Other", "value": sum(v for _, v in tail), "is_other": True})
    cum, vital, hit = 0.0, [], False
    for r in rows:
        r["pct"] = 100 * r["value"] / total
        cum += r["value"]
        r["cum_pct"] = 100 * cum / total
        if not hit and not r["is_other"]:
            vital.append(r["category"])
        if r["cum_pct"] >= 100 * threshold - 1e-9:
            hit = True
    return {"total": total, "rows": rows, "vital_few": vital, "empty": False,
            "other_larger_than_top": bool(tail and rows[-1]["value"] > rows[0]["value"])}
