"""Multivariate SPC maths (float64, no I/O). Observations are rows of an (m x p) array. Chart limits that depend on a simulation or a published
table (MEWMA H, MCUSUM h) come from DESIGN_LIMITS only; an unlisted design raises NO_DESIGN_LIMIT (409), never a chi-square substitute."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from app.errors import BadArgument, InsufficientData, PreconditionFailed

ALPHA = 0.0027
MAX_COND = 1e12

# (p, lambda, ARL0) -> H for MEWMA (Prabhu & Runger) and (p, k, ARL0) -> h for Crosier's MCUSUM, as given in the prompts.
MEWMA_H = {(2, 0.1, 200): 8.64, (2, 0.2, 200): 9.65, (4, 0.1, 200): 12.73}
MCUSUM_H = {(2, 0.5, 200): 5.50, (5, 0.5, 200): 9.46, (10, 0.5, 200): 14.9}


def singular(msg: str = "the covariance matrix is singular or ill-conditioned (duplicate or derived parameters?)") -> PreconditionFailed:
    return PreconditionFailed("SINGULAR_COVARIANCE", msg)


def _matrix(x, min_rows: int = 1) -> np.ndarray:
    a = np.asarray(x, dtype="float64")
    if a.ndim != 2 or a.shape[1] < 1:
        raise BadArgument("observations must be a 2-D array (rows x parameters)")
    if not np.all(np.isfinite(a)):
        raise BadArgument("observations must be finite (drop rows with missing values first)")
    return a


def cond_number(cov: np.ndarray) -> float:
    """Condition number of the correlation matrix (scale-free)."""
    d = np.sqrt(np.diag(cov))
    if np.any(~(d > 0)):
        return math.inf
    corr = cov / np.outer(d, d)
    return float(np.linalg.cond(corr))


def inverse(cov: np.ndarray) -> tuple[np.ndarray, float]:
    """(S^-1, cond number). Inverts the correlation matrix and rescales, so very different parameter scales do not matter. Singular -> 409."""
    cov = np.asarray(cov, dtype="float64")
    d = np.sqrt(np.diag(cov))
    c = cond_number(cov)
    if not np.isfinite(c) or c > MAX_COND:
        raise singular()
    corr = cov / np.outer(d, d)
    try:
        inv = np.linalg.solve(corr, np.eye(len(corr))) / np.outer(d, d)         # solve against the identity: no explicit inversion routine
    except np.linalg.LinAlgError:
        raise singular() from None
    if not np.all(np.isfinite(inv)):
        raise singular()
    return (inv + inv.T) / 2.0, c


def quad(dev: np.ndarray, inv: np.ndarray) -> np.ndarray:
    dev = np.atleast_2d(dev)
    return np.einsum("ij,jk,ik->i", dev, inv, dev)


# ---------------------------------------------------------------- 12 Hotelling T2, individual observations

@dataclass
class T2Individual:
    m: int
    p: int
    mean: np.ndarray
    cov: np.ndarray
    cond_number: float
    ucl_phase1: float
    ucl_phase2: float
    t2_baseline: np.ndarray
    cov_method: str
    t2_new: np.ndarray = field(default_factory=lambda: np.zeros(0))
    contributions_new: list = field(default_factory=list)       # per new row: list of d_j


def t2_limits_individual(m: int, p: int, alpha: float = ALPHA) -> tuple[float, float]:
    """(Phase I UCL, Phase II UCL) for individual observations."""
    if m <= p + 1:
        raise InsufficientData(m, p + 2, f"Found {m} baseline observations, more than p + 1 = {p + 1} are required")
    ucl1 = (m - 1) ** 2 / m * stats.beta.ppf(1 - alpha, p / 2, (m - p - 1) / 2)
    ucl2 = p * (m + 1) * (m - 1) / (m * (m - p)) * stats.f.ppf(1 - alpha, p, m - p)
    return float(ucl1), float(ucl2)


def hotelling_t2_individual_readings(baseline, new=None, alpha: float = ALPHA, cov_method: str = "sample") -> T2Individual:
    """T2 = (x - xbar)' S^-1 (x - xbar) with xbar and S from the m baseline observations (S divisor m - 1, or 'successive_differences':
    sum of dd' over successive differences / (2 (m - 1))). Phase I UCL ((m-1)^2/m) Beta(1-a; p/2, (m-p-1)/2) applies to baseline rows, Phase II UCL
    [p (m+1)(m-1)/(m (m-p))] F(1-a; p, m-p) to new rows. Contributions d_j = T2 - T2 without parameter j (the whole T2 when p = 1).
    m <= p + 1 -> InsufficientData (422); singular S -> 409."""
    x = _matrix(baseline)
    m, p = x.shape
    if cov_method not in ("sample", "successive_differences"):
        raise BadArgument("cov_method must be 'sample' or 'successive_differences'")
    ucl1, ucl2 = t2_limits_individual(m, p, alpha)
    mean = x.mean(axis=0)
    if cov_method == "sample":
        cov = np.cov(x, rowvar=False, ddof=1).reshape(p, p)
    else:
        d = np.diff(x, axis=0)
        cov = (d.T @ d) / (2.0 * (m - 1))
    inv, cn = inverse(cov)
    res = T2Individual(m, p, mean, cov, cn, ucl1, ucl2, quad(x - mean, inv), cov_method)
    if new is not None:
        y = _matrix(new)
        if y.shape[1] != p:
            raise BadArgument("new observations need the same number of parameters")
        res.t2_new = quad(y - mean, inv)
        res.contributions_new = [t2_contributions(row - mean, cov, t2) for row, t2 in zip(y, res.t2_new)]
    return res


def t2_contributions(dev: np.ndarray, cov: np.ndarray, t2: float) -> list[float]:
    """d_j = T2 - T2_(j) where T2_(j) is recomputed without parameter j."""
    p = len(dev)
    if p == 1:
        return [float(t2)]
    out = []
    for j in range(p):
        keep = [i for i in range(p) if i != j]
        sub = cov[np.ix_(keep, keep)]
        try:
            inv, _ = inverse(sub)
        except PreconditionFailed:
            out.append(float("nan"))
            continue
        out.append(float(t2 - quad(dev[keep][None, :], inv)[0]))
    return out


# ---------------------------------------------------------------- 13 Hotelling T2, subgroup means

@dataclass
class T2Subgroups:
    m: int
    n: float
    p: int
    df2: int
    grand_mean: np.ndarray
    cov: np.ndarray
    cond_number: float
    ucl_phase1: float
    ucl_phase2: float
    t2_baseline: np.ndarray
    approximate: bool
    t2_new: np.ndarray = field(default_factory=lambda: np.zeros(0))
    contributions_new: list = field(default_factory=list)


def t2_limits_subgroups(m: int, n: float, p: int, alpha: float = ALPHA) -> tuple[float, float, int]:
    """(Phase I UCL, Phase II UCL, df2) with df2 = m n - m - p + 1; df2 <= 0 -> InsufficientData (422)."""
    df2 = int(round(m * n - m - p + 1))
    if df2 <= 0:
        raise InsufficientData(m, m, f"m n - m - p + 1 = {df2} is not positive: more or larger baseline subgroups are required")
    q = stats.f.ppf(1 - alpha, p, df2)
    return (float(p * (m - 1) * (n - 1) / df2 * q), float(p * (m + 1) * (n - 1) / df2 * q), df2)


def hotelling_t2_subgroups_phase_ii(baseline_subgroups, new_subgroups=None, alpha: float = ALPHA, target=None) -> T2Subgroups:
    """T2_k = n_k (xbar_k - xbarbar)' S^-1 (xbar_k - xbarbar), S the mean of the within-subgroup covariances (divisor n_k - 1), xbarbar the
    grand mean (a configured `target` vector replaces it: then the limit is approximate). Unequal subgroup sizes use n_k in the statistic and
    the mean n in the limit, and flag the result approximate. Each subgroup is an (n_k x p) array with n_k >= 2."""
    groups = [_matrix(g) for g in baseline_subgroups]
    if len(groups) < 2:
        raise InsufficientData(len(groups), 2)
    p = groups[0].shape[1]
    if any(g.shape[1] != p or g.shape[0] < 2 for g in groups):
        raise BadArgument("every subgroup needs at least 2 observations of the same p parameters")
    m = len(groups)
    sizes = np.array([len(g) for g in groups], dtype=float)
    nbar = float(sizes.mean())
    means = np.array([g.mean(axis=0) for g in groups])
    grand = means.mean(axis=0) if target is None else np.asarray(target, dtype="float64")
    cov = sum(np.cov(g, rowvar=False, ddof=1).reshape(p, p) for g in groups) / m
    inv, cn = inverse(cov)
    ucl1, ucl2, df2 = t2_limits_subgroups(m, nbar, p, alpha)
    res = T2Subgroups(m, nbar, p, df2, grand, cov, cn, ucl1, ucl2, sizes * quad(means - grand, inv),
                      bool(np.any(sizes != sizes[0]) or target is not None))
    if new_subgroups is not None:
        ng = [_matrix(g) for g in new_subgroups]
        nm = np.array([g.mean(axis=0) for g in ng]).reshape(-1, p)
        ns = np.array([len(g) for g in ng], dtype=float)
        res.t2_new = ns * quad(nm - grand, inv)
        res.contributions_new = [t2_contributions(v - grand, cov, t / n) for v, t, n in zip(nm, res.t2_new, ns)]
        res.contributions_new = [[c * n for c in cs] for cs, n in zip(res.contributions_new, ns)]
        res.approximate = res.approximate or bool(np.any(ns != nbar))
    return res


# ---------------------------------------------------------------- 14 MEWMA

@dataclass
class MewmaResult:
    z: np.ndarray
    t2: np.ndarray
    signal: np.ndarray
    p: int
    lam: float
    H: float
    arl0: int
    h_source: str


def design_limit(table: dict, key: tuple, name: str) -> float:
    if key not in table:
        raise PreconditionFailed("NO_DESIGN_LIMIT", f"No {name} is available for (p, parameter, ARL0) = {key}; it needs the simulation job. "
                                 "A chi-square limit is never substituted.")
    return table[key]


def mewma(x, mu0, cov, lam: float, arl0: int = 200, restarts=(), H: float | None = None) -> MewmaResult:
    """Z_i = lam (x_i - mu0) + (1 - lam) Z_{i-1}, Z_0 = 0; T2_i = Z_i' Sigma_Zi^-1 Z_i with Sigma_Zi = lam/(2-lam) [1 - (1-lam)^(2i)] Sigma.
    Signal when T2_i > H (table value for (p, lam, ARL0) unless H is given). `restarts` are row indices at which Z and i are reset to 0
    (a recorded corrective action). lam outside (0, 1] -> ValueError (400); unlisted design -> NO_DESIGN_LIMIT (409); singular Sigma -> 409."""
    if isinstance(lam, bool) or not (0.0 < lam <= 1.0):
        raise BadArgument("lambda must be in (0, 1]")
    a = _matrix(x)
    p = a.shape[1]
    inv, _ = inverse(np.asarray(cov, dtype="float64"))
    src = "given"
    if H is None:
        H, src = design_limit(MEWMA_H, (p, round(lam, 10), arl0), "MEWMA limit H"), "table"
    mu0 = np.asarray(mu0, dtype="float64")
    z, i = np.zeros(p), 0
    rs = set(int(r) for r in restarts)
    zs, t2 = [], []
    for row, xi in enumerate(a):
        if row in rs:
            z, i = np.zeros(p), 0
        i += 1
        z = lam * (xi - mu0) + (1 - lam) * z
        c = lam / (2 - lam) * (1 - (1 - lam) ** (2 * i))
        zs.append(z.copy())
        t2.append(float(z @ inv @ z / c))
    t2 = np.array(t2)
    return MewmaResult(np.array(zs), t2, t2 > H, p, lam, float(H), arl0, src)


# ---------------------------------------------------------------- 15 MCUSUM (Crosier)

@dataclass
class McusumResult:
    c: np.ndarray
    s: np.ndarray
    y: np.ndarray
    signal: np.ndarray
    p: int
    k: float
    h: float
    arl0: int
    direction_estimate: list | None


def mcusum_crosier(x, mu, cov, k: float = 0.5, arl0: int = 200, restarts=(), h: float | None = None) -> McusumResult:
    """C_i = sqrt((S_{i-1} + x_i - mu)' Sigma^-1 (S_{i-1} + x_i - mu)); S_i = 0 when C_i <= k, else (S_{i-1} + x_i - mu)(1 - k/C_i);
    Y_i = sqrt(S_i' Sigma^-1 S_i) = max(0, C_i - k); signal when Y_i > h. k <= 0 -> ValueError (400); unlisted (p, k, ARL0) -> 409;
    singular Sigma -> 409. direction_estimate = S at the first signal, normalised to unit length (None without a signal)."""
    if isinstance(k, bool) or not k > 0:
        raise BadArgument("k must be above 0")
    a = _matrix(x)
    p = a.shape[1]
    inv, _ = inverse(np.asarray(cov, dtype="float64"))
    if h is None:
        h = design_limit(MCUSUM_H, (p, round(k, 10), arl0), "MCUSUM limit h")
    mu = np.asarray(mu, dtype="float64")
    s = np.zeros(p)
    rs = set(int(r) for r in restarts)
    cs, ss, ys = [], [], []
    for row, xi in enumerate(a):
        if row in rs:
            s = np.zeros(p)
        v = s + xi - mu
        c = math.sqrt(max(float(v @ inv @ v), 0.0))
        s = np.zeros(p) if c <= k else v * (1 - k / c)             # c = 0 is <= k: no 0/0
        cs.append(c)
        ss.append(s.copy())
        ys.append(math.sqrt(max(float(s @ inv @ s), 0.0)))
    y = np.array(ys)
    sig = y > h
    d = None
    if sig.any():
        v = ss[int(np.argmax(sig))]
        n = np.linalg.norm(v)
        d = (v / n).tolist() if n > 0 else None
    return McusumResult(np.array(cs), np.array(ss), y, sig, p, float(k), float(h), arl0, d)


# ---------------------------------------------------------------- 16 PCA T2 and SPE

@dataclass
class PcaModel:
    m: int
    p: int
    a: int
    mean: np.ndarray
    scale: np.ndarray                  # 1s for covariance PCA
    scaling: str
    eigenvalues: np.ndarray
    loadings: np.ndarray               # p x p, columns = components, deterministic sign
    explained_variance: list
    t2_ucl: float | None
    spe_ucl: float | None              # None when A = p (no residual space)
    excluded: list = field(default_factory=list)     # indices of zero-variance parameters dropped before scaling


def pca_model_from_moments(mean, cov, m: int, scaling: str = "correlation", a: int | None = None, var_target: float = 0.90,
                           alpha: float = ALPHA) -> PcaModel:
    """Eigen-decomposition of the baseline correlation ('correlation', variables scaled to unit variance) or covariance matrix.
    A = the given count, else the smallest number of components with cumulative variance >= var_target. Component sign: the largest
    absolute loading is made positive. T2 UCL = A (m-1)(m+1)/(m (m-A)) F(1-a; A, m-A); SPE UCL = g chi2(1-a; h), g = th2/th1, h = th1^2/th2,
    th_k = sum of lambda^k over the residual components (None when A = p)."""
    cov = np.asarray(cov, dtype="float64")
    mean = np.asarray(mean, dtype="float64")
    p = len(mean)
    if scaling not in ("correlation", "covariance"):
        raise BadArgument("scaling must be 'correlation' or 'covariance'")
    sd = np.sqrt(np.diag(cov))
    scale = sd if scaling == "correlation" else np.ones(p)
    mat = cov / np.outer(scale, scale)
    vals, vecs = np.linalg.eigh(mat)
    order = np.argsort(vals)[::-1]
    vals, vecs = np.clip(vals[order], 0.0, None), vecs[:, order]
    for j in range(p):
        if vecs[np.argmax(np.abs(vecs[:, j])), j] < 0:
            vecs[:, j] = -vecs[:, j]
    cum = np.cumsum(vals) / vals.sum()
    if a is None:
        a = int(np.searchsorted(cum, var_target - 1e-12) + 1)
    if not 1 <= a <= p:
        raise BadArgument("a must be between 1 and p")
    if m - a <= 0:
        raise InsufficientData(m, a + 1)
    t2_ucl = float(a * (m - 1) * (m + 1) / (m * (m - a)) * stats.f.ppf(1 - alpha, a, m - a))
    spe_ucl = None
    if a < p:
        th1, th2 = float(np.sum(vals[a:])), float(np.sum(vals[a:] ** 2))
        if th2 > 0:
            spe_ucl = float(th2 / th1 * stats.chi2.ppf(1 - alpha, th1 ** 2 / th2))
    return PcaModel(m, p, a, mean, scale, scaling, vals, vecs, (vals / vals.sum()).tolist(), t2_ucl, spe_ucl)


def pca_charts_t2_and_spe(baseline, new=None, scaling: str = "correlation", a: int | None = None, var_target: float = 0.90,
                          alpha: float = ALPHA):
    """Fit on the (m x p) baseline (zero-variance parameters are excluded first and listed in model.excluded) and optionally score `new`
    rows (same p columns). Returns (model, scores) with scores = dict of arrays t2, spe, scores and spe_contrib (None without new rows)."""
    x = _matrix(baseline)
    sd = x.std(axis=0, ddof=1) if len(x) > 1 else np.zeros(x.shape[1])
    keep = [j for j in range(x.shape[1]) if sd[j] > 0]
    excluded = [j for j in range(x.shape[1]) if j not in keep]
    if len(keep) == 0:
        raise InsufficientData(0, 1, "every parameter has zero variance")
    xk = x[:, keep]
    model = pca_model_from_moments(xk.mean(axis=0), np.cov(xk, rowvar=False, ddof=1).reshape(len(keep), len(keep)), len(x),
                                   scaling, a, var_target, alpha)
    model.excluded = excluded
    model.kept = keep
    if new is None:
        return model, None
    y = _matrix(new)[:, keep]
    return model, pca_score(model, y)


def pca_score(model: PcaModel, y) -> dict:
    z = (np.atleast_2d(y) - model.mean) / model.scale
    pa = model.loadings[:, : model.a]
    t = z @ pa
    t2 = np.sum(t ** 2 / model.eigenvalues[: model.a], axis=1)
    resid = z - t @ pa.T
    return {"t2": t2, "spe": np.sum(resid ** 2, axis=1), "scores": t, "spe_contrib": resid ** 2}


# ---------------------------------------------------------------- 17 generalized variance

@dataclass
class GvLimits:
    p: int
    n: int
    b1: float
    b2: float
    det_sigma: float
    cl: float
    ucl: float
    lcl: float
    lcl_is_clamped: bool
    form: str
    approximate: bool = False          # the 3-sigma form is approximate: |S| is highly skewed (the probability form exists for p = 2)


def _det(c: np.ndarray) -> float:
    """|S| through slogdet (sign * exp(logdet)): no overflow or underflow in the intermediate products, 0 for a singular matrix."""
    sign, logdet = np.linalg.slogdet(c)
    return float(sign * math.exp(logdet)) if sign > 0 and math.isfinite(logdet) else 0.0


def gv_constants(n: int, p: int) -> tuple[float, float]:
    if n <= p:
        raise BadArgument("the subgroup size n must exceed p (otherwise |S| = 0 identically)")
    pr = lambda off: math.prod(n - i + off for i in range(1, p + 1))
    return (n - 1) ** (-p) * pr(0), (n - 1) ** (-2 * p) * pr(0) * (pr(2) - pr(0))


def gv_limits(det_sigma: float, n: int, p: int, form: str = "three_sigma", alpha: float = ALPHA) -> GvLimits:
    """CL = b1 |Sigma|, UCL = |Sigma| (b1 + 3 sqrt(b2)), LCL = max(0, |Sigma| (b1 - 3 sqrt(b2))). form 'probability' (p = 2 only): from
    2 (n-1) |S|^(1/2) / |Sigma|^(1/2) ~ chi2(2n - 4): |S| = |Sigma| (chi2_q / (2 (n-1)))^2 at q = alpha/2 and 1 - alpha/2."""
    b1, b2 = gv_constants(n, p)
    if form == "three_sigma":
        raw = det_sigma * (b1 - 3 * math.sqrt(b2))
        return GvLimits(p, n, b1, b2, det_sigma, b1 * det_sigma, det_sigma * (b1 + 3 * math.sqrt(b2)), max(0.0, raw), raw < 0, form, True)
    if form != "probability" or p != 2:
        raise BadArgument("the probability form exists for p = 2 only")
    f = lambda q: det_sigma * (stats.chi2.ppf(q, 2 * n - 4) / (2 * (n - 1))) ** 2
    return GvLimits(p, n, b1, b2, det_sigma, b1 * det_sigma, float(f(1 - alpha / 2)), float(f(alpha / 2)), False, form)


@dataclass
class GvChart:
    det_s: np.ndarray
    limits: GvLimits
    in_control: bool


def generalized_variance_chart(subgroups, form: str = "three_sigma", alpha: float = ALPHA, det_sigma: float | None = None) -> GvChart:
    """Plot |S_k| per subgroup (divisor n_k - 1). |Sigma| is |S_bar| / b1 from the pooled covariance of the subgroups unless given. Needs a
    common n > p (ValueError -> 400); |S_bar| = 0 -> 409 SINGULAR_COVARIANCE. in_control: no |S_k| beyond the limits."""
    groups = [_matrix(g) for g in subgroups]
    if not groups:
        raise InsufficientData(0, 1)
    p, n = groups[0].shape[1], len(groups[0])
    if any(len(g) != n for g in groups):
        raise BadArgument("generalized variance needs subgroups of equal size")
    b1, _ = gv_constants(n, p)
    covs = [np.cov(g, rowvar=False, ddof=1).reshape(p, p) for g in groups]
    det_s = np.array([_det(c) for c in covs])
    if det_sigma is None:
        sbar = _det(sum(covs) / len(covs))
        if not sbar > 0 or cond_number(sum(covs) / len(covs)) > MAX_COND:
            raise singular("|S_bar| is 0: the parameters are collinear")
        det_sigma = sbar / b1
    lim = gv_limits(det_sigma, n, p, form, alpha)
    return GvChart(det_s, lim, bool(np.all((det_s <= lim.ucl) & (det_s >= lim.lcl))))


# ---------------------------------------------------------------- 18 Mahalanobis

@dataclass
class MahalanobisPoint:
    d2: float
    in_reference: bool
    cutoff: float
    cutoff_type: str
    is_outlier: bool


def mahalanobis_distance(reference, score=None, alpha: float = ALPHA, cutoff: str = "auto") -> tuple[dict, list[MahalanobisPoint]]:
    """D2 = (x - mu)' S^-1 (x - mu) from the m reference rows (divisor m - 1). Cut-off: reference rows 'beta' ((m-1)^2/m Beta(1-a; p/2,
    (m-p-1)/2)), new rows 'f' ([p (m+1)(m-1)/(m (m-p))] F(1-a; p, m-p)); cutoff='chi2' uses chi2(1-a; p) for all rows (valid only for known
    mu / Sigma or very large m). Outlier = D2 above the cut-off. m <= p + 1 -> 422, singular S -> 409. Returns (moments, points); the points
    are the reference rows followed by the score rows."""
    r = _matrix(reference)
    m, p = r.shape
    if m <= p + 1:
        raise InsufficientData(m, p + 2)
    if cutoff not in ("auto", "chi2"):
        raise BadArgument("cutoff must be 'auto' or 'chi2'")
    mean = r.mean(axis=0)
    cov = np.cov(r, rowvar=False, ddof=1).reshape(p, p)
    inv, cn = inverse(cov)
    ucl1, ucl2 = t2_limits_individual(m, p, alpha)
    chi = float(stats.chi2.ppf(1 - alpha, p))
    rows = [(row, True) for row in r]
    if score is not None:
        s = _matrix(score)
        if s.shape[1] != p:
            raise BadArgument("score rows need the same number of parameters")
        rows += [(row, False) for row in s]
    pts = []
    for row, inref in rows:
        d2 = float(quad((row - mean)[None, :], inv)[0])
        c, t = (chi, "chi2") if cutoff == "chi2" else ((ucl1, "beta") if inref else (ucl2, "f"))
        pts.append(MahalanobisPoint(d2, inref, float(c), t, d2 > c))
    normality = bool(m <= 5000 and any(stats.shapiro(r[:, j]).pvalue < 0.05 for j in range(p)))
    return {"m": m, "p": p, "mean": mean, "cov": cov, "cond_number": cn, "normality_warning": normality,
            "warnings": ["APPROXIMATE_CUTOFF_NON_NORMAL"] if normality else []}, pts


# ---------------------------------------------------------------- 19 multivariate capability

@dataclass
class McpResult:
    m: int
    p: int
    mcp: float | None
    mcpm: float | None
    expected_ppm_joint: float
    per_param: list
    method: str
    normality_warning: bool
    warnings: list


def multivariate_capability_mcp(x, lsl, usl, target=None) -> McpResult:
    """MCp = prod_j (T_j / 2) / (c^(p/2) |S|^(1/2)), c = chi2(0.9973; p), T_j = USL_j - LSL_j (Taam, Subbaiah, Liddy: inscribed ellipsoid
    over the 99.73 % process ellipsoid); MCpm = MCp / sqrt(1 + (xbar - T)' S^-1 (xbar - T)), T the target (default the spec midpoints). S is the
    overall sample covariance. expected_ppm_joint = 1e6 x (1 - P(all parameters in the rectangle)) under the fitted multivariate normal. A one-sided
    specification on any parameter leaves MCp and MCpm None (warning MCP_UNDEFINED_ONE_SIDED) but still reports the joint PPM and the Pp / Ppk
    of the sides that exist. Singular S -> 409; m <= p + 1 -> 422."""
    a = _matrix(x)
    m, p = a.shape
    if m <= p + 1:
        raise InsufficientData(m, p + 2)
    lo = [None if v is None else float(v) for v in lsl]
    hi = [None if v is None else float(v) for v in usl]
    if len(lo) != p or len(hi) != p:
        raise BadArgument("lsl and usl need one entry per parameter")
    if any(l is not None and h is not None and not h > l for l, h in zip(lo, hi)):
        raise BadArgument("every USL must exceed its LSL")
    if any(l is None and h is None for l, h in zip(lo, hi)):
        raise BadArgument("every parameter needs at least one specification limit")
    mean = a.mean(axis=0)
    cov = np.cov(a, rowvar=False, ddof=1).reshape(p, p)
    inv, _ = inverse(cov)
    sd = np.sqrt(np.diag(cov))
    per = []
    for j in range(p):
        pp = (hi[j] - lo[j]) / (6 * sd[j]) if lo[j] is not None and hi[j] is not None else None
        sides = ([(hi[j] - mean[j]) / (3 * sd[j])] if hi[j] is not None else []) + ([(mean[j] - lo[j]) / (3 * sd[j])] if lo[j] is not None else [])
        per.append({"index": j, "pp": pp, "ppk": min(sides)})
    mvn = stats.multivariate_normal(mean, cov, allow_singular=False)
    lower = np.array([-np.inf if v is None else v for v in lo])
    upper = np.array([np.inf if v is None else v for v in hi])
    inside = float(mvn.cdf(upper, lower_limit=lower)) if p > 1 else float(stats.norm.cdf(upper[0], mean[0], sd[0]) - stats.norm.cdf(lower[0], mean[0], sd[0]))
    ppm = 1e6 * min(1.0, max(0.0, 1.0 - inside))
    warns, mcp, mcpm = [], None, None
    if any(l is None or h is None for l, h in zip(lo, hi)):
        warns.append("MCP_UNDEFINED_ONE_SIDED")
    else:
        c = float(stats.chi2.ppf(0.9973, p))
        sign, logdet = np.linalg.slogdet(cov)
        log_mcp = sum(math.log((h - l) / 2) for l, h in zip(lo, hi)) - (p / 2) * math.log(c) - 0.5 * logdet     # logs / lgamma-style: no overflow for large p
        mcp = float(math.exp(log_mcp))
        t = np.array([(l + h) / 2 for l, h in zip(lo, hi)]) if target is None else np.asarray(target, dtype="float64")
        mcpm = float(mcp / math.sqrt(1 + float(quad((mean - t)[None, :], inv)[0])))
    normal = bool(m <= 5000 and any(stats.shapiro(a[:, j]).pvalue < 0.05 for j in range(p)))
    return McpResult(m, p, mcp, mcpm, ppm, per, "taam_ellipsoid", normal, warns)


def check_generalized_variance_first(gv_in_control: bool, t2_signals: list) -> dict:
    """The T2 chart (centre) is read only while the generalized variance chart (spread) is in control: otherwise its signals are held back and the
    interpretation is blocked, as for X-bar and R."""
    return {"spread_chart_in_control": bool(gv_in_control), "interpretation_blocked": not gv_in_control, "t2_signals": list(t2_signals) if gv_in_control else []}

