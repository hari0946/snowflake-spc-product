# Explain in a note what this file does: maths for charts that watch several measurements together, with no database access.
"""Multivariate SPC maths (float64, no I/O). Observations are rows of an (m x p) array. Chart limits that depend on a simulation or a published
table (MEWMA H, MCUSUM h) come from DESIGN_LIMITS only; an unlisted design raises NO_DESIGN_LIMIT (409), never a chi-square substitute."""
# Make type hints be read later so they can refer to classes defined further down.
from __future__ import annotations

# Import math for square roots, logs and checks on numbers.
import math
# Import dataclass and field, a short way to define simple classes that only hold data.
from dataclasses import dataclass, field

# Import numpy, the maths library for tables of numbers.
import numpy as np
# Import the statistics tools from scipy, such as the F and chi-square distributions.
from scipy import stats

# Import the custom errors this file raises.
from app.errors import BadArgument, InsufficientData, PreconditionFailed

# Set the default false alarm rate, 0.0027, which matches 3-sigma limits.
ALPHA = 0.0027
# Set the largest allowed condition number, beyond which a matrix is treated as unusable.
MAX_COND = 1e12

# (p, lambda, ARL0) -> H for MEWMA (Prabhu & Runger) and (p, k, ARL0) -> h for Crosier's MCUSUM, as given in the prompts.
# Store the table of MEWMA limits H, keyed by number of parameters, lambda and in-control run length.
MEWMA_H = {(2, 0.1, 200): 8.64, (2, 0.2, 200): 9.65, (4, 0.1, 200): 12.73}
# Store the table of MCUSUM limits h, keyed by number of parameters, k and in-control run length.
MCUSUM_H = {(2, 0.5, 200): 5.50, (5, 0.5, 200): 9.46, (10, 0.5, 200): 14.9}


# Define a helper that builds the error for a covariance matrix that cannot be inverted.
def singular(msg: str = "the covariance matrix is singular or ill-conditioned (duplicate or derived parameters?)") -> PreconditionFailed:
    # Return a precondition error with the code SINGULAR_COVARIANCE and the message.
    return PreconditionFailed("SINGULAR_COVARIANCE", msg)


# Define a helper that checks the observations are a proper table of finite numbers.
def _matrix(x, min_rows: int = 1) -> np.ndarray:
    # Turn the input into a table of numbers.
    a = np.asarray(x, dtype="float64")
    # Check that it has two dimensions and at least one column.
    if a.ndim != 2 or a.shape[1] < 1:
        # If not, stop with an error.
        raise BadArgument("observations must be a 2-D array (rows x parameters)")
    # Check that every number is finite.
    if not np.all(np.isfinite(a)):
        # If not, stop with an error asking to drop rows with missing values.
        raise BadArgument("observations must be finite (drop rows with missing values first)")
    # Return the table.
    return a


# Define the function that measures how close a matrix is to being unusable.
def cond_number(cov: np.ndarray) -> float:
    # Explain in a note that it uses the correlation matrix so scale does not matter.
    """Condition number of the correlation matrix (scale-free)."""
    # Take the standard deviation of each parameter.
    d = np.sqrt(np.diag(cov))
    # Check whether any of them is not above zero.
    if np.any(~(d > 0)):
        # If so, return infinity.
        return math.inf
    # Turn the covariance matrix into a correlation matrix.
    corr = cov / np.outer(d, d)
    # Return its condition number.
    return float(np.linalg.cond(corr))


# Define the function that inverts a covariance matrix safely.
def inverse(cov: np.ndarray) -> tuple[np.ndarray, float]:
    # Explain in a note how the inverse is calculated and that a singular matrix raises an error.
    """(S^-1, cond number). Inverts the correlation matrix and rescales, so very different parameter scales do not matter. Singular -> 409."""
    # Turn the matrix into a table of numbers.
    cov = np.asarray(cov, dtype="float64")
    # Take the standard deviation of each parameter.
    d = np.sqrt(np.diag(cov))
    # Calculate the condition number.
    c = cond_number(cov)
    # Check whether it is infinite or too large.
    if not np.isfinite(c) or c > MAX_COND:
        # If so, stop with the singular matrix error.
        raise singular()
    # Turn the covariance matrix into a correlation matrix.
    corr = cov / np.outer(d, d)
    # Start a try block because the inversion can fail.
    try:
        # Solve against the identity matrix and rescale, which gives the inverse without a direct inversion routine.
        inv = np.linalg.solve(corr, np.eye(len(corr))) / np.outer(d, d)         # solve against the identity: no explicit inversion routine
    # Catch the linear algebra error.
    except np.linalg.LinAlgError:
        # Stop with the singular matrix error.
        raise singular() from None
    # Check whether any number in the inverse is not finite.
    if not np.all(np.isfinite(inv)):
        # If so, stop with the singular matrix error.
        raise singular()
    # Return the inverse made symmetric, and the condition number.
    return (inv + inv.T) / 2.0, c


# Define the function that calculates the squared distance of each row from the centre.
def quad(dev: np.ndarray, inv: np.ndarray) -> np.ndarray:
    # Make sure the input is a two-dimensional table.
    dev = np.atleast_2d(dev)
    # Calculate the distance for every row with one matrix expression.
    return np.einsum("ij,jk,ik->i", dev, inv, dev)


# ---------------------------------------------------------------- 12 Hotelling T2, individual observations

# Mark the next class as a plain data holder.
@dataclass
# Define the result of the Hotelling T-squared calculation for single readings.
class T2Individual:
    # The number of baseline rows.
    m: int
    # The number of parameters.
    p: int
    # The mean of each parameter.
    mean: np.ndarray
    # The covariance matrix.
    cov: np.ndarray
    # The condition number of the matrix.
    cond_number: float
    # The upper limit for the baseline rows (Phase I).
    ucl_phase1: float
    # The upper limit for new rows (Phase II).
    ucl_phase2: float
    # The T-squared value of each baseline row.
    t2_baseline: np.ndarray
    # The method used to estimate the covariance.
    cov_method: str
    # The T-squared value of each new row, empty by default.
    t2_new: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # For each new row, how much each parameter contributes, empty by default.
    contributions_new: list = field(default_factory=list)       # per new row: list of d_j


# Define the function that calculates the two upper limits for single readings.
def t2_limits_individual(m: int, p: int, alpha: float = ALPHA) -> tuple[float, float]:
    # Explain in a note what the two limits are.
    """(Phase I UCL, Phase II UCL) for individual observations."""
    # Check whether there are too few baseline rows.
    if m <= p + 1:
        # If so, stop with an insufficient data error.
        raise InsufficientData(m, p + 2, f"Found {m} baseline observations, more than p + 1 = {p + 1} are required")
    # Calculate the Phase I limit from the beta distribution.
    ucl1 = (m - 1) ** 2 / m * stats.beta.ppf(1 - alpha, p / 2, (m - p - 1) / 2)
    # Calculate the Phase II limit from the F distribution.
    ucl2 = p * (m + 1) * (m - 1) / (m * (m - p)) * stats.f.ppf(1 - alpha, p, m - p)
    # Return both limits as numbers.
    return float(ucl1), float(ucl2)


# Define the function that calculates Hotelling T-squared for individual readings.
def hotelling_t2_individual_readings(baseline, new=None, alpha: float = ALPHA, cov_method: str = "sample") -> T2Individual:
    # Explain in a note the formulas and the errors that can be raised.
    """T2 = (x - xbar)' S^-1 (x - xbar) with xbar and S from the m baseline observations (S divisor m - 1, or 'successive_differences':
    sum of dd' over successive differences / (2 (m - 1))). Phase I UCL ((m-1)^2/m) Beta(1-a; p/2, (m-p-1)/2) applies to baseline rows, Phase II UCL
    [p (m+1)(m-1)/(m (m-p))] F(1-a; p, m-p) to new rows. Contributions d_j = T2 - T2 without parameter j (the whole T2 when p = 1).
    m <= p + 1 -> InsufficientData (422); singular S -> 409."""
    # Check that the baseline is a proper table of numbers.
    x = _matrix(baseline)
    # Read the number of rows and parameters.
    m, p = x.shape
    # Check whether the covariance method is not one of the two allowed.
    if cov_method not in ("sample", "successive_differences"):
        # If so, stop with an error.
        raise BadArgument("cov_method must be 'sample' or 'successive_differences'")
    # Calculate the two upper limits.
    ucl1, ucl2 = t2_limits_individual(m, p, alpha)
    # Calculate the mean of each parameter.
    mean = x.mean(axis=0)
    # Check whether the sample covariance was chosen.
    if cov_method == "sample":
        # If so, calculate it from the baseline.
        cov = np.cov(x, rowvar=False, ddof=1).reshape(p, p)
    # Otherwise, use successive differences.
    else:
        # Calculate the differences between neighbouring rows.
        d = np.diff(x, axis=0)
        # Calculate the covariance from those differences.
        cov = (d.T @ d) / (2.0 * (m - 1))
    # Invert the covariance matrix and keep its condition number.
    inv, cn = inverse(cov)
    # Calculate the T-squared value of every baseline row and store the result.
    res = T2Individual(m, p, mean, cov, cn, ucl1, ucl2, quad(x - mean, inv), cov_method)
    # Check whether new rows were given.
    if new is not None:
        # If so, check that they are a proper table of numbers.
        y = _matrix(new)
        # Check whether they have the same number of parameters.
        if y.shape[1] != p:
            # If not, stop with an error.
            raise BadArgument("new observations need the same number of parameters")
        # Calculate the T-squared value of each new row.
        res.t2_new = quad(y - mean, inv)
        # Calculate how much each parameter contributes to each new row.
        res.contributions_new = [t2_contributions(row - mean, cov, t2) for row, t2 in zip(y, res.t2_new)]
    # Return the result.
    return res


# Define the function that finds how much each parameter contributes to a T-squared value.
def t2_contributions(dev: np.ndarray, cov: np.ndarray, t2: float) -> list[float]:
    # Explain in a note how a contribution is defined.
    """d_j = T2 - T2_(j) where T2_(j) is recomputed without parameter j."""
    # Count the parameters.
    p = len(dev)
    # Check whether there is only one.
    if p == 1:
        # If so, the whole value belongs to that parameter.
        return [float(t2)]
    # Start an empty list of contributions.
    out = []
    # Loop over each parameter.
    for j in range(p):
        # List the other parameters.
        keep = [i for i in range(p) if i != j]
        # Take the covariance of those other parameters only.
        sub = cov[np.ix_(keep, keep)]
        # Start a try block because the inversion can fail.
        try:
            # Invert that smaller covariance matrix.
            inv, _ = inverse(sub)
        # Catch the singular matrix error.
        except PreconditionFailed:
            # If it happens, record a not-a-number contribution.
            out.append(float("nan"))
            # Skip to the next parameter.
            continue
        # The contribution is the full value minus the value without this parameter.
        out.append(float(t2 - quad(dev[keep][None, :], inv)[0]))
    # Return the contributions.
    return out


# ---------------------------------------------------------------- 13 Hotelling T2, subgroup means

# Mark the next class as a plain data holder.
@dataclass
# Define the result of the Hotelling T-squared calculation for subgroup means.
class T2Subgroups:
    # The number of baseline subgroups.
    m: int
    # The average subgroup size.
    n: float
    # The number of parameters.
    p: int
    # The second degrees of freedom of the F distribution.
    df2: int
    # The grand mean of each parameter.
    grand_mean: np.ndarray
    # The covariance matrix.
    cov: np.ndarray
    # The condition number of the matrix.
    cond_number: float
    # The upper limit for the baseline subgroups (Phase I).
    ucl_phase1: float
    # The upper limit for new subgroups (Phase II).
    ucl_phase2: float
    # The T-squared value of each baseline subgroup.
    t2_baseline: np.ndarray
    # Whether the limits are only approximate.
    approximate: bool
    # The T-squared value of each new subgroup, empty by default.
    t2_new: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # For each new subgroup, how much each parameter contributes, empty by default.
    contributions_new: list = field(default_factory=list)


# Define the function that calculates the two upper limits for subgroup means.
def t2_limits_subgroups(m: int, n: float, p: int, alpha: float = ALPHA) -> tuple[float, float, int]:
    # Explain in a note what is returned and when an error is raised.
    """(Phase I UCL, Phase II UCL, df2) with df2 = m n - m - p + 1; df2 <= 0 -> InsufficientData (422)."""
    # Calculate the second degrees of freedom.
    df2 = int(round(m * n - m - p + 1))
    # Check whether it is zero or negative.
    if df2 <= 0:
        # If so, stop with an insufficient data error.
        raise InsufficientData(m, m, f"m n - m - p + 1 = {df2} is not positive: more or larger baseline subgroups are required")
    # Look up the F value for the false alarm rate.
    q = stats.f.ppf(1 - alpha, p, df2)
    # Return the Phase I limit, the Phase II limit and the degrees of freedom.
    return (float(p * (m - 1) * (n - 1) / df2 * q), float(p * (m + 1) * (n - 1) / df2 * q), df2)


# Define the function that calculates Hotelling T-squared for subgroup means.
def hotelling_t2_subgroups_phase_ii(baseline_subgroups, new_subgroups=None, alpha: float = ALPHA, target=None) -> T2Subgroups:
    # Explain in a note the formula, the target option and what approximate means.
    """T2_k = n_k (xbar_k - xbarbar)' S^-1 (xbar_k - xbarbar), S the mean of the within-subgroup covariances (divisor n_k - 1), xbarbar the
    grand mean (a configured `target` vector replaces it: then the limit is approximate). Unequal subgroup sizes use n_k in the statistic and
    the mean n in the limit, and flag the result approximate. Each subgroup is an (n_k x p) array with n_k >= 2."""
    # Check that each baseline subgroup is a proper table of numbers.
    groups = [_matrix(g) for g in baseline_subgroups]
    # Check whether there are fewer than 2 subgroups.
    if len(groups) < 2:
        # If so, stop with an insufficient data error.
        raise InsufficientData(len(groups), 2)
    # Read the number of parameters.
    p = groups[0].shape[1]
    # Check whether any subgroup has a different number of parameters or fewer than 2 rows.
    if any(g.shape[1] != p or g.shape[0] < 2 for g in groups):
        # If so, stop with an error.
        raise BadArgument("every subgroup needs at least 2 observations of the same p parameters")
    # Count the subgroups.
    m = len(groups)
    # Collect the size of each subgroup.
    sizes = np.array([len(g) for g in groups], dtype=float)
    # Calculate the average subgroup size.
    nbar = float(sizes.mean())
    # Calculate the mean of each subgroup.
    means = np.array([g.mean(axis=0) for g in groups])
    # Use the mean of the means as the centre, or the given target.
    grand = means.mean(axis=0) if target is None else np.asarray(target, dtype="float64")
    # Calculate the average covariance within the subgroups.
    cov = sum(np.cov(g, rowvar=False, ddof=1).reshape(p, p) for g in groups) / m
    # Invert the covariance matrix and keep its condition number.
    inv, cn = inverse(cov)
    # Calculate the two upper limits.
    ucl1, ucl2, df2 = t2_limits_subgroups(m, nbar, p, alpha)
    # Build the result with the T-squared value of each baseline subgroup,
    res = T2Subgroups(m, nbar, p, df2, grand, cov, cn, ucl1, ucl2, sizes * quad(means - grand, inv),
                      # and whether it is approximate because sizes differ or a target was given.
                      bool(np.any(sizes != sizes[0]) or target is not None))
    # Check whether new subgroups were given.
    if new_subgroups is not None:
        # If so, check that they are proper tables of numbers.
        ng = [_matrix(g) for g in new_subgroups]
        # Calculate the mean of each new subgroup.
        nm = np.array([g.mean(axis=0) for g in ng]).reshape(-1, p)
        # Collect the size of each new subgroup.
        ns = np.array([len(g) for g in ng], dtype=float)
        # Calculate the T-squared value of each new subgroup.
        res.t2_new = ns * quad(nm - grand, inv)
        # Calculate how much each parameter contributes to each new subgroup.
        res.contributions_new = [t2_contributions(v - grand, cov, t / n) for v, t, n in zip(nm, res.t2_new, ns)]
        # Scale the contributions by each subgroup size.
        res.contributions_new = [[c * n for c in cs] for cs, n in zip(res.contributions_new, ns)]
        # Mark the result approximate if any new subgroup has a different size.
        res.approximate = res.approximate or bool(np.any(ns != nbar))
    # Return the result.
    return res


# ---------------------------------------------------------------- 14 MEWMA

# Mark the next class as a plain data holder.
@dataclass
# Define the result of the MEWMA chart.
class MewmaResult:
    # The smoothed values.
    z: np.ndarray
    # The T-squared value at each point.
    t2: np.ndarray
    # Whether each point signals.
    signal: np.ndarray
    # The number of parameters.
    p: int
    # The smoothing weight lambda.
    lam: float
    # The limit H.
    H: float
    # The in-control run length the limit was designed for.
    arl0: int
    # Where the limit came from: given or the table.
    h_source: str


# Define a helper that looks up a limit in a table of designs.
def design_limit(table: dict, key: tuple, name: str) -> float:
    # Check whether the design is not in the table.
    if key not in table:
        # If so, stop with an error saying a simulation is needed,
        raise PreconditionFailed("NO_DESIGN_LIMIT", f"No {name} is available for (p, parameter, ARL0) = {key}; it needs the simulation job. "
                                 # and that a chi-square limit is never used instead.
                                 "A chi-square limit is never substituted.")
    # Return the limit from the table.
    return table[key]


# Define the MEWMA function, a chart that smooths several measurements together.
def mewma(x, mu0, cov, lam: float, arl0: int = 200, restarts=(), H: float | None = None) -> MewmaResult:
    # Explain in a note the formulas and what restarts do.
    """Z_i = lam (x_i - mu0) + (1 - lam) Z_{i-1}, Z_0 = 0; T2_i = Z_i' Sigma_Zi^-1 Z_i with Sigma_Zi = lam/(2-lam) [1 - (1-lam)^(2i)] Sigma.
    Signal when T2_i > H (table value for (p, lam, ARL0) unless H is given). `restarts` are row indices at which Z and i are reset to 0
    (a recorded corrective action). lam outside (0, 1] -> ValueError (400); unlisted design -> NO_DESIGN_LIMIT (409); singular Sigma -> 409."""
    # Check whether lambda is not a number in the range above 0 up to 1.
    if isinstance(lam, bool) or not (0.0 < lam <= 1.0):
        # If so, stop with an error.
        raise BadArgument("lambda must be in (0, 1]")
    # Check that the observations are a proper table of numbers.
    a = _matrix(x)
    # Read the number of parameters.
    p = a.shape[1]
    # Invert the covariance matrix.
    inv, _ = inverse(np.asarray(cov, dtype="float64"))
    # Say that the limit was given.
    src = "given"
    # Check whether no limit was given.
    if H is None:
        # If so, look it up in the table.
        H, src = design_limit(MEWMA_H, (p, round(lam, 10), arl0), "MEWMA limit H"), "table"
    # Turn the target mean into a list of numbers.
    mu0 = np.asarray(mu0, dtype="float64")
    # Start the smoothed values at zero and the count at zero.
    z, i = np.zeros(p), 0
    # Collect the rows where the chart restarts.
    rs = set(int(r) for r in restarts)
    # Start empty lists for the smoothed values and the T-squared values.
    zs, t2 = [], []
    # Loop over each observation with its row number.
    for row, xi in enumerate(a):
        # Check whether the chart restarts at this row.
        if row in rs:
            # If so, set the smoothed values and the count back to zero.
            z, i = np.zeros(p), 0
        # Add one to the count.
        i += 1
        # Update the smoothed values from the new observation.
        z = lam * (xi - mu0) + (1 - lam) * z
        # Calculate the scaling factor for the covariance at this count.
        c = lam / (2 - lam) * (1 - (1 - lam) ** (2 * i))
        # Keep a copy of the smoothed values.
        zs.append(z.copy())
        # Calculate and keep the T-squared value.
        t2.append(float(z @ inv @ z / c))
    # Turn the T-squared values into a list.
    t2 = np.array(t2)
    # Return the result, with a signal wherever T-squared is above the limit.
    return MewmaResult(np.array(zs), t2, t2 > H, p, lam, float(H), arl0, src)


# ---------------------------------------------------------------- 15 MCUSUM (Crosier)

# Mark the next class as a plain data holder.
@dataclass
# Define the result of the MCUSUM chart.
class McusumResult:
    # The distance measure C at each point.
    c: np.ndarray
    # The cumulative sums.
    s: np.ndarray
    # The statistic Y compared with the limit.
    y: np.ndarray
    # Whether each point signals.
    signal: np.ndarray
    # The number of parameters.
    p: int
    # The reference value k.
    k: float
    # The limit h.
    h: float
    # The in-control run length the limit was designed for.
    arl0: int
    # The estimated direction of the shift, or None.
    direction_estimate: list | None


# Define Crosier's MCUSUM function, a cumulative sum chart for several measurements.
def mcusum_crosier(x, mu, cov, k: float = 0.5, arl0: int = 200, restarts=(), h: float | None = None) -> McusumResult:
    # Explain in a note the formulas and the errors that can be raised.
    """C_i = sqrt((S_{i-1} + x_i - mu)' Sigma^-1 (S_{i-1} + x_i - mu)); S_i = 0 when C_i <= k, else (S_{i-1} + x_i - mu)(1 - k/C_i);
    Y_i = sqrt(S_i' Sigma^-1 S_i) = max(0, C_i - k); signal when Y_i > h. k <= 0 -> ValueError (400); unlisted (p, k, ARL0) -> 409;
    singular Sigma -> 409. direction_estimate = S at the first signal, normalised to unit length (None without a signal)."""
    # Check whether k is not above zero.
    if isinstance(k, bool) or not k > 0:
        # If so, stop with an error.
        raise BadArgument("k must be above 0")
    # Check that the observations are a proper table of numbers.
    a = _matrix(x)
    # Read the number of parameters.
    p = a.shape[1]
    # Invert the covariance matrix.
    inv, _ = inverse(np.asarray(cov, dtype="float64"))
    # Check whether no limit was given.
    if h is None:
        # If so, look it up in the table.
        h = design_limit(MCUSUM_H, (p, round(k, 10), arl0), "MCUSUM limit h")
    # Turn the target mean into a list of numbers.
    mu = np.asarray(mu, dtype="float64")
    # Start the cumulative sums at zero.
    s = np.zeros(p)
    # Collect the rows where the chart restarts.
    rs = set(int(r) for r in restarts)
    # Start empty lists for C, the sums and Y.
    cs, ss, ys = [], [], []
    # Loop over each observation with its row number.
    for row, xi in enumerate(a):
        # Check whether the chart restarts at this row.
        if row in rs:
            # If so, set the cumulative sums back to zero.
            s = np.zeros(p)
        # Add the new observation to the sums, relative to the target.
        v = s + xi - mu
        # Calculate the distance C.
        c = math.sqrt(max(float(v @ inv @ v), 0.0))
        # Reset the sums to zero when C is at most k, otherwise shrink them.
        s = np.zeros(p) if c <= k else v * (1 - k / c)             # c = 0 is <= k: no 0/0
        # Keep C.
        cs.append(c)
        # Keep a copy of the sums.
        ss.append(s.copy())
        # Calculate and keep Y.
        ys.append(math.sqrt(max(float(s @ inv @ s), 0.0)))
    # Turn the Y values into a list.
    y = np.array(ys)
    # Mark the points where Y is above the limit.
    sig = y > h
    # Start with no direction.
    d = None
    # Check whether there is any signal.
    if sig.any():
        # If so, take the sums at the first signal.
        v = ss[int(np.argmax(sig))]
        # Calculate their length.
        n = np.linalg.norm(v)
        # Turn them into a direction of length one, if possible.
        d = (v / n).tolist() if n > 0 else None
    # Return the result.
    return McusumResult(np.array(cs), np.array(ss), y, sig, p, float(k), float(h), arl0, d)


# ---------------------------------------------------------------- 16 PCA T2 and SPE

# Mark the next class as a plain data holder.
@dataclass
# Define a fitted principal component model.
class PcaModel:
    # The number of baseline rows.
    m: int
    # The number of parameters.
    p: int
    # The number of components kept.
    a: int
    # The mean of each parameter.
    mean: np.ndarray
    # The scale of each parameter, ones for covariance PCA.
    scale: np.ndarray                  # 1s for covariance PCA
    # The scaling method used.
    scaling: str
    # The eigenvalues, the variance of each component.
    eigenvalues: np.ndarray
    # The loadings, one column per component with a fixed sign.
    loadings: np.ndarray               # p x p, columns = components, deterministic sign
    # The share of variance each component explains.
    explained_variance: list
    # The upper limit for T-squared.
    t2_ucl: float | None
    # The upper limit for the residual error, none when all components are kept.
    spe_ucl: float | None              # None when A = p (no residual space)
    # The parameters dropped because they did not vary.
    excluded: list = field(default_factory=list)     # indices of zero-variance parameters dropped before scaling


# Define the function that builds the model from the mean and covariance.
def pca_model_from_moments(mean, cov, m: int, scaling: str = "correlation", a: int | None = None, var_target: float = 0.90,
                           # This input sets the false alarm rate.
                           alpha: float = ALPHA) -> PcaModel:
    # Explain in a note how the components and limits are chosen.
    """Eigen-decomposition of the baseline correlation ('correlation', variables scaled to unit variance) or covariance matrix.
    A = the given count, else the smallest number of components with cumulative variance >= var_target. Component sign: the largest
    absolute loading is made positive. T2 UCL = A (m-1)(m+1)/(m (m-A)) F(1-a; A, m-A); SPE UCL = g chi2(1-a; h), g = th2/th1, h = th1^2/th2,
    th_k = sum of lambda^k over the residual components (None when A = p)."""
    # Turn the covariance into a table of numbers.
    cov = np.asarray(cov, dtype="float64")
    # Turn the mean into a list of numbers.
    mean = np.asarray(mean, dtype="float64")
    # Count the parameters.
    p = len(mean)
    # Check whether the scaling is not one of the two allowed.
    if scaling not in ("correlation", "covariance"):
        # If so, stop with an error.
        raise BadArgument("scaling must be 'correlation' or 'covariance'")
    # Take the standard deviation of each parameter.
    sd = np.sqrt(np.diag(cov))
    # Use it as the scale for correlation, or ones for covariance.
    scale = sd if scaling == "correlation" else np.ones(p)
    # Scale the matrix.
    mat = cov / np.outer(scale, scale)
    # Calculate its eigenvalues and eigenvectors.
    vals, vecs = np.linalg.eigh(mat)
    # Sort them from largest to smallest.
    order = np.argsort(vals)[::-1]
    # Keep the eigenvalues at zero or above, in that order.
    vals, vecs = np.clip(vals[order], 0.0, None), vecs[:, order]
    # Loop over each component.
    for j in range(p):
        # Check whether its largest loading is negative.
        if vecs[np.argmax(np.abs(vecs[:, j])), j] < 0:
            # If so, flip the sign so the result is the same every time.
            vecs[:, j] = -vecs[:, j]
    # Calculate the cumulative share of variance.
    cum = np.cumsum(vals) / vals.sum()
    # Check whether the number of components was not given.
    if a is None:
        # If so, choose the smallest number that reaches the variance target.
        a = int(np.searchsorted(cum, var_target - 1e-12) + 1)
    # Check that the number of components is allowed.
    if not 1 <= a <= p:
        # If not, stop with an error.
        raise BadArgument("a must be between 1 and p")
    # Check that there are more rows than components.
    if m - a <= 0:
        # If not, stop with an insufficient data error.
        raise InsufficientData(m, a + 1)
    # Calculate the upper limit for T-squared.
    t2_ucl = float(a * (m - 1) * (m + 1) / (m * (m - a)) * stats.f.ppf(1 - alpha, a, m - a))
    # Start with no residual limit.
    spe_ucl = None
    # Check whether some components were left out.
    if a < p:
        # If so, add up the leftover eigenvalues and their squares.
        th1, th2 = float(np.sum(vals[a:])), float(np.sum(vals[a:] ** 2))
        # Check whether there is any leftover variance.
        if th2 > 0:
            # If so, calculate the residual limit.
            spe_ucl = float(th2 / th1 * stats.chi2.ppf(1 - alpha, th1 ** 2 / th2))
    # Return the fitted model.
    return PcaModel(m, p, a, mean, scale, scaling, vals, vecs, (vals / vals.sum()).tolist(), t2_ucl, spe_ucl)


# Define the function that fits the model and scores new rows.
def pca_charts_t2_and_spe(baseline, new=None, scaling: str = "correlation", a: int | None = None, var_target: float = 0.90,
                          # This input sets the false alarm rate.
                          alpha: float = ALPHA):
    # Explain in a note what is fitted and returned.
    """Fit on the (m x p) baseline (zero-variance parameters are excluded first and listed in model.excluded) and optionally score `new`
    rows (same p columns). Returns (model, scores) with scores = dict of arrays t2, spe, scores and spe_contrib (None without new rows)."""
    # Check that the baseline is a proper table of numbers.
    x = _matrix(baseline)
    # Take the standard deviation of each parameter.
    sd = x.std(axis=0, ddof=1) if len(x) > 1 else np.zeros(x.shape[1])
    # Keep the parameters that vary.
    keep = [j for j in range(x.shape[1]) if sd[j] > 0]
    # List the parameters that do not vary.
    excluded = [j for j in range(x.shape[1]) if j not in keep]
    # Check whether no parameter varies.
    if len(keep) == 0:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1, "every parameter has zero variance")
    # Keep only the varying parameters.
    xk = x[:, keep]
    # Fit the model from their mean and covariance.
    model = pca_model_from_moments(xk.mean(axis=0), np.cov(xk, rowvar=False, ddof=1).reshape(len(keep), len(keep)), len(x),
                                   # Pass the scaling, number of components, variance target and false alarm rate.
                                   scaling, a, var_target, alpha)
    # Record which parameters were dropped.
    model.excluded = excluded
    # Record which parameters were kept.
    model.kept = keep
    # Check whether there are no new rows.
    if new is None:
        # If so, return the model without scores.
        return model, None
    # Take the new rows for the kept parameters only.
    y = _matrix(new)[:, keep]
    # Return the model and the scores of the new rows.
    return model, pca_score(model, y)


# Define the function that scores new rows with a fitted model.
def pca_score(model: PcaModel, y) -> dict:
    # Centre and scale the rows.
    z = (np.atleast_2d(y) - model.mean) / model.scale
    # Take the loadings of the kept components.
    pa = model.loadings[:, : model.a]
    # Calculate the component scores.
    t = z @ pa
    # Calculate the T-squared value of each row.
    t2 = np.sum(t ** 2 / model.eigenvalues[: model.a], axis=1)
    # Calculate what is left after removing the component part.
    resid = z - t @ pa.T
    # Return T-squared, the residual error, the scores and the contribution of each parameter.
    return {"t2": t2, "spe": np.sum(resid ** 2, axis=1), "scores": t, "spe_contrib": resid ** 2}


# ---------------------------------------------------------------- 17 generalized variance

# Mark the next class as a plain data holder.
@dataclass
# Define the limits of the generalized variance chart.
class GvLimits:
    # The number of parameters.
    p: int
    # The subgroup size.
    n: int
    # The first constant b1.
    b1: float
    # The second constant b2.
    b2: float
    # The determinant of the true covariance matrix.
    det_sigma: float
    # The centre line.
    cl: float
    # The upper control limit.
    ucl: float
    # The lower control limit.
    lcl: float
    # Whether the lower limit was raised to zero.
    lcl_is_clamped: bool
    # The form of the limits.
    form: str
    # Whether the limits are only approximate.
    approximate: bool = False          # the 3-sigma form is approximate: |S| is highly skewed (the probability form exists for p = 2)


# Define a helper that calculates the determinant safely.
def _det(c: np.ndarray) -> float:
    # Explain in a note why logs are used.
    """|S| through slogdet (sign * exp(logdet)): no overflow or underflow in the intermediate products, 0 for a singular matrix."""
    # Calculate the sign and the log of the determinant.
    sign, logdet = np.linalg.slogdet(c)
    # Return the determinant, or 0 for a singular matrix.
    return float(sign * math.exp(logdet)) if sign > 0 and math.isfinite(logdet) else 0.0


# Define the function that calculates the constants b1 and b2.
def gv_constants(n: int, p: int) -> tuple[float, float]:
    # Check whether the subgroup size is not larger than the number of parameters.
    if n <= p:
        # If so, stop with an error.
        raise BadArgument("the subgroup size n must exceed p (otherwise |S| = 0 identically)")
    # Define a small product used in both constants.
    pr = lambda off: math.prod(n - i + off for i in range(1, p + 1))
    # Return b1 and b2.
    return (n - 1) ** (-p) * pr(0), (n - 1) ** (-2 * p) * pr(0) * (pr(2) - pr(0))


# Define the function that calculates the limits of the generalized variance chart.
def gv_limits(det_sigma: float, n: int, p: int, form: str = "three_sigma", alpha: float = ALPHA) -> GvLimits:
    # Explain in a note the formulas for each form.
    """CL = b1 |Sigma|, UCL = |Sigma| (b1 + 3 sqrt(b2)), LCL = max(0, |Sigma| (b1 - 3 sqrt(b2))). form 'probability' (p = 2 only): from
    2 (n-1) |S|^(1/2) / |Sigma|^(1/2) ~ chi2(2n - 4): |S| = |Sigma| (chi2_q / (2 (n-1)))^2 at q = alpha/2 and 1 - alpha/2."""
    # Calculate the constants.
    b1, b2 = gv_constants(n, p)
    # Check whether the 3-sigma form was chosen.
    if form == "three_sigma":
        # Calculate the raw lower limit.
        raw = det_sigma * (b1 - 3 * math.sqrt(b2))
        # Return the limits with the lower limit raised to zero when negative.
        return GvLimits(p, n, b1, b2, det_sigma, b1 * det_sigma, det_sigma * (b1 + 3 * math.sqrt(b2)), max(0.0, raw), raw < 0, form, True)
    # Check whether the form is not the probability form or there are not 2 parameters.
    if form != "probability" or p != 2:
        # If so, stop with an error.
        raise BadArgument("the probability form exists for p = 2 only")
    # Define the function that gives the limit at a probability.
    f = lambda q: det_sigma * (stats.chi2.ppf(q, 2 * n - 4) / (2 * (n - 1))) ** 2
    # Return the limits from the chi-square distribution.
    return GvLimits(p, n, b1, b2, det_sigma, b1 * det_sigma, float(f(1 - alpha / 2)), float(f(alpha / 2)), False, form)


# Mark the next class as a plain data holder.
@dataclass
# Define the result of the generalized variance chart.
class GvChart:
    # The determinant of each subgroup.
    det_s: np.ndarray
    # The limits.
    limits: GvLimits
    # Whether no subgroup is beyond the limits.
    in_control: bool


# Define the function that builds the generalized variance chart.
def generalized_variance_chart(subgroups, form: str = "three_sigma", alpha: float = ALPHA, det_sigma: float | None = None) -> GvChart:
    # Explain in a note what is plotted and how the true determinant is found.
    """Plot |S_k| per subgroup (divisor n_k - 1). |Sigma| is |S_bar| / b1 from the pooled covariance of the subgroups unless given. Needs a
    common n > p (ValueError -> 400); |S_bar| = 0 -> 409 SINGULAR_COVARIANCE. in_control: no |S_k| beyond the limits."""
    # Check that each subgroup is a proper table of numbers.
    groups = [_matrix(g) for g in subgroups]
    # Check whether there are no subgroups.
    if not groups:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Read the number of parameters and the subgroup size.
    p, n = groups[0].shape[1], len(groups[0])
    # Check whether any subgroup has a different size.
    if any(len(g) != n for g in groups):
        # If so, stop with an error.
        raise BadArgument("generalized variance needs subgroups of equal size")
    # Calculate the first constant.
    b1, _ = gv_constants(n, p)
    # Calculate the covariance of each subgroup.
    covs = [np.cov(g, rowvar=False, ddof=1).reshape(p, p) for g in groups]
    # Calculate the determinant of each.
    det_s = np.array([_det(c) for c in covs])
    # Check whether the true determinant was not given.
    if det_sigma is None:
        # Calculate the determinant of the average covariance.
        sbar = _det(sum(covs) / len(covs))
        # Check whether it is zero or the matrix is badly conditioned.
        if not sbar > 0 or cond_number(sum(covs) / len(covs)) > MAX_COND:
            # If so, stop with an error because the parameters are collinear.
            raise singular("|S_bar| is 0: the parameters are collinear")
        # Estimate the true determinant.
        det_sigma = sbar / b1
    # Calculate the limits.
    lim = gv_limits(det_sigma, n, p, form, alpha)
    # Return the chart with whether every subgroup is within the limits.
    return GvChart(det_s, lim, bool(np.all((det_s <= lim.ucl) & (det_s >= lim.lcl))))


# ---------------------------------------------------------------- 18 Mahalanobis

# Mark the next class as a plain data holder.
@dataclass
# Define one point of the Mahalanobis distance result.
class MahalanobisPoint:
    # The squared distance.
    d2: float
    # Whether the point belongs to the reference rows.
    in_reference: bool
    # The cut-off used.
    cutoff: float
    # The type of cut-off.
    cutoff_type: str
    # Whether the point is an outlier.
    is_outlier: bool


# Define the function that calculates the Mahalanobis distance of rows.
def mahalanobis_distance(reference, score=None, alpha: float = ALPHA, cutoff: str = "auto") -> tuple[dict, list[MahalanobisPoint]]:
    # Explain in a note the cut-offs and the errors.
    """D2 = (x - mu)' S^-1 (x - mu) from the m reference rows (divisor m - 1). Cut-off: reference rows 'beta' ((m-1)^2/m Beta(1-a; p/2,
    (m-p-1)/2)), new rows 'f' ([p (m+1)(m-1)/(m (m-p))] F(1-a; p, m-p)); cutoff='chi2' uses chi2(1-a; p) for all rows (valid only for known
    mu / Sigma or very large m). Outlier = D2 above the cut-off. m <= p + 1 -> 422, singular S -> 409. Returns (moments, points); the points
    are the reference rows followed by the score rows."""
    # Check that the reference rows are a proper table of numbers.
    r = _matrix(reference)
    # Read the number of rows and parameters.
    m, p = r.shape
    # Check whether there are too few rows.
    if m <= p + 1:
        # If so, stop with an insufficient data error.
        raise InsufficientData(m, p + 2)
    # Check whether the cut-off option is not valid.
    if cutoff not in ("auto", "chi2"):
        # If so, stop with an error.
        raise BadArgument("cutoff must be 'auto' or 'chi2'")
    # Calculate the mean of the reference rows.
    mean = r.mean(axis=0)
    # Calculate their covariance.
    cov = np.cov(r, rowvar=False, ddof=1).reshape(p, p)
    # Invert it.
    inv, cn = inverse(cov)
    # Calculate the two exact cut-offs.
    ucl1, ucl2 = t2_limits_individual(m, p, alpha)
    # Calculate the chi-square cut-off.
    chi = float(stats.chi2.ppf(1 - alpha, p))
    # Mark all reference rows as reference.
    rows = [(row, True) for row in r]
    # Check whether rows to score were given.
    if score is not None:
        # If so, check that they are a proper table of numbers.
        s = _matrix(score)
        # Check whether they have the same number of parameters.
        if s.shape[1] != p:
            # If not, stop with an error.
            raise BadArgument("score rows need the same number of parameters")
        # Add the rows to score after the reference rows.
        rows += [(row, False) for row in s]
    # Start an empty list of points.
    pts = []
    # Loop over each row.
    for row, inref in rows:
        # Calculate its squared distance.
        d2 = float(quad((row - mean)[None, :], inv)[0])
        # Choose the cut-off that applies.
        c, t = (chi, "chi2") if cutoff == "chi2" else ((ucl1, "beta") if inref else (ucl2, "f"))
        # Add the point with its cut-off and whether it is an outlier.
        pts.append(MahalanobisPoint(d2, inref, float(c), t, d2 > c))
    # Check whether any parameter looks non-normal.
    normality = bool(m <= 5000 and any(stats.shapiro(r[:, j]).pvalue < 0.05 for j in range(p)))
    # Return the summary numbers and any warning,
    return {"m": m, "p": p, "mean": mean, "cov": cov, "cond_number": cn, "normality_warning": normality,
            # and the points.
            "warnings": ["APPROXIMATE_CUTOFF_NON_NORMAL"] if normality else []}, pts


# ---------------------------------------------------------------- 19 multivariate capability

# Mark the next class as a plain data holder.
@dataclass
# Define the result of the multivariate capability calculation.
class McpResult:
    # The number of rows.
    m: int
    # The number of parameters.
    p: int
    # The MCp index, or None.
    mcp: float | None
    # The MCpm index, or None.
    mcpm: float | None
    # The expected parts per million out of specification.
    expected_ppm_joint: float
    # The per-parameter values.
    per_param: list
    # The method used.
    method: str
    # Whether the data looks non-normal.
    normality_warning: bool
    # The warnings.
    warnings: list


# Define the function that calculates multivariate capability.
def multivariate_capability_mcp(x, lsl, usl, target=None) -> McpResult:
    # Explain in a note the formulas and the errors.
    """MCp = prod_j (T_j / 2) / (c^(p/2) |S|^(1/2)), c = chi2(0.9973; p), T_j = USL_j - LSL_j (Taam, Subbaiah, Liddy: inscribed ellipsoid
    over the 99.73 % process ellipsoid); MCpm = MCp / sqrt(1 + (xbar - T)' S^-1 (xbar - T)), T the target (default the spec midpoints). S is the
    overall sample covariance. expected_ppm_joint = 1e6 x (1 - P(all parameters in the rectangle)) under the fitted multivariate normal. A one-sided
    specification on any parameter leaves MCp and MCpm None (warning MCP_UNDEFINED_ONE_SIDED) but still reports the joint PPM and the Pp / Ppk
    of the sides that exist. Singular S -> 409; m <= p + 1 -> 422."""
    # Check that the readings are a proper table of numbers.
    a = _matrix(x)
    # Read the number of rows and parameters.
    m, p = a.shape
    # Check whether there are too few rows.
    if m <= p + 1:
        # If so, stop with an insufficient data error.
        raise InsufficientData(m, p + 2)
    # Turn the lower limits into numbers or None.
    lo = [None if v is None else float(v) for v in lsl]
    # Turn the upper limits into numbers or None.
    hi = [None if v is None else float(v) for v in usl]
    # Check that there is one limit entry per parameter.
    if len(lo) != p or len(hi) != p:
        # If not, stop with an error.
        raise BadArgument("lsl and usl need one entry per parameter")
    # Check whether any upper limit is not above its lower limit.
    if any(l is not None and h is not None and not h > l for l, h in zip(lo, hi)):
        # If so, stop with an error.
        raise BadArgument("every USL must exceed its LSL")
    # Check whether any parameter has no limit at all.
    if any(l is None and h is None for l, h in zip(lo, hi)):
        # If so, stop with an error.
        raise BadArgument("every parameter needs at least one specification limit")
    # Calculate the mean of each parameter.
    mean = a.mean(axis=0)
    # Calculate the covariance.
    cov = np.cov(a, rowvar=False, ddof=1).reshape(p, p)
    # Invert it.
    inv, _ = inverse(cov)
    # Take the standard deviation of each parameter.
    sd = np.sqrt(np.diag(cov))
    # Start an empty list of per-parameter results.
    per = []
    # Loop over each parameter.
    for j in range(p):
        # Calculate Pp when both limits exist.
        pp = (hi[j] - lo[j]) / (6 * sd[j]) if lo[j] is not None and hi[j] is not None else None
        # Calculate the distance to each existing limit in 3 standard deviations.
        sides = ([(hi[j] - mean[j]) / (3 * sd[j])] if hi[j] is not None else []) + ([(mean[j] - lo[j]) / (3 * sd[j])] if lo[j] is not None else [])
        # Add the parameter's Pp and Ppk.
        per.append({"index": j, "pp": pp, "ppk": min(sides)})
    # Build the fitted multivariate normal distribution.
    mvn = stats.multivariate_normal(mean, cov, allow_singular=False)
    # Build the lower limits, using minus infinity for missing ones.
    lower = np.array([-np.inf if v is None else v for v in lo])
    # Build the upper limits, using infinity for missing ones.
    upper = np.array([np.inf if v is None else v for v in hi])
    # Calculate the chance of being inside all the limits.
    inside = float(mvn.cdf(upper, lower_limit=lower)) if p > 1 else float(stats.norm.cdf(upper[0], mean[0], sd[0]) - stats.norm.cdf(lower[0], mean[0], sd[0]))
    # Convert it to parts per million outside, kept between 0 and 1 million.
    ppm = 1e6 * min(1.0, max(0.0, 1.0 - inside))
    # Start the warnings and the two indices as empty.
    warns, mcp, mcpm = [], None, None
    # Check whether any parameter has only one limit.
    if any(l is None or h is None for l, h in zip(lo, hi)):
        # If so, add a warning that the indices are not defined.
        warns.append("MCP_UNDEFINED_ONE_SIDED")
    # Otherwise, calculate the indices.
    else:
        # Calculate the chi-square value for 99.73 percent.
        c = float(stats.chi2.ppf(0.9973, p))
        # Calculate the sign and log of the determinant.
        sign, logdet = np.linalg.slogdet(cov)
        # Calculate the log of MCp, which avoids overflow for many parameters.
        log_mcp = sum(math.log((h - l) / 2) for l, h in zip(lo, hi)) - (p / 2) * math.log(c) - 0.5 * logdet     # logs / lgamma-style: no overflow for large p
        # Calculate MCp.
        mcp = float(math.exp(log_mcp))
        # Use the middle of the limits as the target, or the given target.
        t = np.array([(l + h) / 2 for l, h in zip(lo, hi)]) if target is None else np.asarray(target, dtype="float64")
        # Calculate MCpm.
        mcpm = float(mcp / math.sqrt(1 + float(quad((mean - t)[None, :], inv)[0])))
    # Check whether any parameter looks non-normal.
    normal = bool(m <= 5000 and any(stats.shapiro(a[:, j]).pvalue < 0.05 for j in range(p)))
    # Return the result.
    return McpResult(m, p, mcp, mcpm, ppm, per, "taam_ellipsoid", normal, warns)


# Define the function that holds back T-squared signals until the spread chart is in control.
def check_generalized_variance_first(gv_in_control: bool, t2_signals: list) -> dict:
    # Explain in a note why the spread chart is read first.
    """The T2 chart (centre) is read only while the generalized variance chart (spread) is in control: otherwise its signals are held back and the
    interpretation is blocked, as for X-bar and R."""
    # Return whether the spread chart is in control, whether interpretation is blocked, and the signals only when it is in control.
    return {"spread_chart_in_control": bool(gv_in_control), "interpretation_blocked": not gv_in_control, "t2_signals": list(t2_signals) if gv_in_control else []}

