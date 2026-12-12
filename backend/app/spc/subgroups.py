"""Subgrouping of a time-ordered stream of single readings. Pure, synchronous, no I/O, no clock.

sequential_subgroups(): when the source system did not record subgroups, cut the stream into consecutive subgroups of
fixed size n: k = floor(N / n) complete subgroups, subgroup j (1-based) holds readings (j-1)n+1 .. jn, and the
leftover N - k n readings (the NEWEST ones) are not used but always reported. One stream per call (the caller filters
machine and product). A break event (changeover, tool change) between two consecutive readings splits the stream into
segments; a subgroup never spans a break, the partial subgroup at the end of a segment that is cut by a break is
discarded and counted. Only the remainder of the LAST segment is the leftover.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import numpy as np
import pandas as pd

from app.errors import BadArgument, InsufficientData, ZeroVariance
from app.spc import constants
from app.spc.sigma import estimate_sigma
from app.spc.basic_stats import pooled_standard_deviation

# Event types that break subgrouping (compared after normalise_event_type). Editable in one place.
BREAK_EVENT_TYPES = frozenset({"changeover", "tool_change"})


def normalise_event_type(event_type) -> str:
    """'Tool change', 'TOOL-CHANGE' and 'tool_change' all become 'tool_change'."""
    return "_".join(str(event_type or "").strip().casefold().replace("-", " ").replace("_", " ").split())


def is_break_event(event_type) -> bool:
    return normalise_event_type(event_type) in BREAK_EVENT_TYPES


@dataclass(frozen=True)
class Subgroup:
    key: int                 # 1-based number, running across segments
    start_at: datetime
    end_at: datetime
    values: list[float]


@dataclass(frozen=True)
class SubgroupsResult:
    subgroup_size: int
    source: str                              # 'derived' | 'recorded'
    k: int
    n_readings: int
    n_leftover: int
    leftover_measurement_ids: list[int]
    subgroups: list[Subgroup]
    n_partial_discarded: int                 # partial subgroups dropped because a break cut them
    n_readings_discarded: int                # the readings in those partial subgroups
    n_discarded: int = 0                     # same as n_partial_discarded (the guardrail's name)
    above_constants_table: bool = False      # n > 25: no tabulated d2 / D3 / D4; use the S-based sigma


def _ts(t) -> datetime:
    return pd.Timestamp(t).to_pydatetime()


def sequential_subgroups(measurement_ids: Sequence[int], times, values, n: int, break_times=()) -> SubgroupsResult:
    """Inputs are parallel sequences in time order (ties already ordered by MEASUREMENT_ID).
    A break at time b separates consecutive readings t_i and t_(i+1) when t_i < b <= t_(i+1).
    n < 2 raises ValueError (a single reading is not a subgroup: use I-MR). k = 0 raises
    InsufficientData(longest unbroken run of readings, n)."""
    if isinstance(n, bool) or int(n) != n or n < 2:
        raise ValueError("n must be an integer >= 2 (a single reading is not a subgroup: use the individuals chart)")
    n = int(n)
    x = np.asarray(values, dtype="float64")
    ids = [int(i) for i in measurement_ids]
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    if not (len(x) == len(ids) == len(t)):
        raise ValueError("measurement_ids, times and values must have the same length")
    order = np.lexsort((np.asarray(ids), t.to_numpy(dtype="datetime64[ns]")))       # time, ties by MEASUREMENT_ID: input order is never trusted
    if not np.array_equal(order, np.arange(len(order))):
        x, ids, t = x[order], [ids[i] for i in order], t.iloc[order].reset_index(drop=True)
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    total = len(x)

    breaks = np.sort(pd.to_datetime(pd.Series(list(break_times))).to_numpy()) if len(list(break_times)) else np.array([], dtype="datetime64[ns]")
    segment = np.searchsorted(breaks, t.to_numpy(dtype="datetime64[ns]"), side="right") if len(breaks) else np.zeros(total, dtype=int)

    # contiguous runs of equal segment id, in time order
    runs: list[tuple[int, int]] = []
    start = 0
    for i in range(1, total + 1):
        if i == total or segment[i] != segment[start]:
            runs.append((start, i))
            start = i
    longest = max((b - a for a, b in runs), default=0)

    subgroups: list[Subgroup] = []
    discarded_partials = discarded_readings = 0
    leftover_ids: list[int] = []
    for r, (a, b) in enumerate(runs):
        length = b - a
        complete = length // n
        for j in range(complete):
            lo = a + j * n
            subgroups.append(Subgroup(len(subgroups) + 1, _ts(t.iloc[lo]), _ts(t.iloc[lo + n - 1]),
                                      [float(v) for v in x[lo:lo + n]]))
        rest_from = a + complete * n
        if rest_from < b:
            if r == len(runs) - 1:
                leftover_ids = ids[rest_from:b]                 # newest readings: reported, never silently dropped
            else:
                discarded_partials += 1
                discarded_readings += b - rest_from
    if not subgroups:
        raise InsufficientData(longest, n)
    return SubgroupsResult(n, "derived", len(subgroups), total, len(leftover_ids), leftover_ids, subgroups,
                           discarded_partials, discarded_readings, discarded_partials, n > constants.N_MAX)


def recorded_subgroups(measurement_ids: Sequence[int], times, values, keys) -> SubgroupsResult:
    """Subgroups the source system recorded: readings grouped by their SUBGROUP_ID in order of first appearance, numbered
    1..k. subgroup_size is the most common recorded size (the smallest if tied). Readings without a recorded id are
    reported as leftover. Breaks do not apply."""
    x = np.asarray(values, dtype="float64")
    ids = [int(i) for i in measurement_ids]
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    k = pd.Series(list(keys), dtype=object)
    if not (len(x) == len(ids) == len(t) == len(k)):
        raise ValueError("measurement_ids, times, values and keys must have the same length")
    groups = list(pd.Series(range(len(x))).groupby(k, sort=False).groups.values())
    if not groups:
        raise InsufficientData(0, 1)
    subgroups = [Subgroup(j, _ts(t.iloc[idx[0]]), _ts(t.iloc[idx[-1]]), [float(v) for v in x[np.asarray(idx)]])
                 for j, idx in enumerate(groups, start=1)]
    sizes, counts = np.unique([len(g) for g in groups], return_counts=True)
    size = int(sizes[counts == counts.max()].min())
    unassigned = [ids[i] for i in range(len(x)) if k.iloc[i] is None or (not isinstance(k.iloc[i], str) and pd.isna(k.iloc[i]))]
    return SubgroupsResult(size, "recorded", len(subgroups), len(x), len(unassigned), unassigned, subgroups, 0, 0)


@dataclass(frozen=True)
class SubgroupStatPoint:
    subgroup_id: int                 # 1-based number in order of first appearance
    t: datetime                      # time of the subgroup's last reading
    n: int
    xbar: float
    r: float | None                  # null when n = 1
    s: float | None                  # null when n = 1
    median: float
    hollow: bool = False             # shorter than the usual subgroup (a single reading or missing parts): plotted hollow
    range_not_recommended: bool = False   # n > 10: the range loses efficiency, use S


@dataclass(frozen=True)
class SubgroupStatsResult:
    points: list[SubgroupStatPoint]
    has_unequal_n: bool              # not all subgroups have the same size (size-1 subgroups included)


def subgroup_mean_range_and_standard_deviation(values, keys, times) -> SubgroupStatsResult:
    """Per-subgroup statistics, the plotted points of X-bar, R and S charts. For subgroup j with n_j readings:
        xbar_j = sum x / n_j;   R_j = max - min;   S_j = sqrt( sum (x - xbar_j)^2 / (n_j - 1) );   median_j (midpoint rule).
    R and S need n_j >= 2: a one-reading subgroup keeps its xbar and median and has r = s = None. Identical readings give
    r = 0 and s = 0. Subgroups are the readings sharing a key, numbered in order of first appearance; readings without a
    key belong to no subgroup. t is the time of the subgroup's last reading. Not rounded.
    No readings in any subgroup raises InsufficientData(0, 1); no subgroup of 2 or more readings raises InsufficientData(1, 2)."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    k = pd.Series(list(keys), dtype=object)
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    if not (len(x) == len(k) == len(t)):
        raise ValueError("values, keys and times must have the same length")
    groups = list(pd.Series(range(len(x))).groupby(k, sort=False).groups.values())
    if not groups:
        raise InsufficientData(0, 1)
    if max(len(idx) for idx in groups) < 2:          # a single reading is not a subgroup: nothing here has a range or an s
        raise InsufficientData(1, 2, "No subgroup holds 2 or more readings, so there are no subgroup statistics; use the individuals chart")
    points = []
    for j, idx in enumerate(groups, start=1):
        g = x[np.asarray(idx)]
        n = len(g)
        centred = g - np.mean(g)
        sx = np.sort(g)
        med = float(sx[n // 2]) if n % 2 == 1 else (float(sx[n // 2 - 1]) + float(sx[n // 2])) / 2.0
        points.append(SubgroupStatPoint(
            j, _ts(t.iloc[np.asarray(idx)].max()), n, float(np.mean(g)),
            float(np.max(g) - np.min(g)) if n >= 2 else None,
            float(np.sqrt(np.sum(centred ** 2) / (n - 1))) if n >= 2 else None,
            med))
    modal = int(pd.Series([p.n for p in points]).mode().max())
    points = [SubgroupStatPoint(p.subgroup_id, p.t, p.n, p.xbar, p.r, p.s, p.median, p.n < modal or p.n == 1, p.n > 10) for p in points]
    return SubgroupStatsResult(points, len({p.n for p in points}) > 1)


TRIAL_BELOW_K = 20


@dataclass(frozen=True)
class CentreResult:
    k: int
    n: int | None                  # the common subgroup size; None when sizes differ
    equal_n: bool
    xbarbar: float
    rbar: float | None             # None for unequal sizes (not a valid basis) and for one-reading subgroups
    sbar: float | None             # equal sizes: mean S_j; unequal: the pooled s_p; None when no S exists
    is_trial: bool                 # k < 20
    rbar_reason_code: str | None = None   # UNEQUAL_N when R-bar is null because the sizes differ (never a wrong average)


def grand_mean_and_average_spread(subgroups) -> CentreResult:
    """Centre lines of the X-bar, R and S charts over the k baseline subgroups (each an array of readings).
    Equal size n:   xbarbar = sum xbar_j / k,  Rbar = sum R_j / k,  Sbar = sum S_j / k.
    Unequal sizes:  xbarbar = sum n_j xbar_j / sum n_j,  Rbar = None (not a valid basis),  Sbar replaced by the pooled s_p.
    Subgroups of one reading count in k and in the weighted mean; with n = 1 everywhere (or no subgroup of 2+ for the
    pooled s_p) rbar / sbar are None. All ranges 0 give rbar 0. k < 2 raises InsufficientData(k, 2)."""
    groups = [np.asarray(g, dtype="float64") for g in subgroups]
    groups = [g for g in groups if g.ndim == 1 and len(g) > 0]
    k = len(groups)
    if k < 2:
        raise InsufficientData(k, 2)
    if any(not np.all(np.isfinite(g)) for g in groups):
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    sizes = np.array([len(g) for g in groups])
    means = np.array([float(np.mean(g)) for g in groups])
    equal_n = bool(np.all(sizes == sizes[0]))
    if equal_n:
        n = int(sizes[0])
        xbarbar = float(np.mean(means))
        if n >= 2:
            rbar = float(np.mean([np.max(g) - np.min(g) for g in groups]))
            sbar = float(np.mean([np.sqrt(np.sum((g - np.mean(g)) ** 2) / (n - 1)) for g in groups]))
        else:
            rbar = sbar = None
    else:
        n = None
        xbarbar = float(np.sum(sizes * means) / np.sum(sizes))
        rbar = None
        try:
            sbar = pooled_standard_deviation(groups).s_pooled
        except InsufficientData:
            sbar = None
    return CentreResult(k, n, equal_n, xbarbar, rbar, sbar, k < TRIAL_BELOW_K, None if equal_n else "UNEQUAL_N")


def d2_n(n: int) -> float:
    """d2(n) = integral over the real line of [1 - Phi(x)^n - (1 - Phi(x))^n] dx: the expected range of n standard normal
    values (closed form for n = 2: 2 / sqrt(pi) = 1.1283792). Returns the full-precision value from the constants table
    (computed once at start-up by numerical integration), never a rounded one. n outside 2..25 raises ValueError."""
    return constants.d2(n)


def d3_n(n: int) -> float:
    """d3(n) = sqrt(E[W^2] - d2(n)^2): the standard deviation of the range of n standard normal values, with
    E[W^2] = 2 * double integral over x < y of [1 - Phi(y)^n - (1 - Phi(x))^n + (Phi(y) - Phi(x))^n] dx dy.
    Returns the full-precision value from the constants table (integrated once at start-up with a tolerance far below
    1e-10), never a rounded one. n outside 2..25 raises ValueError."""
    return constants.d3(n)


def c4_n(n: int) -> float:
    """c4(n) = sqrt(2 / (n - 1)) * Gamma(n/2) / Gamma((n - 1)/2), the bias-correction factor for the sample standard
    deviation, for ANY integer n >= 2. Computed as exp(lgamma(n/2) - lgamma((n - 1)/2)) because the direct gamma function
    overflows above n of about 340. The result always lies in (0.79, 1). (Large-n approximation: 4(n - 1) / (4n - 3).)
    n < 2 or a non-integer raises ValueError. Full precision, never rounded."""
    return constants.c4_exact(n)


L_RANGE = (1.0, 6.0)      # the limit multiplier must lie in this range (configured here, in one place)


def _check_multiplier(L) -> float:
    if isinstance(L, bool) or not isinstance(L, (int, float, np.integer, np.floating)) or not np.isfinite(L) or not L_RANGE[0] <= float(L) <= L_RANGE[1]:
        raise BadArgument(f"the limit multiplier L must be a finite number between {L_RANGE[0]:g} and {L_RANGE[1]:g}, got {L!r}")
    return float(L)


def a2_and_a3(n: int, L: float = 3.0, version: str | None = None) -> tuple[float, float]:
    """X-bar chart factors that turn R-bar or S-bar into limits for subgroup means:
        A2(n) = L / (d2(n) sqrt(n))     A3(n) = L / (c4(n) sqrt(n))
    with the limit multiplier L = 3 (3-sigma). The factors for L = 3 are the stored table values (the same constants
    version as d2 and c4, built together); any other multiplier is computed as L / (d2 sqrt(n)) and L / (c4 sqrt(n)).
    n outside 2..25 raises ValueError. Unequal subgroup sizes have no single A-factor: limits are then per point from
    sigma. Returns (A2, A3), never rounded."""
    L = _check_multiplier(L)
    if version is not None:
        constants.require_same_version(version, constants.CONSTANTS_VERSION)
    d2, c4 = constants.d2(n), constants.c4(n)             # validates n and the table values (a corrupt d2 / c4 stops here)
    if float(L) == 3.0:
        return constants.A2(n), constants.A3(n)
    root_n = float(np.sqrt(n))
    return float(L) / (d2 * root_n), float(L) / (c4 * root_n)


def d3_and_d4(n: int, version: str | None = None) -> tuple[float, float, bool]:
    """R chart factors for 3-sigma limits on subgroup ranges:
        D3(n) = max(0, 1 - 3 d3(n) / d2(n))     D4(n) = 1 + 3 d3(n) / d2(n)
    D3 is clamped at 0 for n <= 6 (the unclamped value is negative) and positive from n = 7 (0.0757). Returns
    (D3, D4, lcl_is_clamped): lcl_is_clamped is True when D3 is a floor of 0 and not a statistical limit, so rule evaluation
    knows no low-side signal is possible below it. n outside 2..25 raises ValueError. Full precision, same constants
    version as d2 and d3."""
    if version is not None:
        constants.require_same_version(version, constants.CONSTANTS_VERSION)      # d2 and d3 come from one version
    d2, d3 = constants.d2(n), constants.d3(n)             # validates n
    unclamped = 1.0 - 3.0 * d3 / d2
    return constants.D3(n), constants.D4(n), bool(unclamped <= 0.0)


def b3_and_b4(n: int, version: str | None = None) -> tuple[float, float, bool]:
    """S chart factors for 3-sigma limits on subgroup standard deviations:
        B3(n) = max(0, 1 - 3 sqrt(1 - c4(n)^2) / c4(n))     B4(n) = 1 + 3 sqrt(1 - c4(n)^2) / c4(n)
    1 - c4^2 is computed as (1 - c4)(1 + c4) because the direct subtraction cancels for large n. B3 is clamped at 0 for
    n <= 5 and positive from n = 6 (0.0304). Returns (B3, B4, lcl_is_clamped): True when B3 is a floor of 0 and not a
    statistical limit (no low-side signal possible below it). Works for ANY integer n >= 2 (the constants route serves
    n = 2..25); n < 2 or a non-integer raises ValueError. Full precision, same constants version as c4."""
    if version is not None:
        constants.require_same_version(version, constants.CONSTANTS_VERSION)      # B3 / B4 and c4 come from one version
    b3, b4, unclamped = constants.b3_b4_exact(n)
    return b3, b4, bool(unclamped <= 0.0)


SIGMA_METHODS = ("rbar", "sbar", "mr", "pooled", "overall")
SIGMA_SUBGROUP_METHODS = frozenset({"rbar", "sbar", "pooled"})
_RBAR_MAX_N = 8                  # overall_over_within: rbar for 2 <= n <= 8, sbar above


class MethodNotApplicable(ValueError):
    """The requested sigma method does not fit the data shape (e.g. rbar with subgroups of one reading)."""

    def __init__(self, message: str, reason_code: str = "NOT_APPLICABLE") -> None:
        super().__init__(message)
        self.reason_code = reason_code


@dataclass(frozen=True)
class SigmaEstimate:
    method: str
    kind: str                        # 'within' (rbar, sbar, mr, pooled: short-term) | 'overall' (long-term)
    sigma: float | None
    df: float                        # nominal degrees of freedom; 0.0 when no estimate exists
    reason_code: str | None          # UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA | NOT_APPLICABLE
    hint: str | None = None          # 'pooled' when rbar / sbar cannot be used because the subgroup sizes differ


@dataclass(frozen=True)
class SigmaEstimatesResult:
    estimates: list[SigmaEstimate]
    overall_over_within: float | None


def _one_estimate(method: str, values: np.ndarray, groups) -> SigmaEstimate:
    """One estimate; raises MethodNotApplicable for a method that does not fit the data shape."""
    kind = "overall" if method == "overall" else "within"
    if method in ("mr", "overall"):
        n = len(values)
        if n < 2:
            raise MethodNotApplicable(f"{method} needs at least 2 readings, found {n}", "INSUFFICIENT_DATA")
        sigma = estimate_sigma(values, method)
        return SigmaEstimate(method, kind, sigma, float(n - 1), "ZERO_VARIANCE" if sigma == 0.0 else None)

    if not groups:
        raise MethodNotApplicable(f"{method} needs subgroups (give subgroup_size or subgroup_seconds)")
    sizes = [len(g) for g in groups]
    if method == "pooled":
        nu = sum(n - 1 for n in sizes if n >= 2)
        if nu < 1:
            raise MethodNotApplicable("pooled needs at least one subgroup of 2 or more readings", "INSUFFICIENT_DATA")
        sigma = estimate_sigma(groups, "pooled")
        return SigmaEstimate(method, kind, sigma, float(nu), "ZERO_VARIANCE" if sigma == 0.0 else None)

    # rbar / sbar: a constant subgroup size is required
    if len(set(sizes)) > 1:
        return SigmaEstimate(method, kind, None, 0.0, "UNEQUAL_N", "pooled")           # use 'pooled'
    n, k = sizes[0], len(sizes)
    if n < 2:
        raise MethodNotApplicable(f"{method} needs subgroups of at least 2 readings (they have {n})")
    if method == "rbar" and n > constants.N_MAX:
        raise MethodNotApplicable(f"rbar needs d2(n), tabulated for n = 2..{constants.N_MAX} (n = {n}): use sbar or pooled")
    sigma = estimate_sigma(groups, method)
    return SigmaEstimate(method, kind, sigma, float(k * (n - 1)), "ZERO_VARIANCE" if sigma == 0.0 else None)


def sigma_estimates(values, groups=None, method: str = "all") -> SigmaEstimatesResult:
    """The single sigma-estimation helper for charts, rules and capability:
        rbar    R-bar / d2(n)               sbar    S-bar / c4(n)               (a constant subgroup size is required)
        mr      MR-bar / d2(2), d2(2) = 1.128379                                 (individual readings in time order)
        pooled  s_p / c4(sum(n_i - 1) + 1)  (sizes may differ)
        overall s, the sample standard deviation of all readings, no c4          (long-term)
    The first four are within (short-term) estimates. `values` are all readings in time order, `groups` the subgroups
    (list of arrays) or None. df is the nominal degrees of freedom (k(n-1) for rbar and sbar, sum(n_i-1) for pooled,
    N-1 for mr and overall). Unequal sizes with rbar/sbar give sigma None with reason UNEQUAL_N (use pooled); zero spread
    gives sigma 0 with ZERO_VARIANCE (callers must not build limits).
    method 'all' lists every method (a method that cannot be computed has sigma None and a reason code) and adds
    overall_over_within = overall / within, with within = rbar for 2 <= n <= 8, sbar for n > 8, pooled for unequal sizes,
    mr for subgroups of one reading or no subgroups (None when that estimate is missing or 0).
    A single method that does not fit the data shape raises MethodNotApplicable (a ValueError); no readings raise
    InsufficientData(0, 2)."""
    if method != "all" and method not in SIGMA_METHODS:
        raise ValueError(f"method must be one of {(*SIGMA_METHODS, 'all')}, got {method!r}")
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if len(x) == 0:
        raise InsufficientData(0, 2)
    gs = [np.asarray(g, dtype="float64") for g in groups] if groups else None

    if method != "all":
        return SigmaEstimatesResult([_one_estimate(method, x, gs)], None)

    estimates = []
    for m in SIGMA_METHODS:
        try:
            estimates.append(_one_estimate(m, x, gs))
        except MethodNotApplicable as e:
            estimates.append(SigmaEstimate(m, "overall" if m == "overall" else "within", None, 0.0, e.reason_code))
    by = {e.method: e for e in estimates}

    sizes = {len(g) for g in gs} if gs else set()
    if not gs or sizes == {1}:
        within = "mr"
    elif len(sizes) > 1:
        within = "pooled"
    else:
        within = "rbar" if next(iter(sizes)) <= _RBAR_MAX_N else "sbar"
    w, o = by[within].sigma, by["overall"].sigma
    ratio = None if (w is None or o is None or w == 0.0) else float(o / w)
    return SigmaEstimatesResult(estimates, ratio)


PHASE_I_MAX_PASSES = 3
PHASE_I_MAX_EXCLUDED_SHARE = 0.10        # more than about 10 % of the points excluded -> the baseline is rejected


@dataclass(frozen=True)
class OutOfLimitPoint:
    point_id: int
    value: float
    has_cause: bool


@dataclass(frozen=True)
class TrialLimitsResult:
    pass_no: int                          # number of the final pass (1..3)
    cl: float
    ucl: float
    lcl: float
    sigma: float
    sigma_method: str
    n_used: int                           # points behind the returned limits
    n_excluded: int                       # points excluded by the procedure
    out_of_limit: list[OutOfLimitPoint]   # points beyond the returned limits
    baseline_status: str                  # 'clean' | 'unstable' | 'rejected'


def trial_limits_phase_i(point_ids, values, has_cause, limits_fn, max_passes: int = PHASE_I_MAX_PASSES) -> TrialLimitsResult:
    """Phase I (trial) limits: derive clean baseline limits from historical data by removing out-of-control points that
    have a documented cause, then recomputing. Inputs are parallel sequences in time order; `limits_fn(values)` is the
    chart type's own limit function (returns cl, ucl, lcl, sigma, sigma_method).
      pass: (1) centre line and limits from the current baseline set; (2) the points beyond the limits; (3) a point is
      excluded only if it has a cause (has_cause); (4) recompute. Stop when no point with a cause is beyond the limits
      or after `max_passes` passes. Points beyond the limits without a cause are never excluded.
    Status of the final pass: 'rejected' when more than 10 % of the points were excluded (checked first); 'unstable' when a
    point is still beyond the limits; otherwise 'clean'. Excluding a point removes it from the series, so the moving
    range bridges the gap. Fewer than 2 points left raises InsufficientData (from the limit function)."""
    if not 1 <= max_passes <= PHASE_I_MAX_PASSES:
        raise ValueError(f"Phase I allows at most {PHASE_I_MAX_PASSES} passes")
    ids = [int(i) for i in point_ids]
    x = np.asarray(values, dtype="float64")
    cause = np.asarray(has_cause, dtype=bool)
    if not (len(ids) == len(x) == len(cause)):
        raise ValueError("point_ids, values and has_cause must have the same length")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    total = len(x)
    keep = np.ones(total, dtype=bool)
    pass_no = 0
    while True:
        pass_no += 1
        lim = limits_fn(x[keep])                                    # fewer than 2 points -> InsufficientData
        beyond = keep & ((x > lim.ucl) | (x < lim.lcl))
        excludable = beyond & cause
        if not excludable.any() or pass_no >= max_passes:
            break
        keep &= ~excludable
    n_excluded = int(total - keep.sum())
    out = [OutOfLimitPoint(ids[i], float(x[i]), bool(cause[i])) for i in np.flatnonzero(beyond)]
    if n_excluded / total > PHASE_I_MAX_EXCLUDED_SHARE:
        status = "rejected"
    elif out:
        status = "unstable"
    else:
        status = "clean"
    return TrialLimitsResult(pass_no, lim.cl, lim.ucl, lim.lcl, lim.sigma, lim.sigma_method, int(keep.sum()), n_excluded,
                             out, status)


LIMIT_COMPARISONS = ("strict", "inclusive")


def fixed_limits_phase_ii(values, ucl, lcl, comparison: str = "strict") -> list[str | None]:
    """Phase II: test every plotted point against the frozen limits that apply to it. Returns, per point, 'high' (above
    the UCL), 'low' (below the LCL) or None. ucl / lcl: a scalar or one value per point (each point is tested against the
    limit row valid at its own timestamp, chosen by the caller). comparison 'strict': y > UCL or y < LCL, so a point exactly
    on a limit is not a signal; 'inclusive': y >= UCL or y <= LCL. Points are compared as given, never rounded."""
    if comparison not in LIMIT_COMPARISONS:
        raise ValueError(f"comparison must be one of {LIMIT_COMPARISONS}, got {comparison!r}")
    y = np.asarray(values, dtype="float64")
    u = np.broadcast_to(np.asarray(ucl, dtype="float64"), y.shape)
    l = np.broadcast_to(np.asarray(lcl, dtype="float64"), y.shape)
    if comparison == "strict":
        high, low = y > u, y < l
    else:
        high, low = y >= u, y <= l
    return ["high" if h else "low" if lo else None for h, lo in zip(high, low)]


@dataclass(frozen=True)
class VariableLimitsResult:
    cl: float                  # x double-bar, weighted by subgroup size
    s_p: float                 # pooled standard deviation
    d: int                     # sum(n_i - 1) + 1, the degrees of freedom plus one
    c4: float                  # c4(d)
    sigma: float               # s_p / c4(d)
    ucl: list[float]           # per subgroup: cl + 3 sigma / sqrt(n_i)
    lcl: list[float]
    n: list[int]
    size_ratio: float          # max n / min n
    suggest_standardised: bool # size_ratio > 2
    hollow: list[bool] | None = None   # per subgroup: True for a one-reading subgroup (widest limits, no weight in s_p)
    hint: str | None = None            # 'use the standardised chart' when the sizes differ by more than a factor of 2


SIZE_RATIO_LIMIT = 2.0


def limits_for_variable_subgroup_sizes(n, xbar, s, k: float = 3.0) -> VariableLimitsResult:
    """X-bar limits for subgroups of unequal size (n_i readings, mean xbar_i, standard deviation s_i; s_i is ignored for
    n_i = 1). Centre x_dbar = sum n_i xbar_i / sum n_i;  s_p = sqrt( sum (n_i - 1) s_i^2 / sum (n_i - 1) );
    d = sum (n_i - 1) + 1;  sigma = s_p / c4(d);  limits of subgroup i: x_dbar +/- k sigma / sqrt(n_i), k = 3.
    A one-reading subgroup gets x_dbar +/- k sigma (the widest) and adds nothing to s_p. No subgroup with two or more
    readings (sum (n_i - 1) = 0) raises InsufficientData(0, 1); every s_i = 0 raises ZeroVariance. Not rounded."""
    sizes = np.asarray(n, dtype="int64")
    means = np.asarray(xbar, dtype="float64")
    sd = np.asarray([np.nan if v is None else v for v in s], dtype="float64")
    if sizes.ndim != 1 or not (len(sizes) == len(means) == len(sd)):
        raise ValueError("n, xbar and s must be 1-D with the same length")
    if len(sizes) == 0:
        raise InsufficientData(0, 1)
    if np.any(sizes < 1):
        raise BadArgument(f"subgroup size at index {int(np.flatnonzero(sizes < 1)[0])} must be a whole number >= 1")
    if not np.all(np.isfinite(means)):
        raise BadArgument("xbar must be finite")
    many = sizes >= 2
    dof = int(np.sum(sizes[many] - 1))
    if dof < 1:
        raise InsufficientData(0, 1, "No subgroup has two or more readings, so the spread cannot be estimated")
    if not np.all(np.isfinite(sd[many])):
        raise ValueError("s must be finite for every subgroup with two or more readings")
    s_p = float(np.sqrt(np.sum((sizes[many] - 1) * sd[many] ** 2) / dof))
    if s_p == 0.0:
        raise ZeroVariance("Every subgroup has zero spread, so sigma is 0 and no limits can be set")
    d = dof + 1
    sigma = s_p / c4_n(d)
    cl = float(np.sum(sizes * means) / np.sum(sizes))
    half = k * sigma / np.sqrt(sizes.astype("float64"))
    ratio = float(sizes.max() / sizes.min())
    return VariableLimitsResult(cl, s_p, d, c4_n(d), sigma, (cl + half).tolist(), (cl - half).tolist(),
                                sizes.tolist(), ratio, ratio > SIZE_RATIO_LIMIT, (sizes == 1).tolist(),
                                "use the standardised chart (XBAR_Z): the subgroup sizes differ by more than a factor of 2" if ratio > SIZE_RATIO_LIMIT else None)
