"""Time-weighted control charts. Pure, synchronous, float64, no I/O, no clock.

EWMA chart:  z_i = lambda x_i + (1 - lambda) z_(i-1),  z_0 = mu0  (TARGET if set, otherwise the baseline mean)
  limits at point i:  mu0 +/- L sigma sqrt( lambda / (2 - lambda) * [1 - (1 - lambda)^(2 i)] )     (exact, time-varying)
  sigma is the within sigma of the plotted statistic: MR_bar / d2(2) for individuals, sigma_w / sqrt(n) for subgroup means.
  0.01 <= lambda <= 1 (lambda = 1 is a Shewhart chart; lambda < 0.01 makes the band collapse and is rejected), L > 0. i counts the
  points since the last restart.
EWMA steady-state limits:  mu0 +/- L sigma sqrt(lambda / (2 - lambda))  (the i -> infinity limit of the exact expression).
"""
import functools
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from app.errors import BadArgument, InsufficientData, ZeroVariance
from app.spc import constants


MIN_LAMBDA = 0.01
CONVERGENCE_TOL = 0.02       # the exact limits are within 1 % of the steady-state ones once (1 - lambda)^(2 i) < 0.02


def validate_design(lam: float, L: float) -> None:
    if not (isinstance(lam, (int, float)) and np.isfinite(lam) and MIN_LAMBDA <= lam <= 1.0):
        raise ValueError("lambda must satisfy 0.01 <= lambda <= 1")
    if not (isinstance(L, (int, float)) and np.isfinite(L) and L > 0.0):
        raise ValueError("L must be > 0")


@dataclass(frozen=True)
class EwmaResult:
    z: list[float]
    ucl: list[float]
    lcl: list[float]
    i: list[int]                 # points since the last restart (1-based)
    signal: list[str | None]     # 'high' | 'low' | None
    restarted: list[bool]        # True where an EWMA restart (at mu0, i = 1) happened


def ewma_half_width(i: int, sigma: float, lam: float, L: float) -> float:
    """L sigma sqrt(lambda / (2 - lambda) (1 - (1 - lambda)^(2 i)))."""
    return float(L * sigma * np.sqrt(lam / (2.0 - lam) * (1.0 - (1.0 - lam) ** (2 * i))))


def steady_state_half_width(sigma: float, lam: float, L: float) -> float:
    """L sigma sqrt(lambda / (2 - lambda))."""
    return float(L * sigma * np.sqrt(lam / (2.0 - lam)))


@dataclass(frozen=True)
class SteadyStateLimits:
    ucl: float
    lcl: float
    half_width: float
    converged_at_i: int      # first i from which the exact limits are within 1 % of the steady-state ones


def ewma_steady_state_limits(mu0: float, sigma: float, lam: float, L: float) -> SteadyStateLimits:
    """EWMA steady-state (asymptotic) limits mu0 +/- L sigma sqrt(lambda / (2 - lambda)), the i -> infinity limit of the exact
    expression, and the point count from which the exact limits are within 1 %: the smallest i with (1 - lambda)^(2 i) < 0.02, i.e.
    ceil(ln 0.02 / (2 ln(1 - lambda))) (9 for lambda = 0.2, 19 for lambda = 0.1; 1 for lambda = 1, where the limits are mu0 +/- L
    sigma from the start). lambda < 0.01 is rejected; sigma = 0 raises ZeroVariance. Not rounded."""
    import math
    validate_design(lam, L)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and >= 0")
    if sigma == 0.0:
        raise ZeroVariance("sigma is 0, so no EWMA limits can be set")
    half = steady_state_half_width(sigma, lam, L)
    conv = 1 if lam == 1.0 else int(math.ceil(math.log(CONVERGENCE_TOL) / (2.0 * math.log(1.0 - lam))))
    return SteadyStateLimits(mu0 + half, mu0 - half, half, max(1, conv))


def ewma_chart(values, times, mu0: float, sigma: float, lam: float, L: float, reset_times: Sequence = (),
               comparison: str = "strict", limit_form: str = "exact") -> EwmaResult:
    """EWMA of the readings in time order with exact time-varying limits. A point is a signal when z is above its UCL ('high') or
    below its LCL ('low') (strict, or inclusive with comparison='inclusive'). Zone and run rules are never applied to EWMA values.
    After a signal the chart keeps running until a reset event (reset_times: STARTED_AT of corrective-action events) later than
    the signal has happened; at the first point at or after that event the EWMA restarts at mu0 with i = 1. sigma = 0 raises
    ZeroVariance. limit_form 'steady_state' uses the constant steady-state limits only from converged_at_i (the point where the exact limits are within 1 % of them); earlier points keep the exact limits (the route switches, it does not refuse).
    Not rounded."""
    validate_design(lam, L)
    if limit_form not in ("exact", "steady_state"):
        raise ValueError("limit_form must be 'exact' or 'steady_state'")
    if comparison not in ("strict", "inclusive"):
        raise ValueError("comparison must be 'strict' or 'inclusive'")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and >= 0")
    if sigma == 0.0:
        raise ZeroVariance("sigma is 0, so no EWMA limits can be set")
    x = np.asarray(values, dtype="float64")
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    if x.ndim != 1 or len(x) != len(t) or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence with one time each")
    resets = sorted(pd.Timestamp(r) for r in reset_times)
    z_prev, i, pending = float(mu0), 0, None
    conv_at = 1 if lam == 1.0 else max(1, int(math.ceil(math.log(CONVERGENCE_TOL) / (2.0 * math.log(1.0 - lam)))))
    out = EwmaResult([], [], [], [], [], [])
    for xk, tk in zip(x, t):
        restarted = False
        if pending is not None:
            ev = next((r for r in resets if r > pending), None)
            if ev is not None and ev <= tk:
                z_prev, i, pending, restarted = float(mu0), 0, None, True
        i += 1
        z = lam * float(xk) + (1.0 - lam) * z_prev
        # steady-state limits only from the point where the exact limits have converged to them; before that the exact limits are used
        half = (steady_state_half_width(sigma, lam, L) if (limit_form == "steady_state" and i >= conv_at) else ewma_half_width(i, sigma, lam, L))
        ucl, lcl = mu0 + half, mu0 - half
        hi = z >= ucl if comparison == "inclusive" else z > ucl
        lo = z <= lcl if comparison == "inclusive" else z < lcl
        sig = "high" if hi else "low" if lo else None
        if sig and pending is None:
            pending = tk
        out.z.append(z); out.ucl.append(ucl); out.lcl.append(lcl); out.i.append(i); out.signal.append(sig)
        out.restarted.append(restarted)
        z_prev = z
    return out


@functools.lru_cache(maxsize=256)
def ewma_arl0(lam: float, L: float, states: int = 201) -> float:
    """In-control average run length of the two-sided steady-state EWMA (limits +/- L sqrt(lambda / (2 - lambda)) in sigma units)
    for independent standard normal data, by the Brook-Evans Markov chain: the in-control band is cut into `states` cells; a cell
    at midpoint c moves to (1 - lambda) c + lambda x, x ~ N(0, 1); ARL = solution of (I - R) ARL = 1 from the middle cell."""
    from scipy.stats import norm
    validate_design(lam, L)
    H = L * float(np.sqrt(lam / (2.0 - lam)))
    w = 2.0 * H / states
    edges = -H + w * np.arange(states + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    shifted = (1.0 - lam) * mids[:, None]
    R = norm.cdf((edges[None, 1:] - shifted) / lam) - norm.cdf((edges[None, :-1] - shifted) / lam)
    arl = np.linalg.solve(np.eye(states) - R, np.ones(states))
    return float(arl[states // 2])


@dataclass(frozen=True)
class EwmaBaseline:
    n: int                   # baseline plotted points (readings, or subgroups)
    mean: float              # mean of the plotted statistic
    sigma: float             # sigma of the plotted statistic
    sigma_method: str        # 'ewma_mr' | 'ewma_rbar' | 'ewma_sbar'


def ewma_baseline_individuals(values) -> EwmaBaseline:
    """Individuals: sigma = MR_bar / d2(2) (d2(2) = 1.128379). Fewer than 2 readings raise InsufficientData(n, 2)."""
    x = np.asarray(values, dtype="float64")
    if len(x) < 2:
        raise InsufficientData(len(x), 2)
    sigma = float(np.mean(np.abs(np.diff(x))) / constants.d2(2))
    if sigma == 0.0:
        raise ZeroVariance("The moving ranges are 0, so no EWMA limits can be set")
    return EwmaBaseline(len(x), float(np.mean(x)), sigma, "ewma_mr")


def ewma_baseline_subgroups(xbar, r, s, n) -> EwmaBaseline:
    """Subgroup means: sigma_xbar = sigma_w / sqrt(n) with sigma_w = R_bar / d2(n) for equal n of 2..8 and S_bar / c4(n) above 8
    (the sigma-estimates convention). Unequal sizes raise 409 UNEQUAL_SUBGROUP_SIZE, n = 1 raises InvalidInput."""
    from app.spc.charts_variables import check_constant_size
    from app.spc.subgroups import c4_n
    x = np.asarray(xbar, dtype="float64")
    if len(x) == 0:
        raise InsufficientData(0, 1)
    size = check_constant_size(n)
    if size <= 8:
        sigma_w, method = float(np.mean(np.asarray(r, dtype="float64"))) / constants.d2(size), "ewma_rbar"
    else:
        sigma_w, method = float(np.mean(np.asarray(s, dtype="float64"))) / c4_n(size), "ewma_sbar"
    if sigma_w == 0.0:
        raise ZeroVariance("Every subgroup has zero spread, so no EWMA limits can be set")
    return EwmaBaseline(len(x), float(np.mean(x)), sigma_w / float(np.sqrt(size)), method)


@dataclass(frozen=True)
class CusumResult:
    c_plus: list[float]
    c_minus: list[float]
    n_plus: list[int]            # consecutive points with C+ > 0
    n_minus: list[int]
    signal: list[str | None]     # 'high' (C+ > H) | 'low' (C- > H) | None
    restarted: list[bool]
    shift_estimate: float | None # at the first signal of the latest run


def validate_cusum(k: float, h: float) -> None:
    if isinstance(k, bool) or not (isinstance(k, (int, float)) and np.isfinite(k) and k > 0.0):
        raise BadArgument("k must be a finite number > 0")
    if isinstance(h, bool) or not (isinstance(h, (int, float)) and np.isfinite(h) and h > 0.0):
        raise BadArgument("h must be a finite number > 0")


def tabular_cusum(values, times, mu0: float, sigma: float, k: float, h: float, reset_times: Sequence = (), c0: float = 0.0) -> CusumResult:
    """Two-sided tabular CUSUM. K = k sigma, H = h sigma. C+_i = max(0, x_i - (mu0 + K) + C+_(i-1)),
    C-_i = max(0, (mu0 - K) - x_i + C-_(i-1)), C+_0 = C-_0 = 0. N+ / N- count the consecutive points with C > 0. A point is a signal
    when C+ > H or C- > H (strict). After a signal the totals keep growing until a reset event later than the signal; the counters
    then restart at 0 at the first point at or after the event (never silently). Shift estimate at the first signal of the latest
    run: mu0 + K + C+/N+ (or mu0 - K - C-/N-). Run and zone rules never apply. sigma = 0 raises ZeroVariance. Not rounded."""
    validate_cusum(k, h)
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and >= 0")
    if sigma == 0.0:
        raise ZeroVariance("sigma is 0, so no CUSUM limits can be set")
    x = np.asarray(values, dtype="float64")
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    if x.ndim != 1 or len(x) != len(t) or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence with one time each")
    K, H = k * sigma, h * sigma
    resets = sorted(pd.Timestamp(r) for r in reset_times)
    cp = cm = float(c0)                 # head start (fast initial response); 0 for the ordinary CUSUM
    npl = nm = 0
    pending = None
    shift = None
    first_signal_of_run = False
    out = CusumResult([], [], [], [], [], [], None)
    for xk, tk in zip(x, t):
        restarted = False
        if pending is not None:
            ev = next((r for r in resets if r > pending), None)
            if ev is not None and ev <= tk:
                cp = cm = float(c0)
                npl = nm = 0
                pending, restarted, first_signal_of_run = None, True, False
        cp = max(0.0, float(xk) - (mu0 + K) + cp)
        cm = max(0.0, (mu0 - K) - float(xk) + cm)
        npl = npl + 1 if cp > 0 else 0
        nm = nm + 1 if cm > 0 else 0
        sig = "high" if cp > H and cp >= cm else "low" if cm > H else "high" if cp > H else None
        if sig and pending is None:
            pending = tk
            shift = (mu0 + K + cp / npl) if sig == "high" else (mu0 - K - cm / nm)
        out.c_plus.append(cp); out.c_minus.append(cm); out.n_plus.append(npl); out.n_minus.append(nm)
        out.signal.append(sig); out.restarted.append(restarted)
    return CusumResult(out.c_plus, out.c_minus, out.n_plus, out.n_minus, out.signal, out.restarted, shift)


START_UP_POINTS = 3          # a signal within this many points of the (re)start is labelled a start-up signal


@dataclass(frozen=True)
class FirCusumResult:
    cusum: CusumResult
    fir_fraction: float
    c0: float                           # the head start H f the totals begin (and restart) at
    index_in_segment: list[int]         # 1-based point number since the last (re)start, so the UI can mark head-start points
    start_up_signal: list[bool]         # a signal in the first START_UP_POINTS points after a (re)start


def cusum_with_fast_initial_response(values, times, mu0: float, sigma: float, k: float, h: float, fir_fraction: float = 0.5, reset_times: Sequence = ()) -> FirCusumResult:
    """Tabular CUSUM with a head start: C+_0 = C-_0 = c0 = f H (H = h sigma, f = fir_fraction in [0, 1), default 0.5); the recursion is otherwise unchanged, and a restart
    after a corrective action returns the totals to c0. f = 0 is the ordinary CUSUM. f outside [0, 1) -> ValueError (400); f >= 1 would signal immediately."""
    if isinstance(fir_fraction, bool) or not (isinstance(fir_fraction, (int, float)) and np.isfinite(fir_fraction) and 0.0 <= fir_fraction < 1.0):
        raise BadArgument(f"fir_fraction must satisfy 0 <= f < 1 (f >= 1 would signal immediately), got {fir_fraction!r}")
    validate_cusum(k, h)
    c0 = fir_fraction * h * sigma
    res = tabular_cusum(values, times, mu0, sigma, k, h, reset_times, c0=c0)
    idx, i = [], 0
    for restarted in res.restarted:
        i = 1 if restarted else i + 1
        idx.append(i)
    return FirCusumResult(res, float(fir_fraction), float(c0), idx, [bool(s is not None and ix <= START_UP_POINTS) for s, ix in zip(res.signal, idx)])


@functools.lru_cache(maxsize=256)
def cusum_arl0(k: float, h: float, states: int = 200) -> float:
    """Two-sided in-control ARL of the tabular CUSUM for independent standard normal data: the one-sided ARL+ from the Brook-Evans
    Markov chain on C+_i = max(0, C+_(i-1) + z - k) (signal when C+ > h), combined with the symmetric lower side as
    1/ARL = 1/ARL+ + 1/ARL- = 2/ARL+ (the usual approximation)."""
    from scipy.stats import norm
    validate_cusum(k, h)
    m = states
    d = h / (2 * m - 1)
    reps = 2.0 * d * np.arange(m)                           # state 0 stands for C = 0; state j for the cell ((2j-1)d, (2j+1)d)
    up = (2 * np.arange(m) + 1) * d
    lo = np.concatenate([[-np.inf], (2 * np.arange(1, m) - 1) * d])
    R = norm.cdf(up[None, :] - reps[:, None] + k) - norm.cdf(lo[None, :] - reps[:, None] + k)
    arl_plus = float(np.linalg.solve(np.eye(m) - R, np.ones(m))[0])
    return arl_plus / 2.0


VMASK_MAX_ARM_POINTS = 500


@dataclass(frozen=True)
class VMaskResult:
    s: list[float]               # cumulative sum S_i = sum_{j <= i} (x_j - mu0) of the current segment
    i: list[int]                 # sample number within the segment (1-based)
    c_plus: list[float]          # max_{0 <= j <= i} (S_i - S_j - K (i - j)): the tabular C+_i
    c_minus: list[float]         # max_{0 <= j <= i} (S_j - S_i - K (i - j)): the tabular C-_i
    signal: list[str | None]     # 'high' (some j: S_i - S_j - K (i - j) > H) | 'low' | None
    restarted: list[bool]
    mask: dict | None            # V-mask on the latest point


def v_mask_cusum(values, times, mu0: float, sigma: float, k: float, h: float, reset_times: Sequence = ()) -> VMaskResult:
    """V-mask presentation of the CUSUM. S_i = sum_{j <= i} (x_j - mu0), S_0 = 0. A signal exists at i when for some earlier j < i (j = 0
    included) S_i - S_j - K (i - j) > H (upward shift) or S_j - S_i - K (i - j) > H (downward), K = k sigma, H = h sigma; this is exactly
    the tabular C+ > H / C- > H (the C values are the maxima over j). The mask sits on the latest point (i, S_i) with its vertex
    d = H / K = h / k samples ahead and arms of slope +/-K per sample: arm points [j, S_i +/- (H + K (i - j))] for j = i down to the first
    sample (at most 500 samples back). Signals come from this arithmetic, never from pixel geometry. A reset event after a signal
    restarts S at 0 and i at 1 (as for the tabular chart). k = 0 has no mask (d = infinity) and raises ValueError;
    sigma = 0 raises ZeroVariance. Not rounded."""
    validate_cusum(k, h)
    if k == 0.0:
        raise ValueError("a V-mask needs k > 0 (d = h / k)")
    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError("sigma must be finite and >= 0")
    if sigma == 0.0:
        raise ZeroVariance("sigma is 0, so no CUSUM limits can be set")
    x = np.asarray(values, dtype="float64")
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    if x.ndim != 1 or len(x) != len(t) or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence with one time each")
    K, H = k * sigma, h * sigma
    resets = sorted(pd.Timestamp(r) for r in reset_times)
    S = 0.0
    i = 0
    cp = cm = 0.0
    pending = None
    seg_S: list[float] = [0.0]
    out = VMaskResult([], [], [], [], [], [], None)
    for xk, tk in zip(x, t):
        restarted = False
        if pending is not None:
            ev = next((r for r in resets if r > pending), None)
            if ev is not None and ev <= tk:
                S, i, cp, cm, pending, restarted = 0.0, 0, 0.0, 0.0, None, True
                seg_S = [0.0]
        i += 1
        S += float(xk) - mu0
        seg_S.append(S)
        cp = max(0.0, cp + (float(xk) - mu0) - K)           # = max_j (S_i - S_j - K (i - j)), j = i giving 0
        cm = max(0.0, cm - (float(xk) - mu0) - K)
        sig = "high" if cp > H and cp >= cm else "low" if cm > H else "high" if cp > H else None
        if sig and pending is None:
            pending = tk
        out.s.append(S); out.i.append(i); out.c_plus.append(cp); out.c_minus.append(cm); out.signal.append(sig)
        out.restarted.append(restarted)
    mask = None
    if len(x):
        a_i, a_s = out.i[-1], out.s[-1]
        js = range(a_i, max(0, a_i - VMASK_MAX_ARM_POINTS), -1)
        mask = {"anchor_i": a_i, "anchor_s": a_s, "lead_d": h / k, "slope_K": K,
                "upper_arm": [[j, a_s + H + K * (a_i - j)] for j in js],
                "lower_arm": [[j, a_s - H - K * (a_i - j)] for j in js]}
    return VMaskResult(out.s, out.i, out.c_plus, out.c_minus, out.signal, out.restarted, mask)


def v_mask_signals_by_definition(s_values, K: float, H: float) -> list[str | None]:
    """The signal test written out as the row states it, for checking: S_0 = 0 and S_1.. given; a signal at i when some j < i has
    S_i - S_j - K (i - j) > H (high) or S_j - S_i - K (i - j) > H (low)."""
    S = [0.0] + list(s_values)
    out = []
    for i in range(1, len(S)):
        up = any(S[i] - S[j] - K * (i - j) > H for j in range(i))
        dn = any(S[j] - S[i] - K * (i - j) > H for j in range(i))
        out.append("high" if up else "low" if dn else None)
    return out


DEFAULT_SHEWHART_L = 3.5


COMBINED_CUSUM_CODES = ("CUSUM_HIGH", "CUSUM_LOW")      # fixed strings of the combined scheme; the Shewhart code is SHEWHART_<L_s>, e.g. SHEWHART_3_5


def shewhart_code(L: float) -> str:
    """'SHEWHART_3_5' for L_s = 3.5, 'SHEWHART_3' for 3, 'SHEWHART_4_25' for 4.25."""
    return "SHEWHART_" + f"{L:g}".replace(".", "_").replace("-", "m")


@dataclass(frozen=True)
class CombinedResult:
    cusum: CusumResult
    z: list[float]                       # (x_i - mu0) / sigma
    shewhart: list[str | None]           # 'high' | 'low' | None  (|x_i - mu0| > L_s sigma, strict)
    signal: list[bool]                   # CUSUM or Shewhart


def combined_shewhart_and_cusum(values, times, mu0: float, sigma: float, k: float, h: float, L_s: float = DEFAULT_SHEWHART_L,
                                reset_times: Sequence = ()) -> CombinedResult:
    """Combined Shewhart-CUSUM scheme. A point signals when C+ > H or C- > H (the tabular CUSUM, K = k sigma, H = h sigma) or
    |x_i - mu0| > L_s sigma (strict; L_s = 3.5 by default). A Shewhart signal does not reset or otherwise touch the CUSUM totals. L_s must
    be > 0 (L_s < 3 raises the false-alarm rate sharply); sigma = 0 raises ZeroVariance. Not rounded."""
    if isinstance(L_s, bool) or not (isinstance(L_s, (int, float)) and np.isfinite(L_s) and L_s > 0):
        raise BadArgument("L_s must be a finite number > 0")
    cu = tabular_cusum(values, times, mu0, sigma, k, h, reset_times)
    x = np.asarray(values, dtype="float64")
    dev = x - mu0
    z = (dev / sigma).tolist()
    sh = ["high" if d > L_s * sigma else "low" if -d > L_s * sigma else None for d in dev]
    return CombinedResult(cu, z, sh, [bool(a or b) for a, b in zip(cu.signal, sh)])


@functools.lru_cache(maxsize=256)
def combined_arl0(k: float, h: float, L_s: float, states: int = 200) -> float:
    """In-control ARL of the combined scheme for independent standard normal data: the one-sided CUSUM chain of cusum_arl0 in which a
    step with z > L_s is also a signal (the transition masses are cut at z <= L_s), combined with the symmetric lower side as
    1/ARL = 2/ARL+ (the usual approximation)."""
    from scipy.stats import norm
    validate_cusum(k, h)
    if not L_s > 0:
        raise ValueError("L_s must be > 0")
    m = states
    d = h / (2 * m - 1)
    reps = 2.0 * d * np.arange(m)
    up = (2 * np.arange(m) + 1) * d
    lo = np.concatenate([[-np.inf], (2 * np.arange(1, m) - 1) * d])
    R = (norm.cdf(np.minimum(up[None, :] - reps[:, None] + k, L_s)) - norm.cdf(np.minimum(lo[None, :] - reps[:, None] + k, L_s)))
    return float(np.linalg.solve(np.eye(m) - R, np.ones(m))[0]) / 2.0


PRED_MIN_N = 30
PRED_LAMBDA_BOUNDS = (0.05, 0.95)
_BOUND_EPS = 1e-6


@dataclass(frozen=True)
class EwmaPredictionResult:
    lam: float
    z0: float
    forecast: list[float]        # z_(t-1): the forecast of x_t (z_0 for the first reading)
    error: list[float]           # e_t = x_t - z_(t-1)
    z: list[float]               # z_t
    sse: float                   # sum of e_t^2
    sigma_e: float               # MR_bar(e) / d2(2): preferred to sqrt(SSE / n), which a single outlier inflates
    ucl: float                   # + 3 sigma_e   (CL = 0)
    lcl: float


def _prediction_errors(x: np.ndarray, lam: float, z0: float):
    z = float(z0)
    fc, err, zs = [], [], []
    for v in x:
        fc.append(z)
        err.append(float(v) - z)
        z = lam * float(v) + (1.0 - lam) * z
        zs.append(z)
    return fc, err, zs


def ewma_prediction_chart(values, lam: float, z0: float | None = None, min_n: int = PRED_MIN_N) -> EwmaPredictionResult:
    """EWMA prediction (one-step-ahead forecast error) chart. z_t = lambda x_t + (1 - lambda) z_(t-1), forecast of x_t is z_(t-1),
    z_0 = the mean of the baseline readings unless given; e_t = x_t - z_(t-1) (the first reading's forecast is z_0, so it has an error).
    sigma_e = MR_bar(e) / d2(2); chart of the errors with CL 0 and limits +/- 3 sigma_e. Fewer than min_n (30) readings raise
    InsufficientData(n, min_n); sigma_e = 0 raises ZeroVariance. Not rounded."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if not (isinstance(lam, (int, float)) and np.isfinite(lam) and 0.0 < lam <= 1.0):
        raise ValueError("lambda must satisfy 0 < lambda <= 1")
    if len(x) < max(min_n, 3):
        raise InsufficientData(len(x), max(min_n, 3))
    z0 = float(np.mean(x)) if z0 is None else float(z0)
    fc, err, zs = _prediction_errors(x, lam, z0)
    e = np.asarray(err)
    sigma_e = float(np.mean(np.abs(np.diff(e))) / constants.d2(2))
    if sigma_e == 0.0:
        raise ZeroVariance("The forecast errors do not vary, so no limits can be set")
    return EwmaPredictionResult(float(lam), z0, fc, err, zs, float(np.sum(e * e)), sigma_e, 3.0 * sigma_e, -3.0 * sigma_e)


@dataclass(frozen=True)
class EwmaFit:
    lam: float
    sse: float
    sigma_e: float
    n: int
    at_bound: bool
    bound: str | None            # 'lower' | 'upper' | None
    recommendation: str | None   # 'I_MR' at the lower bound: the data are not positively autocorrelated


FIT_MAX_SECONDS = 20.0       # wall-clock cap on the lambda search
FIT_MAX_ITERATIONS = 40      # golden-section refinement steps (after the 0.01 grid)


def fit_ewma_lambda(values, z0: float | None = None, min_n: int = PRED_MIN_N, max_seconds: float = FIT_MAX_SECONDS) -> EwmaFit:
    """lambda = argmin over [0.05, 0.95] of SSE(lambda) = sum e_t^2 on the baseline: a 0.01 grid, then a golden-section refinement
    between the neighbouring grid points. at_bound when the optimum sits on a bound: the lower bound means the data are not positively
    autocorrelated (an ordinary I-MR chart is recommended); the upper bound (lambda near 1) means a random walk, whose errors are the first
    differences. Fewer than min_n readings raise InsufficientData(n, min_n)."""
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    if len(x) < max(min_n, 3):
        raise InsufficientData(len(x), max(min_n, 3))
    z0 = float(np.mean(x)) if z0 is None else float(z0)
    lo_b, hi_b = PRED_LAMBDA_BOUNDS

    import time
    from app.errors import OptimiserFailed
    deadline = time.monotonic() + max_seconds

    def sse(l: float) -> float:
        if time.monotonic() >= deadline:
            raise OptimiserFailed(f"the lambda search exceeded its {max_seconds:g} s budget", "TIMEOUT")
        v = float(np.sum(np.square(_prediction_errors(x, l, z0)[1])))
        if not np.isfinite(v):
            raise OptimiserFailed("the lambda search produced a non-finite SSE", "NON_FINITE")
        return v

    grid = np.round(np.arange(lo_b, hi_b + 1e-9, 0.01), 2)
    vals = [sse(float(g)) for g in grid]
    j = int(np.argmin(vals))
    a, b = float(grid[max(j - 1, 0)]), float(grid[min(j + 1, len(grid) - 1)])
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = sse(c), sse(d)
    for _ in range(FIT_MAX_ITERATIONS):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = sse(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = sse(d)
    best = (a + b) / 2.0
    lam = best if sse(best) < vals[j] else float(grid[j])               # keep the grid point if the refinement did not improve it
    lam = float(min(max(lam, lo_b), hi_b))
    e = np.asarray(_prediction_errors(x, lam, z0)[1])
    sigma_e = float(np.mean(np.abs(np.diff(e))) / constants.d2(2))
    bound = "lower" if lam <= lo_b + _BOUND_EPS else "upper" if lam >= hi_b - _BOUND_EPS else None
    return EwmaFit(lam, float(np.sum(e * e)), sigma_e, len(x), bound is not None, bound, "I_MR" if bound == "lower" else None)


@dataclass(frozen=True)
class MovingClResult:
    forecast: list[float]          # z_(t-1): the moving centre line CL_t
    error: list[float]             # e_t = x_t - z_(t-1)
    z: list[float]                 # z_t (after the update rule)
    ucl: list[float | None]        # z_(t-1) + 3 sigma_e   (None where no limit applies)
    lcl: list[float | None]
    signal: list[str | None]       # 'high' (x_t above its UCL) | 'low' | None
    updated: list[bool]            # False where a signalling reading was kept out of the EWMA


def moving_centre_line_ewma(values, lam: float, z0: float, sigma, no_update_on_signal: bool = False,
                            comparison: str = "strict") -> MovingClResult:
    """Moving centre-line EWMA chart: the EWMA prediction model displayed in original units. The centre line at time t is the forecast
    z_(t-1) made before x_t is seen, the limits are z_(t-1) +/- 3 sigma_e, and x_t signals when it lies outside (strict, or inclusive);
    z_t = lambda x_t + (1 - lambda) z_(t-1) with the frozen lambda and z_0 for the first point. This decides exactly as charting
    e_t = x_t - z_(t-1) against +/- 3 sigma_e. sigma is a scalar or one value per point (NaN = no limit there, no signal). With
    no_update_on_signal a signalling reading does not enter the EWMA (z_t = z_(t-1)); otherwise the outlier still enters it.
    A drifting level is tracked by the centre line and never signals. Not rounded."""
    if not (isinstance(lam, (int, float)) and np.isfinite(lam) and 0.0 < lam <= 1.0):
        raise ValueError("lambda must satisfy 0 < lambda <= 1")
    if comparison not in ("strict", "inclusive"):
        raise ValueError("comparison must be 'strict' or 'inclusive'")
    x = np.asarray(values, dtype="float64")
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("values must be a finite 1-D sequence")
    sg = np.broadcast_to(np.asarray(sigma, dtype="float64"), x.shape)
    z = float(z0)
    out = MovingClResult([], [], [], [], [], [], [])
    for xk, sk in zip(x, sg):
        out.forecast.append(z)
        e = float(xk) - z
        out.error.append(e)
        if np.isnan(sk) or sk <= 0:
            ucl = lcl = sig = None
        else:
            ucl, lcl = z + 3.0 * sk, z - 3.0 * sk
            hi = e >= 3.0 * sk if comparison == "inclusive" else e > 3.0 * sk
            lo = -e >= 3.0 * sk if comparison == "inclusive" else -e > 3.0 * sk
            sig = "high" if hi else "low" if lo else None
        out.ucl.append(ucl); out.lcl.append(lcl); out.signal.append(sig)
        keep = not (no_update_on_signal and sig)
        if keep:
            z = lam * float(xk) + (1.0 - lam) * z
        out.z.append(z)
        out.updated.append(keep)
    return out
