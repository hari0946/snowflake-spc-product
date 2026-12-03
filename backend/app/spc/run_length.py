"""Run-length maths (float64, no I/O): ARL0 / ARL1 of Shewhart charts, X-bar power, average time to signal, subgroup size for a shift, and the
combined in-control ARL of several run rules by an exact Markov chain (with a seeded simulation to cross-check)."""
from __future__ import annotations

import functools
import math

import numpy as np
from scipy import sparse, stats
from scipy.sparse.linalg import spsolve

from app.errors import BadArgument, InvalidInterval
from app.spc import constants as _constants

ALPHA_3SIGMA_ROUNDED = 0.0027


def _L(L: float) -> float:
    if isinstance(L, bool) or not isinstance(L, (int, float)) or not (math.isfinite(L) and L > 0):
        raise BadArgument("L must be a finite number above 0")
    return float(L)


# ------------------------------------------------------------------ 93 ARL0

def average_run_length_in_control(L: float = 3.0, alpha: float | None = None, sides: int = 2) -> dict:
    """Independent points signalling with probability alpha (default 2 Phi(-L)): ARL0 = 1/alpha, SDRL = sqrt(1 - alpha)/alpha, median run length
    ln(0.5)/ln(1 - alpha). sides = 1 gives a one-sided chart (alpha = Phi(-L), ARL0 about twice as long). L <= 0 -> ValueError. alpha given directly must be in (0, 1)."""
    if sides not in (1, 2):
        raise BadArgument("sides must be 1 (one-sided chart) or 2")
    if alpha is None:
        L = _L(L)
        alpha = float(sides * stats.norm.sf(L))
    elif not (isinstance(alpha, (int, float)) and math.isfinite(alpha) and 0 <= alpha < 1):
        raise BadArgument("alpha must be in [0, 1)")
    if alpha == 0:                                   # no false alarms at all: the ARL is infinite, reported as null with a reason, never Infinity
        return {"false_alarm_prob_per_point": 0.0, "arl": None, "sdrl": None, "median_run_length": None, "method": "closed_form",
                "reason_code": "ALPHA_ZERO_ARL_INFINITE"}
    return {"false_alarm_prob_per_point": alpha, "arl": 1 / alpha, "sdrl": math.sqrt(1 - alpha) / alpha,
            "median_run_length": math.log(0.5) / math.log(1 - alpha), "method": "closed_form", "reason_code": None}


# ------------------------------------------------------------------ 94 / 95 ARL1 and X-bar power

def xbar_power(delta: float, n: int = 1, L: float = 3.0) -> float:
    """P(one subgroup signals) = 1 - [Phi(L - |d| sqrt(n)) - Phi(-L - |d| sqrt(n))] (two-sided; delta in sigmas of individual readings)."""
    if isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or int(n) != n or n < 1:
        raise BadArgument("n must be an integer >= 1")
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
        raise BadArgument("the shift must be a finite number")
    L = _L(L)
    s = abs(delta) * math.sqrt(n)
    # complementary form keeps the far tail exact: 1 - Phi(L - s) + Phi(-L - s)
    return float(stats.norm.sf(L - s) + stats.norm.cdf(-L - s))


def average_run_length_after_a_shift(delta: float, n: int = 1, L: float = 3.0, m_values=(1, 5, 10, 20)) -> dict:
    """ARL1 = 1/(1 - beta), SDRL = sqrt(beta)/(1 - beta), detection within m points 1 - beta^m. delta = 0 returns the in-control values."""
    p = xbar_power(delta, n, L)
    beta = 1 - p
    if p <= 0:                                        # a limit so wide that nothing signals: the ARL is infinite -> null with a reason
        return {"shift": delta, "n": n, "detect_prob_per_point": 0.0, "arl": None, "sdrl": None, "median_run_length": None,
                "detect_within": {int(m): 0.0 for m in m_values}, "method": "closed_form", "reason_code": "NO_SIGNAL_PROBABILITY_ARL_INFINITE"}
    return {"shift": delta, "n": n, "detect_prob_per_point": p, "arl": 1 / p, "sdrl": math.sqrt(beta) / p, "reason_code": None,
            "median_run_length": math.log(0.5) / math.log(beta) if 0 < beta < 1 else 1.0,
            "detect_within": {int(m): float(1 - beta ** m) for m in m_values}, "method": "closed_form"}


def chance_an_x_bar_chart_detects_a_shift(n: int, delta: float, L: float = 3.0, curve_max: float = 3.0, curve_points: int = 31) -> dict:
    """Power (one subgroup), ARL1 and the power curve over delta in [0, curve_max]. delta < 0 uses |delta|; delta = 0 gives alpha (0.0027), not 0."""
    p = xbar_power(delta, n, L)
    ds = np.linspace(0.0, curve_max, curve_points)
    return {"n": n, "delta": abs(delta), "power": p, "arl1": None if p <= 0 else 1 / p, "curve": [{"delta": float(d), "power": xbar_power(d, n, L)} for d in ds]}


# ------------------------------------------------------------------ 96 ATS

def average_time_to_signal(arl: float, interval_seconds: float, rate_per_hour: float | None = None, fraction_nonconforming: float | None = None,
                             operating_fraction: float | None = None) -> dict:
    """ATS = ARL h; with the shift at a random moment inside an interval the delay is (ARL - 0.5) h. units_at_risk = ATS x rate (x fraction
    nonconforming for nonconforming_at_risk). interval <= 0 -> ValueError (422 at the route)."""
    if interval_seconds is None or isinstance(interval_seconds, bool) or not (isinstance(interval_seconds, (int, float)) and math.isfinite(interval_seconds) and interval_seconds > 0):
        raise InvalidInterval("the sampling interval is missing, zero or negative: the average time to signal cannot be formed")
    flag = "DIM_SHIFT_CALENDAR_MISSING_CLOCK_TIME_USED" if operating_fraction is None else None
    if arl is None or not (isinstance(arl, (int, float)) and math.isfinite(arl)):
        return {"ats_seconds": None, "ats_mid_interval_seconds": None, "ats_human": None, "interval_seconds": interval_seconds, "units_at_risk": None,
                "nonconforming_at_risk": None, "ats_clock_seconds": None, "reason_code": "ARL_UNDEFINED_OR_INFINITE", "time_basis": "clock", "calendar_flag": flag}
    if not arl > 0:
        raise BadArgument("arl must be above 0")
    ats = arl * interval_seconds
    mid = max(0.0, arl - 0.5) * interval_seconds
    out = {"ats_seconds": ats, "ats_mid_interval_seconds": mid, "ats_human": human_duration(ats), "interval_seconds": interval_seconds,
           "units_at_risk": None, "nonconforming_at_risk": None, "ats_clock_seconds": None, "reason_code": None,
           "time_basis": "clock" if operating_fraction is None else "operating", "calendar_flag": flag}
    if operating_fraction is not None:                      # share of the clock the process runs; the interval is counted in operating time
        if not 0 < operating_fraction <= 1:
            raise ValueError("operating_fraction must be in (0, 1]")
        out["ats_clock_seconds"] = ats / operating_fraction        # elapsed time including planned downtime; ats_seconds excludes it
    if rate_per_hour is not None:
        out["units_at_risk"] = ats / 3600.0 * rate_per_hour
        if fraction_nonconforming is not None:
            out["nonconforming_at_risk"] = out["units_at_risk"] * fraction_nonconforming
    return out


def human_duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    if seconds < 172800:
        return f"{seconds / 3600:.1f} h"
    return f"{seconds / 86400:.1f} days"


# ------------------------------------------------------------------ 97 sample size

def sample_size_to_detect_a_shift(delta: float, power: float = 0.5, L: float = 3.0, within_m: int = 1, table_width: int = 3) -> dict:
    """Smallest n with single-subgroup power >= target: n = ceil(((L + z_power)/delta)^2), then verified (and increased) against the exact power.
    within_m > 1 targets detection within m subgroups: 1 - beta^m >= power. delta = 0, power outside [0.0027, 1) or within_m < 1 -> ValueError."""
    L = _L(L)
    if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta):
        raise BadArgument("delta must be a finite number")
    if delta == 0:
        raise BadArgument("delta must be non-zero")
    if not (isinstance(power, (int, float)) and math.isfinite(power) and 0.0027 <= power < 1):
        raise BadArgument("power must be at least 0.0027 and below 1")
    if isinstance(within_m, bool) or int(within_m) != within_m or within_m < 1:
        raise BadArgument("within_m must be a whole number of at least 1")
    d = abs(delta)
    p1 = 1 - (1 - power) ** (1 / within_m)
    n = max(1, math.ceil(((L + stats.norm.ppf(p1)) / d) ** 2 - 1e-12))
    while xbar_power(d, n, L) < p1 - 1e-12:
        n += 1
    while n > 1 and xbar_power(d, n - 1, L) >= p1 - 1e-12:
        n -= 1
    ach = xbar_power(d, n, L)
    lo = max(1, n - table_width)
    return {"n_required": n, "achieved_power": ach, "achieved_power_within_m": 1 - (1 - ach) ** within_m, "arl1": 1 / ach,
            "table": [{"n": k, "power": xbar_power(d, k, L), "arl1": 1 / xbar_power(d, k, L)} for k in range(lo, n + table_width + 1)],
            "advice": "n above 25: consider an EWMA or CUSUM chart instead of larger subgroups" if n > 25 else None}


# ------------------------------------------------------------------ EWMA / CUSUM ARL with a shift

def ewma_arl(lam: float, L: float, shift: float = 0.0, states: int = 201) -> float:
    return _ewma_arl(lam, L, abs(float(shift)), states)


@functools.lru_cache(maxsize=512)
def _ewma_arl(lam: float, L: float, shift: float, states: int) -> float:
    """ARL of the two-sided steady-state EWMA when the mean of the (unit-variance) points is `shift` (Brook-Evans chain, start at the centre)."""
    from app.spc.charts_time_weighted import validate_design
    validate_design(lam, L)
    H = L * math.sqrt(lam / (2.0 - lam))
    w = 2.0 * H / states
    edges = -H + w * np.arange(states + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    base = (1.0 - lam) * mids[:, None] + lam * shift
    R = stats.norm.cdf((edges[None, 1:] - base) / lam) - stats.norm.cdf((edges[None, :-1] - base) / lam)
    return float(np.linalg.solve(np.eye(states) - R, np.ones(states))[states // 2])


def cusum_arl(k: float, h: float, shift: float = 0.0, states: int = 200) -> float:
    return _cusum_arl(k, h, abs(float(shift)), states)


@functools.lru_cache(maxsize=512)
def _cusum_arl(k: float, h: float, shift: float, states: int) -> float:
    """Two-sided tabular CUSUM ARL for mean `shift`: 1/ARL = 1/ARL+ + 1/ARL- with ARL+ at +shift and ARL- at -shift."""
    from app.spc.charts_time_weighted import validate_cusum
    validate_cusum(k, h)

    def one(delta):
        d = h / (2 * states - 1)
        reps = 2.0 * d * np.arange(states)
        up = (2 * np.arange(states) + 1) * d
        lo = np.concatenate([[-np.inf], (2 * np.arange(1, states) - 1) * d])
        R = stats.norm.cdf(up[None, :] - reps[:, None] + k - delta) - stats.norm.cdf(lo[None, :] - reps[:, None] + k - delta)
        return float(np.linalg.solve(np.eye(states) - R, np.ones(states))[0])
    return 1.0 / (1.0 / one(shift) + 1.0 / one(-shift))


# ------------------------------------------------------------------ 98 combined rules

# rule code -> (k points beyond threshold t (in sigma) within the last m points, all on the same side)
RULES: dict[str, tuple[int, int, float]] = {
    "WE1": (1, 1, 3.0), "WE2": (2, 3, 2.0), "WE3": (4, 5, 1.0), "WE4": (8, 8, 0.0),
    "N1": (1, 1, 3.0), "N2": (9, 9, 0.0), "N5": (2, 3, 2.0), "N6": (4, 5, 1.0),
    "A7": (7, 7, 0.0), "WG22": (2, 2, 2.0), "WG41": (4, 4, 1.0), "WG10": (10, 10, 0.0),
}
# engine rule code -> key of RULES above (rules that are not "k of m beyond t sigma" patterns have no exact Markov chain here)
ENGINE_TO_ARL = {"beyond_limit": "WE1", "R1_BEYOND_3S": "WE1", "WG_1_3S": "WE1", "R2_2OF3_2S": "WE2", "R3_4OF5_1S": "WE3", "R4_RUN_8": "WE4",
                 "R5_RUN_9": "N2", "AIAG_RUN_7": "A7", "WG_2_2S": "WG22", "WG_4_1S": "WG41", "WG_10_X": "WG10"}
_EDGES = np.array([-np.inf, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, np.inf])      # eight zones 0..7
_ZONE_LO = _EDGES[:-1]
_ZONE_HI = _EDGES[1:]


def _indicator(zone: int, t: float, side: int) -> bool:
    """Is every value of the zone beyond `t` sigma on `side` (+1 above, -1 below)? t = 0 means simply on that side of the centre."""
    return bool(_ZONE_LO[zone] >= t) if side > 0 else bool(_ZONE_HI[zone] <= -t)


def _spec(rules: list[str]):
    bad = [r for r in rules if r not in RULES]
    if bad:
        raise BadArgument(f"unsupported rule(s) {bad}; supported: {sorted(RULES)}")
    if not rules:
        raise BadArgument("give at least one rule")
    return [(r, *RULES[r]) for r in dict.fromkeys(rules)]


def _canon(zone: int, lag: int, specs) -> int:
    """Representative zone for a point `lag` places back: zones that no rule still on its window can tell apart are merged."""
    ts = {(t, s) for (_, k, m, t) in specs if m > lag for s in (1, -1)}
    key = tuple(_indicator(zone, t, s) for t, s in sorted(ts))
    for z in range(8):
        if tuple(_indicator(z, t, s) for t, s in sorted(ts)) == key:
            return z
    return zone


def _combined(rules_key: tuple, shift: float):
    """Cached by rule set, shift and constants version (a new constants version never serves an old result)."""
    return _combined_cached(rules_key, shift, _constants.CONSTANTS_VERSION)


@functools.lru_cache(maxsize=64)
def _combined_cached(rules_key: tuple, shift: float, constants_version):
    specs = _spec(list(rules_key))
    M = max(m for (_, _, m, _) in specs)
    p = stats.norm.cdf(_ZONE_HI - shift) - stats.norm.cdf(_ZONE_LO - shift)
    p[np.isnan(p)] = 0.0
    canon = {(z, lag): _canon(z, lag, specs) for z in range(8) for lag in range(0, M + 1)}

    def signals(hist: tuple, z: int) -> bool:
        win = (z,) + hist                                        # most recent first
        for (_, k, m, t) in specs:
            for s in (1, -1):
                if sum(_indicator(w, t, s) for w in win[:m]) >= k:
                    return True
        return False

    index: dict[tuple, int] = {(): 0}
    order = [()]
    rows, cols, vals = [], [], []
    i = 0
    while i < len(order):
        hist = order[i]
        for z in range(8):
            if p[z] <= 0 or signals(hist, z):
                continue
            nh = tuple(canon[(w, j + 1)] for j, w in enumerate(((z,) + hist)[: M - 1]))
            if nh not in index:
                index[nh] = len(order)
                order.append(nh)
            rows.append(i)
            cols.append(index[nh])
            vals.append(p[z])
        i += 1
    n = len(order)
    Q = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = (sparse.identity(n, format="csc") - Q).tocsc()
    x = spsolve(A, np.ones(n))
    m2 = 2 * spsolve(A, x) - x
    return float(x[0]), float(math.sqrt(max(0.0, m2[0] - x[0] ** 2))), n


def combined_false_alarm_rate_of_several_rules(rules: list[str], shift: float = 0.0) -> dict:
    """Exact ARL of the enabled rules for independent normal points (mean `shift` in sigma units), from the Markov chain over the (merged)
    recent-zone history: each rule is 'k of the last m points beyond t sigma on one side'. Supported codes: WE1-WE4 and N1, N2, N5, N6; others ->
    ValueError. se is 0 (exact); use simulate_arl() for the seeded cross-check."""
    spec = _spec(rules)
    names = tuple(r for r, *_ in spec)
    arl, sd, n = _combined(names, float(shift))
    base = _combined(("WE1",), float(shift))[0]
    return {"rules": list(names), "shift": shift, "arl": arl, "arl0": arl if shift == 0 else None, "sdrl": sd, "se": 0.0, "method": "markov", "states": n,
            "false_alarms_per_1000_points": 1000.0 / arl if shift == 0 else None, "vs_rule1_only": base / arl}


MAX_SIM_RUNS = 1_000_000
SIM_SEED = 12345


def simulate_arl(rules: list[str], shift: float = 0.0, n_runs: int = 200000, seed: int = SIM_SEED, max_steps: int = 20000) -> dict:
    """Monte-Carlo run lengths (vectorised over runs, fixed seed) for the same rules; returns the mean and its standard error. n_runs is capped at
    MAX_SIM_RUNS (BadArgument above)."""
    if isinstance(n_runs, bool) or int(n_runs) != n_runs or not 2 <= n_runs <= MAX_SIM_RUNS:
        raise BadArgument(f"n_runs must be a whole number between 2 and {MAX_SIM_RUNS}")
    specs = _spec(rules)
    M = max(m for (_, _, m, _) in specs)
    rng = np.random.default_rng(seed)
    hist = np.full((n_runs, M), np.nan)                       # most recent first, NaN = no point yet; only runs still alive are kept
    length = np.zeros(n_runs)
    ids = np.arange(n_runs)
    step = 0
    while len(ids) and step < max_steps:
        step += 1
        z = rng.standard_normal(len(ids)) + shift
        hist[:, 1:] = hist[:, :-1]
        hist[:, 0] = z
        sig = np.zeros(len(ids), bool)
        for (_, k, m, t) in specs:
            w = hist[:, :m]
            up, dn = ((w > 0), (w < 0)) if t == 0.0 else ((w > t), (w < -t))
            sig |= (up.sum(axis=1) >= k) | (dn.sum(axis=1) >= k)
        length[ids[sig]] = step
        keep = ~sig
        ids, hist = ids[keep], hist[keep]
    length[ids] = max_steps
    alive = ids
    return {"arl": float(length.mean()), "se": float(length.std(ddof=1) / math.sqrt(n_runs)), "n_runs": n_runs, "seed": seed, "censored": int(len(alive))}
