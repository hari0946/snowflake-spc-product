# Explain in a note what this file does: EWMA and CUSUM charts, which give recent readings more weight, using only maths with no database or clock.
"""Time-weighted control charts. Pure, synchronous, float64, no I/O, no clock.

EWMA chart:  z_i = lambda x_i + (1 - lambda) z_(i-1),  z_0 = mu0  (TARGET if set, otherwise the baseline mean)
  limits at point i:  mu0 +/- L sigma sqrt( lambda / (2 - lambda) * [1 - (1 - lambda)^(2 i)] )     (exact, time-varying)
  sigma is the within sigma of the plotted statistic: MR_bar / d2(2) for individuals, sigma_w / sqrt(n) for subgroup means.
  0.01 <= lambda <= 1 (lambda = 1 is a Shewhart chart; lambda < 0.01 makes the band collapse and is rejected), L > 0. i counts the
  points since the last restart.
EWMA steady-state limits:  mu0 +/- L sigma sqrt(lambda / (2 - lambda))  (the i -> infinity limit of the exact expression).
"""
# Import functools, used to remember results of slow calculations.
import functools
# Import math for logs and rounding up.
import math
# Import dataclass, a short way to define simple classes that only hold data.
from dataclasses import dataclass
# Import Sequence, a type name for ordered lists.
from typing import Sequence

# Import numpy, the maths library for lists of numbers.
import numpy as np
# Import pandas, used for time stamps.
import pandas as pd

# Import the custom errors this file raises.
from app.errors import BadArgument, InsufficientData, ZeroVariance
# Import the table of SPC constants such as d2.
from app.spc import constants


# Set the smallest allowed smoothing weight lambda.
MIN_LAMBDA = 0.01
# Set the tolerance that tells when the exact limits are close enough to the steady-state limits.
CONVERGENCE_TOL = 0.02       # the exact limits are within 1 % of the steady-state ones once (1 - lambda)^(2 i) < 0.02


# Define a helper that checks the EWMA design numbers.
def validate_design(lam: float, L: float) -> None:
    # Check whether lambda is not a finite number between 0.01 and 1.
    if not (isinstance(lam, (int, float)) and np.isfinite(lam) and MIN_LAMBDA <= lam <= 1.0):
        # If so, stop with an error.
        raise ValueError("lambda must satisfy 0.01 <= lambda <= 1")
    # Check whether L is not a finite number above 0.
    if not (isinstance(L, (int, float)) and np.isfinite(L) and L > 0.0):
        # If so, stop with an error.
        raise ValueError("L must be > 0")


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of an EWMA chart.
class EwmaResult:
    # The smoothed value at each point.
    z: list[float]
    # The upper limit at each point.
    ucl: list[float]
    # The lower limit at each point.
    lcl: list[float]
    # The number of points since the last restart.
    i: list[int]                 # points since the last restart (1-based)
    # The signal at each point: high, low or none.
    signal: list[str | None]     # 'high' | 'low' | None
    # Whether the chart restarted at each point.
    restarted: list[bool]        # True where an EWMA restart (at mu0, i = 1) happened


# Define the function that gives the half width of the limits at point i.
def ewma_half_width(i: int, sigma: float, lam: float, L: float) -> float:
    # Explain in a note the formula.
    """L sigma sqrt(lambda / (2 - lambda) (1 - (1 - lambda)^(2 i)))."""
    # Return the half width, which grows with i until it settles.
    return float(L * sigma * np.sqrt(lam / (2.0 - lam) * (1.0 - (1.0 - lam) ** (2 * i))))


# Define the function that gives the half width of the limits once they have settled.
def steady_state_half_width(sigma: float, lam: float, L: float) -> float:
    # Explain in a note the formula.
    """L sigma sqrt(lambda / (2 - lambda))."""
    # Return the settled half width.
    return float(L * sigma * np.sqrt(lam / (2.0 - lam)))


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the settled limits.
class SteadyStateLimits:
    # The upper limit.
    ucl: float
    # The lower limit.
    lcl: float
    # The half width.
    half_width: float
    # The first point from which the exact limits are within 1 percent of these.
    converged_at_i: int      # first i from which the exact limits are within 1 % of the steady-state ones


# Define the function that calculates the settled EWMA limits.
def ewma_steady_state_limits(mu0: float, sigma: float, lam: float, L: float) -> SteadyStateLimits:
    # Explain in a note what the limits are and when errors are raised.
    """EWMA steady-state (asymptotic) limits mu0 +/- L sigma sqrt(lambda / (2 - lambda)), the i -> infinity limit of the exact
    expression, and the point count from which the exact limits are within 1 %: the smallest i with (1 - lambda)^(2 i) < 0.02, i.e.
    ceil(ln 0.02 / (2 ln(1 - lambda))) (9 for lambda = 0.2, 19 for lambda = 0.1; 1 for lambda = 1, where the limits are mu0 +/- L
    sigma from the start). lambda < 0.01 is rejected; sigma = 0 raises ZeroVariance. Not rounded."""
    # Import math again, locally.
    import math
    # Check that lambda and L are valid.
    validate_design(lam, L)
    # Check whether sigma is not finite or is negative.
    if not np.isfinite(sigma) or sigma < 0:
        # If so, stop with an error.
        raise ValueError("sigma must be finite and >= 0")
    # Check whether sigma is zero.
    if sigma == 0.0:
        # If so, stop with an error because no limits can be set.
        raise ZeroVariance("sigma is 0, so no EWMA limits can be set")
    # Calculate the half width.
    half = steady_state_half_width(sigma, lam, L)
    # Calculate from which point the exact limits have settled.
    conv = 1 if lam == 1.0 else int(math.ceil(math.log(CONVERGENCE_TOL) / (2.0 * math.log(1.0 - lam))))
    # Return the upper and lower limits, the half width and that point.
    return SteadyStateLimits(mu0 + half, mu0 - half, half, max(1, conv))


# Define the function that builds an EWMA chart from readings in time order.
def ewma_chart(values, times, mu0: float, sigma: float, lam: float, L: float, reset_times: Sequence = (),
               # These inputs choose how a point is compared with a limit and which form of limit to use.
               comparison: str = "strict", limit_form: str = "exact") -> EwmaResult:
    # Explain in a note how signals, restarts and the limit forms work.
    """EWMA of the readings in time order with exact time-varying limits. A point is a signal when z is above its UCL ('high') or
    below its LCL ('low') (strict, or inclusive with comparison='inclusive'). Zone and run rules are never applied to EWMA values.
    After a signal the chart keeps running until a reset event (reset_times: STARTED_AT of corrective-action events) later than
    the signal has happened; at the first point at or after that event the EWMA restarts at mu0 with i = 1. sigma = 0 raises
    ZeroVariance. limit_form 'steady_state' uses the constant steady-state limits only from converged_at_i (the point where the exact limits are within 1 % of them); earlier points keep the exact limits (the route switches, it does not refuse).
    Not rounded."""
    # Check that lambda and L are valid.
    validate_design(lam, L)
    # Check whether the limit form is not one of the two allowed.
    if limit_form not in ("exact", "steady_state"):
        # If so, stop with an error.
        raise ValueError("limit_form must be 'exact' or 'steady_state'")
    # Check whether the comparison is not one of the two allowed.
    if comparison not in ("strict", "inclusive"):
        # If so, stop with an error.
        raise ValueError("comparison must be 'strict' or 'inclusive'")
    # Check whether sigma is not finite or is negative.
    if not np.isfinite(sigma) or sigma < 0:
        # If so, stop with an error.
        raise ValueError("sigma must be finite and >= 0")
    # Check whether sigma is zero.
    if sigma == 0.0:
        # If so, stop with an error because no limits can be set.
        raise ZeroVariance("sigma is 0, so no EWMA limits can be set")
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a series of date and time values.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Check that the values are finite and have one time each.
    if x.ndim != 1 or len(x) != len(t) or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence with one time each")
    # Sort the times of reset events.
    resets = sorted(pd.Timestamp(r) for r in reset_times)
    # Start the smoothed value at the target, the point count at zero and no pending signal.
    z_prev, i, pending = float(mu0), 0, None
    # Work out from which point the settled limits can be used.
    conv_at = 1 if lam == 1.0 else max(1, int(math.ceil(math.log(CONVERGENCE_TOL) / (2.0 * math.log(1.0 - lam)))))
    # Start an empty result.
    out = EwmaResult([], [], [], [], [], [])
    # Loop over each reading with its time.
    for xk, tk in zip(x, t):
        # Assume no restart at this point.
        restarted = False
        # Check whether a signal is waiting for a reset event.
        if pending is not None:
            # Find the first reset event after that signal.
            ev = next((r for r in resets if r > pending), None)
            # Check whether that event has happened by now.
            if ev is not None and ev <= tk:
                # If so, restart the chart at the target.
                z_prev, i, pending, restarted = float(mu0), 0, None, True
        # Count this point.
        i += 1
        # Calculate the new smoothed value.
        z = lam * float(xk) + (1.0 - lam) * z_prev
        # steady-state limits only from the point where the exact limits have converged to them; before that the exact limits are used
        # Choose the half width, settled or exact.
        half = (steady_state_half_width(sigma, lam, L) if (limit_form == "steady_state" and i >= conv_at) else ewma_half_width(i, sigma, lam, L))
        # Calculate the upper and lower limits.
        ucl, lcl = mu0 + half, mu0 - half
        # Check whether the point is above the upper limit.
        hi = z >= ucl if comparison == "inclusive" else z > ucl
        # Check whether the point is below the lower limit.
        lo = z <= lcl if comparison == "inclusive" else z < lcl
        # Choose the signal: high, low or none.
        sig = "high" if hi else "low" if lo else None
        # Check whether there is a signal and none is pending.
        if sig and pending is None:
            # If so, remember when the signal happened.
            pending = tk
        # Store the smoothed value, limits, count and signal for this point.
        out.z.append(z); out.ucl.append(ucl); out.lcl.append(lcl); out.i.append(i); out.signal.append(sig)
        # Store whether the chart restarted here.
        out.restarted.append(restarted)
        # Keep this value for the next point.
        z_prev = z
    # Return the result.
    return out


# Remember the results of this function, up to 256 different inputs.
@functools.lru_cache(maxsize=256)
# Define the function that calculates the average run length of the in-control EWMA.
def ewma_arl0(lam: float, L: float, states: int = 201) -> float:
    # Explain in a note how it is calculated.
    """In-control average run length of the two-sided steady-state EWMA (limits +/- L sqrt(lambda / (2 - lambda)) in sigma units)
    for independent standard normal data, by the Brook-Evans Markov chain: the in-control band is cut into `states` cells; a cell
    at midpoint c moves to (1 - lambda) c + lambda x, x ~ N(0, 1); ARL = solution of (I - R) ARL = 1 from the middle cell."""
    # Import the normal distribution.
    from scipy.stats import norm
    # Check that lambda and L are valid.
    validate_design(lam, L)
    # Calculate the half width in sigma units.
    H = L * float(np.sqrt(lam / (2.0 - lam)))
    # Calculate the width of each cell.
    w = 2.0 * H / states
    # Calculate the edges of the cells.
    edges = -H + w * np.arange(states + 1)
    # Calculate the middle of each cell.
    mids = 0.5 * (edges[:-1] + edges[1:])
    # Calculate where each cell moves to before the new reading.
    shifted = (1.0 - lam) * mids[:, None]
    # Calculate the chance of moving from each cell to each other cell.
    R = norm.cdf((edges[None, 1:] - shifted) / lam) - norm.cdf((edges[None, :-1] - shifted) / lam)
    # Solve for the average run length from each cell.
    arl = np.linalg.solve(np.eye(states) - R, np.ones(states))
    # Return the value from the middle cell.
    return float(arl[states // 2])


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the baseline of an EWMA chart.
class EwmaBaseline:
    # The number of baseline points.
    n: int                   # baseline plotted points (readings, or subgroups)
    # The mean of the plotted statistic.
    mean: float              # mean of the plotted statistic
    # The sigma of the plotted statistic.
    sigma: float             # sigma of the plotted statistic
    # The method used to estimate sigma.
    sigma_method: str        # 'ewma_mr' | 'ewma_rbar' | 'ewma_sbar'


# Define the function that finds the baseline of an EWMA chart of single readings.
def ewma_baseline_individuals(values) -> EwmaBaseline:
    # Explain in a note the formula and the error.
    """Individuals: sigma = MR_bar / d2(2) (d2(2) = 1.128379). Fewer than 2 readings raise InsufficientData(n, 2)."""
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Check whether there are fewer than 2 readings.
    if len(x) < 2:
        # If so, stop with an insufficient data error.
        raise InsufficientData(len(x), 2)
    # Estimate sigma from the average moving range.
    sigma = float(np.mean(np.abs(np.diff(x))) / constants.d2(2))
    # Check whether sigma is zero.
    if sigma == 0.0:
        # If so, stop with an error because no limits can be set.
        raise ZeroVariance("The moving ranges are 0, so no EWMA limits can be set")
    # Return the baseline.
    return EwmaBaseline(len(x), float(np.mean(x)), sigma, "ewma_mr")


# Define the function that finds the baseline of an EWMA chart of subgroup means.
def ewma_baseline_subgroups(xbar, r, s, n) -> EwmaBaseline:
    # Explain in a note the formulas and the errors.
    """Subgroup means: sigma_xbar = sigma_w / sqrt(n) with sigma_w = R_bar / d2(n) for equal n of 2..8 and S_bar / c4(n) above 8
    (the sigma-estimates convention). Unequal sizes raise 409 UNEQUAL_SUBGROUP_SIZE, n = 1 raises InvalidInput."""
    # Import the check that all subgroups have the same size.
    from app.spc.charts_variables import check_constant_size
    # Import the c4 factor.
    from app.spc.subgroups import c4_n
    # Turn the averages into a list of numbers.
    x = np.asarray(xbar, dtype="float64")
    # Check whether there are none.
    if len(x) == 0:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Check the subgroup size and take it.
    size = check_constant_size(n)
    # Check whether the size is 8 or less.
    if size <= 8:
        # If so, estimate the within sigma from the ranges.
        sigma_w, method = float(np.mean(np.asarray(r, dtype="float64"))) / constants.d2(size), "ewma_rbar"
    # Otherwise, use standard deviations.
    else:
        # Estimate the within sigma from the standard deviations.
        sigma_w, method = float(np.mean(np.asarray(s, dtype="float64"))) / c4_n(size), "ewma_sbar"
    # Check whether sigma is zero.
    if sigma_w == 0.0:
        # If so, stop with an error because no limits can be set.
        raise ZeroVariance("Every subgroup has zero spread, so no EWMA limits can be set")
    # Return the baseline with the sigma of a subgroup average.
    return EwmaBaseline(len(x), float(np.mean(x)), sigma_w / float(np.sqrt(size)), method)


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of a CUSUM chart.
class CusumResult:
    # The upper cumulative sum at each point.
    c_plus: list[float]
    # The lower cumulative sum at each point.
    c_minus: list[float]
    # The count of consecutive points with the upper sum above zero.
    n_plus: list[int]            # consecutive points with C+ > 0
    # The same count for the lower sum.
    n_minus: list[int]
    # The signal at each point: high, low or none.
    signal: list[str | None]     # 'high' (C+ > H) | 'low' (C- > H) | None
    # Whether the chart restarted at each point.
    restarted: list[bool]
    # The estimated size of the shift at the first signal of the latest run.
    shift_estimate: float | None # at the first signal of the latest run


# Define a helper that checks the CUSUM design numbers.
def validate_cusum(k: float, h: float) -> None:
    # Check whether k is not a finite number above 0.
    if isinstance(k, bool) or not (isinstance(k, (int, float)) and np.isfinite(k) and k > 0.0):
        # If so, stop with an error.
        raise BadArgument("k must be a finite number > 0")
    # Check whether h is not a finite number above 0.
    if isinstance(h, bool) or not (isinstance(h, (int, float)) and np.isfinite(h) and h > 0.0):
        # If so, stop with an error.
        raise BadArgument("h must be a finite number > 0")


# Define the function that builds a two-sided tabular CUSUM chart.
def tabular_cusum(values, times, mu0: float, sigma: float, k: float, h: float, reset_times: Sequence = (), c0: float = 0.0) -> CusumResult:
    # Explain in a note the formulas and how restarts and the shift estimate work.
    """Two-sided tabular CUSUM. K = k sigma, H = h sigma. C+_i = max(0, x_i - (mu0 + K) + C+_(i-1)),
    C-_i = max(0, (mu0 - K) - x_i + C-_(i-1)), C+_0 = C-_0 = 0. N+ / N- count the consecutive points with C > 0. A point is a signal
    when C+ > H or C- > H (strict). After a signal the totals keep growing until a reset event later than the signal; the counters
    then restart at 0 at the first point at or after the event (never silently). Shift estimate at the first signal of the latest
    run: mu0 + K + C+/N+ (or mu0 - K - C-/N-). Run and zone rules never apply. sigma = 0 raises ZeroVariance. Not rounded."""
    # Check that k and h are valid.
    validate_cusum(k, h)
    # Check whether sigma is not finite or is negative.
    if not np.isfinite(sigma) or sigma < 0:
        # If so, stop with an error.
        raise ValueError("sigma must be finite and >= 0")
    # Check whether sigma is zero.
    if sigma == 0.0:
        # If so, stop with an error because no limits can be set.
        raise ZeroVariance("sigma is 0, so no CUSUM limits can be set")
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a series of date and time values.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Check that the values are finite and have one time each.
    if x.ndim != 1 or len(x) != len(t) or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence with one time each")
    # Calculate the reference value K and the decision interval H.
    K, H = k * sigma, h * sigma
    # Sort the times of reset events.
    resets = sorted(pd.Timestamp(r) for r in reset_times)
    # Start both sums at the head start, which is zero for an ordinary CUSUM.
    cp = cm = float(c0)                 # head start (fast initial response); 0 for the ordinary CUSUM
    # Start both counters at zero.
    npl = nm = 0
    # Start with no pending signal.
    pending = None
    # Start with no shift estimate.
    shift = None
    # Start with the first signal of the run not yet seen.
    first_signal_of_run = False
    # Start an empty result.
    out = CusumResult([], [], [], [], [], [], None)
    # Loop over each reading with its time.
    for xk, tk in zip(x, t):
        # Assume no restart at this point.
        restarted = False
        # Check whether a signal is waiting for a reset event.
        if pending is not None:
            # Find the first reset event after that signal.
            ev = next((r for r in resets if r > pending), None)
            # Check whether that event has happened by now.
            if ev is not None and ev <= tk:
                # If so, set both sums back to the head start.
                cp = cm = float(c0)
                # Set both counters back to zero.
                npl = nm = 0
                # Clear the pending signal and mark the restart.
                pending, restarted, first_signal_of_run = None, True, False
        # Update the upper sum.
        cp = max(0.0, float(xk) - (mu0 + K) + cp)
        # Update the lower sum.
        cm = max(0.0, (mu0 - K) - float(xk) + cm)
        # Update the upper counter.
        npl = npl + 1 if cp > 0 else 0
        # Update the lower counter.
        nm = nm + 1 if cm > 0 else 0
        # Choose the signal: high, low or none.
        sig = "high" if cp > H and cp >= cm else "low" if cm > H else "high" if cp > H else None
        # Check whether there is a signal and none is pending.
        if sig and pending is None:
            # If so, remember when it happened.
            pending = tk
            # Estimate the size of the shift.
            shift = (mu0 + K + cp / npl) if sig == "high" else (mu0 - K - cm / nm)
        # Store the sums and counters for this point.
        out.c_plus.append(cp); out.c_minus.append(cm); out.n_plus.append(npl); out.n_minus.append(nm)
        # Store the signal and whether the chart restarted.
        out.signal.append(sig); out.restarted.append(restarted)
    # Return the result with the shift estimate.
    return CusumResult(out.c_plus, out.c_minus, out.n_plus, out.n_minus, out.signal, out.restarted, shift)


# Set the number of points after a start within which a signal counts as a start-up signal.
START_UP_POINTS = 3          # a signal within this many points of the (re)start is labelled a start-up signal


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of a fast initial response CUSUM.
class FirCusumResult:
    # The CUSUM result.
    cusum: CusumResult
    # The head start fraction.
    fir_fraction: float
    # The head start the sums begin at.
    c0: float                           # the head start H f the totals begin (and restart) at
    # The number of each point since the last restart.
    index_in_segment: list[int]         # 1-based point number since the last (re)start, so the UI can mark head-start points
    # Whether each point is a start-up signal.
    start_up_signal: list[bool]         # a signal in the first START_UP_POINTS points after a (re)start


# Define the function that builds a CUSUM with a head start.
def cusum_with_fast_initial_response(values, times, mu0: float, sigma: float, k: float, h: float, fir_fraction: float = 0.5, reset_times: Sequence = ()) -> FirCusumResult:
    # Explain in a note what the head start does and which values are allowed.
    """Tabular CUSUM with a head start: C+_0 = C-_0 = c0 = f H (H = h sigma, f = fir_fraction in [0, 1), default 0.5); the recursion is otherwise unchanged, and a restart
    after a corrective action returns the totals to c0. f = 0 is the ordinary CUSUM. f outside [0, 1) -> ValueError (400); f >= 1 would signal immediately."""
    # Check whether the fraction is not a number from 0 up to but not including 1.
    if isinstance(fir_fraction, bool) or not (isinstance(fir_fraction, (int, float)) and np.isfinite(fir_fraction) and 0.0 <= fir_fraction < 1.0):
        # If so, stop with an error.
        raise BadArgument(f"fir_fraction must satisfy 0 <= f < 1 (f >= 1 would signal immediately), got {fir_fraction!r}")
    # Check that k and h are valid.
    validate_cusum(k, h)
    # Calculate the head start.
    c0 = fir_fraction * h * sigma
    # Build the CUSUM chart starting from that head start.
    res = tabular_cusum(values, times, mu0, sigma, k, h, reset_times, c0=c0)
    # Start an empty list of numbers and a counter.
    idx, i = [], 0
    # Loop over whether each point restarted.
    for restarted in res.restarted:
        # Number the point, starting again at 1 after a restart.
        i = 1 if restarted else i + 1
        # Keep the number.
        idx.append(i)
    # Return the result, marking signals within the first few points as start-up signals.
    return FirCusumResult(res, float(fir_fraction), float(c0), idx, [bool(s is not None and ix <= START_UP_POINTS) for s, ix in zip(res.signal, idx)])


# Remember the results of this function, up to 256 different inputs.
@functools.lru_cache(maxsize=256)
# Define the function that calculates the average run length of the in-control CUSUM.
def cusum_arl0(k: float, h: float, states: int = 200) -> float:
    # Explain in a note how it is calculated.
    """Two-sided in-control ARL of the tabular CUSUM for independent standard normal data: the one-sided ARL+ from the Brook-Evans
    Markov chain on C+_i = max(0, C+_(i-1) + z - k) (signal when C+ > h), combined with the symmetric lower side as
    1/ARL = 1/ARL+ + 1/ARL- = 2/ARL+ (the usual approximation)."""
    # Import the normal distribution.
    from scipy.stats import norm
    # Check that k and h are valid.
    validate_cusum(k, h)
    # Set the number of states.
    m = states
    # Calculate the width of a cell.
    d = h / (2 * m - 1)
    # Calculate the middle of each state.
    reps = 2.0 * d * np.arange(m)                           # state 0 stands for C = 0; state j for the cell ((2j-1)d, (2j+1)d)
    # Calculate the upper edge of each cell.
    up = (2 * np.arange(m) + 1) * d
    # Calculate the lower edge of each cell.
    lo = np.concatenate([[-np.inf], (2 * np.arange(1, m) - 1) * d])
    # Calculate the chance of moving from each state to each other state.
    R = norm.cdf(up[None, :] - reps[:, None] + k) - norm.cdf(lo[None, :] - reps[:, None] + k)
    # Solve for the average run length from the zero state.
    arl_plus = float(np.linalg.solve(np.eye(m) - R, np.ones(m))[0])
    # Return half of it to cover both sides.
    return arl_plus / 2.0


# Set the most points the V-mask arms may show.
VMASK_MAX_ARM_POINTS = 500


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of a V-mask CUSUM.
class VMaskResult:
    # The cumulative sum of the current segment.
    s: list[float]               # cumulative sum S_i = sum_{j <= i} (x_j - mu0) of the current segment
    # The sample number within the segment.
    i: list[int]                 # sample number within the segment (1-based)
    # The upper tabular sum.
    c_plus: list[float]          # max_{0 <= j <= i} (S_i - S_j - K (i - j)): the tabular C+_i
    # The lower tabular sum.
    c_minus: list[float]         # max_{0 <= j <= i} (S_j - S_i - K (i - j)): the tabular C-_i
    # The signal at each point: high, low or none.
    signal: list[str | None]     # 'high' (some j: S_i - S_j - K (i - j) > H) | 'low' | None
    # Whether the chart restarted at each point.
    restarted: list[bool]
    # The V-mask at the latest point.
    mask: dict | None            # V-mask on the latest point


# Define the function that builds a V-mask CUSUM.
def v_mask_cusum(values, times, mu0: float, sigma: float, k: float, h: float, reset_times: Sequence = ()) -> VMaskResult:
    # Explain in a note how the mask works and which errors can be raised.
    """V-mask presentation of the CUSUM. S_i = sum_{j <= i} (x_j - mu0), S_0 = 0. A signal exists at i when for some earlier j < i (j = 0
    included) S_i - S_j - K (i - j) > H (upward shift) or S_j - S_i - K (i - j) > H (downward), K = k sigma, H = h sigma; this is exactly
    the tabular C+ > H / C- > H (the C values are the maxima over j). The mask sits on the latest point (i, S_i) with its vertex
    d = H / K = h / k samples ahead and arms of slope +/-K per sample: arm points [j, S_i +/- (H + K (i - j))] for j = i down to the first
    sample (at most 500 samples back). Signals come from this arithmetic, never from pixel geometry. A reset event after a signal
    restarts S at 0 and i at 1 (as for the tabular chart). k = 0 has no mask (d = infinity) and raises ValueError;
    sigma = 0 raises ZeroVariance. Not rounded."""
    # Check that k and h are valid.
    validate_cusum(k, h)
    # Check whether k is zero.
    if k == 0.0:
        # If so, stop with an error because the mask needs k above zero.
        raise ValueError("a V-mask needs k > 0 (d = h / k)")
    # Check whether sigma is not finite or is negative.
    if not np.isfinite(sigma) or sigma < 0:
        # If so, stop with an error.
        raise ValueError("sigma must be finite and >= 0")
    # Check whether sigma is zero.
    if sigma == 0.0:
        # If so, stop with an error because no limits can be set.
        raise ZeroVariance("sigma is 0, so no CUSUM limits can be set")
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the times into a series of date and time values.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Check that the values are finite and have one time each.
    if x.ndim != 1 or len(x) != len(t) or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence with one time each")
    # Calculate the reference value K and the decision interval H.
    K, H = k * sigma, h * sigma
    # Sort the times of reset events.
    resets = sorted(pd.Timestamp(r) for r in reset_times)
    # Start the cumulative sum at zero.
    S = 0.0
    # Start the sample number at zero.
    i = 0
    # Start both tabular sums at zero.
    cp = cm = 0.0
    # Start with no pending signal.
    pending = None
    # Start the list of cumulative sums of the segment with zero.
    seg_S: list[float] = [0.0]
    # Start an empty result.
    out = VMaskResult([], [], [], [], [], [], None)
    # Loop over each reading with its time.
    for xk, tk in zip(x, t):
        # Assume no restart at this point.
        restarted = False
        # Check whether a signal is waiting for a reset event.
        if pending is not None:
            # Find the first reset event after that signal.
            ev = next((r for r in resets if r > pending), None)
            # Check whether that event has happened by now.
            if ev is not None and ev <= tk:
                # If so, set the sums and sample number back to zero and mark the restart.
                S, i, cp, cm, pending, restarted = 0.0, 0, 0.0, 0.0, None, True
                # Start the list of sums again.
                seg_S = [0.0]
        # Count this sample.
        i += 1
        # Add the reading's distance from the target to the cumulative sum.
        S += float(xk) - mu0
        # Keep the cumulative sum.
        seg_S.append(S)
        # Update the upper tabular sum.
        cp = max(0.0, cp + (float(xk) - mu0) - K)           # = max_j (S_i - S_j - K (i - j)), j = i giving 0
        # Update the lower tabular sum.
        cm = max(0.0, cm - (float(xk) - mu0) - K)
        # Choose the signal: high, low or none.
        sig = "high" if cp > H and cp >= cm else "low" if cm > H else "high" if cp > H else None
        # Check whether there is a signal and none is pending.
        if sig and pending is None:
            # If so, remember when it happened.
            pending = tk
        # Store the sum, sample number, tabular sums and signal for this point.
        out.s.append(S); out.i.append(i); out.c_plus.append(cp); out.c_minus.append(cm); out.signal.append(sig)
        # Store whether the chart restarted here.
        out.restarted.append(restarted)
    # Start with no mask.
    mask = None
    # Check whether there are any readings.
    if len(x):
        # If so, take the latest sample number and cumulative sum.
        a_i, a_s = out.i[-1], out.s[-1]
        # List the samples the mask arms will cover, at most 500 back.
        js = range(a_i, max(0, a_i - VMASK_MAX_ARM_POINTS), -1)
        # Build the mask with its anchor, the distance to its vertex and the slope of its arms,
        mask = {"anchor_i": a_i, "anchor_s": a_s, "lead_d": h / k, "slope_K": K,
                # the points of the upper arm,
                "upper_arm": [[j, a_s + H + K * (a_i - j)] for j in js],
                # and the points of the lower arm.
                "lower_arm": [[j, a_s - H - K * (a_i - j)] for j in js]}
    # Return the result with the mask.
    return VMaskResult(out.s, out.i, out.c_plus, out.c_minus, out.signal, out.restarted, mask)


# Define the function that finds signals directly from the definition, for checking.
def v_mask_signals_by_definition(s_values, K: float, H: float) -> list[str | None]:
    # Explain in a note what the test is.
    """The signal test written out as the row states it, for checking: S_0 = 0 and S_1.. given; a signal at i when some j < i has
    S_i - S_j - K (i - j) > H (high) or S_j - S_i - K (i - j) > H (low)."""
    # Start the sums with zero in front.
    S = [0.0] + list(s_values)
    # Start an empty list of signals.
    out = []
    # Loop over each sample.
    for i in range(1, len(S)):
        # Check whether any earlier sample makes an upward shift signal.
        up = any(S[i] - S[j] - K * (i - j) > H for j in range(i))
        # Check whether any earlier sample makes a downward shift signal.
        dn = any(S[j] - S[i] - K * (i - j) > H for j in range(i))
        # Add high, low or none.
        out.append("high" if up else "low" if dn else None)
    # Return the signals.
    return out


# Set the default Shewhart multiplier, 3.5.
DEFAULT_SHEWHART_L = 3.5


# List the fixed signal codes of the combined scheme.
COMBINED_CUSUM_CODES = ("CUSUM_HIGH", "CUSUM_LOW")      # fixed strings of the combined scheme; the Shewhart code is SHEWHART_<L_s>, e.g. SHEWHART_3_5


# Define the function that builds the Shewhart signal code for a multiplier.
def shewhart_code(L: float) -> str:
    # Explain in a note what the codes look like.
    """'SHEWHART_3_5' for L_s = 3.5, 'SHEWHART_3' for 3, 'SHEWHART_4_25' for 4.25."""
    # Return the code, with the dot replaced by an underscore.
    return "SHEWHART_" + f"{L:g}".replace(".", "_").replace("-", "m")


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of the combined scheme.
class CombinedResult:
    # The CUSUM result.
    cusum: CusumResult
    # The distance of each reading from the target in sigmas.
    z: list[float]                       # (x_i - mu0) / sigma
    # The Shewhart signal at each point: high, low or none.
    shewhart: list[str | None]           # 'high' | 'low' | None  (|x_i - mu0| > L_s sigma, strict)
    # Whether either method signalled at each point.
    signal: list[bool]                   # CUSUM or Shewhart


# Define the function that combines a Shewhart check with a CUSUM.
def combined_shewhart_and_cusum(values, times, mu0: float, sigma: float, k: float, h: float, L_s: float = DEFAULT_SHEWHART_L,
                                # This input lists the reset events.
                                reset_times: Sequence = ()) -> CombinedResult:
    # Explain in a note when a point signals and which errors can be raised.
    """Combined Shewhart-CUSUM scheme. A point signals when C+ > H or C- > H (the tabular CUSUM, K = k sigma, H = h sigma) or
    |x_i - mu0| > L_s sigma (strict; L_s = 3.5 by default). A Shewhart signal does not reset or otherwise touch the CUSUM totals. L_s must
    be > 0 (L_s < 3 raises the false-alarm rate sharply); sigma = 0 raises ZeroVariance. Not rounded."""
    # Check whether the Shewhart multiplier is not a finite number above 0.
    if isinstance(L_s, bool) or not (isinstance(L_s, (int, float)) and np.isfinite(L_s) and L_s > 0):
        # If so, stop with an error.
        raise BadArgument("L_s must be a finite number > 0")
    # Build the CUSUM chart.
    cu = tabular_cusum(values, times, mu0, sigma, k, h, reset_times)
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Calculate each reading's distance from the target.
    dev = x - mu0
    # Calculate each distance in sigmas.
    z = (dev / sigma).tolist()
    # Find the readings beyond the Shewhart limit.
    sh = ["high" if d > L_s * sigma else "low" if -d > L_s * sigma else None for d in dev]
    # Return the combined result.
    return CombinedResult(cu, z, sh, [bool(a or b) for a, b in zip(cu.signal, sh)])


# Remember the results of this function, up to 256 different inputs.
@functools.lru_cache(maxsize=256)
# Define the function that calculates the average run length of the combined scheme.
def combined_arl0(k: float, h: float, L_s: float, states: int = 200) -> float:
    # Explain in a note how it is calculated.
    """In-control ARL of the combined scheme for independent standard normal data: the one-sided CUSUM chain of cusum_arl0 in which a
    step with z > L_s is also a signal (the transition masses are cut at z <= L_s), combined with the symmetric lower side as
    1/ARL = 2/ARL+ (the usual approximation)."""
    # Import the normal distribution.
    from scipy.stats import norm
    # Check that k and h are valid.
    validate_cusum(k, h)
    # Check whether the Shewhart multiplier is not above zero.
    if not L_s > 0:
        # If so, stop with an error.
        raise ValueError("L_s must be > 0")
    # Set the number of states.
    m = states
    # Calculate the width of a cell.
    d = h / (2 * m - 1)
    # Calculate the middle of each state.
    reps = 2.0 * d * np.arange(m)
    # Calculate the upper edge of each cell.
    up = (2 * np.arange(m) + 1) * d
    # Calculate the lower edge of each cell.
    lo = np.concatenate([[-np.inf], (2 * np.arange(1, m) - 1) * d])
    # Calculate the chance of moving between states, cutting off steps that would be a Shewhart signal.
    R = (norm.cdf(np.minimum(up[None, :] - reps[:, None] + k, L_s)) - norm.cdf(np.minimum(lo[None, :] - reps[:, None] + k, L_s)))
    # Solve for the average run length and return half of it to cover both sides.
    return float(np.linalg.solve(np.eye(m) - R, np.ones(m))[0]) / 2.0


# Set the smallest number of readings for a prediction chart.
PRED_MIN_N = 30
# Set the allowed range of lambda.
PRED_LAMBDA_BOUNDS = (0.05, 0.95)
# Set a tiny number used to tell when lambda sits on a bound.
_BOUND_EPS = 1e-6


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of an EWMA prediction chart.
class EwmaPredictionResult:
    # The smoothing weight lambda.
    lam: float
    # The starting value.
    z0: float
    # The forecast of each reading.
    forecast: list[float]        # z_(t-1): the forecast of x_t (z_0 for the first reading)
    # The forecast error of each reading.
    error: list[float]           # e_t = x_t - z_(t-1)
    # The smoothed values.
    z: list[float]               # z_t
    # The sum of squared errors.
    sse: float                   # sum of e_t^2
    # The sigma of the errors, based on moving ranges so one outlier does not inflate it.
    sigma_e: float               # MR_bar(e) / d2(2): preferred to sqrt(SSE / n), which a single outlier inflates
    # The upper limit, 3 sigma of the errors above zero.
    ucl: float                   # + 3 sigma_e   (CL = 0)
    # The lower limit.
    lcl: float


# Define a helper that calculates the forecast errors.
def _prediction_errors(x: np.ndarray, lam: float, z0: float):
    # Start from the starting value.
    z = float(z0)
    # Start empty lists for forecasts, errors and smoothed values.
    fc, err, zs = [], [], []
    # Loop over each reading.
    for v in x:
        # Keep the forecast, which is the previous smoothed value.
        fc.append(z)
        # Keep the error, the reading minus the forecast.
        err.append(float(v) - z)
        # Update the smoothed value.
        z = lam * float(v) + (1.0 - lam) * z
        # Keep it.
        zs.append(z)
    # Return the forecasts, errors and smoothed values.
    return fc, err, zs


# Define the function that builds an EWMA prediction chart.
def ewma_prediction_chart(values, lam: float, z0: float | None = None, min_n: int = PRED_MIN_N) -> EwmaPredictionResult:
    # Explain in a note the formulas and the errors.
    """EWMA prediction (one-step-ahead forecast error) chart. z_t = lambda x_t + (1 - lambda) z_(t-1), forecast of x_t is z_(t-1),
    z_0 = the mean of the baseline readings unless given; e_t = x_t - z_(t-1) (the first reading's forecast is z_0, so it has an error).
    sigma_e = MR_bar(e) / d2(2); chart of the errors with CL 0 and limits +/- 3 sigma_e. Fewer than min_n (30) readings raise
    InsufficientData(n, min_n); sigma_e = 0 raises ZeroVariance. Not rounded."""
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Check that they are a finite one-dimensional list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check that lambda is a number above 0 and up to 1.
    if not (isinstance(lam, (int, float)) and np.isfinite(lam) and 0.0 < lam <= 1.0):
        # If not, stop with an error.
        raise ValueError("lambda must satisfy 0 < lambda <= 1")
    # Check whether there are too few readings.
    if len(x) < max(min_n, 3):
        # If so, stop with an insufficient data error.
        raise InsufficientData(len(x), max(min_n, 3))
    # Use the mean of the readings as the start, unless one was given.
    z0 = float(np.mean(x)) if z0 is None else float(z0)
    # Calculate the forecasts and errors.
    fc, err, zs = _prediction_errors(x, lam, z0)
    # Turn the errors into a list of numbers.
    e = np.asarray(err)
    # Estimate the sigma of the errors from their moving ranges.
    sigma_e = float(np.mean(np.abs(np.diff(e))) / constants.d2(2))
    # Check whether it is zero.
    if sigma_e == 0.0:
        # If so, stop with an error because no limits can be set.
        raise ZeroVariance("The forecast errors do not vary, so no limits can be set")
    # Return the result with limits at plus and minus 3 sigma.
    return EwmaPredictionResult(float(lam), z0, fc, err, zs, float(np.sum(e * e)), sigma_e, 3.0 * sigma_e, -3.0 * sigma_e)


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of fitting lambda.
class EwmaFit:
    # The best lambda.
    lam: float
    # The sum of squared errors at that lambda.
    sse: float
    # The sigma of the errors.
    sigma_e: float
    # The number of readings.
    n: int
    # Whether the best lambda is at one end of the allowed range.
    at_bound: bool
    # Which end it is at.
    bound: str | None            # 'lower' | 'upper' | None
    # A recommendation, such as the individuals chart when the data does not follow itself.
    recommendation: str | None   # 'I_MR' at the lower bound: the data are not positively autocorrelated


# Set the longest time the lambda search may take.
FIT_MAX_SECONDS = 20.0       # wall-clock cap on the lambda search
# Set the number of refinement steps.
FIT_MAX_ITERATIONS = 40      # golden-section refinement steps (after the 0.01 grid)


# Define the function that finds the best lambda for an EWMA prediction chart.
def fit_ewma_lambda(values, z0: float | None = None, min_n: int = PRED_MIN_N, max_seconds: float = FIT_MAX_SECONDS) -> EwmaFit:
    # Explain in a note how the search works and what the bounds mean.
    """lambda = argmin over [0.05, 0.95] of SSE(lambda) = sum e_t^2 on the baseline: a 0.01 grid, then a golden-section refinement
    between the neighbouring grid points. at_bound when the optimum sits on a bound: the lower bound means the data are not positively
    autocorrelated (an ordinary I-MR chart is recommended); the upper bound (lambda near 1) means a random walk, whose errors are the first
    differences. Fewer than min_n readings raise InsufficientData(n, min_n)."""
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Check that they are a finite one-dimensional list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether there are too few readings.
    if len(x) < max(min_n, 3):
        # If so, stop with an insufficient data error.
        raise InsufficientData(len(x), max(min_n, 3))
    # Use the mean of the readings as the start, unless one was given.
    z0 = float(np.mean(x)) if z0 is None else float(z0)
    # Read the allowed range of lambda.
    lo_b, hi_b = PRED_LAMBDA_BOUNDS

    # Import the time module to stop a search that takes too long.
    import time
    # Import the error raised when the search fails.
    from app.errors import OptimiserFailed
    # Work out when the search must stop.
    deadline = time.monotonic() + max_seconds

    # Define a helper that calculates the sum of squared errors for a lambda.
    def sse(l: float) -> float:
        # Check whether the time limit has passed.
        if time.monotonic() >= deadline:
            # If so, stop with an error saying the search took too long.
            raise OptimiserFailed(f"the lambda search exceeded its {max_seconds:g} s budget", "TIMEOUT")
        # Calculate the sum of squared errors.
        v = float(np.sum(np.square(_prediction_errors(x, l, z0)[1])))
        # Check whether it is not finite.
        if not np.isfinite(v):
            # If so, stop with an error.
            raise OptimiserFailed("the lambda search produced a non-finite SSE", "NON_FINITE")
        # Return the value.
        return v

    # Build a grid of lambda values in steps of 0.01.
    grid = np.round(np.arange(lo_b, hi_b + 1e-9, 0.01), 2)
    # Calculate the error for each value on the grid.
    vals = [sse(float(g)) for g in grid]
    # Find the best grid point.
    j = int(np.argmin(vals))
    # Take the grid points on each side of it.
    a, b = float(grid[max(j - 1, 0)]), float(grid[min(j + 1, len(grid) - 1)])
    # Calculate the golden ratio used for the refinement.
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    # Calculate the two inner test points.
    c, d = b - phi * (b - a), a + phi * (b - a)
    # Calculate the error at both.
    fc, fd = sse(c), sse(d)
    # Repeat the refinement a fixed number of times.
    for _ in range(FIT_MAX_ITERATIONS):
        # Check whether the left test point is better.
        if fc < fd:
            # If so, move the right end in.
            b, d, fd = d, c, fc
            # Calculate a new left test point.
            c = b - phi * (b - a)
            # Calculate its error.
            fc = sse(c)
        # Otherwise, the right test point is better.
        else:
            # Move the left end in.
            a, c, fc = c, d, fd
            # Calculate a new right test point.
            d = a + phi * (b - a)
            # Calculate its error.
            fd = sse(d)
    # Take the middle of the final range.
    best = (a + b) / 2.0
    # Keep the grid point if the refinement did not improve on it.
    lam = best if sse(best) < vals[j] else float(grid[j])               # keep the grid point if the refinement did not improve it
    # Keep lambda inside the allowed range.
    lam = float(min(max(lam, lo_b), hi_b))
    # Calculate the errors at the final lambda.
    e = np.asarray(_prediction_errors(x, lam, z0)[1])
    # Estimate the sigma of the errors from their moving ranges.
    sigma_e = float(np.mean(np.abs(np.diff(e))) / constants.d2(2))
    # Check whether lambda sits at the lower or upper bound.
    bound = "lower" if lam <= lo_b + _BOUND_EPS else "upper" if lam >= hi_b - _BOUND_EPS else None
    # Return the fit with a recommendation to use the individuals chart at the lower bound.
    return EwmaFit(lam, float(np.sum(e * e)), sigma_e, len(x), bound is not None, bound, "I_MR" if bound == "lower" else None)


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of the moving centre line chart.
class MovingClResult:
    # The forecast of each reading, which is the moving centre line.
    forecast: list[float]          # z_(t-1): the moving centre line CL_t
    # The error of each reading.
    error: list[float]             # e_t = x_t - z_(t-1)
    # The smoothed values.
    z: list[float]                 # z_t (after the update rule)
    # The upper limit at each point.
    ucl: list[float | None]        # z_(t-1) + 3 sigma_e   (None where no limit applies)
    # The lower limit at each point.
    lcl: list[float | None]
    # The signal at each point: high, low or none.
    signal: list[str | None]       # 'high' (x_t above its UCL) | 'low' | None
    # Whether the reading was included in the smoothing.
    updated: list[bool]            # False where a signalling reading was kept out of the EWMA


# Define the function that builds the moving centre line chart.
def moving_centre_line_ewma(values, lam: float, z0: float, sigma, no_update_on_signal: bool = False,
                            # This input chooses how a point is compared with a limit.
                            comparison: str = "strict") -> MovingClResult:
    # Explain in a note how the chart works and what a drifting level does.
    """Moving centre-line EWMA chart: the EWMA prediction model displayed in original units. The centre line at time t is the forecast
    z_(t-1) made before x_t is seen, the limits are z_(t-1) +/- 3 sigma_e, and x_t signals when it lies outside (strict, or inclusive);
    z_t = lambda x_t + (1 - lambda) z_(t-1) with the frozen lambda and z_0 for the first point. This decides exactly as charting
    e_t = x_t - z_(t-1) against +/- 3 sigma_e. sigma is a scalar or one value per point (NaN = no limit there, no signal). With
    no_update_on_signal a signalling reading does not enter the EWMA (z_t = z_(t-1)); otherwise the outlier still enters it.
    A drifting level is tracked by the centre line and never signals. Not rounded."""
    # Check whether lambda is not a number above 0 and up to 1.
    if not (isinstance(lam, (int, float)) and np.isfinite(lam) and 0.0 < lam <= 1.0):
        # If so, stop with an error.
        raise ValueError("lambda must satisfy 0 < lambda <= 1")
    # Check whether the comparison is not one of the two allowed.
    if comparison not in ("strict", "inclusive"):
        # If so, stop with an error.
        raise ValueError("comparison must be 'strict' or 'inclusive'")
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Check that they are a finite one-dimensional list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Spread sigma so there is one value per point.
    sg = np.broadcast_to(np.asarray(sigma, dtype="float64"), x.shape)
    # Start the smoothed value at the starting value.
    z = float(z0)
    # Start an empty result.
    out = MovingClResult([], [], [], [], [], [], [])
    # Loop over each reading with its sigma.
    for xk, sk in zip(x, sg):
        # Keep the forecast, which is the current smoothed value.
        out.forecast.append(z)
        # Calculate the error.
        e = float(xk) - z
        # Keep it.
        out.error.append(e)
        # Check whether sigma is missing or not above zero.
        if np.isnan(sk) or sk <= 0:
            # If so, there is no limit and no signal at this point.
            ucl = lcl = sig = None
        # Otherwise, calculate the limits.
        else:
            # Calculate the upper and lower limits around the forecast.
            ucl, lcl = z + 3.0 * sk, z - 3.0 * sk
            # Check whether the error is above the upper limit.
            hi = e >= 3.0 * sk if comparison == "inclusive" else e > 3.0 * sk
            # Check whether the error is below the lower limit.
            lo = -e >= 3.0 * sk if comparison == "inclusive" else -e > 3.0 * sk
            # Choose the signal: high, low or none.
            sig = "high" if hi else "low" if lo else None
        # Store the limits and the signal.
        out.ucl.append(ucl); out.lcl.append(lcl); out.signal.append(sig)
        # Decide whether the reading should enter the smoothing.
        keep = not (no_update_on_signal and sig)
        # Check whether it should.
        if keep:
            # If so, update the smoothed value.
            z = lam * float(xk) + (1.0 - lam) * z
        # Store the smoothed value.
        out.z.append(z)
        # Store whether the reading was included.
        out.updated.append(keep)
    # Return the result.
    return out
