# Explain in a note what this file does: it cuts a time-ordered stream of single readings into subgroups, using only maths with no database or clock.
"""Subgrouping of a time-ordered stream of single readings. Pure, synchronous, no I/O, no clock.

sequential_subgroups(): when the source system did not record subgroups, cut the stream into consecutive subgroups of
fixed size n: k = floor(N / n) complete subgroups, subgroup j (1-based) holds readings (j-1)n+1 .. jn, and the
leftover N - k n readings (the NEWEST ones) are not used but always reported. One stream per call (the caller filters
machine and product). A break event (changeover, tool change) between two consecutive readings splits the stream into
segments; a subgroup never spans a break, the partial subgroup at the end of a segment that is cut by a break is
discarded and counted. Only the remainder of the LAST segment is the leftover.
"""
# Import dataclass, a short way to define simple classes that only hold data.
from dataclasses import dataclass
# Import datetime, used for the start and end times of subgroups.
from datetime import datetime
# Import Sequence, a type name for ordered lists.
from typing import Sequence

# Import numpy, the maths library for lists of numbers.
import numpy as np
# Import pandas, the table library used for time stamps and grouping.
import pandas as pd

# Import the custom errors this file raises.
from app.errors import BadArgument, InsufficientData, ZeroVariance
# Import the table of SPC constants such as d2 and c4.
from app.spc import constants
# Import the function that estimates sigma in different ways.
from app.spc.sigma import estimate_sigma
# Import the pooled standard deviation formula.
from app.spc.basic_stats import pooled_standard_deviation

# Event types that break subgrouping (compared after normalise_event_type). Editable in one place.
# List the event types (changeover, tool change) that split subgroups, kept in one place so it is easy to edit.
BREAK_EVENT_TYPES = frozenset({"changeover", "tool_change"})


# Define a helper that turns an event type into one standard spelling.
def normalise_event_type(event_type) -> str:
    # Explain in a note that different spellings all become "tool_change".
    """'Tool change', 'TOOL-CHANGE' and 'tool_change' all become 'tool_change'."""
    # Make the text lower case, replace dashes and underscores with spaces, split into words and join them with underscores.
    return "_".join(str(event_type or "").strip().casefold().replace("-", " ").replace("_", " ").split())


# Define a helper that says whether an event type splits the stream.
def is_break_event(event_type) -> bool:
    # Return True when the standard spelling is in the list of break event types.
    return normalise_event_type(event_type) in BREAK_EVENT_TYPES


# Mark the next class as a frozen data holder, so its values cannot be changed after creation.
@dataclass(frozen=True)
# Define a subgroup.
class Subgroup:
    # The subgroup number, counting from 1 across all segments.
    key: int                 # 1-based number, running across segments
    # The time of the first reading.
    start_at: datetime
    # The time of the last reading.
    end_at: datetime
    # The values of the readings in the subgroup.
    values: list[float]


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of building subgroups.
class SubgroupsResult:
    # The size of the subgroups.
    subgroup_size: int
    # Where the subgroups came from: derived by the app or recorded by the source system.
    source: str                              # 'derived' | 'recorded'
    # The number of subgroups.
    k: int
    # The number of readings.
    n_readings: int
    # The number of leftover readings that were not used.
    n_leftover: int
    # The measurement IDs of the leftover readings.
    leftover_measurement_ids: list[int]
    # The subgroups themselves.
    subgroups: list[Subgroup]
    # The number of partial subgroups dropped because a break cut them.
    n_partial_discarded: int                 # partial subgroups dropped because a break cut them
    # The number of readings in those dropped subgroups.
    n_readings_discarded: int                # the readings in those partial subgroups
    # The same number as the dropped partial subgroups, under the name the guardrail uses.
    n_discarded: int = 0                     # same as n_partial_discarded (the guardrail's name)
    # Whether the size is above the constants table (above 25), so the S-based sigma must be used.
    above_constants_table: bool = False      # n > 25: no tabulated d2 / D3 / D4; use the S-based sigma


# Define a helper that turns a time into a standard Python date and time.
def _ts(t) -> datetime:
    # Return the converted time.
    return pd.Timestamp(t).to_pydatetime()


# Define the function that cuts a stream of readings into subgroups of a fixed size.
def sequential_subgroups(measurement_ids: Sequence[int], times, values, n: int, break_times=()) -> SubgroupsResult:
    # Explain in a note what the inputs are and when it raises errors.
    """Inputs are parallel sequences in time order (ties already ordered by MEASUREMENT_ID).
    A break at time b separates consecutive readings t_i and t_(i+1) when t_i < b <= t_(i+1).
    n < 2 raises ValueError (a single reading is not a subgroup: use I-MR). k = 0 raises
    InsufficientData(longest unbroken run of readings, n)."""
    # Check whether the size is not a whole number or is less than 2.
    if isinstance(n, bool) or int(n) != n or n < 2:
        # If so, stop with an error saying a single reading is not a subgroup.
        raise ValueError("n must be an integer >= 2 (a single reading is not a subgroup: use the individuals chart)")
    # Turn the size into a plain integer.
    n = int(n)
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the measurement IDs into plain integers.
    ids = [int(i) for i in measurement_ids]
    # Turn the times into a series of date and time values.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Check that the three lists have the same length.
    if not (len(x) == len(ids) == len(t)):
        # If not, stop with an error.
        raise ValueError("measurement_ids, times and values must have the same length")
    # Work out the time order, using the measurement ID to break ties, and never trust the input order.
    order = np.lexsort((np.asarray(ids), t.to_numpy(dtype="datetime64[ns]")))       # time, ties by MEASUREMENT_ID: input order is never trusted
    # Check whether the input was not already in order.
    if not np.array_equal(order, np.arange(len(order))):
        # If so, put the values, IDs and times in order.
        x, ids, t = x[order], [ids[i] for i in order], t.iloc[order].reset_index(drop=True)
    # Check whether any value is not a finite number.
    if not np.all(np.isfinite(x)):
        # If so, stop with an error asking to remove missing readings first.
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    # Count the total number of readings.
    total = len(x)

    # Sort the break times, or use an empty list when there are none.
    breaks = np.sort(pd.to_datetime(pd.Series(list(break_times))).to_numpy()) if len(list(break_times)) else np.array([], dtype="datetime64[ns]")
    # Work out which segment each reading belongs to, depending on which breaks come before it.
    segment = np.searchsorted(breaks, t.to_numpy(dtype="datetime64[ns]"), side="right") if len(breaks) else np.zeros(total, dtype=int)

    # contiguous runs of equal segment id, in time order
    # Start an empty list of runs, each with a start and end position.
    runs: list[tuple[int, int]] = []
    # Start the current run at position 0.
    start = 0
    # Loop over every position, and one past the end.
    for i in range(1, total + 1):
        # Check whether this is the end or the segment changes here.
        if i == total or segment[i] != segment[start]:
            # If so, close the current run.
            runs.append((start, i))
            # Start a new run here.
            start = i
    # Find the length of the longest unbroken run.
    longest = max((b - a for a, b in runs), default=0)

    # Start an empty list of subgroups.
    subgroups: list[Subgroup] = []
    # Start the counters for dropped partial subgroups and readings at zero.
    discarded_partials = discarded_readings = 0
    # Start an empty list of leftover reading IDs.
    leftover_ids: list[int] = []
    # Loop over each run with its number.
    for r, (a, b) in enumerate(runs):
        # Work out the length of the run.
        length = b - a
        # Work out how many complete subgroups fit in it.
        complete = length // n
        # Loop over each complete subgroup.
        for j in range(complete):
            # Work out where this subgroup starts.
            lo = a + j * n
            # Add a subgroup with its number, first time and last time,
            subgroups.append(Subgroup(len(subgroups) + 1, _ts(t.iloc[lo]), _ts(t.iloc[lo + n - 1]),
                                      # and its values.
                                      [float(v) for v in x[lo:lo + n]]))
        # Work out where the unused readings of this run start.
        rest_from = a + complete * n
        # Check whether any readings are left over.
        if rest_from < b:
            # Check whether this is the last run.
            if r == len(runs) - 1:
                # If so, report the leftover readings, which are the newest, instead of dropping them silently.
                leftover_ids = ids[rest_from:b]                 # newest readings: reported, never silently dropped
            # Otherwise, the run was cut by a break.
            else:
                # Count one partial subgroup as dropped.
                discarded_partials += 1
                # Count its readings as dropped.
                discarded_readings += b - rest_from
    # Check whether no subgroups could be built.
    if not subgroups:
        # If so, stop with an insufficient data error showing the longest unbroken run.
        raise InsufficientData(longest, n)
    # Return the result with the size, source, counts, leftover IDs and subgroups,
    return SubgroupsResult(n, "derived", len(subgroups), total, len(leftover_ids), leftover_ids, subgroups,
                           # and the dropped counts and whether the size is above the table.
                           discarded_partials, discarded_readings, discarded_partials, n > constants.N_MAX)


# Define the function that groups readings by the subgroup ID recorded by the source system.
def recorded_subgroups(measurement_ids: Sequence[int], times, values, keys) -> SubgroupsResult:
    # Explain in a note how subgroups are numbered and what the size means.
    """Subgroups the source system recorded: readings grouped by their SUBGROUP_ID in order of first appearance, numbered
    1..k. subgroup_size is the most common recorded size (the smallest if tied). Readings without a recorded id are
    reported as leftover. Breaks do not apply."""
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the measurement IDs into plain integers.
    ids = [int(i) for i in measurement_ids]
    # Turn the times into a series of date and time values.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Turn the subgroup keys into a series.
    k = pd.Series(list(keys), dtype=object)
    # Check that all four lists have the same length.
    if not (len(x) == len(ids) == len(t) == len(k)):
        # If not, stop with an error.
        raise ValueError("measurement_ids, times, values and keys must have the same length")
    # Group the reading positions by key, in order of first appearance.
    groups = list(pd.Series(range(len(x))).groupby(k, sort=False).groups.values())
    # Check whether there are no groups.
    if not groups:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Build a subgroup for each group, with its number, first time, last time
    subgroups = [Subgroup(j, _ts(t.iloc[idx[0]]), _ts(t.iloc[idx[-1]]), [float(v) for v in x[np.asarray(idx)]])
                 # and values.
                 for j, idx in enumerate(groups, start=1)]
    # Count how many subgroups there are of each size.
    sizes, counts = np.unique([len(g) for g in groups], return_counts=True)
    # Take the most common size, or the smallest when there is a tie.
    size = int(sizes[counts == counts.max()].min())
    # Collect the IDs of readings that have no recorded subgroup.
    unassigned = [ids[i] for i in range(len(x)) if k.iloc[i] is None or (not isinstance(k.iloc[i], str) and pd.isna(k.iloc[i]))]
    # Return the result, marking the source as recorded.
    return SubgroupsResult(size, "recorded", len(subgroups), len(x), len(unassigned), unassigned, subgroups, 0, 0)


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the statistics of one subgroup, as plotted on the charts.
class SubgroupStatPoint:
    # The subgroup number, in order of first appearance.
    subgroup_id: int                 # 1-based number in order of first appearance
    # The time of the subgroup's last reading.
    t: datetime                      # time of the subgroup's last reading
    # The number of readings.
    n: int
    # The average of the readings.
    xbar: float
    # The range, or None when there is only one reading.
    r: float | None                  # null when n = 1
    # The standard deviation, or None when there is only one reading.
    s: float | None                  # null when n = 1
    # The median.
    median: float
    # Whether the subgroup is shorter than usual, so it is drawn hollow.
    hollow: bool = False             # shorter than the usual subgroup (a single reading or missing parts): plotted hollow
    # Whether the subgroup is above 10 readings, where the range is less efficient and S is better.
    range_not_recommended: bool = False   # n > 10: the range loses efficiency, use S


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of the subgroup statistics.
class SubgroupStatsResult:
    # The list of subgroup points.
    points: list[SubgroupStatPoint]
    # Whether subgroups have different sizes.
    has_unequal_n: bool              # not all subgroups have the same size (size-1 subgroups included)


# Define the function that calculates the average, range and standard deviation of each subgroup.
def subgroup_mean_range_and_standard_deviation(values, keys, times) -> SubgroupStatsResult:
    # Explain in a note what is calculated and which errors can be raised.
    """Per-subgroup statistics, the plotted points of X-bar, R and S charts. For subgroup j with n_j readings:
        xbar_j = sum x / n_j;   R_j = max - min;   S_j = sqrt( sum (x - xbar_j)^2 / (n_j - 1) );   median_j (midpoint rule).
    R and S need n_j >= 2: a one-reading subgroup keeps its xbar and median and has r = s = None. Identical readings give
    r = 0 and s = 0. Subgroups are the readings sharing a key, numbered in order of first appearance; readings without a
    key belong to no subgroup. t is the time of the subgroup's last reading. Not rounded.
    No readings in any subgroup raises InsufficientData(0, 1); no subgroup of 2 or more readings raises InsufficientData(1, 2)."""
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Check that the values are a single finite list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Turn the keys into a series.
    k = pd.Series(list(keys), dtype=object)
    # Turn the times into a series of date and time values.
    t = pd.to_datetime(pd.Series(list(times))).reset_index(drop=True)
    # Check that the three lists have the same length.
    if not (len(x) == len(k) == len(t)):
        # If not, stop with an error.
        raise ValueError("values, keys and times must have the same length")
    # Group the reading positions by key, in order of first appearance.
    groups = list(pd.Series(range(len(x))).groupby(k, sort=False).groups.values())
    # Check whether there are no groups.
    if not groups:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Check whether no subgroup has at least 2 readings.
    if max(len(idx) for idx in groups) < 2:          # a single reading is not a subgroup: nothing here has a range or an s
        # If so, stop with an error suggesting the individuals chart.
        raise InsufficientData(1, 2, "No subgroup holds 2 or more readings, so there are no subgroup statistics; use the individuals chart")
    # Start an empty list of points.
    points = []
    # Loop over each group with its number.
    for j, idx in enumerate(groups, start=1):
        # Take the values of this group.
        g = x[np.asarray(idx)]
        # Count the readings in the group.
        n = len(g)
        # Work out each value's distance from the group average.
        centred = g - np.mean(g)
        # Sort the values.
        sx = np.sort(g)
        # Take the middle value, or the average of the two middle values.
        med = float(sx[n // 2]) if n % 2 == 1 else (float(sx[n // 2 - 1]) + float(sx[n // 2])) / 2.0
        # Add the subgroup's statistics to the list,
        points.append(SubgroupStatPoint(
            # starting with its number, time, size and average,
            j, _ts(t.iloc[np.asarray(idx)].max()), n, float(np.mean(g)),
            # then the range, which needs 2 or more readings,
            float(np.max(g) - np.min(g)) if n >= 2 else None,
            # then the standard deviation, which needs 2 or more readings,
            float(np.sqrt(np.sum(centred ** 2) / (n - 1))) if n >= 2 else None,
            # and the median.
            med))
    # Find the most common subgroup size.
    modal = int(pd.Series([p.n for p in points]).mode().max())
    # Rebuild the points, marking those that are smaller than usual or single readings as hollow, and those above 10 readings as range not recommended.
    points = [SubgroupStatPoint(p.subgroup_id, p.t, p.n, p.xbar, p.r, p.s, p.median, p.n < modal or p.n == 1, p.n > 10) for p in points]
    # Return the points and whether the sizes differ.
    return SubgroupStatsResult(points, len({p.n for p in points}) > 1)


# Set the number of subgroups below which limits are only trial limits.
TRIAL_BELOW_K = 20


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the centre lines for the charts.
class CentreResult:
    # The number of subgroups.
    k: int
    # The common subgroup size, or None when sizes differ.
    n: int | None                  # the common subgroup size; None when sizes differ
    # Whether all subgroups have the same size.
    equal_n: bool
    # The grand average.
    xbarbar: float
    # The average range, or None when it is not a valid basis.
    rbar: float | None             # None for unequal sizes (not a valid basis) and for one-reading subgroups
    # The average standard deviation, or the pooled one when sizes differ.
    sbar: float | None             # equal sizes: mean S_j; unequal: the pooled s_p; None when no S exists
    # Whether there are too few subgroups for the limits to be more than trial limits.
    is_trial: bool                 # k < 20
    # The reason code when the average range is missing because sizes differ.
    rbar_reason_code: str | None = None   # UNEQUAL_N when R-bar is null because the sizes differ (never a wrong average)


# Define the function that calculates the centre lines of the X-bar, R and S charts.
def grand_mean_and_average_spread(subgroups) -> CentreResult:
    # Explain in a note the formulas used for equal and unequal sizes.
    """Centre lines of the X-bar, R and S charts over the k baseline subgroups (each an array of readings).
    Equal size n:   xbarbar = sum xbar_j / k,  Rbar = sum R_j / k,  Sbar = sum S_j / k.
    Unequal sizes:  xbarbar = sum n_j xbar_j / sum n_j,  Rbar = None (not a valid basis),  Sbar replaced by the pooled s_p.
    Subgroups of one reading count in k and in the weighted mean; with n = 1 everywhere (or no subgroup of 2+ for the
    pooled s_p) rbar / sbar are None. All ranges 0 give rbar 0. k < 2 raises InsufficientData(k, 2)."""
    # Turn each subgroup into a list of numbers.
    groups = [np.asarray(g, dtype="float64") for g in subgroups]
    # Keep only the one-dimensional, non-empty subgroups.
    groups = [g for g in groups if g.ndim == 1 and len(g) > 0]
    # Count the subgroups.
    k = len(groups)
    # Check whether there are fewer than 2.
    if k < 2:
        # If so, stop with an insufficient data error.
        raise InsufficientData(k, 2)
    # Check whether any subgroup holds a value that is not finite.
    if any(not np.all(np.isfinite(g)) for g in groups):
        # If so, stop with an error asking to remove missing readings first.
        raise ValueError("values must be finite (drop NULL/NaN readings first)")
    # Collect the size of each subgroup.
    sizes = np.array([len(g) for g in groups])
    # Collect the average of each subgroup.
    means = np.array([float(np.mean(g)) for g in groups])
    # Check whether all subgroups have the same size.
    equal_n = bool(np.all(sizes == sizes[0]))
    # If they do, use the simple formulas.
    if equal_n:
        # Take the common size.
        n = int(sizes[0])
        # Calculate the grand average.
        xbarbar = float(np.mean(means))
        # Check whether each subgroup has at least 2 readings.
        if n >= 2:
            # If so, calculate the average range.
            rbar = float(np.mean([np.max(g) - np.min(g) for g in groups]))
            # Calculate the average standard deviation.
            sbar = float(np.mean([np.sqrt(np.sum((g - np.mean(g)) ** 2) / (n - 1)) for g in groups]))
        # Otherwise, a range and standard deviation do not exist.
        else:
            # Set both to None.
            rbar = sbar = None
    # Otherwise, when the sizes differ, use the weighted formulas.
    else:
        # There is no common size.
        n = None
        # Calculate the grand average weighted by subgroup size.
        xbarbar = float(np.sum(sizes * means) / np.sum(sizes))
        # The average range is not a valid basis here.
        rbar = None
        # Start a try block because pooling may fail.
        try:
            # Use the pooled standard deviation instead.
            sbar = pooled_standard_deviation(groups).s_pooled
        # Catch an insufficient data error.
        except InsufficientData:
            # If it happens, there is no standard deviation.
            sbar = None
    # Return the centre lines, with the trial flag and the unequal size reason when it applies.
    return CentreResult(k, n, equal_n, xbarbar, rbar, sbar, k < TRIAL_BELOW_K, None if equal_n else "UNEQUAL_N")


# Define a helper that returns d2, the expected range factor, for a size.
def d2_n(n: int) -> float:
    # Explain in a note what d2 means.
    """d2(n) = integral over the real line of [1 - Phi(x)^n - (1 - Phi(x))^n] dx: the expected range of n standard normal
    values (closed form for n = 2: 2 / sqrt(pi) = 1.1283792). Returns the full-precision value from the constants table
    (computed once at start-up by numerical integration), never a rounded one. n outside 2..25 raises ValueError."""
    # Return the exact value from the constants table.
    return constants.d2(n)


# Define a helper that returns d3, the spread of the range factor, for a size.
def d3_n(n: int) -> float:
    # Explain in a note what d3 means.
    """d3(n) = sqrt(E[W^2] - d2(n)^2): the standard deviation of the range of n standard normal values, with
    E[W^2] = 2 * double integral over x < y of [1 - Phi(y)^n - (1 - Phi(x))^n + (Phi(y) - Phi(x))^n] dx dy.
    Returns the full-precision value from the constants table (integrated once at start-up with a tolerance far below
    1e-10), never a rounded one. n outside 2..25 raises ValueError."""
    # Return the exact value from the constants table.
    return constants.d3(n)


# Define a helper that returns c4, the bias correction factor, for a size.
def c4_n(n: int) -> float:
    # Explain in a note what c4 means and why it is calculated with logs.
    """c4(n) = sqrt(2 / (n - 1)) * Gamma(n/2) / Gamma((n - 1)/2), the bias-correction factor for the sample standard
    deviation, for ANY integer n >= 2. Computed as exp(lgamma(n/2) - lgamma((n - 1)/2)) because the direct gamma function
    overflows above n of about 340. The result always lies in (0.79, 1). (Large-n approximation: 4(n - 1) / (4n - 3).)
    n < 2 or a non-integer raises ValueError. Full precision, never rounded."""
    # Return the exact value from the constants table.
    return constants.c4_exact(n)


# Set the allowed range of the limit multiplier L.
L_RANGE = (1.0, 6.0)      # the limit multiplier must lie in this range (configured here, in one place)


# Define a helper that checks the limit multiplier L.
def _check_multiplier(L) -> float:
    # Check whether L is not a real finite number inside the allowed range.
    if isinstance(L, bool) or not isinstance(L, (int, float, np.integer, np.floating)) or not np.isfinite(L) or not L_RANGE[0] <= float(L) <= L_RANGE[1]:
        # If so, stop with an error.
        raise BadArgument(f"the limit multiplier L must be a finite number between {L_RANGE[0]:g} and {L_RANGE[1]:g}, got {L!r}")
    # Return L as a number.
    return float(L)


# Define the function that returns the A2 and A3 factors for X-bar limits.
def a2_and_a3(n: int, L: float = 3.0, version: str | None = None) -> tuple[float, float]:
    # Explain in a note what A2 and A3 are.
    """X-bar chart factors that turn R-bar or S-bar into limits for subgroup means:
        A2(n) = L / (d2(n) sqrt(n))     A3(n) = L / (c4(n) sqrt(n))
    with the limit multiplier L = 3 (3-sigma). The factors for L = 3 are the stored table values (the same constants
    version as d2 and c4, built together); any other multiplier is computed as L / (d2 sqrt(n)) and L / (c4 sqrt(n)).
    n outside 2..25 raises ValueError. Unequal subgroup sizes have no single A-factor: limits are then per point from
    sigma. Returns (A2, A3), never rounded."""
    # Check the multiplier.
    L = _check_multiplier(L)
    # Check whether a constants version was given.
    if version is not None:
        # If so, make sure it matches the version in use.
        constants.require_same_version(version, constants.CONSTANTS_VERSION)
    # Read d2 and c4, which also checks that the size is valid.
    d2, c4 = constants.d2(n), constants.c4(n)             # validates n and the table values (a corrupt d2 / c4 stops here)
    # Check whether L is the usual 3.
    if float(L) == 3.0:
        # If so, return the stored table values.
        return constants.A2(n), constants.A3(n)
    # Take the square root of the size.
    root_n = float(np.sqrt(n))
    # Otherwise, calculate the two factors from L.
    return float(L) / (d2 * root_n), float(L) / (c4 * root_n)


# Define the function that returns the D3 and D4 factors for range chart limits.
def d3_and_d4(n: int, version: str | None = None) -> tuple[float, float, bool]:
    # Explain in a note what D3 and D4 are.
    """R chart factors for 3-sigma limits on subgroup ranges:
        D3(n) = max(0, 1 - 3 d3(n) / d2(n))     D4(n) = 1 + 3 d3(n) / d2(n)
    D3 is clamped at 0 for n <= 6 (the unclamped value is negative) and positive from n = 7 (0.0757). Returns
    (D3, D4, lcl_is_clamped): lcl_is_clamped is True when D3 is a floor of 0 and not a statistical limit, so rule evaluation
    knows no low-side signal is possible below it. n outside 2..25 raises ValueError. Full precision, same constants
    version as d2 and d3."""
    # Check whether a constants version was given.
    if version is not None:
        # If so, make sure it matches the version in use.
        constants.require_same_version(version, constants.CONSTANTS_VERSION)      # d2 and d3 come from one version
    # Read d2 and d3, which also checks that the size is valid.
    d2, d3 = constants.d2(n), constants.d3(n)             # validates n
    # Calculate the lower factor before it is raised to zero.
    unclamped = 1.0 - 3.0 * d3 / d2
    # Return D3, D4 and whether D3 was raised to zero.
    return constants.D3(n), constants.D4(n), bool(unclamped <= 0.0)


# Define the function that returns the B3 and B4 factors for S chart limits.
def b3_and_b4(n: int, version: str | None = None) -> tuple[float, float, bool]:
    # Explain in a note what B3 and B4 are.
    """S chart factors for 3-sigma limits on subgroup standard deviations:
        B3(n) = max(0, 1 - 3 sqrt(1 - c4(n)^2) / c4(n))     B4(n) = 1 + 3 sqrt(1 - c4(n)^2) / c4(n)
    1 - c4^2 is computed as (1 - c4)(1 + c4) because the direct subtraction cancels for large n. B3 is clamped at 0 for
    n <= 5 and positive from n = 6 (0.0304). Returns (B3, B4, lcl_is_clamped): True when B3 is a floor of 0 and not a
    statistical limit (no low-side signal possible below it). Works for ANY integer n >= 2 (the constants route serves
    n = 2..25); n < 2 or a non-integer raises ValueError. Full precision, same constants version as c4."""
    # Check whether a constants version was given.
    if version is not None:
        # If so, make sure it matches the version in use.
        constants.require_same_version(version, constants.CONSTANTS_VERSION)      # B3 / B4 and c4 come from one version
    # Calculate B3, B4 and the unclamped lower factor.
    b3, b4, unclamped = constants.b3_b4_exact(n)
    # Return B3, B4 and whether B3 was raised to zero.
    return b3, b4, bool(unclamped <= 0.0)


# List the sigma methods that can be used.
SIGMA_METHODS = ("rbar", "sbar", "mr", "pooled", "overall")
# List the methods that need subgroups.
SIGMA_SUBGROUP_METHODS = frozenset({"rbar", "sbar", "pooled"})
# Set the largest subgroup size for which the range method is used.
_RBAR_MAX_N = 8                  # overall_over_within: rbar for 2 <= n <= 8, sbar above


# Define the error raised when a sigma method does not fit the data.
class MethodNotApplicable(ValueError):
    # Explain in a note what the error means.
    """The requested sigma method does not fit the data shape (e.g. rbar with subgroups of one reading)."""

    # Define how the error is created, with a message and a reason code.
    def __init__(self, message: str, reason_code: str = "NOT_APPLICABLE") -> None:
        # Pass the message to the base error class.
        super().__init__(message)
        # Store the reason code.
        self.reason_code = reason_code


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define one sigma estimate.
class SigmaEstimate:
    # The method used.
    method: str
    # Whether it is a short-term (within) or long-term (overall) estimate.
    kind: str                        # 'within' (rbar, sbar, mr, pooled: short-term) | 'overall' (long-term)
    # The estimated sigma, or None.
    sigma: float | None
    # The degrees of freedom, 0 when there is no estimate.
    df: float                        # nominal degrees of freedom; 0.0 when no estimate exists
    # The reason code when no sigma could be given.
    reason_code: str | None          # UNEQUAL_N | ZERO_VARIANCE | INSUFFICIENT_DATA | NOT_APPLICABLE
    # A hint, such as using pooled when sizes differ.
    hint: str | None = None          # 'pooled' when rbar / sbar cannot be used because the subgroup sizes differ


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of all sigma estimates.
class SigmaEstimatesResult:
    # The list of estimates.
    estimates: list[SigmaEstimate]
    # The ratio of overall sigma to within sigma.
    overall_over_within: float | None


# Define a helper that calculates one sigma estimate.
def _one_estimate(method: str, values: np.ndarray, groups) -> SigmaEstimate:
    # Explain in a note that it raises an error when the method does not fit.
    """One estimate; raises MethodNotApplicable for a method that does not fit the data shape."""
    # Decide whether this is an overall or a within estimate.
    kind = "overall" if method == "overall" else "within"
    # Check whether the method works on single readings.
    if method in ("mr", "overall"):
        # Count the readings.
        n = len(values)
        # Check whether there are fewer than 2.
        if n < 2:
            # If so, stop with an error saying at least 2 readings are needed.
            raise MethodNotApplicable(f"{method} needs at least 2 readings, found {n}", "INSUFFICIENT_DATA")
        # Calculate the sigma.
        sigma = estimate_sigma(values, method)
        # Return the estimate with its degrees of freedom and a zero-variance reason when sigma is zero.
        return SigmaEstimate(method, kind, sigma, float(n - 1), "ZERO_VARIANCE" if sigma == 0.0 else None)

    # Check whether there are no subgroups.
    if not groups:
        # If so, stop with an error asking for a subgroup size or time.
        raise MethodNotApplicable(f"{method} needs subgroups (give subgroup_size or subgroup_seconds)")
    # Collect the size of each subgroup.
    sizes = [len(g) for g in groups]
    # Check whether the pooled method was chosen.
    if method == "pooled":
        # Calculate the degrees of freedom from subgroups with 2 or more readings.
        nu = sum(n - 1 for n in sizes if n >= 2)
        # Check whether there are fewer than 1.
        if nu < 1:
            # If so, stop with an error because pooling needs at least one real subgroup.
            raise MethodNotApplicable("pooled needs at least one subgroup of 2 or more readings", "INSUFFICIENT_DATA")
        # Calculate the pooled sigma.
        sigma = estimate_sigma(groups, "pooled")
        # Return the estimate with its degrees of freedom.
        return SigmaEstimate(method, kind, sigma, float(nu), "ZERO_VARIANCE" if sigma == 0.0 else None)

    # rbar / sbar: a constant subgroup size is required
    # Check whether the subgroup sizes differ.
    if len(set(sizes)) > 1:
        # If so, return no sigma with the unequal-size reason and a hint to use pooled.
        return SigmaEstimate(method, kind, None, 0.0, "UNEQUAL_N", "pooled")           # use 'pooled'
    # Take the common size and the number of subgroups.
    n, k = sizes[0], len(sizes)
    # Check whether the subgroups have fewer than 2 readings.
    if n < 2:
        # If so, stop with an error.
        raise MethodNotApplicable(f"{method} needs subgroups of at least 2 readings (they have {n})")
    # Check whether the range method is used with a size above the constants table.
    if method == "rbar" and n > constants.N_MAX:
        # If so, stop with an error suggesting the other methods.
        raise MethodNotApplicable(f"rbar needs d2(n), tabulated for n = 2..{constants.N_MAX} (n = {n}): use sbar or pooled")
    # Calculate the sigma with the chosen method.
    sigma = estimate_sigma(groups, method)
    # Return the estimate with its degrees of freedom.
    return SigmaEstimate(method, kind, sigma, float(k * (n - 1)), "ZERO_VARIANCE" if sigma == 0.0 else None)


# Define the function that gives the sigma estimates used by charts, rules and capability.
def sigma_estimates(values, groups=None, method: str = "all") -> SigmaEstimatesResult:
    # Explain in a note what each method means and what the result contains.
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
    # Check whether the method name is not valid.
    if method != "all" and method not in SIGMA_METHODS:
        # If so, stop with an error listing the valid ones.
        raise ValueError(f"method must be one of {(*SIGMA_METHODS, 'all')}, got {method!r}")
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Check that the values are a single finite list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Check whether there are no readings.
    if len(x) == 0:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 2)
    # Turn each subgroup into a list of numbers, or use None when there are no subgroups.
    gs = [np.asarray(g, dtype="float64") for g in groups] if groups else None

    # Check whether only one method was asked for.
    if method != "all":
        # If so, return just that estimate.
        return SigmaEstimatesResult([_one_estimate(method, x, gs)], None)

    # Start an empty list of estimates.
    estimates = []
    # Loop over every method.
    for m in SIGMA_METHODS:
        # Start a try block because a method may not fit.
        try:
            # Calculate the estimate.
            estimates.append(_one_estimate(m, x, gs))
        # Catch the error that says the method does not fit.
        except MethodNotApplicable as e:
            # Record no sigma and the reason code for that method.
            estimates.append(SigmaEstimate(m, "overall" if m == "overall" else "within", None, 0.0, e.reason_code))
    # Make a lookup from method name to estimate.
    by = {e.method: e for e in estimates}

    # Collect the distinct subgroup sizes.
    sizes = {len(g) for g in gs} if gs else set()
    # Check whether there are no subgroups or all subgroups are single readings.
    if not gs or sizes == {1}:
        # If so, use the moving range method for the within sigma.
        within = "mr"
    # Check whether the sizes differ.
    elif len(sizes) > 1:
        # If so, use the pooled method.
        within = "pooled"
    # Otherwise, the sizes are equal.
    else:
        # Use the range method for sizes up to 8, otherwise the standard deviation method.
        within = "rbar" if next(iter(sizes)) <= _RBAR_MAX_N else "sbar"
    # Take the within sigma and the overall sigma.
    w, o = by[within].sigma, by["overall"].sigma
    # Calculate their ratio, or None when it cannot be done.
    ratio = None if (w is None or o is None or w == 0.0) else float(o / w)
    # Return the estimates and the ratio.
    return SigmaEstimatesResult(estimates, ratio)


# Set the largest number of passes of the trial limits procedure.
PHASE_I_MAX_PASSES = 3
# Set the largest share of points that may be excluded (10 percent) before the baseline is rejected.
PHASE_I_MAX_EXCLUDED_SHARE = 0.10        # more than about 10 % of the points excluded -> the baseline is rejected


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define a point that lies beyond the limits.
class OutOfLimitPoint:
    # The point ID.
    point_id: int
    # The value.
    value: float
    # Whether a cause is documented for it.
    has_cause: bool


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the result of the trial limits procedure.
class TrialLimitsResult:
    # The number of the final pass, from 1 to 3.
    pass_no: int                          # number of the final pass (1..3)
    # The centre line.
    cl: float
    # The upper control limit.
    ucl: float
    # The lower control limit.
    lcl: float
    # The sigma.
    sigma: float
    # The sigma method.
    sigma_method: str
    # The number of points behind the limits.
    n_used: int                           # points behind the returned limits
    # The number of points excluded.
    n_excluded: int                       # points excluded by the procedure
    # The points beyond the final limits.
    out_of_limit: list[OutOfLimitPoint]   # points beyond the returned limits
    # The status of the baseline: clean, unstable or rejected.
    baseline_status: str                  # 'clean' | 'unstable' | 'rejected'


# Define the function that finds clean baseline limits from history (Phase I).
def trial_limits_phase_i(point_ids, values, has_cause, limits_fn, max_passes: int = PHASE_I_MAX_PASSES) -> TrialLimitsResult:
    # Explain in a note how the passes and exclusions work.
    """Phase I (trial) limits: derive clean baseline limits from historical data by removing out-of-control points that
    have a documented cause, then recomputing. Inputs are parallel sequences in time order; `limits_fn(values)` is the
    chart type's own limit function (returns cl, ucl, lcl, sigma, sigma_method).
      pass: (1) centre line and limits from the current baseline set; (2) the points beyond the limits; (3) a point is
      excluded only if it has a cause (has_cause); (4) recompute. Stop when no point with a cause is beyond the limits
      or after `max_passes` passes. Points beyond the limits without a cause are never excluded.
    Status of the final pass: 'rejected' when more than 10 % of the points were excluded (checked first); 'unstable' when a
    point is still beyond the limits; otherwise 'clean'. Excluding a point removes it from the series, so the moving
    range bridges the gap. Fewer than 2 points left raises InsufficientData (from the limit function)."""
    # Check whether the number of passes is outside the allowed range.
    if not 1 <= max_passes <= PHASE_I_MAX_PASSES:
        # If so, stop with an error.
        raise ValueError(f"Phase I allows at most {PHASE_I_MAX_PASSES} passes")
    # Turn the point IDs into plain integers.
    ids = [int(i) for i in point_ids]
    # Turn the values into a list of numbers.
    x = np.asarray(values, dtype="float64")
    # Turn the cause flags into a list of true or false values.
    cause = np.asarray(has_cause, dtype=bool)
    # Check that all three lists have the same length.
    if not (len(ids) == len(x) == len(cause)):
        # If not, stop with an error.
        raise ValueError("point_ids, values and has_cause must have the same length")
    # Check that the values are a single finite list.
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        # If not, stop with an error.
        raise ValueError("values must be a finite 1-D sequence")
    # Count all the points.
    total = len(x)
    # Start with every point kept.
    keep = np.ones(total, dtype=bool)
    # Start the pass number at zero.
    pass_no = 0
    # Repeat until told to stop.
    while True:
        # Add one to the pass number.
        pass_no += 1
        # Calculate the limits from the points kept so far.
        lim = limits_fn(x[keep])                                    # fewer than 2 points -> InsufficientData
        # Find the kept points that are beyond the limits.
        beyond = keep & ((x > lim.ucl) | (x < lim.lcl))
        # Of those, find the ones that have a documented cause.
        excludable = beyond & cause
        # Check whether none can be excluded or the last pass has been reached.
        if not excludable.any() or pass_no >= max_passes:
            # If so, stop the loop.
            break
        # Otherwise, drop the excludable points and go round again.
        keep &= ~excludable
    # Count how many points were excluded.
    n_excluded = int(total - keep.sum())
    # List the points that are beyond the final limits.
    out = [OutOfLimitPoint(ids[i], float(x[i]), bool(cause[i])) for i in np.flatnonzero(beyond)]
    # Check whether more than 10 percent of the points were excluded.
    if n_excluded / total > PHASE_I_MAX_EXCLUDED_SHARE:
        # If so, mark the baseline as rejected.
        status = "rejected"
    # Otherwise, check whether any point is still beyond the limits.
    elif out:
        # If so, mark it as unstable.
        status = "unstable"
    # Otherwise, the baseline is fine.
    else:
        # Mark it as clean.
        status = "clean"
    # Return the final limits and counts,
    return TrialLimitsResult(pass_no, lim.cl, lim.ucl, lim.lcl, lim.sigma, lim.sigma_method, int(keep.sum()), n_excluded,
                             # with the points beyond the limits and the status.
                             out, status)


# List the two ways of comparing a point with a limit.
LIMIT_COMPARISONS = ("strict", "inclusive")


# Define the function that tests each point against frozen limits (Phase II).
def fixed_limits_phase_ii(values, ucl, lcl, comparison: str = "strict") -> list[str | None]:
    # Explain in a note how the comparison works.
    """Phase II: test every plotted point against the frozen limits that apply to it. Returns, per point, 'high' (above
    the UCL), 'low' (below the LCL) or None. ucl / lcl: a scalar or one value per point (each point is tested against the
    limit row valid at its own timestamp, chosen by the caller). comparison 'strict': y > UCL or y < LCL, so a point exactly
    on a limit is not a signal; 'inclusive': y >= UCL or y <= LCL. Points are compared as given, never rounded."""
    # Check whether the comparison name is not valid.
    if comparison not in LIMIT_COMPARISONS:
        # If so, stop with an error.
        raise ValueError(f"comparison must be one of {LIMIT_COMPARISONS}, got {comparison!r}")
    # Turn the values into a list of numbers.
    y = np.asarray(values, dtype="float64")
    # Spread the upper limit so there is one per point.
    u = np.broadcast_to(np.asarray(ucl, dtype="float64"), y.shape)
    # Spread the lower limit so there is one per point.
    l = np.broadcast_to(np.asarray(lcl, dtype="float64"), y.shape)
    # Check whether the strict comparison was chosen.
    if comparison == "strict":
        # If so, a point is high when above the upper limit and low when below the lower limit.
        high, low = y > u, y < l
    # Otherwise, use the inclusive comparison.
    else:
        # Then a point on the limit also counts as a signal.
        high, low = y >= u, y <= l
    # Return "high", "low" or None for each point.
    return ["high" if h else "low" if lo else None for h, lo in zip(high, low)]


# Mark the next class as a frozen data holder.
@dataclass(frozen=True)
# Define the limits for subgroups of different sizes.
class VariableLimitsResult:
    # The grand average, weighted by size.
    cl: float                  # x double-bar, weighted by subgroup size
    # The pooled standard deviation.
    s_p: float                 # pooled standard deviation
    # The degrees of freedom plus one.
    d: int                     # sum(n_i - 1) + 1, the degrees of freedom plus one
    # The c4 factor for that number.
    c4: float                  # c4(d)
    # The sigma.
    sigma: float               # s_p / c4(d)
    # The upper limit for each subgroup.
    ucl: list[float]           # per subgroup: cl + 3 sigma / sqrt(n_i)
    # The lower limit for each subgroup.
    lcl: list[float]
    # The size of each subgroup.
    n: list[int]
    # The largest size divided by the smallest.
    size_ratio: float          # max n / min n
    # Whether the standardised chart is recommended, because the ratio is above 2.
    suggest_standardised: bool # size_ratio > 2
    # Which subgroups are single readings and so have the widest limits.
    hollow: list[bool] | None = None   # per subgroup: True for a one-reading subgroup (widest limits, no weight in s_p)
    # A hint to use the standardised chart when sizes differ by more than 2 times.
    hint: str | None = None            # 'use the standardised chart' when the sizes differ by more than a factor of 2


# Set the largest allowed ratio between subgroup sizes.
SIZE_RATIO_LIMIT = 2.0


# Define the function that calculates X-bar limits for subgroups of different sizes.
def limits_for_variable_subgroup_sizes(n, xbar, s, k: float = 3.0) -> VariableLimitsResult:
    # Explain in a note the formulas and the errors that can be raised.
    """X-bar limits for subgroups of unequal size (n_i readings, mean xbar_i, standard deviation s_i; s_i is ignored for
    n_i = 1). Centre x_dbar = sum n_i xbar_i / sum n_i;  s_p = sqrt( sum (n_i - 1) s_i^2 / sum (n_i - 1) );
    d = sum (n_i - 1) + 1;  sigma = s_p / c4(d);  limits of subgroup i: x_dbar +/- k sigma / sqrt(n_i), k = 3.
    A one-reading subgroup gets x_dbar +/- k sigma (the widest) and adds nothing to s_p. No subgroup with two or more
    readings (sum (n_i - 1) = 0) raises InsufficientData(0, 1); every s_i = 0 raises ZeroVariance. Not rounded."""
    # Turn the sizes into a list of whole numbers.
    sizes = np.asarray(n, dtype="int64")
    # Turn the averages into a list of numbers.
    means = np.asarray(xbar, dtype="float64")
    # Turn the standard deviations into a list of numbers, using not-a-number for missing ones.
    sd = np.asarray([np.nan if v is None else v for v in s], dtype="float64")
    # Check that the lists are one-dimensional and the same length.
    if sizes.ndim != 1 or not (len(sizes) == len(means) == len(sd)):
        # If not, stop with an error.
        raise ValueError("n, xbar and s must be 1-D with the same length")
    # Check whether there are no subgroups.
    if len(sizes) == 0:
        # If so, stop with an insufficient data error.
        raise InsufficientData(0, 1)
    # Check whether any size is below 1.
    if np.any(sizes < 1):
        # If so, stop with an error naming the bad position.
        raise BadArgument(f"subgroup size at index {int(np.flatnonzero(sizes < 1)[0])} must be a whole number >= 1")
    # Check whether any average is not finite.
    if not np.all(np.isfinite(means)):
        # If so, stop with an error.
        raise BadArgument("xbar must be finite")
    # Find the subgroups with 2 or more readings.
    many = sizes >= 2
    # Add up their degrees of freedom.
    dof = int(np.sum(sizes[many] - 1))
    # Check whether there are none.
    if dof < 1:
        # If so, stop with an error because the spread cannot be estimated.
        raise InsufficientData(0, 1, "No subgroup has two or more readings, so the spread cannot be estimated")
    # Check whether any of those standard deviations is not finite.
    if not np.all(np.isfinite(sd[many])):
        # If so, stop with an error.
        raise ValueError("s must be finite for every subgroup with two or more readings")
    # Calculate the pooled standard deviation.
    s_p = float(np.sqrt(np.sum((sizes[many] - 1) * sd[many] ** 2) / dof))
    # Check whether it is zero.
    if s_p == 0.0:
        # If so, stop with a zero variance error because no limits can be set.
        raise ZeroVariance("Every subgroup has zero spread, so sigma is 0 and no limits can be set")
    # Calculate the degrees of freedom plus one.
    d = dof + 1
    # Calculate sigma by correcting the pooled standard deviation with c4.
    sigma = s_p / c4_n(d)
    # Calculate the grand average, weighted by size.
    cl = float(np.sum(sizes * means) / np.sum(sizes))
    # Calculate the half width of the limits for each subgroup.
    half = k * sigma / np.sqrt(sizes.astype("float64"))
    # Calculate the ratio of the largest size to the smallest.
    ratio = float(sizes.max() / sizes.min())
    # Return the limits, with the upper and lower limit for each subgroup,
    return VariableLimitsResult(cl, s_p, d, c4_n(d), sigma, (cl + half).tolist(), (cl - half).tolist(),
                                # the sizes, the ratio, whether it is above the allowed ratio and which are single readings,
                                sizes.tolist(), ratio, ratio > SIZE_RATIO_LIMIT, (sizes == 1).tolist(),
                                # and a hint to use the standardised chart when the ratio is too big.
                                "use the standardised chart (XBAR_Z): the subgroup sizes differ by more than a factor of 2" if ratio > SIZE_RATIO_LIMIT else None)
