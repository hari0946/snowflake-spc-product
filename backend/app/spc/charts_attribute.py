# Describe this file: the maths for attribute charts (charts that count defects), with no database or clock use.
"""Attribute control charts. Pure, synchronous, float64, no I/O, no clock.

P chart (proportion defective, sample size may vary), binomial model:
  p_i = d_i / n_i;  centre p_bar = sum d_i / sum n_i over the baseline (not the mean of the p_i)
  UCL_i = min(1, p_bar + 3 sqrt(p_bar (1 - p_bar) / n_i)),  LCL_i = max(0, p_bar - 3 sqrt(p_bar (1 - p_bar) / n_i))
  z_i = (p_i - p_bar) / sqrt(p_bar (1 - p_bar) / n_i): the run rules use z_i, not the raw p.
"""
# Import dataclass so result objects can be simple read-only value holders.
from dataclasses import dataclass

# Import math for square roots, logarithms and rounding.
import math
# Import numpy for fast number-array work.
import numpy as np
# Import the chi-square distribution from scipy, under a private name, to test how much the counts vary.
from scipy.stats import chi2 as _chi2

# Import the error types this file raises when counts are bad or there is too little data.
from app.errors import BadArgument, InsufficientData, PreconditionFailed, ZeroVariance
# Import the shared SPC constants, such as the d2 factor.
from app.spc import constants

# Set the significance level (5 %) used for the two-sided variation test.
DISPERSION_ALPHA = 0.05            # two-sided: chi2 above the 97.5 % point = overdispersed, below the 2.5 % point = underdispersed
# Set the largest count allowed; bigger numbers are rejected because they are not real inspections.
MAX_COUNT = 2 ** 31                 # larger counts (or 1e30-style floats) are rejected: they overflow the integer arithmetic and are not real inspections
# Set the "small count" line: below 5 expected events, the normal-curve limits are unreliable.
SMALL_COUNT = 5.0                  # expected count n p_bar or n (1 - p_bar) below this: normal-approximation limits are unreliable


# Define an error type used when a sample's counts make no sense.
class InvalidCounts(ValueError):
    # Explain when this error is raised (size below 1, negative defects, defects above size, or non-whole numbers).
    """A sample with n < 1, d < 0 or d > n (or non-integer / non-finite counts)."""

    # Define how the error is created: it takes a message and the row numbers that are wrong.
    def __init__(self, message: str, rows: list[int]) -> None:
        # Pass the message to the normal error setup.
        super().__init__(message)
        # Keep the list of bad row numbers so the caller can point to them.
        self.rows = rows


# Define a function that checks the defective counts and sample sizes and returns them as number arrays.
def validate_counts(defectives, sample_sizes) -> tuple[np.ndarray, np.ndarray]:
    # Turn the defective counts into an array of decimal numbers.
    d = np.asarray(defectives, dtype="float64")
    # Turn the sample sizes into an array of decimal numbers.
    n = np.asarray(sample_sizes, dtype="float64")
    # Check whether the two lists are not one-dimensional or have different lengths.
    if d.ndim != 1 or d.shape != n.shape:
        # If so, stop with an error saying they must be lists of the same length.
        raise ValueError("defectives and sample_sizes must be 1-D with the same length")
    # Mark every sample that is wrong: not a finite number, size below 1, negative defects, more defects than size, fractions, or too large.
    bad = ~(np.isfinite(d) & np.isfinite(n)) | (n < 1) | (d < 0) | (d > n) | (d != np.floor(d)) | (n != np.floor(n)) | (n > MAX_COUNT)
    # Check whether any sample was marked wrong.
    if bad.any():
        # If so, stop with an error that lists the bad row numbers.
        raise InvalidCounts(f"each sample needs an integer sample size 1 <= n <= {MAX_COUNT} and 0 <= defectives <= n", np.flatnonzero(bad).tolist())
    # Return the checked defective counts and sample sizes.
    return d, n


# Make the next class a frozen value holder, so its values cannot be changed later.
@dataclass(frozen=True)
# Define a class that stores the result of the variation test.
class Dispersion:
    # The chi-square number worked out from the samples.
    chi2: float
    # The degrees of freedom (number of samples minus one).
    df: int
    # The spread of the standardised values, which is 1 when the data fit the model.
    sigma_z: float                 # sqrt(chi2 / df)
    # The verdict: fits the binomial model, overdispersed (too much variation) or underdispersed (too little).
    verdict: str                   # 'binomial_ok' | 'overdispersed' | 'underdispersed'


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for a P chart.
class PChartResult:
    # The overall proportion of defective items (the centre line).
    pbar: float
    # The proportion defective in each sample.
    p: list[float]
    # The upper control limit for each sample.
    ucl: list[float]
    # The lower control limit for each sample.
    lcl: list[float]
    # The standardised distance of each sample from the centre.
    z: list[float]
    # For each sample, whether the lower limit was cut at 0 so no low signal is possible.
    lcl_is_clamped: list[bool]     # LCL was below 0: no low-side signal possible
    # The variation test result, or None with fewer than 2 samples.
    dispersion: Dispersion | None  # None with fewer than 2 samples
    # Whether any sample is too small for the normal-curve limits to be trusted.
    small_count_warning: bool


# Define a function that works out the pooled proportion defective.
def pbar_of(defectives, sample_sizes) -> float:
    # Explain that it is total defectives divided by total items, not the average of the sample proportions.
    """p_bar = sum d / sum n (the pooled proportion, not the mean of the p_i)."""
    # Check the counts and turn them into arrays.
    d, n = validate_counts(defectives, sample_sizes)
    # Return the total defectives divided by the total items checked.
    return float(d.sum() / n.sum())


# Define a function that tests whether the samples vary as much as expected.
def dispersion_test(defectives, sample_sizes, pbar: float) -> Dispersion | None:
    # Explain the chi-square test and what over- and under-dispersion mean.
    """X^2 = sum (d_i - n_i p_bar)^2 / (n_i p_bar (1 - p_bar)) with df = k - 1 and sigma_z = sqrt(X^2 / df). Above the 97.5 % point of
    chi-square(df) the samples vary more than the binomial model allows (overdispersed), below the 2.5 % point less (underdispersed)."""
    # Check the counts and turn them into arrays.
    d, n = validate_counts(defectives, sample_sizes)
    # Count the samples.
    k = len(d)
    # Check whether there are fewer than 2 samples.
    if k < 2:
        # If so, return None, because the test needs at least 2 samples.
        return None
    # Work out the chi-square number from how far each count is from its expected count.
    x2 = float(np.sum((d - n * pbar) ** 2 / (n * pbar * (1.0 - pbar))))
    # Work out the degrees of freedom, one less than the number of samples.
    df = k - 1
    # Decide the verdict: overdispersed if chi-square is above the upper cut-off.
    verdict = ("overdispersed" if x2 > _chi2.ppf(1.0 - DISPERSION_ALPHA / 2.0, df)
               # Otherwise underdispersed if it is below the lower cut-off, otherwise the binomial model fits.
               else "underdispersed" if x2 < _chi2.ppf(DISPERSION_ALPHA / 2.0, df) else "binomial_ok")
    # Return the test result with the chi-square, degrees of freedom, spread and verdict.
    return Dispersion(x2, df, float(np.sqrt(x2 / df)), verdict)


# Define the function that builds a P chart (proportion defective, sample sizes may vary).
def p_chart(defectives, sample_sizes, pbar: float | None = None, baseline=None) -> PChartResult:
    # Explain how the centre is chosen: from the baseline, from the samples or from a frozen value.
    """P chart of the samples (d_i defectives out of n_i). The centre p_bar is the pooled proportion of `baseline` = (d, n) arrays when
    given, else of these samples, unless pbar is given (a frozen value). Limits per sample as in the module docstring, clamped to
    [0, 1]. p_bar = 0 or 1 gives no limits and raises ZeroVariance. n_i < 1, d_i > n_i or fractional counts raise InvalidCounts. The
    dispersion test and small_count_warning (n_i p_bar < 5 or n_i (1 - p_bar) < 5 for any sample) are judged on the samples
    given. Not rounded."""
    # Check the counts and turn them into arrays.
    d, n = validate_counts(defectives, sample_sizes)
    # Check whether there are no samples.
    if len(d) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether no frozen centre value was given.
    if pbar is None:
        # If so, work it out from the baseline if there is one, otherwise from these samples.
        pbar = pbar_of(*baseline) if baseline is not None else float(d.sum() / n.sum())
    # Check whether the proportion is not strictly between 0 and 1.
    if not (0.0 < pbar < 1.0):
        # If so, stop with an error, because with no variation no limits can be set.
        raise ZeroVariance("p_bar is 0 or 1, so the binomial model has no variation and no limits can be set")
    # Work out the standard error of the proportion for each sample size.
    se = np.sqrt(pbar * (1.0 - pbar) / n)
    # Work out the raw lower limit, which may fall below 0.
    raw_lcl = pbar - 3.0 * se
    # Return the result object, built from the values on the next lines.
    return PChartResult(
        # Pass the centre, each proportion, the upper limits (at most 1) and the lower limits (at least 0).
        float(pbar), (d / n).tolist(), np.minimum(1.0, pbar + 3.0 * se).tolist(), np.maximum(0.0, raw_lcl).tolist(),
        # Pass the standardised distances, the flags for cut lower limits and the variation test.
        ((d / n - pbar) / se).tolist(), (raw_lcl < 0.0).tolist(), dispersion_test(d, n, pbar),
        # Pass the small-count warning for any sample with fewer than 5 expected events or non-events.
        bool(np.any(n * pbar < SMALL_COUNT) or np.any(n * (1.0 - pbar) < SMALL_COUNT)))


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for an NP chart.
class NpChartResult:
    # The overall proportion of defective items.
    pbar: float
    # The constant sample size.
    n: int
    # The centre line, the expected number of defectives.
    cl: float                      # n p_bar
    # The upper control limit, never above the sample size.
    ucl: float                     # min(n, n p_bar + 3 sqrt(n p_bar (1 - p_bar)))
    # The lower control limit, never below 0.
    lcl: float                     # max(0, n p_bar - 3 sqrt(n p_bar (1 - p_bar)))
    # Whether the lower limit was cut at 0.
    lcl_is_clamped: bool           # the computed LCL was below 0: no low-side signal
    # The standardised distance of each count from the centre.
    z: list[float]                 # (d_i - n p_bar) / sqrt(n p_bar (1 - p_bar))
    # Whether the expected counts are too small for these limits.
    small_count_warning: bool      # n p_bar < 5 or n (1 - p_bar) < 5: exact limits recommended


# Define a function that returns the one sample size shared by all samples.
def constant_size(sample_sizes) -> int:
    # Explain that unequal sizes raise the error UNEQUAL_SAMPLE_SIZE.
    """The common sample size, or 409 UNEQUAL_SAMPLE_SIZE when the sizes differ."""
    # Turn the sizes into an array of decimal numbers.
    n = np.asarray(sample_sizes, dtype="float64")
    # Check whether there are no sizes.
    if len(n) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether any size differs from the first.
    if np.any(n != n[0]):
        # If so, stop with an error telling the user to use the P chart instead.
        raise PreconditionFailed("UNEQUAL_SAMPLE_SIZE", "The samples do not all have the same size; use the P chart")
    # Return the shared size as a whole number.
    return int(n[0])


# Define the function that builds an NP chart (count of defectives, constant sample size).
def np_chart(defectives, sample_sizes, pbar: float | None = None, baseline=None) -> NpChartResult:
    # Explain the centre line, the limits and when a count gives a signal.
    """NP chart of the defective counts d_i out of a constant sample size n. p_bar = sum d / (k n) over the baseline (or the given frozen
    value); CL = n p_bar, UCL = min(n, n p_bar + 3 sqrt(n p_bar (1 - p_bar))), LCL = max(0, n p_bar - 3 sqrt(...)). A count signals
    when it is above the UCL or below the LCL (strict; counts are integers, so a UCL of 11.54 means 12 signals). Unequal sizes raise
    409 UNEQUAL_SAMPLE_SIZE; n_i < 1, d_i > n_i or fractional counts raise InvalidCounts; p_bar = 0 or 1 raises ZeroVariance. Not rounded."""
    # Check the counts and keep the sample sizes as an array.
    d, nn = validate_counts(defectives, sample_sizes)
    # Get the single shared sample size.
    n = constant_size(nn)
    # Check whether a baseline was given.
    if baseline is not None:
        # If so, check the baseline's counts and sizes.
        bd, bn = validate_counts(*baseline)
        # Make sure the baseline and the samples all have the same size.
        constant_size(np.concatenate([bn, nn]))
        # Work out the proportion defective from the baseline.
        pbar = float(bd.sum() / bn.sum())
    # Otherwise, check whether no frozen proportion was given.
    elif pbar is None:
        # If so, work it out from these samples.
        pbar = float(d.sum() / nn.sum())
    # Check whether the proportion is not strictly between 0 and 1.
    if not (0.0 < pbar < 1.0):
        # If so, stop with an error, because no limits can be set.
        raise ZeroVariance("p_bar is 0 or 1, so the binomial model has no variation and no limits can be set")
    # Work out the standard deviation of a count.
    sd = float(np.sqrt(n * pbar * (1.0 - pbar)))
    # Work out the raw lower limit, which may fall below 0.
    raw_lcl = n * pbar - 3.0 * sd
    # Return the result object with the proportion, size, centre line, upper limit and lower limit.
    return NpChartResult(float(pbar), n, n * pbar, min(float(n), n * pbar + 3.0 * sd), max(0.0, raw_lcl), bool(raw_lcl < 0.0),
                         # Finish it with the cut flag, the standardised distances and the small-count warning.
                         ((d - n * pbar) / sd).tolist(), bool(n * pbar < SMALL_COUNT or n * (1.0 - pbar) < SMALL_COUNT))


# Define a function that checks defect counts and turns them into an array.
def validate_defect_counts(counts) -> np.ndarray:
    # Turn the counts into an array of decimal numbers.
    c = np.asarray(counts, dtype="float64")
    # Check whether the counts are not a one-dimensional list.
    if c.ndim != 1:
        # If so, stop with an error.
        raise ValueError("counts must be 1-D")
    # Mark every count that is not finite, is negative, has a fraction or is too large.
    bad = ~np.isfinite(c) | (c < 0) | (c != np.floor(c)) | (c > MAX_COUNT)
    # Check whether any count was marked.
    if bad.any():
        # If so, stop with an error that lists the bad rows.
        raise InvalidCounts(f"defect counts must be non-negative integers not above {MAX_COUNT}", np.flatnonzero(bad).tolist())
    # Return the checked counts.
    return c


# Define a function that returns the one inspection size shared by all samples.
def constant_units(units) -> float:
    # Explain that varying sizes raise the error UNEQUAL_UNITS.
    """The common inspection size, or 409 UNEQUAL_UNITS when it varies (use the U chart)."""
    # Turn the sizes into an array of decimal numbers.
    u = np.asarray(units, dtype="float64")
    # Check whether there are no sizes.
    if len(u) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether any size differs from the first.
    if np.any(u != u[0]):
        # If so, stop with an error telling the user to use the U chart.
        raise PreconditionFailed("UNEQUAL_UNITS", "The inspection size varies between samples; use the U chart")
    # Return the shared size.
    return float(u[0])


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for a C chart.
class CChartResult:
    # The average number of defects per sample.
    cbar: float
    # The centre line, the same value.
    cl: float
    # The upper control limit.
    ucl: float                     # c_bar + 3 sqrt(c_bar)
    # The lower control limit, never below 0.
    lcl: float                     # max(0, c_bar - 3 sqrt(c_bar))
    # Whether the lower limit was cut at 0.
    lcl_is_clamped: bool           # c_bar < 9
    # The standardised distance of each count from the centre.
    z: list[float]                 # (c_i - c_bar) / sqrt(c_bar)
    # The ratio of variance to average, which is 1 for ideal Poisson data and higher when defects cluster.
    dispersion_ratio: float | None # s^2 / c_bar of the counts: 1 for Poisson data, above 1 clustered defects (overdispersion)
    # Whether the average count is too small for these limits.
    small_count_warning: bool      # c_bar < 5


# Define the function that builds a C chart (count of defects in equal-sized units).
def c_chart(counts, units=None, cbar: float | None = None, baseline=None) -> CChartResult:
    # Explain the centre line, the limits and when a count gives a signal.
    """C chart of the defect counts c_i found in inspection units of constant size (Poisson model). c_bar = sum c / k over the baseline (or
    the given frozen value); CL = c_bar, UCL = c_bar + 3 sqrt(c_bar), LCL = max(0, c_bar - 3 sqrt(c_bar)), clamped for c_bar < 9. Strict
    comparison: a count equal to the UCL does not signal. Negative or fractional counts raise InvalidCounts; a varying inspection size raises
    409 UNEQUAL_UNITS; c_bar = 0 raises ZeroVariance. dispersion_ratio = sample variance / c_bar of the baseline counts (None below 2 samples)."""
    # Check the counts and turn them into an array.
    c = validate_defect_counts(counts)
    # Check whether there are no counts.
    if len(c) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether inspection sizes were given.
    if units is not None:
        # If so, make sure they are all equal.
        constant_units(units)
    # Choose the reference counts: the baseline if given, otherwise these counts.
    ref = validate_defect_counts(baseline[0]) if baseline is not None else c
    # Check whether the baseline also has inspection sizes.
    if baseline is not None and baseline[1] is not None:
        # If so, make sure the baseline and the current sizes are all equal.
        constant_units(np.concatenate([np.asarray(baseline[1], dtype="float64"), np.asarray(units if units is not None else [], dtype="float64")]))
    # Check whether no frozen average was given.
    if cbar is None:
        # If so, use the average of the reference counts.
        cbar = float(ref.mean())
    # Check whether the average is not above 0.
    if not cbar > 0.0:
        # If so, stop with an error, because no limits can be set.
        raise ZeroVariance("c_bar is 0, so the Poisson model has no variation and no limits can be set")
    # Work out the standard error, the square root of the average.
    se = float(np.sqrt(cbar))
    # Work out the raw lower limit, which may fall below 0.
    raw_lcl = cbar - 3.0 * se
    # Work out the variance-to-average ratio, or None with fewer than 2 reference counts.
    disp = float(np.var(ref, ddof=1) / ref.mean()) if len(ref) >= 2 and ref.mean() > 0 else None
    # Return the result object with the average, centre, upper limit and lower limit.
    return CChartResult(float(cbar), float(cbar), cbar + 3.0 * se, max(0.0, raw_lcl), bool(raw_lcl < 0.0), ((c - cbar) / se).tolist(), disp,
                        # Finish it with the cut flag, the standardised distances, the ratio and the small-count warning.
                        bool(cbar < SMALL_COUNT))


# Define a function that checks the inspection sizes.
def validate_units(units, k: int) -> np.ndarray:
    # Turn the sizes into an array of decimal numbers.
    u = np.asarray(units, dtype="float64")
    # Check whether the sizes are not one-dimensional or the count does not match the number of samples.
    if u.ndim != 1 or len(u) != k:
        # If so, stop with an error.
        raise ValueError("units must be 1-D with one value per sample")
    # Mark every size that is not finite, is zero or less, or is too large.
    bad = ~np.isfinite(u) | (u <= 0) | (u > MAX_COUNT)
    # Check whether any size was marked.
    if bad.any():
        # If so, stop with an error that lists the bad rows.
        raise InvalidCounts(f"the number of inspection units must be above 0 and not above {MAX_COUNT}", np.flatnonzero(bad).tolist())
    # Return the checked sizes.
    return u


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for a U chart.
class UChartResult:
    # The average number of defects per unit.
    ubar: float
    # The defects per unit in each sample.
    u: list[float]
    # The upper control limit for each sample.
    ucl: list[float]               # u_bar + 3 sqrt(u_bar / n_i)
    # The lower control limit for each sample, never below 0.
    lcl: list[float]               # max(0, u_bar - 3 sqrt(u_bar / n_i))
    # The standardised distance of each sample from the centre.
    z: list[float]                 # (u_i - u_bar) / sqrt(u_bar / n_i)
    # For each sample, whether the lower limit was cut at 0.
    lcl_is_clamped: list[bool]
    # The variation test result, or None with fewer than 2 samples.
    dispersion: Dispersion | None


# Define the function that builds a U chart (defects per unit when the amount inspected varies).
def u_chart(counts, units, ubar: float | None = None, baseline=None) -> UChartResult:
    # Explain the centre line, the limits and the variation test.
    """U chart of defects per unit when the amount inspected n_i varies (fractional units allowed). u_i = c_i / n_i;
    u_bar = sum c / sum n over the baseline (or the given frozen value). UCL_i = u_bar + 3 sqrt(u_bar / n_i), LCL_i = max(0, ...). Poisson
    model; z_i = (u_i - u_bar) / sqrt(u_bar / n_i) feeds the run rules. dispersion: X^2 = sum z_i^2 with k - 1 df and sigma_z = sqrt(X^2 / df),
    judged two-sided at alpha 0.05 (over: suggest Laney U'). Units <= 0 or bad counts raise InvalidCounts; u_bar = 0 raises ZeroVariance."""
    # Check the defect counts and turn them into an array.
    c = validate_defect_counts(counts)
    # Check the inspection sizes against the number of counts.
    n = validate_units(units, len(c))
    # Check whether there are no counts.
    if len(c) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether no frozen average was given.
    if ubar is None:
        # If so, check whether a baseline was given.
        if baseline is not None:
            # Check the baseline's counts and sizes.
            bc, bn = validate_defect_counts(baseline[0]), validate_units(baseline[1], len(baseline[0]))
            # Work out the average defects per unit from the baseline.
            ubar = float(bc.sum() / bn.sum())
        # Otherwise.
        else:
            # Work out the average defects per unit from these samples.
            ubar = float(c.sum() / n.sum())
    # Check whether the average is not above 0.
    if not ubar > 0.0:
        # If so, stop with an error, because no limits can be set.
        raise ZeroVariance("u_bar is 0, so the Poisson model has no variation and no limits can be set")
    # Work out the standard error for each sample size.
    se = np.sqrt(ubar / n)
    # Work out the raw lower limit for each sample.
    raw = ubar - 3.0 * se
    # Work out the standardised distance of each sample from the centre.
    z = (c / n - ubar) / se
    # Start with no variation test result.
    disp = None
    # Check whether there are at least 2 samples.
    if len(c) >= 2:
        # If so, add up the squared distances to get the chi-square number.
        x2 = float(np.sum(z ** 2))
        # Work out the degrees of freedom.
        df = len(c) - 1
        # Decide the verdict: overdispersed if chi-square is above the upper cut-off.
        verdict = ("overdispersed" if x2 > _chi2.ppf(1.0 - DISPERSION_ALPHA / 2.0, df)
                   # Otherwise underdispersed if below the lower cut-off, otherwise the model fits.
                   else "underdispersed" if x2 < _chi2.ppf(DISPERSION_ALPHA / 2.0, df) else "binomial_ok")
        # Save the test result, using the word "poisson_ok" when the model fits.
        disp = Dispersion(x2, df, float(np.sqrt(x2 / df)), "poisson_ok" if verdict == "binomial_ok" else verdict)
    # Return the result object with the average, rates, limits (lower cut at 0) and standardised distances.
    return UChartResult(float(ubar), (c / n).tolist(), (ubar + 3.0 * se).tolist(), np.maximum(0.0, raw).tolist(), z.tolist(),
                        # Finish it with the cut flags and the variation test.
                        (raw < 0.0).tolist(), disp)


# Set the fewest samples needed before a Laney chart is trusted.
LANEY_MIN_SAMPLES = 20


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores the variation test used for the Laney charts.
class LaneyDispersion:
    # The chi-square number worked out from the samples.
    chi2: float
    # The degrees of freedom.
    df: int
    # The lower chi-square cut-off.
    chi2_low: float                # chi-square(0.05; k - 1)
    # The upper chi-square cut-off.
    chi2_high: float               # chi-square(0.95; k - 1)
    # The verdict: model fits, overdispersed or underdispersed.
    verdict: str                   # 'binomial_ok' | 'poisson_ok' | 'overdispersed' | 'underdispersed'
    # The chart advised: the ordinary one or the Laney one, or None with fewer than 20 samples.
    recommended_chart: str | None  # 'P' | 'LANEY_P' (U: 'U' | 'LANEY_U'); None below 20 samples
    # The spread of the standardised values.
    sigma_z: float


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for a Laney P' or U' chart.
class LaneyResult:
    # Which chart family this is, "P" or "U".
    family: str
    # The centre line, the average proportion or defects per unit.
    center: float                  # p_bar or u_bar
    # The spread of the standardised values, worked out from moving ranges.
    sigma_z: float                 # MR_bar(z) / d2(2)
    # The plotted values of each sample.
    value: list[float]             # p_i or u_i
    # The ordinary standardised distances.
    z: list[float]                 # ordinary standardised values
    # The upper control limit for each sample.
    ucl: list[float]
    # The lower control limit for each sample.
    lcl: list[float]
    # For each sample, whether the lower limit was cut.
    lcl_is_clamped: list[bool]
    # The variation test result.
    dispersion: LaneyDispersion | None
    # Whether the chart is only a trial because there are fewer than 20 samples.
    is_trial: bool                 # fewer than 20 samples


# Define a helper that checks the inputs for either chart family.
def _laney_inputs(family: str, counts, sizes):
    # Check whether this is the P family.
    if family == "P":
        # If so, check the defective counts and sample sizes.
        d, n = validate_counts(counts, sizes)
        # Return the checked arrays.
        return d, n
    # Otherwise, check the defect counts.
    c = validate_defect_counts(counts)
    # Return the counts and the checked inspection sizes.
    return c, validate_units(sizes, len(c))


# Define a helper that works out the standard error of each sample.
def _std_error(family: str, center: float, n: np.ndarray) -> np.ndarray:
    # Return the P formula for the P family, otherwise the U formula.
    return np.sqrt(center * (1.0 - center) / n) if family == "P" else np.sqrt(center / n)


# Define the function that builds a Laney P' or U' chart, which widens the limits for extra variation.
def laney_pp_and_up(family: str, counts, sizes, center: float | None = None, sigma_z: float | None = None, baseline=None) -> LaneyResult:
    # Explain the method: standardise, measure the spread by moving ranges, widen the limits.
    """Laney P' (family 'P') and U' (family 'U') charts. z_i = (value_i - center) / se_i with se_i = sqrt(p_bar (1 - p_bar) / n_i) or
    sqrt(u_bar / n_i); sigma_z = MR_bar(z) / d2(2) (d2(2) = 1.128379) over consecutive z in time order; limits center +/- 3 sigma_z se_i
    (P' clamped to [0, 1], U' lower clamp 0). sigma_z above 1 means overdispersion, below 1 underdispersion, about 1 the ordinary chart.
    Dispersion test: X^2 = sum z^2 with k - 1 df against chi-square(0.05) and chi-square(0.95); P' (U') is recommended when either holds
    and k >= 20, otherwise the ordinary chart; fewer than 20 samples are trial with no recommendation. center / sigma_z default to the
    baseline's (the samples given when no baseline). Fewer than 2 samples raise InsufficientData; sigma_z = 0 or a centre outside (0, 1) /
    equal to 0 raises ZeroVariance. Not rounded."""
    # Import the chi-square distribution under another short name.
    from scipy.stats import chi2 as chi2d
    # Check whether the family is neither "P" nor "U".
    if family not in ("P", "U"):
        # If so, stop with an error.
        raise ValueError("family must be 'P' or 'U'")
    # Check the counts and sizes for this family.
    x, n = _laney_inputs(family, counts, sizes)
    # Check whether there are no samples.
    if len(x) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Use these samples as the baseline, unless a separate baseline was given.
    bx, bn = (x, n) if baseline is None else _laney_inputs(family, *baseline)
    # Check whether no centre was given.
    if center is None:
        # If so, work it out from the baseline.
        center = float(bx.sum() / bn.sum())
    # Check that the centre is allowed: between 0 and 1 for P, above 0 for U.
    ok = (0.0 < center < 1.0) if family == "P" else center > 0.0
    # Check whether the centre is not allowed.
    if not ok:
        # If so, stop with an error, because no chart can be drawn.
        raise ZeroVariance("the centre is 0 (or 1 for P), so the model has no variation and no chart can be drawn")
    # Work out the standardised distance of each baseline sample.
    base_z = (bx / bn - center) / _std_error(family, center, bn)
    # Check whether no spread value was given.
    if sigma_z is None:
        # If so, check whether the baseline has fewer than 2 values.
        if len(base_z) < 2:
            # If so, stop with an error for too little data.
            raise InsufficientData(len(base_z), 2)
        # Work out the spread from the average gap between neighbouring standardised values.
        sigma_z = float(np.mean(np.abs(np.diff(base_z))) / constants.d2(2))
    # Check whether the spread is not above 0.
    if not sigma_z > 0.0:
        # If so, stop with an error, because no limits can be set.
        raise ZeroVariance("sigma_z is 0 (all standardised values equal), so no limits can be set")
    # Work out the standard error for each sample.
    se = _std_error(family, center, n)
    # Work out the half-width of the limits: three spreads times the standard error.
    half = 3.0 * sigma_z * se
    # Work out the upper limits.
    hi = center + half
    # Work out the raw lower limits.
    lo_raw = center - half
    # Check whether this is the P family.
    if family == "P":
        # If so, keep the upper limits at or below 1.
        hi = np.minimum(1.0, hi)
    # Count the baseline samples.
    k = len(bx)
    # Start with no variation test result.
    disp = None
    # Check whether there are at least 2 baseline samples.
    if k >= 2:
        # If so, add up the squared standardised distances.
        x2 = float(np.sum(base_z ** 2))
        # Work out the degrees of freedom.
        df = k - 1
        # Look up the lower and upper chi-square cut-offs.
        low, high = float(chi2d.ppf(0.05, df)), float(chi2d.ppf(0.95, df))
        # Decide the verdict from where the chi-square number falls.
        verdict = "overdispersed" if x2 > high else "underdispersed" if x2 < low else ("binomial_ok" if family == "P" else "poisson_ok")
        # Start with no chart recommendation.
        rec = None
        # Check whether there are enough samples to give advice.
        if k >= LANEY_MIN_SAMPLES:
            # If so, recommend the Laney chart when there is a variation problem, otherwise the ordinary chart.
            rec = ("LANEY_P" if family == "P" else "LANEY_U") if verdict in ("overdispersed", "underdispersed") else family
        # Save the test result with the numbers and the advice.
        disp = LaneyDispersion(x2, df, low, high, verdict, rec, float(np.sqrt(x2 / df)))
    # Return the result object with the family, centre, spread, plotted values and standardised distances.
    return LaneyResult(family, float(center), float(sigma_z), (x / n).tolist(), ((x / n - center) / se).tolist(), hi.tolist(),
                       # Finish it with the lower limits, the cut flags, the variation test and the trial flag.
                       np.maximum(0.0, lo_raw).tolist(), (lo_raw < 0.0).tolist(), disp, k < LANEY_MIN_SAMPLES)


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores a standardised Z chart for P or U data.
class StandardizedAttributeResult:
    # Which chart family this is, "P" or "U".
    family: str
    # The raw centre, the average proportion or defects per unit.
    center_raw: float              # p_bar or u_bar
    # The plotted values of each sample.
    value: list[float]             # p_i or u_i
    # The standardised value (z) of each sample.
    z: list[float]
    # The expected count of each sample.
    expected_count: list[float]    # n_i p_bar (P) or n_i u_bar (U)
    # For each sample, whether the expected count is below 5, so zone rules are not used.
    caution: list[bool]            # expected count below 5: z is skewed and discrete, zone rules are not applied
    # The fixed lower limit of -3.
    lcl: float = -3.0
    # The fixed upper limit of +3.
    ucl: float = 3.0


# Define the function that builds a standardised Z chart for P or U data.
def standardized_p_or_u_chart_z_chart(family: str, counts, sizes, center: float | None = None, baseline=None) -> StandardizedAttributeResult:
    # Explain the formula for z and what the caution flag means.
    """Standardised attribute chart (Z chart). P: z_i = (p_i - p_bar) / sqrt(p_bar (1 - p_bar) / n_i); U: z_i = (u_i - u_bar) / sqrt(u_bar / n_i),
    with p_bar = sum d / sum n and u_bar = sum c / sum n from the baseline (or the given frozen value). CL = 0, limits +/-3 (strict),
    zones at +/-1, +/-2. expected_count = n_i p_bar (n_i u_bar); below 5 the point is flagged `caution` (the caller applies no zone rules to
    it). p_bar = 0 or 1 (u_bar = 0) raises ZeroVariance; bad counts raise InvalidCounts."""
    # Check whether the family is neither "P" nor "U".
    if family not in ("P", "U"):
        # If so, stop with an error.
        raise ValueError("family must be 'P' or 'U'")
    # Check the counts and sizes for this family.
    x, n = _laney_inputs(family, counts, sizes)
    # Check whether there are no samples.
    if len(x) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Check whether no centre was given.
    if center is None:
        # If so, use these samples as the baseline unless a separate baseline was given.
        bx, bn = (x, n) if baseline is None else _laney_inputs(family, *baseline)
        # Work out the centre from the baseline.
        center = float(bx.sum() / bn.sum())
    # Check whether the centre is not allowed for this family.
    if not ((0.0 < center < 1.0) if family == "P" else center > 0.0):
        # If so, stop with an error, because no chart can be drawn.
        raise ZeroVariance("the centre is 0 (or 1 for P), so the model has no variation and no chart can be drawn")
    # Work out the standard error for each sample.
    se = _std_error(family, center, n)
    # Work out the expected count of each sample.
    expected = n * center
    # Return the result object with the family, centre, plotted values, standardised values and expected counts.
    return StandardizedAttributeResult(family, float(center), (x / n).tolist(), ((x / n - center) / se).tolist(), expected.tolist(),
                                       # Finish it with the caution flag for expected counts below the small-count line.
                                       (expected < SMALL_COUNT).tolist())


# Set the false-alarm level (0.27 %) used for G chart limits.
G_ALPHA = 0.0027
# Set the fewest gaps needed before a G chart is trusted.
G_MIN_EVENTS = 20


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for a G chart.
class GChartResult:
    # The average gap between rare events.
    gbar: float
    # The chance of an event on any one unit.
    p_hat: float                   # 1 / (g_bar + 1)
    # The centre line, the average gap.
    cl: float                      # g_bar
    # The median gap.
    median: float                  # ln(0.5) / ln(1 - p_hat) - 1
    # The upper control limit.
    ucl: float
    # The lower control limit.
    lcl: float
    # Whether the lower limit was cut at 0.
    lcl_is_clamped: bool
    # Which limit style was used, "probability" or "three_sigma".
    limit_form: str                # 'probability' | 'three_sigma'
    # The upper limit if three-sigma limits were used instead.
    three_sigma_ucl: float         # g_bar + 3 sqrt(g_bar (g_bar + 1))
    # The 5th percentile gap, used for the "two low gaps in a row" rule.
    p5: int                        # 5th percentile of the geometric distribution (for the 'two consecutive low gaps' rule)
    # Whether the chart is only a trial because there are fewer than 20 gaps.
    is_trial: bool                 # fewer than 20 gaps


# Define a function that works out the G chart limits from the average gap.
def g_limits(gbar: float, form: str = "probability", alpha: float = G_ALPHA):
    # Explain the two limit styles and what is returned.
    """(ucl, lcl, median, p_hat, p5, three_sigma_ucl, lcl_is_clamped) for a mean gap g_bar. Probability form (default) from the geometric
    distribution with p_hat = 1 / (g_bar + 1): LCL = ceil(ln(1 - alpha/2) / ln(1 - p_hat)) - 1, UCL = ceil(ln(alpha/2) / ln(1 - p_hat)) - 1;
    3-sigma form (the source's): UCL = g_bar + 3 sqrt(g_bar (g_bar + 1)), LCL = max(0, g_bar - 3 sqrt(g_bar (g_bar + 1))), which is always 0."""
    # Import math inside the function.
    import math
    # Check whether the average gap is not above 0.
    if not gbar > 0.0:
        # If so, stop with an error, because events on consecutive units leave no variation.
        raise ZeroVariance("g_bar is 0 (events on consecutive units), so p_hat = 1 and no limits can be set")
    # Work out the chance of an event per unit from the average gap.
    p_hat = 1.0 / (gbar + 1.0)
    # Define a small helper that returns the gap size for a given probability.
    q = lambda prob: math.ceil(math.log(1.0 - prob) / math.log(1.0 - p_hat)) - 1
    # Work out the standard deviation of the gap.
    sd = math.sqrt(gbar * (gbar + 1.0))
    # Work out the three-sigma upper limit.
    ts_ucl = gbar + 3.0 * sd
    # Work out the median gap.
    median = math.log(0.5) / math.log(1.0 - p_hat) - 1.0
    # Work out the 5th percentile gap.
    p5 = q(0.05)
    # Check whether the probability limit style was chosen.
    if form == "probability":
        # If so, work out the upper limit from the geometric distribution.
        ucl = math.ceil(math.log(alpha / 2.0) / math.log(1.0 - p_hat)) - 1
        # Work out the raw lower limit, which may be below 0.
        lcl_raw = q(alpha / 2.0)                    # ceil(ln(1 - alpha/2) / ln(1 - p_hat)) - 1
        # Return the limits (lower cut at 0), median, chance of an event, 5th percentile and three-sigma upper limit.
        return float(ucl), float(max(0, lcl_raw)), median, p_hat, p5, ts_ucl, lcl_raw < 0
    # Otherwise, check whether the three-sigma style was chosen.
    if form == "three_sigma":
        # If so, work out the raw three-sigma lower limit.
        raw = gbar - 3.0 * sd
        # Return the three-sigma limits (lower cut at 0) with the other values.
        return ts_ucl, max(0.0, raw), median, p_hat, p5, ts_ucl, raw < 0
    # For any other style, stop with an error.
    raise ValueError("limit_form must be 'probability' or 'three_sigma'")


# Define the function that builds a G chart (number of units between rare events).
def g_chart(gaps, form: str = "probability", alpha: float = G_ALPHA, gbar: float | None = None) -> GChartResult:
    # Explain the model and when the chart is only a trial.
    """G chart of the number of conforming units (or hours / days) g_i between successive rare events, g_i >= 0 integers (geometric model,
    starting at 0). CL = g_bar (the mean gap of the baseline, or the given frozen value). See g_limits for the two limit forms. Fewer than
    20 gaps are trial. Negative or fractional gaps raise InvalidCounts; g_bar = 0 raises ZeroVariance."""
    # Check the gaps and turn them into an array.
    g = validate_defect_counts(gaps)
    # Check whether there are no gaps.
    if len(g) == 0:
        # If so, stop with an error for too little data.
        raise InsufficientData(0, 1)
    # Use the average gap as the centre, or the frozen value if one was given.
    gb = float(g.mean()) if gbar is None else float(gbar)
    # Work out the limits and the other values for this centre.
    ucl, lcl, med, p_hat, p5, ts, clamped = g_limits(gb, form, alpha)
    # Return the result object, marked as a trial when there are fewer than 20 gaps.
    return GChartResult(gb, p_hat, gb, med, ucl, lcl, clamped, form, ts, p5, len(g) < G_MIN_EVENTS)


# Define a function that finds which gaps give a signal.
def g_chart_signals(gaps, ucl: float, lcl: float, p5: int) -> list[list[str]]:
    # Explain the three signals: high, low, and two low gaps in a row.
    """Per gap: 'high' (g > UCL: events becoming rarer), 'low' (g < LCL), and 'two_low' at the second of two consecutive gaps below the
    5th percentile (g < p5; more frequent events). Strict comparisons."""
    # Turn the gaps into an array of decimal numbers.
    g = np.asarray(gaps, dtype="float64")
    # Start an empty list of signals for every gap.
    out: list[list[str]] = [[] for _ in range(len(g))]
    # Loop over every gap with its position.
    for i, v in enumerate(g):
        # Check whether the gap is above the upper limit.
        if v > ucl:
            # If so, add the signal "high" (events becoming rarer).
            out[i].append("high")
        # Check whether there is a lower limit and the gap is below it.
        if lcl > 0 and v < lcl:
            # If so, add the signal "low".
            out[i].append("low")
        # Check whether this gap and the one before it are both below the 5th percentile.
        if i >= 1 and v < p5 and g[i - 1] < p5:
            # If so, add the signal "two_low" (events becoming more frequent).
            out[i].append("two_low")
    # Return the list of signals for each gap.
    return out


# Set the power used to make time-between-events data more symmetric (1 divided by 3.6).
T_EXPONENT = 1.0 / 3.6                    # Nelson's transformation y = t^(1/3.6), at full precision (not 0.2777)
# Set the fewest intervals needed before a T chart is trusted.
T_MIN_INTERVALS = 20


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for a T chart.
class TChartResult:
    # The centre line on the transformed scale.
    cl_y: float
    # The upper limit on the transformed scale.
    ucl_y: float
    # The lower limit on the transformed scale.
    lcl_y: float
    # The spread on the transformed scale.
    sigma_y: float                        # MR_bar(y) / d2(2)
    # The centre line converted back to time.
    cl_time: float                        # y^3.6 back-transforms
    # The upper limit converted back to time.
    ucl_time: float
    # The lower limit converted back to time, 0 if it was not above 0.
    lcl_time: float                       # 0 when LCL_y <= 0
    # Whether the lower limit was cut, so no low signal is possible.
    lcl_is_clamped: bool                  # LCL_y <= 0: no low-side beyond-limit signal
    # Whether the chart is only a trial because there are fewer than 20 intervals.
    is_trial: bool                        # fewer than 20 intervals


# Define a function that transforms the times between events.
def t_transform(t) -> np.ndarray:
    # Turn the times into an array of decimal numbers.
    x = np.asarray(t, dtype="float64")
    # Check whether any time is not finite or is negative.
    if np.any(~np.isfinite(x)) or np.any(x < 0):
        # If so, stop with an error, because a negative time means the events are in the wrong order.
        raise BadArgument("intervals must be finite and >= 0 (a negative time between events is an ordering error)")
    # Return each time raised to the power 1 divided by 3.6.
    return x ** T_EXPONENT


# Define a function that warns when the intervals do not look exponential.
def exponential_fit_warning(intervals, min_n: int = 8) -> bool | None:
    # Explain what the warning means and when the test cannot run.
    """True when the intervals fail an Anderson-Darling test for an exponential distribution (5 % level, scale estimated): the T chart's
    transformation then does not give a symmetric statistic. None when the test cannot run (fewer than min_n intervals or no spread)."""
    # Import scipy's stats tools inside the function.
    from scipy import stats
    # Turn the intervals into an array of decimal numbers.
    x = np.asarray(intervals, dtype="float64")
    # Check whether there are too few intervals, no spread, a negative value or a non-finite value.
    if len(x) < min_n or np.ptp(x) == 0.0 or np.any(x < 0) or not np.all(np.isfinite(x)):
        # If so, return None, because the test cannot run.
        return None
    # Ignore number warnings while the test runs.
    with np.errstate(all="ignore"):
        # Run the Anderson-Darling test for an exponential distribution.
        r = stats.anderson(x, "expon")
    # Return true if the test statistic is above the 5 % cut-off.
    return bool(r.statistic > r.critical_values[2])


# Define a function that converts transformed values back to time.
def t_back_transform(y) -> np.ndarray:
    # Explain that negative values are shown as 0 and overflows become not-a-number.
    """t = y^3.6 (negative y shown as 0). A value that overflows float64 comes back as NaN, never inf: callers null it with reason OVERFLOW."""
    # Ignore overflow and invalid-number warnings.
    with np.errstate(over="ignore", invalid="ignore"):
        # Raise each value (at least 0) to the power 3.6.
        out = np.maximum(np.asarray(y, dtype="float64"), 0.0) ** 3.6
    # Return the values, replacing any infinite result with not-a-number.
    return np.where(np.isfinite(out), out, np.nan)


# Define the function that builds a T chart (time between rare events).
def t_chart(intervals, center_y: float | None = None, sigma_y: float | None = None) -> TChartResult:
    # Explain the transformation, the limits and the back-conversion for display.
    """T chart for the time between rare events. y = t^(1/3.6) (Nelson: an exponential variable to that power is close to symmetric), an
    individuals chart on y: CL = y_bar, sigma = MR_bar(y) / d2(2) with d2(2) = 1.128379, limits y_bar +/- 3 sigma; back-transformed for display
    with t = y^3.6, a non-positive LCL_y shown as 0 (and then no low-side beyond-limit signal is possible). center_y / sigma_y are the frozen
    values. t = 0 (two events at the same instant) gives y = 0 and is allowed. Fewer than 2 intervals raise InsufficientData(k, 2);
    sigma = 0 raises ZeroVariance. Not rounded."""
    # Transform the intervals.
    y = t_transform(intervals)
    # Check whether the centre or spread was not given.
    if center_y is None or sigma_y is None:
        # If so, check whether there are fewer than 2 transformed values.
        if len(y) < 2:
            # If so, stop with an error for too little data.
            raise InsufficientData(len(y), 2)
        # Use the average of the transformed values as the centre.
        center_y = float(y.mean())
        # Work out the spread from the average gap between neighbouring values.
        sigma_y = float(np.mean(np.abs(np.diff(y))) / constants.d2(2))
    # Check whether the spread is not above 0.
    if not sigma_y > 0.0:
        # If so, stop with an error, because no limits can be set.
        raise ZeroVariance("the transformed intervals do not vary, so no limits can be set")
    # Work out the upper and lower limits, three spreads from the centre.
    ucl, lcl = center_y + 3.0 * sigma_y, center_y - 3.0 * sigma_y
    # Convert the centre and both limits back to time (the lower one never below 0).
    cl_t, ucl_t, lcl_t = (float(t_back_transform(v)) for v in (center_y, ucl, max(lcl, 0.0)))
    # Return the result object with all values, marked as a trial when there are fewer than 20 intervals.
    return TChartResult(float(center_y), ucl, lcl, float(sigma_y), cl_t, ucl_t, lcl_t, bool(lcl <= 0.0), len(y) < T_MIN_INTERVALS)


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for a demerit chart.
class DemeritResult:
    # The weighted centre line.
    center: float                      # u_D = sum_j w_j u_j
    # The sum used to work out the spread of each sample.
    var_sum: float                     # sum_j w_j^2 u_j: sigma_i = sqrt(var_sum / n_i)
    # The defect rate of each class in the baseline.
    class_rates: dict                  # u_j per class (baseline defects per unit)
    # The weight given to each class.
    weights: dict
    # The plotted demerits per unit for each sample.
    value: np.ndarray                  # D_i / n_i for the sample counts given (empty when none)
    # The total weighted demerits for each sample.
    demerits_total: np.ndarray         # D_i = sum_j w_j c_ij
    # The spread of each sample.
    sigma: np.ndarray                  # sigma_i
    # The upper control limit for each sample.
    ucl: np.ndarray
    # The lower control limit for each sample, never below 0.
    lcl: np.ndarray                    # clamped at 0
    # For each sample, whether the lower limit was cut.
    lcl_is_clamped: np.ndarray
    # The standardised distance of each sample from the centre.
    z: np.ndarray                      # (value - center) / sigma_i
    # Whether the chart is only a trial because there are fewer than 20 baseline samples.
    is_trial: bool                     # fewer than 20 baseline samples


# Define the function that builds a demerit chart (defects of several classes, each with its own weight).
def demerit_d_chart(weights: dict, counts: dict, units, baseline_counts: dict | None = None, baseline_units=None,
                    # Finish the list of inputs with the optional frozen centre and spread sum.
                    center: float | None = None, var_sum: float | None = None) -> DemeritResult:
    # Explain the weights, the centre and the limits.
    """Demerit (D) chart. Sample i of n_i units with c_ij defects of class j and weights w_j (>= 0, a 0 weight is allowed): the plotted value is
    u_i = sum_j w_j c_ij / n_i; centre u_D = sum_j w_j u_j with u_j = sum_i c_ij / sum_i n_i over the baseline (the samples given when no baseline
    is passed); sigma_i = sqrt(sum_j w_j^2 u_j / n_i); limits u_D +/- 3 sigma_i, lower clamped at 0. Classes are Poisson and independent.
    A class missing from `counts` counts 0; a class in `counts` without a weight raises InvalidCounts (unknown class). center / var_sum are frozen
    values (both given) that replace the baseline estimates. u_D = 0 raises ZeroVariance. Not rounded."""
    # Turn the weights into decimal numbers keyed by class name.
    w = {str(k): float(v) for k, v in weights.items()}
    # Check whether there are no classes, or any weight is not finite or is negative.
    if not w or any((not math.isfinite(v)) or v < 0 for v in w.values()):
        # If so, stop with an error.
        raise InvalidCounts("weights must be finite and >= 0, with at least one class", [])
    # List the classes in the counts that have no weight.
    unknown = [k for k in counts if str(k) not in w]
    # Check whether there are any such classes.
    if unknown:
        # If so, stop with an error naming the unknown classes.
        raise InvalidCounts(f"unknown defect class {unknown}", [])
    # Turn the inspection sizes into an array of decimal numbers.
    n = np.asarray(units, dtype="float64")
    # Check whether any size is not above 0 or is not a finite number.
    if np.any(~(n > 0)) or np.any(~np.isfinite(n)):
        # If so, stop with an error that lists the bad rows.
        raise InvalidCounts("every sample needs units above 0", np.flatnonzero(~(n > 0)).tolist())
    # Build an array of counts for each class, using zeros for a class with no counts.
    cmat = {j: np.asarray(counts.get(j, np.zeros(len(n))), dtype="float64") for j in w}
    # Loop over each class and its counts.
    for j, c in cmat.items():
        # Check whether the counts and sizes have different lengths.
        if c.shape != n.shape:
            # If so, stop with an error.
            raise ValueError("counts and units must have the same length")
        # Check that the counts are valid defect counts.
        validate_defect_counts(c)
    # Check whether the centre or spread sum must be worked out from a baseline.
    if center is None or var_sum is None:
        # Use the baseline counts if given, otherwise the current counts.
        bc = counts if baseline_counts is None else baseline_counts
        # Use the baseline sizes if given, otherwise the current sizes.
        bn = n if baseline_units is None else np.asarray(baseline_units, dtype="float64")
        # Check whether the baseline has no samples or any size is not above 0.
        if len(bn) == 0 or np.any(~(bn > 0)):
            # If so, stop with an error.
            raise InvalidCounts("the baseline needs samples with units above 0", [])
        # Start an empty dictionary for the defect rate of each class.
        rates = {}
        # Loop over every class.
        for j in w:
            # Get the baseline counts for this class, using zeros if there are none.
            bj = np.asarray(bc.get(j, np.zeros(len(bn))), dtype="float64")
            # Check that they are valid defect counts.
            validate_defect_counts(bj)
            # Work out this class's defect rate: its total defects divided by the total units.
            rates[j] = float(bj.sum() / bn.sum())
        # Work out the centre: the weighted sum of the class rates.
        center = sum(w[j] * rates[j] for j in w)
        # Work out the spread sum: weights squared times rates, added up.
        var_sum = sum(w[j] ** 2 * rates[j] for j in w)
        # Count the baseline samples.
        nb = len(bn)
    # Otherwise (a frozen centre and spread sum were given).
    else:
        # Use no class rates and treat the baseline as big enough, because the trial status is stored elsewhere.
        rates, nb = {}, T_MIN_INTERVALS                                    # frozen: trial status comes from the stored N_POINTS
    # Check whether the centre or the spread sum is not above 0.
    if not center > 0.0 or not var_sum > 0.0:
        # If so, stop with an error, because no limits can be set.
        raise ZeroVariance("the baseline holds no weighted defects, so no limits can be set")
    # Work out the total weighted demerits of each sample.
    total = sum(w[j] * cmat[j] for j in w) if len(n) else np.zeros(0)
    # Work out the demerits per unit of each sample.
    value = total / n if len(n) else np.zeros(0)
    # Work out the spread for each sample.
    sigma = np.sqrt(var_sum / n) if len(n) else np.zeros(0)
    # Work out the raw lower limit for each sample.
    raw_lcl = center - 3.0 * sigma
    # Return the result object with the centre, spread sum, class rates, weights, plotted values, totals, spreads and upper limits.
    return DemeritResult(float(center), float(var_sum), rates, w, value, total, sigma, center + 3.0 * sigma,
                         # Finish it with the lower limits (at least 0), the cut flags, the standardised distances and the trial flag.
                         np.maximum(raw_lcl, 0.0), raw_lcl < 0.0, (value - center) / sigma if len(n) else np.zeros(0), nb < 20)


# Set the false-alarm level (0.27 %) used for CCC chart limits.
CCC_ALPHA = 0.0027


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores everything calculated for a CCC chart.
class CccResult:
    # The assumed fraction of defective items when the process is in control.
    p0: float
    # The false-alarm level used.
    alpha: float
    # The upper control limit.
    ucl: float                         # ln(alpha/2) / ln(1 - p0)
    # The median count.
    median: float                      # ln(0.5) / ln(1 - p0)
    # The lower control limit.
    lcl: float                         # ln(1 - alpha/2) / ln(1 - p0)
    # The average count of good items in the baseline, or None if p0 was given.
    nbar: float | None                 # mean conforming count of the baseline (None when p0 was given)
    # Whether a single low point can signal (the lower limit is at least 1).
    low_signal_possible: bool          # LCL >= 1; below 1 no single-point low signal is raised (rely on the run rule)
    # Whether the chart is only a trial.
    is_trial: bool


# Define a function that works out the CCC chart limits.
def ccc_limits(p0: float, alpha: float = CCC_ALPHA) -> tuple[float, float, float]:
    # Explain what it returns and the formula behind it.
    """(ucl, median, lcl) of the cumulative count of conforming chart for an in-control defective fraction p0: P(N >= n) = (1 - p0)^n."""
    # Check whether p0 is not a plain number strictly between 0 and 1.
    if isinstance(p0, bool) or not isinstance(p0, (int, float)) or not (math.isfinite(p0) and 0.0 < p0 < 1.0):
        # If so, stop with an error.
        raise BadArgument(f"p0 must be strictly between 0 and 1, got {p0!r}")
    # Check whether alpha is not a plain number strictly between 0 and 1.
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 < alpha < 1.0:
        # If so, stop with an error.
        raise BadArgument(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    # Work out the log of one minus p0 in a way that stays accurate for tiny values.
    d = math.log1p(-p0)                               # ln(1 - p0) without cancellation: p0 = 1e-12 must not become ln(1) = 0
    # Return the upper limit, the median and the lower limit.
    return math.log(alpha / 2.0) / d, math.log(0.5) / d, math.log(1.0 - alpha / 2.0) / d


# Define the function that builds a CCC chart (number of good items counted until a defect).
def cumulative_count_of_conforming_ccc_chart(counts=None, p0: float | None = None, alpha: float = CCC_ALPHA) -> CccResult:
    # Explain how p0 is given or estimated, and when a signal happens.
    """CCC chart limits. p0 is given (a configured in-control defective fraction) or estimated from the baseline counts as 1 / (N_bar + 1)
    (N_bar = mean conforming items before a defective). p0 outside (0, 1) raises ValueError (route: 400); a baseline N_bar = 0 gives p0 = 1
    and raises ZeroVariance; with neither input InsufficientData. Limits are not rounded. A count N signals when N > UCL (fewer defectives:
    improvement) or N < LCL (more defectives: deterioration), both strict."""
    # Start with no baseline average.
    nbar = None
    # Start with zero baseline counts.
    k = 0
    # Check whether p0 was not given.
    if p0 is None:
        # If so, turn the baseline counts into an array.
        x = np.asarray([] if counts is None else counts, dtype="float64")
        # Check whether there are no counts.
        if len(x) == 0:
            # If so, stop with an error for too little data.
            raise InsufficientData(0, 1)
        # Check whether any count is not finite, is negative or has a fraction.
        if np.any(~np.isfinite(x)) or np.any(x < 0) or np.any(x != np.floor(x)):
            # If so, stop with an error.
            raise BadArgument("counts must be non-negative integers")
        # Work out the average count and how many counts there are.
        nbar, k = float(x.mean()), len(x)
        # Check whether the average is 0.
        if nbar == 0.0:
            # If so, stop with an error, because defects came back to back.
            raise ZeroVariance("the baseline has defectives back to back (N_bar = 0), so p0 = 1 and no limits can be set")
        # Estimate p0 as one divided by the average plus one.
        p0 = 1.0 / (nbar + 1.0)
    # Work out the three limits for this p0.
    ucl, med, lcl = ccc_limits(p0, alpha)
    # Return the result object, marked as a trial when there are fewer than 20 counts.
    return CccResult(float(p0), alpha, ucl, med, lcl, nbar, lcl >= 1.0, k < 20)


# Set the false-alarm level (0.27 %) used for exact limits.
EXACT_ALPHA = 0.0027


# Make the next class a frozen value holder.
@dataclass(frozen=True)
# Define a class that stores the exact probability limits of a count.
class ExactLimits:
    # Which distribution was used, binomial or Poisson.
    distribution: str
    # The upper limit: a count above it signals.
    ucl: int                           # smallest integer c with P(X <= c) >= 1 - alpha/2; signal when X > ucl
    # The lower limit: a count below it signals, or None if no lower limit is possible.
    lcl: int | None                    # largest integer c with P(X < c) <= alpha/2; signal when X < lcl; None when P(X = 0) > alpha/2
    # The real chance of going above the upper limit.
    achieved_alpha_upper: float        # P(X > ucl)
    # The real chance of going below the lower limit, or None.
    achieved_alpha_lower: float | None # P(X < lcl)
    # The ordinary three-sigma upper limit, for comparison.
    three_sigma_ucl: float
    # The chance of a count of exactly zero.
    p_zero: float                      # P(X = 0)
    # Whether a lower limit exists.
    lcl_exists: bool = True            # False when P(X = 0) > alpha/2: no lower limit is possible
    # Which approximation was used for very large samples, if any.
    approximation: str | None = None   # 'poisson' | 'normal' when n > 1e6 made the exact distribution an approximation (a note, not a silent switch)
    # A code saying a limit could not be worked out, if that happened.
    reason_code: str | None = None     # QUANTILE_UNDEFINED when a quantile was not finite


# Set the sample size above which an approximation replaces the exact binomial.
EXACT_APPROX_ABOVE_N = 1_000_000          # above this n the binomial is replaced by an approximation (and the response says so)
# Set the proportion at or below which the Poisson approximation is used.
EXACT_POISSON_P = 0.1                     # approximation by Poisson(n p) when p <= this, otherwise by the normal


# Define the function that works out exact probability limits for a count.
def exact_probability_limits(distribution: str, mean: float, n: int | None = None, alpha: float = EXACT_ALPHA) -> ExactLimits:
    # Explain the distributions, the tails, the lower limit and the approximations.
    """Exact (probability) limits of a count X from the in-control distribution: Binomial(n, p) with p = mean / n, or Poisson(mean)
    (mean = n p-bar or c-bar). Alpha is split evenly over the tails (alpha/2 each); counts are discrete so the achieved tail probabilities
    are reported and are usually below alpha/2. lcl is None (lcl_exists False) when P(X = 0) > alpha/2. A mean of 0 (p-bar = 0 or c-bar = 0) or a
    binomial p of 1 raises ZeroVariance (no chart). n < 1 or non-integer, a mean outside [0, n], or alpha outside (0, 1) raise BadArgument (400).
    n above 1e6: Poisson(n p) when p <= 0.1, otherwise a normal approximation, with `approximation` naming it. A quantile that is not finite
    gives null limits with reason_code QUANTILE_UNDEFINED."""
    # Import the three distributions from scipy inside the function.
    from scipy.stats import binom, norm, poisson
    # Check whether the distribution is neither "binomial" nor "poisson".
    if distribution not in ("binomial", "poisson"):
        # If so, stop with an error.
        raise BadArgument("distribution must be 'binomial' or 'poisson'")
    # Check whether alpha is not a plain number strictly between 0 and 1.
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not (0.0 < alpha < 1.0):
        # If so, stop with an error.
        raise BadArgument(f"alpha must be strictly between 0 and 1, got {alpha!r}")
    # Check whether the mean is not a finite number of at least 0.
    if isinstance(mean, bool) or not isinstance(mean, (int, float)) or not math.isfinite(mean) or mean < 0:
        # If so, stop with an error.
        raise BadArgument(f"the mean must be finite and >= 0, got {mean!r}")
    # Start with no approximation in use.
    approx = None
    # Check whether the binomial distribution was chosen.
    if distribution == "binomial":
        # Check whether the sample size is missing or is not a whole number of at least 1.
        if isinstance(n, bool) or n is None or not isinstance(n, (int, float)) or not math.isfinite(n) or int(n) != n or n < 1:
            # If so, stop with an error.
            raise BadArgument(f"n must be a whole number >= 1, got {n!r}")
        # Work out the proportion from the mean and the sample size.
        p = mean / n
        # Check whether the proportion is outside 0 to 1.
        if not 0.0 <= p <= 1.0:
            # If so, stop with an error.
            raise BadArgument("the binomial mean must be between 0 and n (p-bar outside [0, 1])")
        # Check whether the proportion is exactly 0 or 1.
        if p == 0.0 or p == 1.0:
            # If so, stop with an error, because no limits can be set.
            raise ZeroVariance("p-bar is 0 or 1, so no probability limits can be set")
        # Work out the standard deviation of the count.
        sigma = math.sqrt(n * p * (1.0 - p))
        # Check whether the sample size is above the approximation threshold.
        if n > EXACT_APPROX_ABOVE_N:
            # If so, choose the Poisson approximation for small proportions, otherwise the normal one.
            approx = "poisson" if p <= EXACT_POISSON_P else "normal"
            # Use the Poisson distribution for that approximation, or no distribution for the normal one.
            d = poisson(mean) if approx == "poisson" else None
        # Otherwise.
        else:
            # Use the exact binomial distribution.
            d = binom(int(n), p)
    # Otherwise (the Poisson distribution was chosen).
    else:
        # Check whether the mean is 0.
        if mean == 0.0:
            # If so, stop with an error, because no limits can be set.
            raise ZeroVariance("c-bar is 0, so no probability limits can be set")
        # Use the Poisson distribution with this mean.
        d = poisson(mean)
        # Work out the standard deviation as the square root of the mean.
        sigma = math.sqrt(mean)
    # Split the false-alarm level evenly over both tails.
    half = alpha / 2.0
    # Work out the ordinary three-sigma upper limit, for comparison.
    ts_ucl = float(mean + 3.0 * sigma)
    # Check whether the normal approximation is needed (there is no distribution object).
    if d is None:                                          # normal approximation (continuity-corrected, integer limits)
        # Look up the normal cut-off for the upper tail.
        z = float(norm.ppf(1.0 - half))
        # Work out the upper limit as a whole number.
        ucl = int(math.ceil(mean + z * sigma - 0.5))
        # Work out the raw lower limit with a half-unit correction.
        raw_lcl = mean - z * sigma + 0.5
        # Use it as the lower limit if it is at least 1, otherwise there is no lower limit.
        lcl = int(math.floor(raw_lcl)) if raw_lcl >= 1.0 else None
        # Work out the chance of a count of zero.
        p_zero = float(norm.cdf((0.5 - mean) / sigma))
        # Return the result object with the upper limit, the lower limit and the real upper-tail chance.
        return ExactLimits(distribution, ucl, lcl, float(norm.sf((ucl + 0.5 - mean) / sigma)),
                           # Finish it with the real lower-tail chance, the three-sigma limit, the zero chance, whether a lower limit exists and the approximation used.
                           None if lcl is None else float(norm.cdf((lcl - 0.5 - mean) / sigma)), ts_ucl, p_zero, lcl is not None, approx)
    # Ignore number warnings while the quantiles are worked out.
    with np.errstate(all="ignore"):
        # Look up the counts that cut off the upper and lower tails.
        u, q0 = d.ppf(1.0 - half), d.ppf(half)
    # Check whether either count is not a finite number.
    if not (math.isfinite(u) and math.isfinite(q0)):
        # If so, return a result with no limits and the code QUANTILE_UNDEFINED.
        return ExactLimits(distribution, None, None, None, None, ts_ucl, float(d.pmf(0)), False, approx, "QUANTILE_UNDEFINED")
    # Take the upper cut-off as a whole number.
    ucl = int(u)
    # Check whether the upper tail is still too big at that count (a rounding guard).
    if d.cdf(ucl) < 1.0 - half:                    # guard against ppf rounding at the boundary
        # If so, move the upper limit up by one.
        ucl += 1
    # Otherwise, check whether the limit can safely move down by one.
    elif ucl > 0 and d.cdf(ucl - 1) >= 1.0 - half:
        # If so, move the upper limit down by one.
        ucl -= 1
    # Take the lower cut-off as a whole number.
    k0 = int(q0)
    # Choose the lower limit count from where the chance crosses half of alpha.
    c = k0 if d.cdf(k0) > half else k0 + 1          # largest c with cdf(c - 1) <= alpha/2
    # Use it as the lower limit only if it is at least 1 and fits the tail rule, otherwise there is none.
    lcl = c if c >= 1 and d.cdf(c - 1) <= half else None
    # Return the result object with the upper limit, the lower limit and the real upper-tail chance.
    return ExactLimits(distribution, ucl, lcl, float(d.sf(ucl)), None if lcl is None else float(d.cdf(lcl - 1)),
                       # Finish it with the real lower-tail chance, the three-sigma limit, the zero chance, whether a lower limit exists and the approximation used.
                       ts_ucl, float(d.pmf(0)), lcl is not None, approx)
