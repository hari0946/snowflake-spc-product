# Start of the file description: the SPC constants for subgroup sizes 2 to 25, worked out once at start-up and kept.
"""SPC constants for subgroup sizes n = 2..25, computed once at start-up and cached.

Pure and read-only: float64, no I/O, no clock. Tables are built at import time with
scipy.integrate; the accessors only look values up.

  d2(n) = integral over the real line of [1 - Phi(x)^n - (1 - Phi(x))^n] dx
  d3(n) = sqrt(E[W^2] - d2(n)^2), W the range of n standard normal values, with
          E[W^2] = 2 * double integral over x < y of [1 - Phi(y)^n - (1 - Phi(x))^n + (Phi(y) - Phi(x))^n] dx dy
  c4(n) = sqrt(2 / (n - 1)) * Gamma(n/2) / Gamma((n - 1)/2)    (math.lgamma up to n = 1000, asymptotic series above)
  A2 = 3 / (d2 sqrt(n))             A3 = 3 / (c4 sqrt(n))
  D3 = max(0, 1 - 3 d3 / d2)        D4 = 1 + 3 d3 / d2
  B3 = max(0, 1 - 3 sqrt(1 - c4^2) / c4)     B4 = 1 + 3 sqrt(1 - c4^2) / c4
  E2 = 3 / d2
  e_M(n) = sd of the midrange M = (min + max) / 2 of n standard normal values (MIDRANGE_SD), with
          Var(M) = double integral over x < y of ((x + y) / 2)^2 n (n - 1) phi(x) phi(y) (Phi(y) - Phi(x))^(n - 2) dx dy
"""
# Import math, for square roots, logs and the gamma function.
import math
# Import warnings, so a numeric warning can be turned into an error.
import warnings
# Import a read-only dictionary type, so the tables cannot be changed later.
from types import MappingProxyType
# Import the Mapping type, used to describe those read-only tables.
from typing import Mapping

# Import numpy, a library for number calculations.
import numpy as np
# Import the integration tools from scipy.
from scipy import integrate
# Import ndtr, the normal curve's cumulative probability function.
from scipy.special import ndtr

# Import the errors used when a constant is asked for wrongly or is broken.
from app.errors import BadArgument, ConstantsCorrupt, ConstantsVersionMismatch

# Version tag of the SPC constants set. Reported as meta.constants_version and by GET /api/v1/constants/{n}.
# The version name of this set of constants; it is reported in answers.
CONSTANTS_VERSION: str | None = "v1"

# The smallest subgroup size in the tables.
N_MIN = 2
# The largest subgroup size in the tables.
N_MAX = 25
# A fixed number, the square root of 2 times pi, used by the normal curve.
_SQRT_2PI = math.sqrt(2.0 * math.pi)
# How far out the integrals are cut; beyond 10 the curve is so tiny that it changes nothing.
_TAIL = 10.0  # phi(10) ~ 1e-23: truncating the real line here changes nothing in float64


# How accurate the integrals must be; if not, the release is blocked.
SEED_TOLERANCE = 1e-10      # the integrals must be this accurate or the release is blocked (no run-time approximation exists)


# Define an error for when the constants cannot be calculated accurately enough.
class ConstantsSeedError(RuntimeError):
    # Description text: it is raised at import, so a bad table never reaches users.
    """The constants table could not be seeded to tolerance. Raised at import: the release is blocked, never an approximate fallback."""


# Define a helper that checks an integral result and returns its value.
def _checked(result: tuple, what: str) -> float:
    # Description text: it refuses a value whose error estimate is too big.
    """(value, error estimate[, ...]) from scipy.integrate: refuse a value whose error estimate is above SEED_TOLERANCE."""
    # Read the value and its error estimate as decimal numbers.
    value, err = float(result[0]), float(result[1])
    # If either is not a finite number, or the error is too big, do the next line.
    if not (math.isfinite(value) and math.isfinite(err)) or err > SEED_TOLERANCE:
        # Raise an error saying the integral did not converge.
        raise ConstantsSeedError(f"integration for {what} did not converge to {SEED_TOLERANCE:g} (error estimate {err:g})")
    # Return the checked value.
    return value


# Define the normal curve's height at a point x.
def _phi(x: float) -> float:
    # Return the standard normal density at x.
    return math.exp(-0.5 * x * x) / _SQRT_2PI


# Define the function that calculates d2 for subgroup size n.
def _d2(n: int) -> float:
    # Define the inner function that is integrated.
    def f(x: float) -> float:
        # Get the normal cumulative probability at x.
        p = float(ndtr(x))
        # Return one minus the chance that all n values are below x, minus the chance that all are above.
        return 1.0 - p**n - (1.0 - p) ** n

    # Open a block that watches for numeric warnings.
    with warnings.catch_warnings():
        # Turn integration warnings into errors, so a warning cannot pass as a value.
        warnings.simplefilter("error", integrate.IntegrationWarning)            # a quad warning is a failure, not a value
        # Start a block that catches those errors.
        try:
            # Integrate over the whole number line and return the checked result.
            return _checked(integrate.quad(f, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13, limit=400), f"d2({n})")
        # If the integration gave a warning, catch it.
        except integrate.IntegrationWarning as w:
            # Raise a seeding error that names d2 and the warning.
            raise ConstantsSeedError(f"integration for d2({n}) warned: {w}") from None


# Define the function that calculates the expected squared range for size n.
def _expected_range_squared(n: int) -> float:
    # Description text: it is a double integral over a square that is cut at plus and minus 10.
    """E[W^2] = 2 * double integral over x < y of [1 - Phi(y)^n - (1 - Phi(x))^n + (Phi(y) - Phi(x))^n] dx dy.
    The integrand vanishes in the tails, so the real plane is truncated at +/- _TAIL (error far below 1e-10)."""
    # Define the inner function; the double integral gives y as the inner variable.
    def f(y: float, x: float) -> float:        # dblquad integrates f(y, x) with y as the inner variable
        # Return the value to integrate for the squared range.
        return 1.0 - float(ndtr(y)) ** n - (1.0 - float(ndtr(x))) ** n + (float(ndtr(y)) - float(ndtr(x))) ** n

    # Run the double integral over the plane and check its result.
    value = _checked(integrate.dblquad(f, -_TAIL, _TAIL, lambda x: x, lambda x: _TAIL, epsabs=1e-13, epsrel=1e-13), f"E[W^2] for n = {n}")
    # Return twice that value.
    return float(2.0 * value)


# Define the function that calculates the standard deviation of the midrange for size n.
def _midrange_sd(n: int) -> float:
    # Description text: it is 1 over the square root of 2 for n = 2.
    """sd of the midrange of n standard normal values (E[M] = 0 by symmetry). n = 2 gives 1 / sqrt(2) = 0.7071."""
    # Define the inner function that is integrated.
    def f(y: float, x: float) -> float:
        # Return the value to integrate for the midrange variance.
        return (0.25 * (x + y) ** 2 * n * (n - 1) * _phi(x) * _phi(y) * (float(ndtr(y)) - float(ndtr(x))) ** (n - 2))

    # Run the double integral and check its result.
    value = _checked(integrate.dblquad(f, -_TAIL, _TAIL, lambda x: x, lambda x: _TAIL, epsabs=1e-13, epsrel=1e-13), f"midrange sd for n = {n}")
    # Return the square root of that variance.
    return math.sqrt(value)


# The largest decimal number below 1; used so c4 never reaches exactly 1.
_BELOW_ONE = math.nextafter(1.0, 0.0)   # the largest float below 1
# The largest n for which the log-gamma method is accurate enough.
_C4_LGAMMA_MAX_N = 1000   # the log-gamma difference is accurate to ~2e-13 up to here, then it degrades (error ~ n log n x 1e-16)


# Define the function that calculates c4 for subgroup size n.
def _c4(n: int) -> float:
    # Description text: the formula, and why a different method is used for large n.
    """c4(n) = sqrt(2/(n-1)) * Gamma(n/2) / Gamma((n-1)/2).
    n <= 1000: exp(lgamma(n/2) - lgamma((n-1)/2)) via math.lgamma (the direct gamma overflows above n ~ 340).
    n > 1000: the log-gamma difference subtracts two huge numbers and loses precision (7e-9 at n = 1e7, and it can
    exceed 1 near n = 1e9), so the asymptotic expansion of Gamma(z + 1/2) / Gamma(z) with z = (n - 1)/2 is used:
        c4 = 1 - 1/(8z) + 1/(128 z^2) + 5/(1024 z^3) - 21/(32768 z^4) - 399/(262144 z^5) + 869/(4194304 z^6)
    (error far below 1e-17 for z >= 500), which keeps the result strictly inside (0.79, 1)."""
    # If n is small enough for the log-gamma method, do the next line.
    if n <= _C4_LGAMMA_MAX_N:
        # Calculate c4 from the log-gamma values.
        value = math.sqrt(2.0 / (n - 1)) * math.exp(math.lgamma(n / 2.0) - math.lgamma((n - 1) / 2.0))
    # Otherwise n is very large, so do the next lines.
    else:
        # Work out z, the series variable.
        z = (n - 1) / 2.0
        # Calculate c4 from an asymptotic series; this is the first part of it.
        value = (1.0 - 1.0 / (8 * z) + 1.0 / (128 * z ** 2) + 5.0 / (1024 * z ** 3) - 21.0 / (32768 * z ** 4)
                 # This is the rest of that series.
                 - 399.0 / (262144 * z ** 5) + 869.0 / (4194304 * z ** 6))
    # Return the value, but never as high as 1.0, even if round-off tries.
    return min(value, _BELOW_ONE)                       # round-off must never give exactly 1.0 or more


# Define the function that returns 1 minus c4 without losing digits.
def _one_minus_c4(n: int) -> float:
    # Description text: it uses the series for large n, because subtracting from 1 would waste digits.
    """1 - c4(n) without cancellation: directly from the asymptotic series above n = 1000 (where c4 is within 1e-3 of 1
    and subtracting it from 1 would throw away digits), otherwise 1 - c4(n)."""
    # If n is small, do the next line.
    if n <= _C4_LGAMMA_MAX_N:
        # Return 1 minus c4 directly.
        return 1.0 - _c4(n)
    # Work out z, the series variable.
    z = (n - 1) / 2.0
    # Return the series for 1 minus c4; this is the first part.
    return (1.0 / (8 * z) - 1.0 / (128 * z ** 2) - 5.0 / (1024 * z ** 3) + 21.0 / (32768 * z ** 4)
            # This is the rest of that series.
            + 399.0 / (262144 * z ** 5) - 869.0 / (4194304 * z ** 6))


# Define the function that returns the relative spread of s.
def _s_sigma_ratio(n: int) -> float:
    # Description text: the formula, with the product (1 - c4)(1 + c4) to avoid cancellation.
    """sqrt(1 - c4^2) / c4, the standard deviation of s relative to its mean, with 1 - c4^2 computed as
    (1 - c4)(1 + c4) because the direct subtraction cancels for large n."""
    # Get c4 for this n.
    c4 = _c4(n)
    # Return the square root of (1 - c4) times (1 + c4), divided by c4.
    return math.sqrt(_one_minus_c4(n) * (1.0 + c4)) / c4


# Define the function that returns B3 and B4 for any n of 2 or more.
def b3_b4_exact(n: int) -> tuple[float, float, float]:
    # Description text: it returns B3, B4 and the unclamped lower value.
    """(B3, B4, unclamped 1 - 3 sqrt(1 - c4^2)/c4) for ANY integer n >= 2:
    B3 = max(0, 1 - 3 sqrt(1 - c4^2) / c4), B4 = 1 + 3 sqrt(1 - c4^2) / c4."""
    # If n is not a proper whole number of at least 2, do the next line.
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        # Refuse with a message that shows the bad value.
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    # Work out three times the relative spread.
    r = 3.0 * _s_sigma_ratio(int(n))
    # Return B3 (never below zero), B4 and the unclamped lower value.
    return max(0.0, 1.0 - r), 1.0 + r, 1.0 - r


# Define the function that builds all the tables once.
def _build() -> Mapping[str, Mapping[int, float]]:
    # Start a dictionary with one empty table for each constant name.
    t: dict[str, dict[int, float]] = {k: {} for k in
                                      # These are the names of the constants.
                                      ("d2", "d3", "c4", "A2", "A3", "D3", "D4", "B3", "B4", "E2", "MIDRANGE_SD")}
    # Go through each subgroup size from the smallest to the largest.
    for n in range(N_MIN, N_MAX + 1):
        # Calculate d2.
        d2 = _d2(n)
        # Calculate the variance of the range.
        var_range = _expected_range_squared(n) - d2 * d2
        # If the variance is not above zero, do the next line.
        if not var_range > 0.0:                                 # round-off must never reach a square root
            # Refuse because d3 cannot be calculated.
            raise ConstantsSeedError(f"E[W^2] - d2^2 = {var_range:g} for n = {n}: d3 cannot be seeded")
        # Calculate d3 as the square root of that variance.
        d3 = math.sqrt(var_range)
        # Calculate c4.
        c4 = _c4(n)
        # Calculate the relative spread used for B3 and B4.
        s = _s_sigma_ratio(n)                                   # sqrt(1 - c4^2) / c4 with (1 - c4)(1 + c4)
        # Store d2, d3 and c4 for this size.
        t["d2"][n], t["d3"][n], t["c4"][n] = d2, d3, c4
        # Store A2.
        t["A2"][n] = 3.0 / (d2 * math.sqrt(n))
        # Store A3.
        t["A3"][n] = 3.0 / (c4 * math.sqrt(n))
        # Store D3 (never below zero).
        t["D3"][n] = max(0.0, 1.0 - 3.0 * d3 / d2)
        # Store D4.
        t["D4"][n] = 1.0 + 3.0 * d3 / d2
        # Store B3 (never below zero).
        t["B3"][n] = max(0.0, 1.0 - 3.0 * s)
        # Store B4.
        t["B4"][n] = 1.0 + 3.0 * s
        # Store E2.
        t["E2"][n] = 3.0 / d2
        # Store the standard deviation of the midrange.
        t["MIDRANGE_SD"][n] = _midrange_sd(n)
    # Return the tables as read-only dictionaries.
    return MappingProxyType({k: MappingProxyType(v) for k, v in t.items()})


# Build the tables once, when this file is first imported.
_TABLES = _build()  # computed once, at start-up (import)


# Define the function that looks up one constant for one size.
def _lookup(name: str, n) -> float:
    # If n is not a whole number (5.0 and "5" are refused), do the next line.
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):          # an integer key only: 5.0 and '5' are rejected
        # Refuse with a message that shows the bad value.
        raise BadArgument(f"n must be an integer between {N_MIN} and {N_MAX}, got {n!r}")
    # If n is outside the table range, do the next line.
    if not N_MIN <= int(n) <= N_MAX:
        # Refuse with a message that shows the bad value.
        raise BadArgument(f"n must be an integer between {N_MIN} and {N_MAX}, got {n!r}")
    # Read the value from the table.
    value = _TABLES[name][int(n)]
    # If the value is not a real number, or must be positive and is not, do the next line.
    if not math.isfinite(value) or (name in _MUST_BE_POSITIVE and value <= 0.0):
        # Raise an error because the table holds a bad value.
        raise ConstantsCorrupt(f"the constants table (version {CONSTANTS_VERSION}) holds an unusable {name}({int(n)}) = {value!r}")
    # Return the value.
    return value


# The names of the constants that must always be above zero.
_MUST_BE_POSITIVE = frozenset({"d2", "d3", "c4", "A2", "A3", "D4", "B4", "E2"})


# Define the function that checks that all values come from the same constants version.
def require_same_version(*versions) -> str:
    # Description text: different versions are refused with a 409 error.
    """The one CONSTANTS_VERSION shared by d2, c4 and every factor derived from them; different versions raise ConstantsVersionMismatch (409)."""
    # If the versions are not all the same, do the next line.
    if len({str(v) for v in versions}) != 1:
        # Raise a "version mismatch" error.
        raise ConstantsVersionMismatch(versions)
    # Return the shared version.
    return str(versions[0])


# Return d2 for size n.
def d2(n: int) -> float: return _lookup("d2", n)
# Return d3 for size n.
def d3(n: int) -> float: return _lookup("d3", n)
# Return c4 for size n.
def c4(n: int) -> float: return _lookup("c4", n)
# Return A2 for size n.
def A2(n: int) -> float: return _lookup("A2", n)
# Return A3 for size n.
def A3(n: int) -> float: return _lookup("A3", n)
# Return D3 for size n.
def D3(n: int) -> float: return _lookup("D3", n)
# Return D4 for size n.
def D4(n: int) -> float: return _lookup("D4", n)
# Return B3 for size n.
def B3(n: int) -> float: return _lookup("B3", n)
# Return B4 for size n.
def B4(n: int) -> float: return _lookup("B4", n)
# Return E2 for size n.
def E2(n: int) -> float: return _lookup("E2", n)
# Return the midrange standard deviation for size n.
def midrange_sd(n: int) -> float: return _lookup("MIDRANGE_SD", n)


# Define the function that returns c4 for any size n, not only 2 to 25.
def c4_exact(n: int) -> float:
    # Description text: it uses the same log-gamma formula as the table.
    """c4(n) from the same lgamma formula as the table, for ANY integer n >= 2 (the table only covers 2..25)."""
    # If n is not a proper whole number of at least 2, do the next line.
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        # Refuse with a message that shows the bad value.
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    # Return c4 for that n.
    return _c4(int(n))


# Published values (4 decimals), used to check the integrals before a constants version is released.
# The published d2 values (4 decimals), used to check the calculation.
PUBLISHED_D2 = {2: 1.1284, 3: 1.6926, 4: 2.0588, 5: 2.3259, 6: 2.5344, 7: 2.7044, 8: 2.8472, 9: 2.9700, 10: 3.0775}
# The published d3 values (4 decimals), used to check the calculation.
PUBLISHED_D3 = {2: 0.8525, 3: 0.8884, 4: 0.8798, 5: 0.8641, 6: 0.8480, 7: 0.8332, 8: 0.8198, 9: 0.8078, 10: 0.7971}


# Define the function that lists calculated values that differ from the published ones.
def published_table_mismatches() -> list[tuple[str, int, float, float]]:
    # Description text: an empty list means the release is fine.
    """(constant, n, computed rounded to 4 decimals, published) for every value that does not match; empty = release OK."""
    # Start an empty list of differences.
    out = []
    # Go through the d2 and d3 tables with their published values.
    for name, table in (("d2", PUBLISHED_D2), ("d3", PUBLISHED_D3)):
        # Go through each size and its published value.
        for n, published in table.items():
            # Round the calculated value to 4 decimals.
            computed = round(_TABLES[name][n], 4)
            # If it differs from the published value, do the next line.
            if computed != published:
                # Add the name, size, calculated value and published value to the list.
                out.append((name, n, computed, published))
    # Return the list of differences.
    return out


# Define the function that returns a fingerprint of the whole table.
def table_fingerprint() -> str:
    # Description text: any change in a value changes the fingerprint, so a new version is needed.
    """SHA-256 of the whole table rounded to 12 significant digits. Any change of a value changes it, and a release test pins it
    to CONSTANTS_VERSION: new values need a new version, and CTRL_LIMITS rows keep the version they were frozen with."""
    # Import the hashing tools here, where they are needed.
    import hashlib
    # Start a SHA-256 hash.
    h = hashlib.sha256()
    # Go through each constant name in order.
    for name in sorted(_TABLES):
        # Go through each size in order.
        for n in sorted(_TABLES[name]):
            # Add the name, size and value, written to 12 digits, to the hash.
            h.update((f"{name}|{n}|{_TABLES[name][n]:.12e}" + chr(10)).encode())
    # Return the hash as text.
    return h.hexdigest()


# AIAG A2-tilde for the median chart (X~-R), n = 2..10: looked up, never computed. Read-only and part of this CONSTANTS_VERSION.
# The published A2-tilde values for the median chart, sizes 2 to 10; they are looked up, never calculated.
A2_MEDIAN: Mapping[int, float] = MappingProxyType({2: 1.880, 3: 1.187, 4: 0.796, 5: 0.691, 6: 0.548, 7: 0.508, 8: 0.433, 9: 0.412, 10: 0.362})


# Define the function that returns A2-tilde for size n.
def A2_median(n) -> float:
    # Description text: a size that is not in the table is refused.
    """A2-tilde(n) from the table; an n that is not in it (1, above 10, a non-integer) raises BadArgument (400): no default is substituted."""
    # If n is not a whole number or is not in the table, do the next line.
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) not in A2_MEDIAN:
        # Refuse with a message that says which sizes exist.
        raise BadArgument(f"no median-chart factor for n = {n!r}: the table covers n = {min(A2_MEDIAN)}..{max(A2_MEDIAN)}")
    # Return the value from the table.
    return A2_MEDIAN[int(n)]


# Define the function that returns a fingerprint of the A2-tilde table.
def median_table_fingerprint() -> str:
    # Description text: it is pinned to the constants version in a release test.
    """SHA-256 of the A2-tilde table: pinned to CONSTANTS_VERSION in a release test, like table_fingerprint()."""
    # Import the hashing tools here, where they are needed.
    import hashlib
    # Join all sizes and values into one text and return its SHA-256 hash.
    return hashlib.sha256("|".join(f"{n}:{A2_MEDIAN[n]:.6f}" for n in sorted(A2_MEDIAN)).encode()).hexdigest()
