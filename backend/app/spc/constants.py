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
import math
from types import MappingProxyType
from typing import Mapping

import numpy as np
from scipy import integrate
from scipy.special import ndtr

# Version tag of the SPC constants set. Reported as meta.constants_version and by GET /api/v1/constants/{n}.
CONSTANTS_VERSION: str | None = "v1"

N_MIN = 2
N_MAX = 25
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_TAIL = 10.0  # phi(10) ~ 1e-23: truncating the real line here changes nothing in float64


def _phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT_2PI


def _d2(n: int) -> float:
    def f(x: float) -> float:
        p = float(ndtr(x))
        return 1.0 - p**n - (1.0 - p) ** n

    value, _ = integrate.quad(f, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13, limit=400)
    return float(value)


def _expected_range_squared(n: int) -> float:
    """E[W^2] = 2 * double integral over x < y of [1 - Phi(y)^n - (1 - Phi(x))^n + (Phi(y) - Phi(x))^n] dx dy.
    The integrand vanishes in the tails, so the real plane is truncated at +/- _TAIL (error far below 1e-10)."""
    def f(y: float, x: float) -> float:        # dblquad integrates f(y, x) with y as the inner variable
        return 1.0 - float(ndtr(y)) ** n - (1.0 - float(ndtr(x))) ** n + (float(ndtr(y)) - float(ndtr(x))) ** n

    value, _ = integrate.dblquad(
        f, -_TAIL, _TAIL, lambda x: x, lambda x: _TAIL, epsabs=1e-13, epsrel=1e-13
    )
    return float(2.0 * value)


def _midrange_sd(n: int) -> float:
    """sd of the midrange of n standard normal values (E[M] = 0 by symmetry). n = 2 gives 1 / sqrt(2) = 0.7071."""
    def f(y: float, x: float) -> float:
        return (0.25 * (x + y) ** 2 * n * (n - 1) * _phi(x) * _phi(y) * (float(ndtr(y)) - float(ndtr(x))) ** (n - 2))

    value, _ = integrate.dblquad(f, -_TAIL, _TAIL, lambda x: x, lambda x: _TAIL, epsabs=1e-13, epsrel=1e-13)
    return math.sqrt(value)


_C4_LGAMMA_MAX_N = 1000   # the log-gamma difference is accurate to ~2e-13 up to here, then it degrades (error ~ n log n x 1e-16)


def _c4(n: int) -> float:
    """c4(n) = sqrt(2/(n-1)) * Gamma(n/2) / Gamma((n-1)/2).
    n <= 1000: exp(lgamma(n/2) - lgamma((n-1)/2)) via math.lgamma (the direct gamma overflows above n ~ 340).
    n > 1000: the log-gamma difference subtracts two huge numbers and loses precision (7e-9 at n = 1e7, and it can
    exceed 1 near n = 1e9), so the asymptotic expansion of Gamma(z + 1/2) / Gamma(z) with z = (n - 1)/2 is used:
        c4 = 1 - 1/(8z) + 1/(128 z^2) + 5/(1024 z^3) - 21/(32768 z^4) - 399/(262144 z^5) + 869/(4194304 z^6)
    (error far below 1e-17 for z >= 500), which keeps the result strictly inside (0.79, 1)."""
    if n <= _C4_LGAMMA_MAX_N:
        return math.sqrt(2.0 / (n - 1)) * math.exp(math.lgamma(n / 2.0) - math.lgamma((n - 1) / 2.0))
    z = (n - 1) / 2.0
    return (1.0 - 1.0 / (8 * z) + 1.0 / (128 * z ** 2) + 5.0 / (1024 * z ** 3) - 21.0 / (32768 * z ** 4)
            - 399.0 / (262144 * z ** 5) + 869.0 / (4194304 * z ** 6))


def _one_minus_c4(n: int) -> float:
    """1 - c4(n) without cancellation: directly from the asymptotic series above n = 1000 (where c4 is within 1e-3 of 1
    and subtracting it from 1 would throw away digits), otherwise 1 - c4(n)."""
    if n <= _C4_LGAMMA_MAX_N:
        return 1.0 - _c4(n)
    z = (n - 1) / 2.0
    return (1.0 / (8 * z) - 1.0 / (128 * z ** 2) - 5.0 / (1024 * z ** 3) + 21.0 / (32768 * z ** 4)
            + 399.0 / (262144 * z ** 5) - 869.0 / (4194304 * z ** 6))


def _s_sigma_ratio(n: int) -> float:
    """sqrt(1 - c4^2) / c4, the standard deviation of s relative to its mean, with 1 - c4^2 computed as
    (1 - c4)(1 + c4) because the direct subtraction cancels for large n."""
    c4 = _c4(n)
    return math.sqrt(_one_minus_c4(n) * (1.0 + c4)) / c4


def b3_b4_exact(n: int) -> tuple[float, float, float]:
    """(B3, B4, unclamped 1 - 3 sqrt(1 - c4^2)/c4) for ANY integer n >= 2:
    B3 = max(0, 1 - 3 sqrt(1 - c4^2) / c4), B4 = 1 + 3 sqrt(1 - c4^2) / c4."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    r = 3.0 * _s_sigma_ratio(int(n))
    return max(0.0, 1.0 - r), 1.0 + r, 1.0 - r


def _build() -> Mapping[str, Mapping[int, float]]:
    t: dict[str, dict[int, float]] = {k: {} for k in
                                      ("d2", "d3", "c4", "A2", "A3", "D3", "D4", "B3", "B4", "E2", "MIDRANGE_SD")}
    for n in range(N_MIN, N_MAX + 1):
        d2 = _d2(n)
        d3 = math.sqrt(_expected_range_squared(n) - d2 * d2)
        c4 = _c4(n)
        s = _s_sigma_ratio(n)                                   # sqrt(1 - c4^2) / c4 with (1 - c4)(1 + c4)
        t["d2"][n], t["d3"][n], t["c4"][n] = d2, d3, c4
        t["A2"][n] = 3.0 / (d2 * math.sqrt(n))
        t["A3"][n] = 3.0 / (c4 * math.sqrt(n))
        t["D3"][n] = max(0.0, 1.0 - 3.0 * d3 / d2)
        t["D4"][n] = 1.0 + 3.0 * d3 / d2
        t["B3"][n] = max(0.0, 1.0 - 3.0 * s)
        t["B4"][n] = 1.0 + 3.0 * s
        t["E2"][n] = 3.0 / d2
        t["MIDRANGE_SD"][n] = _midrange_sd(n)
    return MappingProxyType({k: MappingProxyType(v) for k, v in t.items()})


_TABLES = _build()  # computed once, at start-up (import)


def _lookup(name: str, n) -> float:
    if isinstance(n, bool) or not isinstance(n, (int, float, np.integer, np.floating)):
        raise ValueError(f"n must be an integer between {N_MIN} and {N_MAX}, got {n!r}")
    if not float(n).is_integer() or not N_MIN <= int(n) <= N_MAX:
        raise ValueError(f"n must be an integer between {N_MIN} and {N_MAX}, got {n!r}")
    return _TABLES[name][int(n)]


def d2(n: int) -> float: return _lookup("d2", n)
def d3(n: int) -> float: return _lookup("d3", n)
def c4(n: int) -> float: return _lookup("c4", n)
def A2(n: int) -> float: return _lookup("A2", n)
def A3(n: int) -> float: return _lookup("A3", n)
def D3(n: int) -> float: return _lookup("D3", n)
def D4(n: int) -> float: return _lookup("D4", n)
def B3(n: int) -> float: return _lookup("B3", n)
def B4(n: int) -> float: return _lookup("B4", n)
def E2(n: int) -> float: return _lookup("E2", n)
def midrange_sd(n: int) -> float: return _lookup("MIDRANGE_SD", n)


def c4_exact(n: int) -> float:
    """c4(n) from the same lgamma formula as the table, for ANY integer n >= 2 (the table only covers 2..25)."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError(f"n must be an integer >= 2, got {n!r}")
    return _c4(int(n))


# Published values (4 decimals), used to check the integrals before a constants version is released.
PUBLISHED_D2 = {2: 1.1284, 3: 1.6926, 4: 2.0588, 5: 2.3259, 6: 2.5344, 7: 2.7044, 8: 2.8472, 9: 2.9700, 10: 3.0775}
PUBLISHED_D3 = {2: 0.8525, 3: 0.8884, 4: 0.8798, 5: 0.8641, 6: 0.8480, 7: 0.8332, 8: 0.8198, 9: 0.8078, 10: 0.7971}


def published_table_mismatches() -> list[tuple[str, int, float, float]]:
    """(constant, n, computed rounded to 4 decimals, published) for every value that does not match; empty = release OK."""
    out = []
    for name, table in (("d2", PUBLISHED_D2), ("d3", PUBLISHED_D3)):
        for n, published in table.items():
            computed = round(_TABLES[name][n], 4)
            if computed != published:
                out.append((name, n, computed, published))
    return out
