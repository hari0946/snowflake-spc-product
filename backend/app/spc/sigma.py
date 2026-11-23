"""Process sigma estimators. Pure, synchronous, float64, no I/O.

  rbar     mean(subgroup ranges) / d2(n)                       equal-size subgroups, n = 2..25
  sbar     mean(subgroup sample std, ddof=1) / c4(n)           equal-size subgroups, any n >= 2
  mr       mean(|x_i - x_(i-1)|) / d2(2)                       1-D, in the given order
  overall  sample standard deviation, ddof=1 (no c4: long-term) 1-D
  pooled   s_p / c4(nu + 1), s_p = sqrt( sum((n_i - 1) s_i^2) / sum(n_i - 1) ),
           nu = sum(n_i - 1)                                   subgroups (sizes may differ)

The first four are within (short-term) estimates, 'overall' is long-term. subgroups.sigma_estimates() is the helper
that charts, rules and capability call: it wraps this function and adds degrees of freedom and reason codes.

`data`: 1-D array for 'mr' and 'overall'; subgroups for 'rbar', 'sbar' and 'pooled', given as a
2-D array (k x n) or a sequence of 1-D arrays. A sigma of exactly 0.0 is returned as 0.0 (the
caller decides how to report it). Too little data raises InsufficientData(n_found, n_required),
where the minimum is what the estimator needs to be defined at all.
"""
from typing import Sequence

import numpy as np

from app.errors import InsufficientData
from app.spc import constants

METHODS = ("rbar", "sbar", "mr", "overall", "pooled")


def _as_1d(data) -> np.ndarray:
    x = np.asarray(data, dtype="float64")
    if x.ndim != 1:
        raise ValueError("data must be 1-D for this method")
    if not np.all(np.isfinite(x)):
        raise ValueError("data must be finite (drop NULL/NaN values first)")
    return x


def _as_subgroups(data) -> list[np.ndarray]:
    if isinstance(data, np.ndarray) and data.ndim == 2:
        groups = [np.asarray(row, dtype="float64") for row in data]
    elif isinstance(data, np.ndarray):
        raise ValueError("data must be a 2-D array or a sequence of 1-D arrays for this method")
    else:
        groups = [np.asarray(g, dtype="float64") for g in data]
    for g in groups:
        if g.ndim != 1:
            raise ValueError("each subgroup must be 1-D")
        if not np.all(np.isfinite(g)):
            raise ValueError("data must be finite (drop NULL/NaN values first)")
    return groups


def _equal_size(groups: list[np.ndarray]) -> int:
    n = len(groups[0])
    if any(len(g) != n for g in groups):
        raise ValueError("rbar and sbar need subgroups of equal size")
    return n


def estimate_sigma(data, method: str) -> float:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")

    if method in ("mr", "overall"):
        x = _as_1d(data)
        if len(x) < 2:
            raise InsufficientData(len(x), 2)
        if method == "overall":
            return float(np.std(x, ddof=1))
        return float(np.mean(np.abs(np.diff(x))) / constants.d2(2))

    groups = _as_subgroups(data)
    if method == "pooled":
        dof = sum(len(g) - 1 for g in groups if len(g) >= 2)
        if dof < 1:
            raise InsufficientData(sum(len(g) for g in groups), 2)
        ss = sum((len(g) - 1) * np.var(g, ddof=1) for g in groups if len(g) >= 2)
        return float(np.sqrt(ss / dof) / constants.c4_exact(dof + 1))

    if len(groups) < 1:
        raise InsufficientData(0, 1)
    n = _equal_size(groups)
    if n < 2:
        raise InsufficientData(n, 2)
    if method == "rbar":
        rbar = np.mean([g.max() - g.min() for g in groups])
        return float(rbar / constants.d2(n))
    sbar = np.mean([np.std(g, ddof=1) for g in groups])
    return float(sbar / constants.c4_exact(n))
