# A note at the top: this file holds the ways to estimate the process sigma (the usual spread), and explains each method.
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
# Import Sequence, a type name for ordered lists.
from typing import Sequence

# Import numpy, the number tool, under the short name np.
import numpy as np

# Import the error used when there is too little data.
from app.errors import InsufficientData
# Import the table of SPC constants such as d2 and c4.
from app.spc import constants

# The list of methods this file knows.
METHODS = ("rbar", "sbar", "mr", "overall", "pooled")


# Define a helper that turns data into a flat list of decimal numbers.
def _as_1d(data) -> np.ndarray:
    # Convert the data to a numpy array of decimal numbers.
    x = np.asarray(data, dtype="float64")
    # If the array is not one-dimensional, do the next line.
    if x.ndim != 1:
        # Raise an error saying the data must be one-dimensional.
        raise ValueError("data must be 1-D for this method")
    # If any value is not a real number, do the next line.
    if not np.all(np.isfinite(x)):
        # Raise an error asking to drop empty values first.
        raise ValueError("data must be finite (drop NULL/NaN values first)")
    # Return the array.
    return x


# Define a helper that turns data into a list of subgroups.
def _as_subgroups(data) -> list[np.ndarray]:
    # If the data is a two-dimensional array, do the next line.
    if isinstance(data, np.ndarray) and data.ndim == 2:
        # Make one subgroup from each row.
        groups = [np.asarray(row, dtype="float64") for row in data]
    # If it is some other array, do the next line.
    elif isinstance(data, np.ndarray):
        # Raise an error saying the shape is wrong.
        raise ValueError("data must be a 2-D array or a sequence of 1-D arrays for this method")
    # Otherwise the data is a list of groups.
    else:
        # Turn each group into an array of decimal numbers.
        groups = [np.asarray(g, dtype="float64") for g in data]
    # Check each group.
    for g in groups:
        # If a group is not one-dimensional, do the next line.
        if g.ndim != 1:
            # Raise an error about the group.
            raise ValueError("each subgroup must be 1-D")
        # If a group has a value that is not a real number, do the next line.
        if not np.all(np.isfinite(g)):
            # Raise an error asking to drop empty values first.
            raise ValueError("data must be finite (drop NULL/NaN values first)")
    # Return the groups.
    return groups


# Define a helper that checks all subgroups have the same size.
def _equal_size(groups: list[np.ndarray]) -> int:
    # Take the size of the first subgroup.
    n = len(groups[0])
    # If any subgroup has a different size, do the next line.
    if any(len(g) != n for g in groups):
        # Raise an error saying equal sizes are needed.
        raise ValueError("rbar and sbar need subgroups of equal size")
    # Return the size.
    return n


# Define the function that estimates sigma by the chosen method.
def estimate_sigma(data, method: str) -> float:
    # If the method is not known, do the next line.
    if method not in METHODS:
        # Raise an error listing the allowed methods.
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")

    # If the method uses a single list of readings (moving range or overall), do the next lines.
    if method in ("mr", "overall"):
        # Turn the data into a flat list.
        x = _as_1d(data)
        # If there are fewer than 2 readings, do the next line.
        if len(x) < 2:
            # Raise an error saying at least 2 readings are needed.
            raise InsufficientData(len(x), 2)
        # If the method is "overall", do the next line.
        if method == "overall":
            # Return the sample standard deviation.
            return float(np.std(x, ddof=1))
        # Otherwise return the average moving range divided by d2.
        return float(np.mean(np.abs(np.diff(x))) / constants.d2(2))

    # For the other methods, turn the data into subgroups.
    groups = _as_subgroups(data)
    # If the method is "pooled", do the next lines.
    if method == "pooled":
        # Count the degrees of freedom of the subgroups with at least 2 readings.
        dof = sum(len(g) - 1 for g in groups if len(g) >= 2)
        # If there are none, do the next line.
        if dof < 1:
            # Raise an error saying there is too little data.
            raise InsufficientData(sum(len(g) for g in groups), 2)
        # Add up the squared spread of each subgroup.
        ss = sum((len(g) - 1) * np.var(g, ddof=1) for g in groups if len(g) >= 2)
        # Return the pooled sigma divided by the c4 constant.
        return float(np.sqrt(ss / dof) / constants.c4_exact(dof + 1))

    # If there are no subgroups, do the next line.
    if len(groups) < 1:
        # Raise an error saying there is too little data.
        raise InsufficientData(0, 1)
    # Check the subgroups are equal in size and take that size.
    n = _equal_size(groups)
    # If the size is less than 2, do the next line.
    if n < 2:
        # Raise an error saying there is too little data.
        raise InsufficientData(n, 2)
    # If the method is "rbar", do the next lines.
    if method == "rbar":
        # Take the average range of the subgroups.
        rbar = np.mean([g.max() - g.min() for g in groups])
        # Return it divided by the d2 constant.
        return float(rbar / constants.d2(n))
    # Otherwise take the average standard deviation of the subgroups.
    sbar = np.mean([np.std(g, ddof=1) for g in groups])
    # Return it divided by the c4 constant.
    return float(sbar / constants.c4_exact(n))
