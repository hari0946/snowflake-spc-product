# Say that this file tests guardrail item 31, the B3 and B4 constants.
"""Guardrails item 31: B3 and B4. One test per guardrail: test_g31_<n>."""
# Import math for number checks.
import math

# Import numpy to work with arrays of numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest

# Import the version-mismatch error type.
from app.errors import ConstantsVersionMismatch
# Import the constants module under test.
from app.spc import constants
# Import the subgroups module under a short name.
from app.spc import subgroups as sg
# Import the series limit type and the function that builds spread series.
from app.spc.series import SeriesLimit, assemble_spread_series


# Start the test for guardrail 31.1, which covers bad sizes.
def test_g31_1():
    # Loop over eight bad sizes.
    for bad in (1, 0, -2, 2.5, "5", None, True, float("nan")):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Ask for B3 and B4 with that bad size.
            sg.b3_and_b4(bad)
    # Check that B4 for size 2 is greater than 1.
    assert sg.b3_and_b4(2)[1] > 1


# Start the test for guardrail 31.2, which covers a standard deviation of zero.
def test_g31_2():
    # Make three times, one hour apart.
    t = pd.date_range("2026-01-01", periods=3, freq="h")
    # Create a series limit for an S chart.
    lim = SeriesLimit(9, 14.0, 17.0, 11.0, 0.8, "sbar", False, None, None, None, False, False, None)
    # Loop over the strict and the inclusive comparison.
    for comparison in ("strict", "inclusive"):
        # Build the spread series for three subgroups.
        pts, rows, in_control = assemble_spread_series(np.arange(3), np.arange(1, 4), t, np.array([0.9, 0.0, 1.0]), np.array([5, 5, 5]), [lim],
                                                       # Use the middle subgroup with a standard deviation of zero.
                                                       comparison, "s")                      # the middle subgroup has S = 0
        # Check that the lower limit is clamped to zero.
        assert rows[0]["lcl_is_clamped"] is True and rows[0]["lcl"] == 0.0
        # Check that no point gets a lower-side signal, below a floor of zero.
        assert not any(s["side"] == "LOWER" for p in pts for s in p["signals"]), comparison   # no low-side signal below a floor of 0
    # Get B3, B4 and the clamped flag for size 5.
    b3, b4, clamped = sg.b3_and_b4(5)
    # Check that B3 is zero for size 5, and positive and not clamped for size 6.
    assert b3 == 0.0 and clamped is True and sg.b3_and_b4(6)[2] is False and sg.b3_and_b4(6)[0] > 0.03


# Start the test for guardrail 31.3, which covers huge sizes.
def test_g31_3():
    # Loop over four huge sizes.
    for n in (10 ** 4, 10 ** 6, 10 ** 8, 10 ** 12):
        # Get B3, B4 and the clamped flag.
        b3, b4, clamped = sg.b3_and_b4(n)
        # Check that both are finite, B3 is below 1, B4 is above 1 and nothing is clamped.
        assert math.isfinite(b3) and math.isfinite(b4) and 0.0 < b3 < 1.0 < b4 and clamped is False, n
        # Work out the exact c4 for that size.
        c4 = constants.c4_exact(n)
        # Check that one minus c4 squared stays positive despite round-off.
        assert 1.0 - c4 * c4 > 0.0 or (1.0 - c4) * (1.0 + c4) > 0.0              # round-off never makes 1 - c4^2 zero or negative
    # Get B3 and B4 for a million readings.
    b3, b4, _ = sg.b3_and_b4(10 ** 6)
    # Check that B4 is close to its approximation.
    assert b4 == pytest.approx(1 + 3 / math.sqrt(2 * 10 ** 6), rel=2e-3)          # sqrt(1 - c4^2)/c4 ~ 1 / sqrt(2n)


# Start the test for guardrail 31.4, which checks the values for every size.
def test_g31_4():
    # Start with the previous B4 at zero.
    prev = 0.0
    # Loop over every size from 2 to 100,000.
    for n in range(2, 100001):
        # Get B3, B4 and the clamped flag.
        b3, b4, clamped = sg.b3_and_b4(n)
        # Check that B3 is not negative, B4 is above 1 and both are finite.
        assert b3 >= 0.0 and b4 > 1.0 and math.isfinite(b3) and math.isfinite(b4)
        # Check that B4 does not go up as the size grows.
        assert b4 <= prev or prev == 0.0                                           # B4 falls towards 1 as n grows
        # Remember this B4 for the next loop.
        prev = b4


# Start the test for guardrail 31.5, which covers the constants version.
def test_g31_5():
    # Keep the current constants version in a short name.
    v = constants.CONSTANTS_VERSION
    # Check that asking with the current version gives the same answer as without.
    assert sg.b3_and_b4(8, version=v) == sg.b3_and_b4(8)
    # Expect a version-mismatch error in the next block.
    with pytest.raises(ConstantsVersionMismatch):
        # Ask with an unknown version.
        sg.b3_and_b4(8, version="v9")
    # Check that the constants module and the subgroups module give the same B3 and B4.
    assert constants.B3(8) == sg.b3_and_b4(8)[0] and constants.B4(8) == sg.b3_and_b4(8)[1]
    # Check that A3 follows its formula with c4.
    assert constants.A3(8) == sg.a2_and_a3(8)[1] == 3 / (constants.c4(8) * math.sqrt(8))
