"""Guardrails item 31: B3 and B4. One test per guardrail: test_g31_<n>."""
import math

import numpy as np
import pandas as pd
import pytest

from app.errors import ConstantsVersionMismatch
from app.spc import constants
from app.spc import subgroups as sg
from app.spc.series import SeriesLimit, assemble_spread_series


def test_g31_1():
    for bad in (1, 0, -2, 2.5, "5", None, True, float("nan")):
        with pytest.raises(ValueError):
            sg.b3_and_b4(bad)
    assert sg.b3_and_b4(2)[1] > 1


def test_g31_2():
    t = pd.date_range("2026-01-01", periods=3, freq="h")
    lim = SeriesLimit(9, 14.0, 17.0, 11.0, 0.8, "sbar", False, None, None, None, False, False, None)
    for comparison in ("strict", "inclusive"):
        pts, rows, in_control = assemble_spread_series(np.arange(3), np.arange(1, 4), t, np.array([0.9, 0.0, 1.0]), np.array([5, 5, 5]), [lim],
                                                       comparison, "s")                      # the middle subgroup has S = 0
        assert rows[0]["lcl_is_clamped"] is True and rows[0]["lcl"] == 0.0
        assert not any(s["side"] == "LOWER" for p in pts for s in p["signals"]), comparison   # no low-side signal below a floor of 0
    b3, b4, clamped = sg.b3_and_b4(5)
    assert b3 == 0.0 and clamped is True and sg.b3_and_b4(6)[2] is False and sg.b3_and_b4(6)[0] > 0.03


def test_g31_3():
    for n in (10 ** 4, 10 ** 6, 10 ** 8, 10 ** 12):
        b3, b4, clamped = sg.b3_and_b4(n)
        assert math.isfinite(b3) and math.isfinite(b4) and 0.0 < b3 < 1.0 < b4 and clamped is False, n
        c4 = constants.c4_exact(n)
        assert 1.0 - c4 * c4 > 0.0 or (1.0 - c4) * (1.0 + c4) > 0.0              # round-off never makes 1 - c4^2 zero or negative
    b3, b4, _ = sg.b3_and_b4(10 ** 6)
    assert b4 == pytest.approx(1 + 3 / math.sqrt(2 * 10 ** 6), rel=2e-3)          # sqrt(1 - c4^2)/c4 ~ 1 / sqrt(2n)


def test_g31_4():
    prev = 0.0
    for n in range(2, 100001):
        b3, b4, clamped = sg.b3_and_b4(n)
        assert b3 >= 0.0 and b4 > 1.0 and math.isfinite(b3) and math.isfinite(b4)
        assert b4 <= prev or prev == 0.0                                           # B4 falls towards 1 as n grows
        prev = b4


def test_g31_5():
    v = constants.CONSTANTS_VERSION
    assert sg.b3_and_b4(8, version=v) == sg.b3_and_b4(8)
    with pytest.raises(ConstantsVersionMismatch):
        sg.b3_and_b4(8, version="v9")
    assert constants.B3(8) == sg.b3_and_b4(8)[0] and constants.B4(8) == sg.b3_and_b4(8)[1]
    assert constants.A3(8) == sg.a2_and_a3(8)[1] == 3 / (constants.c4(8) * math.sqrt(8))
