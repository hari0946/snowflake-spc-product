"""Quality gates for item [75] Cumulative count of conforming (CCC) chart."""
import math

import mpmath
import numpy as np

from app.spc.charts_attribute import ccc_limits, cumulative_count_of_conforming_ccc_chart as ccc


def _signal(n, r):
    return "high" if n > r.ucl else "low" if n < r.lcl else None


def test_75_1():
    r = ccc(p0=0.001, alpha=0.0027)
    assert abs(r.ucl - 6604.35) <= 1e-2 and abs(r.lcl - 1.3502) <= 1e-2 and abs(r.median - 692.80) <= 1e-2
    assert _signal(7604, r) == "high" and _signal(0, r) == "low" and _signal(1, r) == "low" and _signal(2, r) is None


def test_75_2():
    mpmath.mp.dps = 50
    p, a = mpmath.mpf("1e-6"), mpmath.mpf("0.0027")
    u, m, l = ccc_limits(1e-6, 0.0027)
    assert abs(u - float(mpmath.log(a / 2) / mpmath.log(1 - p))) / u < 1e-9
    assert abs(l - float(mpmath.log(1 - a / 2) / mpmath.log(1 - p))) / l < 1e-6


def test_75_3():
    p, a = 0.001, 0.0027
    u, m, l = ccc_limits(p, a)
    assert abs((1 - p) ** u - a / 2) <= 1e-12 and abs((1 - p) ** m - 0.5) <= 1e-12 and abs((1 - p) ** l - (1 - a / 2)) <= 1e-12


def test_75_4():
    u1, _, l1 = ccc_limits(0.001, 0.0027)
    u2, _, l2 = ccc_limits(0.001, 0.01)
    assert u2 < u1 and l2 > l1


def test_75_5():
    r = ccc(p0=0.01)
    assert r.lcl < 1 and r.low_signal_possible is False
    assert ccc(p0=0.001).low_signal_possible is True
