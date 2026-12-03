"""Quality gates for item [67] NP chart."""
import math

import numpy as np

from app.spc.charts_attribute import np_chart, p_chart
from app.spc.subgroups import fixed_limits_phase_ii


def _chart(pbar, n=100):
    return np_chart([int(round(pbar * n))] * 3, [n] * 3, pbar=pbar)


def test_67_1():
    r = _chart(0.05)
    assert abs(r.cl - 5.0) <= 1e-4 and abs(r.ucl - 11.5383) <= 1e-4 and r.lcl == 0.0 and r.lcl_is_clamped
    assert abs(3 * math.sqrt(100 * 0.05 * 0.95) - 6.5383) <= 1e-4
    assert fixed_limits_phase_ii([12, 11], r.ucl, r.lcl) == ["high", None]
    h = _chart(0.5)
    assert abs(h.lcl - 35) <= 1e-4 and abs(h.ucl - 65) <= 1e-4


def test_67_2():
    r = np_chart([9, 10, 10], [10, 10, 10], pbar=0.99)
    assert r.ucl <= 10.0


def test_67_3():
    r = _chart(0.05)
    assert math.floor(r.ucl) + 1 == 12                      # the effective UCL is the next integer above 11.5383
    assert fixed_limits_phase_ii([11], r.ucl, r.lcl) == [None] and fixed_limits_phase_ii([12], r.ucl, r.lcl) == ["high"]


def test_67_4():
    d = [4, 6, 3, 5, 7]
    p = p_chart(d, [100] * 5)
    n = np_chart(d, [100] * 5)
    assert np.allclose([x / 100 for x in d], p.p) and abs(n.ucl - 100 * p.ucl[0]) <= 1e-9 and abs(n.cl - 100 * p.pbar) <= 1e-9


def test_67_5():
    rng = np.random.default_rng(675)
    r = _chart(0.05)
    counts = rng.binomial(100, 0.05, 400_000)
    rate = np.mean(counts > r.ucl)
    assert 0.002 <= rate <= 0.007
