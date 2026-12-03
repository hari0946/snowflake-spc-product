"""Quality gates for item [36] X-bar chart with R."""
import numpy as np

from app.spc import constants
from app.spc.charts_variables import x_bar_chart_with_r
from app.spc.subgroups import fixed_limits_phase_ii

XB, RG, N = [13.0, 14.0, 12.0, 15.0], [4.0] * 4, [5] * 4


def test_36_1():
    r = x_bar_chart_with_r(XB, RG, N)
    assert abs(r.cl - 13.5) <= 1e-4 and abs(r.rbar - 4.0) <= 1e-4 and abs(r.a2 - 0.5768) <= 1e-4
    assert abs(r.ucl - 15.8073) <= 1e-4 and abs(r.lcl - 11.1927) <= 1e-4 and abs(r.sigma_xbar - 0.7691) <= 1e-4
    assert all(a is None for a in fixed_limits_phase_ii(XB, r.ucl, r.lcl))


def test_36_2():
    r = x_bar_chart_with_r(XB, RG, N)
    new = np.mean([17, 18, 16, 17, 18])
    assert abs(new - 17.2) <= 1e-12 and fixed_limits_phase_ii([new], r.ucl, r.lcl) == ["high"]


def test_36_3():
    base = x_bar_chart_with_r(XB, RG, N)
    sh = x_bar_chart_with_r([v + 50 for v in XB], RG, N)
    sc = x_bar_chart_with_r([v * 3 for v in XB], [v * 3 for v in RG], N)
    for a, b in ((sh.cl, base.cl + 50), (sh.ucl, base.ucl + 50), (sh.lcl, base.lcl + 50), (sh.rbar, base.rbar)):
        assert abs(a - b) <= 1e-9
    assert abs((sh.ucl - sh.lcl) - (base.ucl - base.lcl)) <= 1e-9
    assert abs((sc.ucl - sc.lcl) - 3 * (base.ucl - base.lcl)) <= 1e-9


def test_36_4():
    r = x_bar_chart_with_r(XB, RG, N)
    sigma = r.rbar / constants.d2(5)
    assert abs((r.ucl - r.cl) - 3 * sigma / np.sqrt(5)) <= 1e-12


def test_36_5():
    rng = np.random.default_rng(365)
    base = rng.standard_normal((2000, 5))
    r = x_bar_chart_with_r(base.mean(1), np.ptp(base, axis=1), [5] * 2000)
    new = rng.standard_normal((100_000, 5)).mean(1)
    rate = np.mean([s is not None for s in fixed_limits_phase_ii(new, r.ucl, r.lcl)])
    assert 0.0015 <= rate <= 0.0040
