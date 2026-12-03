"""Quality gates for item [37] X-bar chart with S."""
import numpy as np

from app.spc import constants
from app.spc.charts_variables import x_bar_chart_with_r, x_bar_chart_with_s
from app.spc.subgroups import fixed_limits_phase_ii

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]
XB = [float(np.mean(g)) for g in SG]
S = [float(np.std(g, ddof=1)) for g in SG]
N = [5] * 4


def test_37_1():
    r = x_bar_chart_with_s(XB, S, N)
    assert abs(r.sbar - 1.5811) <= 1e-4 and abs(r.a3 - 1.4273) <= 1e-4
    assert abs(r.ucl - 15.7568) <= 1e-4 and abs(r.lcl - 11.2432) <= 1e-4 and abs(r.sigma - 0.7523) <= 1e-4


def test_37_2():
    rm = x_bar_chart_with_r(XB, [4.0] * 4, N)
    sm = x_bar_chart_with_s(XB, S, N)
    assert abs(rm.ucl - 15.8073) <= 1e-4 and abs(rm.lcl - 11.1927) <= 1e-4
    assert abs(rm.ucl - sm.ucl) < 0.1 and abs(rm.lcl - sm.lcl) < 0.1


def test_37_3():
    r = x_bar_chart_with_s(XB, S, N)
    assert fixed_limits_phase_ii([r.ucl], r.ucl, r.lcl) == [None]
    assert abs(r.ucl - 15.7568) <= 1e-4


def test_37_4():
    r = x_bar_chart_with_s(XB, S, N)
    assert abs((r.ucl - r.cl) - 3 * (r.sbar / constants.c4(5)) / np.sqrt(5)) <= 1e-12


def test_37_5():
    base = x_bar_chart_with_s(XB, S, N)
    sh = x_bar_chart_with_s([v + 50 for v in XB], S, N)
    sc = x_bar_chart_with_s([v * 3 for v in XB], [v * 3 for v in S], N)
    assert abs(sh.ucl - (base.ucl + 50)) <= 1e-9 and abs((sh.ucl - sh.lcl) - (base.ucl - base.lcl)) <= 1e-9
    assert abs((sc.ucl - sc.lcl) - 3 * (base.ucl - base.lcl)) <= 1e-9
