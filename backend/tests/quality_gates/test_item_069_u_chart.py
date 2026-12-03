"""Quality gates for item [69] U chart."""
import numpy as np

from app.spc.charts_attribute import c_chart, u_chart

C, N = [6, 9, 4, 10, 5], [2, 3, 2, 3, 2]


def test_69_1():
    r = u_chart(C, N)
    assert abs(r.ubar - 2.8333) <= 1e-4 and abs(r.ucl[0] - 6.4040) <= 1e-4 and r.lcl[0] == 0.0 and abs(r.ucl[1] - 5.7488) <= 1e-4
    assert abs(u_chart([12], [4], ubar=34 / 12).lcl[0] - 0.3085) <= 1e-4


def test_69_2():
    r = u_chart(C, N)
    assert abs(r.ubar - 34 / 12) <= 1e-12 and abs(r.ubar - np.mean([c / n for c, n in zip(C, N)])) > 1e-3


def test_69_3():
    r = u_chart([5], [2.5], ubar=2.0)
    assert abs(r.ucl[0] - (2.0 + 3 * np.sqrt(2.0 / 2.5))) <= 1e-12 and r.u == [2.0]


def test_69_4():
    r = u_chart(C, N)
    for z, c, n in zip(r.z, C, N):
        assert abs(z - ((c / n - r.ubar) / np.sqrt(r.ubar / n))) <= 1e-12


def test_69_5():
    c = [3, 5, 4, 6, 2]
    u = u_chart(c, [1] * 5)
    cc = c_chart(c)
    assert abs(u.ucl[0] - cc.ucl) <= 1e-12 and abs(u.lcl[0] - cc.lcl) <= 1e-12
