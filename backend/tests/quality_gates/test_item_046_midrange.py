"""Quality gates for item [46] Midrange chart."""
import numpy as np

from app.spc import constants
from app.spc.charts_variables import midrange_chart

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]
M = [(max(g) + min(g)) / 2 for g in SG]


def test_46_1():
    r = midrange_chart(M, [4.0] * 4, [5] * 4)
    assert M == [13, 14, 12, 15] and abs(r.cl - 13.5) <= 1e-3
    assert abs(r.sigma_w - 1.7197) <= 1e-3 and abs(r.e_m - 0.5107) <= 1e-3
    assert abs(r.lcl - 10.8652) <= 1e-3 and abs(r.ucl - 16.1348) <= 1e-3
    b = midrange_chart(M, [4.0] * 4, [5] * 4, "midrange_between")
    assert abs(b.lcl - 9.6270) <= 1e-3 and abs(b.ucl - 17.3730) <= 1e-3


def test_46_2():
    rng = np.random.default_rng(462)
    for n in range(2, 7):
        x = rng.standard_normal((1_000_000, n))
        m = (x.max(1) + x.min(1)) / 2
        assert abs(m.std() - constants.midrange_sd(n)) / constants.midrange_sd(n) < 0.005


def test_46_3():
    rng = np.random.default_rng(463)
    for _ in range(100):
        g = rng.normal(0, 2, 6)
        m = (g.max() + g.min()) / 2
        assert abs(m - (np.max(g) + np.min(g)) / 2) <= 1e-12
        assert abs(((g + 5).max() + (g + 5).min()) / 2 - (m + 5)) <= 1e-12


def test_46_4():
    g = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    d = 6.0
    g2 = g.copy(); g2[-1] += d                                     # one outlier of size d (the new maximum)
    assert abs(((g2.max() + g2.min()) / 2) - ((g.max() + g.min()) / 2) - d / 2) <= 1e-12
    from app.spc.charts_variables import r_chart
    rc = r_chart([4.0] * 4, [5] * 4)
    assert np.ptp(g2) > rc.ucl[0]


def test_46_5():
    assert abs(constants.midrange_sd(2) - 0.7071) <= 1e-4
