"""Quality gates for item [35] Limits for variable subgroup sizes."""
import numpy as np

from app.spc import constants
from app.spc.basic_stats import weighted_grand_mean
from app.spc.subgroups import limits_for_variable_subgroup_sizes as lim, a2_and_a3
from app.spc.charts_variables import standardized_z

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]
S = [1.8257, 1.5811, 1.8708, 1.5811]
N = [4, 5, 6, 5]
XBAR = [12.0, 13.0, 14.0, 13.0]


def test_35_1():
    r = lim(N, XBAR, S)
    assert r.d == 17 and abs(r.s_p - 1.7230) <= 1e-3 and abs(r.c4 - 0.9845) <= 1e-3 and abs(r.sigma - 1.7501) <= 1e-3
    half = [(u - l) / 2 for u, l in zip(r.ucl, r.lcl)]
    assert [round(h, 3) for h in half[:3]] == [round(h, 3) for h in (2.6252, 2.3480, 2.1434)] or all(
        abs(a - b) <= 1e-3 for a, b in zip(half[:3], (2.6252, 2.3480, 2.1434)))
    one = lim([1, 4, 6, 5], [12, 12, 14, 13], [None, 1.8257, 1.8708, 1.5811])
    assert abs((one.ucl[0] - one.lcl[0]) / 2 - 3 * one.sigma) <= 1e-12
    r1 = lim([1] + N, [12.0] + XBAR, [None] + S)
    assert abs((r1.ucl[0] - r1.lcl[0]) / 2 - 5.2503) <= 1e-3


def test_35_2():
    rng = np.random.default_rng(352)
    n = rng.integers(2, 9, 10).tolist()
    xb = rng.normal(10, 1, 10).tolist()
    s = rng.uniform(1, 2, 10).tolist()
    r = lim(n, xb, s)
    for ni, u, l in zip(n, r.ucl, r.lcl):
        assert abs((u - l) / 2 * np.sqrt(ni) - 3 * r.sigma) <= 1e-9


def test_35_3():
    r = lim(N, XBAR, S)
    groups = [np.full(n, m) for n, m in zip(N, XBAR)]
    assert abs(r.cl - weighted_grand_mean(groups).grand_mean) <= 1e-12
    assert all(abs((u + l) / 2 - r.cl) <= 1e-9 for u, l in zip(r.ucl, r.lcl))


def test_35_4():
    xb = [np.mean(g) for g in SG]
    s = [np.std(g, ddof=1) for g in SG]
    r = lim([5] * 4, xb, s)
    # all n = 5: c4 here is c4(17); the ordinary X-bar/S half-width is A3 * Sbar
    assert abs(3 * r.sigma / np.sqrt(5) - r.ucl[0] + r.cl) <= 1e-12
    assert abs(a2_and_a3(5)[1] * np.mean(s) - 2.2568) <= 1e-4


def test_35_5():
    r = lim(N, XBAR, S)
    za = standardized_z([13.0 + 1.0], [4], r.cl, r.sigma)[0]
    zb = standardized_z([13.0 + 1.0], [9], r.cl, r.sigma)[0]
    assert za != zb
    d = 1.0
    assert abs(standardized_z([r.cl + d], [4], r.cl, r.sigma)[0] - d / (r.sigma / 2)) <= 1e-12
