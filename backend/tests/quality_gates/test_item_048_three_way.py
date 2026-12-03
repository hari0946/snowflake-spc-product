"""Quality gates for item [48] Three-way chart (between and within)."""
import numpy as np

from app.spc.charts_variables import three_way_chart_between_and_within as tw

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]
XB = [float(np.mean(g)) for g in SG]
R = [4.0] * 4
S = [float(np.std(g, ddof=1)) for g in SG]
N = [5] * 4


def test_48_1():
    r = tw(XB, R, S, N)
    assert abs(r.sigma_within - 1.7197) <= 1e-3 and abs(r.mrbar_of_means - 2) <= 1e-3 and abs(r.sigma_xbar - 1.7725) <= 1e-3
    assert abs(r.sigma_between - 1.5969) <= 1e-3 and abs(r.sigma_bw - 2.3468) <= 1e-3 and abs(r.pct_between - 46.3) <= 0.1
    assert abs(r.ucl - (13.5 + 5.3174)) <= 1e-3 and abs(r.lcl - (13.5 - 5.3174)) <= 1e-3
    assert abs(r.sigma_xbar - 1.7730) > 1e-4 and abs(r.sigma_between - 1.5976) > 1e-4       # rounded 1.128 must not appear


def test_48_2():
    r = tw(XB, R, S, N)
    assert abs(r.sigma_bw ** 2 - (r.sigma_between ** 2 + r.sigma_within ** 2)) <= 1e-12


def test_48_3():
    rng = np.random.default_rng(483)
    g = rng.normal(0, 1, (30, 5))                                   # no between component at all
    r = tw(g.mean(1) * 0.2 + 10, np.ptp(g, axis=1), g.std(1, ddof=1), [5] * 30)   # means far less spread than sigma_w / sqrt(n)
    assert r.sigma_between == 0.0 and r.between_clamped is True


def test_48_4():
    rng = np.random.default_rng(484)
    mu = rng.normal(0, 1, 200)
    g = mu[:, None] + rng.normal(0, 1, (200, 5))
    r = tw(g.mean(1), np.ptp(g, axis=1), g.std(1, ddof=1), [5] * 200)
    assert abs(r.sigma_between - 1.0) <= 0.2


def test_48_5():
    r = tw(XB, R, S, N)
    assert abs(r.ucl - r.cl - 3 * r.sigma_xbar) <= 1e-12 and abs(r.cl - r.lcl - 3 * r.sigma_xbar) <= 1e-12   # one baseline: CL, sigma_xbar, sigma_within
    assert r.cl == float(np.mean(XB))
