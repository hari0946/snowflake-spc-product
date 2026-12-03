"""Quality gates for item [45] Median chart (X~-R)."""
import numpy as np

from app.spc.charts_variables import A2_MEDIAN, median_chart_x_r, x_bar_chart_with_r
from app.spc.subgroups import subgroup_mean_range_and_standard_deviation as sgs
import pandas as pd

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def test_45_1():
    r = median_chart_x_r([13, 14, 12, 15], [4.0] * 4, [5] * 4)
    assert abs(r.cl - 13.5) <= 1e-3 and abs(r.rbar - 4) <= 1e-3 and abs(r.a2_median - 0.691) <= 1e-3
    assert abs(r.ucl - 16.2640) <= 1e-3 and abs(r.lcl - 10.7360) <= 1e-3


def test_45_2():
    for n, want in zip(range(2, 11), (1.880, 1.187, 0.796, 0.691, 0.548, 0.508, 0.433, 0.412, 0.362)):
        assert abs(A2_MEDIAN[n] - want) <= 1e-3


def test_45_3():
    vals = [1, 2, 3, 4]
    pts = sgs(vals, [0] * 4, pd.date_range("2026-01-01", periods=4, freq="min")).points
    assert pts[0].median == 2.5
    r = median_chart_x_r([2.5, 2.5], [3.0, 3.0], [4, 4])
    assert abs(r.a2_median - 0.796) <= 1e-3


def test_45_4():
    rng = np.random.default_rng(454)
    g = rng.normal(0, 1, (50, 5))
    vals = g.ravel()
    keys = np.repeat(np.arange(50), 5)
    pts = sgs(vals, keys, pd.date_range("2026-01-01", periods=250, freq="min")).points
    assert all(abs(p.median - float(np.median(row))) <= 1e-12 for p, row in zip(pts, g))


def test_45_5():
    rng = np.random.default_rng(455)
    g = rng.normal(0, 1, (400, 5))
    med = median_chart_x_r(np.median(g, axis=1), np.ptp(g, axis=1), [5] * 400)
    xb = x_bar_chart_with_r(g.mean(1), np.ptp(g, axis=1), [5] * 400)
    ratio = (med.ucl - med.lcl) / (xb.ucl - xb.lcl)
    assert 1.15 <= ratio <= 1.45
