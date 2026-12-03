"""Quality gates for item [24] Subgroup mean, range and standard deviation."""
import numpy as np
import pandas as pd

from app.spc.basic_stats import weighted_grand_mean
from app.spc.subgroups import subgroup_mean_range_and_standard_deviation as sgs

SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def _stats(groups):
    vals = [v for g in groups for v in g]
    keys = [i for i, g in enumerate(groups) for _ in g]
    times = pd.date_range("2026-01-01", periods=len(vals), freq="min")
    return sgs(vals, keys, times)


def test_24_1():
    r = _stats(SG)
    assert [p.xbar for p in r.points] == [13, 14, 12, 15]
    assert all(p.r == 4 for p in r.points)
    assert all(abs(p.s - 1.5811) <= 1e-4 for p in r.points)


def test_24_2():
    rng = np.random.default_rng(242)
    groups = [rng.normal(10, 3, int(rng.integers(2, 10))) for _ in range(10000)]
    r = _stats(groups)
    for g, p in zip(groups, r.points):
        assert abs(p.s - float(np.std(g, ddof=1))) <= 1e-12 and abs(p.r - float(np.ptp(g))) <= 1e-12
        assert abs(p.xbar - float(np.mean(g))) <= 1e-12


def test_24_3():
    p = _stats([(10, 12)]).points[0]
    assert abs(p.s - 1.4142) <= 1e-4 and abs(p.s - abs(10 - 12) / np.sqrt(2)) <= 1e-12 and p.r == 2


def test_24_4():
    r = _stats(SG)
    assert abs(np.mean([p.xbar for p in r.points]) - weighted_grand_mean(SG).grand_mean) <= 1e-12


def test_24_5():
    p = _stats([(5, 5, 5)]).points[0]
    assert p.r == 0 and p.s == 0
    rng = np.random.default_rng(245)
    for _ in range(100):
        g = rng.normal(0, 2, 6)
        a, b = _stats([g]).points[0], _stats([g * 3.0 + 7.0]).points[0]
        assert abs(b.xbar - (3 * a.xbar + 7)) <= 1e-9 and abs(b.r - 3 * a.r) <= 1e-9 and abs(b.s - 3 * a.s) <= 1e-9
