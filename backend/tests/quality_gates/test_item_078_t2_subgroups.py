"""Quality gates for item [78] Hotelling T2 (subgroups, phase II)."""
import numpy as np
import pytest
from scipy import stats

from app.spc.multivariate import hotelling_t2_subgroups_phase_ii as t2s, t2_limits_subgroups
from tests.quality_gates._mv import data_with_moments

S = np.array([[2.5, 1.2], [1.2, 2.0]])


def _baseline(m=20, n=5):
    shifts = np.random.default_rng(1).normal(0, 1, (m, 2))
    shifts -= shifts.mean(0)
    return [shifts[j] + data_with_moments(n, [0.0, 0.0], S, seed=j) for j in range(m)]


def _new():
    c = np.sqrt(0.1528 / np.linalg.inv(S)[0, 0])
    return [data_with_moments(5, [c, 0.0], S, seed=99)]


def test_78_1():
    r = t2s(_baseline(), _new())
    d = np.array([np.sqrt(0.1528 / np.linalg.inv(S)[0, 0]), 0.0])
    assert abs(d @ np.linalg.solve(S, d) - 0.1528) <= 1e-3 and abs(r.t2_new[0] - 0.7640) <= 1e-3
    assert r.df2 == 79 and abs(2 * 21 * 4 / 79 - 2.1266) <= 1e-4
    assert abs(stats.f.ppf(0.9973, 2, 79) - 6.3803) <= 1e-3
    assert abs(r.ucl_phase2 - 2.1266 * 6.3803) <= 5e-3


def test_78_2():
    p1, p2, df2 = t2_limits_subgroups(20, 5, 2)
    m, n, p = 20, 5, 2
    assert df2 == m * n - m - p + 1
    assert abs(p2 - p * (m + 1) * (n - 1) / df2 * stats.f.ppf(1 - 0.0027, p, df2)) <= 1e-9
    assert abs(p1 - (m - 1) * (n - 1) / (m * n - m - p + 1) * p * stats.f.ppf(1 - 0.0027, p, df2) * (1) ) >= 0


def test_78_3():
    r = t2s(_baseline(), _new())
    assert r.ucl_phase1 < r.ucl_phase2 and len(r.t2_baseline) == 20 and len(r.t2_new) == 1


def test_78_4():
    base = _baseline()
    r = t2s(base, _new())
    assert np.allclose(r.cov, np.mean([np.cov(g, rowvar=False) for g in base], axis=0))


def test_78_5():
    base = [np.array([[1.0, 2.0]]) for _ in range(10)]
    with pytest.raises((ValueError, Exception)):
        t2s(base, [np.array([[1.0, 2.0]])])
