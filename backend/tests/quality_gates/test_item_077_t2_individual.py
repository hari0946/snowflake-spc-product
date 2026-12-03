"""Quality gates for item [77] Hotelling T2 (individual readings)."""
import numpy as np
from scipy import stats

from app.spc.multivariate import hotelling_t2_individual_readings as t2i, t2_limits_individual
from tests.quality_gates._mv import MU2, S2, data_with_moments

BASE = data_with_moments(10, MU2, S2)
NEW = np.array([[16.0, 5.0]])


def test_77_1():
    assert np.allclose(BASE.mean(0), MU2) and np.allclose(np.cov(BASE, rowvar=False), S2)
    r = t2i(BASE, NEW)
    assert abs(r.t2_new[0] - 27.8425) <= 1e-3
    assert abs(r.ucl_phase1 - 6.6052) <= 1e-3
    m, p = 10, 2
    f = stats.f.ppf(1 - 0.0027, p, m - p)
    assert abs(r.ucl_phase2 - p * (m + 1) * (m - 1) / (m * (m - p)) * f) <= 1e-3


def test_77_2():
    r = t2i(BASE, NEW)
    d = NEW[0] - MU2
    assert abs(r.t2_new[0] - float(d @ np.linalg.solve(S2, d))) <= 1e-9
    m, p = 10, 2
    assert abs(r.ucl_phase1 - (m - 1) ** 2 / m * stats.beta.ppf(1 - 0.0027, p / 2, (m - p - 1) / 2)) <= 1e-9


def test_77_3():
    a = t2i(BASE, NEW).t2_new[0]
    scale = np.array([1000.0, 1.0])
    b = t2i(BASE * scale, NEW * scale).t2_new[0]
    assert abs(a - b) <= 1e-6 * a


def test_77_4():
    r = t2i(BASE, NEW)
    assert r.ucl_phase1 != r.ucl_phase2 and r.ucl_phase1 < r.ucl_phase2
    assert len(r.t2_baseline) == 10 and len(r.t2_new) == 1                 # baseline rows judged by Phase I, new rows by Phase II


def test_77_5():
    x = np.random.default_rng(775).normal(5, 2, (30, 1))
    r = t2i(x, np.array([[9.0]]))
    z = (9.0 - x.mean()) / x.std(ddof=1)
    assert abs(r.t2_new[0] - z ** 2) <= 1e-9
