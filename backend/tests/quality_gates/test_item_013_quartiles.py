"""Quality gates for item [13] Quartiles and IQR."""
import numpy as np
from scipy import stats

from app.spc.basic_stats import percentile, quartiles_and_iqr as q

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)
SG = [(12, 15, 11, 14, 13), (16, 12, 14, 15, 13), (11, 13, 12, 14, 10), (15, 14, 16, 13, 17)]


def test_13_1():
    r = q(R)
    assert abs(r.q1 - 12.25) <= 1e-9 and abs(r.q3 - 14.75) <= 1e-9 and abs(r.iqr - 2.5) <= 1e-9
    assert abs(r.robust_sigma_iqr - 2.5 / 1.349) <= 1e-9 and abs(r.robust_sigma_iqr - 1.8532) <= 1e-4
    a = q([v for g in SG for v in g])
    assert abs(a.q1 - 12) <= 1e-9 and abs(a.q3 - 15) <= 1e-9 and abs(a.iqr - 3) <= 1e-9


def test_13_2():
    rng = np.random.default_rng(132)
    for _ in range(300):
        x = rng.normal(0, 3, int(rng.integers(4, 40)))
        r = q(x)
        assert abs(r.q1 - np.percentile(x, 25)) <= 1e-12 and abs(r.q3 - np.percentile(x, 75)) <= 1e-12
        assert abs(r.iqr - float(stats.iqr(x))) <= 1e-12


def test_13_3():
    rng = np.random.default_rng(133)
    for _ in range(200):
        x = rng.normal(0, 3, 15)
        r = q(x)
        assert r.q1 == percentile(x, [25.0]).values[0].value and r.q3 == percentile(x, [75.0]).values[0].value
        assert r.iqr == r.q3 - r.q1 and r.iqr >= 0


def test_13_4():
    rng = np.random.default_rng(134)
    for _ in range(100):
        x = rng.normal(0, 3, 15)
        assert abs(q(x * 6.0).iqr - 6.0 * q(x).iqr) <= 1e-9
        assert abs(q(x + 21.0).iqr - q(x).iqr) <= 1e-9


def test_13_5():
    r = q((5, 5, 5, 5))
    assert r.iqr == 0.0 and r.q1 == 5.0
