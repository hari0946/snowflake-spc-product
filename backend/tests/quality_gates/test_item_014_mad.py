"""Quality gates for item [14] Median absolute deviation."""
import numpy as np
from scipy import stats

from app.spc import basic_stats
from app.spc.basic_stats import median_absolute_deviation_mad as mad

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)
R2 = (10, 11, 11, 12, 12, 12, 13, 15, 20)


def test_14_1():
    a = mad(R)
    assert a.median == 13.5 and abs(a.mad - 1.5) <= 1e-4 and abs(a.robust_sigma - 2.2239) <= 1e-4
    b = mad(R2)
    assert b.median == 12 and abs(b.mad - 1.0) <= 1e-4 and abs(b.robust_sigma - 1.4826) <= 1e-4


def test_14_2():
    assert abs(basic_stats.MAD_TO_SIGMA - 1 / stats.norm.ppf(0.75)) <= 1e-6
    assert abs(basic_stats.MAD_TO_SIGMA - 1.482602) <= 1e-6 and basic_stats.MAD_TO_SIGMA != 1.48


def test_14_3():
    rng = np.random.default_rng(143)
    for _ in range(300):
        x = rng.normal(0, 3, int(rng.integers(4, 40)))
        assert abs(mad(x).robust_sigma - float(stats.median_abs_deviation(x, scale="normal"))) <= 1e-9


def test_14_4():
    rng = np.random.default_rng(144)
    for _ in range(100):
        x = rng.normal(0, 3, 15)
        assert abs(mad(x * 5).mad - 5 * mad(x).mad) <= 1e-9
        assert abs(mad(x + 8).mad - mad(x).mad) <= 1e-9
    x = [2000 if v == 20 else v for v in R2]
    assert abs(mad(x).mad - 1.0) <= 1e-12


def test_14_5():
    r = mad((5, 5, 5, 5, 9))
    assert r.median == 5 and r.mad == 0
