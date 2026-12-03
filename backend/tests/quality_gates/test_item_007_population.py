"""Quality gates for item [7] Population variance and standard deviation."""
import numpy as np
import pytest

from app.spc.basic_stats import population_variance_and_standard_deviation as pv, sample_variance
from app.spc.sigma import estimate_sigma

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_7_1():
    r = pv(R)
    assert abs(r.variance_pop - 2.25) <= 1e-4 and abs(r.stddev_pop - 1.5) <= 1e-4
    assert pv([4.2]).variance_pop == 0.0 and pv([4.2]).stddev_pop == 0.0


def test_7_2():
    rng = np.random.default_rng(72)
    for _ in range(1000):
        x = rng.normal(0, 3, int(rng.integers(2, 20)))
        n = len(x)
        assert abs(pv(x).variance_pop - sample_variance(x) * (n - 1) / n) <= 1e-12
    assert abs(sample_variance(R) * 0.9 - 2.25) <= 1e-12


def test_7_3():
    rng = np.random.default_rng(73)
    for _ in range(500):
        x = rng.normal(5, 3, int(rng.integers(1, 40)))
        r = pv(x)
        assert abs(r.variance_pop - float(np.var(x, ddof=0))) / max(r.variance_pop, 1e-300) < 1e-12 or r.variance_pop == 0
        assert abs(r.stddev_pop - float(np.std(x, ddof=0))) <= 1e-12 * max(1.0, r.stddev_pop)


def test_7_4():
    rng = np.random.default_rng(74)
    for _ in range(100):
        x = rng.normal(0, 3, 10)
        v = pv(x).variance_pop
        assert v >= 0
        assert abs(pv(x * 4.0).variance_pop - 16 * v) <= 1e-9 * max(1.0, v)
        assert abs(pv(x + 9.0).variance_pop - v) <= 1e-9


def test_7_5():
    with pytest.raises(ValueError):
        estimate_sigma(np.arange(10.0), "population")
