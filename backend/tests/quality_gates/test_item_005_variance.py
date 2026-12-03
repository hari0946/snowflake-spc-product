"""Quality gates for item [5] Sample variance."""
import statistics

import numpy as np
import pytest

from app.spc.basic_stats import population_variance_and_standard_deviation as popvar
from app.spc.basic_stats import sample_variance
from app.errors import InsufficientData

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_5_1():
    assert abs(sum((v - 13.5) ** 2 for v in R) - 22.5) <= 1e-9
    assert abs(sample_variance(R) - 2.5) <= 1e-9
    assert abs(sample_variance((10, 12)) - 2.0) <= 1e-9


def test_5_2():
    v = sample_variance((1000000.001, 1000000.002, 1000000.003))
    assert v >= 0 and abs(v - 1.0e-6) / 1.0e-6 <= 1e-9


def test_5_3():
    rng = np.random.default_rng(53)
    for _ in range(200):
        x = rng.normal(0, 2, 8)
        v = sample_variance(x)
        assert abs(sample_variance(x * 3.0) - 9.0 * v) <= 1e-9 * max(1.0, v)
        assert abs(sample_variance(x + 77.0) - v) <= 1e-9
        assert v >= 0
    assert sample_variance([1e8 + 0.1] * 5) == 0.0     # tiny negative round-off never leaks out


def test_5_4():
    rng = np.random.default_rng(54)
    for _ in range(10000):
        x = rng.normal(10, 2, int(rng.integers(2, 15)))
        v = sample_variance(x)
        assert abs(v - float(np.var(x, ddof=1))) / v < 1e-10
    for _ in range(300):
        x = rng.normal(10, 2, 9)
        assert abs(sample_variance(x) - statistics.variance(x.tolist())) / sample_variance(x) < 1e-10


def test_5_5():
    assert abs(popvar(R).variance_pop * 10 / 9 - sample_variance(R)) <= 1e-12
    assert abs(popvar(R).variance_pop - 2.25) <= 1e-12
    rng = np.random.default_rng(55)
    for _ in range(200):
        x = rng.normal(0, 1, int(rng.integers(2, 20)))
        assert abs(popvar(x).variance_pop * len(x) / (len(x) - 1) - sample_variance(x)) <= 1e-12


def test_5_6():
    assert sample_variance((10, 12)) == pytest.approx(2.0, abs=1e-12) and sample_variance((10, 12)) != 1
