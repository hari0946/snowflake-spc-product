"""Quality gates for item [2] Median."""
import numpy as np
import pytest

from app.spc.basic_stats import mean, median, percentile

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_2_1():
    assert abs(median(R) - 13.5) <= 1e-9
    assert abs(median((10, 11, 11, 12, 12, 12, 13, 15, 20)) - 12.0) <= 1e-9


def test_2_2():
    x = [1600 if v == 16 else v for v in R]
    assert abs(median(x) - 13.5) <= 1e-9
    assert mean(x) > 100          # the mean jumps (the gate text says 149.4; the stated data sum to 1719 -> 171.9)
    assert abs(mean(x) - 171.9) <= 1e-9


def test_2_3():
    rng = np.random.default_rng(2)
    for i in range(1000):
        n = int(rng.integers(2, 40)) + (i % 2)         # both odd and even sizes
        x = rng.normal(0, 5, n)
        assert abs(median(x) - percentile(x, [50.0]).values[0].value) <= 1e-12


def test_2_4():
    rng = np.random.default_rng(4)
    for _ in range(200):
        x = rng.normal(0, 5, int(rng.integers(1, 30)))
        m = median(x)
        assert m == median(x[::-1]) == median(rng.permutation(x))
        assert x.min() <= m <= x.max()


def test_2_5():
    assert median((5, 7, 7, 9)) == 7.0
    assert median((1, 2, 3, 4)) == 2.5


def test_2_6():
    rng = np.random.default_rng(6)
    for _ in range(10000):
        x = rng.normal(0, 5, int(rng.integers(1, 25)))
        assert abs(median(x) - float(np.median(x))) <= 1e-9
