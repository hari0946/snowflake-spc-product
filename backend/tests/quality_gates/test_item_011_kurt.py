"""Quality gates for item [11] Excess kurtosis."""
import inspect

import numpy as np
from scipy import stats

from app.spc import basic_stats
from app.spc.basic_stats import excess_kurtosis
from app.spc.distribution_checks import skew_kurtosis

R2 = (10, 11, 11, 12, 12, 12, 13, 15, 20)


def test_11_1():
    x = np.array(R2, float)
    z = (x - x.mean()) / x.std(ddof=1)
    assert abs(float(np.sum(z ** 4)) - 32.2116) <= 1e-4
    g2 = excess_kurtosis(R2).excess_kurtosis
    assert abs(g2 - 4.0567) <= 1e-4
    assert abs(g2 - float(stats.kurtosis(R2, fisher=True, bias=False))) <= 1e-9
    assert abs(float(stats.kurtosis(R2, fisher=True, bias=False)) - 4.056673) <= 1e-6


def test_11_2():
    assert abs(excess_kurtosis((1, 2, 3, 4)).excess_kurtosis - (-1.2)) <= 1e-4


def test_11_3():
    rng = np.random.default_rng(113)
    for _ in range(100):
        x = rng.standard_t(5, 20)
        g = excess_kurtosis(x).excess_kurtosis
        assert abs(excess_kurtosis(x * 4 + 9).excess_kurtosis - g) <= 1e-9
        assert abs(excess_kurtosis(rng.permutation(x)).excess_kurtosis - g) <= 1e-9
        assert abs(excess_kurtosis(-x).excess_kurtosis - g) <= 1e-9


def test_11_4():
    assert abs(excess_kurtosis(R2).excess_kurtosis - 4.0567) <= 1e-4
    moment = skew_kurtosis(R2)["excess_kurtosis"]                 # Jarque-Bera / moment convention
    assert abs(moment - 4.0567) > 0.5
    assert "skew_kurtosis" not in inspect.getsource(basic_stats.excess_kurtosis)


def test_11_5():
    x = np.random.default_rng(115).normal(size=100_000)
    assert abs(excess_kurtosis(x).excess_kurtosis) <= 0.05
