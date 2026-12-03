"""Quality gates for item [10] Skewness."""
import numpy as np
from scipy import stats

from app.spc.basic_stats import sample_standard_deviation as sd, skewness

R2 = (10, 11, 11, 12, 12, 12, 13, 15, 20)


def test_10_1():
    r = skewness(R2)
    assert abs(np.mean(R2) - 12.8889) <= 1e-4 and abs(sd(R2) - 3.0185) <= 1e-4
    assert abs(r.skewness - 1.9244) <= 1e-4
    assert abs(r.skewness - float(stats.skew(R2, bias=False))) <= 1e-9
    assert abs(float(stats.skew(R2, bias=False)) - 1.924423) <= 1e-6


def test_10_2():
    assert abs(skewness((1, 2, 3)).skewness) <= 1e-12 and abs(skewness((1, 2, 3, 4, 5)).skewness) <= 1e-12
    assert skewness(tuple(-v for v in R2)).skewness == -skewness(R2).skewness


def test_10_3():
    rng = np.random.default_rng(103)
    for _ in range(100):
        x = rng.gamma(2.0, 2.0, 15)
        g = skewness(x).skewness
        assert abs(skewness(x * 3.0 + 50).skewness - g) <= 1e-9
        assert abs(skewness(rng.permutation(x)).skewness - g) <= 1e-9


def test_10_4():
    r = skewness(R2)
    assert abs(r.std_error - np.sqrt(6 * 9 * 8 / (7 * 10 * 12))) <= 1e-12 and abs(r.std_error - 0.7171) <= 1e-4
    assert abs(r.skewness / r.std_error - 1.9244 / 0.7171) <= 1e-3        # ratio behind the 'significant skew' flag


def test_10_5():
    rng = np.random.default_rng(105)
    a = skewness(rng.normal(size=29))
    assert a.classification is None and a.hint is not None
    b = skewness(rng.normal(size=30))
    assert b.classification is not None
