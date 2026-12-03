"""Quality gates for item [20] Confidence interval for the standard deviation."""
import numpy as np
from scipy import stats

from app.spc.basic_stats import confidence_interval_for_the_standard_deviation as cis

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_20_1():
    r = cis(R)
    assert abs(r.chi2_upper - 19.0228) <= 1e-3 and abs(r.chi2_lower - 2.7004) <= 1e-3
    assert abs(r.lower - 1.0876) <= 1e-3 and abs(r.upper - 2.8865) <= 1e-3
    b = cis((10, 12))
    assert abs(b.s - 1.4142) <= 1e-3 and abs(b.lower - 0.6310) <= 1e-3 and abs(b.upper - 45.1278) <= 1e-3


def test_20_2():
    assert abs(stats.chi2.ppf(0.975, 9) - 19.0228) <= 1e-4 and abs(stats.chi2.ppf(0.025, 9) - 2.7004) <= 1e-4
    r = cis(R)
    assert abs(r.chi2_upper - stats.chi2.ppf(0.975, 9)) <= 1e-9


def test_20_3():
    r = cis(R)
    assert r.lower < r.s < r.upper and (r.upper - r.s) > (r.s - r.lower)


def test_20_4():
    rng = np.random.default_rng(204)
    hits = sum(1 for _ in range(10000) if (lambda r: r.lower <= 1.0 <= r.upper)(cis(rng.normal(size=10))))
    assert 0.94 <= hits / 10000 <= 0.96


def test_20_5():
    ss = 22.5
    right = (np.sqrt(ss / 19.0228), np.sqrt(ss / 2.7004))
    swapped = (np.sqrt(ss / 2.7004), np.sqrt(ss / 19.0228))
    assert abs(right[0] - 1.0876) <= 1e-3 and abs(swapped[0] - 1.0876) > 0.5     # swapping fails the expected value
