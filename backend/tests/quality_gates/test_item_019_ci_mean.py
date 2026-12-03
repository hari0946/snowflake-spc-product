"""Quality gates for item [19] Confidence interval for the mean."""
import numpy as np
from scipy import stats

from app.spc.basic_stats import confidence_interval_for_the_mean as ci
from app.spc.basic_stats import standard_error_of_the_mean as sem

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_19_1():
    r = ci(R)
    assert abs(r.t_crit - 2.2622) <= 1e-4 and abs(r.half_width - 1.1311) <= 1e-4
    assert abs(r.lower - 12.3689) <= 1e-4 and abs(r.upper - 14.6311) <= 1e-4
    b = ci((10, 12))
    assert abs(b.lower - (-1.7062)) <= 1e-4 and abs(b.upper - 23.7062) <= 1e-4


def test_19_2():
    lo, hi = stats.t.interval(0.95, df=9, loc=13.5, scale=sem(R).sem)
    r = ci(R)
    assert abs(r.lower - lo) <= 1e-9 and abs(r.upper - hi) <= 1e-9


def test_19_3():
    rng = np.random.default_rng(193)
    hits = sum(1 for _ in range(10000) if (lambda r: r.lower <= 0.0 <= r.upper)(ci(rng.normal(size=10))))
    assert 0.94 <= hits / 10000 <= 0.96


def test_19_4():
    x = np.random.default_rng(194).normal(size=10)
    assert ci(x, 0.99).half_width > ci(x, 0.95).half_width
    big = np.random.default_rng(194).normal(size=40)
    assert ci(big).half_width < ci(x).half_width


def test_19_5():
    r = ci(R)
    assert abs((r.lower + r.upper) / 2 - r.mean) <= 1e-12
    assert abs(r.half_width - r.t_crit * sem(R).sem) <= 1e-12
