"""Quality gates for item [8] Standard error of the mean."""
import numpy as np
from scipy import stats

from app.spc.basic_stats import confidence_interval_for_the_mean as ci
from app.spc.basic_stats import sample_standard_deviation as sd
from app.spc.basic_stats import standard_error_of_the_mean as sem

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)
TREND = (5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3)


def test_8_1():
    assert abs(sem(R).sem - 0.5) <= 1e-6
    assert abs(sem((10, 12)).sem - 1.0) <= 1e-6


def test_8_2():
    r = sem(R)
    assert abs(r.sem * np.sqrt(10) - sd(R)) <= 1e-12
    t = stats.t.ppf(0.975, 9)
    assert abs(t - 2.2622) <= 1e-4 and abs(r.sem * t - 1.1311) <= 1e-4
    assert abs(r.sem * t - ci(R).half_width) <= 1e-12


def _unit_sd(n, seed):
    x = np.random.default_rng(seed).normal(size=n)
    return (x - x.mean()) / x.std(ddof=1) * 2.5        # exactly s = 2.5


def test_8_3():
    a, b = _unit_sd(10, 1), _unit_sd(40, 2)
    assert abs(sd(a) - sd(b)) <= 1e-12                   # same s
    assert abs(sem(a).sem / sem(b).sem - 2.0) <= 1e-12   # quadrupling n halves the SEM


def test_8_4():
    rng = np.random.default_rng(84)
    for _ in range(100):
        x = rng.normal(0, 2, 12)
        assert abs(sem(x * 3.3).sem - 3.3 * sem(x).sem) <= 1e-9
        assert abs(sem(x + 40.0).sem - sem(x).sem) <= 1e-9


def test_8_5():
    assert sem(TREND).independence_warning is True
    noise = np.random.default_rng(85).normal(size=40)
    assert sem(noise).independence_warning is False
