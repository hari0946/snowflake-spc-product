"""Quality gates for item [22] Prediction interval."""
import numpy as np
from scipy import stats

from app.spc.basic_stats import confidence_interval_for_the_mean as ci
from app.spc.basic_stats import prediction_interval as pi
from app.spc.basic_stats import sample_standard_deviation as sd

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_22_1():
    r = pi(R)
    assert abs(r.t_crit - 2.2622) <= 1e-4 and abs(np.sqrt(1.1) - 1.0488) <= 1e-4
    assert abs(r.half_width - 3.7514) <= 1e-4 and abs(r.lower - 9.7486) <= 1e-4 and abs(r.upper - 17.2514) <= 1e-4
    b = pi((10, 12))
    assert abs(b.lower - (-11.0078)) <= 1e-4 and abs(b.upper - 33.0078) <= 1e-4


def test_22_2():
    assert abs(pi(R).half_width / ci(R).half_width - np.sqrt(11)) <= 1e-9
    assert abs(pi(R).half_width / ci(R).half_width - 3.3166) <= 1e-4


def test_22_3():
    t = stats.t.ppf(0.975, 9)
    half = t * sd(R) * np.sqrt(1 + 1 / 10)
    assert abs(pi(R).lower - (13.5 - half)) <= 1e-12 and abs(pi(R).upper - (13.5 + half)) <= 1e-12


def test_22_4():
    rng = np.random.default_rng(224)
    hits = 0
    for _ in range(10000):
        r = pi(rng.normal(size=10))
        hits += r.lower <= rng.normal() <= r.upper
    assert 0.94 <= hits / 10000 <= 0.96


def test_22_5():
    rng = np.random.default_rng(225)
    for _ in range(100):
        x = rng.normal(size=int(rng.integers(3, 30)))
        assert pi(x).half_width > ci(x).half_width
