"""Quality gates for item [6] Sample standard deviation."""
import numpy as np

from app.spc import constants
from app.spc.basic_stats import (sample_standard_deviation as sd, sample_variance,
                                 standard_deviation_summary as summary)

R = (12, 15, 11, 14, 13, 16, 12, 14, 15, 13)


def test_6_1():
    assert abs(sd(R) - 1.5811) <= 1e-4 and abs(sd((10, 12)) - 1.4142) <= 1e-4
    r = summary(R, 8.0, 19.0, False)
    assert abs(r.six_s - 9.4868) <= 1e-4
    assert abs(r.six_s_over_tolerance - 6 * np.sqrt(2.5) / 11) <= 1e-9
    assert abs(r.six_s_over_tolerance - 0.8624) <= 1e-4   # the gate's 9.4868/11 uses a rounded six_s (3e-6 off), so 1e-6 cannot hold against it


def test_6_2():
    rng = np.random.default_rng(62)
    for _ in range(200):
        x = rng.normal(0, 3, 12)
        assert abs(sd(x) ** 2 - sample_variance(x)) <= 1e-12
        assert abs(sd(x) - float(np.std(x, ddof=1))) <= 1e-12


def test_6_3():
    r = summary(R, 8.0, 19.0, False)
    assert abs(r.unbiased - 1.5811 / 0.9727) <= 2e-4 and abs(r.unbiased - 1.6255) <= 2e-4
    assert abs(sd(R) - np.sqrt(2.5)) <= 1e-12                 # plain request: no c4 correction
    assert abs(r.s - np.sqrt(2.5)) <= 1e-12
    assert abs(constants.c4(10) - 0.9727) <= 1e-4


def test_6_4():
    rng = np.random.default_rng(64)
    for _ in range(100):
        x = rng.normal(0, 3, 10)
        assert abs(sd(x * 25.4) - 25.4 * sd(x)) <= 1e-9
        assert abs(sd(x + 55.0) - sd(x)) <= 1e-9


def test_6_5():
    assert summary(np.arange(29.0), None, None, None).low_confidence is True
    assert summary(np.arange(30.0), None, None, None).low_confidence is False
