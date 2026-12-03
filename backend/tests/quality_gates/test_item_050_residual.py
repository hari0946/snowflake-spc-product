"""Quality gates for item [50] Residual chart for slow-moving data."""
import numpy as np
import statsmodels.api as sm

from app.spc.charts_variables import residual_chart_for_slow_moving_data as res
from tests.fixtures import SAMPLE_C


def test_50_1():
    x = SAMPLE_C
    xb = x.mean()
    r1 = np.sum((x[:-1] - xb) * (x[1:] - xb)) / np.sum((x - xb) ** 2)
    assert abs(r1 - 0.6940) <= 1e-3 and abs(xb * (1 - r1) - 1.7260) <= 1e-3
    short = x[1:] - (xb * (1 - r1) + r1 * x[:-1])
    assert abs(short.mean() - 0.1220) <= 1e-3 and abs(np.mean(np.abs(np.diff(short))) - 0.0837) <= 1e-3
    assert abs(np.mean(np.abs(np.diff(short))) / 1.128379 - 0.0742) <= 1e-3 and abs(3 * 0.0742 - 0.2225) <= 1e-3
    r = res(x, min_n=5)                                              # full least squares: the residual mean is 0 as stated
    assert abs(r.residual_mean) <= 1e-9


def test_50_2():
    x = SAMPLE_C
    r = res(x, min_n=5)
    m = sm.OLS(x[1:], sm.add_constant(x[:-1])).fit()
    assert abs(r.c - m.params[0]) <= 1e-8 and abs(r.phi - m.params[1]) <= 1e-8


def test_50_3():
    rng = np.random.default_rng(503)
    for _ in range(50):
        x = np.cumsum(rng.normal(0, 1, 40)) * 0.3 + rng.normal(0, 1, 40)
        assert abs(sum(e for e in res(x).residuals if e is not None)) <= 1e-9


def test_50_4():
    rng = np.random.default_rng(504)
    x = np.zeros(200)
    for i in range(1, 200):
        x[i] = 0.7 * x[i - 1] + rng.normal()
    r = res(x)
    assert abs(r.phi - 0.7) <= 0.1 and abs(r.residual_r1) < 0.15


def test_50_5():
    x = np.random.default_rng(505).normal(size=40).cumsum()
    r = res(x)
    assert len([e for e in r.residuals if e is not None]) == len(x) - 1 and r.residuals[0] is None
