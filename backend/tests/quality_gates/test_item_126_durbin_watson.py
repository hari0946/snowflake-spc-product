"""Quality gates for item [126] Durbin-Watson."""
import numpy as np
from statsmodels.stats.stattools import durbin_watson as sm_dw

from app.spc.charts_variables import trend_regression_chart
from app.spc.distribution_checks import durbin_watson as dw

TR = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]


def _resid():
    return np.array(trend_regression_chart(np.arange(1, 11), TR).residuals)


def test_126_1():
    e = _resid()
    assert abs((e ** 2).sum() - 0.007515) <= 1e-6 and abs((np.diff(e) ** 2).sum() - 0.022222) <= 1e-6
    assert abs(dw(e)["d"] - 2.957) <= 1e-3


def test_126_2():
    rng = np.random.default_rng(1262)
    for _ in range(100):
        e = rng.normal(0, 1, 50)
        assert abs(dw(e)["d"] - sm_dw(e)) <= 1e-12
    assert abs(dw(_resid())["d"] - sm_dw(_resid())) <= 1e-12


def test_126_3():
    rng = np.random.default_rng(1263)
    e = np.zeros(500)
    for i in range(1, 500):
        e[i] = 0.6 * e[i - 1] + rng.normal()
    d = (e - e.mean())
    r1 = (d[:-1] * d[1:]).sum() / (d ** 2).sum()
    assert abs(dw(e)["d"] - 2 * (1 - r1)) < 0.05


def test_126_4():
    rng = np.random.default_rng(1264)
    for _ in range(500):
        e = rng.normal(0, 1, int(rng.integers(3, 80))) * rng.choice([1, 100])
        assert 0 <= dw(e)["d"] <= 4


def test_126_5():
    alt = np.array([1.0, -1.0] * 50)
    slow = np.sin(np.linspace(0, 3, 100))
    assert dw(alt)["d"] > 3.9 and dw(slow)["d"] < 0.1
