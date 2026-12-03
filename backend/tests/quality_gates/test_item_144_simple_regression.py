"""Quality gates for item [144] Simple regression."""
import numpy as np
from scipy import stats

from app.spc.charts_variables import trend_regression_chart
from app.spc.inference import simple_regression as sr

X = np.arange(1, 9, dtype=float)
Y = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1])


def test_144_1():
    r = sr(X, Y)
    assert abs(X.mean() - 4.5) <= 1e-9 and abs(Y.mean() - 9.025) <= 1e-9
    assert abs(r["slope"] - 1.9976) <= 1e-4 and abs(r["intercept"] - 0.0357) <= 1e-4 and abs(r["sst"] - 167.795) <= 1e-4
    assert abs(r["sse"] - 0.1948) <= 1e-4 and abs(r["r_squared"] - 0.9988) <= 1e-4 and abs(r["s_e"] - 0.1802) <= 1e-4 and abs(r["slope_se"] - 0.0278) <= 1e-4


def test_144_2():
    r = sr(X, Y)
    ref = stats.linregress(X, Y)
    p = np.polyfit(X, Y, 1)
    assert abs(r["slope"] - ref.slope) <= 1e-12 and abs(r["intercept"] - ref.intercept) <= 1e-12 and abs(r["slope_se"] - ref.stderr) <= 1e-12
    assert abs(r["slope"] - p[0]) <= 1e-12 and abs(r["intercept"] - p[1]) <= 1e-12


def test_144_3():
    rng = np.random.default_rng(1443)
    for _ in range(50):
        x, y = rng.normal(0, 1, 20), rng.normal(0, 1, 20)
        r = sr(x, y)
        res = y - (r["intercept"] + r["slope"] * x)
        assert abs(res.sum()) <= 1e-9 and abs(r["intercept"] + r["slope"] * x.mean() - y.mean()) <= 1e-12
        assert abs(r["r_squared"] - np.corrcoef(x, y)[0, 1] ** 2) <= 1e-12


def test_144_4():
    x = np.r_[np.arange(1.0, 11.0), 40.0]
    y = np.r_[np.arange(1.0, 11.0), 41.0] + np.random.default_rng(1444).normal(0, 0.3, 11)
    d = sr(x, y)["diagnostics"]
    assert d["leverage_threshold"] == 4 / 11 and d["high_leverage_points"] == [10]


def test_144_5():
    y = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]
    r, t = sr(np.arange(1, 11), y), trend_regression_chart(np.arange(1, 11), y)
    assert abs(r["slope"] - t.slope) <= 1e-12 and abs(r["intercept"] - t.intercept) <= 1e-12 and abs(r["s_e"] - t.s_e) <= 1e-12
