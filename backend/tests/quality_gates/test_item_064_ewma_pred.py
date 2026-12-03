"""Quality gates for item [64] EWMA prediction chart."""
import numpy as np

from app.spc.charts_time_weighted import ewma_prediction_chart as pred, fit_ewma_lambda

R = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_64_1():
    r = pred(R, 0.2, z0=13.5, min_n=10)
    assert abs(r.z[0] - 13.2) <= 1e-3 and abs(r.error[1] - 1.8) <= 1e-3
    for a, b in zip(r.error, (-1.5, 1.8, -2.56, 0.952, -0.2384, 2.8093, -1.7526, 0.5979, 1.4784, -0.8173)):
        assert abs(a - b) <= 1e-3
    assert abs(r.sse - 27.1814) <= 1e-3 and abs(r.sigma_e - 2.5108) <= 1e-3 and abs(r.ucl - 7.5325) <= 1e-3
    assert abs(pred(R, 0.05, z0=13.5, min_n=10).sse - 23.6253) <= 1e-3


def test_64_2():
    x = np.random.default_rng(642).normal(0, 1, 200).cumsum() * 0.3 + np.random.default_rng(643).normal(0, 1, 200)
    fit = fit_ewma_lambda(x)
    grid = np.round(np.arange(0.05, 0.9501, 0.01), 2)
    sse = [pred(x, float(g), z0=float(np.mean(x)), min_n=10).sse for g in grid]
    assert abs(float(grid[int(np.argmin(sse))]) - fit.lam) <= 0.01


def test_64_3():
    r = fit_ewma_lambda(R, min_n=10)
    assert r.at_bound is True and r.bound == "lower" and abs(r.lam - 0.05) <= 1e-6 and r.recommendation == "I_MR"


def test_64_4():
    rng = np.random.default_rng(644)
    x = np.zeros(300)
    for i in range(1, 300):
        x[i] = 0.8 * x[i - 1] + rng.normal()
    assert fit_ewma_lambda(x).lam > 0.2


def test_64_5():
    r = pred(R, 0.2, z0=13.5, min_n=10)
    assert len(r.error) == len(R)
    assert all(abs(e - (x - f)) <= 1e-12 for e, x, f in zip(r.error, R, r.forecast))
