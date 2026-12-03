"""Quality gates for item [145] Multiple regression."""
import numpy as np
import pytest
import statsmodels.api as sm

from app.spc.inference import multiple_regression as mr

X1 = np.arange(1, 9, dtype=float)
X2 = np.array([2, 1, 4, 3, 6, 5, 8, 7], dtype=float)
Y = np.array([4.6, 5.3, 8.65, 9.4, 12.7, 13.35, 16.55, 17.45])        # the y of gate 145.1


def test_145_1():
    assert abs(np.corrcoef(X1, X2)[0, 1] - 0.9048) <= 1e-3


def test_145_1_expected_values():
    r = mr(np.c_[X1, X2], Y)
    assert np.allclose([c["estimate"] for c in r["coefficients"]], [1.9663, 1.3788, 0.6288], atol=1e-3)
    assert abs(r["r_squared"] - 0.99986) <= 1e-3 and abs(r["adj_r_squared"] - 0.99980) <= 1e-3


def test_145_2():
    r = mr(np.c_[X1, X2], Y)
    m = sm.OLS(Y, sm.add_constant(np.c_[X1, X2])).fit()
    assert np.allclose([c["estimate"] for c in r["coefficients"]], m.params, atol=1e-9)
    assert abs(r["r_squared"] - m.rsquared) <= 1e-12 and abs(r["adj_r_squared"] - m.rsquared_adj) <= 1e-12
    beta = np.linalg.lstsq(np.c_[np.ones(8), X1, X2], Y, rcond=None)[0]
    assert np.allclose([c["estimate"] for c in r["coefficients"]], beta, atol=1e-9)


def test_145_3():
    rng = np.random.default_rng(1453)
    X = rng.normal(0, 1, (30, 3))
    y = X @ [1.0, -2.0, 0.5] + rng.normal(0, 1, 30)
    r = mr(X, y)
    n, p = 30, 3
    assert abs(r["adj_r_squared"] - (1 - (1 - r["r_squared"]) * (n - 1) / (n - p - 1))) <= 1e-12


def test_145_4():
    rng = np.random.default_rng(1454)
    X = rng.normal(0, 1, (30, 2))
    y = X @ [1.0, 2.0] + rng.normal(0, 0.5, 30)
    a = mr(X, y)
    X2 = X.copy()
    X2[:, 0] *= 1000
    b = mr(X2, y)
    assert abs(b["coefficients"][1]["estimate"] * 1000 - a["coefficients"][1]["estimate"]) <= 1e-9
    pa = np.c_[np.ones(30), X] @ [c["estimate"] for c in a["coefficients"]]
    pb = np.c_[np.ones(30), X2] @ [c["estimate"] for c in b["coefficients"]]
    assert np.allclose(pa, pb, atol=1e-8)


def test_145_5():
    rng = np.random.default_rng(1455)
    X = rng.normal(0, 1, (40, 3))
    X[:, 2] = 0.8 * X[:, 0] + 0.3 * rng.normal(0, 1, 40)
    r = mr(X, rng.normal(0, 1, 40))
    for j in range(3):
        others = np.delete(X, j, axis=1)
        beta = np.linalg.lstsq(np.c_[np.ones(40), others], X[:, j], rcond=None)[0]
        res = X[:, j] - np.c_[np.ones(40), others] @ beta
        r2 = 1 - (res @ res) / ((X[:, j] - X[:, j].mean()) ** 2).sum()
        assert abs(r["coefficients"][j + 1]["vif"] - 1 / (1 - r2)) <= 1e-9
