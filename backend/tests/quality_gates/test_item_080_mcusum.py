"""Quality gates for item [80] MCUSUM (Crosier)."""
import numpy as np

from app.spc.charts_time_weighted import tabular_cusum
from app.spc.multivariate import mcusum_crosier
import pandas as pd

SIG = np.array([[1.0, 0.5], [0.5, 1.0]])
X = np.array([[1.0, 0.8], [1.2, 0.9], [1.1, 1.0]])


def test_80_1():
    r = mcusum_crosier(X, [0.0, 0.0], SIG, 0.5, 200)
    assert abs(r.c[0] - 1.0583) <= 1e-3 and np.allclose(r.s[0], [0.5275, 0.4220], atol=1e-3) and abs(r.y[0] - 0.5583) <= 1e-3
    assert abs(r.c[1] - 1.8068) <= 1e-3 and np.allclose(r.s[1], [1.2495, 0.9562], atol=1e-3) and abs(r.y[1] - 1.3068) <= 1e-3
    assert abs(r.c[2] - 2.5168) <= 1e-3 and abs(r.y[2] - 2.0168) <= 1e-3


def test_80_2():
    rng = np.random.default_rng(802)
    r = mcusum_crosier(rng.multivariate_normal([0.3, 0.2], SIG, 300), [0.0, 0.0], SIG, 0.5, 200, h=1e9)
    assert np.allclose(r.y, np.maximum(0, r.c - 0.5), atol=1e-12)


def test_80_3():
    r = mcusum_crosier(np.array([[0.1, 0.1], [0.2, -0.1]]), [0.0, 0.0], SIG, 0.5, 200)
    assert np.all(r.c <= 0.5) and np.all(r.s == 0.0)


def test_80_4():
    rng = np.random.default_rng(804)
    x = rng.normal(0.4, 1.0, 200)
    r = mcusum_crosier(x.reshape(-1, 1), [0.0], np.array([[1.0]]), 0.5, 200, h=1e9)
    s, ref = 0.0, []
    for v in x:                                         # the univariate Crosier recursion with the same k
        c = abs(s + v)
        s = 0.0 if c <= 0.5 else (s + v) * (1 - 0.5 / c)
        ref.append(s)
    assert np.allclose(r.s[:, 0], ref, atol=1e-12)
    up = rng.normal(2.0, 0.3, 50)                       # a clear upward shift: Crosier's statistic equals the tabular C+
    t = pd.date_range("2026-01-01", periods=50, freq="h")
    c = tabular_cusum(up, t, 0.0, 1.0, 0.5, 1e9)
    r2 = mcusum_crosier(up.reshape(-1, 1), [0.0], np.array([[1.0]]), 0.5, 200, h=1e9)
    assert np.allclose(r2.y, c.c_plus, atol=1e-9)


def test_80_5():
    rng = np.random.default_rng(805)
    runs = []
    for _ in range(300):
        x = rng.multivariate_normal([0, 0], SIG, 1200)
        sig = np.flatnonzero(mcusum_crosier(x, [0.0, 0.0], SIG, 0.5, 200).signal)
        runs.append(sig[0] + 1 if len(sig) else 1200)
    assert 170 <= np.mean(runs) <= 235
