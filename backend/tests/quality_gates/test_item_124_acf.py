"""Quality gates for item [124] Autocorrelation function."""
import math

import numpy as np
from statsmodels.tsa.stattools import acf

from app.spc.distribution_checks import _acf, autocorrelation_function as af

TR = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]


def test_124_1():
    x = np.array(TR)
    d = x - x.mean()
    assert abs(x.mean() - 5.64) <= 1e-4 and abs((d ** 2).sum() - 1.7240) <= 1e-4 and abs((d[:-1] * d[1:]).sum() - 1.1964) <= 1e-4
    r = _acf(x, 3)
    assert abs(r[0] - 0.6940) <= 1e-4 and abs(r[1] - 0.4146) <= 1e-4 and abs(r[2] - 0.1608) <= 1e-4
    out = af(TR, min_n=10)
    assert abs(out["bound_95"] - 0.6198) <= 1e-4 and abs(1.96 / math.sqrt(10) - 0.6198) <= 1e-4
    assert abs(out["lags"][0]["r"] - 0.6940) <= 1e-4 and abs(out["lags"][1]["r"] - 0.4146) <= 1e-4


def test_124_2():
    ref = acf(TR, nlags=3, fft=False)
    assert np.allclose(_acf(np.array(TR), 3), ref[1:], atol=1e-12)
    rng = np.random.default_rng(1242)
    x = rng.normal(0, 1, 100)
    assert np.allclose(_acf(x, 10), acf(x, nlags=10, fft=False)[1:], atol=1e-12)


def test_124_3():
    rng = np.random.default_rng(1243)
    outside, total = 0, 0
    for _ in range(200):
        out = af(rng.normal(0, 1, 100), min_n=30)
        outside += sum(abs(l["r"]) > out["bound_95"] for l in out["lags"])
        total += len(out["lags"])
    assert 0.03 <= outside / total <= 0.08


def test_124_4():
    rng = np.random.default_rng(1244)
    x = rng.normal(0, 1, 60)
    assert abs(acf(x, nlags=1, fft=False)[0] - 1) <= 1e-12                 # r0 = 1
    assert all(abs(v) <= 1 + 1e-12 for v in _acf(x, 15))


def test_124_5():
    rng = np.random.default_rng(1245)
    for n in (10, 40, 100, 200, 1000):
        assert len(af(rng.normal(0, 1, n), min_n=10)["lags"]) == min(20, n // 4)
