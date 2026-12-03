"""Quality gates for item [128] Mann-Kendall trend test."""
import itertools
import math

import numpy as np
from scipy import stats

from app.spc.distribution_checks import mann_kendall_trend_test as mk

TR = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]
R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def _s(x):
    return int(sum(np.sign(b - a) for a, b in itertools.combinations(x, 2)))


def _var(x):
    n = len(x)
    _, t = np.unique(x, return_counts=True)
    return (n * (n - 1) * (2 * n + 5) - np.sum(t * (t - 1) * (2 * t + 5))) / 18


def test_128_1():
    r = mk(TR)
    assert r["s"] == 45 and abs(r["var_s"] - 125.0) <= 1e-4 and abs(r["z"] - 3.9355) <= 1e-4 and abs(r["p_value"] - 0.000083) <= 1e-6
    assert abs(r["tau"] - 1.0) <= 1e-4 and abs(r["sen_slope_per_reading"] - 0.15) <= 1e-4


def test_128_2():
    tau = stats.kendalltau(np.arange(10), TR).statistic
    assert abs(mk(TR)["tau"] - tau) <= 1e-12
    try:
        import pymannkendall as pmk
        o = pmk.original_test(TR)
        assert abs(o.z - mk(TR)["z"]) <= 1e-9 and abs(o.slope - mk(TR)["sen_slope_per_reading"]) <= 1e-9
    except ImportError:
        pass
    assert mk(TR)["s"] == _s(TR) and abs(mk(TR)["var_s"] - _var(TR)) <= 1e-9


def test_128_3():
    r = mk(R10)
    assert r["tie_corrected"] is True and abs(r["var_s"] - _var(R10)) <= 1e-9
    n = 10
    assert abs(_var(R10) - n * (n - 1) * (2 * n + 5) / 18) > 1.0                   # the uncorrected variance would differ


def test_128_4():
    rng = np.random.default_rng(1284)
    for _ in range(100):
        x = rng.normal(0, 1, 15)
        r = mk(x)
        s, v = r["s"], r["var_s"]
        z = (s - 1) / math.sqrt(v) if s > 0 else (s + 1) / math.sqrt(v) if s < 0 else 0.0
        assert abs(r["z"] - z) <= 1e-12
    assert mk([3.0, 2.0, 3.0, 2.0, 3.0, 2.0, 3.0, 2.0])["z"] is not None


def test_128_5():
    rng = np.random.default_rng(1285)
    x = rng.normal(5, 1, 20)
    a = mk(x)
    for f in (np.exp, lambda v: v ** 3 + 100, lambda v: 4 * v + 7):
        b = mk(f(x))
        assert b["s"] == a["s"] and abs(b["z"] - a["z"]) <= 1e-12 and abs(b["p_value"] - a["p_value"]) <= 1e-12
