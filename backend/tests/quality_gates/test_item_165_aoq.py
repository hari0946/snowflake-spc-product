"""Quality gates for item [165] AOQ, AOQL, ATI."""
import numpy as np
from scipy import optimize, stats

from app.spc.supporting import aoq_aoql_ati as aoq


def test_165_1():
    r = aoq(1000, 50, 2, p=0.02)
    assert abs(r["pa"] - 0.9216) <= 1e-4 and abs(r["aoq"] - 0.017510) <= 1e-4 and abs(r["ati"] - 124.51) <= 1e-2
    assert abs(r["aoql"] - 0.02599) <= 1e-4 and abs(r["p_at_aoql"] - 0.0447) <= 1e-3
    z, o = aoq(1000, 50, 2, p=0.0), aoq(1000, 50, 2, p=1.0)
    assert z["aoq"] == 0 and z["ati"] == 50 and o["aoq"] == 0 and o["ati"] == 1000


def test_165_2():
    f = lambda p: -stats.binom.cdf(2, 50, p) * p * (1000 - 50) / 1000
    r = optimize.minimize_scalar(f, bounds=(0, 0.2), method="bounded", options={"xatol": 1e-12})
    grid = np.linspace(0, 1, 100001)
    brute = np.max(stats.binom.cdf(2, 50, grid) * grid * 0.95)
    out = aoq(1000, 50, 2)
    assert abs(out["aoql"] + r.fun) <= 1e-5 and abs(out["aoql"] - brute) <= 1e-5


def test_165_3():
    c = aoq(1000, 50, 2)["curve"]
    v = [pt["aoq"] for pt in c]
    k = int(np.argmax(v))
    assert 0 < k < len(v) - 1 and all(a <= b + 1e-12 for a, b in zip(v[:k], v[1 : k + 1])) and all(a >= b - 1e-12 for a, b in zip(v[k:], v[k + 1 :]))
    assert abs(v[k] - aoq(1000, 50, 2)["aoql"]) <= 5e-4


def test_165_4():
    for pt in aoq(1000, 50, 2)["curve"]:
        assert 50 - 1e-9 <= pt["ati"] <= 1000 + 1e-9


def test_165_5():
    a = aoq(1000, 50, 2, points=51)
    b = aoq(1000, 50, 2, points=10001)
    assert abs(a["aoql"] - b["aoql"]) <= 1e-9 and abs(a["p_at_aoql"] - b["p_at_aoql"]) <= 1e-6
