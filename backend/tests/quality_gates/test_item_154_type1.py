"""Quality gates for item [154] Type 1 gauge study."""
import numpy as np

from app.spc import msa

X = [10.1, 10.3, 10.2, 10.0, 10.2, 10.3, 10.1, 10.2]


def _data(mean, s, n=8, seed=1):
    z = np.random.default_rng(seed).normal(size=n)
    z = (z - z.mean()) / z.std(ddof=1)
    return mean + s * z


def test_154_1():
    r = msa.type_1_gauge_study(X, 10.0, 2.0)
    assert abs(r["mean"] - 10.175) <= 1e-9 and abs(r["s"] - 0.1035) <= 1e-4 and abs(r["cg"] - 0.6441) <= 1e-4 and abs(r["cgk"] - 0.0805) <= 1e-4 and r["pass_"] is False
    r4 = msa.type_1_gauge_study(X, 10.0, 2.0, l_sigma=4.0)
    assert abs(r4["cg"] - 0.9661) <= 1e-4 and abs(r4["cgk"] - 0.1208) <= 1e-4


def test_154_2():
    r = msa.type_1_gauge_study(X, 10.0, 2.0)
    s, bias_ = r["s"], abs(r["mean"] - 10.0)
    assert abs(r["cg"] - (20 / 100 * 2.0) / (6 * s)) <= 1e-12 and abs(r["cgk"] - (20 / 200 * 2.0 - bias_) / (3 * s)) <= 1e-12


def test_154_3():
    s_pass, s_fail = 0.4 / (6 * 1.33), 0.4 / (6 * 1.3299)
    ok = msa.type_1_gauge_study(_data(10.0, s_pass), 10.0, 2.0)
    bad = msa.type_1_gauge_study(_data(10.0, s_fail), 10.0, 2.0)
    assert abs(ok["cg"] - 1.33) <= 1e-9 and ok["pass_"] is True
    assert abs(bad["cg"] - 1.3299) <= 1e-9 and bad["pass_"] is False


def test_154_4():
    a = msa.type_1_gauge_study(_data(10.1, 0.05), 10.0, 2.0)
    b = msa.type_1_gauge_study(_data(9.9, 0.05), 10.0, 2.0)
    assert abs(a["cgk"] - b["cgk"]) <= 1e-9


def test_154_5():
    r = msa.type_1_gauge_study(_data(10.25, 0.1035), 10.0, 2.0)
    assert abs(r["cgk"] - (0.2 - 0.25) / (3 * 0.1035)) <= 1e-9 and r["cgk"] < 0 and r["pass_"] is False
