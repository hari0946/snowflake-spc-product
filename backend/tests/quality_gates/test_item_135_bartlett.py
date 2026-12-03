"""Quality gates for item [135] Bartlett's test."""
import numpy as np
from scipy import stats

from app.spc.inference import bartlett_s_test as bt

A, B = [12, 13, 12, 13, 12], [8, 16, 10, 15, 11]


def test_135_1():
    r = bt({"a": A, "b": B})
    v = [g["variance"] for g in r["groups"]]
    assert abs(v[0] - 0.3) <= 1e-9 and abs(v[1] - 11.5) <= 1e-9 and abs(r["pooled_variance"] - 5.9) <= 1e-9
    num = 8 * np.log(5.9) - 4 * np.log(0.3) - 4 * np.log(11.5)
    assert abs(num - 9.2462) <= 1e-3
    c = 1 + (1 / 3) * (1 / 4 + 1 / 4 - 1 / 8)
    assert abs(r["correction_c"] - c) <= 1e-12 and abs(r["chi2"] - num / c) <= 1e-9 and abs(r["p_value"] - stats.chi2.sf(num / c, 1)) <= 1e-12


def test_135_2():
    ref = stats.bartlett(np.array(A, float), np.array(B, float))   # integer lists crash this scipy build
    r = bt({"a": A, "b": B})
    assert abs(r["chi2"] - ref.statistic) <= 1e-9 and abs(r["p_value"] - ref.pvalue) <= 1e-9


def test_135_3():
    x = np.random.default_rng(1353).normal(0, 1, 6)
    y = x * 1.0 + 0.0
    assert abs(bt({"a": x, "b": y + 5})["chi2"]) <= 1e-9


def test_135_4():
    rng = np.random.default_rng(1354)
    cs = []
    for n in (3, 5, 20, 200):
        cs.append(bt({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n), "c": rng.normal(0, 1, n)})["correction_c"])
    assert all(c > 1 for c in cs) and cs == sorted(cs, reverse=True) and cs[-1] < 1.01


def test_135_5():
    rng = np.random.default_rng(1355)
    ok = np.mean([bt({"a": rng.normal(0, 1, 15), "b": rng.normal(0, 1, 15), "c": rng.normal(0, 1, 15)})["reject"] for _ in range(3000)])
    heavy = np.mean([bt({"a": rng.standard_t(3, 15), "b": rng.standard_t(3, 15), "c": rng.standard_t(3, 15)})["reject"] for _ in range(3000)])
    assert 0.03 <= ok <= 0.07 and heavy > 2 * ok
