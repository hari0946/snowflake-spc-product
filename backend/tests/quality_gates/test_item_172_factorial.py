"""Quality gates for item [172] Factorial effects."""
import numpy as np
import statsmodels.api as sm
from scipy import stats

from app.spc.supporting import factorial_effects as fe

L = [[-1, -1], [1, -1], [-1, 1], [1, 1]]
Y = [[10], [14], [11], [17]]


def _eff(r):
    return {e["term"]: e for e in r["effects"]}


def test_172_1():
    e = _eff(fe(L, Y))
    assert e["A"]["effect"] == 5.0 and e["B"]["effect"] == 2.0 and e["AB"]["effect"] == 1.0
    assert 0.5 * ((17 + 10) - (14 + 11)) == 1.0


def test_172_2():
    rng = np.random.default_rng(1722)
    y = rng.normal(10, 2, 4)
    a, b = np.array(L)[:, 0], np.array(L)[:, 1]
    X = sm.add_constant(np.c_[a, b, a * b])
    beta = sm.OLS(y, X).fit().params
    e = _eff(fe(L, [[v] for v in y]))
    assert abs(beta[1] - e["A"]["effect"] / 2) <= 1e-12 and abs(beta[2] - e["B"]["effect"] / 2) <= 1e-12 and abs(beta[3] - e["AB"]["effect"] / 2) <= 1e-12


def test_172_3():
    M = np.array([[1, 1, 1, 1]] * 1, dtype=float)
    cols = {"A": np.array(L)[:, 0], "B": np.array(L)[:, 1], "AB": np.array(L)[:, 0] * np.array(L)[:, 1], "I": np.ones(4)}
    names = list(cols)
    for i in range(4):
        for j in range(i + 1, 4):
            assert cols[names[i]] @ cols[names[j]] == 0


def test_172_4():
    rng = np.random.default_rng(1724)
    ys = [list(m + rng.normal(0, 0.5, 3)) for m in (10, 14, 11, 17)]
    r = fe(L, ys)
    s2 = np.mean([np.var(y, ddof=1) for y in ys])
    assert r["replicates"] == 3 and abs(r["error_variance"] - s2) <= 1e-12 and r["error_df"] == 8
    se = np.sqrt(4 * s2 / 12)
    a = _eff(r)["A"]
    assert abs(a["std_error"] - se) <= 1e-12 and abs(a["t"] - a["effect"] / se) <= 1e-12 and abs(a["p_value"] - 2 * stats.t.sf(abs(a["t"]), 8)) <= 1e-12 and a["method"] == "replicate_t"
    un = fe(L, Y)
    assert all(x["method"] == "lenth" for x in un["effects"])


def test_172_5():
    flipped = [[-v for v in row] for row in L]
    a, b = _eff(fe(L, Y)), _eff(fe(flipped, Y))
    assert b["A"]["effect"] == -a["A"]["effect"] and b["B"]["effect"] == -a["B"]["effect"] and b["AB"]["effect"] == a["AB"]["effect"]
