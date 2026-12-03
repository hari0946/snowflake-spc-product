"""Quality gates for item [142] Pearson correlation."""
import math

import numpy as np
from scipy import stats

from app.spc.inference import pearson_correlation as pc

X = np.arange(1, 9, dtype=float)
Y = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1])


def test_142_1():
    sxx, sxy, syy = ((X - X.mean()) ** 2).sum(), ((X - X.mean()) * (Y - Y.mean())).sum(), ((Y - Y.mean()) ** 2).sum()
    assert abs(sxx - 42) <= 1e-9 and abs(sxy - 83.9) <= 1e-9 and abs(syy - 167.795) <= 1e-9
    r = pc(X, Y)
    assert abs(r["r"] - 0.9994) <= 1e-4 and abs(r["t"] - 71.86) <= 1e-2 and r["df"] == 6 and r["p_value"] < 1e-4
    assert abs(math.tanh(math.atanh(0.9994) - stats.norm.ppf(0.975) / math.sqrt(5)) - 0.9965) <= 1e-4     # the gate's figure comes from the rounded r 0.9994
    assert abs(r["ci_lower"] - 0.9965) <= 2e-4 and abs(r["ci_upper"] - 0.9999) <= 1e-4


def test_142_2():
    ref = stats.pearsonr(X, Y)
    r = pc(X, Y)
    assert abs(r["r"] - ref.statistic) <= 1e-12 and abs(r["p_value"] - ref.pvalue) <= 1e-12 and abs(r["r"] - np.corrcoef(X, Y)[0, 1]) <= 1e-12


def test_142_3():
    rng = np.random.default_rng(1423)
    x, y = rng.normal(0, 1, 30), rng.normal(0, 1, 30)
    r = pc(x, y)["r"]
    assert abs(pc(3 * x + 7, y)["r"] - r) <= 1e-12 and abs(pc(x, 0.2 * y - 5)["r"] - r) <= 1e-12 and abs(pc(-2 * x, y)["r"] + r) <= 1e-12


def test_142_4():
    r = pc(X, Y)
    n, rr = 8, r["r"]
    h = stats.norm.ppf(0.975) / math.sqrt(n - 3)
    assert abs(r["ci_lower"] - math.tanh(math.atanh(rr) - h)) <= 1e-12 and abs(r["ci_upper"] - math.tanh(math.atanh(rr) + h)) <= 1e-12


def test_142_5():
    rng = np.random.default_rng(1425)
    rs, ps = [], []
    for _ in range(2000):
        out = pc(rng.normal(0, 1, 30), rng.normal(0, 1, 30))
        rs.append(out["r"]); ps.append(out["p_value"])
    assert abs(np.mean(rs)) < 0.02 and np.mean(np.abs(rs)) < 0.25
    assert 0.04 <= np.mean(np.array(ps) < 0.05) <= 0.06 and abs(np.mean(ps) - 0.5) < 0.03
