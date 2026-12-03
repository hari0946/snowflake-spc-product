"""Quality gates for item [143] Spearman correlation."""
import math

import numpy as np
from scipy import stats

from app.spc.inference import spearman_correlation as sp

X = np.arange(1, 9, dtype=float)
Y = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1])


def test_143_1():
    r = sp(X, Y)
    assert abs(r["rho"] - 1.0) <= 1e-4 and abs(r["p_value"] - 2 / math.factorial(8)) <= 1e-9 and abs(2 / math.factorial(8) - 0.0000496) <= 1e-7
    t = sp([1, 2, 3, 4], [1, 2, 2, 3])
    ranks_y = stats.rankdata([1, 2, 2, 3])
    assert abs(t["rho"] - np.corrcoef([1, 2, 3, 4], ranks_y)[0, 1]) <= 1e-12 and abs(t["rho"] - 0.9487) <= 1e-4


def test_143_2():
    rng = np.random.default_rng(1432)
    for _ in range(100):
        a, b = rng.normal(0, 1, 20), rng.normal(0, 1, 20)
        ref = stats.spearmanr(a, b)
        r = sp(a, b)
        assert abs(r["rho"] - ref.statistic) <= 1e-12 and abs(r["p_value"] - ref.pvalue) <= 1e-9
    assert abs(sp([1, 2, 3, 4], [1, 2, 2, 3])["rho"] - stats.spearmanr([1, 2, 3, 4], [1, 2, 2, 3]).statistic) <= 1e-12


def test_143_3():
    x, y = [1, 2, 3, 4], [1, 2, 2, 3]
    d = stats.rankdata(x) - stats.rankdata(y)
    shortcut = 1 - 6 * (d ** 2).sum() / (4 * (16 - 1))
    assert abs(sp(x, y)["rho"] - shortcut) > 1e-4 and abs(shortcut - 0.95) <= 1e-12            # the shortcut formula would give 0.95


def test_143_4():
    rng = np.random.default_rng(1434)
    a, b = rng.normal(0, 1, 25), rng.normal(0, 1, 25)
    r = sp(a, b)["rho"]
    for f in (np.exp, lambda v: v ** 3, lambda v: 5 * v + 2):
        assert abs(sp(f(a), b)["rho"] - r) <= 1e-12


def test_143_5():
    rng = np.random.default_rng(1435)
    a, b = rng.normal(0, 1, 7), rng.normal(0, 1, 7)
    r = sp(a, b)
    assert r["p_method"] == "exact"
    ref = stats.permutation_test((a,), lambda x: stats.spearmanr(x, b).statistic, permutation_type="pairings", n_resamples=np.inf,
                                 alternative="two-sided")
    assert abs(r["p_value"] - ref.pvalue) <= 1e-9
