"""Quality gates for item [127] Runs test."""
import math

import numpy as np
from statsmodels.sandbox.stats.runs import runstest_1samp

from app.spc.distribution_checks import runs_test as rt

R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_127_1():
    r = rt(R10)
    assert r["n_above"] == 5 and r["n_below"] == 5 and r["runs"] == 9 and abs(r["expected_runs"] - 6.0) <= 1e-4
    assert abs(r["variance"] - 2.2222) <= 1e-4 and abs(math.sqrt(r["variance"]) - 1.4907) <= 1e-4 and abs(r["z"] - 2.0125) <= 1e-4
    assert abs(r["p_normal"] - 0.0442) <= 1e-4 and abs(r["p_one_sided"] - 10 / 252) <= 1e-4 and abs(10 / 252 - 0.0397) <= 1e-4


def test_127_2():
    rng = np.random.default_rng(1272)
    for _ in range(100):
        x = rng.normal(0, 1, 40)
        z, _ = runstest_1samp(x, cutoff="median", correction=False)
        assert abs(rt(x, min_n=10)["z"] - z) <= 1e-9


def test_127_3():
    def sides(n1, n2):
        return np.array([1.0] * n1 + [-1.0] * n2) * np.tile([1.0, 1.1], (n1 + n2) // 2 + 1)[: n1 + n2]
    small = np.r_[np.arange(20) + 100, np.arange(20)]            # n1 = n2 = 20
    big = np.r_[np.arange(21) + 100, np.arange(21)]               # n1 = n2 = 21
    assert rt(small, min_n=10)["p_method"] == "exact" and rt(big, min_n=10)["p_method"] == "normal"


def test_127_4():
    r = rt([1, 2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 4, 4], min_n=10)
    assert r["n_on_median"] >= 1 and r["n_above"] + r["n_below"] + r["n_on_median"] == 14


def test_127_5():
    alt = rt([1.0, 9.0] * 10, min_n=10)
    clus = rt([1.0] * 10 + [9.0] * 10, min_n=10)
    assert alt["runs"] == 20 and clus["runs"] == 2
