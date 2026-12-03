"""Quality gates for item [140] Tests for proportions."""
import math

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest

from app.spc.inference import tests_for_proportions as tpr


def test_140_1():
    r = tpr("one", 12, 100, p0=0.05)
    assert abs(math.sqrt(0.05 * 0.95 / 100) - 0.021794) <= 1e-6 and abs(r["z"] - 3.2118) <= 1e-4
    assert abs(2 * stats.norm.sf(r["z"]) - 0.0013) <= 1e-4 and 100 * 0.05 < 10
    assert r["method"] == "exact_binomial" and abs(r["p_value"] - stats.binomtest(12, 100, 0.05).pvalue) <= 1e-12
    t = tpr("two", 12, 100, 5, 100)
    assert abs(t["p_pooled"] - 0.085) <= 1e-12 and abs(t["z"] - 0.07 / math.sqrt(0.085 * 0.915 * 0.02)) <= 1e-9 and abs(t["z"] - 1.7749) <= 1e-4
    assert abs(t["p_value"] - 0.0759) <= 1e-4


def test_140_2():
    assert abs(tpr("one", 12, 100, p0=0.05)["p_value"] - stats.binomtest(12, 100, 0.05).pvalue) <= 1e-12
    z, p = proportions_ztest([12, 5], [100, 100])
    t = tpr("two", 12, 100, 5, 100)
    assert abs(t["z"] - z) <= 1e-9 and abs(t["p_value"] - p) <= 1e-9


def test_140_3():
    assert tpr("one", 12, 99, p0=0.1)["method"] == "exact_binomial"          # n p0 = 9.9 < 10
    assert tpr("one", 12, 101, p0=0.1)["method"] == "z"                      # n p0 = 10.1
    assert tpr("one", 12, 101, p0=0.9)["method"] == "z"                      # n (1 - p0) = 10.1
    assert tpr("one", 90, 99, p0=0.9)["method"] == "exact_binomial"


def test_140_4():
    a, b = tpr("two", 12, 100, 5, 100), tpr("two", 5, 100, 12, 100)
    assert abs(a["z"] + b["z"]) <= 1e-12 and abs(a["p_value"] - b["p_value"]) <= 1e-12


def test_140_5():
    rng = np.random.default_rng(1405)
    rej1 = np.mean([tpr("one", int(rng.binomial(200, 0.3)), 200, p0=0.3)["reject"] for _ in range(3000)])
    rej2 = np.mean([tpr("two", int(rng.binomial(200, 0.3)), 200, int(rng.binomial(200, 0.3)), 200)["reject"] for _ in range(3000)])
    assert 0.03 <= rej1 <= 0.07 and 0.03 <= rej2 <= 0.07
