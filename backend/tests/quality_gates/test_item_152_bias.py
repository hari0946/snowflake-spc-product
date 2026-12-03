"""Quality gates for item [152] Bias."""
import math

import numpy as np
from scipy import stats

from app.spc import msa

X = [10.1, 10.3, 10.2, 10.0, 10.2, 10.3, 10.1, 10.2]


def test_152_1():
    r = msa.bias(X, 10.0, tolerance=2.0)
    assert abs(np.mean(X) - 10.175) <= 1e-9 and abs(r["bias"] - 0.1750) <= 1e-4 and abs(r["s"] - 0.1035) <= 1e-4
    assert abs(r["s"] / math.sqrt(8) - 0.03660) <= 1e-4 and abs(r["t"] - 4.7819) <= 1e-4 and r["df"] == 7 and abs(r["p_value"] - 0.0020) <= 1e-4
    assert abs(r["ci_lower"] - 0.0885) <= 1e-4 and abs(r["ci_upper"] - 0.2615) <= 1e-4


def test_152_2():
    ref = stats.ttest_1samp(X, 10.0)
    r = msa.bias(X, 10.0)
    assert abs(r["t"] - ref.statistic) <= 1e-12 and abs(r["p_value"] - ref.pvalue) <= 1e-12


def test_152_3():
    rng = np.random.default_rng(1523)
    for _ in range(500):
        x = rng.normal(10 + rng.normal(0, 0.1), 0.1, int(rng.integers(4, 20)))
        r = msa.bias(x, 10.0)
        assert (not (r["ci_lower"] <= 0 <= r["ci_upper"])) == (r["p_value"] < 0.05)


def test_152_4():
    r = msa.bias([9.9, 9.8, 9.85, 9.95], 10.0)
    assert r["bias"] < 0 and r["t"] < 0


def test_152_5():
    r = msa.bias(X, 10.0, tolerance=2.0)
    assert abs(r["pct_bias_tolerance"] - 100 * 0.175 / 2.0) <= 1e-9
