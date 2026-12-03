"""Quality gates for item [132] Paired t-test."""
import numpy as np
from scipy import stats

from app.spc.inference import paired_t_test as pt

B, A = [12, 15, 11, 14, 13], [11, 13, 10, 13, 11]


def test_132_1():
    r = pt(B, A)
    d = np.array(B) - np.array(A)
    assert list(d) == [1, 2, 1, 1, 2] and abs(r["mean_diff"] - 1.4) <= 1e-4 and abs(r["s_diff"] - 0.5477) <= 1e-4
    assert abs(r["s_diff"] / np.sqrt(5) - 0.2449) <= 1e-4 and abs(r["t"] - 5.7155) <= 1e-4 and r["df"] == 4 and abs(r["p_value"] - 0.0046) <= 1e-4
    assert abs(r["ci_lower"] - 0.7199) <= 1e-4 and abs(r["ci_upper"] - 2.0801) <= 1e-4


def test_132_2():
    ref = stats.ttest_rel(B, A)
    assert abs(pt(B, A)["t"] - ref.statistic) <= 1e-12 and abs(pt(B, A)["p_value"] - ref.pvalue) <= 1e-12


def test_132_3():
    a, b = pt(B, A), pt(A, B)
    assert abs(a["t"] + b["t"]) <= 1e-12 and abs(a["p_value"] - b["p_value"]) <= 1e-12 and a["direction"] == "a_minus_b"


def test_132_4():
    rng = np.random.default_rng(1324)
    x = rng.normal(0, 1, 15)
    y = x + rng.normal(0.5, 0.3, 15)
    ok, shuffled = pt(x, y), pt(x, rng.permutation(y))
    assert ok["p_value"] != shuffled["p_value"] and ok["t"] != shuffled["t"]


def test_132_5():
    r = pt([12, 15, None, 14, 13, 16], [11, 13, 10, np.nan, 11, 15])
    assert r["n_pairs"] == 4 and r["n_pairs_dropped"] == 2
    ref = pt([12, 15, 13, 16], [11, 13, 11, 15])
    assert abs(r["t"] - ref["t"]) <= 1e-12
