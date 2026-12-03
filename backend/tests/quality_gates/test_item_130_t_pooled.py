"""Quality gates for item [130] Two-sample t-test (pooled)."""
import numpy as np
from scipy import stats

from app.spc.inference import two_sample_t_test_pooled as tp, welch_t_test as tw

G1, G2 = [15, 14, 16, 13, 17], [11, 13, 12, 14, 10]


def test_130_1():
    r = tp(G1, G2)
    assert r["mean1"] == 15 and r["mean2"] == 12 and abs(r["s_pooled"] - 1.5811) <= 1e-4
    assert abs(r["t"] - 3.0) <= 1e-4 and r["df"] == 8 and abs(r["p_value"] - 0.0171) <= 1e-4


def test_130_2():
    ref = stats.ttest_ind(G1, G2, equal_var=True)
    r = tp(G1, G2)
    assert abs(r["t"] - ref.statistic) <= 1e-12 and abs(r["p_value"] - ref.pvalue) <= 1e-12
    rng = np.random.default_rng(1302)
    a, b = rng.normal(0, 1, 12), rng.normal(0.5, 2, 9)
    assert abs(tp(a, b)["p_value"] - stats.ttest_ind(a, b, equal_var=True).pvalue) <= 1e-12


def test_130_3():
    a, b = tp(G1, G2), tw(G1, G2)
    assert abs(a["t"] - b["t"]) <= 1e-12 and abs(a["df"] - b["df"]) <= 1e-12 and abs(a["p_value"] - b["p_value"]) <= 1e-12


def test_130_4():
    a, b = tp(G1, G2), tp(G2, G1)
    assert abs(a["t"] + b["t"]) <= 1e-12 and abs(a["p_value"] - b["p_value"]) <= 1e-12


def test_130_5():
    rng = np.random.default_rng(1305)
    for _ in range(500):
        a, b = rng.normal(0, 1, int(rng.integers(3, 15))), rng.normal(rng.normal(0, 1), 1, int(rng.integers(3, 15)))
        r = tp(a, b)
        assert (not (r["ci_lower"] <= 0 <= r["ci_upper"])) == (r["p_value"] < 0.05)
