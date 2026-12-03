"""Quality gates for item [131] Welch t-test."""
import numpy as np
from scipy import stats

from app.spc.inference import welch_t_test as tw

G1, G2 = [15, 14, 16, 13, 17], [11, 13, 12, 14, 10]


def test_131_1():
    r = tw(G1, G2)
    assert r["mean1"] == 15 and r["mean2"] == 12 and abs(r["s1"] ** 2 / 5 - 0.5) <= 1e-12 and abs(r["s2"] ** 2 / 5 - 0.5) <= 1e-12
    assert abs(r["t"] - 3.0) <= 1e-4 and abs(r["df"] - 8.0) <= 1e-4 and abs(r["p_value"] - 0.0171) <= 1e-4
    u = tw([20, 22, 25, 30, 41, 18], [19, 19.5, 20, 20.5, 21])
    ref = stats.ttest_ind([20, 22, 25, 30, 41, 18], [19, 19.5, 20, 20.5, 21], equal_var=False)
    assert abs(u["t"] - ref.statistic) <= 1e-9 and abs(u["p_value"] - ref.pvalue) <= 1e-9


def test_131_2():
    rng = np.random.default_rng(1312)
    for _ in range(100):
        a, b = rng.normal(0, 1, int(rng.integers(3, 20))), rng.normal(0.3, 3, int(rng.integers(3, 20)))
        ref = stats.ttest_ind(a, b, equal_var=False)
        r = tw(a, b)
        assert abs(r["t"] - ref.statistic) <= 1e-9 and abs(r["p_value"] - ref.pvalue) <= 1e-9 and abs(r["df"] - ref.df) <= 1e-9


def test_131_3():
    rng = np.random.default_rng(1313)
    a, b = rng.normal(0, 1, 8), rng.normal(0, 3, 12)
    r = tw(a, b)
    assert r["df"] != round(r["df"])
    assert abs(r["p_value"] - 2 * stats.t.sf(abs(r["t"]), r["df"])) <= 1e-12                     # p from the non-integer df
    assert abs(r["p_value"] - 2 * stats.t.sf(abs(r["t"]), round(r["df"]))) > 1e-9


def test_131_4():
    rng = np.random.default_rng(1314)
    for _ in range(200):
        n1, n2 = int(rng.integers(3, 20)), int(rng.integers(3, 20))
        r = tw(rng.normal(0, 1, n1), rng.normal(0, rng.uniform(0.2, 5), n2))
        assert min(n1, n2) - 1 - 1e-9 <= r["df"] <= n1 + n2 - 2 + 1e-9


def test_131_5():
    rng = np.random.default_rng(1315)
    rej = np.mean([tw(rng.normal(0, 1, 10), rng.normal(0, 4, 25))["reject"] for _ in range(4000)])
    assert 0.04 <= rej <= 0.06
