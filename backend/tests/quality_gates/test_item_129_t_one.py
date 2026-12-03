"""Quality gates for item [129] One-sample t-test."""
import numpy as np
from scipy import stats

from app.spc.inference import one_sample_t_test as t1

R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_129_1():
    r = t1(R10, 12.0)
    assert abs(r["s"] / np.sqrt(10) - 0.5) <= 1e-4 and abs(r["t"] - 3.0) <= 1e-4 and r["df"] == 9 and abs(r["p_value"] - 0.0150) <= 1e-4
    assert abs(r["ci_lower"] - 12.3689) <= 1e-4 and abs(r["ci_upper"] - 14.6311) <= 1e-4 and abs(r["effect_size_d"] - 0.9487) <= 1e-4
    z = t1(R10, 13.5)
    assert abs(z["t"]) <= 1e-9 and abs(z["p_value"] - 1.0) <= 1e-9


def test_129_2():
    ref = stats.ttest_1samp(R10, 12.0)
    r = t1(R10, 12.0)
    assert abs(r["t"] - ref.statistic) <= 1e-12 and abs(r["p_value"] - ref.pvalue) <= 1e-12


def test_129_3():
    two = t1(R10, 12.0)["p_value"]
    for alt, ok in (("greater", True), ("less", False)):
        p = t1(R10, 12.0, alternative=alt)["p_value"]
        assert abs(p - (two / 2 if ok else 1 - two / 2)) <= 1e-12
    assert abs(t1(R10, 12.0, alternative="greater")["p_value"] - stats.ttest_1samp(R10, 12.0, alternative="greater").pvalue) <= 1e-12


def test_129_4():
    rng = np.random.default_rng(1294)
    for _ in range(1000):
        x = rng.normal(0, 1, int(rng.integers(3, 30)))
        mu0 = float(rng.normal(0, 0.7))
        r = t1(x, mu0)
        assert (not (r["ci_lower"] <= mu0 <= r["ci_upper"])) == (r["p_value"] < 0.05)


def test_129_5():
    rng = np.random.default_rng(1295)
    rej = np.mean([t1(rng.normal(5.0, 1, 20), 5.0)["reject"] for _ in range(4000)])
    assert 0.04 <= rej <= 0.06
