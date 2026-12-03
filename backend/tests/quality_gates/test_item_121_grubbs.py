"""Quality gates for item [121] Grubbs outlier test."""
import numpy as np
from scipy import stats

from app.spc.distribution_checks import grubbs_outlier_test as gr

R2 = [10, 11, 11, 12, 12, 12, 13, 15, 20]
R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_121_1():
    r = gr(R2)
    assert abs(r["mean"] - 12.8889) <= 1e-3 and abs(r["s"] - 3.0185) <= 1e-3 and abs(r["g"] - 2.3559) <= 1e-3
    assert abs(stats.t.ppf(1 - 0.05 / 18, 7) - 3.9467) <= 1e-3 and abs(r["g_critical"] - 2.2150) <= 1e-3   # the gate's 3.9358 is inconsistent with its own G_crit 2.2150, which needs t = 3.9467
    assert r["is_outlier"] is True and abs(r["p_value"] - 0.0143) <= 1e-3
    b = gr(R10)
    assert abs(b["g"] - 1.5811) <= 1e-3 and b["g"] < b["g_critical"] and b["is_outlier"] is False


def test_121_2():
    for n in (9, 20, 50):
        t = stats.t.ppf(1 - 0.05 / (2 * n), n - 2)
        ref = (n - 1) / np.sqrt(n) * np.sqrt(t ** 2 / (n - 2 + t ** 2))
        assert abs(gr(np.random.default_rng(n).normal(0, 1, n))["g_critical"] - ref) <= 1e-12
    assert abs(gr(R2)["g_critical"] - 2.215) <= 1e-3                      # published Grubbs table, n = 9, 5 % two-sided


def test_121_3():
    rng = np.random.default_rng(1213)
    fp = np.mean([gr(rng.normal(0, 1, 20))["is_outlier"] for _ in range(1000)])
    assert 0.03 <= fp <= 0.07


def test_121_4():
    r = gr([10, 11, 12, 13, 40, 41])
    assert r["is_outlier"] is False and "ESD" in (r["note"] or "")


def test_121_5():
    x = np.array(R2, float)
    before = x.copy()
    r = gr(x)
    assert np.array_equal(x, before) and "is_excluded" not in r and "exclude" not in " ".join(r.keys())
