"""Quality gates for item [134] Levene's test."""
import numpy as np
from scipy import stats

from app.spc.inference import levene_s_test as lev, one_way_anova

A, B = [12, 13, 12, 13, 12], [8, 16, 10, 15, 11]


def test_134_1():
    za, zb = np.abs(np.array(A) - 12), np.abs(np.array(B) - 11)
    assert list(za) == [0, 1, 0, 1, 0] and list(zb) == [3, 5, 1, 4, 0] and abs(za.mean() - 0.4) <= 1e-12 and abs(zb.mean() - 2.6) <= 1e-12
    allz = np.r_[za, zb]
    ssb = 5 * (0.4 - 1.5) ** 2 + 5 * (2.6 - 1.5) ** 2
    ssw = ((za - 0.4) ** 2).sum() + ((zb - 2.6) ** 2).sum()
    assert abs(allz.mean() - 1.5) <= 1e-12 and abs(ssb - 12.1) <= 1e-9 and abs(ssw - 18.4) <= 1e-9
    r = lev({"a": A, "b": B})
    assert abs(r["w"] - (ssb / 1) / (ssw / 8)) <= 1e-9 and abs(r["w"] - 5.2609) <= 1e-3


def test_134_2():
    ref = stats.levene(A, B, center="median")
    r = lev({"a": A, "b": B})
    assert abs(r["w"] - ref.statistic) <= 1e-12 and abs(r["p_value"] - ref.pvalue) <= 1e-12


def test_134_3():
    assert lev({"a": A, "b": B})["center"] == "median"
    m = lev({"a": A, "b": B}, center="mean")
    assert m["center"] == "mean" and abs(m["w"] - stats.levene(A, B, center="mean").statistic) <= 1e-12


def test_134_4():
    rng = np.random.default_rng(1344)
    rej = np.mean([lev({"a": rng.normal(0, 1, 20), "b": rng.normal(0, 1, 20)})["reject"] for _ in range(3000)])
    assert 0.03 <= rej <= 0.07


def test_134_5():
    rng = np.random.default_rng(1345)
    g = {"a": rng.normal(0, 1, 9), "b": rng.normal(0, 2, 11), "c": rng.normal(0, 3, 8)}
    z = {k: np.abs(v - np.median(v)) for k, v in g.items()}
    assert abs(lev(g)["w"] - one_way_anova(z)["f"]) <= 1e-9
