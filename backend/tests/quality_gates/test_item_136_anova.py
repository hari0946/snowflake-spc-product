"""Quality gates for item [136] One-way ANOVA."""
import numpy as np
from scipy import stats

from app.spc.inference import one_way_anova as an, two_sample_t_test_pooled as tp

SG = {"1": [12, 15, 11, 14, 13], "2": [16, 12, 14, 15, 13], "3": [11, 13, 12, 14, 10], "4": [15, 14, 16, 13, 17]}


def test_136_1():
    r = an(SG)
    assert [g["mean"] for g in r["groups"]] == [13, 14, 12, 15]
    assert abs(r["ssb"] - 25) <= 1e-4 and abs(r["msb"] - 8.3333) <= 1e-4 and abs(r["ssw"] - 40) <= 1e-4 and abs(r["msw"] - 2.5) <= 1e-4
    assert abs(r["f"] - 3.3333) <= 1e-4 and (r["df_between"], r["df_within"]) == (3, 16) and abs(r["p_value"] - 0.0461) <= 1e-4 and abs(r["eta_squared"] - 0.3846) <= 1e-4


def test_136_2():
    ref = stats.f_oneway(*[np.array(v, float) for v in SG.values()])
    r = an(SG)
    assert abs(r["f"] - ref.statistic) <= 1e-12 and abs(r["p_value"] - ref.pvalue) <= 1e-12


def test_136_3():
    r = an(SG)
    allx = np.concatenate([np.array(v, float) for v in SG.values()])
    sst = ((allx - allx.mean()) ** 2).sum()
    assert abs(r["ssb"] + r["ssw"] - sst) <= 1e-9 and abs(r["f"] - (r["ssb"] / 3) / (r["ssw"] / 16)) <= 1e-12


def test_136_4():
    rng = np.random.default_rng(1364)
    g = {"a": rng.normal(0, 1, 6), "b": rng.normal(1, 1, 9), "c": rng.normal(0.5, 2, 12)}
    ref = stats.f_oneway(*g.values())
    r = an(g)
    assert abs(r["f"] - ref.statistic) <= 1e-9 and abs(r["p_value"] - ref.pvalue) <= 1e-9


def test_136_5():
    rng = np.random.default_rng(1365)
    a, b = rng.normal(0, 1, 10), rng.normal(0.7, 1, 13)
    assert abs(an({"a": a, "b": b})["f"] - tp(a, b)["t"] ** 2) <= 1e-9
