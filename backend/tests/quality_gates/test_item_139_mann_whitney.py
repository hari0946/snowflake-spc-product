"""Quality gates for item [139] Mann-Whitney."""
import numpy as np
from scipy import stats

from app.spc.inference import mann_whitney as mw

G4, G3 = [15, 14, 16, 13, 17], [11, 13, 12, 14, 10]


def test_139_1():
    r = mw(G4, G3)
    assert r["rank_sum_1"] == 38 and r["u1"] == 23 and r["u2"] == 2 and r["n1"] * r["n2"] / 2 == 12.5
    assert abs(r["z"] - 2.1017) <= 1e-3 and abs(r["p_value"] - 0.0356) <= 1e-3


def test_139_2():
    a, b = np.array(G4, float), np.array(G3, float)
    assert abs(mw(G4, G3, method="normal_cc")["p_value"] - stats.mannwhitneyu(a, b, method="asymptotic").pvalue) <= 1e-12
    x, y = np.arange(1.0, 9.0), np.arange(5.5, 12.5)
    assert abs(mw(x, y, method="exact")["p_value"] - stats.mannwhitneyu(x, y, method="exact").pvalue) <= 1e-12


def test_139_3():
    rng = np.random.default_rng(1393)
    for _ in range(100):
        a, b = rng.normal(0, 1, int(rng.integers(4, 15))), rng.normal(0, 1, int(rng.integers(4, 15)))
        r = mw(a, b)
        assert abs(r["u1"] + r["u2"] - len(a) * len(b)) <= 1e-9


def test_139_4():
    rng = np.random.default_rng(1394)
    assert mw(rng.normal(0, 1, 8), rng.normal(0, 1, 9))["p_method"] == "exact"            # small, no ties
    assert mw(G4, G3)["p_method"] == "normal_cc"                                           # ties: asymptotic
    assert mw(rng.normal(0, 1, 40), rng.normal(0, 1, 40))["p_method"] == "normal_cc"       # large


def test_139_5():
    a, b = mw(G4, G3), mw(G3, G4)
    assert a["u1"] == b["u2"] and a["u2"] == b["u1"] and abs(a["p_value"] - b["p_value"]) <= 1e-12
