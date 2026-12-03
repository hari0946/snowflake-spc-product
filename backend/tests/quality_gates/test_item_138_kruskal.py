"""Quality gates for item [138] Kruskal-Wallis."""
import numpy as np
from scipy import stats

from app.spc.inference import kruskal_wallis as kw

SG = {"1": [12, 15, 11, 14, 13], "2": [16, 12, 14, 15, 13], "3": [11, 13, 12, 14, 10], "4": [15, 14, 16, 13, 17]}


def _ranks():
    allv = np.concatenate([np.array(v, float) for v in SG.values()])
    r = stats.rankdata(allv)
    return [r[i * 5:(i + 1) * 5] for i in range(4)]


def test_138_1():
    rs = _ranks()
    assert [r.sum() for r in rs] == [44.5, 60.5, 29.5, 75.5] and abs(sum(r.sum() ** 2 / 5 for r in rs) - 2442.2) <= 1e-9
    r = kw(SG)
    assert abs(r["h"] - 6.7771) <= 1e-3 and abs(r["tie_correction"] - 0.97744) <= 1e-5 and abs(r["h_tie_corrected"] - 6.9335) <= 1e-3
    assert r["df"] == 3 and abs(r["p_value"] - 0.0740) <= 1e-3


def test_138_2():
    ref = stats.kruskal(*[np.array(v, float) for v in SG.values()])
    r = kw(SG)
    assert abs(r["h_tie_corrected"] - ref.statistic) <= 1e-9 and abs(r["p_value"] - ref.pvalue) <= 1e-9


def test_138_3():
    rs = _ranks()
    assert sum(r.sum() for r in rs) == 20 * 21 / 2 == 210
    assert 12.5 in np.concatenate(rs) and any(abs(v - round(v)) == 0.5 for v in np.concatenate(rs))        # ties get average ranks


def test_138_4():
    a = kw(SG, method="permutation", n_perm=10000, seed=7)
    b = kw(SG, method="permutation", n_perm=10000, seed=7)
    assert a["p_method"] == "permutation" and a["seed"] == 7 and a["p_value"] == b["p_value"]
    assert abs(a["p_value"] - kw(SG)["p_value"]) <= 0.02


def test_138_5():
    assert "dunn" not in kw(SG)
    d = kw(SG, dunn="bonferroni")["dunn"]
    assert d["adjustment"] == "bonferroni" and len(d["pairs"]) == 6 and all(p["p_adjusted"] >= p["p"] for p in d["pairs"])
    h = kw(SG, dunn="holm")["dunn"]
    assert all(h_["p_adjusted"] <= b["p_adjusted"] + 1e-12 for h_, b in zip(h["pairs"], d["pairs"]))
