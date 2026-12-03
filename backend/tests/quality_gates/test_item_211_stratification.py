"""Quality gates for item [211] Logic: Stratification and mixed streams."""
import numpy as np
from scipy import stats

from app.spc import inference as inf
from app.spc import rules
from app.spc.logic import stratification_and_mixed_streams as sm

SG = {"a": [12, 15, 11, 14, 13], "b": [16, 12, 14, 15, 13], "c": [11, 13, 12, 14, 10], "d": [15, 14, 16, 13, 17]}


def test_211_1():
    r = sm(SG)
    assert abs(r["f"] - 3.3333) <= 1e-4 and abs(r["p_value"] - 0.0461) <= 1e-4 and abs(r["sigma2_between"] - 1.1667) <= 1e-4 and abs(r["between_share"] - 0.318) <= 1e-3
    assert r["verdict"] == "single_stream" and r["recommendation"]
    rng = np.random.default_rng(2111)
    m = sm({"a": rng.normal(10, 1, 20), "b": rng.normal(14, 1, 20)})
    assert m["verdict"] == "mixed"


def test_211_2():
    strat = rules.evaluate([0.2, -0.5, 0.9, -0.3, 0.1, 0.4, -0.8, 0.6, -0.2, 0.3, 0.0, -0.6, 0.7, -0.1, 0.5], 0.0, 1.0, rules.CUSTOM,
                           custom_rules=[{"rule_code": "R8_STRATIFICATION_15", "enabled": True, "params": {}}])
    mix = rules.evaluate([1.4, -1.6, 1.2, -1.3, 1.5, -1.1, 1.7, -1.4], 0.0, 1.0, rules.CUSTOM, custom_rules=[{"rule_code": "R9_MIXTURE_8", "enabled": True, "params": {}}])
    assert len(strat) == 1 and len(mix) == 1
    rng = np.random.default_rng(2112)
    g = {"a": rng.normal(10, 1, 20), "b": rng.normal(14, 1, 20)}
    assert sm(g, test="anova")["verdict"] == "mixed" and sm(g, test="kruskal")["verdict"] == "mixed"


def _stub(monkeypatch, p, msb, msw=1.0):
    monkeypatch.setattr(inf, "one_way_anova", lambda groups, **k: {"f": msb / msw, "p_value": p, "msb": msb, "msw": msw})


def test_211_3(monkeypatch):
    g = {k: list(range(10)) for k in "abc"}
    _stub(monkeypatch, 0.011, 11.0)                                                   # large share (50 %) but p above 0.01
    a = sm(g)
    assert a["between_share"] > 0.2 and a["verdict"] == "single_stream" and "information only" in a["recommendation"]
    _stub(monkeypatch, 0.009, 2.0)                                                    # p below 0.01 but a share of about 9 %
    b = sm(g)
    assert b["between_share"] < 0.2 and b["verdict"] == "single_stream" and "information only" in b["recommendation"]
    _stub(monkeypatch, 0.009, 11.0)
    assert sm(g)["verdict"] == "mixed"


def test_211_4():
    rng = np.random.default_rng(2114)
    g = {"a": rng.normal(0, 1, 15), "b": rng.normal(0.5, 1, 20), "c": rng.normal(1, 1, 10)}
    r = sm(g)
    assert abs(r["f"] - stats.f_oneway(*g.values()).statistic) <= 1e-9 and abs(r["p_value"] - stats.f_oneway(*g.values()).pvalue) <= 1e-12
    k = sm(g, test="kruskal")
    assert abs(k["p_value"] - stats.kruskal(*g.values()).pvalue) <= 1e-9


def test_211_5():
    rng = np.random.default_rng(2115)
    g = {"a": rng.normal(0, 1, 15), "b": rng.normal(2, 1, 20), "c": rng.normal(4, 1, 10)}
    r = sm(g)
    xs = list(g.values())
    n = np.array([len(v) for v in xs], float)
    N, k = n.sum(), len(xs)
    gm = np.concatenate(xs).mean()
    msb = sum(len(v) * (v.mean() - gm) ** 2 for v in xs) / (k - 1)
    msw = sum(((v - v.mean()) ** 2).sum() for v in xs) / (N - k)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    s2b = (msb - msw) / n0
    assert abs(r["sigma2_between"] - s2b) <= 1e-9 and abs(r["between_share"] - s2b / (s2b + msw)) <= 1e-9
