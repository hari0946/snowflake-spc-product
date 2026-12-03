"""Quality gates for item [137] Tukey comparison."""
import numpy as np
from scipy import stats

from app.spc.inference import tukey_comparison as tk

SG = {"1": [12, 15, 11, 14, 13], "2": [16, 12, 14, 15, 13], "3": [11, 13, 12, 14, 10], "4": [15, 14, 16, 13, 17]}


def _pair(r, a, b):
    return next(p for p in r["pairs"] if {p["a"], p["b"]} == {a, b})


def test_137_1():
    r = tk(SG)
    assert r["mse"] == 2.5 and r["df_error"] == 16 and abs(np.sqrt(2.5 / 5) - 0.7071) <= 1e-4
    p = _pair(r, "4", "3")
    assert abs(abs(p["q"]) - 4.2426) <= 1e-4 and abs(r["q_critical"] - 4.0461) <= 1e-3
    assert p["significant"] is True and abs(p["p_adjusted"] - 0.0382) <= 1e-3


def test_137_2():
    ref = stats.tukey_hsd(*[np.array(v, float) for v in SG.values()])
    r = tk(SG)
    for i, a in enumerate(SG):
        for j, b in enumerate(SG):
            if i < j:
                assert abs(_pair(r, a, b)["p_adjusted"] - ref.pvalue[i, j]) <= 1e-6


def test_137_3():
    assert len(tk(SG)["pairs"]) == 6
    rng = np.random.default_rng(1373)
    assert len(tk({str(i): rng.normal(0, 1, 6) for i in range(6)})["pairs"]) == 15


def test_137_4():
    assert abs(stats.studentized_range.ppf(0.95, 4, 16) - 4.0461) <= 1e-3 and abs(tk(SG)["q_critical"] - stats.studentized_range.ppf(0.95, 4, 16)) <= 1e-6


def test_137_5():
    rng = np.random.default_rng(1375)
    g = {"a": rng.normal(0, 1, 4), "b": rng.normal(1, 1, 5), "c": rng.normal(2, 1, 6)}
    r = tk(g)
    ref = stats.tukey_hsd(*g.values())
    ns = {k: len(v) for k, v in g.items()}
    mse = sum(((v - v.mean()) ** 2).sum() for v in g.values()) / (sum(ns.values()) - 3)
    p = _pair(r, "a", "c")
    q = abs(p["diff"]) / np.sqrt(mse / 2 * (1 / 4 + 1 / 6))                       # Tukey-Kramer denominator
    assert abs(abs(p["q"]) - q) <= 1e-9 and abs(p["p_adjusted"] - ref.pvalue[0, 2]) <= 1e-6
