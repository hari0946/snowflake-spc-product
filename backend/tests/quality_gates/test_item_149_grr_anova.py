"""Quality gates for item [149] Gauge R&R (ANOVA method)."""
import math

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from app.spc import msa

CUBE = np.array([[[10.1, 10.2], [10.3, 10.2]], [[12.0, 12.1], [12.2, 12.1]], [[14.1, 14.0], [14.2, 14.3]]])


def _rows(u):
    return {r["source"]: r for r in u["anova"]}


def test_149_1():
    u = msa.gauge_r_r_anova_method(CUBE, pool_p=1.0)
    a = _rows(u)
    assert abs(a["part"]["ms"] - 15.61) <= 1e-3 and abs(a["operator"]["ms"] - 0.05333) <= 1e-4 and abs(a["part*operator"]["ms"] - 0.003333) <= 1e-5 and abs(a["repeatability"]["ms"] - 0.005) <= 1e-6
    assert abs(u["ev"] - 0.0707) <= 1e-3 and abs(u["av"] - 0.0913) <= 1e-3 and abs(u["pv"] - 1.9753) <= 1e-3 and abs(u["grr"] - 0.1155) <= 1e-3 and abs(u["pct_grr_tv"] - 5.84) <= 1e-2


def test_149_2():
    d = pd.DataFrame([{"part": i, "op": j, "y": CUBE[i, j, k]} for i in range(3) for j in range(2) for k in range(2)])
    m = smf.ols("y ~ C(part) * C(op)", d).fit()
    t = sm.stats.anova_lm(m, typ=1)
    a = _rows(msa.gauge_r_r_anova_method(CUBE, pool_p=1.0))
    ms = t["sum_sq"] / t["df"]
    assert abs(a["part"]["ms"] - ms["C(part)"]) <= 1e-9 and abs(a["operator"]["ms"] - ms["C(op)"]) <= 1e-9
    assert abs(a["part*operator"]["ms"] - ms["C(part):C(op)"]) <= 1e-9 and abs(a["repeatability"]["ms"] - ms["Residual"]) <= 1e-9
    assert abs(a["part*operator"]["f"] - t["F"]["C(part):C(op)"]) <= 1e-9


def test_149_3():
    for pool in (1.0, 0.05):
        u = msa.gauge_r_r_anova_method(CUBE, pool_p=pool)
        assert abs(u["tv"] ** 2 - (u["grr"] ** 2 + u["pv"] ** 2)) <= 1e-12 and abs(u["grr"] ** 2 - (u["ev"] ** 2 + u["av"] ** 2)) <= 1e-12


def test_149_4():
    assert msa.gauge_r_r_anova_method(CUBE, pool_p=0.25)["pooled"] is True                       # interaction p 0.548 > 0.25: pooled model
    rng = np.random.default_rng(1494)
    strong = np.zeros((4, 2, 3))
    for i in range(4):
        strong[i, 0, :] = 10 + i + rng.normal(0, 0.05, 3)
        strong[i, 1, :] = 10 + (3 - i) + rng.normal(0, 0.05, 3)                                   # operators disagree: a strong interaction
    u = msa.gauge_r_r_anova_method(strong, pool_p=0.25)
    assert u["interaction_p"] < 0.25 and u["pooled"] is False


def test_149_5():
    u = msa.gauge_r_r_anova_method(CUBE, pool_p=1.0)
    assert u["ndc"] == math.floor(1.41 * u["pv"] / u["grr"]) == 24
