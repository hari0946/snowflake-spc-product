"""Quality gates for item [151] % of tolerance."""
import numpy as np
import pytest

from app.spc import msa

CUBE = np.array([[[10.1, 10.2], [10.3, 10.2]], [[12.0, 12.1], [12.2, 12.1]], [[14.1, 14.0], [14.2, 14.3]]])


def test_151_1():
    assert abs(msa.of_tolerance(0.12, 8, 10)["pct_grr_tol"] - 36.0) <= 1e-4
    assert abs(msa.of_tolerance(0.12, 8, 10, multiplier=5.15)["pct_grr_tol"] - 30.9) <= 1e-4
    assert abs(msa.of_tolerance(0.1155, 8, 10)["pct_grr_tol"] - 34.65) <= 1e-4


def test_151_2():
    assert msa.of_tolerance(0.12, 8, 10)["spread_multiplier"] == 6.0
    r = msa.of_tolerance(0.12, 8, 10, multiplier=5.15)
    assert r["spread_multiplier"] == 5.15
    with pytest.raises(ValueError):
        msa.of_tolerance(0.12, 8, 10, multiplier=4.0)
    assert msa.gauge_r_r_anova_method(CUBE, lsl=8, usl=10)["spread_multiplier"] == 6.0
    assert msa.gauge_r_r_anova_method(CUBE, lsl=8, usl=10, multiplier=5.15)["spread_multiplier"] == 5.15


def test_151_3():
    a, b = msa.of_tolerance(0.12, 8, 10)["pct_grr_tol"], msa.of_tolerance(0.12, 8, 12)["pct_grr_tol"]
    assert abs(b - a / 2) <= 1e-12


def test_151_4():
    tol = 2.0
    pct = lambda p: msa.of_tolerance(p / 100 * tol / 6, 0, tol)
    assert msa.verdict_of(9.999) == "acceptable" and msa.verdict_of(10.0) == "conditional"
    assert msa.verdict_of(30.0) == "conditional" and msa.verdict_of(30.001) == "unacceptable"
    assert abs(pct(10.0)["pct_grr_tol"] - 10.0) <= 1e-9 and pct(10.0)["verdict"] == "conditional" and pct(30.0)["verdict"] == "conditional" and pct(30.5)["verdict"] == "unacceptable"


def test_151_5():
    u = msa.gauge_r_r_anova_method(CUBE, lsl=8, usl=10)
    assert u["pct_grr_tv"] is not None and u["pct_grr_tol"] is not None and u["pct_grr_tv"] != u["pct_grr_tol"]
    assert abs(u["pct_grr_tol"] - 100 * 6 * u["grr"] / 2) <= 1e-9 and abs(u["pct_grr_tv"] - 100 * u["grr"] / u["tv"]) <= 1e-9
    assert not any(abs(v - (u["pct_grr_tv"] + u["pct_grr_tol"]) / 2) <= 1e-12 for k, v in u.items() if isinstance(v, float))            # never averaged
