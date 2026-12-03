"""Quality gates for item [157] Gauge stability."""
import numpy as np

from app.spc.charts_variables import i_chart_individuals
from app.spc.msa import gauge_stability as gs

X = [10.01, 10.00, 10.01, 10.02, 10.03, 10.04, 10.05, 10.07]


def test_157_1():
    r = gs(X, reference=10.0)
    lim = r["limits"]
    assert abs(lim["cl"] - 10.02875) <= 1e-9 and abs(lim["mr_bar"] - 0.011429) <= 1e-6 and abs(lim["sigma"] - 0.010128) <= 1e-6
    assert abs(lim["lcl"] - 9.9984) <= 1e-3 and abs(lim["ucl"] - 10.0591) <= 1e-3
    assert "N1_beyond_limits" in r["points"][7]["signals"] and all("N1_beyond_limits" not in p["signals"] for p in r["points"][:7]) and r["status"] == "signal"


def test_157_2():
    r, c = gs(X)["limits"], i_chart_individuals(X)
    assert abs(r["cl"] - c.cl) <= 1e-12 and abs(r["ucl"] - c.ucl) <= 1e-12 and abs(r["lcl"] - c.lcl) <= 1e-12 and abs(r["sigma"] - c.sigma) <= 1e-12


def test_157_3():
    rng = np.random.default_rng(1573)
    x = np.r_[10.0 + rng.normal(0, 0.004, 20), 10.0 + 0.0015 * np.arange(1, 21)]     # a flat noisy baseline, then a slow ramp
    pts = gs(x)["points"]
    first_trend = next(i for i, p in enumerate(pts) if "N3_six_trending" in p["signals"])
    first_beyond = next((i for i, p in enumerate(pts) if "N1_beyond_limits" in p["signals"]), 10 ** 9)
    assert first_trend < first_beyond


def test_157_4():
    r = gs(X, reference=10.0)
    assert abs(r["bias_estimate"] - (r["limits"]["cl"] - 10.0)) <= 1e-12 and abs(r["bias_estimate"] - 0.02875) <= 1e-9


def test_157_5():
    rng = np.random.default_rng(1575)
    drifting = 10.0 + 0.003 * np.arange(25) + rng.normal(0, 0.003, 25)
    r = gs(drifting)
    assert r["drift"]["mann_kendall_p"] < 0.05 and r["can_freeze"] is False
    stable = gs(10.0 + rng.normal(0, 0.003, 25))
    assert stable["can_freeze"] is True
