"""Quality gates for item [201] Logic: Independence assumption."""
import math

import numpy as np
from statsmodels.tsa.stattools import acf

from app.spc import distribution_checks as dc
from app.spc.logic import INDEPENDENCE_REMEDIES, independence_assumption as ia

TR = [5, 5.1, 5.3, 5.4, 5.6, 5.7, 5.9, 6, 6.1, 6.3]
R10 = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]


def test_201_1():
    assert ia(TR)["classification"] == "not_assessed"                                    # n < 30 in production
    r = ia(TR, min_n=10)
    assert abs(r["r1"] - 0.6940) <= 1e-4 and r["classification"] == "strong" and r["recommendation"] == "trend chart" and r["trend_detected"] is True
    assert abs(dc.mann_kendall_trend_test(TR)["z"] - 3.94) <= 1e-2
    n = ia(R10)
    assert n["classification"] == "not_assessed" and ia(R10, min_n=10)["r1"] < 0


def test_201_2(monkeypatch):
    x = np.random.default_rng(2012).normal(0, 1, 50)
    bound = 1.96 / math.sqrt(50)
    for r1, want in ((bound - 1e-6, "independent"), (bound + 1e-6, "weak"), (0.5, "weak"), (0.5001, "strong"), (-0.5001, "strong")):
        monkeypatch.setattr(dc, "_acf", lambda v, k, r=r1: np.array([r]))
        assert ia(x)["classification"] == want, r1


def test_201_3():
    rng = np.random.default_rng(2013)
    x = rng.normal(0, 1, 60).cumsum()
    assert abs(ia(x)["r1"] - acf(x, nlags=1, fft=False)[1]) <= 1e-12


def test_201_4():
    assert INDEPENDENCE_REMEDIES == ["longer sampling interval", "residual (AR(1)) chart", "EWMA prediction chart", "individuals chart with overall-sigma limits plus a trend test"]
    wave = np.sin(np.linspace(0, 6 * np.pi, 60, endpoint=False))                   # strongly autocorrelated, no overall trend
    r = ia(wave)
    assert r["classification"] == "strong" and r["trend_detected"] is False and r["recommendations"] == INDEPENDENCE_REMEDIES


def test_201_5():
    rng = np.random.default_rng(2015)
    x = np.zeros(200)
    for i in range(1, 200):
        x[i] = 0.8 * x[i - 1] + rng.normal()
    assert ia(x)["classification"] == "strong" and ia(rng.normal(0, 1, 200))["classification"] == "independent"
