"""Guardrails item 52: Standardized X-bar chart. One test per guardrail: test_g52_<n>."""
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import ZeroVariance
from app.main import app
from app.spc.charts_variables import standardized_x_bar_chart as sx, standardized_z
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_B
from tests.test_charts_api import Q
from tests.test_xbar_z import chart, frozen_series


def test_g52_1():
    z = standardized_z([14.0, 14.0], [1, 4], 13.0, 2.0)
    assert z[0] == pytest.approx((14.0 - 13.0) / 2.0, rel=1e-12)                       # n = 1: sigma directly, no division by sqrt(1) surprises
    assert z[1] == pytest.approx((14.0 - 13.0) / (2.0 / math.sqrt(4)), rel=1e-12)


def test_g52_2(monkeypatch):
    for sigma in (0.0, float("nan"), -1.0):
        with pytest.raises(ZeroVariance):
            standardized_z([14.0], [5], 13.0, sigma)
    with pytest.raises(ZeroVariance):
        sx([13.0, 13.0, 13.0], [0.0, 0.0, 0.0], [5, 5, 5])


def test_g52_3(monkeypatch):
    FakeRepo(monkeypatch, values=list(SAMPLE_B) + [14] * 5, chart=chart(), limits=[])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/signals", params=Q)
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"
    resp, ref = frozen_series(monkeypatch, list(SAMPLE_B) + [14] * 5)
    lim = resp.json()["data"]["limits"][0]
    assert lim["mu"] == pytest.approx(ref.mu, abs=1e-12) and lim["sigma_within"] == pytest.approx(ref.sigma_within, rel=1e-12)
    resp2, _ = frozen_series(monkeypatch, list(SAMPLE_B) + [14] * 5 + [30] * 5)
    assert resp2.json()["data"]["limits"][0]["mu"] == lim["mu"]                          # later subgroups never move the frozen mu


def test_g52_4():
    for bad in (0, -1, [5, 0], [5, -3]):
        with pytest.raises(ValueError) as e:
            standardized_z([14.0, 14.0] if isinstance(bad, list) else [14.0], bad if isinstance(bad, list) else [bad], 13.0, 2.0)
        assert getattr(e.value, "status_code", None) == 400                               # never sqrt(0) in a denominator
    with pytest.raises(ValueError):
        standardized_z([14.0], [float("nan")], 13.0, 2.0)


def test_g52_5(monkeypatch):
    vals = list(SAMPLE_B) + [14.0, float("nan"), 14.0, 14.0, float("inf"), 14.0, 15.0, 14.0, 14.0, 14.0]
    resp, _ = frozen_series(monkeypatch, vals)
    d = resp.json()
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["z"]) for p in d["data"]["points"] if p["z"] is not None)
