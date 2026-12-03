"""Guardrails item 37: X-bar chart with S. One test per guardrail: test_g37_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InvalidInput, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import x_bar_chart_with_s as xs
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row
from tests.test_xbar_r import H


def chart(size=5, **kw):
    return chart_row(CHART_TYPE="XBAR_S", SUBGROUP_MODE="size", SUBGROUP_SIZE=size, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                     BASELINE_TO=pd.Timestamp("2026-01-01 03:00"), **kw)


def test_g37_1():
    with pytest.raises(InvalidInput):
        xs([1.0, 2.0], [None, None], [1, 1])
    r = xs([10.0, 11.0, 12.0], [1.0, 1.2, 0.9], [5, 5, 6])                         # sizes 5, 5, 6
    assert r.per_point is True and r.n is None and r.a3 is None and r.sigma_method == "pooled_s_variable"   # never a single A3
    eq = xs([10.0, 11.0, 12.0], [1.0, 1.2, 0.9], [5, 5, 5])
    assert eq.per_point is False and eq.a3 == constants.A3(5)


def test_g37_2(monkeypatch):
    with pytest.raises(ZeroVariance) as e:
        xs([4.0, 5.0], [0.0, 0.0], [5, 5])
    assert "gauge resolution" in e.value.detail
    FakeRepo(monkeypatch, values=[4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_g37_3(monkeypatch):
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 for i in range(60)], chart=chart())
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/signals", params=Q)
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"


def test_g37_4(monkeypatch):
    # a subgroup left with one valid reading after the NaN removal: its S is undefined; it is not plotted as 0
    vals = [10.0, 11.0, 12.0, 13.0, 14.0] + [11.0, float("nan"), float("nan"), float("nan"), float("nan")] + [12.0, 13.0, 14.0, 15.0, 16.0]
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.0) | {"SIGMA_METHOD": "sbar"}
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    with TestClient(app) as c:
        sp = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()
    s_points = sp["data"]["points"]
    assert all(p["value"] != 0.0 for p in s_points)                                   # no zero plotted for the undefined S
    assert sp["meta"]["n_null"] == 4
    one = [p for p in s_points if p.get("n") == 1]
    assert one == [] or all(p["value"] is None for p in one)


def test_g37_5():
    big = xs([10.0, 11.0], [1.0, 1.2], [30, 30])                                      # S-based limits need no tabulated d2: closed-form c4
    assert big.a3 == pytest.approx(3 / (constants.c4_exact(30) * np.sqrt(30)), rel=1e-12)
    with TestClient(app) as c:
        r = c.get("/api/v1/constants/26")                                              # the tabulated factors stop at 25: 400
    assert r.status_code == 400 and "S-based sigma" in r.json()["detail"]
