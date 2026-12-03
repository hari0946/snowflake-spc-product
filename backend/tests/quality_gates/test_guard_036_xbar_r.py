"""Guardrails item 36: X-bar chart with R. One test per guardrail: test_g36_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InvalidInput, PreconditionFailed, ZeroVariance
from app.main import app
from app.spc.charts_variables import x_bar_chart_with_r as xr
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row
from tests.test_xbar_r import H, chart, frozen_series


def test_g36_1(monkeypatch):
    for bad_n in (1, 0):
        with pytest.raises((InvalidInput, ValueError, PreconditionFailed)):
            xr([1.0, 2.0], [1.0, 1.0], [bad_n, bad_n])
    with pytest.raises(PreconditionFailed) as e:
        xr([1.0, 2.0], [1.0, 1.0], [5, 4])
    assert e.value.status_code == 409 and e.value.code == "UNEQUAL_SUBGROUP_SIZE" and "XBAR_S_VARIABLE" in e.value.detail
    big = xr([10.0, 11.0], [5.0, 6.0], [11, 11])
    assert big.use_xbar_s_advised is True and xr([10.0, 11.0], [5.0, 6.0], [10, 10]).use_xbar_s_advised is False
    vals = [float(i % 11) + (i // 11) * 0.1 for i in range(11 * 5)]
    FakeRepo(monkeypatch, values=vals, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=11,
                                                      BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 01:00")),
             limits=[frozen_row("2026-01-01 00:00", None, 1, cl=5.0, sigma=0.9)])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert "USE_XBAR_S" in d["warnings"]


def test_g36_2(monkeypatch):
    with pytest.raises(ZeroVariance) as e:
        xr([4.0, 5.0, 4.5], [0.0, 0.0, 0.0], [5, 5, 5])
    assert "gauge resolution" in e.value.detail
    FakeRepo(monkeypatch, values=[4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_g36_3():
    r19 = xr([10.0 + 0.1 * i for i in range(19)], [1.0] * 19, [5] * 19)
    r20 = xr([10.0 + 0.1 * i for i in range(20)], [1.0] * 20, [5] * 20)
    assert r19.is_trial is True and r20.is_trial is False and (r19.k, r20.k) == (19, 20)


def test_g36_4(monkeypatch):
    vals = [10.0 + (i % 5) * 0.4 + (i // 5) * 0.05 for i in range(100)]
    FakeRepo(monkeypatch, values=vals, chart=chart())                                              # no CTRL_LIMITS rows at all
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/signals", params=Q)
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"                       # not recomputed from the data


def test_g36_5(monkeypatch):
    vals = [10.0, 11.0, 12.0, 13.0, 14.0] + [float("nan")] * 5 + [11.0, 12.0, 13.0, 14.0, 15.0]    # the middle subgroup is all NaN
    d = frozen_series(monkeypatch, vals)
    assert [p["n"] for p in d["points"]] == [5, 5]                                                 # skipped, never a zero point
    assert all(p["value"] != 0.0 for p in d["points"])
    FakeRepo(monkeypatch, values=vals, chart=chart())
    with TestClient(app) as c:
        m = c.get("/api/v1/charts/10/series", params=Q).json()["meta"]
    assert m["n_null"] == 5
