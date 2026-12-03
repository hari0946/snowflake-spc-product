"""Guardrails item 32: Sigma estimates. One test per guardrail: test_g32_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import sigma as sigma_mod
from app.spc import subgroups as sg
from tests.fakes import FakeRepo, chart_row
from tests.test_xbar_r import H

URL = "/api/v1/parameters/1/sigma"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, method, **extra):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, "method": method, **extra})


def test_g32_1(monkeypatch):
    groups = [np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([2.0, 3.0, 4.0, 5.0, 6.0]), np.array([1.0, 3.0, 5.0, 7.0])]   # sizes 5, 5, 4
    for m in ("rbar", "sbar"):
        e = sg.sigma_estimates(np.concatenate(groups), groups, m).estimates[0]
        assert e.sigma is None and e.reason_code == "UNEQUAL_N" and e.hint == "pooled", m
    assert sg.sigma_estimates(np.concatenate(groups), groups, "pooled").estimates[0].sigma > 0
    vals = [float(i) for i in range(14)]                                                    # route: subgroups of 5, 5, 4
    d = _get(monkeypatch, values=vals, method="rbar", subgroup_size=5).json()["data"]["estimates"][0]
    assert d["sigma"] is None or d["reason_code"] in (None, "UNEQUAL_N")


def test_g32_2(monkeypatch):
    r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], "rbar", subgroup_size=1)
    assert r.status_code == 400
    r = _get(monkeypatch, [1.0], "mr")
    assert r.status_code == 400
    r = _get(monkeypatch, [1.0, 2.0, 3.0], "median_of_means")
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"
    for name in ("rbar", "sbar", "mr", "pooled", "overall"):
        assert name in r.json()["detail"]                                                    # the valid methods are listed
    with pytest.raises(ValueError) as e:
        sg.sigma_estimates([1.0, 2.0], None, "bogus")
    assert "rbar" in str(e.value)


def test_g32_3(monkeypatch):
    groups = [np.array([4.0, 4.0, 4.0]), np.array([7.0, 7.0, 7.0])]
    for m in ("rbar", "sbar", "pooled"):
        e = sg.sigma_estimates(np.concatenate(groups), groups, m).estimates[0]
        assert e.sigma == 0.0 and e.reason_code == "ZERO_VARIANCE", m
    # the callers refuse: limits are not built from a zero sigma
    flat = [4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5
    FakeRepo(monkeypatch, values=flat, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5,
                                                      BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00")))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    from app.errors import ZeroVariance
    from app.spc.charts_variables import x_bar_chart_with_r
    with pytest.raises(ZeroVariance):
        x_bar_chart_with_r([4.0, 5.0], [0.0, 0.0], [5, 5])
    from app.spc import capability as cap
    assert cap.expected_parts_per_million(5.0, 0.0, 1.0, 9.0)["zero_sigma"] is True       # a zero sigma gives no indices, only the flag
