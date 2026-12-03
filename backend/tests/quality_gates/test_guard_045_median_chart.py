"""Guardrails item 45: Median chart (X~-R). One test per guardrail: test_g45_<n>."""
import types

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InvalidInput, PreconditionFailed, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import median_chart_x_r as med
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row
from tests.test_xbar_r import H

PINNED_MEDIAN_TABLE = {"v1": "7e6e1e5108671f6fbf77b30d9721bcdad50904fed6963717abe680253f863b39"}


def chart(**kw):
    base = dict(CHART_TYPE="MEDIAN_XR", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    return chart_row(**{**base, **kw})


def test_g45_1():
    for n in (1, 11, 25):
        with pytest.raises((InvalidInput, ValueError)):
            med([10.0, 11.0], [1.0, 1.0], [n, n])
    with pytest.raises(PreconditionFailed) as e:
        med([10.0, 11.0], [1.0, 1.0], [5, 4])
    assert e.value.status_code == 409 and e.value.code == "UNEQUAL_SUBGROUP_SIZE"
    assert med([10.0, 11.0], [1.0, 1.0], [10, 10]).n == 10


def test_g45_2(monkeypatch):
    with pytest.raises(ZeroVariance):
        med([10.0, 11.0, 10.5], [0.0, 0.0, 0.0], [5, 5, 5])
    FakeRepo(monkeypatch, values=[4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5, chart=chart())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


def test_g45_3():
    for n in range(2, 11):
        assert constants.A2_median(n) == constants.A2_MEDIAN[n]
        r = med([10.0, 11.0, 10.5], [1.0, 1.2, 0.9], [n, n, n])
        assert r.a2_median == constants.A2_MEDIAN[n] and r.ucl - r.cl == pytest.approx(constants.A2_MEDIAN[n] * r.rbar, rel=1e-12)
    for bad in (1, 0, 11, 25, 5.0, "5", None, True):
        with pytest.raises(BadArgument) as e:                                      # a missing n is a 400, never a default
            constants.A2_median(bad)
        assert e.value.status_code == 400


def test_g45_4():
    assert isinstance(constants.A2_MEDIAN, types.MappingProxyType)
    with pytest.raises(TypeError):
        constants.A2_MEDIAN[5] = 0.5                                                 # read-only at run time
    assert constants.median_table_fingerprint() == PINNED_MEDIAN_TABLE[constants.CONSTANTS_VERSION]    # new values need a new CONSTANTS_VERSION and pin
    with TestClient(app) as c:
        assert all(c.request(m, "/api/v1/constants/5", json={}).status_code in (404, 405) for m in ("PUT", "POST", "PATCH", "DELETE"))


def test_g45_5(monkeypatch):
    vals = [10.0, 11.0, 12.0, 13.0, 14.0, float("nan"), 11.0, 12.5, 13.0, float("inf"), 10.0, 11.5, 12.0, 13.0, 14.0, 10.5, 11.0, 12.0, 13.5, 14.0]
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=12.0, sigma=1.0) | {"SIGMA_METHOD": "rbar"}])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["value"]) for p in d["data"]["points"])


def test_g45_6(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 + (i // 5) * 0.1 for i in range(100)], chart=chart())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "viewer"}).status_code == 403
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201 and fake.inserted_limits[0]["constants_version"] == constants.CONSTANTS_VERSION
    assert [a["actor"] for a in fake.audit_log if a["action"] == "LIMITS_FREEZE"] == ["alice"]
