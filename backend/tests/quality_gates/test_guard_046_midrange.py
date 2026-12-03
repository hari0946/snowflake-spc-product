"""Guardrails item 46: Midrange chart. One test per guardrail: test_g46_<n>."""
import types

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InvalidInput, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import midrange_chart
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row
from tests.test_xbar_r import H


def chart(**kw):
    base = dict(CHART_TYPE="MIDRANGE", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    return chart_row(**{**base, **kw})


def test_g46_1():
    for n in (1, 7, 12):
        with pytest.raises((InvalidInput, ValueError)):
            midrange_chart([10.0, 11.0], [1.0, 1.0], [n, n])
    assert midrange_chart([10.0, 11.0, 10.5], [1.0, 1.2, 0.9], [6, 6, 6]).n == 6


def test_g46_2(monkeypatch):
    with pytest.raises(ZeroVariance):
        midrange_chart([10.0, 11.0, 10.5], [0.0, 0.0, 0.0], [5, 5, 5])
    FakeRepo(monkeypatch, values=[4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5, chart=chart())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


def test_g46_3(monkeypatch):
    vals = [10.0 + (i % 5) * 0.4 + (i // 5) * 0.05 for i in range(100)]
    for method, basis in (("midrange_within", "within"), ("midrange_between", "scatter of midranges")):
        fake = FakeRepo(monkeypatch, values=vals, chart=chart())
        with TestClient(app) as c:
            fr = c.post(f"/api/v1/charts/10/limits/freeze?sigma_method={method}", headers=H)
            assert fr.status_code == 201, fr.text
            row = fake.limits or None
        row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.5) | {"SIGMA_METHOD": method}
        FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
        with TestClient(app) as c:
            d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
        assert d["limits"][0]["sigma_method"] == method and d["limits"][0]["sigma_basis"] == basis
    with TestClient(app) as c:
        FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.5) | {"SIGMA_METHOD": "rbar"}])
    assert midrange_chart([10.0, 11.0, 10.5, 10.2], [1.0, 1.2, 0.9, 1.1], [5] * 4, "midrange_within").sigma_method == "midrange_within"


def test_g46_4(monkeypatch):
    vals = []
    for g in range(6):
        vals += [10.0, 10.2, 10.1, 10.3, 10.0 + (9.0 if g == 3 else 0.2)]               # subgroup 4 has a wild range
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.1, sigma=0.3) | {"SIGMA_METHOD": "midrange_within"}
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["suspect_subgroups"] == [4] and "RANGE_OUTLIER_IN_SUBGROUP" in d["warnings"]
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.1 for i in range(30)], chart=chart(), limits=[row])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).json()["data"]["suspect_subgroups"] == []


def test_g46_5():
    assert isinstance(constants._TABLES["MIDRANGE_SD"], types.MappingProxyType)
    with pytest.raises(TypeError):
        constants._TABLES["MIDRANGE_SD"][5] = 0.1
    for n in range(2, 7):
        assert constants.midrange_sd(n) == constants._TABLES["MIDRANGE_SD"][n] > 0
    assert constants.midrange_sd(2) == pytest.approx(1 / np.sqrt(2), rel=1e-9)
    with pytest.raises(ValueError):
        constants.midrange_sd(5.0)
    assert constants.table_fingerprint() and constants.CONSTANTS_VERSION                  # the table is inside the pinned, versioned fingerprint
