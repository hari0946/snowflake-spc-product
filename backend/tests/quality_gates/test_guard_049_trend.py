"""Guardrails item 49: Trend (regression) chart. One test per guardrail: test_g49_<n>."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import appconfig
from app.errors import BadArgument, InsufficientData, SlopeUndefined, ZeroVariance
from app.main import app
from app.spc.charts_variables import trend_regression_chart as trend, validate_t_index
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_C
from tests.test_charts_api import Q
from tests.test_trend_chart import chart, series
from tests.test_xbar_r import H


def test_g49_1(monkeypatch):
    for k in (0, 1, 2):
        with pytest.raises(InsufficientData) as e:
            trend(list(range(1, k + 1)), [5.0 + i for i in range(k)])
        assert e.value.extra["n_required"] == 3 and e.value.status_code == 422
    with pytest.raises(SlopeUndefined) as e:
        trend([4, 4, 4, 4], [5.0, 5.1, 5.2, 5.3])
    assert e.value.status_code == 422


def test_g49_2():
    with pytest.raises(ZeroVariance):
        trend([1, 2, 3, 4, 5], [5.0, 5.1, 5.2, 5.3, 5.4])                             # a perfect line: s_e = 0
    r = trend(list(range(1, 11)), [10.0, 10.3, 9.8, 10.2, 9.9, 10.1, 10.4, 9.7, 10.0, 10.2])    # no slope to speak of
    assert r.slope_significant is False
    # the series says so: advise an ordinary I chart
    # (route level warning is SLOPE_NOT_SIGNIFICANT)


def test_g49_3(monkeypatch):
    t = list(range(1, 21))
    curved = [5.0 + 0.002 * (i - 10) ** 2 + (0.01 if i % 2 else -0.01) for i in t]       # wear that is not linear
    assert trend(t, curved).residual_pattern is True
    import pandas as pd
    from tests.test_charts_api import frozen_row
    row = frozen_row("2026-01-01 00:10", None, 1, cl=5.0, sigma=0.05) | {"SIGMA_METHOD": "trend_se"}
    FakeRepo(monkeypatch, values=curved + [6.0], chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:20")), limits=[row])      # a 20-reading baseline
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert "RESIDUAL_PATTERN" in d["warnings"]
    rng = np.random.default_rng(6)
    straight = [5.0 + 0.1 * i + rng.normal(0, 0.05) for i in range(30)]
    assert trend(list(range(1, 31)), straight).residual_pattern in (False, None)          # a straight wear line leaves no pattern


def test_g49_4(monkeypatch):
    for bad in ([1, 3, 2, 4], [1, 2, 2, 3, 4], [1, 2, 4, 5], [3, 2, 1, 4]):
        with pytest.raises(BadArgument) as e:
            validate_t_index(bad)
        assert e.value.status_code == 400 and "t_index" in e.value.detail
        with pytest.raises(BadArgument):
            trend(bad, [5.0 + 0.1 * i + (0.02 if i % 2 else -0.02) for i in range(len(bad))])
    validate_t_index([1, 2, 3, 1, 2, 3, 4])                                              # a reset (back to 1) is fine
    # resets come from FACT_EVENT only: the reading count restarts exactly where a tool_change event sits
    vals = [5.0 + 0.1 * (i % 6) + (0.01 if i % 2 else -0.01) for i in range(12)]
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[])
    fake.events = [(1, "M1", "TOOL_CHANGE", "2026-01-01 00:05:30", None, None)]
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert [p["t_index"] for p in d["points"]] == [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]


def test_g49_5(monkeypatch):
    assert appconfig.get_trend_extrapolation_multiple() == 2.0
    d = series(monkeypatch, list(SAMPLE_C) + [6.5, 6.8], ).json()["data"]
    assert d["projected_spec_crossing"]["t_index"] == 29 and d["projected_spec_crossing"]["extrapolation_warning"] is True      # 29 > 2 x 10
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "TREND_EXTRAPOLATION_MULTIPLE": 4}))
    for bad in (1, 0.5, "x", True):
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "TREND_EXTRAPOLATION_MULTIPLE": bad}))
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_trend_extrapolation_multiple()
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "TREND_EXTRAPOLATION_MULTIPLE": 4}))
    assert appconfig.get_trend_extrapolation_multiple() == 4.0


def test_g49_6(monkeypatch):
    fake = FakeRepo(monkeypatch, values=list(SAMPLE_C), chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201 and len(fake.inserted_limits) == 1
    stored = fake.inserted_limits[0]
    assert stored["sigma_method"] == "trend_se" and stored["constants_version"]
    d = series(monkeypatch, list(SAMPLE_C) + [6.5]).json()["data"]
    assert d["model"]["slope"] == pytest.approx(0.1442, abs=1e-4)                       # Phase II applies the frozen fit
    assert d["limits"][0]["sigma"] == pytest.approx(0.030649534, rel=1e-6)
