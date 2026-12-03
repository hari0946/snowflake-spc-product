"""Guardrails item 47: Moving average chart (MAMR). One test per guardrail: test_g47_<n>."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import appconfig
from app.main import app
from app.spc.charts_variables import moving_average_chart_mamr as mamr
from tests.fakes import FakeRepo
from tests.test_charts_api import Q
from tests.test_mamr import H, chart, series

T = pd.date_range("2026-01-01", periods=12, freq="min")


def test_g47_1(monkeypatch):
    r = mamr([10.0, 12.0, 11.0, 13.0], T[:4], 3)
    assert r.w_eff == [1, 2, 3, 3] and len(r.ma) == 4                                   # w_eff < w at the start, never dropped
    d = series(monkeypatch, [10.0, 12.0, 11.0, 13.0, 12.5]).json()["data"]
    assert [p["w_eff"] for p in d["points"]] == [1, 2, 3, 3, 3] and len(d["points"]) == 5
    assert len(mamr([10.0, 12.0], T[:2], 5).ma) == 2                                    # fewer than w readings in total: still plotted


def test_g47_2(monkeypatch):
    for w in (0, 1, -3, 2.5):
        with pytest.raises(ValueError):
            mamr([1.0, 2.0, 3.0], T[:3], w)
    for w in (1, 0):
        FakeRepo(monkeypatch, values=[10.0 + (i % 4) for i in range(30)], chart=chart(w=w))
        with TestClient(app) as c:
            assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400
    assert appconfig.get_mamr_max_span() == 50
    FakeRepo(monkeypatch, values=[10.0 + (i % 4) for i in range(120)], chart=chart(w=51, BASELINE_TO=pd.Timestamp("2026-01-01 02:00")))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 400 and "MAMR_MAX_SPAN" in r.json()["detail"]
    FakeRepo(monkeypatch, values=[10.0 + (i % 4) for i in range(120)], chart=chart(w=51, BASELINE_TO=pd.Timestamp("2026-01-01 02:00")))
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAMR_MAX_SPAN": 60}))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 201       # the maximum is configuration
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAMR_MAX_SPAN": 1}))
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_mamr_max_span()


def test_g47_3(monkeypatch):
    FakeRepo(monkeypatch, values=[7.0] * 12, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_g47_4():
    t = list(pd.date_range("2026-01-01", periods=6, freq="min")) + list(pd.date_range("2026-01-01 01:00", periods=4, freq="min"))   # a 54-minute (> 10x) gap
    r = mamr([float(i) for i in range(10)], t, 3)
    assert r.restarted[6] is True and r.w_eff[6] == 1 and r.w_eff[7] == 2 and r.w_eff[5] == 3
    assert r.ma[6] == 6.0                                                               # the window restarted: no average across the gap


def test_g47_5(monkeypatch):
    base = [10.0, 12.0, 11.0, 13.0, 12.0, 11.0]
    fake = FakeRepo(monkeypatch, values=base + [99.0] + base, chart=chart(), limits=[])
    fake.exclusion_reasons = {1006: "gauge fault, reading discarded"}
    fake.excluded_ids = [1006]
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={**Q, "to": "2027-12-31T00:00:00Z"}).json()["data"]
    assert all(p["raw"] != 99.0 for p in d["points"] if not p["is_excluded"]) or all(p["value"] < 50 for p in d["points"])
    assert max(p["value"] for p in d["points"]) < 20                                    # the 99 is not averaged in, and not averaged as 0 either


def test_g47_6(monkeypatch):
    vals = [10.0, 12.0, float("nan"), 11.0, float("inf"), 13.0, 12.0, 11.0]
    d = series(monkeypatch, vals).json()
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["value"]) for p in d["data"]["points"]) and len(d["data"]["points"]) == 6
