"""Guardrails item 54: Zone chart. One test per guardrail: test_g54_<n>."""
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, ZeroVariance
from app.main import app
from app.spc.charts_variables import validate_zone_config, zone_chart
from tests.fakes import FakeRepo
from tests.test_charts_api import Q, frozen_row
from tests.test_zone_chart import chart, series


def test_g54_1(monkeypatch):
    for sigma in (0.0, float("nan"), -1.0):
        with pytest.raises(ZeroVariance):
            zone_chart([11.0, 12.0], 10.0, sigma)
    r = series(monkeypatch, [11.0, 12.0], sigma=0.0)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_g54_2(monkeypatch):
    for bad_w in ([1, 2, 4, 0], [1, 2, 4, -8], [1, 2, "x", 8], [1, 2, 4], [1, 2, 4, 8, 16], [1, 2.5, 4, 8], [1, 2, None, 8], "1248"):
        with pytest.raises(BadArgument) as e:
            validate_zone_config(bad_w, 8)
        assert e.value.status_code == 400
    for bad_t in (0, -1, "8", None, 2.5, True, float("nan")):
        with pytest.raises(BadArgument):
            validate_zone_config([1, 2, 4, 8], bad_t)
    assert validate_zone_config([1, 2, 4, 8], 8) == ((1, 2, 4, 8), 8)
    rules = [{"CHART_ID": 10, "RULE_CODE": "ZONE_SCORE", "ENABLED": True, "PARAMS": json.dumps({"weights": [1, 2, 0, 8], "threshold": 8})}]
    r = series(monkeypatch, [11.0, 12.0], rules=rules)
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


def test_g54_3():
    pts = zone_chart([14.0, 14.0], 10.0, 2.0)                                       # z = 2 -> zone A (weight 4)
    assert pts[0].score == 4 and pts[1].score == 8                                  # the first point starts at its own weight
    assert zone_chart([], 10.0, 2.0) == []


def test_g54_3b(monkeypatch):
    r = series(monkeypatch, [])
    assert r.status_code in (200, 422)
    if r.status_code == 200:
        assert r.json()["data"]["points"] == []


def test_g54_4(monkeypatch):
    a = series(monkeypatch, [11.0, 12.8, 13.6, 14.8], sigma=2.0).json()["data"]
    b = series(monkeypatch, [11.0, 12.8, 13.6, 14.8, 30.0, 31.0, 2.0], sigma=2.0).json()["data"]
    assert a["limits"][0]["cl"] == b["limits"][0]["cl"] == 10.0 and a["limits"][0]["sigma"] == b["limits"][0]["sigma"] == 2.0
    assert [p["zone"] for p in a["points"]] == [p["zone"] for p in b["points"][:4]]


def test_g54_5(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=2.0) | {"SIGMA_METHOD": "mr"}
    fake = FakeRepo(monkeypatch, values=[11.0, 12.8, 13.6, 14.8], chart=chart(), limits=[row])
    key = lambda rows: sorted((x["point_id"], x["rule_code"], x["side"]) for x in rows)   # noqa: E731
    with TestClient(app) as c:
        a = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
        b = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    assert a and key(a) == key(b) and len(fake.stored_signals) == len(a) and len(fake.signal_calls) == 2


def test_g54_6(monkeypatch):
    vals = [11.0, float("nan"), 12.8, float("inf"), 13.6, 14.8]
    d = series(monkeypatch, vals).json()
    assert d["meta"]["n_null"] == 2 and len(d["data"]["points"]) == 4 and all(np.isfinite(p["value"]) for p in d["data"]["points"])
