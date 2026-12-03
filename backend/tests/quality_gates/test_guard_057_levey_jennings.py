"""Guardrails item 57: Levey-Jennings chart. One test per guardrail: test_g57_<n>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import ZeroVariance
from app.main import app
from app.spc.charts_variables import levey_jennings_chart as lj
from tests.fakes import FakeRepo
from tests.test_charts_api import Q
from tests.test_levey_jennings import chart, series


def test_g57_1(monkeypatch):
    r = lj([100.0 + (i % 5) * 0.5 for i in range(19)])
    assert r.provisional is True and lj([100.0 + (i % 5) * 0.5 for i in range(20)]).provisional is False
    d = series(monkeypatch, [100.0 + (i % 5) * 0.5 for i in range(12)], rows=False).json()["data"]
    assert d["provisional"] is True and d["lines"] is not None                          # provisional lines, labelled
    with pytest.raises(ZeroVariance):
        lj([100.0] * 25)


def test_g57_2(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[100.0 + (i % 5) for i in range(20)], chart=chart(), limits=[])
    orig = fake._fetch_measurements

    async def no_lot(*a, **k):
        res = await orig(*a, **k)
        df = res.frame.copy()
        df.loc[df.index[3], "LOT_ID"] = None
        return type(res)(df, res.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", no_lot)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 400 and r.json()["code"] == "LOT_ID_REQUIRED"


def test_g57_3(monkeypatch):
    # one control level per chart: a window holding two levels (PRODUCT_ID) is a wrong pairing -> 400, not a silent mix
    fake = FakeRepo(monkeypatch, values=[100.0 + (i % 5) for i in range(20)], chart=chart(), limits=[])
    orig = fake._fetch_measurements

    async def two_levels(*a, **k):
        res = await orig(*a, **k)
        df = res.frame.copy()
        df.loc[df.index[:5], "PRODUCT_ID"] = "LEVEL2"
        return type(res)(df, res.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", two_levels)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 400 and r.json()["code"] == "MIXED_STREAMS"


def test_g57_4(monkeypatch):
    f = FakeRepo(monkeypatch, values=[100.0 + (i % 5) for i in range(12)], chart=chart(), limits=[])
    QE = {"X-User": "alice", "X-Role": "quality_engineer"}
    body = {"lot_id": "L1", "level_id": "LEVEL1", "assigned_mean": 100.0, "assigned_sd": 2.0, "reason": "values from the package insert"}
    with TestClient(app) as c:
        url = "/api/v1/parameters/1/control-lots"
        assert c.post(url, json=body).status_code == 401
        for bad in ({"reason": "short"}, {"assigned_sd": 0}, {"assigned_sd": -1}, {"lot_id": ""}, {"valid_from": "2026-02-01T00:00:00Z", "valid_to": "2026-01-01T00:00:00Z"}):
            assert c.post(url, json={**body, **bad}, headers=QE).status_code == 400, bad
        assert c.post(url, json=body, headers=QE).status_code == 201
        assert c.post(url, json={**body, "assigned_mean": 101.0, "reason": "corrected from the new insert"}, headers=QE).status_code == 201     # a correction is a new row
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert len(f.control_lots) == 2 and [a["action"] for a in f.audit_log] == ["CONTROL_LOT_ASSIGNED"] * 2
    assert d["provisional"] is True and d["lot"]["control_lot_id"] == "L1" and d["lines"]["mean"] == 101.0 and d["lines"]["s"] == 2.0      # assigned values, newest row, labelled provisional
    assert all(not p.get("signals") for p in d["points"])


def test_g57_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[100.0 + (i % 5) for i in range(20)], chart=chart(), limits=[])
    orig = fake._fetch_measurements

    async def two_instruments(*a, **k):
        res = await orig(*a, **k)
        df = res.frame.copy()
        df.loc[df.index[:7], "MACHINE_ID"] = "ANALYSER_2"
        return type(res)(df, res.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", two_instruments)
    with TestClient(app) as c:
        a = c.get("/api/v1/charts/10/series", params=Q)
        b = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    assert a.status_code == 400 and b.status_code == 400 and a.json()["code"] == b.json()["code"] == "MIXED_STREAMS"


def test_g57_6(monkeypatch):
    vals = [100.0 + (i % 5) * 0.5 for i in range(8)] + [float("nan"), float("inf")] + [100.5] * 6
    d = series(monkeypatch, vals, rows=False).json()
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["value"]) for p in d["data"]["points"])
