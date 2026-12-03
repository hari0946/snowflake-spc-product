"""Guardrails item 16: Moving range. One test per guardrail: test_g16_<n>."""
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/moving-range"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, params=None, events=(), drop=()):
    fake = FakeRepo(monkeypatch, values=values)
    fake.events = list(events)
    with TestClient(app) as c:
        q = {**Q, **(params or {})}
        for k in drop:
            q.pop(k)
        return c.get(URL, params=q), fake


def test_g16_1(monkeypatch):
    r, _ = _get(monkeypatch, [4.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # one stream per request: the machine / product filter is mandatory and is what keeps two streams apart
    r, _ = _get(monkeypatch, [1.0, 2.0, 3.0], drop=("machine_id",))
    assert r.status_code == 400
    r, fake = _get(monkeypatch, [1.0, 2.0, 4.0], {"machine_id": "M2"})
    assert r.status_code == 200 and fake.last_measurement_args[1] == "M2"


def test_g16_2(monkeypatch):
    vals = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0]                      # 9 moving ranges, 5 of them zero
    mr = np.abs(np.diff(vals))
    assert len(mr) == 9 and int((mr == 0).sum()) == 5
    r, _ = _get(monkeypatch, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0])      # 5 of 9 are zero
    assert r.json()["data"]["hint"] == "resolution too coarse"
    r, _ = _get(monkeypatch, [1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])      # 3 of 9
    assert r.json()["data"]["hint"] is None


def test_g16_3(monkeypatch):
    ev = [(1, "M1", "CHANGEOVER", "2026-01-01 00:04:30", None, None)]           # readings are one minute apart from 00:00
    r, _ = _get(monkeypatch, [10.0, 11.0, 10.0, 11.0, 10.0, 90.0, 91.0, 90.0], events=ev)
    d = r.json()["data"]
    assert r.status_code == 200 and d["n_gaps"] == 1 and d["n_mr"] == 6
    assert d["points"][5]["mr"] is None                                              # the pair 5 -> 6 straddles the changeover
    assert d["mr_bar"] == (4 * 1.0 + 1.0 + 1.0) / 6 and d["mr_bar"] < 2             # 80 never enters the average
    r, _ = _get(monkeypatch, [10.0, 11.0, 10.0, 11.0, 10.0, 90.0, 91.0, 90.0])
    assert r.json()["data"]["n_gaps"] == 0 and r.json()["data"]["mr_bar"] > 10
    ev = [(2, "M1", "Tool change", "2026-01-01 00:04:30", None, None)]
    r, _ = _get(monkeypatch, [10.0, 11.0, 10.0, 11.0, 10.0, 90.0, 91.0, 90.0], events=ev)
    assert r.json()["data"]["n_gaps"] == 1


def test_g16_4(monkeypatch):
    r, _ = _get(monkeypatch, [1.0, 3.0, float("nan"), 6.0, float("inf"), 10.0])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 4 and m["n_null"] == 2
    assert [p["mr"] for p in d["points"]] == [None, 2.0, 3.0, 4.0] and np.isfinite(d["mr_bar"])
