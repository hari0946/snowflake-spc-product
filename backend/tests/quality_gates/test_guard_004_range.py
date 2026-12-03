"""Guardrails item 4: Range. One test per guardrail: test_g4_<n>."""
import json

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/range"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, params=None, url=URL, query=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        if query is not None:
            return c.get(url + "?" + query)
        return c.get(url, params={**Q, **(params or {})})


def test_g4_1(monkeypatch):
    r = _get(monkeypatch, [1, 5, 2, 8, 3, 9, 4], {"by": "subgroup", "subgroup_size": 3})        # groups 3, 3, 1
    d = r.json()["data"]
    assert r.status_code == 200 and len(d["groups"]) == 2 and d["n_skipped"] == 1
    r = _get(monkeypatch, [1, 2, 3], {"by": "subgroup", "subgroup_size": 1})                    # every subgroup is size 1
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    r = _get(monkeypatch, [4.0], {"by": "all"})
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"


def test_g4_2(monkeypatch):
    for n in (11, 25):
        vals = list(np.arange(n, dtype=float) * 0.5)
        r = _get(monkeypatch, vals, {"by": "subgroup", "subgroup_size": n})
        d = r.json()["data"]
        assert r.status_code == 200, r.text
        assert d["groups"][0]["n"] == n and d["groups"][0]["range"] == (n - 1) * 0.5       # still computed, same statistic
        assert d["groups"][0]["range_not_recommended"] is True and d["range_not_recommended"] is True
        assert d["recommended_statistic"] == "S"
    d = _get(monkeypatch, list(range(10)), {"by": "subgroup", "subgroup_size": 10}).json()["data"]
    assert d["range_not_recommended"] is False and d["recommended_statistic"] is None
    assert d["groups"][0]["range_not_recommended"] is False


def test_g4_3(monkeypatch):
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 4.0, 5.0, float("inf"), 7.0, 9.0],
             {"by": "subgroup", "subgroup_size": 3})
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and m["n_null"] == 2
    assert [g["n"] for g in d["groups"]] == [3, 3] and all(np.isfinite(g["range"]) for g in d["groups"])
    assert [g["range"] for g in d["groups"]] == [3.0, 4.0]                                # n recomputed from the clean data
    r = _get(monkeypatch, [1.0, float("nan"), 3.0], {"by": "all"})
    assert r.json()["data"]["groups"][0]["n"] == 2 and r.json()["data"]["groups"][0]["range"] == 2.0


def test_g4_4(monkeypatch):
    base = "from=2026-01-01T00:00:00Z&to=2026-01-02T00:00:00Z&machine_id=M1&product_id=P1&by=all"
    for extra in ("&param_id=2", "&parameter_ids=2", "&machine_id=M2", "&product_id=P2"):
        r = _get(monkeypatch, [1, 2, 3], query=base + extra)
        assert r.status_code == 400 and r.json()["code"] == "MIXED_UNITS", (extra, r.text)
        assert set(r.json()) == {"code", "detail"}


def test_g4_5(monkeypatch):
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5])
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.get(URL, params={**Q, "by": "all"})
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    for bad in ({"from": Q["to"], "to": Q["from"]}, {"from": "nope"}):
        r = _get(monkeypatch, [1, 2, 3], {"by": "all", **bad})
        assert r.status_code == 400
