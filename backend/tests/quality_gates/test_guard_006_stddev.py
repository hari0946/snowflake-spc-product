"""Guardrails item 6: Sample standard deviation. One test per guardrail: test_g6_<n>."""
import json

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/stddev"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_g6_1(monkeypatch):
    r = _get(monkeypatch, [3.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    r = _get(monkeypatch, [5.0, 5.0, 5.0], LSL=8.0, USL=19.0, IS_ONE_SIDED=False)
    d = r.json()["data"]
    assert r.status_code == 200 and d["s"] == 0.0 and d["six_s"] == 0.0
    assert d["six_s_over_tolerance"] is None and d["six_s_over_tolerance_reason_code"] == "ZERO_VARIANCE"
    assert "Infinity" not in r.text and "NaN" not in r.text


def test_g6_2(monkeypatch):
    for over in ({"LSL": 8.0, "USL": None}, {"LSL": None, "USL": 19.0}, {"LSL": 8.0, "USL": 19.0, "IS_ONE_SIDED": True},
                 {"LSL": None, "USL": None}):
        r = _get(monkeypatch, [1.0, 2.0, 4.0], **over)
        d = r.json()["data"]
        assert r.status_code == 200 and d["tolerance"] is None and d["six_s_over_tolerance"] is None, over
        assert d["tolerance_reason_code"] in ("ONE_SIDED_SPEC", "SPEC_LIMITS_MISSING")


def test_g6_3(monkeypatch):
    for lsl, usl in ((19.0, 8.0), (8.0, 8.0)):
        r = _get(monkeypatch, [1.0, 2.0, 4.0], LSL=lsl, USL=usl, IS_ONE_SIDED=False)
        assert r.status_code == 409 and r.json()["code"] == "INVALID_SPEC_LIMITS", r.text
        assert "six_s_over_tolerance" not in r.text                                # no negative ratio is ever built
    r = _get(monkeypatch, [1.0, 2.0, 4.0], LSL=8.0, USL=19.0, IS_ONE_SIDED=False)
    assert r.status_code == 200 and r.json()["data"]["tolerance"] == 11.0


def test_g6_4(monkeypatch):
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf")])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 3 and d["s"] == 2.0 and m["n_null"] == 2


def test_g6_5(monkeypatch):
    r = _get(monkeypatch, [2.0, 4.0, 6.0, 9.0])
    assert "unbiased" not in r.json()["data"]
    r = _get(monkeypatch, [2.0, 4.0, 6.0, 9.0], {"include_unbiased": "true"})
    d = r.json()["data"]
    assert "unbiased" in d and d["unbiased"] > d["s"]
    assert set(r.json()["meta"]) >= {"n_used", "n_excluded", "n_null"}               # meta unaffected by exclude_unset


def test_g6_6(monkeypatch):
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5])
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.get(URL, params=Q)
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    for bad in ({"from": Q["to"], "to": Q["from"]}, {"from": "nope"}):
        assert _get(monkeypatch, [1, 2, 3], bad).status_code == 400
    FakeRepo(monkeypatch, values=[1, 2, 3])
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/9/stats/stddev", params=Q).status_code == 404
        assert c.get("/api/v1/parameters/x/stats/stddev", params=Q).status_code == 400
        for payload in ("x' OR '1'='1", "'; DROP TABLE READINGS;--"):
            r = c.get(URL, params={**Q, "machine_id": payload})
            assert r.status_code in (200, 400, 422) and "DROP TABLE" not in r.text.replace(payload, "")
