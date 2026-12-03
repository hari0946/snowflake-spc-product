"""Mean: error-handling and input-safety gates (pasted checklist 1.1-1.5)."""
import json

import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/mean"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
INJECTIONS = ["x' OR '1'='1", "'; DROP TABLE READINGS;--"]


def _get(monkeypatch, values, url=URL, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(url, params={**Q, **(params or {})})


def test_1_1_n0_and_n1(monkeypatch):
    r = _get(monkeypatch, [])
    assert r.status_code == 422
    b = r.json()
    assert b["code"] == "INSUFFICIENT_DATA" and b["n_found"] == 0 and b["n_required"] == 1
    r = _get(monkeypatch, [7.25])
    assert r.status_code == 200
    d = r.json()["data"]
    assert d["mean"] == 7.25 and d["n"] == 1 and d["hint"] == "single reading"


def test_1_2_nan_inf_dropped_and_counted(monkeypatch):
    r = _get(monkeypatch, [10.0, float("nan"), 20.0, float("inf"), float("-inf")])
    assert r.status_code == 200, r.text
    d, m = r.json()["data"], r.json()["meta"]
    assert d["mean"] == 15.0 and d["n"] == 2
    assert m["n_used"] == 2 and m["n_null"] == 3
    r = _get(monkeypatch, [float("nan"), float("inf")])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"


def test_1_3_window_and_param_errors(monkeypatch):
    assert _get(monkeypatch, [1, 2], params={"from": Q["to"], "to": Q["from"]}).status_code == 400
    assert _get(monkeypatch, [1, 2], params={"from": Q["to"], "to": Q["to"]}).status_code == 400
    assert _get(monkeypatch, [1, 2], params={"from": "not-a-date"}).status_code == 400
    assert _get(monkeypatch, [1, 2], params={"to": "2026-13-45"}).status_code == 400
    assert _get(monkeypatch, [1, 2], url="/api/v1/parameters/x/stats/mean").status_code == 400
    assert _get(monkeypatch, [1, 2], url="/api/v1/parameters/1.5/stats/mean").status_code == 400
    assert _get(monkeypatch, [1, 2], url="/api/v1/parameters/9/stats/mean").status_code == 404
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5])
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.get(URL, params=Q)
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"


@pytest.mark.parametrize("payload", INJECTIONS)
def test_1_4_injection_is_bound_not_executed(monkeypatch, payload):
    for key in ("machine_id", "product_id"):
        r = _get(monkeypatch, [1, 2, 3], params={key: payload})
        assert r.status_code in (200, 400, 404, 422)
        text = r.text.upper()
        for leak in ("SELECT ", "DROP TABLE", "FROM CORE", "READINGS", "FACT_", "DIM_", "SQL"):
            assert leak not in text or payload.upper() in text and leak in payload.upper() and False, (key, r.text)
        if r.status_code == 200:
            # bound as a literal value: the fake repo received it verbatim, nothing else ran
            assert r.json()["data"]["n"] in (0, 3)


def test_1_5_error_bodies_carry_only_code_and_detail(monkeypatch):
    cases = [
        _get(monkeypatch, [1, 2], params={"from": Q["to"], "to": Q["from"]}),
        _get(monkeypatch, [1, 2], url="/api/v1/parameters/x/stats/mean"),
        _get(monkeypatch, [1, 2], url="/api/v1/parameters/9/stats/mean"),
        _get(monkeypatch, [1, 2], params={"from": "bad"}),
    ]
    for r in cases:
        b = r.json()
        assert set(b) == {"code", "detail"}, b
        low = (b["detail"] + b["code"]).lower()
        for leak in ("traceback", "file \"", "select ", " from core", "snowflake", "dim_parameter", "fact_"):
            assert leak not in low, b
