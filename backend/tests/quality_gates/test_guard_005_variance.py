"""Guardrails item 5: Sample variance. One test per guardrail: test_g5_<n>."""
import inspect
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/variance"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_g5_1(monkeypatch):
    r = _get(monkeypatch, [3.0])
    assert r.status_code == 422
    b = r.json()
    assert b["code"] == "INSUFFICIENT_DATA" and b["n_found"] == 1 and b["n_required"] == 2


def test_g5_2(monkeypatch):
    for vals in ([4.2] * 7, [0.1] * 5, [1e9 + 0.3] * 4, [-2.5] * 3):
        r = _get(monkeypatch, vals)
        v = r.json()["data"]["variance"]
        assert r.status_code == 200 and v == 0.0 and np.signbit(v) == False          # noqa: E712  no -0.0 and no -1e-17
        assert '"variance":0.0' in r.text.replace(" ", "")
    assert basic_stats.sample_variance([0.1, 0.1, 0.1]) == 0.0


def test_g5_3():
    # centred float64: a huge offset with a small spread keeps its exact answer
    assert basic_stats.sample_variance([1e9 + 1, 1e9 + 2, 1e9 + 3]) == pytest.approx(1.0, abs=1e-9)
    assert basic_stats.sample_variance([1e12 + 0.1, 1e12 + 0.2, 1e12 + 0.3]) == pytest.approx(0.01, rel=1e-6)
    # a one-pass sum-of-squares formula would fail the line above; float32 or the naive formula must not appear
    src = inspect.getsource(basic_stats._variance) + inspect.getsource(basic_stats.sample_variance)
    assert "float32" not in src and "sum(x**2" not in src.replace(" ", "") and "x*x" not in src.replace(" ", "")
    x32 = np.array([1e9 + 1, 1e9 + 2, 1e9 + 3], dtype="float32")
    naive = (np.sum(x32 ** 2) - len(x32) * np.mean(x32) ** 2) / 2
    assert abs(naive - 1.0) > 1e-3                                                        # shows why the guard exists


def test_g5_4(monkeypatch):
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf"), float("-inf")])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 3 and d["variance"] == 4.0 and m["n_null"] == 3
    with pytest.raises(ValueError):
        basic_stats.sample_variance([1.0, float("nan"), 2.0])


def test_g5_5(monkeypatch):
    r = _get(monkeypatch, [1e155, -1e155, 3e155])
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["variance"] is None and d["reason_code"] == "OVERFLOW"
    d = _get(monkeypatch, [1.0, 2.0, 3.0]).json()["data"]
    assert d["variance"] == 1.0 and d["reason_code"] is None


def test_g5_6(monkeypatch):
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5])
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.get(URL, params=Q)
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    for bad in ({"from": Q["to"], "to": Q["from"]}, {"from": "nope"}):
        assert _get(monkeypatch, [1, 2, 3], bad).status_code == 400
