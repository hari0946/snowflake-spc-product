"""Guardrails item 2: Median. One test per guardrail: test_g2_<n>."""
import asyncio
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput
from app.main import app
from app.services import basic_stats as svc
from app.spc import basic_stats
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/median"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_g2_1(monkeypatch):
    r = _get(monkeypatch, [])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_found"] == 0
    r = _get(monkeypatch, [4.5])
    assert r.status_code == 200 and r.json()["data"]["median"] == 4.5 and r.json()["data"]["n"] == 1


def test_g2_2(monkeypatch):
    # NaN injected: numpy would sort it last and shift the median; it must be dropped and counted instead
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 3.0, float("inf"), 10.0])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["median"] == 2.5 and d["n"] == 4 and m["n_null"] == 2
    # and the pure function refuses to take it silently
    with pytest.raises(ValueError):
        basic_stats.median([1.0, float("nan"), 3.0])


def test_g2_3():
    data = [5.0, 1.0, 4.0, 2.0, 3.0, 9.0]
    before = list(data)
    arr = np.array(data)
    basic_stats.median(data)
    basic_stats.median(arr)
    assert data == before and arr.tolist() == before


def test_g2_4(monkeypatch):
    r = _get(monkeypatch, [0.1, 0.2, 0.3, 0.4])
    d = r.json()["data"]
    assert d["is_interpolated"] is True and d["median"] == (0.2 + 0.3) / 2          # 0.25, never snapped to a gauge step
    r = _get(monkeypatch, [0.1234567891, 0.1234567893])
    assert r.json()["data"]["median"] == pytest.approx(0.1234567892, abs=1e-15)      # full precision, no rounding
    assert _get(monkeypatch, [1.0, 2.0, 2.0, 3.0]).json()["data"]["is_interpolated"] is False   # middle values equal: measured
    assert _get(monkeypatch, [1.0, 2.0, 3.0]).json()["data"]["is_interpolated"] is False         # odd n: a measured reading


def test_g2_5(monkeypatch):
    with pytest.raises(InvalidInput) as e:
        basic_stats.median([1.0, 2.0, "abc", 4.0, "x"])
    assert e.value.status_code == 400 and e.value.extra["index"] == 2 and "2" in e.value.detail
    with pytest.raises(InvalidInput) as e:
        basic_stats.median([1.0, None, 3.0])
    assert e.value.extra["index"] == 1
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5])
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    with TestClient(app) as c:
        r = c.get(URL, params=Q)
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"


def test_g2_6(monkeypatch):
    n = 200_000
    values = np.random.default_rng(7).normal(10, 1, n)
    seen = {}
    real = basic_stats.median

    def spy(v):
        try:
            asyncio.get_running_loop()
            seen["on_loop"] = True
        except RuntimeError:
            seen["on_loop"] = False                                                 # ran in a worker thread
        return real(v)

    monkeypatch.setattr(basic_stats, "median", spy)
    FakeRepo(monkeypatch, values=values)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 200_000}))
    t0 = time.perf_counter()
    with TestClient(app) as c:
        r = c.get(URL, params={**Q, "to": "2027-12-31T00:00:00Z"})                 # 200,000 one-minute readings span 139 days
    assert r.status_code == 200, r.text
    assert r.json()["data"]["n"] == n
    assert time.perf_counter() - t0 < 30 and seen["on_loop"] is False
    assert r.json()["data"]["median"] == pytest.approx(float(np.median(values)), abs=1e-12)
