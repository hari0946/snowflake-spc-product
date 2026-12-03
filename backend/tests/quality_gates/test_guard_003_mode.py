"""Guardrails item 3: Mode. One test per guardrail: test_g3_<n>."""
import json
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput
from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/mode"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
HINT = "continuous data, mode not meaningful"


def _get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


@pytest.mark.parametrize("res", [None, 0, -0.5])
def test_g3_1(monkeypatch, res):
    r = _get(monkeypatch, [1.0, 1.0, 2.0, 3.0], RESOLUTION=res)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["hint"] == HINT and d["modes"] == [1.0] and d["mode_count"] == 2
    # the pure function never divides by it either
    for bad in (None, 0.0, -1.0, float("nan")):
        assert basic_stats.mode([1.0, 1.0, 2.0], bad).modes == [1.0]
    r = _get(monkeypatch, [1.0, 1.0, 2.0, 3.0], RESOLUTION=0.5)
    assert r.json()["data"]["hint"] is None


def test_g3_2():
    # 0.1 + 0.2 is 0.30000000000000004: with a resolution it must group with 0.3, no float-key split
    assert 0.1 + 0.2 != 0.3
    res = basic_stats.mode([0.1 + 0.2, 0.3, 0.3, 0.5], 0.1)
    assert res.modes == [0.3] and res.mode_count == 3 and res.n_distinct == 2
    res = basic_stats.mode([0.1 + 0.2, 0.3, 0.1 + 0.2, 0.3], 0.01)
    assert res.modes == [0.3] and res.mode_count == 4


def test_g3_3(monkeypatch):
    r = _get(monkeypatch, [float(i) for i in range(1000)], RESOLUTION=None)
    d = r.json()["data"]
    assert d["modes"] == [] and d["mode_count"] == 0 and d["ties_truncated"] is False
    vals = [float(i) for i in range(120)] * 2                                     # 120 values tie at count 2
    d = _get(monkeypatch, vals).json()["data"]
    assert len(d["modes"]) == 50 and d["ties_truncated"] is True and d["is_multimodal"] is True
    assert d["modes"] == [float(i) for i in range(50)] and d["display_mode"] == 0.0
    d = _get(monkeypatch, [float(i) for i in range(10)] * 2).json()["data"]
    assert len(d["modes"]) == 10 and d["ties_truncated"] is False
    big = basic_stats.mode(np.arange(200_000, dtype=float))
    assert big.modes == [] and big.n_distinct == 200_000


def test_g3_4(monkeypatch):
    r = _get(monkeypatch, [2.0, 2.0, float("nan"), 3.0, float("inf"), float("-inf")])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 3 and d["modes"] == [2.0] and m["n_null"] == 3
    with pytest.raises(ValueError):
        basic_stats.mode([1.0, float("nan")])


def test_g3_5(monkeypatch):
    r = _get(monkeypatch, [])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    with pytest.raises(InvalidInput) as e:
        basic_stats.mode([1.0, "abc", 2.0])
    assert e.value.status_code == 400 and e.value.extra["index"] == 1


def test_g3_6(monkeypatch):
    n = 200_000
    values = np.random.default_rng(3).integers(0, 500, n).astype(float)
    FakeRepo(monkeypatch, values=values)
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": n}))
    t0 = time.perf_counter()
    with TestClient(app) as c:
        r = c.get(URL, params={**Q, "to": "2027-12-31T00:00:00Z"})
    assert r.status_code == 200, r.text
    assert r.json()["data"]["n"] == n and time.perf_counter() - t0 < 30
    vals, cnt = np.unique(values, return_counts=True)
    assert r.json()["data"]["mode_count"] == int(cnt.max())
