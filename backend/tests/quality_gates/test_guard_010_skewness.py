"""Guardrails item 10: Skewness. One test per guardrail: test_g10_<n>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_E

URL = "/api/v1/parameters/1/stats/skewness"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def test_g10_1(monkeypatch):
    for vals in ([], [1.0], [1.0, 2.0]):
        r = _get(monkeypatch, vals)
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 3, vals
    assert _get(monkeypatch, [1.0, 2.0, 4.0]).status_code == 200


def test_g10_2(monkeypatch):
    r = _get(monkeypatch, [5.0, 5.0, 5.0, 5.0])
    d = r.json()["data"]
    assert r.status_code == 200 and d["skewness"] is None and d["reason_code"] == "ZERO_VARIANCE"
    assert "NaN" not in r.text and "Infinity" not in r.text


def test_g10_3(monkeypatch):
    d = _get(monkeypatch, SAMPLE_E).json()["data"]
    x = SAMPLE_E
    z = np.abs((x - x.mean()) / x.std(ddof=1))
    assert d["max_abs_z"] == pytest.approx(float(z.max()), abs=1e-12)
    assert d["skewness"] > 1.0                                                       # the outlier of 20 drives G1


def test_g10_4(monkeypatch):
    r = _get(monkeypatch, [2.0, 3.0, float("nan"), 4.0, 9.0, float("inf"), float("-inf")])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 4 and m["n_null"] == 3 and np.isfinite(d["skewness"])


def test_g10_5():
    x = SAMPLE_E
    n = len(x)
    g1 = basic_stats.skewness(x).skewness
    expected = n / ((n - 1) * (n - 2)) * np.sum(((x - x.mean()) / x.std(ddof=1)) ** 3)
    swapped = n / ((n - 1) * (n - 2)) * np.sum(((x - x.mean()) / x.std(ddof=0)) ** 3)       # population s: must NOT match
    assert g1 == pytest.approx(expected, rel=1e-12)
    assert abs(g1 - swapped) > 0.1 and g1 != pytest.approx(swapped, rel=1e-6)
