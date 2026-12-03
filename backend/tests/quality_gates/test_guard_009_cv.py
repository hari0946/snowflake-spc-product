"""Guardrails item 9: Coefficient of variation. One test per guardrail: test_g9_<n>."""
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/cv"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def test_g9_1(monkeypatch):
    for mean in (1e-12, 1e-15):
        vals = [mean - 1e-3 * mean, mean, mean + 1e-3 * mean]
        d = _get(monkeypatch, vals).json()["data"]
        assert d["cv"] is None and d["cv_pct"] is None and d["reason_code"] == "MEAN_NEAR_ZERO", mean
    r = basic_stats.coefficient_of_variation([0.9e-12, 1e-12, 0.95e-12])
    assert r.cv is None and r.reason_code == "MEAN_NEAR_ZERO"


def test_g9_2(monkeypatch):
    # interval-scale units: blocked with a reason, never a number (the contract names the code NOT_RATIO_SCALE)
    for uom in ("degC", "°C", "degF", "°F", "celsius"):
        d = _get(monkeypatch, [20.0, 21.0, 22.0], UOM=uom).json()["data"]
        assert d["cv"] is None and d["cv_pct"] is None and d["reason_code"] == "NOT_RATIO_SCALE", uom


def test_g9_3(monkeypatch):
    d = _get(monkeypatch, [-5.0, -4.0, -6.0, -5.5], UOM="mm").json()["data"]       # deviation from nominal: negative by design
    assert d["cv"] is None and d["reason_code"] == "NON_POSITIVE_DATA"
    d = _get(monkeypatch, [-1.0, 4.0, 6.0, 9.0], UOM="mm").json()["data"]
    assert d["reason_code"] == "NON_POSITIVE_DATA"


def test_g9_4(monkeypatch):
    r = _get(monkeypatch, [3.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    d = _get(monkeypatch, [4.0, 4.0, 4.0], UOM="mm").json()["data"]
    assert d["cv"] == 0.0 and d["cv_pct"] == 0.0 and d["reason_code"] is None


def test_g9_5(monkeypatch):
    for uom in (None, ""):
        r = _get(monkeypatch, [4.0, 5.0, 6.0], UOM=uom)
        d = r.json()["data"]
        assert r.status_code == 200 and d["hint"] == "scale type unknown" and d["cv"] is not None
    assert _get(monkeypatch, [4.0, 5.0, 6.0], UOM="mm").json()["data"]["hint"] is None


def test_g9_6(monkeypatch):
    r = _get(monkeypatch, [4.0, float("nan"), 5.0, float("inf"), 6.0], UOM="mm")
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 3 and m["n_null"] == 2
    assert np.isclose(d["cv"], 1.0 / 5.0)
