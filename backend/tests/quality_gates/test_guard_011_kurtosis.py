"""Guardrails item 11: Excess kurtosis. One test per guardrail: test_g11_<n>."""
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_E

URL = "/api/v1/parameters/1/stats/kurtosis"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def test_g11_1(monkeypatch):
    r = _get(monkeypatch, [1.0, 2.0, 4.0])                                            # n = 3
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 4
    assert _get(monkeypatch, [1.0, 2.0, 4.0, 8.0]).status_code == 200


def test_g11_2(monkeypatch):
    r = _get(monkeypatch, [7.0, 7.0, 7.0, 7.0, 7.0])
    d = r.json()["data"]
    assert r.status_code == 200 and d["excess_kurtosis"] is None and d["reason_code"] == "ZERO_VARIANCE"
    assert "NaN" not in r.text and "Infinity" not in r.text


def test_g11_3(monkeypatch):
    d = _get(monkeypatch, SAMPLE_E).json()["data"]
    assert "max_abs_z" in d and d["max_abs_z"] is not None
    z = np.abs((SAMPLE_E - SAMPLE_E.mean()) / SAMPLE_E.std(ddof=1))
    assert abs(d["max_abs_z"] - float(z.max())) < 1e-12


def test_g11_4(monkeypatch):
    r = _get(monkeypatch, [1e200, -1e200, 3e200, 2e200, -4e200])                      # squares / fourth powers overflow
    d = r.json()["data"]
    assert r.status_code == 200 and d["excess_kurtosis"] is None and d["reason_code"] == "OVERFLOW"
    assert "NaN" not in r.text and "Infinity" not in r.text
    r = _get(monkeypatch, [2.0, 3.0, float("nan"), 4.0, 9.0, float("inf"), 5.0])
    assert r.json()["data"]["n"] == 5 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["excess_kurtosis"] is not None


def test_g11_5(monkeypatch):
    rng = np.random.default_rng(4)
    d29 = _get(monkeypatch, rng.normal(size=29)).json()["data"]
    d30 = _get(monkeypatch, rng.normal(size=30)).json()["data"]
    assert d29["classification"] is None and d29["hint"] == "too few readings to judge shape"
    assert d29["excess_kurtosis"] is not None
    assert d30["classification"] in ("light", "normal", "heavy") and d30["hint"] is None
    assert basic_stats.KURT_MIN_N_FOR_JUDGEMENT == basic_stats.SKEW_MIN_N_FOR_JUDGEMENT == 30
