"""Guardrails item 20: Confidence interval for the standard deviation. One test per guardrail: test_g20_<n>."""
import numpy as np
from fastapi.testclient import TestClient
from scipy import stats

from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_E

URL = "/api/v1/parameters/1/stats/sigma-ci"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, params=None):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_g20_1(monkeypatch):
    r = _get(monkeypatch, [2.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    r = _get(monkeypatch, [3.0, 3.0, 3.0, 3.0])
    d = r.json()["data"]
    assert r.status_code == 200 and d["lower"] == 0.0 and d["upper"] == 0.0 and d["reason_code"] == "ZERO_VARIANCE"
    assert "zero variance" in d["note"] and "Infinity" not in r.text and "NaN" not in r.text


def test_g20_2(monkeypatch):
    for bad in ("0", "1", "-1", "nan", "abc", "95"):
        r = _get(monkeypatch, [1.0, 2.0, 4.0, 8.0], {"confidence": bad})
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad
    assert _get(monkeypatch, [1.0, 2.0, 4.0, 8.0], {"confidence": "0.9"}).status_code == 200


def test_g20_3(monkeypatch):
    d = _get(monkeypatch, SAMPLE_E).json()["data"]
    assert d["normality_warning"] is True                                            # the outlier of 20 makes Sample E skewed
    d = _get(monkeypatch, np.random.default_rng(3).normal(10, 1, 40)).json()["data"]
    assert d["normality_warning"] is False


def test_g20_4(monkeypatch):
    r = basic_stats.confidence_interval_for_the_standard_deviation([1.0, 2.0], confidence=1 - 1e-16)       # df = 1, alpha tiny
    assert r.upper is None or np.isfinite(r.upper)
    monkeypatch.setattr(stats.chi2, "ppf", lambda q, df: 0.0 if q < 0.5 else 3.0)                          # underflow to 0
    r = basic_stats.confidence_interval_for_the_standard_deviation([1.0, 2.0])
    assert r.upper is None and r.reason_code == "QUANTILE_UNDEFINED" and r.upper_over_lower is None
    resp = _get(monkeypatch, [1.0, 2.0])
    assert resp.status_code == 200 and "Infinity" not in resp.text and resp.json()["data"]["upper"] is None


def test_g20_5(monkeypatch):
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf"), 9.0])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 4 and m["n_null"] == 2 and np.isfinite(d["lower"])
