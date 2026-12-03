"""Guardrails item 22: Prediction interval. One test per guardrail: test_g22_<n>."""
import numpy as np
from fastapi.testclient import TestClient
from scipy import stats

from app.main import app
from app.models.basic_stats import PredOut
from app.spc import basic_stats
from tests.fakes import FakeRepo
from tests.fixtures import SAMPLE_E
from tests.test_logic_routes import client as chart_client

URL = "/api/v1/parameters/1/stats/prediction-interval"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, params=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_g22_1(monkeypatch):
    r = _get(monkeypatch, [4.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    d = _get(monkeypatch, [6.0, 6.0, 6.0, 6.0]).json()["data"]
    assert d["lower"] == d["upper"] == 6.0 and d["half_width"] == 0.0


def test_g22_2(monkeypatch):
    for bad in ("0", "1", "-0.2", "1.5", "nan", "abc", "95"):
        r = _get(monkeypatch, [1.0, 2.0, 3.0], {"confidence": bad})
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad
    assert _get(monkeypatch, [1.0, 2.0, 3.0], {"confidence": "0.9"}).status_code == 200


def test_g22_3(monkeypatch):
    assert _get(monkeypatch, SAMPLE_E).json()["data"]["normality_warning"] is True
    assert _get(monkeypatch, np.random.default_rng(2).normal(10, 1, 30)).json()["data"]["normality_warning"] is False


def test_g22_4(monkeypatch):
    d = _get(monkeypatch, [1.0, 2.0, 4.0, 3.0]).json()["data"]
    assert d["label"] == "single future observation"
    names = set(PredOut.model_fields)
    forbidden = {"coverage", "proportion", "proportion_covered", "k", "k_howe", "k_exact", "k_method", "percent", "percentage",
                 "population", "share", "tolerance", "tolerance_interval", "p", "gamma"}
    assert names.isdisjoint(forbidden), names & forbidden
    assert not any("toler" in n or "coverage" in n or "proportion" in n for n in names) and set(d) == names


def test_g22_5(monkeypatch):
    # no chart covering the window: the band is not shown as a forecast
    d = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0]).json()["data"]
    assert d["stability_result"]["stability_ok"] is False and d["stability_gate"] == "unknown"
    # a trending series on a chart with frozen limits: unstable, and the result says so
    from tests.test_logic_routes import QE
    trending = [10.0 + 0.5 * i for i in range(25)]
    fake, c = chart_client(monkeypatch, trending)
    fake.parameter_overrides = {}
    with c:
        r = c.get(URL, params={**Q, "to": "2027-12-31T00:00:00Z"})
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["stability_result"]["stability"] in ("unstable", "unknown")
    assert d["stability_result"]["stability_ok"] is False and d["stability_result"]["capability_flag"] == "not_predictive"
    assert d["stability_gate"] == d["stability_result"]["stability"]


def test_g22_6(monkeypatch):
    monkeypatch.setattr(stats.t, "ppf", lambda *a, **k: float("inf"))
    r = basic_stats.prediction_interval([1.0, 2.0, 4.0])
    assert r.lower is None and r.upper is None and r.half_width is None and r.reason_code == "QUANTILE_UNDEFINED"
    resp = _get(monkeypatch, [1.0, 2.0, 4.0])
    assert resp.status_code == 200 and "Infinity" not in resp.text and "NaN" not in resp.text
    assert resp.json()["data"]["reason_code"] == "QUANTILE_UNDEFINED"
