"""Guardrails item 19: Confidence interval for the mean. One test per guardrail: test_g19_<n>."""
import json

import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/mean-ci"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, params=None, cfg=None, **overrides):
    fake = FakeRepo(monkeypatch, values=values)
    fake.parameter_overrides = overrides
    if cfg is not None:
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], **cfg}))
    with TestClient(app) as c:
        return c.get(URL, params={**Q, **(params or {})})


def test_g19_1(monkeypatch):
    for bad in ("0", "1", "-0.5", "nan", "abc", "1.5", "inf"):
        r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], {"confidence": bad})
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", (bad, r.status_code, r.text)
    r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], {"confidence": "95"})
    assert r.status_code == 400 and "0.95" in r.json()["detail"] and "percentage" in r.json()["detail"]
    assert _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], {"confidence": "0.99"}).status_code == 200


def test_g19_2(monkeypatch):
    r = _get(monkeypatch, [3.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    d = _get(monkeypatch, [5.0, 5.0, 5.0, 5.0]).json()["data"]
    assert d["lower"] == d["upper"] == d["mean"] == 5.0 and d["half_width"] == 0.0
    assert d["note"] == "zero spread: the interval has zero width"


def test_g19_3(monkeypatch):
    rng = np.random.default_rng(5)
    x = np.zeros(60)
    for i in range(1, 60):
        x[i] = 0.8 * x[i - 1] + rng.normal()
    a = _get(monkeypatch, x, cfg={"AUTOCORR_R1_LIMIT": 0.5}).json()["data"]
    b = _get(monkeypatch, x, cfg={"AUTOCORR_R1_LIMIT": 0.99}).json()["data"]
    assert a["independence_warning"] is True and b["independence_warning"] is False
    assert (a["lower"], a["upper"], a["half_width"]) == (b["lower"], b["upper"], b["half_width"])   # never widened


def test_g19_4(monkeypatch):
    d = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], TARGET=None).json()["data"]
    assert d["target"] is None and d["target_inside"] is None
    d = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], TARGET=2.5).json()["data"]
    assert d["target_inside"] is True


def test_g19_5(monkeypatch):
    from scipy import stats
    monkeypatch.setattr(stats.t, "ppf", lambda *a, **k: float("nan"))
    r = basic_stats.confidence_interval_for_the_mean([1.0, 2.0, 4.0])
    assert r.lower is None and r.upper is None and r.t_crit is None and r.reason_code == "QUANTILE_UNDEFINED"
    resp = _get(monkeypatch, [1.0, 2.0, 4.0])
    assert resp.status_code == 200 and "NaN" not in resp.text and "Infinity" not in resp.text
    assert resp.json()["data"]["reason_code"] == "QUANTILE_UNDEFINED" and resp.json()["data"]["lower"] is None
