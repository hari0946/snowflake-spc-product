"""Guardrails item 8: Standard error of the mean. One test per guardrail: test_g8_<n>."""
import json
import logging

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.appconfig import AppConfigError
from app.main import app
from app.spc import basic_stats
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/stats/sem"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values, cfg=None):
    FakeRepo(monkeypatch, values=values)
    if cfg is not None:
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], **cfg}))
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def _ar1(n=60, phi=0.8, seed=5):
    rng = np.random.default_rng(seed)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.normal()
    return x


def test_g8_1(monkeypatch):
    r = _get(monkeypatch, [2.0])
    assert r.status_code == 422 and r.json()["n_found"] == 1 and r.json()["n_required"] == 2
    r = _get(monkeypatch, [4.0, 4.0, 4.0, 4.0])
    d = r.json()["data"]
    assert r.status_code == 200 and d["sem"] == 0.0 and d["hint"] == "zero spread"


def test_g8_2(monkeypatch):
    x = _ar1()
    warned = _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": 0.5}).json()["data"]
    quiet = _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": 0.99}).json()["data"]
    assert warned["independence_warning"] is True and quiet["independence_warning"] is False
    assert warned["sem"] == quiet["sem"] == basic_stats.sample_standard_deviation(x) / np.sqrt(len(x))   # no silent inflation
    assert warned["s"] == quiet["s"]


def test_g8_3(monkeypatch, caplog):
    x = _ar1(seed=11)
    r1 = basic_stats.standard_error_of_the_mean(x).r1
    tight = _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": round(r1 - 0.05, 2)}).json()["data"]["independence_warning"]
    loose = _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": min(0.99, round(r1 + 0.05, 2))}).json()["data"]["independence_warning"]
    assert tight is True and loose is False                                          # the threshold comes from APP_CONFIG
    with caplog.at_level(logging.INFO, logger="app.appconfig"):
        r = _get(monkeypatch, x, {})
    assert r.status_code == 200 and "AUTOCORR_R1_LIMIT not set" in caplog.text and "0.5" in caplog.text
    assert r.json()["data"]["independence_warning"] is (abs(r1) > 0.5)               # documented default 0.5
    with pytest.raises(AppConfigError):                                              # a bad value is a configuration error
        _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": "high"})


def test_g8_4(monkeypatch):
    r = _get(monkeypatch, [3.0, 5.0])
    d = r.json()["data"]
    assert r.status_code == 200 and d["r1"] is None and d["r1_reason_code"] == "AUTOCORR_NOT_ASSESSED"
    assert d["independence_warning"] is False and d["sem"] == 1.0
    assert basic_stats.standard_error_of_the_mean([1.0, 2.0, 4.0]).r1_reason_code == "N_TOO_SMALL"


def test_g8_5(monkeypatch):
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf")])
    d, m = r.json()["data"], r.json()["meta"]
    assert r.status_code == 200 and d["n"] == 3 and d["s"] == 2.0 and m["n_null"] == 2
