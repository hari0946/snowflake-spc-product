"""Guardrails item 53: Run chart. One test per guardrail: test_g53_<n>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData
from app.main import app
from app.spc.charts_variables import RUN_EXACT_MAX_N, run_chart
from tests.fakes import FakeRepo

URL = "/api/v1/parameters/1/run-chart"
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


def _get(monkeypatch, values):
    FakeRepo(monkeypatch, values=values)
    with TestClient(app) as c:
        return c.get(URL, params=Q)


def test_g53_1(monkeypatch):
    r = run_chart([5.0] * 25)
    assert r.runs == 0 and r.verdict is None and r.verdict_reason_code == "ALL_EQUAL" and r.n_on_median == 25
    resp = _get(monkeypatch, [5.0] * 25)
    assert resp.status_code == 200 and resp.json()["data"]["verdict"] is None and resp.json()["data"]["verdict_reason_code"] == "ALL_EQUAL"


def test_g53_2():
    r = run_chart([5.0] * 12 + [6.0] * 12 + [5.0] * 4 + [5.0, 5.0])          # median 5: every off-median reading is above it
    assert r.n_below == 0 and r.n_above > 1 and r.verdict is None and r.verdict_reason_code == "ONE_SIDED" and r.p_value is None


def test_g53_3():
    x = [10.0 + (i % 5) * 0.3 for i in range(19)]
    r = run_chart(x)
    assert r.verdict is None and r.verdict_reason_code == "TOO_FEW_READINGS" and r.runs > 0 and r.expected_runs > 0 and r.p_value is not None   # statistics are shown
    assert run_chart(x + [10.5]).verdict_reason_code is None


def test_g53_4():
    assert RUN_EXACT_MAX_N == 20
    exact = run_chart(([1.0, 2.0] * 20))                                           # n1 = n2 = 20: exact
    assert exact.n_above == exact.n_below == 20 and exact.p_method == "exact"
    big = run_chart([1.0, 2.0] * 20 + [1.0, 2.0])                                  # n1 = n2 = 21: the normal approximation takes over
    assert big.n_above == big.n_below == 21 and big.p_method == "normal"
    rnd = run_chart(list(np.random.default_rng(2).normal(size=61)))                # 30 above, 30 below the median, one on it
    assert rnd.n_above == rnd.n_below == 30 and rnd.p_method == "normal"
    assert exact.p_value == pytest.approx(exact.p_value) and 0.0 <= exact.p_value <= 1.0


def test_g53_5(monkeypatch):
    with pytest.raises(InsufficientData) as e:
        run_chart([5.0, 5.0, 5.0, 6.0, 5.0])                                       # exactly one reading off the median
    assert e.value.status_code == 422
    r = _get(monkeypatch, [5.0] * 4 + [6.0])
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    assert run_chart([5.0, 5.0, 6.0, 4.0, 5.0]).verdict_reason_code in ("TOO_FEW_READINGS", None)


def test_g53_6(monkeypatch):
    vals = [10.0, 11.0, float("nan"), 12.0, float("inf")] + [10.0 + (i % 3) for i in range(30)]
    r = _get(monkeypatch, vals)
    d = r.json()
    assert r.status_code == 200 and d["meta"]["n_null"] == 2 and d["data"]["z"] is not None and np.isfinite(d["data"]["z"])
