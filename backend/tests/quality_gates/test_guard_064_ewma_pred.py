"""Guardrails item 64: EWMA prediction chart. One test per guardrail: test_g64_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_time_weighted import PRED_LAMBDA_BOUNDS, ewma_prediction_chart, fit_ewma_lambda
from tests.fakes import FakeRepo
from tests.test_charts_api import Q
from tests.test_ewma_prediction import chart, series_values
from tests.test_xbar_r import H


def test_g64_1(monkeypatch):
    with pytest.raises(InsufficientData) as e:
        ewma_prediction_chart(series_values(29), 0.3)
    assert e.value.extra["n_required"] == 30 and e.value.status_code == 422
    with pytest.raises(InsufficientData):
        fit_ewma_lambda(series_values(29))
    FakeRepo(monkeypatch, values=series_values(29), chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:29")))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/model/fit", headers=H).status_code == 422


def test_g64_2(monkeypatch):
    assert PRED_LAMBDA_BOUNDS == (0.05, 0.95)
    FakeRepo(monkeypatch, values=series_values(), chart=chart())
    with TestClient(app) as c:
        for lam in (0.04, 0.96, 1.0, 0.0, -0.1):
            r = c.put("/api/v1/charts/10/config", json={"lambda": lam}, headers=H)
            assert r.status_code == 400, lam
        for lam in (0.05, 0.5, 0.95):
            assert c.put("/api/v1/charts/10/config", json={"lambda": lam}, headers=H).status_code == 200, lam
    fit = fit_ewma_lambda(series_values())
    assert PRED_LAMBDA_BOUNDS[0] <= fit.lam <= PRED_LAMBDA_BOUNDS[1]


def test_g64_3(monkeypatch):
    rw = list(50 + np.cumsum(np.random.default_rng(3).normal(0, 1, 400)))                 # a random walk: the fit runs to the upper bound
    fit = fit_ewma_lambda(rw)
    assert fit.at_bound and fit.bound == "upper"
    FakeRepo(monkeypatch, values=rw, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 07:00")))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/model/fit", headers=H)
    assert r.status_code == 200 and r.json()["data"]["warnings"] == ["RANDOM_WALK"]
    FakeRepo(monkeypatch, values=rw, chart=chart(LAMBDA=0.95, BASELINE_TO=pd.Timestamp("2026-01-01 07:00")), limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={**Q, "to": "2027-01-01T00:00:00Z"}).json()["data"]
    assert "RANDOM_WALK" in d["warnings"]
    FakeRepo(monkeypatch, values=series_values(), chart=chart(LAMBDA=0.3), limits=[])
    with TestClient(app) as c:
        assert "RANDOM_WALK" not in c.get("/api/v1/charts/10/series", params=Q).json()["data"]["warnings"]


def test_g64_4():
    x = np.array(series_values(60))
    base = ewma_prediction_chart(x, 0.3)
    e = np.asarray(base.error)
    assert base.sigma_e == pytest.approx(float(np.mean(np.abs(np.diff(e))) / constants.d2(2)), rel=1e-12)       # MR-bar of the errors / d2(2)
    old = x.copy()
    old[30] += 15.0                                                                    # one outlier
    out = ewma_prediction_chart(old, 0.3)
    e2 = np.asarray(out.error)
    rms = lambda v: float(np.sqrt(np.sum(v * v) / len(v)))                              # noqa: E731  sqrt(SSE / n): the estimator that must NOT be used
    assert out.sigma_e / base.sigma_e < rms(e2) / rms(e)                               # the outlier inflates sigma_e less than sqrt(SSE / n)
    assert out.sigma_e != pytest.approx(rms(e2), rel=0.05)


def test_g64_5():
    with pytest.raises(ZeroVariance):
        ewma_prediction_chart([10.0] * 40, 0.3)
    flat = [5.0 + 0.0 * i for i in range(35)]
    with pytest.raises(ZeroVariance):
        fit_ewma_lambda(flat) if False else ewma_prediction_chart(flat, 0.5, z0=5.0)


def test_g64_6(monkeypatch):
    from app.errors import OptimiserFailed
    from app.spc import charts_time_weighted as tw
    with pytest.raises(OptimiserFailed) as e:
        fit_ewma_lambda(series_values(), max_seconds=0.0)
    assert e.value.status_code == 422 and e.value.code == "OPTIMISER_FAILED" and e.value.extra["reason_code"] == "TIMEOUT"
    assert tw.FIT_MAX_ITERATIONS == 40 and tw.FIT_MAX_SECONDS > 0
    monkeypatch.setattr(tw, "_prediction_errors", lambda x, l, z0: ([0.0] * len(x), [float("nan")] * len(x), [0.0] * len(x)))
    with pytest.raises(OptimiserFailed) as e:
        fit_ewma_lambda(series_values())
    assert e.value.extra["reason_code"] == "NON_FINITE"
    monkeypatch.undo()
    FakeRepo(monkeypatch, values=series_values(), chart=chart())
    monkeypatch.setattr(tw, "FIT_MAX_SECONDS", 0.0)
    monkeypatch.setattr(tw.fit_ewma_lambda, "__defaults__", (None, tw.PRED_MIN_N, 0.0))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/model/fit", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "OPTIMISER_FAILED" and r.json()["reason_code"] == "TIMEOUT"
