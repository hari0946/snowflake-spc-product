"""Guardrails item 59: EWMA steady-state limits. One test per guardrail: test_g59_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import ZeroVariance
from app.main import app
from app.spc.charts_time_weighted import ewma_chart, ewma_steady_state_limits as ss, validate_design
from tests.fakes import FakeRepo
from tests.test_charts_api import Q, frozen_row
from tests.test_ewma import chart, frozen_series


def test_g59_1(monkeypatch):
    for lam in (0.0, 0.009, -0.1, 1.2, float("nan")):
        with pytest.raises(ValueError):
            ss(13.0, 1.5, lam, 3.0)
    ss(13.0, 1.5, 0.01, 3.0)
    FakeRepo(monkeypatch, values=[10.0] * 5, chart=chart(LAMBDA=None, EWMA_L=None))
    with TestClient(app) as c:
        for lam in (0.005, 1.2, 0, -1):
            assert c.put("/api/v1/charts/10/config", json={"lambda": lam}, headers={"X-User": "a", "X-Role": "quality_engineer"}).status_code == 400, lam


def test_g59_2():
    for sigma in (0.0,):
        with pytest.raises(ZeroVariance):
            ss(13.0, sigma, 0.2, 3.0)
    with pytest.raises(ValueError):
        ss(13.0, float("nan"), 0.2, 3.0)
    with pytest.raises(ZeroVariance):
        ewma_chart([13.0, 13.2], pd.date_range("2026-01-01", periods=2, freq="min"), 13.0, 0.0, 0.2, 3.0, limit_form="steady_state")


def test_g59_3(monkeypatch):
    vals = [13.0 + (i % 3) * 0.1 for i in range(20)]
    t = pd.date_range("2026-01-01", periods=20, freq="min")
    r = ewma_chart(vals, t, 13.0, 1.5, 0.2, 3.0, limit_form="steady_state")
    ex = ewma_chart(vals, t, 13.0, 1.5, 0.2, 3.0)
    conv = ss(13.0, 1.5, 0.2, 3.0).converged_at_i                                       # 9
    assert conv == 9
    assert r.ucl[:conv - 1] == ex.ucl[:conv - 1]                                        # before converged_at_i: the route switches to the exact limits
    assert all(abs(u - 14.5) < 1e-12 for u in r.ucl[conv - 1:])                         # from converged_at_i on: the constant steady-state limits
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5) | {"SIGMA_METHOD": "ewma_mr"}
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={**Q, "limit_form": "steady_state", "to": "2026-01-02T00:00:00Z"}).json()["data"]
    assert d["points"][0]["ucl"] != 14.5 and d["points"][conv - 1]["ucl"] == pytest.approx(14.5) and d["design"]["converged_at_i"] == conv


def test_g59_4():
    for L in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ss(13.0, 1.5, 0.2, L)
        with pytest.raises(ValueError):
            validate_design(0.2, L)
    assert ss(13.0, 1.5, 0.2, 2.962).ucl > 13.0


def test_g59_5():
    a = ss(13.0, 1.5, 0.2, 3.0)
    b = ss(13.0, 1.5, 0.2, 3.0)
    assert a == b and a.ucl == pytest.approx(13.0 + 3.0 * 1.5 * np.sqrt(0.2 / 1.8))        # pure: same input, same output, nothing stored
    import inspect
    from app.spc import charts_time_weighted as m
    src = inspect.getsource(m.ewma_steady_state_limits)
    assert "global " not in src and "repo" not in src
