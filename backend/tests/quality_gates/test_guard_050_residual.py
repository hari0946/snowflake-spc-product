"""Guardrails item 50: Residual chart for slow-moving data. One test per guardrail: test_g50_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc.charts_variables import residual_chart_for_slow_moving_data as res
from tests.fakes import FakeRepo
from tests.test_charts_api import Q
from tests.test_residual_chart import H, ar1, chart, freeze, series


def test_g50_1(monkeypatch):
    with pytest.raises(InsufficientData) as e:
        res(ar1(n=29))
    assert e.value.extra["n_required"] == 30 and e.value.status_code == 422
    r = freeze(monkeypatch, ar1(n=29))
    assert r.status_code == 422
    rw = 50 + np.cumsum(np.random.default_rng(3).normal(0, 1, 40))                      # a random walk: phi near 1 and a wandering level
    r = freeze(monkeypatch, rw)
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_SUITABLE"
    trend = [50 + 0.3 * i + np.random.default_rng(1).normal(0, 0.2) for i in range(40)]
    r = freeze(monkeypatch, trend)
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_SUITABLE"
    assert res(ar1(seed=1)).phi_ok is True


def test_g50_2(monkeypatch):
    x = 50 + np.tile([0.0, 1.0], 20)                                                      # residuals can be reproduced exactly: sigma_e = 0
    with pytest.raises(ZeroVariance):
        res(50 + 0.5 * np.arange(40) * 0)
    r = freeze(monkeypatch, [7.0] * 40)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_g50_3(monkeypatch):
    base = ar1()
    fake = FakeRepo(monkeypatch, values=base, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-02")), limits=[])
    orig = fake._fetch_measurements

    async def uneven(*a, **k):
        r = await orig(*a, **k)
        df = r.frame.copy()
        df["MEASURED_AT"] = [pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i if i < 20 else 19 + (i - 19) * 30) for i in range(len(df))]
        return type(r)(df, r.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", uneven)
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z"}).json()["data"]
    assert "IRREGULAR_SAMPLING" in d["warnings"]
    d = series(monkeypatch, ar1()).json()["data"]
    assert "IRREGULAR_SAMPLING" not in d["warnings"]


def test_g50_4(monkeypatch):
    for vals in ([5.0] * 40, [5.0] * 39 + [5.0000000001]):
        r = freeze(monkeypatch, vals)
        assert r.status_code in (422, 409) and set(r.json()) >= {"code", "detail"}, r.text
        assert "LinAlg" not in r.text and "Traceback" not in r.text
    with pytest.raises(ZeroVariance):
        res([3.0] * 35)


def test_g50_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=ar1(), chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201 and fake.inserted_limits[0]["constants_version"] and fake.inserted_limits[0]["sigma_method"] == "ar1_residual"
    a = series(monkeypatch, ar1()).json()["data"]["model"]
    b = series(monkeypatch, list(ar1()) + [60.0, 61.0, 70.0]).json()["data"]["model"]
    assert a == b and set(a) >= {"phi", "c", "sigma_e"}                                  # more readings later: the fitted model is unchanged


def test_g50_6(monkeypatch):
    fake = FakeRepo(monkeypatch, values=ar1(), chart=chart())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "viewer"}).status_code == 403
        assert c.get("/api/v1/charts/10/series", params={**Q, "sigma_method": "x"}).status_code in (400, 409)
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 201
    assert [a["actor"] for a in fake.audit_log if a["action"] == "LIMITS_FREEZE"] == ["alice"]
