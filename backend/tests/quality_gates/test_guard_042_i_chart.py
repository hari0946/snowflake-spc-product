"""Guardrails item 42: I chart (individuals). One test per guardrail: test_g42_<n>."""
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc.charts_variables import i_chart_individuals as ic
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_E
from tests.test_charts_api import Q, frozen_row
from tests.test_i_chart import H, series


def test_g42_1(monkeypatch):
    with pytest.raises(InsufficientData) as e:
        ic([5.0])
    assert e.value.status_code == 422
    with pytest.raises(ZeroVariance):
        ic([5.0] * 6)
    FakeRepo(monkeypatch, values=[5.0], chart=chart_row())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


def test_g42_2(monkeypatch):
    rng = np.random.default_rng(5)
    ar = np.zeros(60)
    for i in range(1, 60):
        ar[i] = 0.8 * ar[i - 1] + rng.normal()
    noise = rng.normal(size=60)
    import pandas as pd
    wide = lambda: chart_row(BASELINE_TO=pd.Timestamp("2026-01-01 02:00"))      # noqa: E731  the baseline holds all 60 readings
    a = series(monkeypatch, 10 + ar, chart=wide()).json()["data"]["autocorrelation"]
    b = series(monkeypatch, 10 + noise, chart=wide()).json()["data"]["autocorrelation"]
    assert a["warning"] is True and abs(a["r1"]) > 0.5 and b["warning"] is False


def test_g42_3(monkeypatch):
    skewed = list(np.random.default_rng(4).lognormal(0, 1.0, 60))
    flat = series(monkeypatch, [10 + (i % 7) * 0.3 for i in range(60)]).json()["data"]
    sk = series(monkeypatch, skewed).json()["data"]
    assert sk["normality_warning"] is True
    assert sk["limits"][0]["ucl"] == flat["limits"][0]["ucl"] and sk["limits"][0]["cl"] == flat["limits"][0]["cl"]     # limits unchanged by the warning


def test_g42_4(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0 + i * 0.1 for i in range(10)], chart=chart_row(), limits=[])
    orig = fake._fetch_measurements

    async def two(*a, **k):
        res = await orig(*a, **k)
        df = res.frame.copy()
        df.loc[df.index[:3], "PRODUCT_ID"] = "OTHER"
        return type(res)(df, res.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", two)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 400 and r.json()["code"] == "MIXED_STREAMS"


def test_g42_5(monkeypatch):
    for bad in ("sloppy", "MR", "overall", ""):
        FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 for i in range(30)], chart=chart_row())
        with TestClient(app) as c:
            r = c.post(f"/api/v1/charts/10/limits/freeze?sigma_method={bad}", headers=H)
        assert r.status_code == 400, (bad, r.status_code, r.text)
    with pytest.raises(ValueError):
        ic([1.0, 2.0, 4.0], "sloppy")


def test_g42_6(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 for i in range(30)], chart=chart_row())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "viewer"}).status_code == 403
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 201 and len(fake.inserted_limits) == 1
    assert [a["actor"] for a in fake.audit_log if a["action"] == "LIMITS_FREEZE"] == ["alice"]
