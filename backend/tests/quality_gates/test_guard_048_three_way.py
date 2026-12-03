"""Guardrails item 48: Three-way chart (between and within). One test per guardrail: test_g48_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput, ZeroVariance
from app.main import app
from app.spc.charts_variables import three_way_chart_between_and_within as tw
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row
from tests.test_xbar_r import H


def chart(**kw):
    base = dict(CHART_TYPE="THREE_WAY", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    return chart_row(**{**base, **kw})


def test_g48_1():
    with pytest.raises(InvalidInput):
        tw([1.0, 2.0, 3.0], [np.nan] * 3, [np.nan] * 3, [1, 1, 1])
    r = tw([10.0, 11.0, 10.5, 10.8], [1.0, 1.2, 0.9, 1.1], [0.4, 0.5, 0.4, 0.4], [5, 5, 4, 5])                  # unequal sizes
    assert r.approximate is True and r.within_method == "pooled" and r.n == pytest.approx(4 / (3 / 5 + 1 / 4), rel=1e-12)    # harmonic mean of the sizes
    assert tw([10.0, 11.0, 10.5], [1.0, 1.2, 0.9], [0.4, 0.5, 0.4], [5, 5, 5]).approximate is False


def test_g48_2(monkeypatch):
    for k in (0, 1, 2):
        with pytest.raises(InsufficientData) as e:
            tw([10.0 + i for i in range(k)], [1.0] * k, [0.4] * k, [5] * k)
        assert e.value.extra["n_required"] == 3
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.3 for i in range(10)], chart=chart())                     # two subgroups of five
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


def test_g48_3():
    r = tw([10.0, 10.0, 10.0, 10.0], [1.0, 1.2, 0.9, 1.1], [0.4, 0.5, 0.4, 0.4], [5, 5, 5, 5])                    # identical subgroup means
    assert r.between_clamped is True and r.sigma_between == 0.0 and np.isfinite(r.sigma_bw)
    low = tw([10.0, 10.01, 10.0, 10.02], [3.0, 3.2, 2.9, 3.1], [1.2, 1.3, 1.2, 1.2], [5, 5, 5, 5])                # sigma_xbar below sigma_w / sqrt(n): negative excess
    assert low.between_clamped is True and low.sigma_between == 0.0 and not np.isnan(low.pct_between)


def test_g48_4(monkeypatch):
    # all-zero spread: the baseline cannot give sigma_w; the within panel says so instead of returning NaN / an error
    flat = [4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5
    row = frozen_row("2026-01-01 00:00", None, 1, cl=4.4, sigma=0.3) | {"SIGMA_METHOD": "three_way"}
    FakeRepo(monkeypatch, values=flat, chart=chart(), limits=[row])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params={**Q, "panel": "within"})
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["reason_code"] == "SIGMA_W_UNAVAILABLE" and "NaN" not in r.text and all(p["ucl"] is None for p in d["points"])
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 + (i // 5) * 0.05 for i in range(20)], chart=chart(), limits=[row])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params={**Q, "panel": "within"}).json()["data"]["reason_code"] is None


def test_g48_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 + (i // 5) * 0.2 for i in range(100)], chart=chart())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        bad = c.get("/api/v1/charts/10/series", params={**Q, "panel": "nonsense"})
    assert r.status_code == 201 and len(fake.inserted_limits) == 1 and bad.status_code == 400
    assert [a["actor"] for a in fake.audit_log if a["action"] == "LIMITS_FREEZE"] == ["alice"]
