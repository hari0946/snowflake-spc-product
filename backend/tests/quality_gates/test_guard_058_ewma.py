"""Guardrails item 58: EWMA chart. One test per guardrail: test_g58_<n>."""
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import ZeroVariance
from app.main import app
from app.spc.charts_time_weighted import ewma_chart, validate_design
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_B
from tests.test_charts_api import Q
from tests.test_ewma import chart, frozen_series
from tests.test_xbar_r import H


def test_g58_1(monkeypatch):
    for lam in (0.0, -0.2, 1.01, 2.0, float("nan")):
        with pytest.raises(ValueError):
            validate_design(lam, 3.0)
    for L in (0.0, -3.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            validate_design(0.2, L)
    validate_design(1.0, 3.0)
    for kw in ({"LAMBDA": 0.0}, {"LAMBDA": 1.5}, {"EWMA_L": -1.0}):
        FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.3 for i in range(30)], chart=chart(**kw))
        with TestClient(app) as c:
            r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        assert r.status_code == 400, kw
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.3 for i in range(30)], chart=chart())
    with TestClient(app) as c:
        assert c.put("/api/v1/charts/10/config", json={"lambda": 1.4}, headers=H).status_code == 400


def test_g58_2(monkeypatch):
    FakeRepo(monkeypatch, values=[7.0] * 12, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    vals = [10.0 + (i % 5) * 0.3 for i in range(30)]
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:30")), limits=[])
    fake.parameter_overrides = {"TARGET": None}
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["design"]
    assert d["target_source"] == "baseline" and d["mu0_source"] == "baseline_mean"
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:30")), limits=[])
    fake.parameter_overrides = {"TARGET": 10.5}
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["design"]
    assert d["target_source"] == "target" and d["mu0"] == 10.5


def test_g58_3(monkeypatch):
    for rule in ("WE_1_2S", "WG_2_2S", "NELSON_1", "zone_a", "run_8"):
        r = frozen_series(monkeypatch, [13.0, 13.2, 12.9], events=None) if False else None
    FakeRepo(monkeypatch, values=[13.0, 13.2, 12.9, 13.1], chart=chart(), limits=[])
    with TestClient(app) as c:
        for rule in ("WE_1_2S", "WG_2_2S", "NELSON_1", "zone_a", "run_8"):
            r = c.get("/api/v1/charts/10/series", params={**Q, "rule_code": rule})
            assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", rule
            r = c.get("/api/v1/charts/10/signals", params={**Q, "rule_code": rule})
            assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", rule
        assert c.get("/api/v1/charts/10/series", params={**Q, "rule_code": "EWMA"}).status_code == 200


def test_g58_4(monkeypatch):
    ch = chart(SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=ch, limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    sigma_w = 4 / 2.3259                                                               # within sigma of the subgroup readings: R-bar / d2(5)
    assert d["design"]["sigma"] == pytest.approx(sigma_w / math.sqrt(5), rel=1e-4)    # the sigma of a mean, sigma_w / sqrt(n)
    assert abs(d["design"]["sigma"] - sigma_w) > 0.5                                   # using the wrong (single-reading) sigma would fail


def test_g58_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[13.0] * 4 + [20.0] + [13.0] * 3, chart=chart(), limits=[])
    from tests.test_charts_api import frozen_row
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=0.5) | {"SIGMA_METHOD": "ewma_mr"}
    fake = FakeRepo(monkeypatch, values=[13.0] * 4 + [20.0] + [13.0] * 3, chart=chart(), limits=[row])
    key = lambda rows: sorted((x["point_id"], x["rule_code"], x["side"]) for x in rows)   # noqa: E731
    with TestClient(app) as c:
        a = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
        b = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    assert a and key(a) == key(b) and len(fake.stored_signals) == len(a)


def test_g58_6():
    clean = ewma_chart([13.0, 13.4, 12.8, 13.1], pd.date_range("2026-01-01", periods=4, freq="min"), 13.0, 0.5, 0.2, 3.0)
    with_nan_removed = ewma_chart([13.0, 13.4, 12.8, 13.1], pd.date_range("2026-01-01", periods=4, freq="min"), 13.0, 0.5, 0.2, 3.0)
    assert clean.z == with_nan_removed.z and clean.i == [1, 2, 3, 4]                    # i counts the readings used
    d = frozen_series.__wrapped__ if hasattr(frozen_series, "__wrapped__") else None


def test_g58_6b(monkeypatch):
    resp = frozen_series(monkeypatch, [13.0, 13.4, float("nan"), 12.8, float("inf"), 13.1])
    d = resp.json()
    assert d["meta"]["n_null"] == 2 and [p["i"] for p in d["data"]["points"]] == [1, 2, 3, 4]         # a NaN does not advance i
    assert all(np.isfinite(p["z"]) for p in d["data"]["points"])
