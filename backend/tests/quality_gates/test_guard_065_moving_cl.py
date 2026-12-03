"""Guardrails item 65: Moving centre-line EWMA. One test per guardrail: test_g65_<n>."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_time_weighted import ewma_prediction_chart, moving_centre_line_ewma
from tests.fakes import FakeRepo
from tests.test_charts_api import Q, frozen_row
from tests.test_ewma_prediction import chart, series_values
from tests.test_xbar_r import H

T = pd.date_range("2026-01-01", periods=10, freq="min")


def _series(monkeypatch, values, view="moving_cl", target=None, chart_kw=None, sigma=1.0):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=sigma) | {"SIGMA_METHOD": "ewma_pred"}
    fake = FakeRepo(monkeypatch, values=values, chart=chart(LAMBDA=0.3, BASELINE_TO=pd.Timestamp("2026-01-01 00:40"), **(chart_kw or {})), limits=[row])
    fake.parameter_overrides = {"TARGET": target}
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params={**Q, "view": view, "to": "2027-01-01T00:00:00Z"})


def test_g65_1():
    r = moving_centre_line_ewma([12.0, 13.0, 14.0], 0.5, 10.0, 1.0)
    assert r.forecast[0] == 10.0 and r.error[0] == 2.0 and r.forecast[1] == pytest.approx(0.5 * 12.0 + 0.5 * 10.0)      # the first point is forecast by z0
    with pytest.raises(InsufficientData) as e:
        ewma_prediction_chart(series_values(29), 0.3)
    assert e.value.extra["n_required"] == 30


def test_g65_2(monkeypatch):
    drift = [50.0 + 0.05 * i + (0.3 if i % 2 else -0.3) for i in range(60)]             # a slow drift away from the target
    d = _series(monkeypatch, drift, target=50.0, sigma=0.6).json()["data"]
    assert d["level_alert"] is not None and d["level_alert"]["alert"] is True and d["level_alert"]["deviation"] > d["level_alert"]["band"] > 0
    assert not [s for p in d["points"] for s in p["signals"]]                           # the moving centre line follows the drift: no signal
    flat = _series(monkeypatch, [50.0 + (0.3 if i % 2 else -0.3) for i in range(60)], target=50.0, sigma=0.6).json()["data"]
    assert flat["level_alert"]["alert"] is False
    assert _series(monkeypatch, drift, target=None).json()["data"]["level_alert"] is None
    assert "level_alert" in SeriesOut.model_fields


def test_g65_3(monkeypatch):
    for lam in (0.0, 1.0, 1.2, -0.3, float("nan")):
        with pytest.raises(ValueError):
            moving_centre_line_ewma([10.0], lam if lam != 1.0 else 1.5, 10.0, 1.0)
    FakeRepo(monkeypatch, values=series_values(), chart=chart())
    with TestClient(app) as c:
        for lam in (0.0, 1.0, 1.2, -0.3):
            assert c.put("/api/v1/charts/10/config", json={"lambda": lam}, headers=H).status_code == 400, lam


def test_g65_4():
    with pytest.raises(ZeroVariance):
        ewma_prediction_chart([10.0] * 35, 0.3)


def test_g65_5(monkeypatch):
    vals = series_values(40)
    a = _series(monkeypatch, vals).json()["data"]
    b = _series(monkeypatch, vals + [90.0, 91.0, 92.0]).json()["data"]
    assert a["limits"][0]["sigma"] == b["limits"][0]["sigma"] == 1.0 and a["model"] == b["model"]       # Phase II never refits lambda or sigma_e
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:40")))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/model/fit", headers=H)
    assert r.status_code == 200 and fake.audit_log[-1]["action"] == "MODEL_FIT"          # fitting is an explicit, audited step


def test_g65_6(monkeypatch):
    vals = series_values(40)
    fake = FakeRepo(monkeypatch, values=vals[:20] + [500.0] + vals[20:], chart=chart(LAMBDA=0.3, BASELINE_TO=pd.Timestamp("2026-01-01 00:41")), limits=[])
    fake.excluded_ids = [1020]
    fake.exclusion_reasons = {1020: "gauge fault, reading discarded"}
    with TestClient(app) as c:
        with_excl = c.get("/api/v1/charts/10/series", params={**Q, "view": "moving_cl", "to": "2027-01-01T00:00:00Z"}).json()["data"]
    clean = FakeRepo(monkeypatch, values=vals, chart=chart(LAMBDA=0.3, BASELINE_TO=pd.Timestamp("2026-01-01 00:41")), limits=[])
    with TestClient(app) as c:
        base = c.get("/api/v1/charts/10/series", params={**Q, "view": "moving_cl", "to": "2027-01-01T00:00:00Z"}).json()["data"]
    assert [p["value"] for p in with_excl["points"]] == [p["value"] for p in base["points"]]       # the excluded 500 is not in the series
    assert [p["cl"] for p in with_excl["points"]] == pytest.approx([p["cl"] for p in base["points"]])    # and never updated the EWMA
