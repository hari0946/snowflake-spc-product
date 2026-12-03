"""Guardrails item 60: Tabular CUSUM. One test per guardrail: test_g60_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import ZeroVariance
from app.main import app
from app.spc.charts_time_weighted import tabular_cusum
from tests.fakes import FakeRepo
from tests.test_charts_api import Q, frozen_row
from tests.test_cusum import chart, frozen_series
from tests.test_xbar_r import H

T = pd.date_range("2026-01-01", periods=12, freq="min")


def test_g60_1(monkeypatch):
    with pytest.raises(ZeroVariance):
        tabular_cusum([1.0, 2.0], T[:2], 13.0, 0.0, 0.5, 5.0)
    for k, h in ((0.0, 5.0), (-0.5, 5.0), (0.5, 0.0), (0.5, -2.0), (float("nan"), 5.0), (0.5, float("inf"))):
        with pytest.raises(ValueError) as e:
            tabular_cusum([13.0], T[:1], 13.0, 1.5, k, h)
        assert getattr(e.value, "status_code", None) == 400
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.3 for i in range(30)], chart=chart(CUSUM_K=0.0))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400
    FakeRepo(monkeypatch, values=[7.0] * 12, chart=chart())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


def test_g60_2(monkeypatch):
    vals = [10.0 + (i % 5) * 0.3 for i in range(30)]
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:30")), limits=[])
    fake.parameter_overrides = {"TARGET": None}
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["design"]
    assert d["target_source"] == "baseline" and d["mu0_source"] == "baseline_mean"
    fake.parameter_overrides = {"TARGET": 10.5}
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["design"]
    assert d["target_source"] == "target" and d["mu0"] == 10.5


def test_g60_3():
    x = [13.0] * 3 + [20.0] * 6 + [13.0] * 3                                            # a sustained shift, then back to target
    r = tabular_cusum(x, T, 13.0, 1.0, 0.5, 5.0)
    first = next(i for i, s in enumerate(r.signal) if s)
    assert first < 8 and all(r.signal[first:9])                                         # it keeps signalling, no silent auto-reset
    assert r.c_plus[first + 1] > r.c_plus[first] > 5.0                                  # the totals keep growing after the signal
    assert r.c_plus[8] > r.c_plus[first] and not any(r.restarted)
    reset = tabular_cusum(x, T, 13.0, 1.0, 0.5, 5.0, reset_times=[T[first] + pd.Timedelta(seconds=30)])
    assert any(reset.restarted) and reset.c_plus[first + 1] < r.c_plus[first + 1]       # only an explicit reset event restarts it


def test_g60_4(monkeypatch):
    FakeRepo(monkeypatch, values=[13.0, 13.2, 12.9, 13.1], chart=chart(), limits=[])
    with TestClient(app) as c:
        for rule in ("WE_1_2S", "WG_2_2S", "NELSON_1", "zone_a", "run_8"):
            for url in ("/api/v1/charts/10/series", "/api/v1/charts/10/signals"):
                r = c.get(url, params={**Q, "rule_code": rule})
                assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", (url, rule)


def test_g60_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[10.0], chart=chart())
    body = {"machine_id": "M1", "event_type": "CORRECTIVE_ACTION", "started_at": "2026-01-01T06:00:00Z", "reason": "nozzle replaced after the signal"}
    with TestClient(app) as c:
        assert c.post("/api/v1/events", json=body).status_code == 401
        assert c.post("/api/v1/events", json=body, headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        for bad in ({"reason": ""}, {"reason": "short"}, {"reason": "line\nbreak is not allowed here"}, {"event_type": ""}):
            r = c.post("/api/v1/events", json={**body, **bad}, headers=H)
            assert r.status_code in (400, 422), (bad, r.status_code)
        r = c.post("/api/v1/events", json=body, headers=H)
    assert r.status_code == 201, r.text
    a = [x for x in fake.audit_log if x["action"] == "EVENT_RECORDED"]
    assert len(a) == 1 and a[0]["actor"] == "alice" and a[0]["details"]["reason"] == "nozzle replaced after the signal" and a[0]["details"]["event_type"] == "CORRECTIVE_ACTION"
    assert fake.events[-1][2] == "CORRECTIVE_ACTION" and fake.events[-1][5] == "nozzle replaced after the signal"


def test_g60_6():
    x = [13.0, 14.5, float("nan"), 14.0]
    ok = [13.0, 14.5, 14.0]
    with pytest.raises(ValueError):
        tabular_cusum(x, T[:4], 13.0, 1.0, 0.5, 5.0)                                    # the pure function refuses a NaN; the route drops it first
    r = tabular_cusum(ok, T[:3], 13.0, 1.0, 0.5, 5.0)
    assert r.c_plus == [0.0, 1.0, 1.5]


def test_g60_6b(monkeypatch):
    resp = frozen_series(monkeypatch, [13.0, 14.5, float("nan"), 14.0, float("inf")])
    d = resp.json()
    assert d["meta"]["n_null"] == 2 and len(d["data"]["points"]) == 3
