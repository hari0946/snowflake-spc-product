"""Quality gates for item [213] Logic: Treat outliers carefully."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc.charts import imr_limits
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.test_exclusions import HEADERS
from tests.test_phase_ii import series

BODY = {"is_excluded": True, "code": "BAD_BATCH", "reason": "bad batch 17 scrapped"}


def _guarded(monkeypatch, values):
    fake = FakeRepo(monkeypatch, values=values, chart=chart_row(BASELINE_FROM=pd.Timestamp("2025-01-01"), BASELINE_TO=pd.Timestamp("2030-01-01")))
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "EXCLUSION_GUARDS": true}')
    return fake


def test_213_1(monkeypatch):
    fake = _guarded(monkeypatch, [*SAMPLE_A, 30.0])
    with TestClient(app) as c:
        assert c.patch("/api/v1/measurements/1010/exclusion", json={"is_excluded": True}, headers=HEADERS).status_code == 400
        r = c.patch("/api/v1/measurements/1010/exclusion", json=BODY, headers=HEADERS)
    assert r.status_code == 200 and r.json()["data"]["is_excluded"] is True and r.json()["data"]["audit"]["action"] == "EXCLUSION_SET"
    assert abs(imr_limits(pd.Series([*SAMPLE_A, 30.0]).to_numpy()).ucl - 25.6347) <= 1e-3 and abs(imr_limits(pd.Series(SAMPLE_A).to_numpy()).ucl - 20.2944) <= 1e-3
    fake2 = FakeRepo(monkeypatch, values=[*SAMPLE_A, 30.0])
    fake2.excluded_ids = [1010]
    with TestClient(app) as c:
        m = c.get("/api/v1/parameters/1/stats/mean", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}).json()["meta"]
    assert m["n_excluded"] == 1
    d = series(monkeypatch, [14, 30, 13], exclusion_reasons={1001: "bad batch 17"})
    assert d["points"][1]["is_excluded"] is True and d["points"][1]["value"] == 30                  # still returned, flagged


def test_213_2(monkeypatch):
    fake = _guarded(monkeypatch, [float(i % 5 + 10) for i in range(20)])
    with TestClient(app) as c:
        codes = [c.patch(f"/api/v1/measurements/{1000 + i}/exclusion", json=BODY, headers=HEADERS).status_code for i in range(3)]
    assert codes == [200, 200, 409]                                            # 2 of 20 = 10 % is allowed; the third (15 %) is refused


def test_213_3(monkeypatch):
    fake = _guarded(monkeypatch, [*SAMPLE_A, 30.0])
    with TestClient(app) as c:
        c.patch("/api/v1/measurements/1010/exclusion", json=BODY, headers=HEADERS)
        r = c.patch("/api/v1/measurements/1010/exclusion", json={"is_excluded": False, "reason": "the batch was good after all"}, headers=HEADERS)
    assert r.status_code == 200 and r.json()["data"]["is_excluded"] is False and r.json()["data"]["audit"]["action"] != "EXCLUSION_SET"
    assert [a["action"] for a in fake.audit_log][-2:] == ["EXCLUSION_SET", r.json()["data"]["audit"]["action"]]
    assert abs(imr_limits(pd.Series([*SAMPLE_A, 30.0]).to_numpy()).ucl - 25.6347) <= 1e-3                  # re-included: the original limits come back on recalculation


def test_213_4(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[12, 15, 11, 14, 13, 16, 12, 14, 15, 13])
    url = "/api/v1/measurements/1003/correction"
    with TestClient(app) as c:
        assert c.post(url, json={"value": 14.5}, headers=HEADERS).status_code == 400                               # reason required
        assert c.post("/api/v1/measurements/999999/correction", json={"value": 1.0, "reason": "typed 41 instead of 14"}, headers=HEADERS).status_code in (400, 404)
        r = c.post(url, json={"value": 14.5, "reason": "typed 41 instead of 14.5"}, headers=HEADERS)
        mean = c.get("/api/v1/parameters/1/stats/mean", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}).json()["data"]["mean"]
    d = r.json()["data"]
    assert r.status_code == 201 and d["original_value"] == 14.0 and d["value"] == 14.5                          # the new value is a new row; the original is kept
    assert fake.corrections[0][:3] == (1003, 14.0, 14.5) and fake.audit_log[-1]["action"] == "MEASUREMENT_CORRECTED"
    assert fake.audit_log[-1]["details"]["original_value"] == 14.0 and fake.audit_log[-1]["details"]["new_value"] == 14.5
    assert abs(mean - 13.55) <= 1e-9                                                                            # later reads use the corrected value (135 + 0.5) / 10
    with TestClient(app) as c:
        assert c.post(url, json={"value": 14.5, "reason": "typed 41 instead of 14.5"}, headers={"X-User": "o", "X-Role": "operator"}).status_code == 403


def test_213_5(monkeypatch):
    d = series(monkeypatch, [14, 22, 13], exclusion_reasons={1001: "bad batch 17"})
    assert d["points"][1]["is_excluded"] is True and d["points"][1]["signals"] == [] and d["points"][1]["value"] == 22
    assert sum(1 for p in d["points"] if not p["is_excluded"]) == 2
