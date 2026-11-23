import io
from datetime import datetime

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.test_charts_api import frozen_row

QE = {"X-User": "alice", "X-Role": "quality_engineer"}


def call(method, path, **kw):
    with TestClient(app) as c:
        return c.request(method, "/api/v1" + path, **kw)


def last(fake):
    return fake.audit_log[-1]


def test_freeze_is_audited_and_stores_its_baseline_window(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row())
    r = call("POST", "/charts/10/limits/freeze", headers=QE)
    assert r.status_code == 201, r.text
    d = r.json()["data"]
    assert d["baseline_from"] == "2026-01-01T00:00:00.000000Z" and d["baseline_to"] == "2026-01-01T00:10:00.000000Z"
    ins = fake.inserted_limits[0]
    assert ins["baseline_from"] == datetime(2026, 1, 1, 0, 0) and ins["baseline_to"] == datetime(2026, 1, 1, 0, 10)
    a = last(fake)
    assert (a["actor"], a["role"], a["action"], a["entity_type"], a["entity_id"]) == ("alice", "quality_engineer", "LIMITS_FREEZE", "CHART", 10)
    assert a["details"]["limit_id"] == d["limit_id"] and a["details"]["sigma_method"] == "mr" and a["query_id"] == "q-insert-limits"
    assert a["details"]["baseline_to"] is not None


def test_a_refused_write_is_not_audited(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(BASELINE_FROM=None, BASELINE_TO=None))
    assert call("POST", "/charts/10/limits/freeze", headers=QE).status_code == 409
    assert call("POST", "/charts/10/limits/freeze").status_code == 401
    assert fake.audit_log == []


def test_exclusion_set_and_clear_are_audited(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A)
    call("PATCH", "/measurements/1003/exclusion", json={"is_excluded": True, "code": "BAD_BATCH", "reason": "bad batch 17"}, headers=QE)
    a = last(fake)
    assert (a["action"], a["entity_type"], a["entity_id"], a["actor"]) == ("EXCLUSION_SET", "MEASUREMENT", 1003, "alice") and a["details"]["reason"] == "bad batch 17"
    call("PATCH", "/measurements/1003/exclusion", json={"is_excluded": False, "reason": "excluded by mistake"}, headers=QE)
    assert last(fake)["action"] == "EXCLUSION_CLEAR" and len(fake.audit_log) == 2


def test_rule_set_change_is_audited(monkeypatch):
    fake = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5))
    r = call("PUT", "/charts/10/rules", json={"rule_set": "NELSON", "acknowledge_false_alarm_rate": True}, headers={"X-User": "bob", "X-Role": "operator"})
    assert r.status_code == 200
    a = last(fake)
    assert (a["action"], a["actor"], a["role"], a["entity_id"]) == ("RULE_SET_CHANGE", "bob", "operator", 10)
    assert a["details"]["rule_set"] == "NELSON" and a["details"]["acknowledged_false_alarm_rate"] is True and a["details"]["arl0"] is not None
    n = len(fake.audit_log)
    assert call("PUT", "/charts/10/rules", json={"rule_set": "WE"}).status_code == 409            # refused: nothing written, nothing audited
    assert len(fake.audit_log) == n
    call("PUT", "/charts/10/rules", json={"rule_set": "AIAG", "acknowledge_false_alarm_rate": True})
    assert last(fake)["actor"] == "anonymous" and last(fake)["role"] == "none"                  # no headers: recorded as such


def test_chart_create_config_and_readings_are_audited(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(CHART_TYPE="EWMA", LAMBDA=0.2, EWMA_L=3.0))
    body = {"param_id": 1, "chart_type": "I_MR", "subgroup_mode": "column", "rule_set": "WE", "baseline_from": "2026-01-01T00:00:00Z", "baseline_to": "2026-01-01T00:10:00Z"}
    r = call("POST", "/charts", json=body, headers=QE)
    assert r.status_code == 201 and last(fake)["action"] == "CHART_CREATE" and last(fake)["entity_id"] == r.json()["data"]["chart_id"]


def test_readings_ingest_and_csv_are_audited(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A)

    async def ins(rows):
        return repo.ExecResult(len(rows), "q-ins")
    monkeypatch.setattr(repo, "insert_readings", ins)
    r = call("POST", "/readings", json={"readings": [{"sensor_id": "s1", "measured_at": "2026-01-01T00:00:00Z", "value": 1.0}]}, headers=QE)
    assert r.status_code == 201 and last(fake)["action"] == "READINGS_INGEST" and last(fake)["details"] == {"rows": 1, "sensors": ["s1"]}
    csv = b"MACHINE_ID,TAG,TS,VALUE,QUALITY\nM1,T1,2026-01-01 00:00:00,1.5,192\nM1,T1,2026-01-01 00:01:00,1.6,192\n"
    import os
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192]}')
    r = call("POST", "/readings/csv", files={"file": ("r.csv", io.BytesIO(csv), "text/csv")}, params={"replace": "true"}, headers=QE)
    assert r.status_code == 201, r.text
    a = last(fake)
    assert a["action"] == "READINGS_UPLOAD" and a["details"]["rows_loaded"] == 2 and a["details"]["replace"] is True


def test_every_write_route_audits():
    """Source check: each state-changing handler appends an audit row (the read routes are exempt)."""
    import re
    from pathlib import Path
    writes = {"charts.py": ["create_chart", "freeze_limits", "put_chart_config", "fit_model", "acknowledge_signal"], "exclusions.py": ["patch_exclusion"],
              "rules.py": ["put_chart_rules"], "readings.py": ["ingest_readings"], "readings_csv.py": ["upload_readings_csv"]}
    for f, names in writes.items():
        src = (Path(__file__).resolve().parents[1] / "app" / "api" / f).read_text(encoding="utf-8")
        for n in names:
            body = src.split(f"def {n}(")[1].split("\n@router")[0]
            assert "await audit(" in body, f"{f}:{n} does not audit"


# ---- acknowledging signals ----

def signals_setup(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A + [30], chart=chart_row(), limits=[frozen_row("2026-01-01", None, 1, cl=13.5, sigma=1.0)])
    r = call("GET", "/charts/10/signals", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"})
    assert r.status_code == 200 and fake.stored_signals
    return fake, r.json()["data"]["signals"][0]


def test_acknowledge_records_who_when_and_audits(monkeypatch):
    fake, sig = signals_setup(monkeypatch)
    assert sig["acknowledged_by"] is None and sig["point_id"].isdigit()
    r = call("POST", f"/charts/10/signals/{sig['signal_id']}/acknowledge", json={"note": "bearing replaced"}, headers=QE)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["acknowledged_by"] == "alice" and d["acknowledge_note"] == "bearing replaced" and d["acknowledged_at"].endswith("Z") and d["point_id"] == sig["point_id"]
    a = last(fake)
    assert (a["action"], a["entity_type"], a["entity_id"], a["actor"]) == ("SIGNAL_ACKNOWLEDGE", "SIGNAL", sig["signal_id"], "alice") and a["details"]["note"] == "bearing replaced"
    again = call("GET", "/charts/10/signals", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}).json()["data"]["signals"][0]
    assert again["acknowledged_by"] == "alice" and again["acknowledged_at"].endswith("Z")
    n = len(fake.audit_log)
    r2 = call("POST", f"/charts/10/signals/{sig['signal_id']}/acknowledge", headers=QE)
    assert r2.status_code == 409 and r2.json()["code"] == "SIGNAL_ALREADY_ACKNOWLEDGED" and len(fake.audit_log) == n


def test_acknowledge_needs_a_quality_engineer_and_a_real_signal(monkeypatch):
    fake, sig = signals_setup(monkeypatch)
    url = f"/charts/10/signals/{sig['signal_id']}/acknowledge"
    assert call("POST", url).status_code == 401
    assert call("POST", url, headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
    r = call("POST", "/charts/10/signals/999/acknowledge", headers=QE)
    assert r.status_code == 404 and r.json()["code"] == "SIGNAL_NOT_FOUND"
    assert call("POST", "/charts/99/signals/1/acknowledge", headers=QE).status_code == 404
    assert fake.audit_log == []


def test_point_ids_are_strings_even_beyond_the_javascript_safe_range(monkeypatch):
    big = 9007199254740993                    # 2**53 + 1: not representable as a JSON number in JavaScript
    from app.models.charts import PointOut, StoredSignalOut
    p = PointOut(point_id=big, t=datetime(2026, 1, 1), value=1.0, z=None, z_reason_code=None, signals=[], id=big, limit_id=None, cl=None, ucl=None, lcl=None,
                 is_excluded=False, subgroup_id=None, n=None, xbar=None, measurement_id=big, inspection_id=big)
    d = p.model_dump(mode="json")
    assert d["point_id"] == d["id"] == d["measurement_id"] == d["inspection_id"] == "9007199254740993"
    fake, sig = signals_setup(monkeypatch)
    assert isinstance(sig["point_id"], str) and all(isinstance(i, str) for i in sig["pattern_point_ids"])
    s = call("GET", "/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}).json()["data"]
    assert all(isinstance(x["point_id"], str) and isinstance(x["id"], str) for x in s["points"])
    assert all(isinstance(i, str) for x in s["points"] for sg in x["signals"] for i in sg["pattern_point_ids"])
