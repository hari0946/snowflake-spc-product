"""Guardrails item 33: Trial limits (Phase I). One test per guardrail: test_g33_<n>."""
import inspect

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app
from tests.fakes import FakeRepo, chart_row
from tests.test_xbar_r import H

TRIAL = "/api/v1/charts/10/limits/trial"
BASE = [10.0, 10.2, 9.8, 10.1, 9.9, 10.3, 9.7, 10.0, 10.2, 9.9, 10.1, 9.8, 10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.2, 10.0, 9.9, 10.1, 10.0, 9.8, 10.2]
def IMR(**kw):
    base = dict(CHART_TYPE="I_MR", BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    return chart_row(**{**base, **kw})


def guards_on(monkeypatch):
    import json
    flags = {k: True for k in ("FREEZE_GUARDS", "EXCLUSION_GUARDS", "STREAM_GUARDS", "SPREAD_GATE")}     # production: every guard on
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], **flags}))


def test_g33_1(monkeypatch):
    fake = FakeRepo(monkeypatch, values=BASE + [30.0], chart=IMR())                    # the last point is far out
    before = (list(fake.inserted_limits), list(fake.exclusion_calls), list(fake.audit_log), list(fake.corrections))
    with TestClient(app) as c:
        r = c.post(TRIAL)
    assert r.status_code == 200, r.text
    assert (fake.inserted_limits, fake.exclusion_calls, fake.audit_log, fake.corrections) == before       # nothing written, nothing excluded
    assert r.json()["data"]["n_excluded"] >= 0 and fake.exclusion_calls == []
    src = inspect.getsource(__import__("app.services.subgroups", fromlist=["x"]).trial_limits_of_chart)
    assert "set_exclusion" not in src and "insert_" not in src and "update_" not in src


def test_g33_2(monkeypatch):
    fake = FakeRepo(monkeypatch, values=BASE, chart=IMR())
    url = "/api/v1/measurements/1000/exclusion"
    with TestClient(app) as c:
        bad = [{"is_excluded": True}, {"is_excluded": True, "code": "BAD_BATCH", "reason": ""}, {"is_excluded": True, "code": "BAD_BATCH", "reason": "short"},
               {"is_excluded": True, "code": "BAD_BATCH", "reason": "ten chars or more\x00 plus NUL"}, {"is_excluded": True, "code": "BAD_BATCH", "reason": "line one\nline two ok ok"},
               {"is_excluded": True, "code": "BAD_BATCH", "reason": "y" * 501}, {"is_excluded": True, "code": "BAD_BATCH" * 60, "reason": "a long enough reason"}]
        for body in bad:
            r = c.patch(url, json=body, headers=H)
            assert r.status_code == 400, (body, r.status_code, r.text)
        assert fake.exclusion_calls == []
        inj = "'; DROP TABLE CTRL_EXCLUSION;--"
        r = c.patch(url, json={"is_excluded": True, "code": "TOOL_CHANGE", "reason": inj}, headers=H)
        assert r.status_code == 200, r.text
    assert fake.exclusion_calls and inj in str(fake.exclusion_calls[-1])             # stored as text, verbatim
    import pathlib, re
    text = pathlib.Path(repo.__file__).read_text(encoding="utf8")
    start = text.index("def _set_exclusion_v2")
    block = text[start:start + 1500]
    assert "%(" in block or "%s" in block                                              # a bound parameter
    assert "+ reason" not in block and ".format(" not in block and not re.search(r"f[\"'].*(UPDATE|INSERT|MERGE)", block)


def test_g33_3(monkeypatch):
    fake = FakeRepo(monkeypatch, values=BASE, chart=IMR())
    body = {"is_excluded": True, "code": "TOOL_CHANGE", "reason": "tool broke during the cut"}
    with TestClient(app) as c:
        for role in ("viewer", "operator", "read_only", ""):
            r = c.patch("/api/v1/measurements/1000/exclusion", json=body, headers={"X-User": "bob", "X-Role": role})
            assert r.status_code in (401, 403), (role, r.status_code)
            r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": role})
            assert r.status_code in (401, 403), (role, r.status_code)
        assert c.patch("/api/v1/measurements/1000/exclusion", json=body).status_code in (401, 403)       # no token at all
    assert fake.exclusion_calls == [] and fake.inserted_limits == []


def test_g33_4(monkeypatch):
    # an earlier frozen row exists; a recomputation that fails with 422 leaves it untouched
    from tests.test_charts_api import frozen_row
    old = frozen_row("2025-12-01 00:00", "2026-01-01 00:00", 1, cl=10.0, sigma=0.2)
    fake = FakeRepo(monkeypatch, values=[10.0, 10.1, 9.9], chart=IMR(), limits=[old])
    guards_on(monkeypatch)
    rows_before = [dict(r) for r in fake.limits]
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code in (409, 422), r.text                                       # too few points
    assert fake.limits == rows_before and fake.inserted_limits == []


def test_g33_5(monkeypatch):
    fake = FakeRepo(monkeypatch, values=BASE, chart=IMR(BASELINE_TO=pd.Timestamp("2026-01-01 03:00")))
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        assert r.status_code == 201, r.text
        r2 = c.patch("/api/v1/measurements/1003/exclusion", json={"is_excluded": True, "code": "TOOL_CHANGE", "reason": "tool broke during the cut"}, headers=H)
        assert r2.status_code == 200, r2.text
    acts = {a["action"]: a for a in fake.audit_log}
    fr = acts["LIMITS_FREEZE"]
    assert fr["actor"] == "alice" and fr["role"] == "quality_engineer" and fr["entity_id"] == 10
    assert set(fr["details"]["new_limits"]) == {"limit_id", "cl", "ucl", "lcl"} and fr["details"]["old_limits"] is None   # no earlier row
    ex = acts["EXCLUSION_SET"]
    assert ex["actor"] == "alice" and ex["details"]["reason"] == "tool broke during the cut" and ex["details"]["code"] == "TOOL_CHANGE"
    assert fake.audit_log and all("query_id" in a for a in fake.audit_log)             # the real repo stamps EVENT_AT on every audit row
    assert "EVENT_AT" in inspect.getsource(repo._insert_audit)


def test_g33_6(monkeypatch):
    vals = BASE[:20] + [30.0, 31.0, 29.5, 32.0, 30.5]                                 # 5 of 25 beyond the limits = 20 %, each with a recorded cause
    fake = FakeRepo(monkeypatch, values=vals, chart=IMR())
    fake.exclusion_reasons = {1020 + i: "tool broke during the cut" for i in range(5)}
    with TestClient(app) as c:
        d = c.post(TRIAL).json()["data"]
    assert d["n_excluded"] >= 1
    share = d["n_excluded"] / (d["n_used"] + d["n_excluded"])
    assert ("PROCESS_NOT_STABLE" in d["warnings"]) is (share > 0.10)
    FakeRepo(monkeypatch, values=BASE, chart=IMR())
    with TestClient(app) as c:
        assert "PROCESS_NOT_STABLE" not in c.post(TRIAL).json()["data"]["warnings"]
