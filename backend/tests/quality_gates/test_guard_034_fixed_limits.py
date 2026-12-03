"""Guardrails item 34: Fixed limits (Phase II). One test per guardrail: test_g34_<n>."""
import json
import pathlib

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import appconfig
from app.errors import PreconditionFailed
from app.main import app
from app.services import charts as ch
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row
from tests.test_logic_routes import BODY, QE, revise_setup

SIG = "/api/v1/charts/10/signals"
VALS = [10.0, 10.2, 9.8, 10.1, 9.9, 10.3, 9.7, 10.0, 10.2, 12.5, 10.1, 9.8]


def test_g34_1(monkeypatch):
    fake = FakeRepo(monkeypatch, values=VALS, chart=chart_row())
    with TestClient(app) as c:
        r = c.get(SIG, params=Q)
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"
    assert set(r.json()) == {"code", "detail"} and fake.signal_calls == [] and fake.stored_signals == []       # nothing reaches CTRL_SIGNAL


def test_g34_2(monkeypatch):
    for bad in ("sloppy", "", "STRICT", None, 1):
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": bad}))
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_limit_comparison()
    for ok in ("strict", "inclusive"):
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": ok}))
        assert appconfig.get_limit_comparison() == ok
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    assert appconfig.get_limit_comparison() == "strict"                                # the documented default only when the key is absent
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": "bogus"}))
    fake = FakeRepo(monkeypatch, values=VALS, chart=chart_row(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.2)])
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": "bogus"}))
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.get(SIG, params=Q)
    assert r.status_code >= 400 and fake.stored_signals == []                          # a config error, never a silent default


def test_g34_3(monkeypatch):
    a = frozen_row("2026-01-01 00:00", "2026-01-01 06:00", 1, cl=10.0, sigma=0.2)
    overlapping = frozen_row("2026-01-01 04:00", None, 2, cl=10.0, sigma=0.2)
    gapped = frozen_row("2026-01-01 08:00", None, 3, cl=10.0, sigma=0.2)
    for second, what in ((overlapping, "overlap"), (gapped, "gap")):
        fake = FakeRepo(monkeypatch, values=VALS, chart=chart_row(), limits=[a, second])
        with TestClient(app) as c:
            r = c.get(SIG, params=Q)
        assert r.status_code == 409 and r.json()["code"] == "LIMITS_VERSION_CONFLICT", (what, r.text)
        assert fake.stored_signals == []
    contiguous = frozen_row("2026-01-01 06:00", None, 4, cl=10.0, sigma=0.2)
    FakeRepo(monkeypatch, values=VALS, chart=chart_row(), limits=[a, contiguous])
    with TestClient(app) as c:
        assert c.get(SIG, params=Q).status_code == 200
    with pytest.raises(PreconditionFailed):
        ch.check_limit_versions([{"LIMIT_ID": 1, "VALID_FROM": "2026-01-01", "VALID_TO": None}, {"LIMIT_ID": 2, "VALID_FROM": "2026-02-01", "VALID_TO": None}])


def test_g34_4(monkeypatch):
    fake = FakeRepo(monkeypatch, values=VALS, chart=chart_row(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.2)])
    with TestClient(app) as c:
        r1 = c.get(SIG, params=Q)
        first = list(fake.stored_signals)
        r2 = c.get(SIG, params=Q)                                                      # a retry of the same window
    key = lambda rows: sorted((x["point_id"], x["rule_code"], x["side"], x["limit_id"]) for x in rows)       # noqa: E731  (detected_at differs per run)
    assert r1.status_code == r2.status_code == 200 and first and key(fake.stored_signals) == key(first) and len(fake.stored_signals) == len(first)
    assert len(fake.signal_calls) == 2 and all(call[2] is not None for call in fake.signal_calls)    # each write replaces its window
    assert key(r1.json()["data"]["signals"]) == key(r2.json()["data"]["signals"])
    # only repo.insert_signals writes CTRL_SIGNAL
    root = pathlib.Path(ch.__file__).resolve().parents[1]
    writers = [p.relative_to(root).as_posix() for p in root.rglob("*.py") if "INSERT INTO CTRL_SIGNAL" in p.read_text(encoding="utf8").upper().replace("INSERT  INTO", "INSERT INTO")]
    assert writers == ["db/repo.py"]


def test_g34_5(monkeypatch):
    fake, c = revise_setup(monkeypatch)
    with c:
        assert c.post("/api/v1/charts/10/limits/revise", json=BODY).status_code == 401                                    # no identity
        assert c.post("/api/v1/charts/10/limits/revise", json=BODY, headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        assert c.post("/api/v1/charts/10/limits/revise", json={**BODY, "justification": ""}, headers=QE).status_code == 400
        assert c.post("/api/v1/charts/10/limits/revise", json={**BODY, "justification": "short"}, headers=QE).status_code == 400
        assert fake.audit_log == [] or all(a["action"] != "LIMITS_REVISE" for a in fake.audit_log)
        r = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
    assert r.status_code in (200, 201, 202), r.text
    entry = [a for a in fake.audit_log if "REVIS" in a["action"]]
    assert entry and entry[-1]["actor"] and entry[-1]["details"]


def test_g34_6(monkeypatch):
    vals = VALS[:4] + [float("nan")] + VALS[5:9] + [float("inf")] + VALS[9:]
    FakeRepo(monkeypatch, values=vals, chart=chart_row(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.2)])
    with TestClient(app) as c:
        r = c.get(SIG, params=Q)
    assert r.status_code == 200 and r.json()["meta"]["n_null"] == 2
    assert all(s.get("value") is None or pd.notna(s.get("value")) for s in r.json()["data"]["signals"])
