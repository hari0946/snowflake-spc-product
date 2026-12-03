"""Quality gates for item [216] Logic: Recalculate limits only after a real change."""
import pandas as pd

from tests.fakes import measurements_frame
from tests.test_logic_routes import BODY, QE, client, limit_row, revise_setup
from app.spc.logic import recalculate_limits_only_after_a_real_change as recalc


def test_216_1(monkeypatch):
    fake, c = revise_setup(monkeypatch)
    with c:
        no_event = c.post("/api/v1/charts/10/limits/revise", json={k: v for k, v in BODY.items() if k != "change_event_id"}, headers=QE)
        early = c.post("/api/v1/charts/10/limits/revise", json={**BODY, "baseline_from": "2026-04-05T00:00:00Z"}, headers=QE)
        ok = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
    assert no_event.status_code == 409 and no_event.json()["code"] == "CHANGE_RECORD_REQUIRED"
    assert early.status_code == 409 and early.json()["code"] == "BASELINE_PREDATES_CHANGE"
    assert ok.status_code == 201 and pd.Timestamp([x for x in fake.limits if x["LIMIT_ID"] == 1][0]["VALID_TO"]) == pd.Timestamp("2026-04-10 00:00")


def test_216_2(monkeypatch):
    fake, c = revise_setup(monkeypatch, critical=True)
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
        rid = r.json()["data"]["revision_id"]
        same = c.post(f"/api/v1/charts/10/limits/revisions/{rid}/approve", headers=QE)
        other = c.post(f"/api/v1/charts/10/limits/revisions/{rid}/approve", headers={"X-User": "bob", "X-Role": "quality_engineer"})
    assert r.status_code == 202 and same.status_code == 403 and same.json()["code"] == "APPROVER_MUST_DIFFER" and other.status_code == 200


def test_216_3(monkeypatch):
    fake, c = revise_setup(monkeypatch, event_type="CORRECTIVE_ACTION")          # a recorded corrective action is accepted as the evidence of the change
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
    assert r.status_code == 201
    fake, c = revise_setup(monkeypatch, event_type="SHIFT_NOTE")
    with c:
        assert c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE).status_code == 409
    assert recalc({"started_at": "2026-04-10"}, "a corrective action verified by 15 points within 1 sigma", "2026-04-10", "2026-04-11", 25)["status"] == "approved"


def test_216_4(monkeypatch):
    fake, c = revise_setup(monkeypatch)
    with c:
        assert c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE).status_code == 201
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-06-01T00:00:00Z"}).json()["data"]
    ids = {p["limit_id"] for p in d["points"]}
    assert ids <= {1, 501} and {1, 501} & ids                                     # each point is judged by the limit row valid at its own time


def test_216_5(monkeypatch):
    fake, c = revise_setup(monkeypatch)
    fake.stored_signals = [{"point_id": 1000, "rule_code": "beyond_limit", "side": "UPPER", "severity": "high", "pattern_point_ids": [1000], "limit_id": 1, "detected_at": pd.Timestamp("2026-03-05")}]
    fake.limits[0]["UCL"], fake.limits[0]["LCL"] = 11.0, 9.0                      # old limits: narrow; the new baseline gives wider ones
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
    assert r.status_code == 201 and r.json()["data"]["widened_after_signals"] is True
    fake, c = revise_setup(monkeypatch)
    with c:
        r2 = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
    assert r2.json()["data"]["widened_after_signals"] is False
