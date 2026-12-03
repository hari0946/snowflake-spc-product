"""Quality gates for item [215] Logic: Reaction plan."""
import itertools

import pandas as pd
import pytest

from app.errors import PreconditionFailed
from app.spc.logic import over_adjustment, signal_transition as tr
from tests.fixtures import SAMPLE_A
from tests.test_logic_routes import OP, QE, client


def test_215_1(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        case = c.get("/api/v1/signals", params={"chart_id": 10}).json()["data"][0]
        assert case["status"] == "open" and 22 > 20.2944
        sid = case["signal_id"]
        a = c.post(f"/api/v1/signals/{sid}/acknowledge", json={}, headers=OP).json()["data"]
        assert a["status"] == "acknowledged" and a["acknowledged_by"] == "olga" and a["acknowledged_at"] is not None
        assert c.post(f"/api/v1/signals/{sid}/close", json={"cause_code": "tool offset", "verification": "re-measured"}, headers=OP).status_code == 400
        closed = c.post(f"/api/v1/signals/{sid}/close", json={"cause_code": "tool offset", "action_text": "offset corrected", "verification": "next 5 in control"}, headers=OP)
    assert closed.status_code == 200 and closed.json()["data"]["status"] == "closed"
    sig_t = pd.Timestamp("2026-01-01 00:11")                                                   # the later adjustment follows a closed signal inside the look-back
    pts = [pd.Timestamp("2026-01-01 00:00") + pd.Timedelta(minutes=i) for i in range(14)]
    assert over_adjustment([sig_t + pd.Timedelta(minutes=1)], [sig_t], pts, [1.0] * 14)["unwarranted"] == 0


def test_215_2():
    path = [("open", "acknowledge", "acknowledged"), ("acknowledged", "start_action", "in_action"), ("in_action", "close", "closed"), ("acknowledged", "close_no_cause", "closed_no_cause")]
    for cur, act, want in path:
        assert tr(cur, act) == want
    legal = {("open", "acknowledge"), ("open", "acknowledge_with_action"), ("acknowledged", "start_action"), ("acknowledged", "close"), ("in_action", "close"),
             ("acknowledged", "close_no_cause"), ("in_action", "close_no_cause")}
    for cur, act in itertools.product(("open", "acknowledged", "in_action", "closed", "closed_no_cause"), ("acknowledge", "acknowledge_with_action", "start_action", "close", "close_no_cause")):
        if (cur, act) in legal:
            continue
        with pytest.raises(PreconditionFailed) as e:
            tr(cur, act)
        assert e.value.code == "INVALID_SIGNAL_TRANSITION"


def test_215_3(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    steps = {"high": ["stop and quarantine", "call the supervisor"], "medium": ["re-measure"], "low": ["note and watch"]}
    with c:
        assert c.put("/api/v1/charts/10/reaction-plan", json={"steps": steps}, headers=QE).status_code == 200
        got = c.get("/api/v1/charts/10/reaction-plan").json()["data"]["steps"]
    assert got["high"] == steps["high"] and got["medium"] == steps["medium"] and got["low"] == steps["low"]


def test_215_4(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        fake.stored_signals.append({**fake.stored_signals[0], "rule_code": "R2_2OF3_2S"})
        cases = c.get("/api/v1/signals", params={"chart_id": 10}).json()["data"]
    assert len(cases) == 1 and sorted(cases[0]["rule_codes"]) == ["R2_2OF3_2S", "beyond_limit"]


def test_215_5(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        r = c.post("/api/v1/charts/10/activate", headers=QE)
    assert r.status_code == 409 and r.json()["code"] == "REACTION_PLAN_REQUIRED"
