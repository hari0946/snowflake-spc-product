"""Healthy / unhealthy / not checked. The REAL SQL runs on in-memory SQLite (writes included, so any write would change a row). IN MEMORY ONLY."""
from datetime import timedelta

import pytest

from app.services import machine_health as mh
from tests.test_stability_read_only import T0, plant      # noqa: F401  (plant is a fixture: three charts with fixed limits on parameter 1001, readings in minutes 0..149)

LATEST = (T0 + timedelta(minutes=149)).to_pydatetime()


@pytest.fixture
def machine(plant, monkeypatch):
    db, client, _ = plant
    clock = [LATEST + timedelta(minutes=1)]
    monkeypatch.setattr(mh, "_now", lambda: clock[0])

    def ask(line="M1"):
        before = db.snapshot()
        db.statements.clear()
        r = client.get(f"/api/v1/lines/{line}/health-check")
        assert r.status_code == 200, r.text
        assert db.snapshot() == before
        assert all(s.upper().startswith("SELECT ") for s in db.statements), [s for s in db.statements if not s.upper().startswith("SELECT ")][:3]
        return r.json()["data"]
    return db, clock, ask


def _one_quiet_chart(db):
    """Only the individuals chart, on ordinary readings and very wide limits: nothing can signal."""
    db.conn.execute("DELETE FROM CTRL_CHART_CONFIG WHERE CHART_ID <> 1")
    db.conn.execute("DELETE FROM CTRL_SIGNAL")
    db.conn.execute("UPDATE CTRL_CHART_CONFIG SET RULE_SET='CUSTOM' WHERE CHART_ID=1")
    db.insert("CTRL_CHART_RULE", CHART_ID=1, RULE_CODE="beyond_limit", ENABLED=True, PARAMS=None)
    db.conn.execute("UPDATE CTRL_LIMITS SET UCL=100, LCL=-100, SIGMA=30 WHERE CHART_ID=1")


def test_verdict_of_a_machine():
    assert mh.machine_verdict([]) == "not_checked"
    assert mh.machine_verdict(["healthy", "healthy"]) == "healthy"
    assert mh.machine_verdict(["healthy", "not_checked"]) == "not_checked"             # one good chart never makes the machine healthy
    assert mh.machine_verdict(["healthy", "not_checked", "unhealthy"]) == "unhealthy"


def test_a_machine_without_charts_is_not_checked(machine):
    _, _, ask = machine
    out = ask("NO-SUCH-MACHINE")
    assert out["health"] == "not_checked" and out["charts"] == []


def test_a_quiet_chart_with_fixed_limits_and_a_recent_reading_is_healthy(machine):
    db, _, ask = machine
    _one_quiet_chart(db)
    out = ask()
    assert out["health"] == "healthy", out
    assert out["charts"][0]["open_warnings"] == 0 and out["max_reading_age_hours"] == 24


def test_an_unacknowledged_warning_in_the_latest_points_is_unhealthy_even_if_never_saved(machine):
    db, _, ask = machine
    _one_quiet_chart(db)
    db.conn.execute("UPDATE CTRL_LIMITS SET UCL=11.5, LCL=8.5, SIGMA=0.5 WHERE CHART_ID=1")      # the reading of minute 135 (15.0) is outside
    out = ask()
    assert out["health"] == "unhealthy", out
    assert out["charts"][0]["open_warnings"] >= 1


def test_an_acknowledged_warning_does_not_count(machine):
    db, client_, ask = machine
    _one_quiet_chart(db)
    db.conn.execute("UPDATE CTRL_LIMITS SET UCL=11.5, LCL=8.5, SIGMA=0.5 WHERE CHART_ID=1")
    from app.main import app                                                                      # noqa: F401
    from fastapi.testclient import TestClient
    with TestClient(app) as client:                                                               # the saving action, to have stored warnings
        r = client.get("/api/v1/charts/1/signals", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-01T03:00:00Z"})
        assert r.status_code == 200, r.text
    db.conn.execute("UPDATE CTRL_SIGNAL SET ACKNOWLEDGED_BY='olga', STATUS='acknowledged'")
    out = ask()
    assert out["health"] == "healthy", out


@pytest.mark.parametrize("age, health, reason", [(timedelta(hours=23), "healthy", "No unacknowledged"), (timedelta(hours=25), "not_checked", "older than 24 hours"),
                                                 (timedelta(hours=-1), "not_checked", "future")])
def test_the_age_of_the_latest_reading(machine, age, health, reason):
    db, clock, ask = machine
    _one_quiet_chart(db)
    clock[0] = LATEST + age
    out = ask()
    assert out["health"] == health and reason in out["charts"][0]["reason"], out


def test_a_chart_without_fixed_limits_keeps_the_machine_from_being_healthy(machine):
    db, _, ask = machine
    _one_quiet_chart(db)
    db.insert("CTRL_CHART_CONFIG", CHART_ID=9, PARAM_ID=1001, CHART_TYPE="I_MR", SUBGROUP_MODE="column", RULE_SET="WE", IS_ACTIVE=True, IS_CRITICAL=False)
    out = ask()
    assert out["health"] == "not_checked", out
    assert {c["chart_id"]: c["health"] for c in out["charts"]} == {1: "healthy", 9: "not_checked"}


def test_a_check_that_fails_is_not_checked_never_healthy(machine, monkeypatch):
    db, _, ask = machine
    _one_quiet_chart(db)
    from app.errors import PreconditionFailed

    async def broken(*a, **k):
        raise PreconditionFailed("LIMITS_NOT_FROZEN", "no frozen limits for this window")
    monkeypatch.setattr(mh.ch, "evaluate_signals", broken)
    out = ask()
    assert out["health"] == "not_checked" and "did not succeed" in out["charts"][0]["reason"], out


def test_a_range_chart_out_of_control_is_not_checked(machine, monkeypatch):
    db, _, ask = machine
    _one_quiet_chart(db)
    real = mh.ch._chart_type

    class Gated:
        def __init__(self, inner):
            self.inner = inner
            self.spread_gate = "range"

        def __getattr__(self, name):
            return getattr(self.inner, name)

    async def out_of_control(*a, **k):
        return True

    async def nothing(chart_id, t_from, t_to, rule_code=None):
        return {"PARAM_ID": 1001}, [], None
    monkeypatch.setattr(mh.ch, "_chart_type", lambda code: Gated(real(code)))
    monkeypatch.setattr(mh.ch, "evaluate_signals", nothing)
    monkeypatch.setattr(mh, "_spread_is_out", out_of_control)
    out = ask()
    assert out["health"] == "not_checked" and "range or standard deviation" in out["charts"][0]["reason"], out
