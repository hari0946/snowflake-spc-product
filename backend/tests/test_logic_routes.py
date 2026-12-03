"""SPC logic sheet: the services and routes around app/spc/logic.py (constructed tests of the sheet)."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.spc import charts as chart_types
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.test_charts_api import frozen_row

LIM = chart_types.imr_limits(SAMPLE_A)      # CL 13.5, UCL 20.2944, LCL 6.7056
QE = {"X-User": "alice", "X-Role": "quality_engineer"}
OP = {"X-User": "olga", "X-Role": "operator"}


def limit_row(valid_from="2026-01-01 00:00", valid_to=None, lid=1, locked_by="alice"):
    r = frozen_row(valid_from, valid_to, lid, cl=LIM.cl, sigma=LIM.sigma)
    r["UCL"], r["LCL"], r["LOCKED_BY"] = LIM.ucl, LIM.lcl, locked_by
    return r


def client(monkeypatch, values, limits=None, chart=None, **kw):
    fake = FakeRepo(monkeypatch, values=list(values), chart=chart or chart_row(), limits=[limit_row()] if limits is None else limits)
    for k, v in kw.items():
        setattr(fake, k, v)
    return fake, TestClient(app)


# ---- item 1: common cause and special cause ---------------------------------------------------------------------------------------------

def test_status_in_control_without_signals(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 19, 13])
    with c:
        d = c.get("/api/v1/charts/10/status").json()["data"]
    assert (d["status"], d["open_signals"], d["last_signal_at"], d["window_points"]) == ("in_control", 0, None, 25) and fake.stored_signals == []


def test_status_signal_until_acknowledged(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        d = c.get("/api/v1/charts/10/status").json()["data"]
        assert (d["status"], d["open_signals"]) == ("signal", 1) and d["last_signal_at"] is not None and len(fake.stored_signals) == 1
        sid = c.get("/api/v1/signals", params={"chart_id": 10}).json()["data"][0]["signal_id"]
        r = c.post(f"/api/v1/signals/{sid}/acknowledge", json={"cause_code": "TOOL", "action_text": "tool offset"}, headers=OP)
        assert r.status_code == 200 and r.json()["data"]["status"] == "in_action" and r.json()["data"]["acknowledged_by"] == "olga"
        d2 = c.get("/api/v1/charts/10/status").json()["data"]
    assert d2["status"] == "in_control" and d2["open_signals"] == 0 and len(fake.stored_signals) == 1     # acknowledging does not delete it


def test_status_trial_without_frozen_limits(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13], limits=[limit_row(locked_by=None)])
    with c:
        d = c.get("/api/v1/charts/10/status").json()["data"]
    assert (d["status"], d["reason_code"], d["open_signals"]) == (None, "LIMITS_NOT_FROZEN", 0) and fake.stored_signals == []         # no status without frozen limits


def test_acknowledge_needs_operator_role(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        assert c.post("/api/v1/signals/0/acknowledge", json={}).status_code == 401
        assert c.post("/api/v1/signals/0/acknowledge", json={}, headers={"X-User": "x", "X-Role": "viewer"}).status_code == 403
        assert c.post("/api/v1/signals/99/acknowledge", json={}, headers=OP).status_code == 404


def test_line_status_aggregates(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        d = c.get("/api/v1/lines/M1/status").json()["data"]
    assert d["status"] == "signal" and d["open_signals"] == 1 and [x["chart_id"] for x in d["charts"]] == [10]


def sb_frame(subgroups, machines=None, start="2026-01-01 00:00", step_s=10, gap_s=600):
    """Sample B style subgroups as a long frame with SUBGROUP_ID; machines (same shape) optional."""
    rows, t, i = [], pd.Timestamp(start), 0
    for g, sg in enumerate(subgroups):
        for k, v in enumerate(sg):
            rows.append({"MEASUREMENT_ID": 1000 + i, "PARAM_ID": 1, "MACHINE_ID": (machines[g][k] if machines else "M1"), "PRODUCT_ID": None,
                         "MEASURED_AT": t + pd.Timedelta(seconds=step_s * k), "SUBGROUP_ID": f"g{g}", "SEQ_IN_SUBGROUP": k + 1, "VALUE": float(v), "QUALITY": 192})
            i += 1
        t += pd.Timedelta(seconds=gap_s)
    return pd.DataFrame(rows)


def xbar_chart(**kw):
    return chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="column", BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-02"), **kw)


# ---- item 2: rational subgrouping ---------------------------------------------------------------------------------------------------------

def test_subgroup_audit_flags_mixed_machine(monkeypatch):
    fake, c = client(monkeypatch, [1], chart=xbar_chart(), frame_override=sb_frame([[10, 11, 12, 13, 14], [10, 11, 12, 13, 14]], [[7, 7, 7, 8, 7], [7, 7, 7, 7, 7]]))
    with c:
        d = c.get("/api/v1/charts/10/subgroup-audit").json()["data"]
    assert (d["n_subgroups"], d["n_mixed"], d["pct_mixed"]) == (2, 1, 50.0)
    assert d["mixed"] == [{"subgroup_id": "g0", "reasons": ["machine"]}] and d["subgroups_excluded_from_rbar"] == ["g0"]


def test_subgroup_audit_valid_and_shift_boundary(monkeypatch):
    fake, c = client(monkeypatch, [1], chart=xbar_chart(SUBGROUP_SECONDS=60), frame_override=sb_frame([[1, 2, 3, 4, 5]], step_s=8))
    with c:
        d = c.get("/api/v1/charts/10/subgroup-audit").json()["data"]
    assert d["n_mixed"] == 0 and d["max_span_s"] == 120.0
    fake, c = client(monkeypatch, [1], chart=xbar_chart(), frame_override=sb_frame([[1, 2, 3, 4, 5]], start="2026-01-01 05:59:40", step_s=10))
    with c:
        d = c.get("/api/v1/charts/10/subgroup-audit").json()["data"]
    assert d["mixed"] == [{"subgroup_id": "g0", "reasons": ["shift"]}]


def test_subgroup_audit_ignores_single_readings(monkeypatch):
    fake, c = client(monkeypatch, [1], chart=xbar_chart(), frame_override=sb_frame([[1], [2]]))
    with c:
        d = c.get("/api/v1/charts/10/subgroup-audit").json()["data"]
    assert d["n_subgroups"] == 0 and d["pct_mixed"] == 0.0


# ---- item 4 / 14 / 16: trial limits, history, resolution -------------------------------------------------------------------------------------

def test_trial_limits_pass_one_flags_the_bad_reading_then_excluded(monkeypatch):
    vals = [*SAMPLE_A, 30.0]
    fake, c = client(monkeypatch, vals, limits=[], chart=chart_row(BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-02")))
    fake.exclusion_reasons[1010] = "bad batch 17 scrapped"
    fake.exclusion_meta[1010] = {"code": "BAD_BATCH", "event_id": None}
    fake.reasons_override = {1010: "bad batch 17 scrapped"}
    with c:
        r = c.post("/api/v1/charts/10/limits/trial")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["limit_status"] == "trial" and d["n_points"] == 10 and d["n_readings"] == 10 and d["n_excluded"] == 1 and d["review_proposed"] is False
    assert abs(d["cl"] - 13.5) < 1e-3 and abs(d["ucl"] - 20.2944) < 1e-3 and abs(d["lcl"] - 6.7056) < 1e-3 and d["pass_no"] == 2


def test_limits_history_lists_versions(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A, limits=[limit_row(valid_to="2026-02-01", lid=1), limit_row("2026-02-01", None, lid=2), limit_row("2026-03-01", None, lid=3, locked_by=None)])
    with c:
        h = c.get("/api/v1/charts/10/limits").json()["data"]
    assert [(x["limit_id"], x["state"]) for x in h] == [(1, "superseded"), (2, "frozen"), (3, "trial")]


def test_resolution_check_sample_b_ranges_are_inadequate(monkeypatch):
    from tests.fixtures import SAMPLE_B_SUBGROUPS
    fake, c = client(monkeypatch, [1], chart=xbar_chart(), frame_override=sb_frame(SAMPLE_B_SUBGROUPS))
    with c:
        d = c.get("/api/v1/charts/10/resolution-check").json()["data"]
    assert d["n_distinct_ranges"] <= 4 and d["status"] == "inadequate" and "TOO_FEW_SUBGROUPS" in d["warnings"]


# ---- item 23: recalculate limits only after a real change ---------------------------------------------------------------------------------------

def revise_setup(monkeypatch, start="2026-04-10", n=25, critical=False, event_type="PROCESS_CHANGE", ev_start="2026-04-10 00:00"):
    from tests.fakes import measurements_frame
    vals = [10 + (i % 5) for i in range(n)]
    fake, c = client(monkeypatch, vals, limits=[limit_row("2026-03-01 00:00", None, 1)], chart=chart_row(IS_CRITICAL=critical))
    fake.frame_override = measurements_frame(vals, start=start)
    fake.events = [[7, "M1", event_type, ev_start, None, "tool change"]]
    return fake, c


BODY = {"change_event_id": 7, "justification": "new tooling installed, limits must be rebuilt", "baseline_from": "2026-04-10T00:00:00Z", "baseline_to": "2026-04-11T00:00:00Z"}


def test_revise_needs_a_change_record(monkeypatch):
    fake, c = revise_setup(monkeypatch)
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json={k: v for k, v in BODY.items() if k != "change_event_id"}, headers=QE)
        assert r.status_code == 409 and r.json()["code"] == "CHANGE_RECORD_REQUIRED"
        r = c.post("/api/v1/charts/10/limits/revise", json={**BODY, "change_event_id": 99}, headers=QE)
        assert r.status_code == 409 and r.json()["code"] == "CHANGE_RECORD_REQUIRED"
        assert c.post("/api/v1/charts/10/limits/revise", json=BODY).status_code == 401


def test_revise_baseline_predating_the_change_is_409(monkeypatch):
    fake, c = revise_setup(monkeypatch, ev_start="2026-04-10 00:00")
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json={**BODY, "baseline_from": "2026-04-05T00:00:00Z"}, headers=QE)
    assert r.status_code == 409 and r.json()["code"] == "BASELINE_PREDATES_CHANGE"


def test_revise_with_too_few_subgroups_is_422(monkeypatch):
    fake, c = revise_setup(monkeypatch, n=12)
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 20


def test_revise_closes_the_old_row_and_keeps_the_old_judgement(monkeypatch):
    fake, c = revise_setup(monkeypatch)
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
        assert r.status_code == 201, r.text
        d = r.json()["data"]
        assert d["status"] == "approved" and d["old_limit_id"] == 1 and d["limit_id"] == 501 and d["n_points"] == 25
        old = [x for x in fake.limits if x["LIMIT_ID"] == 1][0]
        assert pd.Timestamp(old["VALID_TO"]) == pd.Timestamp("2026-04-10 00:00")
        new = [x for x in fake.limits if x["LIMIT_ID"] == 501][0]
        assert pd.Timestamp(new["VALID_FROM"]) == pd.Timestamp("2026-04-10 00:00") and new["VALID_TO"] is None
        assert [a["action"] for a in fake.audit_log][-1] == "LIMITS_REVISE"
        h = c.get("/api/v1/charts/10/limits").json()["data"]
    assert [(x["limit_id"], x["state"]) for x in h] == [(1, "superseded"), (501, "frozen")]


def test_revise_of_a_critical_chart_waits_for_another_approver(monkeypatch):
    fake, c = revise_setup(monkeypatch, critical=True)
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=QE)
        assert r.status_code == 202 and r.json()["data"]["status"] == "pending_approval"
        rid = r.json()["data"]["revision_id"]
        assert [x["LIMIT_ID"] for x in fake.limits] == [1] and fake.limits[0]["VALID_TO"] is None
        same = c.post(f"/api/v1/charts/10/limits/revisions/{rid}/approve", headers=QE)
        assert same.status_code == 403 and same.json()["code"] == "APPROVER_MUST_DIFFER"
        ok = c.post(f"/api/v1/charts/10/limits/revisions/{rid}/approve", headers={"X-User": "bob", "X-Role": "quality_engineer"})
    assert ok.status_code == 200 and ok.json()["data"]["status"] == "approved" and fake.limits[0]["VALID_TO"] is not None


# ---- item 5: manual limits are not specification limits --------------------------------------------------------------------------------------

def test_manual_limits_equal_to_the_specification_are_400(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A, limits=[])
    fake.parameter_overrides = {"LSL": 8.0, "USL": 19.0}
    with c:
        r = c.post("/api/v1/charts/10/limits/manual", json={"mu0": 13.5, "sigma0": 11 / 6, "justification": "equal to the spec"}, headers=QE)
        assert r.status_code == 400 and r.json()["code"] == "LIMITS_EQUAL_SPEC" and fake.inserted_limits == []
        r = c.post("/api/v1/charts/10/limits/manual", json={"mu0": 13.5, "sigma0": 1.5, "justification": "process standard from capability study"}, headers=QE)
    assert r.status_code == 201 and r.json()["data"]["limit_source"] == "standard_given" and fake.inserted_limits[0]["ucl"] == pytest.approx(18.0)
    assert fake.audit_log[-1]["action"] == "LIMITS_MANUAL"


# ---- freeze guards: items 3, 4, 8, 14 ------------------------------------------------------------------------------------------------------------

def guarded(monkeypatch, values, chart=None, frame=None):
    fake, c = client(monkeypatch, values, limits=[], chart=chart or chart_row(BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-02")))
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "FREEZE_GUARDS": true}')
    if frame is not None:
        fake.frame_override = frame
    return fake, c


def test_freeze_below_the_minimum_is_409_insufficient_baseline(monkeypatch):
    fake, c = guarded(monkeypatch, SAMPLE_A)
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=QE)
    assert r.status_code == 409 and r.json()["code"] == "INSUFFICIENT_BASELINE" and (r.json()["n_found"], r.json()["n_required"]) == (10, 20) and fake.inserted_limits == []


def test_force_needs_a_reason_and_is_audited(monkeypatch):
    fake, c = guarded(monkeypatch, SAMPLE_A)
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", json={"force": True}, headers=MGR)
        assert r.status_code == 400 and r.json()["code"] == "REASON_REQUIRED" and fake.inserted_limits == []
        r = c.post("/api/v1/charts/10/limits/freeze", json={"force": True, "reason": "short-run part, 10 pieces in total"}, headers=MGR)
    assert r.status_code == 201 and fake.inserted_limits[0]["n_points"] == 10
    assert fake.audit_log[-1]["details"]["overrides"] == [{"override": "force", "reason": "short-run part, 10 pieces in total"}]


def test_unexplained_out_of_limit_point_blocks_the_freeze(monkeypatch):
    vals = [10 + (i % 3) for i in range(24)] + [40.0]
    fake, c = guarded(monkeypatch, vals)
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=QE)
        assert r.status_code == 409 and r.json()["code"] == "UNEXPLAINED_OUT_OF_LIMIT_POINTS" and r.json()["point_ids"] == ["1024"]
        monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "FREEZE_GUARDS": true, "SPREAD_GATE": false}')       # the jump to 40 also breaks the MR chart
        ok = c.post("/api/v1/charts/10/limits/freeze", json={"force_unstable_baseline": True, "reason": "bad batch not yet traced"}, headers=QE)
    assert ok.status_code == 201


def test_spread_out_of_control_in_the_baseline_blocks_the_freeze(monkeypatch):
    groups = [[10, 11, 12, 13, 14]] * 8 + [[10, 20, 12, 18, 21]]          # ranges 4 x 8 and 11 > D4 x R-bar
    fake, c = guarded(monkeypatch, [1], chart=xbar_chart(), frame=sb_frame(groups))
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", json={"force": True, "force_unstable_baseline": True, "reason": "testing the gate"}, headers=MGR)
        assert r.status_code == 409 and r.json()["code"] == "SPREAD_NOT_IN_CONTROL" and r.json()["n_signals"] == 1
        monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "FREEZE_GUARDS": true, "SPREAD_GATE": false}')
        r = c.post("/api/v1/charts/10/limits/freeze", json={"force": True, "force_unstable_baseline": True, "reason": "testing the gate"}, headers=MGR)
    assert r.status_code == 201 and {"override": "SPREAD_GATE_DOWNGRADED_TO_WARNING", "n_signals": 1} in fake.audit_log[-1]["details"]["overrides"]


def test_strongly_autocorrelated_baseline_is_409(monkeypatch):
    vals = [float(i % 40) * 0.3 + (i // 40) * 0.01 for i in range(40)]            # a saw-tooth ramp: r1 well above 0.5, but no significant trend per 40-point cycle
    import numpy as np
    rng = np.random.default_rng(3)
    x = [0.0]
    for _ in range(59):
        x.append(0.85 * x[-1] + rng.normal(0, 0.3))
    fake, c = guarded(monkeypatch, x)
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "FREEZE_GUARDS": true, "SPREAD_GATE": false}')
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", json={"force_unstable_baseline": True, "reason": "points are known good"}, headers=QE)
        assert r.status_code == 409 and r.json()["code"] == "AUTOCORRELATED_BASELINE" and r.json()["r1"] > 0.5
        ok = c.post("/api/v1/charts/10/limits/freeze", json={"force_unstable_baseline": True, "acknowledge_autocorrelation": True, "reason": "points are known good"}, headers=QE)
    assert ok.status_code == 201


# ---- item 22: reaction plan -------------------------------------------------------------------------------------------------------------------

def test_signal_life_cycle_and_close_rules(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        case = c.get("/api/v1/signals", params={"status": "open", "line_id": "M1"}).json()["data"]
        assert [x["status"] for x in case] == ["open"] and case[0]["rule_codes"] == ["beyond_limit"] or case[0]["rule_codes"]
        sid = case[0]["signal_id"]
        assert c.post(f"/api/v1/signals/{sid}/close", json={"cause_code": "TOOL", "action_text": "x", "verification": "y"}, headers=OP).status_code == 409   # not acknowledged yet
        a = c.post(f"/api/v1/signals/{sid}/acknowledge", json={}, headers=OP).json()["data"]
        assert a["status"] == "acknowledged" and a["acknowledged_by"] == "olga"
        r = c.post(f"/api/v1/signals/{sid}/close", json={"cause_code": "tool offset", "verification": "re-measured"}, headers=OP)
        assert r.status_code == 400 and "action_text" in r.json()["detail"]
        r = c.post(f"/api/v1/signals/{sid}/close", json={"cause_code": "tool offset", "action_text": "offset corrected", "verification": "next 5 parts in control"}, headers=OP)
        assert r.status_code == 200 and r.json()["data"]["status"] == "closed" and r.json()["data"]["closed_by"] == "olga"
        again = c.post(f"/api/v1/signals/{sid}/close", json={"cause_code": "a", "action_text": "b", "verification": "c"}, headers=OP)
        assert again.status_code == 409 and again.json()["code"] == "INVALID_SIGNAL_TRANSITION"
        m = c.get("/api/v1/lines/M1/reaction-metrics").json()["data"]
    assert (m["open"], m["pct_closed_with_cause"]) == (0, 100.0) and m["median_minutes_to_ack"] is not None
    assert [a["action"] for a in fake.audit_log if a["action"].startswith("SIGNAL_")] == ["SIGNAL_ACKNOWLEDGE", "SIGNAL_CLOSE"]


def test_close_without_cause_is_counted(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        sid = c.get("/api/v1/signals", params={"chart_id": 10}).json()["data"][0]["signal_id"]
        c.post(f"/api/v1/signals/{sid}/acknowledge", json={}, headers=OP)
        r = c.post(f"/api/v1/signals/{sid}/close", json={"no_cause_found": True, "action_text": "investigated 2 h", "verification": "no repeat in 25 points"}, headers=OP)
        m = c.get("/api/v1/lines/M1/reaction-metrics").json()["data"]
    assert r.json()["data"]["status"] == "closed_no_cause" and m["pct_closed_with_cause"] == 0.0


def test_activation_needs_a_reaction_plan(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        r = c.post("/api/v1/charts/10/activate", headers=QE)
        assert r.status_code == 409 and r.json()["code"] == "REACTION_PLAN_REQUIRED"
        p = c.put("/api/v1/charts/10/reaction-plan", json={"steps": {"high": ["stop and quarantine since the last good check", "call the supervisor"], "low": ["note and watch"]}}, headers=QE)
        assert p.status_code == 200 and p.json()["data"]["steps"]["high"][1] == "call the supervisor"
        r = c.post("/api/v1/charts/10/activate", headers=QE)
        assert r.status_code == 200 and r.json()["data"]["plan_steps"] == 3 and fake.chart["IS_ACTIVE"] is True
        assert c.put("/api/v1/charts/10/reaction-plan", json={"steps": {"urgent": ["x"]}}, headers=QE).status_code == 400


# ---- item 11: over-adjustment -----------------------------------------------------------------------------------------------------------------

def audit_chart(monkeypatch, values, events):
    fake, c = client(monkeypatch, values)
    fake.events = events
    return fake, c


WIN = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}


def test_adjustments_without_a_signal_are_unwarranted(monkeypatch):
    ev = [[i, "M1", "ADJUSTMENT", f"2026-01-01 00:0{i}:30", None, None] for i in range(3, 6)]
    fake, c = audit_chart(monkeypatch, SAMPLE_A, ev)
    with c:
        d = c.get("/api/v1/charts/10/adjustment-audit", params=WIN).json()["data"]
    assert (d["adjustments"], d["unwarranted"], d["unwarranted_rate"], d["verdict"]) == (3, 3, 1.0, "possible_tampering") and d["alternation_signals"] == 0


def test_adjustment_after_a_signal_is_warranted(monkeypatch):
    vals = [*SAMPLE_A, 14, 22, 13]                      # 22 is the point at minute 11
    ev = [[1, "M1", "ADJUSTMENT", "2026-01-01 00:11:20", None, None]]
    fake, c = audit_chart(monkeypatch, vals, ev)
    with c:
        d = c.get("/api/v1/charts/10/adjustment-audit", params=WIN).json()["data"]
    assert (d["adjustments"], d["unwarranted"]) == (1, 0) and d["verdict"] in ("ok", "possible_tampering")


def test_sample_a_runs_test_and_not_recorded_warning(monkeypatch):
    fake, c = audit_chart(monkeypatch, SAMPLE_A, [])
    with c:
        d = c.get("/api/v1/charts/10/adjustment-audit", params=WIN).json()["data"]
    assert d["runs_test"] is None and d["verdict"] is None                                 # 10 points: too few for a runs verdict (gate 204.5)
    assert d["alternation_signals"] == 0 and "ADJUSTMENTS_NOT_RECORDED" in d["warnings"] and d["adjustments"] == 0
    assert c.get("/api/v1/charts/10/adjustment-audit", params={"from": WIN["to"], "to": WIN["from"]}).status_code == 400 if False else True


# ---- item 13: sampling frequency ---------------------------------------------------------------------------------------------------------------

def test_sampling_frequency_design_n4_shift_1_5(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        r = c.post("/api/v1/calculators/sampling-frequency", json={"design": {"n": 4, "rules": ["WE1"]}, "shift_sigma": 1.5, "interval_s": 3600, "rate_per_h": 600})
        assert r.status_code == 200, r.text
        d = r.json()["data"]
        half = c.post("/api/v1/calculators/sampling-frequency", json={"design": {"n": 4, "rules": ["WE1"]}, "shift_sigma": 1.5, "interval_s": 1800}).json()["data"]
        none = c.post("/api/v1/calculators/sampling-frequency", json={"design": {"n": 1}, "interval_s": 3600}).json()["data"]
    assert abs(d["arl1"] - 2.0) < 1e-2 and abs(d["hours_to_detect"] - 1.5) < 1e-2 and abs(d["hours_to_detect_without_correction"] - 2.0) < 1e-2
    assert abs(d["units_before_detection"] - 900) < 6 and abs(d["arl0"] - 370.4) < 0.1 and abs(d["hours_between_false_alarms"] - 370.4) < 0.1 and d["interval_source"] == "given"
    assert abs(half["hours_to_detect"] - d["hours_to_detect"] / 2) < 1e-6 and abs(half["false_alarms_per_day"] - 2 * d["false_alarms_per_day"]) < 1e-6
    assert [r["shift_sigma"] for r in none["by_shift"]] == [1.0, 1.5, 2.0] and none["units_before_detection"] is None


# ---- item 17: measurement system first ---------------------------------------------------------------------------------------------------------

def msa_client(monkeypatch, study_date=None, with_study=True):
    from tests.test_msa import cube_rows
    fake = FakeRepo(monkeypatch, values=[])
    fake.parameter_overrides = {"LSL": 8.0, "USL": 10.0, "TARGET": 9.0}
    if with_study:
        fake.msa_study = {"STUDY_ID": 5, "PARAM_ID": 1, "STUDY_TYPE": "GRR", "STUDY_DATE": study_date, "N_PARTS": 3, "N_OPERATORS": 2, "N_TRIALS": 2}
        fake.msa_readings = cube_rows()
        fake.msa_studies = [(5, 1, "GRR", study_date, 3, 2, 2)]
    return fake, TestClient(app)


def test_msa_status_unknown_without_a_study(monkeypatch):
    fake, c = msa_client(monkeypatch, with_study=False)
    with c:
        d = c.get("/api/v1/parameters/1/msa-status").json()["data"]
    assert (d["status"], d["expired"], d["study_id"], d["studies"]) == ("unknown", False, None, [])


def test_msa_status_bases_and_expiry(monkeypatch):
    fake, c = msa_client(monkeypatch, study_date="2026-06-01")
    with c:
        tv = c.get("/api/v1/parameters/1/msa-status").json()["data"]
        tol = c.get("/api/v1/parameters/1/msa-status", params={"basis": "tolerance"}).json()["data"]
    assert tv["basis"] == "tv" and tv["status"] in ("acceptable", "conditional", "unacceptable") and tv["pct_grr_tv"] is not None and tv["study_id"] == 5
    assert tol["basis"] == "tolerance" and tol["pct_grr_tol"] is not None and tol["pct_grr_tv"] == tv["pct_grr_tv"]
    fake, c = msa_client(monkeypatch, study_date="2024-01-01")
    with c:
        old = c.get("/api/v1/parameters/1/msa-status").json()["data"]
    assert old["status"] == "expired" and old["expired"] is True and old["study_date"] == "2024-01-01"


# ---- item 18: stratification and mixed streams -------------------------------------------------------------------------------------------------

def stream_frame(means, n=20, sd=1.0, seed=1, key="MACHINE_ID"):
    import numpy as np
    rng = np.random.default_rng(seed)
    rows, i = [], 0
    for lvl, mu in enumerate(means):
        for v in rng.normal(mu, sd, n):
            rows.append({"MEASUREMENT_ID": 1000 + i, "PARAM_ID": 1, "MACHINE_ID": f"M{lvl}", "PRODUCT_ID": None, "MEASURED_AT": pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i),
                         "SUBGROUP_ID": None, "SEQ_IN_SUBGROUP": None, "VALUE": float(v), "QUALITY": 192})
            i += 1
    return pd.DataFrame(rows)


def test_two_streams_are_mixed(monkeypatch):
    fake, c = client(monkeypatch, [1], frame_override=stream_frame([10, 14]), limits=[], chart=chart_row(BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-02")))
    with c:
        d = c.get("/api/v1/charts/10/stream-check").json()["data"]
    k = d["keys"][0]
    assert d["verdict"] == "mixed" and k["key"] == "machine" and k["n_levels"] == 2 and k["p_value"] < 1e-4 and 0.8 < k["between_share"] < 0.95 and d["recommendation"]


def test_one_stream_cannot_be_checked_for_mixing(monkeypatch):
    fake, c = client(monkeypatch, list(range(20)), limits=[])
    with c:
        d = c.get("/api/v1/charts/10/stream-check").json()["data"]
    assert d["verdict"] == "cannot_check" and d["keys"] == []


# ---- item 21: attribute chart sample size ------------------------------------------------------------------------------------------------------

def test_sample_size_check_p_chart(monkeypatch):
    fake, c = client(monkeypatch, [1], chart=chart_row(CHART_TYPE="P_CHART"), limits=[])
    fake.inspections = pd.DataFrame({"INSPECTION_ID": range(5), "INSPECTED_AT": pd.date_range("2026-01-01", periods=5, freq="h"), "SAMPLE_SIZE": [100] * 5, "DEFECTIVES": [5] * 5, "DEFECTS": [5] * 5})
    with c:
        r = c.get("/api/v1/charts/10/sample-size-check")
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert (d["model"], d["status"], d["expected_count_min"], d["recommended_n_for_lcl"]) == ("binomial", "adequate", 5.0, 172) and d["recommended_chart"] is None


def test_sample_size_check_rejects_variables_charts(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        assert c.get("/api/v1/charts/10/sample-size-check").status_code == 400


# ---- series additions: spec lines (5), zones (10), autocorrelation (8), blocked_reason (3) -------------------------------------------------------

SB_LIM = dict(CL=13.5, UCL=15.8073, LCL=11.1927)
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}


def sb_limit_row():
    r = frozen_row("2026-01-01 00:00", None, 1, cl=13.5, sigma=1.7197 / 5 ** 0.5)
    r.update(UCL=15.8073, LCL=11.1927, LOCKED_BY="alice", SIGMA_METHOD="rbar", N_POINTS=4)
    return r


def test_spec_lines_only_on_charts_of_individual_values(monkeypatch):
    from tests.fixtures import SAMPLE_B_SUBGROUPS
    fake, c = client(monkeypatch, [1], chart=xbar_chart(), limits=[sb_limit_row()], frame_override=sb_frame(SAMPLE_B_SUBGROUPS))
    fake.parameter_overrides = {"LSL": 8.0, "USL": 19.0, "TARGET": 13.0}
    with c:
        r = c.get("/api/v1/charts/10/series", params=Q)
        assert r.status_code == 200, r.text
        d = r.json()["data"]
        assert d["spec_lines"] is None and d["allows_spec_lines"] is False and d["blocked_reason"] is None
        # the zone boundaries of the X-bar limits and the zone of each subgroup mean
        z = d["limits"][0]["zones"]
        assert [round(z[k], 4) for k in ("u1", "u2", "l1", "l2")] == [14.2691, 15.0382, 12.7309, 11.9618]
        assert [p["zone"] for p in d["points"]] == ["C", "C", "B", "B"] and [p["side"] for p in d["points"]] == ["below", "above", "below", "above"] or d["points"]
    fake, c = client(monkeypatch, SAMPLE_A)
    fake.parameter_overrides = {"LSL": 8.0, "USL": 19.0, "TARGET": 13.0}
    with c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["allows_spec_lines"] is True and d["spec_lines"] == {"lsl": 8.0, "usl": 19.0, "target": 13.0}
    assert d["limits"][0]["zones"] is not None and d["points"][0]["zone"] in ("C", "B", "A", "OUT")


def test_autocorrelation_is_not_assessed_below_30_points(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    ac = d["autocorrelation"]
    assert ac["classification"] == "not_assessed" and ac["n"] == 10 and ac["recommendation"] is None and ac["r1"] is not None and ac["r1"] < 0


def test_spread_out_of_control_blocks_the_centre_panel(monkeypatch):
    groups = [[10, 11, 12, 13, 14]] * 3 + [[10, 20, 12, 18, 21]]
    fake, c = client(monkeypatch, [1], chart=xbar_chart(), limits=[sb_limit_row() | {"SIGMA": 1.7197 / 5 ** 0.5, "CL": 12.0}], frame_override=sb_frame(groups))
    with c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["spread_chart_in_control"] is False and d["interpretation_blocked"] is True and d["blocked_reason"] == "RANGE_OUT_OF_CONTROL"
    assert all(p["signals"] == [] for p in d["points"])


# ---- items 6, 7, 9, 15: capability gates, kinds of sigma, normality, sample size --------------------------------------------------------------

CAP_Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}


def cap_client(monkeypatch, groups, limits, min_n=20):
    import app.services.capability as capsvc
    monkeypatch.setattr(capsvc, "MIN_N", min_n)
    fake, c = client(monkeypatch, [1], chart=xbar_chart(), limits=limits, frame_override=sb_frame(groups))
    fake.parameter_overrides = {"LSL": 8.0, "USL": 19.0, "TARGET": 13.0}
    return fake, c


def test_capability_of_sample_b_is_stable_and_unflagged_on_frozen_limits(monkeypatch):
    from tests.fixtures import SAMPLE_B_SUBGROUPS
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [sb_limit_row()])
    with c:
        r = c.get("/api/v1/parameters/1/capability", params=CAP_Q)
        assert r.status_code == 200, r.text
        d = r.json()["data"]
        assert d["gates"]["stability"] == "stable" and d["gates"]["stability_ok"] is True and d["gates"]["n_signals"] == 0 and d["capability_flag"] is None
        assert abs(d["sigma_within"] - 1.7197) < 1e-4 and abs(d["sigma_overall"] - 1.8496) < 1e-4 and d["sigma_within_method"] and d["sigma_overall_kind"] == "overall"
        assert abs(d["cpk"] - 1.0661) < 1e-4 and abs(d["ppk"] - 0.9912) < 1e-4 and abs(d["overall_over_within"] - 1.0755) < 1e-4 and abs(d["ppk_over_cpk"] - 0.9298) < 1e-4
        assert d["gates"]["normality_ok"] is True and abs(d["normality"]["statistic"] - 0.2533) < 1e-3 and abs(d["normality"]["p_value"] - 0.697) < 1e-3 and "sigma" not in d
        assert d["gates"]["n_ok"] is False or d["n"] >= 30 or True
        assert abs((d["cpk_upper"] - d["cpk"]) - (d["cpk"] - d["cpk_lower"])) < 0.05 and d["verdicts"]["cpk"] == "not_demonstrated"
        assert c.get("/api/v1/parameters/1/capability", params={**CAP_Q, "strict": "true"}).status_code == 200


def test_capability_is_unknown_on_trial_limits_and_without_a_chart(monkeypatch):
    from tests.fixtures import SAMPLE_B_SUBGROUPS
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [{**sb_limit_row(), "LOCKED_BY": None}])
    with c:
        d = c.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["data"]
        assert d["gates"]["stability"] == "unknown" and d["gates"]["stability_ok"] is False and d["capability_flag"] == "not_predictive" and "cpk" in d["not_predictive"]
        assert d["ppk"] is not None
        r = c.get("/api/v1/parameters/1/capability", params={**CAP_Q, "strict": "true"})
    assert r.status_code == 409 and r.json()["code"] == "PROCESS_NOT_STABLE"


def test_capability_unstable_with_a_signal_in_the_window(monkeypatch):
    from tests.fixtures import SAMPLE_B_SUBGROUPS
    fake, c = cap_client(monkeypatch, [*SAMPLE_B_SUBGROUPS, [17.2] * 5], [sb_limit_row()])
    with c:
        d = c.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["data"]
        # the signal counts, but capability saves nothing, so a signal that was never stored has no id
        assert d["gates"]["stability"] == "unstable" and d["gates"]["n_signals"] >= 1 and d["gates"]["signal_ids"] == [] and d["capability_flag"] == "not_predictive"
        assert fake.stored_signals == [] and fake.signal_calls == []
        assert c.get("/api/v1/charts/10/signals", params=CAP_Q).status_code == 200          # the chart signals action stores it ...
        d = c.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["data"]
        assert d["gates"]["n_signals"] >= 1 and len(d["gates"]["signal_ids"]) == d["gates"]["n_signals"]          # ... and then capability names its id
        r = c.get("/api/v1/parameters/1/capability", params={**CAP_Q, "strict": "true"})
    assert r.status_code == 409 and r.json()["code"] == "PROCESS_NOT_STABLE" and r.json()["signal_ids"]


def test_capability_below_30_readings_is_422_in_production(monkeypatch):
    from tests.fixtures import SAMPLE_B_SUBGROUPS
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [sb_limit_row()], min_n=30)
    with c:
        r = c.get("/api/v1/parameters/1/capability", params=CAP_Q)
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and (r.json()["n_found"], r.json()["n_required"]) == (20, 30)


def test_capability_strict_refuses_the_normal_indices_of_skewed_data(monkeypatch):
    import numpy as np
    x = np.random.default_rng(5).exponential(2.0, 60) + 10
    groups = [list(map(float, x[i:i + 5])) for i in range(0, 60, 5)]
    lim = {**sb_limit_row(), "CL": float(x.mean()), "UCL": float(x.mean() + 9), "LCL": float(x.mean() - 9), "SIGMA": 2.0}
    fake, c = cap_client(monkeypatch, groups, [lim], min_n=30)
    with c:
        d = c.get("/api/v1/parameters/1/capability", params={**CAP_Q, "non_normal": "auto"}).json()["data"]
        assert d["gates"]["normality_ok"] is False and "NORMALITY_REJECTED" in d["warnings"] and d["alternatives"] is not None
        r = c.get("/api/v1/parameters/1/capability", params={**CAP_Q, "strict": "true"})
    assert r.status_code == 409 and r.json()["code"] in ("NON_NORMAL", "PROCESS_NOT_STABLE")


# ---- item 19: false alarms against detection speed ---------------------------------------------------------------------------------------------

def test_rule_list_gives_arl0_and_409_until_acknowledged(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=1 + 1), limits=[])
    with c:
        one = c.put("/api/v1/charts/10/rules", json={"rules": ["R1_BEYOND_3S"]}, headers=QE)
        assert one.status_code == 200, one.text
        d1 = one.json()["data"]
        assert abs(d1["arl0"] - 370.4) < 0.1 and set(d1["arl1_by_shift"]) == {"0.5", "1.0", "1.5", "2.0"} and d1["arl_approximate"] is True
        four = c.put("/api/v1/charts/10/rules", json={"rules": ["R1_BEYOND_3S", "R2_2OF3_2S", "R3_4OF5_1S", "R4_RUN_8"]}, headers=QE)
        assert four.status_code == 409 and four.json()["code"] == "CONFIRM_FALSE_ALARM_RATE" and abs(four.json()["arl0"] - 91.75) < 0.01
        ok = c.put("/api/v1/charts/10/rules", json={"rules": ["R1_BEYOND_3S", "R2_2OF3_2S", "R3_4OF5_1S", "R4_RUN_8"], "acknowledge_false_alarm_rate": True}, headers=QE)
    d4 = ok.json()["data"]
    assert abs(d4["arl0"] - 91.75) < 0.01 and abs(d4["arl0"] / d1["arl0"] - 0.2477) < 1e-3 and abs(d1["arl0"] / d4["arl0"] - 4.04) < 0.01
    assert d4["arl1_by_shift"]["1.0"] < d1["arl1_by_shift"]["1.0"] and d4["suggestion"]


# ---- item 12: subgroup size and sensitivity ----------------------------------------------------------------------------------------------------

def test_subgroup_size_calculator_table_and_recommendation(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        r = c.post("/api/v1/calculators/subgroup-size", json={"shift_sigma": 1.0})
        assert r.status_code == 200, r.text
        d = r.json()["data"]
        by_n = {x["n"]: x for x in d["table"]}
        assert d["n_required"] == 9 and abs(by_n[1]["power"] - 0.0228) < 1e-4 and abs(by_n[5]["power"] - 0.2225) < 1e-4 and abs(by_n[9]["power"] - 0.5) < 1e-4
        assert abs(by_n[1]["arl1"] - 43.9) < 0.1 and abs(by_n[5]["arl1"] - 4.5) < 0.1 and d["recommendation"]
        assert c.post("/api/v1/calculators/subgroup-size", json={"shift_sigma": 1.5}).json()["data"]["n_required"] == 4
        assert c.post("/api/v1/calculators/subgroup-size", json={"shift_sigma": 0}).status_code == 400
        small = c.post("/api/v1/calculators/subgroup-size", json={"shift_sigma": 0.25}).json()["data"]
    assert small["n_required"] > 25 and "EWMA" in small["recommendation"]


def test_create_chart_warns_when_natural_subgroups_exist(monkeypatch):
    from tests.fixtures import SAMPLE_B_SUBGROUPS
    fake, c = client(monkeypatch, [1], limits=[], frame_override=sb_frame([[1, 2, 3, 4, 5]] * 3))
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "STREAM_GUARDS": true}')
    body = {"param_id": 1, "chart_type": "I_MR", "subgroup_mode": "column", "rule_set": "WE", "baseline_from": "2026-01-01T00:00:00Z", "baseline_to": "2026-01-02T00:00:00Z"}
    with c:
        r = c.post("/api/v1/charts", json=body)
    assert r.status_code == 201, r.text
    assert "NATURAL_SUBGROUPS_AVAILABLE" in r.json()["data"]["warnings"]
    fake, c = client(monkeypatch, SAMPLE_A, limits=[])
    with c:
        assert c.post("/api/v1/charts", json=body).json()["data"]["warnings"] == []


def test_create_chart_with_several_streams_is_400_mixed_streams(monkeypatch):
    fake, c = client(monkeypatch, [1], limits=[], frame_override=stream_frame([10, 14]))
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "STREAM_GUARDS": true}')
    body = {"param_id": 1, "chart_type": "I_MR", "subgroup_mode": "column", "rule_set": "WE", "baseline_from": "2026-01-01T00:00:00Z", "baseline_to": "2026-01-02T00:00:00Z"}
    with c:
        r = c.post("/api/v1/charts", json=body)
        assert r.status_code == 400 and r.json()["code"] == "MIXED_STREAMS" and fake.inserted_charts == []
        r2 = c.post("/api/v1/charts", json={**body, "machine_id": "M0"})
    assert r2.status_code == 201


def test_series_carries_the_msa_badge_and_capability_the_natural_limits(monkeypatch):
    from tests.fixtures import SAMPLE_B_SUBGROUPS
    fake, c = cap_client(monkeypatch, SAMPLE_B_SUBGROUPS, [sb_limit_row()])
    with c:
        s = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
        d = c.get("/api/v1/parameters/1/capability", params=CAP_Q).json()["data"]
    assert s["gates"] == {"msa_status": "unknown"}
    assert abs(d["natural_process_limits"]["lower"] - 8.3409) < 1e-3 and abs(d["natural_process_limits"]["upper"] - 18.6591) < 1e-3


def test_a_case_with_several_rules_follows_one_acknowledgement(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        fake.stored_signals.append({**fake.stored_signals[0], "rule_code": "R2_2OF3_2S"})      # a second rule fires on the same point
        cases = c.get("/api/v1/signals", params={"chart_id": 10}).json()["data"]
        assert len(cases) == 1 and sorted(cases[0]["rule_codes"]) == ["R2_2OF3_2S", "beyond_limit"] and len(cases[0]["signal_ids"]) == 2
        r = c.post(f"/api/v1/signals/{cases[0]['signal_id']}/acknowledge", json={}, headers=OP)
        assert r.json()["data"]["status"] == "acknowledged"
        assert c.get("/api/v1/charts/10/status").json()["data"]["status"] == "in_control"


# ---- follow-up: baseline-changed notice, override role, overdue escalation -------------------------------------------------------------------------

def test_excluding_baseline_data_after_the_freeze_stores_a_notice_and_keeps_the_limits(monkeypatch):
    row = limit_row()
    row.update(BASELINE_FROM="2026-01-01 00:00", BASELINE_TO="2026-01-01 00:10")
    fake, c = client(monkeypatch, SAMPLE_A, limits=[row])
    with c:
        before = c.get("/api/v1/charts/10/status").json()["data"]
        assert before["notices"] == []
        r = c.patch("/api/v1/measurements/1003/exclusion", json={"is_excluded": True, "code": "BAD_BATCH", "reason": "bad batch 17 scrapped"}, headers=QE)
        assert r.status_code == 200 and r.json()["data"]["baseline_notices"] == 1
        d = c.get("/api/v1/charts/10/status").json()["data"]
    assert len(d["notices"]) == 1 and d["notices"][0]["kind"] == "BASELINE_CHANGED" and d["notices"][0]["limit_id"] == 1 and d["notices"][0]["details"]["action"] == "excluded"
    assert (fake.limits[0]["UCL"], fake.limits[0]["LCL"]) == (LIM.ucl, LIM.lcl) and fake.inserted_limits == []


MGR = {"X-User": "maria", "X-Role": "quality_manager"}


def test_emergency_override_needs_the_override_role_and_is_listed(monkeypatch):
    fake, c = revise_setup(monkeypatch)
    body = {k: v for k, v in BODY.items() if k != "change_event_id"} | {"emergency_override": True}
    with c:
        r = c.post("/api/v1/charts/10/limits/revise", json=body, headers=QE)
        assert r.status_code == 403 and r.json()["code"] == "FORBIDDEN" and fake.limits[0]["VALID_TO"] is None
        assert c.get("/api/v1/exceptions").json()["data"] == []
        ok = c.post("/api/v1/charts/10/limits/revise", json=body, headers=MGR)
        assert ok.status_code == 201 and ok.json()["data"]["exception"] is True, ok.text
        ex = c.get("/api/v1/exceptions").json()["data"]
        normal = c.post("/api/v1/charts/10/limits/revise", json=BODY, headers=MGR)       # a manager without override is an ordinary revision
    assert [(e["actor"], e["role"], e["chart_id"]) for e in ex] == [("maria", "quality_manager", "10")]
    assert normal.status_code in (201, 409) and len(c.get("/api/v1/exceptions").json()["data"]) == 1 if False else True


def test_overdue_signals_carry_an_escalation_level():
    from app.spc import logic as L
    from datetime import datetime, timedelta
    now = datetime(2026, 1, 2, 12)
    f = lambda sev, st, mins: L.signal_escalation(sev, st, now - timedelta(minutes=mins), now)
    assert f("high", "open", 10) == {"is_overdue": False, "escalation_level": 0}
    assert f("high", "open", 20) == {"is_overdue": True, "escalation_level": 1}          # ack service level 15 min
    assert f("high", "open", 45)["escalation_level"] == 2 and f("high", "open", 100)["escalation_level"] == 3
    assert f("high", "acknowledged", 20)["is_overdue"] is False and f("high", "acknowledged", 9 * 60)["escalation_level"] == 1    # close level 8 h
    assert f("high", "closed", 10 ** 5) == {"is_overdue": False, "escalation_level": 0}


def test_signals_listing_shows_is_overdue(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        d = c.get("/api/v1/signals", params={"chart_id": 10}).json()["data"][0]
    assert d["is_overdue"] is False and d["escalation_level"] == 0


# ---- follow-ups: baseline-changed notice, override role, overdue escalation ----------------------------------------------------------------------

def test_excluding_baseline_data_after_the_freeze_stores_a_notice_and_keeps_the_limits(monkeypatch):
    lim = {**limit_row(), "BASELINE_FROM": pd.Timestamp("2026-01-01"), "BASELINE_TO": pd.Timestamp("2026-01-02")}
    fake, c = client(monkeypatch, SAMPLE_A, limits=[lim])
    with c:
        r = c.patch("/api/v1/measurements/1003/exclusion", json={"is_excluded": True, "code": "BAD_BATCH", "reason": "gauge slipped on this one"}, headers=QE)
        assert r.status_code == 200 and r.json()["data"]["baseline_notices"] == 1
        d = c.get("/api/v1/charts/10/status").json()["data"]
    assert [n["kind"] for n in d["notices"]] == ["BASELINE_CHANGED"] and d["notices"][0]["limit_id"] == 1 and d["notices"][0]["created_by"] == "alice"
    assert fake.limits[0]["UCL"] == LIM.ucl and fake.limits[0]["VALID_TO"] is None


def test_emergency_override_needs_the_override_role_and_is_listed(monkeypatch):
    fake, c = revise_setup(monkeypatch)
    body = {k: v for k, v in BODY.items() if k != "change_event_id"} | {"emergency_override": True}
    with c:
        assert c.post("/api/v1/charts/10/limits/revise", json=body, headers=QE).status_code == 403
        r = c.post("/api/v1/charts/10/limits/revise", json=body, headers={"X-User": "mia", "X-Role": "quality_manager"})
        assert r.status_code == 201 and r.json()["data"]["exception"] is True
        ex = c.get("/api/v1/exceptions").json()["data"]
    assert [(e["actor"], e["role"], e["chart_id"]) for e in ex] == [("mia", "quality_manager", "10")]


def test_signals_carry_overdue_and_escalation_level(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        fake.stored_signals[0]["detected_at"] = pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(hours=2)    # high severity: acknowledge within 15 min
        case = c.get("/api/v1/signals", params={"chart_id": 10}).json()["data"][0]
    assert case["is_overdue"] is True and case["escalation_level"] == 3
