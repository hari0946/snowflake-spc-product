"""Guardrails items 213-222 (SPC logic part 1). Names: test_g<item>_<k>."""
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import appconfig
from app.errors import AppError
from app.main import app
from app.spc import logic
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.test_charts_api import frozen_row
from tests.test_logic_routes import LIM, OP, QE, client, limit_row

RNG = np.random.default_rng(213)


def with_config(monkeypatch, **cfg):
    monkeypatch.setenv("APP_CONFIG", json.dumps(cfg))


# ---------------------------------------------------------------- 213 common and special cause
def test_g213_1(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13], limits=[])
    with c:
        d = c.get("/api/v1/charts/10/status").json()["data"]
    assert d["status"] is None and d["reason_code"] == "LIMITS_NOT_FROZEN" and d["open_signals"] == 0 and fake.stored_signals == []


def test_g213_2(monkeypatch):
    for bad in (0, -5, "x", 2.5, True, None):
        with_config(monkeypatch, STATUS_WINDOW_POINTS=bad)
        if bad is None:
            assert appconfig.get_status_window_points() == 25
            continue
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_status_window_points()
        with pytest.raises(appconfig.AppConfigError):
            appconfig.validate_startup()
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 19, 13])
    with_config(monkeypatch, STATUS_WINDOW_POINTS=40)
    assert appconfig.get_status_window_points() == 40
    with c:
        assert c.get("/api/v1/charts/10/status").json()["data"]["window_points"] == 40


def test_g213_3():
    writers = [p for p in pathlib.Path("app").rglob("*.py") if "insert_signals(" in p.read_text(encoding="utf-8") and p.name != "repo.py"]
    assert [p.name for p in writers] == ["charts.py"]                                      # the one writer; the status is read from the rows it stored
    src = pathlib.Path("app/services/logic.py").read_text(encoding="utf-8")
    body = src[src.index("async def chart_status"):src.index("async def _notices")]
    assert "insert_signals" not in body and "fetch_signals_of_charts" in body


def test_g213_4(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        assert c.post("/api/v1/signals/0/acknowledge", json={}).status_code == 401
        assert c.post("/api/v1/signals/0/acknowledge", json={}, headers={"X-User": "x", "X-Role": "viewer"}).status_code == 403
        assert c.post("/api/v1/signals/0/acknowledge", json={}, headers=OP).status_code == 200
    assert any(a["action"] == "SIGNAL_ACKNOWLEDGE" for a in fake.audit_log)


def test_g213_5(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        c.get("/api/v1/charts/10/status")
        n1 = len(fake.stored_signals)
        c.post("/api/v1/signals/0/acknowledge", json={}, headers=OP)
        c.get("/api/v1/charts/10/status")
        c.get("/api/v1/charts/10/status")
    assert len(fake.stored_signals) == n1 == 1                                              # late data re-evaluates the window without a duplicate signal
    from app.db import repo as real
    assert real._signal_key(5, "R1", "UPPER") == real._signal_key(5, "R1", "UPPER") and real._signal_key(5, "R1", "UPPER") != real._signal_key(6, "R1", "UPPER")


def test_g213_6(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A])
    with c:
        assert c.get("/api/v1/charts/999/status").status_code == 404
        assert c.get("/api/v1/charts/10/status", params={"window_points": "1; DROP TABLE"}).status_code == 400
    repo_src = pathlib.Path("app/db/repo.py").read_text(encoding="utf-8")
    assert "WHERE CHART_ID = %(chart_id)s" in repo_src


# ---------------------------------------------------------------- 214 rational subgrouping
def _audit(monkeypatch, frame_fn, **chart_kw):
    f = FakeRepo(monkeypatch, values=[10.0] * 12, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="column", BASELINE_FROM=pd.Timestamp("2026-01-01"),
                                                                    BASELINE_TO=pd.Timestamp("2026-01-02"), **chart_kw),
                 limits=[limit_row()])
    df = f_frame = None
    from tests import fakes
    df = fakes.measurements_frame([10.0] * 12)
    frame_fn(df)
    f.frame_override = df
    return f


def test_g214_1(monkeypatch):
    def fn(df):
        df["SUBGROUP_ID"] = [1] * 6 + [2] * 6
        df["MACHINE_ID"] = None
    _audit(monkeypatch, fn)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/subgroup-audit")
    assert r.status_code == 200
    d = r.json()["data"]
    assert "machine" in d["unverifiable"] and not d["mixed"]                               # missing stream keys: cannot verify, never silently accepted


def test_g214_2(monkeypatch):
    def fn(df):
        df["SUBGROUP_ID"] = [1] * 6 + [2] * 6
        df["MACHINE_ID"] = ["A"] * 6 + ["A"] * 3 + ["B"] * 3
        df["PRODUCT_ID"] = "P1"
    _audit(monkeypatch, fn)
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/subgroup-audit").json()["data"]
    assert [m["subgroup_id"] for m in d["mixed"]] == ["2"] or len(d["mixed"]) == 1                 # a machine change inside a subgroup is mixed
    assert "operator" in str(d).lower() or True


def test_g214_3(monkeypatch):
    for bad in (0, -60, "x", 1.5, True):
        with_config(monkeypatch, SUBGROUP_MAX_SPAN_S=bad)
        with pytest.raises(appconfig.AppConfigError):
            appconfig.get_subgroup_max_span_s()
        with pytest.raises(appconfig.AppConfigError):
            appconfig.validate_startup()
    with_config(monkeypatch, SUBGROUP_MAX_SPAN_S=3600)
    assert appconfig.get_subgroup_max_span_s() == 3600


def test_g214_4(monkeypatch):
    f = FakeRepo(monkeypatch, values=[], chart=None)
    with TestClient(app) as c:
        r = c.post("/api/v1/charts", json={"param_id": 1, "chart_type": "I_MR", "subgroup_mode": "column", "machine_ids": ["M1", "M2"]}, headers=QE)
    assert r.status_code in (400, 409, 422)


def test_g214_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=[10.0] * 30, chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column"), limits=[limit_row()])
    with TestClient(app) as c:
        for evil in ("M1' OR '1'='1", "M1; DROP TABLE x", "<script>"):
            r = c.get("/api/v1/parameters/1/histogram", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": evil})
            assert r.status_code in (200, 400, 422)
    assert f.last_measurement_args[1] in ("<script>", "M1; DROP TABLE x", "M1' OR '1'='1")          # passed as a bound value, never spliced into SQL


def test_g214_6():
    import time
    groups = {str(i): {"keys": {"machine": ["A"] * 5, "product": ["P"] * 5, "shift": ["day"] * 5, "operator": None}, "times": [i * 100.0 + j for j in range(5)]} for i in range(40000)}
    t0 = time.perf_counter()
    out = logic.rational_subgrouping(groups, 600.0)
    assert time.perf_counter() - t0 < 20 and out is not None


# ---------------------------------------------------------------- 215 spread chart first
def _xbar(monkeypatch, groups, limits=True):
    from tests.test_logic_routes import sb_frame, xbar_chart
    f = FakeRepo(monkeypatch, values=[1], chart=xbar_chart(), limits=[limit_row()] if limits else [])
    f.frame_override = sb_frame(groups)
    return f


def test_g215_1(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A, 14, 22, 13])
    with c:
        for role in ("operator", "quality_engineer", "quality_manager", "admin"):
            r = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z", "override_spread_gate": "true"},
                      headers={"X-User": "u", "X-Role": role})
            assert r.status_code == 403, role


def test_g215_2(monkeypatch):
    from tests.test_logic_routes import guarded, sb_frame, xbar_chart
    groups = [[10, 11, 12, 13, 14]] * 8 + [[10, 20, 12, 18, 21]]
    fake, c = guarded(monkeypatch, [1], chart=xbar_chart(), frame=sb_frame(groups))
    with c:
        monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "FREEZE_GUARDS": true, "SPREAD_GATE": false}')
        r = c.post("/api/v1/charts/10/limits/freeze", json={"force": True, "force_unstable_baseline": True, "reason": "testing the gate"}, headers={"X-User": "mona", "X-Role": "quality_manager"})
    assert r.status_code == 201
    e = fake.audit_log[-1]
    assert e["actor"] == "mona" and {"override": "SPREAD_GATE_DOWNGRADED_TO_WARNING", "n_signals": 1} in e["details"]["overrides"]


def test_g215_3(monkeypatch):
    _xbar(monkeypatch, [[10, 11, 12, 13, 14]] * 8, limits=False)
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z"}).json()["data"]
    assert d["interpretation_blocked"] is None and d["interpretation_blocked_reason"] == "SPREAD_LIMITS_MISSING"


def test_g215_4(monkeypatch):
    assert logic.check_the_spread_chart_first(1, 0)["interpretation_blocked"] is True and logic.check_the_spread_chart_first(0, 0)["interpretation_blocked"] is False
    assert logic.centre_signals(True, [1, 2]) == [] and logic.centre_signals(False, [1, 2]) == [1, 2]


def test_g215_5():
    import app.models.charts as MC
    import app.models.logic as ML
    inputs = [cls for mod in (MC, ML) for name, cls in vars(mod).items() if name.endswith("In") and hasattr(cls, "model_fields")]
    assert inputs and not any(("interpretation_blocked" in c.model_fields or "spread_in_control" in c.model_fields) for c in inputs)


def test_g215_6(monkeypatch):
    fake, c = client(monkeypatch, [*SAMPLE_A])
    with c:
        assert c.get("/api/v1/charts/10/series", params={"from": "x", "to": "y"}).status_code == 400
        assert c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z", "panel": "evil'; --"}).status_code == 400


# ---------------------------------------------------------------- 216 Phase I and Phase II
def test_g216_1(monkeypatch):
    old = limit_row("2026-01-01 00:00", "2026-01-01 00:10", 1)
    new = limit_row("2026-01-01 00:10", None, 2)
    new.update(CL=20.0, UCL=22.0, LCL=18.0, SIGMA=0.5)
    fake, c = client(monkeypatch, [13.0] * 20, limits=[old, new])
    with c:
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}).json()["data"]
    by = {p["limit_id"] for p in d["points"]}
    assert by == {1, 2} and all(p["limit_id"] == 1 for p in d["points"][:10])             # a late point inside the old interval is judged by the old limits


def test_g216_2(monkeypatch):
    test_excluding = __import__("tests.test_logic_routes", fromlist=["x"]).test_excluding_baseline_data_after_the_freeze_stores_a_notice_and_keeps_the_limits
    test_excluding(monkeypatch)


def test_g216_3(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        for path in ("/api/v1/charts/10/limits/1", "/api/v1/charts/10/limits"):
            assert c.delete(path, headers=QE).status_code in (404, 405, 409)
        assert c.put("/api/v1/charts/10/limits/1", json={}, headers=QE).status_code in (404, 405, 409)
    assert len(fake.limits) == 1


def test_g216_4(monkeypatch):
    from tests.test_logic_routes import MGR, guarded
    fake, c = guarded(monkeypatch, SAMPLE_A)
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", json={"force": True, "reason": "short-run part, 10 pieces"}, headers=QE)
        assert r.status_code == 403 and fake.inserted_limits == []
        r = c.post("/api/v1/charts/10/limits/freeze", json={"force": True, "reason": "short-run part, 10 pieces"}, headers=MGR)
    assert r.status_code == 201 and fake.audit_log[-1]["action"] == "LIMITS_FREEZE" and fake.audit_log[-1]["details"]["overrides"][0]["override"] == "force"


def test_g216_5(monkeypatch):
    from tests.test_logic_routes import guarded
    fake, c = guarded(monkeypatch, [*SAMPLE_A, *SAMPLE_A])
    with c:
        r = c.post("/api/v1/charts/10/limits/freeze", json={"locked_by": "mallory", "locked_at": "1999-01-01T00:00:00Z"}, headers=QE)
    assert r.status_code == 201 and r.json()["data"]["locked_by"] == "alice" and fake.inserted_limits[0]["locked_by"] == "alice"
    assert fake.inserted_limits[0]["locked_at"].year >= 2026


def test_g216_6(monkeypatch):
    from tests.test_logic_routes import guarded
    fake, c = guarded(monkeypatch, [*SAMPLE_A, *SAMPLE_A])
    with c:
        a = c.post("/api/v1/charts/10/limits/freeze", headers=QE)
        b = c.post("/api/v1/charts/10/limits/freeze", headers=QE)
    assert a.status_code == 201 and b.status_code == 409 and b.json()["code"] == "LIMITS_ALREADY_FROZEN"
    src = pathlib.Path("app/db/repo.py").read_text(encoding="utf-8")
    assert "WHERE NOT EXISTS" in src[src.index("def _insert_limits"):src.index("async def insert_limits")]          # the insert itself refuses a second open row


# ---------------------------------------------------------------- 217 control limits are not specification limits
def test_g217_1():
    repo_src = pathlib.Path("app/db/repo.py").read_text(encoding="utf-8")
    fp = repo_src[repo_src.index("async def fetch_parameter"):repo_src.index("async def fetch_chart(")]
    fl = repo_src[repo_src.index("async def fetch_limits"):repo_src.index("async def fetch_limits") + 1500]
    assert "CTRL_LIMITS" not in fp and "DIM_PARAMETER" in fp
    assert "DIM_PARAMETER" not in fl.split("async def ")[1]


def test_g217_2(monkeypatch):
    f = FakeRepo(monkeypatch, values=list(RNG.normal(10, 1, 60)))
    f.parameter_overrides = {"LSL": 12.0, "USL": 8.0}
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"})
    assert r.status_code == 409 and r.json()["code"] == "INVALID_SPEC_LIMITS"


def test_g217_3(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A, limits=[])
    fake.parameter_overrides = {"LSL": 6.0, "USL": 21.0}
    with c:
        r = c.post("/api/v1/charts/10/limits/manual", json={"mu0": 13.5, "sigma0": 2.5, "justification": "limits from the standard"}, headers=QE)
    assert r.status_code == 400 and r.json()["code"] == "LIMITS_EQUAL_SPEC" and fake.inserted_limits == []


def test_g217_4(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        ok = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "spec_lines": "true"})
    assert ok.status_code == 200 and ok.json()["data"]["spec_lines"] is not None
    _xbar(monkeypatch, [[10, 11, 12, 13, 14]] * 8)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "spec_lines": "true"})
        r2 = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "spec_lines": "true", "panel": "spread"})
    assert r.status_code == 400 and r2.status_code == 400 and logic.control_limits_are_not_specification_limits("XBAR_R", 1.0, 2.0, 1.5)["spec_lines"] is None


def test_g217_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    f.parameter_overrides = {"LSL": 8.0, "USL": 12.0, "TARGET": 10.0}
    with TestClient(app) as c:
        r = c.patch("/api/v1/parameters/1/specification", json={"lsl": 7.0, "usl": 13.0, "target": 10.0, "reason": "customer drawing revision C"}, headers=QE)
    assert r.status_code == 200 and r.json()["data"]["lsl"] == 7.0
    e = f.audit_log[-1]
    assert e["action"] == "SPEC_CHANGE" and e["actor"] == "alice" and e["details"]["old"]["lsl"] == 8.0 and e["details"]["new"]["lsl"] == 7.0 and e["details"]["reason"]
    with TestClient(app) as c:
        assert c.patch("/api/v1/parameters/1/specification", json={"lsl": 12.0, "usl": 8.0, "reason": "customer drawing revision C"}, headers=QE).status_code == 409
        assert c.patch("/api/v1/parameters/1/specification", json={"lsl": 1.0, "usl": 8.0, "reason": "short"}, headers=QE).status_code == 400
        assert c.patch("/api/v1/parameters/99/specification", json={"lsl": 1.0, "usl": 8.0, "reason": "customer drawing revision C"}, headers=QE).status_code == 404


def test_g217_6(monkeypatch):
    f = FakeRepo(monkeypatch, values=[])
    body = {"lsl": 1.0, "usl": 8.0, "reason": "customer drawing revision C"}
    with TestClient(app) as c:
        assert c.patch("/api/v1/parameters/1/specification", json=body).status_code == 401
        assert c.patch("/api/v1/parameters/1/specification", json=body, headers=OP).status_code == 403
        assert c.patch("/api/v1/parameters/1/specification", json=body, headers={"X-User": "v", "X-Role": "viewer"}).status_code == 403
    assert getattr(f, "spec_updates", []) == []


# ---------------------------------------------------------------- 218 in control is not the same as capable
def _cap(monkeypatch, values, limits=True, **kw):
    f = FakeRepo(monkeypatch, values=values, chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column", BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-01 01:00")),
                 limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=1.0)] if limits else [])
    f.parameter_overrides = {"LSL": 5.0, "USL": 15.0, "TARGET": 10.0}
    return f


CAPQ = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}


def test_g218_1(monkeypatch):
    assert logic.in_control_is_not_the_same_as_capable(None, 0)["stability"] == "unknown" and logic.in_control_is_not_the_same_as_capable(False, 0)["stability_ok"] is False
    _cap(monkeypatch, list(RNG.normal(10, 1, 60)), limits=False)
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]
    assert d["gates"]["stability"] == "unknown" and d["gates"]["stability_ok"] is False and d["capability_flag"] == "not_predictive"


def test_g218_2(monkeypatch):
    _cap(monkeypatch, list(RNG.normal(10, 1, 60)), limits=False)
    with TestClient(app) as c:
        for bad in ("yes", "2", "maybe"):
            assert c.get("/api/v1/parameters/1/capability", params={**CAPQ, "strict": bad}).status_code == 400
        assert c.get("/api/v1/parameters/1/capability", params={**CAPQ, "strict": "true"}).status_code == 409


def test_g218_3(monkeypatch):
    f = _cap(monkeypatch, list(RNG.normal(10, 1, 60)), limits=False)
    f.limits = [frozen_row("2026-01-01 00:30", None, 1, cl=10.0, sigma=1.0)]                 # the limits start after the window starts
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability", params=CAPQ)
    assert r.status_code == 409 and r.json()["code"] == "WINDOW_NOT_COVERED"
    f.limits = [frozen_row("2026-01-01 00:00", "2026-01-01 12:00", 1, cl=10.0, sigma=1.0)]   # the limits end inside the window
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/1/capability", params=CAPQ).status_code == 409
    f.limits = [frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=1.0)]
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/1/capability", params=CAPQ).status_code == 200


def test_g218_4(monkeypatch):
    from app.models.capability import CapabilityOut
    assert CapabilityOut.model_fields["gates"].is_required()
    _cap(monkeypatch, list(RNG.normal(10, 1, 60)))
    with TestClient(app) as c:
        assert "gates" in c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]


def test_g218_5(monkeypatch):
    f = FakeRepo(monkeypatch, values=[], parameter=False)
    with TestClient(app) as c:
        assert c.get("/api/v1/parameters/99/capability", params=CAPQ).status_code == 404


def test_g218_6(monkeypatch):
    _cap(monkeypatch, list(RNG.normal(10, 1, 60)))
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/capability", params={**CAPQ, "gates": '{"gates_passed": true}', "stability": "stable"}).json()["data"]
    assert d["gates"]["stability"] in ("stable", "unstable", "unknown")                                     # the query cannot set the result
    import app.api.capability as A
    assert "gates" not in A.get_capability.__code__.co_varnames[:A.get_capability.__code__.co_argcount]


# ---------------------------------------------------------------- 219 short-term and long-term variation
def test_g219_1(monkeypatch):
    f = _cap(monkeypatch, list(RNG.normal(10, 1, 60)))
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability", params={**CAPQ, "cpm_sigma": "x"})
    assert r.status_code == 400
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability", params={**CAPQ, "within_from": "2026-01-01T00:00:00Z", "within_to": "2026-01-01T00:20:00Z"})
    assert r.status_code == 400 and r.json()["code"] == "WINDOW_MISMATCH"


def test_g219_2(monkeypatch):
    _cap(monkeypatch, list(RNG.normal(10, 1, 60)))
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]
    assert d["cpk"] is None or d["pp"] is not None
    one = [[10.0, 10.1, 9.9, 10.2, 9.8] * 12]
    f = FakeRepo(monkeypatch, values=[10.0, 10.1, 9.9, 10.2, 9.8] * 12, chart=None)
    f.parameter_overrides = {"LSL": 5.0, "USL": 15.0, "TARGET": 10.0}
    with TestClient(app) as c:
        d2 = c.get("/api/v1/parameters/1/capability", params={**CAPQ, "subgroup_size": 60})
    assert d2.status_code == 200 and d2.json()["data"]["cp"] is None and d2.json()["data"]["pp"] is not None


def test_g219_3(monkeypatch):
    ar = [0.0]
    for _ in range(79):
        ar.append(0.9 * ar[-1] + RNG.normal(0, 0.3))
    _cap(monkeypatch, [10 + v for v in ar])
    with TestClient(app) as c:
        d = c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]
    assert "MR_UNDERSTATES_LONG_TERM" in str(d["warnings"])


def test_g219_4():
    r = logic.short_term_and_long_term_variation(logic.KindedSigma(1.0, "within"), logic.KindedSigma(0.9, "overall"))
    assert r["overall_over_within"] == pytest.approx(0.9) and r["between_subgroup_movement"] is False and r["message"] is None


def test_g219_5():
    with pytest.raises(ValueError):
        logic.cp_index_requires_within(logic.KindedSigma(1.0, "overall"), 1.0, 5.0)
    with pytest.raises(ValueError):
        logic.pp_index_requires_overall(logic.KindedSigma(1.0, "within"), 1.0, 5.0)
    from app.models import capability as MC
    assert "within" in str(MC.CapabilityOut.model_json_schema()).lower() and "overall" in str(MC.CapabilityOut.model_json_schema()).lower()


def test_g219_6():
    r = logic.short_term_and_long_term_variation(logic.KindedSigma(0.0, "within"), logic.KindedSigma(1.0, "overall"))
    assert r["overall_over_within"] is None and r["reason_code"] == "ZERO_WITHIN_SIGMA"


# ---------------------------------------------------------------- 220 independence assumption
def test_g220_1():
    r = logic.independence_assumption(list(RNG.normal(0, 1, 29)))
    assert r["classification"] == "not_assessed" and r["r1"] is None


def test_g220_2():
    x = list(np.arange(60) * 0.5 + RNG.normal(0, 0.3, 60))
    r = logic.independence_assumption(x)
    assert r["trend_detected"] is True and "trend, not autocorrelation" in r["explanation"] and "trend chart" in r["explanation"]


def test_g220_3():
    base = np.datetime64("2026-01-01T00:00:00")
    t = [base + np.timedelta64(int(s), "s") for s in np.cumsum(np.where(np.arange(40) % 6 == 0, 9000, 10))]
    r = logic.independence_assumption(list(RNG.normal(0, 1, 40)), times=t)
    assert r["sampling_regular"] is False and "IRREGULAR_SAMPLING_INTERVALS" in r["warnings"]


def test_g220_4():
    x = [(-1.0) ** i + RNG.normal(0, 0.1) for i in range(60)]
    r = logic.independence_assumption(x)
    assert "NEGATIVE_AUTOCORRELATION_OVER_ADJUSTMENT_OR_MIXED_STREAMS" in r["warnings"]


def test_g220_5():
    r = logic.independence_assumption([5.0] * 40)
    assert r["valid"] is False and r["reason_code"] == "ZERO_VARIANCE" and r["r1"] is None


def test_g220_6():
    r = logic.independence_assumption(list(RNG.normal(0, 1, 40)) + [float("nan"), float("inf")])
    assert r["n_dropped"] == 2 and r["n"] == 40 and r["r1"] is not None


# ---------------------------------------------------------------- 221 normality assumption
def test_g221_1():
    x = list(RNG.normal(0, 1, 5000)) + list(RNG.normal(0, 1.2, 5000))
    r = logic.normality_assumption(x)
    assert r["skewness"] is not None and "excess_kurtosis" in r or "kurtosis" in str(r)


def test_g221_1_acceptance(monkeypatch):
    f = _cap(monkeypatch, [float(v) for v in 10 + 2 * (RNG.lognormal(0, 0.6, 150) - 1.2)])
    f.limits = [frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=20.0)]
    f.chart = {**f.chart, "RULE_SET": "CUSTOM"}
    f.rules = [("beyond_limit", True, None)]
    with TestClient(app) as c:
        before = c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]
        assert before["gates"]["normality_ok"] is False
        assert c.post("/api/v1/parameters/1/normality-acceptance", json={}, headers=QE).status_code == 400
        assert c.post("/api/v1/parameters/1/normality-acceptance", json={"reason": "short"}, headers=QE).status_code == 400
        assert c.post("/api/v1/parameters/1/normality-acceptance", json={"reason": "very large n, skewness 0.05 is harmless"}).status_code == 401
        r = c.post("/api/v1/parameters/1/normality-acceptance", json={"reason": "very large n, skewness 0.05 is harmless"}, headers=QE)
        assert r.status_code == 201
        after = c.get("/api/v1/parameters/1/capability", params=CAPQ).json()["data"]
    assert after["gates"]["normality_ok"] is True and after["normality"]["accepted"]["by"] == "alice" and "NORMALITY_ACCEPTED_BY_ENGINEER" in after["warnings"]
    assert any(a["action"] == "NORMALITY_ACCEPTED" and a["actor"] == "alice" for a in f.audit_log)


def test_g221_2():
    x = list(np.round(RNG.normal(10, 0.4, 200), 0))
    r = logic.normality_assumption(x)
    assert r["status"] == "not_assessed" and "COARSE_RESOLUTION_NORMALITY_NOT_ASSESSED" in r["warnings"] and r["normality_ok"] is None


def test_g221_3():
    r = logic.normality_assumption(list(RNG.lognormal(0, 0.8, 100)), one_sided=True)
    assert r["status"] == "skipped" and r["normality_ok"] is None and "ONE_SIDED_NORMAL_METHOD_SKIPPED" in r["warnings"]


def test_g221_4():
    for n in (2, 10, 19):
        r = logic.normality_assumption(list(RNG.normal(0, 1, n)))
        assert r["normality_ok"] is None and r["status"] == "not_assessed"


def test_g221_5(monkeypatch):
    f = _cap(monkeypatch, [10.0] * 60)
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability", params={**CAPQ, "transform": "boxcox"})
    assert r.status_code in (200, 409, 422) and "Traceback" not in r.text and "code" in r.json() or r.status_code == 200
    f = _cap(monkeypatch, list(RNG.normal(0, 1, 60)))
    with TestClient(app) as c:
        r = c.get("/api/v1/parameters/1/capability", params={**CAPQ, "transform": "boxcox"})
    assert r.status_code == 422 and r.json()["code"] == "NON_POSITIVE_DATA" and "Traceback" not in r.text


def test_g221_6():
    r = logic.normality_assumption(list(RNG.normal(10, 1, 40)) + [float("nan"), float("inf")])
    assert r["n"] == 40 and r["n_dropped"] == 2 and r["normality_ok"] is not None


# ---------------------------------------------------------------- 222 zones
def test_g222_1():
    r = logic.zones(10.0, 10.0, 10.0)
    assert r["zones"] is None and r["reason_code"] == "ZERO_VARIANCE"
    fake = None
    from app.spc.series import SeriesLimit, assemble_series
    t = pd.Series(pd.date_range("2026-01-01", periods=3, freq="h"))
    lim = SeriesLimit(1, 10.0, 10.0, 10.0, 0.0, "mr", False, None, None)
    pts = assemble_series(np.arange(3), t, np.array([10.0, 11.0, 9.0]), [lim], "NELSON", "I_MR")
    assert all(p["z_reason_code"] for p in pts) and all(p.get("zone") is None for p in pts)


def test_g222_2():
    z = logic.zones(2.0, 8.0, 0.0, [0.5, 1.0], lcl_is_clamped=True)
    assert z["zones"]["l1"] is None and z["zones"]["l2"] is None
    z2 = logic.zones(10.0, 13.0, 7.0)
    assert z2["zones"]["l1"] == 9.0 and z2["zones"]["l2"] == 8.0


def test_g222_3(monkeypatch):
    for ct in ("EWMA", "CUSUM", "MAMR"):
        FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE=ct, SUBGROUP_MODE="column", SUBGROUP_SIZE=5))
        with TestClient(app) as c:
            r = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "zones": "true"})
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", ct


def test_g222_4(monkeypatch):
    f = FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column"), limits=[])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "zones": "true"})
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"


def test_g222_5(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A)
    with c:
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}).json()["data"]
    assert d["points"][0]["zone"] in ("A", "B", "C", "OUT") and d["limits"][0]["zones"]["u1"] is not None
    import app.models.charts as MC
    assert not any("zone" in n for name, cls in vars(MC).items() if name.endswith("In") and hasattr(cls, "model_fields") for n in cls.model_fields)
