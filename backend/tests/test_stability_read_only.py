"""The Statistics page must save nothing, and the stability check must judge exactly as it did when it still saved the signals.

The REAL SQL of app.db.repo runs on an in-memory SQLite database (tests/sqlite_snowflake.py), writes included, so any write would change a row here.
IN MEMORY ONLY: this does not verify Snowflake."""
import asyncio
import json
import pathlib
import random

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.db import repo
from app.main import app
from app.services import charts as ch
from app.services import logic as lsvc
from tests.sqlite_snowflake import SqliteSnowflake

REAL_INSERT_AUDIT = repo.insert_audit        # taken before conftest.py replaces it with a stub that writes nothing

PAGE_REQUESTS = json.loads((pathlib.Path(__file__).resolve().parents[2] / "frontend" / "src" / "test" / "page-requests.json").read_text(encoding="utf-8"))
T0 = pd.Timestamp("2026-01-01 00:00:00")
FROM, TO = "2026-01-01T00:00:00Z", "2026-01-01T02:00:00Z"                    # minutes 0..119; readings go on to minute 149
W_FROM, W_TO = T0.to_pydatetime(), (T0 + pd.Timedelta(minutes=120)).to_pydatetime()
CHARTS = {1: ("I_MR", {}), 2: ("EWMA", {"LAMBDA": 0.2, "EWMA_L": 3.0}), 3: ("CUSUM", {"CUSUM_K": 0.5, "CUSUM_H": 5.0})}
NOTE_COLUMNS = ("ACKNOWLEDGED_BY", "ACKNOWLEDGED_AT", "ACKNOWLEDGE_NOTE", "STATUS", "CAUSE_CODE", "ACTION_TEXT", "VERIFICATION", "CLOSED_BY", "CLOSED_AT")


def _readings(db, param, product, n, first_id, spikes):
    values = np.random.default_rng(param).normal(10.0, 0.4, n)
    for i, v in spikes.items():
        values[i] = v
    for i, v in enumerate(values):
        db.insert("V_MEASUREMENT", MEASUREMENT_ID=first_id + i, PARAM_ID=param, MACHINE_ID="M1", PRODUCT_ID=product, MEASURED_AT=T0 + pd.Timedelta(minutes=i),
                  VALUE=float(v), QUALITY=192)


def _signals(client, chart_id, to=TO):
    """The chart signals ACTION (unchanged): it evaluates and saves."""
    return client.get(f"/api/v1/charts/{chart_id}/signals", params={"from": FROM, "to": to})


def _stale(db, chart_id, point_id, **life_cycle):
    """A stored signal on an ordinary reading: a new evaluation does not detect it again."""
    return db.insert("CTRL_SIGNAL", CHART_ID=chart_id, POINT_ID=point_id, RULE_CODE="beyond_limit", SIDE="upper", SEVERITY="high", PATTERN_POINT_IDS="[]",
                     LIMIT_ID=chart_id, DETECTED_AT=T0, **life_cycle)


def _acknowledged(who, note, **more):
    return {"ACKNOWLEDGED_BY": who, "ACKNOWLEDGED_AT": T0 + pd.Timedelta(hours=3), "ACKNOWLEDGE_NOTE": note, "STATUS": "acknowledged", **more}


@pytest.fixture
def plant(monkeypatch):
    """Parameter 1001 with three charts on frozen limits and stored signals with acknowledgements and action notes; parameter 2000 without charts."""
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    db = SqliteSnowflake()
    db.install(monkeypatch)
    monkeypatch.setattr(repo, "insert_audit", REAL_INSERT_AUDIT)                # with the stub an unwanted audit write would go unseen
    for pid in (1001, 2000):
        db.insert("DIM_PARAMETER", PARAM_ID=pid, MACHINE_ID="M1", TAG=f"T{pid}", UOM="mm", LSL=7.0, USL=13.0, TARGET=10.0, IS_ONE_SIDED=False,
                  IS_CONTROL_MATERIAL=False, EXPECTED_DRIFT=False, IS_CUSTOMER_CRITICAL=False)
    _readings(db, 1001, "P1", 150, 100000, {20: 14.5, 50: 5.5, 90: 14.0, 135: 15.0})
    _readings(db, 2000, "P1", 60, 200000, {})
    for cid, (kind, extra) in CHARTS.items():
        db.insert("CTRL_CHART_CONFIG", CHART_ID=cid, PARAM_ID=1001, CHART_TYPE=kind, SUBGROUP_MODE="column", RULE_SET="WE", BASELINE_FROM=T0,
                  BASELINE_TO=T0 + pd.Timedelta(minutes=19), IS_ACTIVE=True, IS_CRITICAL=False, **extra)
        db.insert("CTRL_LIMITS", LIMIT_ID=cid, CHART_ID=cid, CL=10.0, UCL=11.5, LCL=8.5, SIGMA=0.5, SIGMA_METHOD="mr", N_POINTS=25, LIMIT_SOURCE="phase1",
                  VALID_FROM=T0 - pd.Timedelta(days=1), LOCKED_BY="alice", LOCKED_AT=T0 - pd.Timedelta(days=1), CONSTANTS_VERSION=ch.CONSTANTS_VERSION)
    with TestClient(app) as client:
        # setup through the unchanged chart signals action, over all readings, so that some stored signals lie outside the selected window
        for cid in CHARTS:
            r = _signals(client, cid, to="2026-01-01T03:00:00Z")
            assert r.status_code == 200, r.text
        stored = sorted((s for s in db.rows("CTRL_SIGNAL") if s["CHART_ID"] == 1 and s["POINT_ID"] < 100120), key=lambda s: s["POINT_ID"])
        assert len(stored) >= 3, stored
        resolved, unresolved = stored[0], stored[1]
        db.conn.execute("UPDATE CTRL_SIGNAL SET ACKNOWLEDGED_BY='olga', ACKNOWLEDGED_AT='2026-01-01 03:00:00.000000', ACKNOWLEDGE_NOTE='seen', STATUS='in_action', "
                        "CAUSE_CODE='TOOL', ACTION_TEXT='changed the tool' WHERE SIGNAL_ID=?", (resolved["SIGNAL_ID"],))
        db.conn.execute("UPDATE CTRL_SIGNAL SET ACKNOWLEDGED_BY='omar', ACKNOWLEDGED_AT='2026-01-01 03:00:00.000000', ACKNOWLEDGE_NOTE='looking', STATUS='acknowledged' "
                        "WHERE SIGNAL_ID=?", (unresolved["SIGNAL_ID"],))
        gone = {
            "closed with notes": _stale(db, 1, 100005, **_acknowledged("nina", "false alarm", CAUSE_CODE="GAUGE", ACTION_TEXT="recalibrated", VERIFICATION="ok",
                                                                         CLOSED_BY="nina", CLOSED_AT=T0 + pd.Timedelta(hours=4)) | {"STATUS": "closed"}),
            "acknowledged only": _stale(db, 1, 100007, **_acknowledged("raj", "to be checked")),
            "never acknowledged": _stale(db, 1, 100009),
        }
        db.statements.clear()
        yield db, client, gone


def _page(client, param, product, start, end, size):
    values = {"{param}": str(param), "{machine}": "M1", "{product}": product, "{from}": start, "{to}": end, "{size}": str(size)}

    def fill(text):
        for key, value in values.items():
            text = text.replace(key, value)
        return text

    out = {}
    for spec in PAGE_REQUESTS:
        query = {k: fill(str(v)) for k, v in spec["query"].items()}
        r = client.request(spec["method"], fill(spec["path"]), params=query)
        if spec["key"] == "list":
            out["list"] = r
        else:                                                       # a combined answer: look at every result inside it
            assert r.status_code == 200, r.text
            out.update({k: _Result(v) for k, v in r.json()["data"]["results"].items()})
    return out


class _Result:
    def __init__(self, result):
        self.status_code, self._body, self.text = result["status"], result["body"], json.dumps(result["body"])

    def json(self):
        return self._body


SELECTIONS = [("opening the page", 1001, "P1", FROM, TO, 5), ("another time window", 1001, "P1", "2026-01-01T00:10:00Z", "2026-01-01T01:40:00Z", 5),
              ("another group size", 1001, "P1", FROM, TO, 4), ("a window with later readings", 1001, "P1", FROM, "2026-01-01T02:30:00Z", 5),
              ("another parameter", 2000, "P1", FROM, TO, 5), ("a product without readings", 1001, "ZZ", FROM, TO, 5)]


def test_nothing_the_page_sends_saves_anything(plant):
    db, client, gone = plant
    before = db.snapshot()
    for label, param, product, start, end, size in SELECTIONS:
        answers = _page(client, param, product, start, end, size)
        assert len(answers) == 40                                                            # the parameter list and the 39 results
        assert [(k, r.status_code) for k, r in answers.items() if r.status_code >= 500] == [], label
        assert db.snapshot() == before, label
        if label == "opening the page":                                        # the check really ran on frozen limits and stored signals
            assert answers["capability"].status_code == 200, answers["capability"].text
            gates = answers["capability"].json()["data"]["gates"]
            assert gates["stability"] == "unstable" and gates["n_signals"] > 0
            assert answers["prediction"].json()["data"]["stability_gate"] == "unstable"
    assert db.statements and all(s.upper().startswith("SELECT ") for s in db.statements), [s for s in db.statements if not s.upper().startswith("SELECT ")][:3]
    assert any("FROM CTRL_LIMITS" in s for s in db.statements) and any("FROM CTRL_SIGNAL" in s for s in db.statements)


@pytest.mark.parametrize("path, extra", [("capability", {}), ("capability", {"strict": "true"}), ("stats/prediction-interval", {})])
def test_rows_ids_acknowledgements_and_notes_stay(plant, path, extra):
    db, client, gone = plant
    before = db.rows("CTRL_SIGNAL")
    for _ in range(3):
        r = client.get(f"/api/v1/parameters/1001/{path}", params={"from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1", **extra})
        assert r.status_code in (200, 409), r.text
    assert db.rows("CTRL_SIGNAL") == before
    after = {s["SIGNAL_ID"]: s for s in db.rows("CTRL_SIGNAL")}
    assert set(gone.values()) <= set(after)                                     # also the signals a new evaluation would not detect again
    assert after[gone["closed with notes"]]["ACTION_TEXT"] == "recalibrated" and after[gone["acknowledged only"]]["ACKNOWLEDGE_NOTE"] == "to be checked"
    assert all(s.upper().startswith("SELECT ") for s in db.statements)


def test_the_comparison_does_see_a_write(plant):
    """Control: the chart signals action still saves, and this database shows it."""
    db, client, _ = plant
    before = db.snapshot()
    assert _signals(client, 1).status_code == 200
    assert db.snapshot() != before and any(s.upper().startswith("DELETE FROM CTRL_SIGNAL") for s in db.statements)


@pytest.mark.xfail(strict=True, reason="KNOWN BUG (docs/KNOWN_ISSUES.md, 1): the chart signals request deletes the acknowledgement and notes of a signal "
                                       "that is not detected again. To be fixed before the Warnings page.")
def test_chart_signals_request_keeps_the_notes_of_a_signal_that_is_not_detected_again(plant):
    db, client, gone = plant
    assert _signals(client, 1).status_code == 200
    kept = {(s["POINT_ID"], s["ACKNOWLEDGE_NOTE"]) for s in db.rows("CTRL_SIGNAL")}
    assert {(100005, "false alarm"), (100007, "to be checked")} <= kept


# ------------------------------------------------------------------ same rules as before

async def _save_then_read(chart_id, t_from, t_to):
    """What the stability check did before: run the chart signals action (which saves), then read every stored signal of the chart."""
    try:
        await ch.get_signals(chart_id, t_from, t_to, None)
    except (lsvc.InvalidInput, lsvc.PreconditionFailed):
        pass
    return lsvc._records((await repo.fetch_signals_of_charts([chart_id])).frame)


def _shuffle_life_cycle(db, seed):
    """Random life-cycle states on the stored signals, plus random signals that will not be detected again."""
    rng = random.Random(seed)
    states = [{}, _acknowledged("a", "n"), _acknowledged("a", "n", CAUSE_CODE="TOOL"), {"STATUS": "open"}, {"STATUS": "closed"}, {"STATUS": "closed_no_cause"},
              {"STATUS": "in_action", "CAUSE_CODE": "X"}, {"ACKNOWLEDGED_BY": "old row without status"}, {"CAUSE_CODE": "cause on an open row"}]
    for row in db.rows("CTRL_SIGNAL"):
        if rng.random() < 0.15:
            db.conn.execute("DELETE FROM CTRL_SIGNAL WHERE SIGNAL_ID=?", (row["SIGNAL_ID"],))         # detected again but never stored
            continue
        state = {**dict.fromkeys(NOTE_COLUMNS), **rng.choice(states)}
        db.conn.execute(f"UPDATE CTRL_SIGNAL SET {', '.join(c + '=?' for c in state)} WHERE SIGNAL_ID=?",
                        [str(v) if isinstance(v, pd.Timestamp) else v for v in state.values()] + [row["SIGNAL_ID"]])
    for _ in range(rng.randrange(0, 5)):
        _stale(db, rng.choice(list(CHARTS)), 100000 + rng.randrange(0, 150), **rng.choice(states))


def _keys(db_rows):
    return {s["SIGNAL_ID"]: (s["CHART_ID"], s["POINT_ID"], s["RULE_CODE"], s["SIDE"]) for s in db_rows}


def _compare(db, monkeypatch, t_from, t_to):
    saved = [tuple(r.values()) for r in db.rows("CTRL_SIGNAL")]
    before_keys = _keys(db.rows("CTRL_SIGNAL"))
    new = asyncio.run(lsvc.stability_gate(1001, t_from, t_to))
    assert [tuple(r.values()) for r in db.rows("CTRL_SIGNAL")] == saved
    with monkeypatch.context() as m:
        m.setattr(lsvc, "_signals_as_reevaluated", _save_then_read)
        old = asyncio.run(lsvc.stability_gate(1001, t_from, t_to))
    for field in ("stability", "stability_ok", "n_signals", "capability_flag", "chart_ids"):
        assert new[field] == old[field], (field, new, old)
    # ids: the old way gave re-saved signals NEW ids. Without saving, the ids are the stored ids of those of its signals that were stored before.
    old_keys = [_keys(db.rows("CTRL_SIGNAL"))[i] for i in old["signal_ids"]]
    assert sorted(before_keys[i] for i in new["signal_ids"]) == sorted(set(old_keys) & set(before_keys.values()))
    return new


@pytest.mark.parametrize("seed", range(40))
def test_the_verdict_is_what_saving_and_then_counting_gave(plant, monkeypatch, seed):
    db, _, _ = plant
    _shuffle_life_cycle(db, seed)
    rng = random.Random(1000 + seed)
    start = rng.choice([0, 0, 10, 30, 60])
    end = rng.choice([40, 100, 120, 150, 180])
    if end <= start:
        end = start + 60
    _compare(db, monkeypatch, (T0 + pd.Timedelta(minutes=start)).to_pydatetime(), (T0 + pd.Timedelta(minutes=end)).to_pydatetime())


def test_a_stale_signal_does_not_count_just_as_before(plant, monkeypatch):
    db, _, gone = plant
    out = _compare(db, monkeypatch, W_FROM, W_TO)
    assert out["stability"] == "unstable" and gone["acknowledged only"] not in out["signal_ids"] and gone["never acknowledged"] not in out["signal_ids"]


def test_the_boundary_between_stable_and_unstable_is_the_same_as_before(plant, monkeypatch):
    db, _, _ = plant
    db.conn.execute("UPDATE CTRL_SIGNAL SET STATUS='closed'")
    out = _compare(db, monkeypatch, W_FROM, W_TO)
    assert (out["stability"], out["n_signals"], out["signal_ids"]) == ("stable", 0, [])
    first = min((r for r in db.rows("CTRL_SIGNAL") if r["CHART_ID"] == 1 and r["POINT_ID"] == 100020), key=lambda r: r["SIGNAL_ID"])
    db.conn.execute("UPDATE CTRL_SIGNAL SET STATUS=NULL, ACKNOWLEDGED_BY=NULL WHERE SIGNAL_ID=?", (first["SIGNAL_ID"],))
    out = _compare(db, monkeypatch, W_FROM, W_TO)
    assert (out["stability"], out["n_signals"]) == ("unstable", 1)


def test_a_signal_never_stored_still_counts_and_has_no_id(plant, monkeypatch):
    db, _, _ = plant
    db.conn.execute("DELETE FROM CTRL_SIGNAL")
    out = _compare(db, monkeypatch, W_FROM, W_TO)               # _compare checks that the read-only check left the (empty) table as it was
    assert out["n_signals"] > 0 and out["signal_ids"] == []


def test_a_chart_that_cannot_be_evaluated_counts_its_stored_signals_as_before(plant, monkeypatch):
    db, _, _ = plant
    db.insert("CTRL_CHART_CONFIG", CHART_ID=9, PARAM_ID=1001, CHART_TYPE="P_CHART", SUBGROUP_MODE="column", RULE_SET="WE", IS_ACTIVE=True, IS_CRITICAL=False)
    db.insert("CTRL_LIMITS", LIMIT_ID=9, CHART_ID=9, CL=0.1, UCL=0.2, LCL=0.0, SIGMA=0.03, SIGMA_METHOD="p", N_POINTS=25, VALID_FROM=T0 - pd.Timedelta(days=1), LOCKED_BY="alice",
              LOCKED_AT=T0)
    _stale(db, 9, 100003)
    out = _compare(db, monkeypatch, W_FROM, W_TO)
    assert 9 in out["chart_ids"] and out["n_signals"] > 0


# ------------------------------------------------------------------ the audit entry of the minimum-readings override stays (direct requests only)

OVERRIDE = {"from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1", "min_n": 5, "override_reason": "short validation run for this test"}


def _only_audit_changed(before, after):
    return [t for t in before if before[t] != after[t]] == ["AUDIT_LOG"]


def test_a_valid_direct_request_with_min_n_still_records_the_audit_entry(plant):
    db, client, _ = plant
    before = db.snapshot()
    r = client.get("/api/v1/parameters/1001/capability", params=OVERRIDE, headers={"X-User": "mia", "X-Role": "quality_manager"})
    assert r.status_code == 200, r.text
    assert _only_audit_changed(before, db.snapshot())
    [row] = db.rows("AUDIT_LOG")
    assert (row["ACTOR"], row["ACTOR_ROLE"], row["ACTION"], row["ENTITY_TYPE"], row["ENTITY_ID"]) == ("mia", "quality_manager", "CAPABILITY_MIN_OVERRIDE", "PARAMETER", "1001")
    details = json.loads(row["DETAILS"])
    assert details["min_n"] == 5 and details["reason"] == OVERRIDE["override_reason"] and details["window_from"] and details["window_to"]


@pytest.mark.parametrize("headers, status", [({}, 401), ({"X-User": "mia", "X-Role": "operator"}, 403)])
def test_a_refused_override_saves_nothing(plant, headers, status):
    db, client, _ = plant
    before = db.snapshot()
    assert client.get("/api/v1/parameters/1001/capability", params=OVERRIDE, headers=headers).status_code == status
    assert db.snapshot() == before


def test_known_issue_the_override_setting_skips_the_role_check(plant, monkeypatch):
    """Documents today's behaviour (docs/KNOWN_ISSUES.md, 3): with the setting on, no headers and no role are needed."""
    db, client, _ = plant
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "ALLOW_MIN_N_OVERRIDE": True}))
    assert client.get("/api/v1/parameters/1001/capability", params=OVERRIDE).status_code == 200
    [row] = db.rows("AUDIT_LOG")
    assert (row["ACTOR"], row["ACTOR_ROLE"]) == ("test-environment", "test-environment")
