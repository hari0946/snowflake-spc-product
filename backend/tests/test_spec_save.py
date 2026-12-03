"""Saving specification limits (PATCH /parameters/{id}/specification): exactly one parameter row changes and one audit row is added, or nothing at all.
Real repo SQL on in-memory SQLite: this does not verify Snowflake."""
import json

from tests.test_stability_read_only import FROM, TO, plant      # noqa: F401  (plant is a fixture; it keeps the real audit insert)

URL = "/api/v1/parameters/2000/specification"
BODY = {"lsl": 6.0, "usl": 14.0, "target": 10.5, "reason": "customer drawing revision C"}
QE = {"X-User": "alice", "X-Role": "quality_engineer"}


def _tables_except(db, *names):
    return {k: v for k, v in db.snapshot().items() if k not in names}


def test_saving_changes_one_parameter_adds_one_audit_row_and_nothing_else(plant):
    db, client, _ = plant
    others, before = _tables_except(db, "DIM_PARAMETER", "AUDIT_LOG"), {p["PARAM_ID"]: p for p in db.rows("DIM_PARAMETER")}
    audits = len(db.rows("AUDIT_LOG"))
    db.statements.clear()
    r = client.patch(URL, json=BODY, headers=QE)
    assert r.status_code == 200, r.text
    after = {p["PARAM_ID"]: p for p in db.rows("DIM_PARAMETER")}
    assert (after[2000]["LSL"], after[2000]["USL"], after[2000]["TARGET"]) == (6.0, 14.0, 10.5)
    assert {k: v for k, v in after[2000].items() if k not in ("LSL", "USL", "TARGET")} == {k: v for k, v in before[2000].items() if k not in ("LSL", "USL", "TARGET")}
    assert after[1001] == before[1001]
    assert _tables_except(db, "DIM_PARAMETER", "AUDIT_LOG") == others                 # control limits, signals and readings are untouched
    new = db.rows("AUDIT_LOG")
    assert len(new) == audits + 1
    row = new[-1]
    assert (row["ACTOR"], row["ACTOR_ROLE"], row["ACTION"], row["ENTITY_TYPE"], str(row["ENTITY_ID"])) == ("alice", "quality_engineer", "SPEC_CHANGE", "PARAMETER", "2000")
    details = json.loads(row["DETAILS"])
    assert details["old"] == {"lsl": 7.0, "usl": 13.0, "target": 10.0} and details["new"] == {"lsl": 6.0, "usl": 14.0, "target": 10.5} and details["reason"] == BODY["reason"]
    writes = [s.split()[0] for s in db.statements if s.split()[0] not in ("SELECT", "BEGIN", "COMMIT", "ROLLBACK")]
    assert writes == ["UPDATE", "INSERT"]
    # the next look at the page uses the saved limits without anything typed
    page = client.get("/api/v1/parameters/2000/page-statistics", params={"from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1", "subgroup_size": 5, "group": "slow"})
    cap = page.json()["data"]["results"]["capability"]["body"]["data"]
    assert (cap["lsl"], cap["usl"]) == (6.0, 14.0)


def test_two_rows_with_the_same_id_save_nothing(plant):
    db, client, _ = plant
    for statement in ("CREATE TABLE COPY_P AS SELECT * FROM DIM_PARAMETER", "DROP TABLE DIM_PARAMETER", "ALTER TABLE COPY_P RENAME TO DIM_PARAMETER"):
        db.conn.execute(statement)                                    # Snowflake does not enforce the primary key; the copy has none either
    db.insert("DIM_PARAMETER", PARAM_ID=2000, MACHINE_ID="M2", TAG="SAME_ID", LSL=1.0, USL=2.0, TARGET=1.5)
    before = db.snapshot()
    r = client.patch(URL, json=BODY, headers=QE)
    assert r.status_code == 409 and r.json()["code"] == "PARAM_ID_NOT_UNIQUE", r.text
    assert db.snapshot() == before


def test_refusals_save_nothing(plant):
    db, client, _ = plant
    before = db.snapshot()
    assert client.patch(URL, json=BODY).status_code == 401
    assert client.patch(URL, json=BODY, headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
    assert client.patch(URL, json={**BODY, "lsl": 15.0}, headers=QE).status_code == 409
    assert client.patch(URL, json={**BODY, "target": 99.0}, headers=QE).status_code == 409
    assert client.patch(URL, json={**BODY, "reason": "short"}, headers=QE).status_code == 400
    assert db.snapshot() == before
