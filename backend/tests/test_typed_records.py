"""Typed inspection counts, machine stops, step yields, limits of several parameters and the measuring step: each is used for one request and never saved.
A preview must answer what the same stored records answer. Real repo SQL on in-memory SQLite: this does not verify Snowflake."""
import pandas as pd

from tests.test_stability_read_only import FROM, TO, T0, plant      # noqa: F401  (plant is a fixture; it keeps the real audit insert)

WIN = {"from": FROM, "to": TO}
ROWS = [{"sample_size": 100, "defectives": 4 + i % 3, "defects": 5 + i % 4, "opportunities": 4, "units": 100} for i in range(20)]


def _unchanged(db, before):
    return db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)


def test_typed_inspections_answer_what_stored_ones_answer(plant):
    db, client, _ = plant
    for i, r in enumerate(ROWS):
        db.insert("V_INSPECTION", INSPECTION_ID=i + 1, PARAM_ID=1001, INSPECTED_AT=T0 + pd.Timedelta(minutes=i), SAMPLE_SIZE=r["sample_size"], DEFECTIVES=r["defectives"],
                  DEFECTS=r["defects"], OPPORTUNITIES=r["opportunities"], UNITS=r["units"])
    stored = client.get("/api/v1/quality/dpmo", params={"param_id": 1001, **WIN})
    stored_cap = client.get("/api/v1/parameters/1001/capability/attribute", params={**WIN, "model": "binomial"})
    assert (stored.status_code, stored_cap.status_code) == (200, 200), (stored.text, stored_cap.text)
    before = db.snapshot()
    db.statements.clear()
    typed = client.post("/api/v1/quality/preview/dpmo", params={"param_id": 2000, **WIN}, json={"rows": ROWS})
    typed_cap = client.post("/api/v1/quality/preview/attribute-capability", params={"param_id": 2000, "model": "binomial", **WIN}, json={"rows": ROWS})
    assert typed.json()["data"] == stored.json()["data"] and typed_cap.json()["data"] == stored_cap.json()["data"], (typed.text, typed_cap.text)
    assert _unchanged(db, before)
    assert client.get("/api/v1/quality/dpmo", params={"param_id": 2000, **WIN}).status_code == 422   # the typed rows do not stay


def test_typed_machine_stops_give_a_result_and_do_not_stay(plant):
    db, client, _ = plant
    before = db.snapshot()
    db.statements.clear()
    events = [{"event_type": "BREAKDOWN", "started_at": "2026-01-01T00:20:00", "ended_at": "2026-01-01T00:30:00"},
              {"event_type": "BREAKDOWN", "started_at": "2026-01-01T01:20:00", "ended_at": "2026-01-01T01:25:00"}]
    r = client.post("/api/v1/assets/M1/reliability-preview", params=WIN, json={"events": events})
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert d["failures"] == 2 and d["mtbf_h"] > 0 and 0 < d["availability"] < 1
    assert _unchanged(db, before)
    assert client.get("/api/v1/assets/M1/reliability", params=WIN).json()["data"]["failures"] == 0


def test_rolled_throughput_yield_is_the_product_of_the_step_yields(plant):
    _, client, _ = plant
    r = client.post("/api/v1/calculators/rolled-throughput-yield", json={"steps": [{"units_in": 100, "first_pass_good": 90}, {"units_in": 90, "first_pass_good": 81}]})
    assert r.status_code == 200 and abs(r.json()["data"]["rty"] - 0.81) < 1e-12, r.text
    assert client.post("/api/v1/calculators/rolled-throughput-yield", json={"steps": [{"units_in": 5, "first_pass_good": 9}]}).status_code == 400


def test_limits_of_several_parameters_and_the_measuring_step_are_used_once_and_not_saved(plant):
    db, client, _ = plant
    db.cursor().execute("UPDATE DIM_PARAMETER SET LSL = NULL, USL = NULL, RESOLUTION = NULL")
    before = db.snapshot()
    db.statements.clear()
    query = {**WIN, "machine_id": "M1", "product_id": "P1", "subgroup_size": 5, "group": "quick"}
    plain = client.get("/api/v1/parameters/2000/page-statistics", params=query).json()["data"]["results"]["mode"]["body"]["data"]
    stepped = client.get("/api/v1/parameters/2000/page-statistics", params={**query, "resolution": 0.1}).json()["data"]["results"]["mode"]["body"]["data"]
    assert plain["hint"] and not stepped["hint"], (plain, stepped)
    body = {"param_ids": [1001, 2000], "window": {"from": FROM, "to": TO}}
    bare = client.post("/api/v1/analysis/multivariate-capability", json=body)
    typed = client.post("/api/v1/analysis/multivariate-capability", json={**body, "limits": [{"param_id": p, "lsl": 5, "usl": 15} for p in (1001, 2000)]})
    assert bare.status_code >= 400 and "specification limit" in bare.json()["detail"], bare.text
    assert typed.status_code == 200 or "specification limit" not in typed.json()["detail"], typed.text
    assert _unchanged(db, before)
    assert client.post("/api/v1/analysis/multivariate-capability", json=body).json() == bare.json()
