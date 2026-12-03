"""Specification limits typed on the Statistics page: used for that one request and never saved. Real repo SQL on in-memory SQLite: not Snowflake."""
from tests.test_stability_read_only import FROM, TO, plant      # noqa: F401  (plant is a fixture)

URL = "/api/v1/parameters/2000/page-statistics"
Q = {"from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1", "subgroup_size": 5}


def _results(client, **extra):
    out = {}
    for group in ("quick", "slow"):
        r = client.get(URL, params={**Q, "group": group, **extra})
        assert r.status_code == 200, r.text
        out.update(r.json()["data"]["results"])
    return out


def _data(result):
    return result["status"], result["body"].get("data", result["body"])


def test_typed_limits_answer_what_stored_limits_answer_and_save_nothing(plant):
    db, client, _ = plant
    stored = _results(client)                                             # the parameter of the fixture has LSL 7, USL 13, target 10
    before = db.snapshot()
    db.statements.clear()
    typed = _results(client, lsl=7.0, usl=13.0, target=10.0)
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    assert [k for k in ("capability", "nonNormal") if _data(typed[k]) != _data(stored[k])] == []
    wider = _results(client, lsl=1.0, usl=19.0)
    assert wider["capability"]["body"]["data"]["cp"] > stored["capability"]["body"]["data"]["cp"]
    assert (wider["capability"]["body"]["data"]["lsl"], wider["capability"]["body"]["data"]["usl"]) == (1.0, 19.0)
    assert _results(client)["capability"]["body"]["data"]["lsl"] == 7.0   # the next request sees the stored limits again
    assert db.snapshot() == before


def test_typed_limits_fill_a_parameter_that_has_none_and_wrong_ones_are_refused(plant):
    db, client, _ = plant
    db.cursor().execute("UPDATE DIM_PARAMETER SET LSL = NULL, USL = NULL, TARGET = NULL")
    before = db.snapshot()
    assert _results(client)["capability"]["body"]["code"] == "SPEC_REQUIRED"
    assert _results(client, lsl=7.0, usl=13.0)["capability"]["status"] == 200
    assert _results(client, lsl=13.0, usl=7.0)["capability"]["body"]["code"] == "INVALID_SPEC_LIMITS"
    assert db.snapshot() == before
