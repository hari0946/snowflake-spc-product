"""Gauge stability of a parameter's readings, treated as repeated readings of one master. Real repo SQL on in-memory SQLite: this does not verify Snowflake."""
from tests.test_stability_read_only import FROM, TO, plant      # noqa: F401  (plant is a fixture)

URL = "/api/v1/parameters/2000/gauge-stability"
Q = {"from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1"}


def test_the_stability_of_the_readings_is_worked_out_without_saving(plant):
    db, client, _ = plant
    before = db.snapshot()
    r = client.get(URL, params=Q)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    assert len(d["points"]) == len(d["times"]) == 60 and d["status"] in ("stable", "drifting", "signal")
    assert {"cl", "ucl", "lcl", "sigma", "mr_bar", "mr_ucl", "is_trial"} <= set(d["limits"])
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)


def test_the_target_is_the_reference_value_of_the_master_and_without_one_there_is_no_bias(plant):
    db, client, _ = plant
    d = client.get(URL, params=Q).json()["data"]                                          # parameter 2000 has the target 10
    assert d["reference"] == 10.0 and abs(d["bias_estimate"] - (d["limits"]["cl"] - 10.0)) < 1e-9
    db.conn.execute("UPDATE DIM_PARAMETER SET TARGET = NULL WHERE PARAM_ID = 2000")
    d = client.get(URL, params=Q).json()["data"]
    assert d["reference"] is None and d["bias_estimate"] is None


def test_too_few_readings_are_refused_and_a_bad_window_is_a_400(plant):
    _, client, _ = plant
    assert client.get(URL, params={**Q, "to": "2026-01-01T00:02:00Z"}).status_code in (409, 422)
    assert client.get(URL, params={**Q, "from": TO, "to": FROM}).status_code == 400
