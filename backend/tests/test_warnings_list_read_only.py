"""The Warnings page lists the stored signals of a machine with GET /api/v1/signals. Viewing must save nothing. Real repo SQL on in-memory SQLite: this does
not verify Snowflake."""
import pytest

from tests.test_stability_read_only import plant      # noqa: F401  (fixture: frozen limits, stored signals with acknowledgements and notes)


@pytest.mark.parametrize("status", ["open", "acknowledged", "in_action", "closed", "closed_no_cause", "any"])
def test_listing_the_stored_warnings_of_a_machine_saves_nothing(plant, status):
    db, client, _ = plant
    before = db.snapshot()
    r = client.get("/api/v1/signals", params={"line_id": "M1", "status": status})
    assert r.status_code == 200, r.text
    assert db.snapshot() == before
    assert db.statements and all(s.upper().startswith("SELECT ") for s in db.statements)
    if status in ("open", "any"):
        assert r.json()["data"] and {"signal_id", "chart_id", "point_id", "rule_name", "status", "detected_at"} <= set(r.json()["data"][0])


def test_a_machine_without_charts_has_an_empty_list(plant):
    db, client, _ = plant
    r = client.get("/api/v1/signals", params={"line_id": "NO-SUCH-MACHINE", "status": "any"})
    assert r.status_code == 200 and r.json()["data"] == []
