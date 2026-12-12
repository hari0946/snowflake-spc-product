"""GET /api/v1/lines/{id}/history-check: the new period compared with the base period, read only. Real repo SQL on in-memory SQLite: this does not verify Snowflake."""
import statistics

import pytest

from app.services.history_health import judge
from tests.test_stability_read_only import FROM, TO, plant      # noqa: F401  (plant is a fixture)


def _base(values):
    mean = statistics.fmean(values)
    return {"n": len(values), "mean": mean, "lo": min(values), "hi": max(values), "ss": sum((v - mean) ** 2 for v in values)}


def test_new_readings_are_judged_against_mean_and_3_s_of_the_base_readings():
    values = [9.0, 11.0] * 20
    s = statistics.stdev(values)
    out = judge(_base(values), [10.0, 10.0 + 3 * s + 0.01])
    assert (out["health"], out["outside"], out["n_baseline"], out["n_new"]) == ("unhealthy", 1, 40, 2)
    assert (out["lcl"], out["cl"], out["ucl"]) == pytest.approx((10 - 3 * s, 10.0, 10 + 3 * s))
    assert judge(_base(values), [10.0, 11.0])["health"] == "healthy"


def test_every_case_is_healthy_or_unhealthy():
    still = _base([0.0] * 100)
    assert judge(still, [0.0, 0.0])["health"] == "healthy"
    assert (judge(still, [0.0, 5.0])["health"], judge(still, [0.0, 5.0])["outside"]) == ("unhealthy", 1)
    assert judge(still, [])["health"] == "unhealthy"                     # no new readings: never passed as good
    assert judge(None, [1.0])["health"] == "unhealthy"


def test_the_route_compares_the_chosen_periods_and_saves_nothing(plant):
    db, client, _ = plant
    before = db.snapshot()
    q = {"base_from": FROM, "base_to": "2026-01-01T00:40:00Z", "new_from": "2026-01-01T00:41:00Z", "new_to": TO}
    r = client.get("/api/v1/lines/M1/history-check", params=q)
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["measurements"] and data["base_to"].startswith("2026-01-01T00:40:00")
    assert {m["health"] for m in data["measurements"]} <= {"healthy", "unhealthy"}
    assert any(m["n_baseline"] and m["n_new"] for m in data["measurements"])
    assert db.snapshot() == before
    default = client.get("/api/v1/lines/M1/history-check").json()["data"]
    assert default["new_to"] == default["latest_reading_at"] and default["base_to"] < default["new_from"]
    assert client.get("/api/v1/lines/M1/history-check", params={**q, "base_to": FROM}).status_code == 400
    empty = client.get("/api/v1/lines/NO_SUCH_MACHINE/history-check").json()["data"]
    assert (empty["health"], empty["measurements"]) == ("not_checked", [])
