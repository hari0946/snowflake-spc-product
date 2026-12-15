# Say that this file tests guardrail item 16, the moving range, one test per guardrail.
"""Guardrails item 16: Moving range. One test per guardrail: test_g16_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the moving range route for parameter 1.
URL = "/api/v1/parameters/1/moving-range"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route with readings, events and optional query values to drop.
def _get(monkeypatch, values, params=None, events=(), drop=()):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Give the fake database the events to use.
    fake.events = list(events)
    # Open a test client.
    with TestClient(app) as c:
        # Build the query from the usual values and any extras.
        q = {**Q, **(params or {})}
        # Loop over the query names that should be removed.
        for k in drop:
            # Remove that name from the query.
            q.pop(k)
        # Send the request and return the response and the fake database.
        return c.get(URL, params=q), fake


# Start the test for guardrail 16.1, which covers one reading and the machine filter.
def test_g16_1(monkeypatch):
    # Call the route with a single reading.
    r, _ = _get(monkeypatch, [4.0])
    # Check that it is a 422 error saying not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # one stream per request: the machine / product filter is mandatory and is what keeps two streams apart
    # Call the route without a machine id.
    r, _ = _get(monkeypatch, [1.0, 2.0, 3.0], drop=("machine_id",))
    # Check that it is a 400 error because the machine is required.
    assert r.status_code == 400
    # Call the route for another machine.
    r, fake = _get(monkeypatch, [1.0, 2.0, 4.0], {"machine_id": "M2"})
    # Check that it succeeded and the fake database was asked for machine M2.
    assert r.status_code == 200 and fake.last_measurement_args[1] == "M2"


# Start the test for guardrail 16.2, which covers resolution that is too coarse.
def test_g16_2(monkeypatch):
    # Create ten readings where many neighbours are equal.
    vals = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0]                      # 9 moving ranges, 5 of them zero
    # Work out the moving ranges, which are the differences between neighbours.
    mr = np.abs(np.diff(vals))
    # Check that there are nine ranges and five of them are zero.
    assert len(mr) == 9 and int((mr == 0).sum()) == 5
    # Call the route with those readings.
    r, _ = _get(monkeypatch, [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0])      # 5 of 9 are zero
    # Check that the hint says the resolution is too coarse.
    assert r.json()["data"]["hint"] == "resolution too coarse"
    # Call the route with readings where only three ranges are zero.
    r, _ = _get(monkeypatch, [1.0, 1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])      # 3 of 9
    # Check that no hint is given.
    assert r.json()["data"]["hint"] is None


# Start the test for guardrail 16.3, which covers gaps made by events.
def test_g16_3(monkeypatch):
    # Create a changeover event that happens between the fifth and sixth readings.
    ev = [(1, "M1", "CHANGEOVER", "2026-01-01 00:04:30", None, None)]           # readings are one minute apart from 00:00
    # Call the route with readings that jump from about 10 to about 90, with that event.
    r, _ = _get(monkeypatch, [10.0, 11.0, 10.0, 11.0, 10.0, 90.0, 91.0, 90.0], events=ev)
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that one gap was found and six moving ranges were used.
    assert r.status_code == 200 and d["n_gaps"] == 1 and d["n_mr"] == 6
    # Check that the range across the changeover is left out.
    assert d["points"][5]["mr"] is None                                              # the pair 5 -> 6 straddles the changeover
    # Check that the average range ignores the jump and is below 2.
    assert d["mr_bar"] == (4 * 1.0 + 1.0 + 1.0) / 6 and d["mr_bar"] < 2             # 80 never enters the average
    # Call the route with the same readings and no event.
    r, _ = _get(monkeypatch, [10.0, 11.0, 10.0, 11.0, 10.0, 90.0, 91.0, 90.0])
    # Check that there are no gaps and the average range is large.
    assert r.json()["data"]["n_gaps"] == 0 and r.json()["data"]["mr_bar"] > 10
    # Create a tool change event at the same time.
    ev = [(2, "M1", "Tool change", "2026-01-01 00:04:30", None, None)]
    # Call the route with that event.
    r, _ = _get(monkeypatch, [10.0, 11.0, 10.0, 11.0, 10.0, 90.0, 91.0, 90.0], events=ev)
    # Check that it also counts as one gap.
    assert r.json()["data"]["n_gaps"] == 1


# Start the test for guardrail 16.4, which covers bad numbers in the data.
def test_g16_4(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r, _ = _get(monkeypatch, [1.0, 3.0, float("nan"), 6.0, float("inf"), 10.0])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that four readings were used and two bad ones were counted.
    assert r.status_code == 200 and d["n"] == 4 and m["n_null"] == 2
    # Check that the ranges are as expected and the average range is a real number.
    assert [p["mr"] for p in d["points"]] == [None, 2.0, 3.0, 4.0] and np.isfinite(d["mr_bar"])
