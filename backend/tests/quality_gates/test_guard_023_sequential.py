# Say that this file tests guardrail item 23, the sequential subgroups.
"""Guardrails item 23: Sequential subgroups. One test per guardrail: test_g23_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json

# Import pandas to build dates and tables.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the invalid-input error type.
from app.errors import InvalidInput
# Import the FastAPI app that is under test.
from app.main import app
# Import the data preparation module.
from app.spc import prepare as prep
# Import the subgroups module under a short name.
from app.spc import subgroups as sg
# Import the fake database and the helper that builds a readings table.
from tests.fakes import FakeRepo, measurements_frame

# Store the address of the subgroups route for parameter 1.
URL = "/api/v1/parameters/1/subgroups"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route with readings, a subgroup size and optional events.
def _get(monkeypatch, values, n, events=(), params=None):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Give the fake database the events to use.
    fake.events = list(events)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request with the subgroup size and return the response.
        return c.get(URL, params={**Q, "n": n, **(params or {})})


# Start the test for guardrail 23.1, which covers bad subgroup sizes.
def test_g23_1(monkeypatch):
    # Loop over five bad subgroup sizes.
    for n in ("1", "0", "-3", "2.5", "abc"):
        # Call the route with that size.
        r = _get(monkeypatch, list(range(20)), n)
        # Check that it is a 400 invalid-input error, and show the size if not.
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", n
    # Check that a size of one tells the user to use the individuals chart.
    assert "I-MR" in _get(monkeypatch, [1.0] * 5, "1").json()["detail"]
    # Call the route with a size above the constants table and read the data part.
    d = _get(monkeypatch, [float(i) for i in range(60)], 30).json()["data"]               # n above the constants table: flagged, not hidden
    # Check that this is flagged as above the table and gives two subgroups.
    assert d["above_constants_table"] is True and d["k"] == 2
    # Check that a normal size of five is not flagged.
    assert _get(monkeypatch, [float(i) for i in range(20)], 5).json()["data"]["above_constants_table"] is False


# Start the test for guardrail 23.2, which covers too few readings.
def test_g23_2(monkeypatch):
    # Call the route with three readings and a size of five.
    r = _get(monkeypatch, [1.0, 2.0, 3.0], 5)
    # Check that it is a 422 error saying not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Check that three readings were found and five are needed.
    assert r.json()["n_found"] == 3 and r.json()["n_required"] == 5


# Start the test for guardrail 23.3, which covers events that cut subgroups.
def test_g23_3(monkeypatch):
    # Create a changeover event between the seventh and eighth readings.
    ev = [(1, "M1", "CHANGEOVER", "2026-01-01 00:06:30", None, None)]       # readings one minute apart: between reading 7 and 8
    # Call the route with 17 readings and that event, and read the data part.
    d = _get(monkeypatch, [float(i) for i in range(17)], 5, ev).json()["data"]
    # Check that one subgroup was discarded and two readings were cut by the event.
    assert d["n_discarded"] == 1 and d["n_partial_discarded"] == 1 and d["n_readings_discarded"] == 2   # readings 6-7 cut by the event
    # Check that three subgroups remain and the first has the first five readings.
    assert d["k"] == 3 and [s["values"] for s in d["subgroups"]][0] == [0.0, 1.0, 2.0, 3.0, 4.0]
    # Check that the second subgroup starts after the changeover.
    assert d["subgroups"][1]["values"] == [7.0, 8.0, 9.0, 10.0, 11.0]            # no subgroup spans the changeover
    # Call the route without the event.
    d = _get(monkeypatch, [float(i) for i in range(17)], 5).json()["data"]
    # Check that nothing was discarded and there are three subgroups.
    assert d["n_discarded"] == 0 and d["k"] == 3


# Start the test for guardrail 23.4, which covers the order of the readings.
def test_g23_4():
    # Make ten times, one minute apart.
    t = pd.date_range("2026-01-01", periods=10, freq="min")
    # Make ten measurement ids.
    ids = list(range(100, 110))
    # Make ten readings.
    vals = [float(i) for i in range(10)]
    # Build the subgroups from the ordered input.
    ref = sg.sequential_subgroups(ids, t, vals, 5)
    # Make a shuffled order for the same data.
    perm = [3, 1, 0, 2, 4, 9, 7, 8, 5, 6]                                      # shuffled input
    # Build the subgroups from the shuffled input.
    shuffled = sg.sequential_subgroups([ids[i] for i in perm], [t[i] for i in perm], [vals[i] for i in perm], 5)
    # Check that the shuffled input gives the same subgroups.
    assert [s.values for s in shuffled.subgroups] == [s.values for s in ref.subgroups]
    # tied timestamps: ordered by MEASUREMENT_ID
    # Make four equal times to test ties.
    tied = [pd.Timestamp("2026-01-01")] * 4
    # Build subgroups from readings with equal times, which are then ordered by id.
    r = sg.sequential_subgroups([13, 11, 14, 12], tied, [3.0, 1.0, 4.0, 2.0], 2)
    # Check that the subgroups follow the id order.
    assert [s.values for s in r.subgroups] == [[1.0, 2.0], [3.0, 4.0]]


# Start the test for guardrail 23.5, which covers readings without a subgroup id.
def test_g23_5():
    # Build a readings table with four readings.
    f = measurements_frame([1.0, 2.0, 3.0, 4.0])
    # Give only the first two readings a subgroup id.
    f["SUBGROUP_ID"] = [1.0, 1.0, None, None]
    # Expect an invalid-input error in the next block.
    with pytest.raises(InvalidInput) as e:
        # Prepare the readings with an unknown subgroup mode.
        prep.prepare_measurements(f, [192], [], "weekly")
    # Check that the error is a 400.
    assert e.value.status_code == 400
    # Prepare the readings with the column mode.
    prepared = prep.prepare_measurements(f, [192], [], "column")
    # Check that two readings are counted as unassigned.
    assert prepared.counts.n_unassigned == 2                                    # counted for the plain statistics
    # Import the error for a failed precondition.
    from app.errors import PreconditionFailed
    # Import the function that builds subgroup chart points.
    from app.spc.charts import xbar_r_plot_points
    # Expect a precondition error in the next block.
    with pytest.raises(PreconditionFailed) as e:                               # a subgroup chart refuses: 409, no silent fallback
        # Ask for the chart points, which a subgroup chart must refuse.
        xbar_r_plot_points(prepared.frame)
    # Check that it is a 409 error saying the subgroup id is missing for two readings.
    assert e.value.status_code == 409 and e.value.code == "SUBGROUP_ID_MISSING" and e.value.extra["n_missing"] == 2


# Start the test for guardrail 23.6, which covers the window size limit.
def test_g23_6(monkeypatch):
    # Set up the fake database with 50 readings.
    FakeRepo(monkeypatch, values=list(range(50)))
    # Allow only ten rows in the app settings.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 10}))
    # Open a test client.
    with TestClient(app) as c:
        # Call the route with a subgroup size of five.
        r = c.get(URL, params={**Q, "n": 5})
    # Check that it is a 422 error saying the window is too large, before any grouping.
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"           # before any grouping
