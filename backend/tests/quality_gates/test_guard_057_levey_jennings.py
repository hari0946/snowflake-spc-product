# Say that this file tests guardrail item 57, the Levey-Jennings chart.
"""Guardrails item 57: Levey-Jennings chart. One test per guardrail: test_g57_<n>."""
# Import numpy to check numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the zero-variance error type.
from app.errors import ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the Levey-Jennings chart function under the short name lj.
from app.spc.charts_variables import levey_jennings_chart as lj
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values.
from tests.test_charts_api import Q
# Import the chart helper and the series helper from the Levey-Jennings tests.
from tests.test_levey_jennings import chart, series


# Start the test for guardrail 57.1, which covers provisional lines.
def test_g57_1(monkeypatch):
    # Build the chart from 19 readings.
    r = lj([100.0 + (i % 5) * 0.5 for i in range(19)])
    # Check that 19 readings are provisional and 20 are not.
    assert r.provisional is True and lj([100.0 + (i % 5) * 0.5 for i in range(20)]).provisional is False
    # Get the series for 12 readings without assigned rows and read the data part.
    d = series(monkeypatch, [100.0 + (i % 5) * 0.5 for i in range(12)], rows=False).json()["data"]
    # Check that the lines are provisional and given.
    assert d["provisional"] is True and d["lines"] is not None                          # provisional lines, labelled
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart from 25 equal readings.
        lj([100.0] * 25)


# Start the test for guardrail 57.2, which covers a missing lot id.
def test_g57_2(monkeypatch):
    # Set up the fake database with 20 readings, a chart and no limits.
    fake = FakeRepo(monkeypatch, values=[100.0 + (i % 5) for i in range(20)], chart=chart(), limits=[])
    # Keep the real fetch function.
    orig = fake._fetch_measurements

    # Define a replacement fetch function that removes one lot id.
    async def no_lot(*a, **k):
        # Get the real result.
        res = await orig(*a, **k)
        # Copy its table of readings.
        df = res.frame.copy()
        # Remove the lot id of the fourth reading.
        df.loc[df.index[3], "LOT_ID"] = None
        # Return a result of the same type with the changed table.
        return type(res)(df, res.query_id)

    # Replace the fetch function with the replacement.
    monkeypatch.setattr("app.db.repo.fetch_measurements", no_lot)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series.
        r = c.get("/api/v1/charts/10/series", params=Q)
    # Check that it is a 400 error saying a lot id is required.
    assert r.status_code == 400 and r.json()["code"] == "LOT_ID_REQUIRED"


# Start the test for guardrail 57.3, which covers two control levels in one window.
def test_g57_3(monkeypatch):
    # one control level per chart: a window holding two levels (PRODUCT_ID) is a wrong pairing -> 400, not a silent mix
    # Set up the fake database with 20 readings, a chart and no limits.
    fake = FakeRepo(monkeypatch, values=[100.0 + (i % 5) for i in range(20)], chart=chart(), limits=[])
    # Keep the real fetch function.
    orig = fake._fetch_measurements

    # Define a replacement fetch function that mixes two levels.
    async def two_levels(*a, **k):
        # Get the real result.
        res = await orig(*a, **k)
        # Copy its table of readings.
        df = res.frame.copy()
        # Set the product of the first five readings to another level.
        df.loc[df.index[:5], "PRODUCT_ID"] = "LEVEL2"
        # Return a result of the same type with the changed table.
        return type(res)(df, res.query_id)

    # Replace the fetch function with the replacement.
    monkeypatch.setattr("app.db.repo.fetch_measurements", two_levels)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series.
        r = c.get("/api/v1/charts/10/series", params=Q)
    # Check that it is a 400 error saying the streams are mixed.
    assert r.status_code == 400 and r.json()["code"] == "MIXED_STREAMS"


# Start the test for guardrail 57.4, which covers assigned control lots.
def test_g57_4(monkeypatch):
    # Set up the fake database with 12 readings, a chart and no limits.
    f = FakeRepo(monkeypatch, values=[100.0 + (i % 5) for i in range(12)], chart=chart(), limits=[])
    # Store the headers of a quality engineer.
    QE = {"X-User": "alice", "X-Role": "quality_engineer"}
    # Build a request body that assigns a control lot with a mean, a standard deviation and a reason.
    body = {"lot_id": "L1", "level_id": "LEVEL1", "assigned_mean": 100.0, "assigned_sd": 2.0, "reason": "values from the package insert"}
    # Open a test client.
    with TestClient(app) as c:
        # Store the address of the control lots route.
        url = "/api/v1/parameters/1/control-lots"
        # Check that posting without an identity is refused with a 401 error.
        assert c.post(url, json=body).status_code == 401
        # Loop over bad changes to the body, such as a short reason, a bad standard deviation, an empty lot id or reversed dates.
        for bad in ({"reason": "short"}, {"assigned_sd": 0}, {"assigned_sd": -1}, {"lot_id": ""}, {"valid_from": "2026-02-01T00:00:00Z", "valid_to": "2026-01-01T00:00:00Z"}):
            # Check that each bad request is refused with a 400 error.
            assert c.post(url, json={**body, **bad}, headers=QE).status_code == 400, bad
        # Check that the good request is created.
        assert c.post(url, json=body, headers=QE).status_code == 201
        # Check that a corrected lot with a new mean is also created, as a new record.
        assert c.post(url, json={**body, "assigned_mean": 101.0, "reason": "corrected from the new insert"}, headers=QE).status_code == 201     # a correction is a new row
        # Get the series and read the data part.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Check that two lots were stored and both were audited.
    assert len(f.control_lots) == 2 and [a["action"] for a in f.audit_log] == ["CONTROL_LOT_ASSIGNED"] * 2
    # Check that the series is provisional and uses the newest assigned values.
    assert d["provisional"] is True and d["lot"]["control_lot_id"] == "L1" and d["lines"]["mean"] == 101.0 and d["lines"]["s"] == 2.0      # assigned values, newest row, labelled provisional
    # Check that no point has a signal.
    assert all(not p.get("signals") for p in d["points"])


# Start the test for guardrail 57.5, which covers two instruments in one window.
def test_g57_5(monkeypatch):
    # Set up the fake database with 20 readings, a chart and no limits.
    fake = FakeRepo(monkeypatch, values=[100.0 + (i % 5) for i in range(20)], chart=chart(), limits=[])
    # Keep the real fetch function.
    orig = fake._fetch_measurements

    # Define a replacement fetch function that mixes two instruments.
    async def two_instruments(*a, **k):
        # Get the real result.
        res = await orig(*a, **k)
        # Copy its table of readings.
        df = res.frame.copy()
        # Set the machine of the first seven readings to a second analyser.
        df.loc[df.index[:7], "MACHINE_ID"] = "ANALYSER_2"
        # Return a result of the same type with the changed table.
        return type(res)(df, res.query_id)

    # Replace the fetch function with the replacement.
    monkeypatch.setattr("app.db.repo.fetch_measurements", two_instruments)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series.
        a = c.get("/api/v1/charts/10/series", params=Q)
        # Try to freeze the limits as a quality engineer.
        b = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    # Check that both are refused with a 400 error for mixed streams.
    assert a.status_code == 400 and b.status_code == 400 and a.json()["code"] == b.json()["code"] == "MIXED_STREAMS"


# Start the test for guardrail 57.6, which covers bad numbers in the data.
def test_g57_6(monkeypatch):
    # Make readings that include not-a-number and infinite values.
    vals = [100.0 + (i % 5) * 0.5 for i in range(8)] + [float("nan"), float("inf")] + [100.5] * 6
    # Get the series and read the response.
    d = series(monkeypatch, vals, rows=False).json()
    # Check that two bad readings were counted and every point has a real value.
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["value"]) for p in d["data"]["points"])
