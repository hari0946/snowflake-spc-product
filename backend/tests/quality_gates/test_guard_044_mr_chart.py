# Say that this file tests guardrail item 44, the moving range chart.
"""Guardrails item 44: Moving range (MR) chart. One test per guardrail: test_g44_<n>."""
# Import numpy to check numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types the chart can raise.
from app.errors import InsufficientData, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the constants module.
from app.spc import constants
# Import the moving range chart function.
from app.spc.charts_variables import moving_range_mr_chart
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row

# Store the usual query values plus the spread panel.
SP = {**Q, "panel": "spread"}


# Define a helper that builds a chart whose baseline holds many readings.
def wide(**kw):
    # Return the chart row with a baseline up to 2 am and any extras.
    return chart_row(BASELINE_TO=pd.Timestamp("2026-01-01 02:00"), **kw)


# Define a helper that gets the spread series for given readings.
def get_spread(monkeypatch, values, events=(), limits=(), params=None, chart=None):
    # Set up the fake database with the readings, the chart and the limits.
    fake = FakeRepo(monkeypatch, values=values, chart=chart or wide(), limits=list(limits))
    # Give the fake database the events to use.
    fake.events = list(events)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the spread series and return the response.
        return c.get("/api/v1/charts/10/series", params={**SP, **(params or {})})


# Start the test for guardrail 44.1, which covers too few readings.
def test_g44_1(monkeypatch):
    # Expect an insufficient-data or value error in the next block.
    with pytest.raises((InsufficientData, ValueError)):
        # Try to build the chart with one reading.
        moving_range_mr_chart([5.0])
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with equal readings.
        moving_range_mr_chart([5.0, 5.0, 5.0])
    # Get the spread series for one reading.
    r = get_spread(monkeypatch, [5.0])
    # Check that it succeeded but has no points, because one reading has no moving range.
    assert r.status_code == 200 and r.json()["data"]["points"] == []                 # one reading: no moving range to plot


# Start the test for guardrail 44.2, which covers rules that do not apply.
def test_g44_2(monkeypatch):
    # Build a frozen limit row that uses the moving range method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.5) | {"SIGMA_METHOD": "mr"}
    # Loop over five rule names that do not apply to the moving range chart.
    for rule in ("WE_1_2S", "WG_2_2S", "run_8", "zone_c", "NELSON_2"):
        # Get the spread series with that rule.
        r = get_spread(monkeypatch, [10.0 + (i % 4) * 0.3 for i in range(20)], limits=[row], params={"rule_code": rule})
        # Check that it is refused with a rule-not-applicable error.
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", rule
    # Check that the beyond-limit rule is accepted.
    assert get_spread(monkeypatch, [10.0 + (i % 4) * 0.3 for i in range(20)], limits=[row], params={"rule_code": "beyond_limit"}).status_code == 200


# Start the test for guardrail 44.3, which covers gaps made by events.
def test_g44_3(monkeypatch):
    # Create a changeover event between the fifth and sixth readings.
    ev = [(1, "M1", "CHANGEOVER", "2026-01-01 00:04:30", None, None)]
    # Make readings with a big jump at the changeover.
    vals = [10.0, 10.2, 9.9, 10.1, 10.0, 25.0, 25.2, 24.9, 25.1]                       # the jump 10.0 -> 25.0 straddles the changeover
    # Get the spread series with the event and read the data part.
    d = get_spread(monkeypatch, vals, events=ev).json()["data"]
    # Check that the jump was not formed into a moving range.
    assert len(d["points"]) == 7 and max(p["value"] for p in d["points"]) < 1.0       # the 15.0 range is never formed
    # Get the spread series without the event.
    d = get_spread(monkeypatch, vals).json()["data"]
    # Check that the jump now appears as a moving range of 15.
    assert len(d["points"]) == 8 and max(p["value"] for p in d["points"]) == pytest.approx(15.0)


# Start the test for guardrail 44.4, which covers bad numbers in the data.
def test_g44_4(monkeypatch):
    # Get the spread series for readings that include not-a-number and infinite values.
    r = get_spread(monkeypatch, [10.0, 11.0, float("nan"), 12.5, float("inf"), 11.5])
    # Read the response.
    d = r.json()
    # Check that it succeeded and two bad readings were counted.
    assert r.status_code == 200 and d["meta"]["n_null"] == 2
    # Check that the moving ranges are as expected and all are real numbers.
    assert [round(p["value"], 6) for p in d["data"]["points"]] == [1.0, 1.5, 1.0] and all(np.isfinite(p["value"]) for p in d["data"]["points"])


# Start the test for guardrail 44.5, which checks that frozen limits do not move.
def test_g44_5(monkeypatch):
    # Build a frozen limit row that uses the moving range method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.5) | {"SIGMA_METHOD": "mr"}
    # Make 20 baseline readings.
    vals = [10.0 + (i % 4) * 0.3 for i in range(20)]
    # Get the limits for those readings.
    a = get_spread(monkeypatch, vals, limits=[row]).json()["data"]["limits"]
    # Get the limits after two high readings are added.
    b = get_spread(monkeypatch, vals + [30.0, 31.0], limits=[row]).json()["data"]["limits"]
    # Check that both limits are the same, so more data moves nothing.
    assert a == b                                                                     # Phase II reads the frozen row: more data moves nothing
    # Check that the centre line is sigma times d2.
    assert a[0]["cl"] == pytest.approx(0.5 * constants.d2(2), rel=1e-12)


# Start the test for guardrail 44.6, which covers the full-precision constant.
def test_g44_6():
    # the sheet prints 3.267; the product returns the full-precision constant D4(2) = 3.26653...
    # Build the moving range chart with a sigma of 1.0.
    r = moving_range_mr_chart([10.0, 11.0, 10.5, 11.5], 1.0)
    # Check that the upper limit is D4 for size 2 at full precision, not exactly 3.267.
    assert r.ucl == pytest.approx(constants.D4(2), rel=1e-12) and abs(r.ucl - 3.267) < 1e-3 and r.ucl != 3.267
    # Check that D4 for size 2 follows its formula.
    assert constants.D4(2) == pytest.approx(1 + 3 * constants.d3(2) / constants.d2(2), rel=1e-12)
