# Say that this file tests guardrail item 54, the zone chart.
"""Guardrails item 54: Zone chart. One test per guardrail: test_g54_<n>."""
# Import json to build rule settings as text.
import json

# Import numpy to check numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types the chart can raise.
from app.errors import BadArgument, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the zone settings checker and the zone chart function.
from app.spc.charts_variables import validate_zone_config, zone_chart
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the chart helper and the series helper from the zone chart tests.
from tests.test_zone_chart import chart, series


# Start the test for guardrail 54.1, which covers a sigma of zero.
def test_g54_1(monkeypatch):
    # Loop over three bad sigma values.
    for sigma in (0.0, float("nan"), -1.0):
        # Expect a zero-variance error in the next block.
        with pytest.raises(ZeroVariance):
            # Try to build the chart with that sigma.
            zone_chart([11.0, 12.0], 10.0, sigma)
    # Get the series with a sigma of zero.
    r = series(monkeypatch, [11.0, 12.0], sigma=0.0)
    # Check that it is a 422 error about zero variance.
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


# Start the test for guardrail 54.2, which covers bad zone settings.
def test_g54_2(monkeypatch):
    # Loop over eight bad weight settings.
    for bad_w in ([1, 2, 4, 0], [1, 2, 4, -8], [1, 2, "x", 8], [1, 2, 4], [1, 2, 4, 8, 16], [1, 2.5, 4, 8], [1, 2, None, 8], "1248"):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument) as e:
            # Check the settings with that bad weight list.
            validate_zone_config(bad_w, 8)
        # Check that it is a 400 error.
        assert e.value.status_code == 400
    # Loop over seven bad threshold values.
    for bad_t in (0, -1, "8", None, 2.5, True, float("nan")):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument):
            # Check the settings with that bad threshold.
            validate_zone_config([1, 2, 4, 8], bad_t)
    # Check that good settings are accepted and returned as a tuple.
    assert validate_zone_config([1, 2, 4, 8], 8) == ((1, 2, 4, 8), 8)
    # Build a rule with a weight of zero stored in the chart rules.
    rules = [{"CHART_ID": 10, "RULE_CODE": "ZONE_SCORE", "ENABLED": True, "PARAMS": json.dumps({"weights": [1, 2, 0, 8], "threshold": 8})}]
    # Get the series with those rules.
    r = series(monkeypatch, [11.0, 12.0], rules=rules)
    # Check that it is a 400 invalid-input error.
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"


# Start the test for guardrail 54.3, which covers the score.
def test_g54_3():
    # Build the zone chart for two readings in zone A.
    pts = zone_chart([14.0, 14.0], 10.0, 2.0)                                       # z = 2 -> zone A (weight 4)
    # Check that the first score is 4 and the second adds up to 8.
    assert pts[0].score == 4 and pts[1].score == 8                                  # the first point starts at its own weight
    # Check that an empty list gives an empty chart.
    assert zone_chart([], 10.0, 2.0) == []


# Start the test for guardrail 54.3b, which covers an empty series.
def test_g54_3b(monkeypatch):
    # Get the series for no readings.
    r = series(monkeypatch, [])
    # Check that the response is a success or a 422 error.
    assert r.status_code in (200, 422)
    # Check whether the request succeeded.
    if r.status_code == 200:
        # If so, check that there are no points.
        assert r.json()["data"]["points"] == []


# Start the test for guardrail 54.4, which checks that frozen limits do not move.
def test_g54_4(monkeypatch):
    # Get the series for four readings.
    a = series(monkeypatch, [11.0, 12.8, 13.6, 14.8], sigma=2.0).json()["data"]
    # Get the series for the same readings plus more.
    b = series(monkeypatch, [11.0, 12.8, 13.6, 14.8, 30.0, 31.0, 2.0], sigma=2.0).json()["data"]
    # Check that the centre line and sigma are the same in both and fixed.
    assert a["limits"][0]["cl"] == b["limits"][0]["cl"] == 10.0 and a["limits"][0]["sigma"] == b["limits"][0]["sigma"] == 2.0
    # Check that the zones of the first four points are the same in both.
    assert [p["zone"] for p in a["points"]] == [p["zone"] for p in b["points"][:4]]


# Start the test for guardrail 54.5, which covers repeated signal requests.
def test_g54_5(monkeypatch):
    # Build a frozen limit row that uses the moving range method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=2.0) | {"SIGMA_METHOD": "mr"}
    # Set up the fake database with the readings, a chart and the limit.
    fake = FakeRepo(monkeypatch, values=[11.0, 12.8, 13.6, 14.8], chart=chart(), limits=[row])
    # Define a helper that sorts signals into a comparable key.
    key = lambda rows: sorted((x["point_id"], x["rule_code"], x["side"]) for x in rows)   # noqa: E731
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals the first time.
        a = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
        # Ask for the signals again.
        b = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    # Check that both calls gave the same signals, nothing was stored twice and there were two writes.
    assert a and key(a) == key(b) and len(fake.stored_signals) == len(a) and len(fake.signal_calls) == 2


# Start the test for guardrail 54.6, which covers bad numbers in the data.
def test_g54_6(monkeypatch):
    # Make readings that include not-a-number and infinite values.
    vals = [11.0, float("nan"), 12.8, float("inf"), 13.6, 14.8]
    # Get the series and read the response.
    d = series(monkeypatch, vals).json()
    # Check that two bad readings were counted, four points remain and all have real values.
    assert d["meta"]["n_null"] == 2 and len(d["data"]["points"]) == 4 and all(np.isfinite(p["value"]) for p in d["data"]["points"])
