# Say that this file tests guardrail item 49, the trend chart.
"""Guardrails item 49: Trend (regression) chart. One test per guardrail: test_g49_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json

# Import numpy to work with numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the app settings module.
from app import appconfig
# Import the four error types the chart can raise.
from app.errors import BadArgument, InsufficientData, SlopeUndefined, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the trend chart function and the index checker.
from app.spc.charts_variables import trend_regression_chart as trend, validate_t_index
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the shared test sample C.
from tests.fixtures import SAMPLE_C
# Import the query values.
from tests.test_charts_api import Q
# Import the chart helper and the series helper from the trend tests.
from tests.test_trend_chart import chart, series
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Start the test for guardrail 49.1, which covers too little data.
def test_g49_1(monkeypatch):
    # Loop over zero, one and two readings.
    for k in (0, 1, 2):
        # Expect an insufficient-data error in the next block.
        with pytest.raises(InsufficientData) as e:
            # Try to build the chart with that few readings.
            trend(list(range(1, k + 1)), [5.0 + i for i in range(k)])
        # Check that three readings are needed and the error is a 422.
        assert e.value.extra["n_required"] == 3 and e.value.status_code == 422
    # Expect a slope-undefined error in the next block.
    with pytest.raises(SlopeUndefined) as e:
        # Try to build the chart where the index never changes.
        trend([4, 4, 4, 4], [5.0, 5.1, 5.2, 5.3])
    # Check that it is a 422 error.
    assert e.value.status_code == 422


# Start the test for guardrail 49.2, which covers a perfect line and no slope.
def test_g49_2():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart from a perfect line.
        trend([1, 2, 3, 4, 5], [5.0, 5.1, 5.2, 5.3, 5.4])                             # a perfect line: s_e = 0
    # Build the chart from readings with no real slope.
    r = trend(list(range(1, 11)), [10.0, 10.3, 9.8, 10.2, 9.9, 10.1, 10.4, 9.7, 10.0, 10.2])    # no slope to speak of
    # Check that the slope is not significant.
    assert r.slope_significant is False
    # the series says so: advise an ordinary I chart
    # (route level warning is SLOPE_NOT_SIGNIFICANT)


# Start the test for guardrail 49.3, which covers curved wear.
def test_g49_3(monkeypatch):
    # Make 20 index values.
    t = list(range(1, 21))
    # Make readings that curve instead of following a straight line.
    curved = [5.0 + 0.002 * (i - 10) ** 2 + (0.01 if i % 2 else -0.01) for i in t]       # wear that is not linear
    # Check that the chart sees a pattern in the residuals.
    assert trend(t, curved).residual_pattern is True
    # Import pandas to build timestamps.
    import pandas as pd
    # Import the frozen limit row helper.
    from tests.test_charts_api import frozen_row
    # Build a frozen limit row that uses the trend method.
    row = frozen_row("2026-01-01 00:10", None, 1, cl=5.0, sigma=0.05) | {"SIGMA_METHOD": "trend_se"}
    # Set up the fake database with the curved readings, a chart and the limit.
    FakeRepo(monkeypatch, values=curved + [6.0], chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:20")), limits=[row])      # a 20-reading baseline
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the data part.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Check that the residual pattern warning is present.
    assert "RESIDUAL_PATTERN" in d["warnings"]
    # Create a random number generator with a fixed seed.
    rng = np.random.default_rng(6)
    # Make 30 readings that follow a straight line with a little noise.
    straight = [5.0 + 0.1 * i + rng.normal(0, 0.05) for i in range(30)]
    # Check that a straight line leaves no pattern.
    assert trend(list(range(1, 31)), straight).residual_pattern in (False, None)          # a straight wear line leaves no pattern


# Start the test for guardrail 49.4, which covers the index values.
def test_g49_4(monkeypatch):
    # Loop over four bad index lists.
    for bad in ([1, 3, 2, 4], [1, 2, 2, 3, 4], [1, 2, 4, 5], [3, 2, 1, 4]):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument) as e:
            # Check the index list.
            validate_t_index(bad)
        # Check that it is a 400 error that mentions the index.
        assert e.value.status_code == 400 and "t_index" in e.value.detail
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument):
            # Try to build the chart with that bad index.
            trend(bad, [5.0 + 0.1 * i + (0.02 if i % 2 else -0.02) for i in range(len(bad))])
    # Check that an index that resets to 1 is fine.
    validate_t_index([1, 2, 3, 1, 2, 3, 4])                                              # a reset (back to 1) is fine
    # resets come from FACT_EVENT only: the reading count restarts exactly where a tool_change event sits
    # Make 12 readings in two runs of six.
    vals = [5.0 + 0.1 * (i % 6) + (0.01 if i % 2 else -0.01) for i in range(12)]
    # Set up the fake database with the readings and a chart.
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[])
    # Add a tool change event in the middle.
    fake.events = [(1, "M1", "TOOL_CHANGE", "2026-01-01 00:05:30", None, None)]
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the data part.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Check that the index restarts at 1 where the tool change happened.
    assert [p["t_index"] for p in d["points"]] == [1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6]


# Start the test for guardrail 49.5, which covers extrapolation.
def test_g49_5(monkeypatch):
    # Check that the default extrapolation multiple is 2.0.
    assert appconfig.get_trend_extrapolation_multiple() == 2.0
    # Get the series for readings that go past the specification.
    d = series(monkeypatch, list(SAMPLE_C) + [6.5, 6.8], ).json()["data"]
    # Check that the projected crossing is far out and carries a warning.
    assert d["projected_spec_crossing"]["t_index"] == 29 and d["projected_spec_crossing"]["extrapolation_warning"] is True      # 29 > 2 x 10
    # Set the app settings with an extrapolation multiple of 4.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "TREND_EXTRAPOLATION_MULTIPLE": 4}))
    # Loop over four bad multiples.
    for bad in (1, 0.5, "x", True):
        # Set the app settings with that bad multiple.
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "TREND_EXTRAPOLATION_MULTIPLE": bad}))
        # Expect a configuration error in the next block.
        with pytest.raises(appconfig.AppConfigError):
            # Ask for the multiple.
            appconfig.get_trend_extrapolation_multiple()
    # Set the app settings with a multiple of 4 again.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "TREND_EXTRAPOLATION_MULTIPLE": 4}))
    # Check that the multiple is now 4.0.
    assert appconfig.get_trend_extrapolation_multiple() == 4.0


# Start the test for guardrail 49.6, which covers freezing and a fixed model.
def test_g49_6(monkeypatch):
    # Set up the fake database with sample C and a chart.
    fake = FakeRepo(monkeypatch, values=list(SAMPLE_C), chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that a limit was created and exactly one was saved.
    assert r.status_code == 201 and len(fake.inserted_limits) == 1
    # Take the saved limit.
    stored = fake.inserted_limits[0]
    # Check that it uses the trend method and has a constants version.
    assert stored["sigma_method"] == "trend_se" and stored["constants_version"]
    # Get the series with one more reading and read the data part.
    d = series(monkeypatch, list(SAMPLE_C) + [6.5]).json()["data"]
    # Check that the slope is the fitted slope.
    assert d["model"]["slope"] == pytest.approx(0.1442, abs=1e-4)                       # Phase II applies the frozen fit
    # Check that the sigma matches the fitted value.
    assert d["limits"][0]["sigma"] == pytest.approx(0.030649534, rel=1e-6)
