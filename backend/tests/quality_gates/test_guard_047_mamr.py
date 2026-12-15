# Say that this file tests guardrail item 47, the moving average chart called MAMR.
"""Guardrails item 47: Moving average chart (MAMR). One test per guardrail: test_g47_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json

# Import numpy to check numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the app settings module.
from app import appconfig
# Import the FastAPI app that is under test.
from app.main import app
# Import the MAMR chart function under the short name mamr.
from app.spc.charts_variables import moving_average_chart_mamr as mamr
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values.
from tests.test_charts_api import Q
# Import the headers, the chart helper and the series helper from the MAMR tests.
from tests.test_mamr import H, chart, series

# Make twelve times, one minute apart, to use as reading times.
T = pd.date_range("2026-01-01", periods=12, freq="min")


# Start the test for guardrail 47.1, which covers the start of the series.
def test_g47_1(monkeypatch):
    # Build the chart with a window of three readings and four values.
    r = mamr([10.0, 12.0, 11.0, 13.0], T[:4], 3)
    # Check that the window grows from 1 to 3 at the start and no point is dropped.
    assert r.w_eff == [1, 2, 3, 3] and len(r.ma) == 4                                   # w_eff < w at the start, never dropped
    # Get the series from the route and read the data part.
    d = series(monkeypatch, [10.0, 12.0, 11.0, 13.0, 12.5]).json()["data"]
    # Check that the route also grows the window and plots all five points.
    assert [p["w_eff"] for p in d["points"]] == [1, 2, 3, 3, 3] and len(d["points"]) == 5
    # Check that fewer readings than the window still gives plotted points.
    assert len(mamr([10.0, 12.0], T[:2], 5).ma) == 2                                    # fewer than w readings in total: still plotted


# Start the test for guardrail 47.2, which covers the window size.
def test_g47_2(monkeypatch):
    # Loop over four bad window sizes.
    for w in (0, 1, -3, 2.5):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Try to build the chart with that window.
            mamr([1.0, 2.0, 3.0], T[:3], w)
    # Loop over two bad window sizes for the route.
    for w in (1, 0):
        # Set up the fake database with 30 readings and a chart with that window.
        FakeRepo(monkeypatch, values=[10.0 + (i % 4) for i in range(30)], chart=chart(w=w))
        # Open a test client.
        with TestClient(app) as c:
            # Check that freezing the limits is refused with a 400 error.
            assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400
    # Check that the default maximum window is 50.
    assert appconfig.get_mamr_max_span() == 50
    # Set up the fake database with a window of 51.
    FakeRepo(monkeypatch, values=[10.0 + (i % 4) for i in range(120)], chart=chart(w=51, BASELINE_TO=pd.Timestamp("2026-01-01 02:00")))
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that it is a 400 error that mentions the maximum span setting.
    assert r.status_code == 400 and "MAMR_MAX_SPAN" in r.json()["detail"]
    # Set up the fake database again with a window of 51.
    FakeRepo(monkeypatch, values=[10.0 + (i % 4) for i in range(120)], chart=chart(w=51, BASELINE_TO=pd.Timestamp("2026-01-01 02:00")))
    # Raise the maximum span to 60 in the app settings.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAMR_MAX_SPAN": 60}))
    # Open a test client.
    with TestClient(app) as c:
        # Check that freezing now works, because the maximum is a setting.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 201       # the maximum is configuration
    # Set the maximum span to a bad value of 1.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAMR_MAX_SPAN": 1}))
    # Expect a configuration error in the next block.
    with pytest.raises(appconfig.AppConfigError):
        # Ask for the maximum span.
        appconfig.get_mamr_max_span()


# Start the test for guardrail 47.3, which covers a standard deviation of zero.
def test_g47_3(monkeypatch):
    # Set up the fake database with equal readings and a chart.
    FakeRepo(monkeypatch, values=[7.0] * 12, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that it is refused with a 422 error about zero variance.
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


# Start the test for guardrail 47.4, which covers a long gap in the readings.
def test_g47_4():
    # Make times with a gap of 54 minutes in the middle.
    t = list(pd.date_range("2026-01-01", periods=6, freq="min")) + list(pd.date_range("2026-01-01 01:00", periods=4, freq="min"))   # a 54-minute (> 10x) gap
    # Build the chart with a window of three.
    r = mamr([float(i) for i in range(10)], t, 3)
    # Check that the window restarts after the gap.
    assert r.restarted[6] is True and r.w_eff[6] == 1 and r.w_eff[7] == 2 and r.w_eff[5] == 3
    # Check that the average after the gap does not include readings from before it.
    assert r.ma[6] == 6.0                                                               # the window restarted: no average across the gap


# Start the test for guardrail 47.5, which covers excluded readings.
def test_g47_5(monkeypatch):
    # Make six readings to use twice.
    base = [10.0, 12.0, 11.0, 13.0, 12.0, 11.0]
    # Set up the fake database with a bad reading of 99 in the middle and no limits.
    fake = FakeRepo(monkeypatch, values=base + [99.0] + base, chart=chart(), limits=[])
    # Record a reason for excluding the bad reading.
    fake.exclusion_reasons = {1006: "gauge fault, reading discarded"}
    # Mark the bad reading as excluded.
    fake.excluded_ids = [1006]
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series over a wide time range and read the data part.
        d = c.get("/api/v1/charts/10/series", params={**Q, "to": "2027-12-31T00:00:00Z"}).json()["data"]
    # Check that the excluded 99 is not used.
    assert all(p["raw"] != 99.0 for p in d["points"] if not p["is_excluded"]) or all(p["value"] < 50 for p in d["points"])
    # Check that the 99 is not averaged in and not averaged as zero.
    assert max(p["value"] for p in d["points"]) < 20                                    # the 99 is not averaged in, and not averaged as 0 either


# Start the test for guardrail 47.6, which covers bad numbers in the data.
def test_g47_6(monkeypatch):
    # Make readings that include not-a-number and infinite values.
    vals = [10.0, 12.0, float("nan"), 11.0, float("inf"), 13.0, 12.0, 11.0]
    # Get the series and read the response.
    d = series(monkeypatch, vals).json()
    # Check that two bad readings were counted and six points remain with real values.
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["value"]) for p in d["data"]["points"]) and len(d["data"]["points"]) == 6
