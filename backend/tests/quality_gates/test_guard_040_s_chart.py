# Say that this file tests guardrail item 40, the S chart.
"""Guardrails item 40: S chart. One test per guardrail: test_g40_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the three error types the chart can raise.
from app.errors import InsufficientData, InvalidInput, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the constants module.
from app.spc import constants
# Import the S chart function.
from app.spc.charts_variables import s_chart
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row


# Define a helper that builds an X-bar and S chart row.
def chart(**kw):
    # Build the default chart settings and the baseline window.
    base = dict(CHART_TYPE="XBAR_S", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    # Return the chart row with any changes the test asked for.
    return chart_row(**{**base, **kw})


# Start the test for guardrail 40.1, which covers bad input.
def test_g40_1():
    # Expect an invalid-input error in the next block.
    with pytest.raises(InvalidInput):
        # Try to build the chart with not-a-number values and subgroups of size one.
        s_chart([None, None], [1, 1]) if False else s_chart([float("nan"), float("nan")], [1, 1])
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart where every S is zero.
        s_chart([0.0, 0.0, 0.0], [5, 5, 5])


# Start the test for guardrail 40.2, which covers the lower limit floor.
def test_g40_2():
    # Build the S chart for three subgroups of size five.
    r = s_chart(np.array([0.0, 1.0, 0.9]), np.array([5, 5, 5]), 1.0)
    # Check that every lower limit is clamped to zero.
    assert all(r.lcl_is_clamped) and all(v == 0.0 for v in r.lcl)                       # B3 = 0 for n = 5: a floor, never a low signal
    # Import the series limit type and the function that builds spread series.
    from app.spc.series import SeriesLimit, assemble_spread_series
    # Make three times, one hour apart.
    t = pd.date_range("2026-01-01", periods=3, freq="h")
    # Create a series limit for an S chart.
    lim = SeriesLimit(9, 14.0, 17.0, 11.0, 0.8, "sbar", False, None, None, None, False, False, None)
    # Build the spread series, with a subgroup standard deviation of zero.
    pts, _, _ = assemble_spread_series(np.arange(3), np.arange(1, 4), t, np.array([0.9, 0.0, 1.0]), np.array([5, 5, 5]), [lim], "inclusive", "s")
    # Check that no point gets a lower-side signal.
    assert not any(s["side"] == "LOWER" for p in pts for s in p["signals"])


# Start the test for guardrail 40.3, which covers unequal sizes with a sigma of zero.
def test_g40_3():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):                                                    # unequal n, pooled sigma 0: no limits
        # Try to build the chart with unequal sizes where every S is zero.
        s_chart([0.0, 0.0, 0.0], [5, 4, 6])


# Start the test for guardrail 40.4, which covers a subgroup with one valid reading.
def test_g40_4(monkeypatch):
    # Import the helper that builds a readings table.
    from tests.fakes import measurements_frame
    # Make eleven readings.
    vals = [10.0, 11.0, 12.0, 13.0, 14.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    # Build the readings table.
    f = measurements_frame(vals)
    # Set the subgroup ids so the middle subgroup has one reading.
    f["SUBGROUP_ID"] = [1] * 5 + [2] + [3] * 5                                       # the middle subgroup has a single valid reading
    # Build a frozen limit row that uses the S-bar method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.0) | {"SIGMA_METHOD": "sbar"}
    # Set up the fake database with the readings, a column-based chart and the limit.
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(SUBGROUP_MODE="column", SUBGROUP_SIZE=None), limits=[row])
    # Give the fake database the ready-made readings table.
    fake.frame_override = f
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the spread series.
        d = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"})
    # Check that the answer is a success or a clear 409 error.
    assert d.status_code in (200, 409), d.text
    # Check whether the request succeeded.
    if d.status_code == 200:
        # If so, read the data part.
        d = d.json()["data"]
        # Check that one subgroup was skipped because it has no S.
        assert d["n_skipped"] == 1                                                   # the one-reading subgroup has no S: counted
        # Check that no point is plotted as zero.
        assert all(p["value"] != 0.0 for p in d["points"])                           # and never plotted as 0
    # Build the chart with a missing S value.
    sk = s_chart(np.array([1.0, float("nan"), 1.2]), np.array([5, 1, 5]), 1.0)
    # Check that the centre line is missing for that subgroup.
    assert np.isnan(sk.cl[1])


# Start the test for guardrail 40.5, which checks that frozen limits do not move.
def test_g40_5(monkeypatch):
    # Phase II reads the frozen row: more data later does not move CL / S-bar
    # Build a frozen limit row that uses the S-bar method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.0) | {"SIGMA_METHOD": "sbar"}
    # Make 50 baseline readings.
    base = [10.0 + (i % 5) for i in range(50)]
    # Set up the fake database with the readings, the chart and the limit.
    FakeRepo(monkeypatch, values=base, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the spread series and read the limits.
        a = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()["data"]["limits"]
    # Set up the fake database with extra high readings added later.
    FakeRepo(monkeypatch, values=base + [30.0, 31.0, 32.0, 33.0, 34.0] * 3, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the spread series again and read the limits.
        b = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()["data"]["limits"]
    # Check that the limits did not move and the centre line follows the stored sigma.
    assert a == b and a[0]["cl"] == pytest.approx(constants.c4(5) * 1.0 * np.sqrt(5), rel=1e-9)   # the row stores sigma_xbar: sigma hat = sigma_xbar sqrt(n)
