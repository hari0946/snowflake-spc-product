# Say that this file tests guardrail item 36, the X-bar chart with R.
"""Guardrails item 36: X-bar chart with R. One test per guardrail: test_g36_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the three error types the chart can raise.
from app.errors import InvalidInput, PreconditionFailed, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the X-bar and R chart function under the short name xr.
from app.spc.charts_variables import x_bar_chart_with_r as xr
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the headers, the chart helper and the frozen series helper.
from tests.test_xbar_r import H, chart, frozen_series


# Start the test for guardrail 36.1, which covers subgroup sizes.
def test_g36_1(monkeypatch):
    # Loop over two bad sizes, 1 and 0.
    for bad_n in (1, 0):
        # Expect an error in the next block.
        with pytest.raises((InvalidInput, ValueError, PreconditionFailed)):
            # Try to build the chart with that bad size.
            xr([1.0, 2.0], [1.0, 1.0], [bad_n, bad_n])
    # Expect a precondition error for mixed sizes.
    with pytest.raises(PreconditionFailed) as e:
        # Try to build the chart with sizes 5 and 4.
        xr([1.0, 2.0], [1.0, 1.0], [5, 4])
    # Check that it is a 409 error that suggests the variable-size chart.
    assert e.value.status_code == 409 and e.value.code == "UNEQUAL_SUBGROUP_SIZE" and "XBAR_S_VARIABLE" in e.value.detail
    # Build a chart with subgroups of size 11.
    big = xr([10.0, 11.0], [5.0, 6.0], [11, 11])
    # Check that it advises using X-bar and S, but not for size 10.
    assert big.use_xbar_s_advised is True and xr([10.0, 11.0], [5.0, 6.0], [10, 10]).use_xbar_s_advised is False
    # Make 55 readings in subgroups of 11.
    vals = [float(i % 11) + (i // 11) * 0.1 for i in range(11 * 5)]
    # Set up the fake database with those readings and an X-bar and R chart.
    FakeRepo(monkeypatch, values=vals, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=11,
                                                      # Continue the chart settings with the baseline dates.
                                                      BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 01:00")),
             # Add one frozen limit.
             limits=[frozen_row("2026-01-01 00:00", None, 1, cl=5.0, sigma=0.9)])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the data part.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Check that the warning to use X-bar and S is included.
    assert "USE_XBAR_S" in d["warnings"]


# Start the test for guardrail 36.2, which covers a range of zero.
def test_g36_2(monkeypatch):
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance) as e:
        # Try to build the chart with all ranges zero.
        xr([4.0, 5.0, 4.5], [0.0, 0.0, 0.0], [5, 5, 5])
    # Check that the message mentions the gauge resolution.
    assert "gauge resolution" in e.value.detail
    # Set up the fake database with readings that have no spread inside the subgroups.
    FakeRepo(monkeypatch, values=[4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that it is refused with a 422 error about zero variance.
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


# Start the test for guardrail 36.3, which covers trial limits.
def test_g36_3():
    # Build a chart from 19 subgroups.
    r19 = xr([10.0 + 0.1 * i for i in range(19)], [1.0] * 19, [5] * 19)
    # Build a chart from 20 subgroups.
    r20 = xr([10.0 + 0.1 * i for i in range(20)], [1.0] * 20, [5] * 20)
    # Check that 19 subgroups are a trial, 20 are not, and the counts are right.
    assert r19.is_trial is True and r20.is_trial is False and (r19.k, r20.k) == (19, 20)


# Start the test for guardrail 36.4, which covers a chart with no frozen limits.
def test_g36_4(monkeypatch):
    # Make 100 well-behaved readings.
    vals = [10.0 + (i % 5) * 0.4 + (i // 5) * 0.05 for i in range(100)]
    # Set up the fake database with those readings and a chart but no limits.
    FakeRepo(monkeypatch, values=vals, chart=chart())                                              # no CTRL_LIMITS rows at all
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals.
        r = c.get("/api/v1/charts/10/signals", params=Q)
    # Check that it is a 409 error saying the limits are not frozen, instead of working out new limits.
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"                       # not recomputed from the data


# Start the test for guardrail 36.5, which covers a subgroup of missing readings.
def test_g36_5(monkeypatch):
    # Make 15 readings where the middle subgroup is all not-a-number.
    vals = [10.0, 11.0, 12.0, 13.0, 14.0] + [float("nan")] * 5 + [11.0, 12.0, 13.0, 14.0, 15.0]    # the middle subgroup is all NaN
    # Build a frozen series from those readings.
    d = frozen_series(monkeypatch, vals)
    # Check that only the two good subgroups appear, with no zero point.
    assert [p["n"] for p in d["points"]] == [5, 5]                                                 # skipped, never a zero point
    # Check that no point has a value of zero.
    assert all(p["value"] != 0.0 for p in d["points"])
    # Set up the fake database with the readings and the chart.
    FakeRepo(monkeypatch, values=vals, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the meta part.
        m = c.get("/api/v1/charts/10/series", params=Q).json()["meta"]
    # Check that five bad readings were counted.
    assert m["n_null"] == 5
