# Say that this file tests guardrail item 37, the X-bar chart with S.
"""Guardrails item 37: X-bar chart with S. One test per guardrail: test_g37_<n>."""
# Import numpy to work with numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types the chart can raise.
from app.errors import InvalidInput, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the constants module.
from app.spc import constants
# Import the X-bar and S chart function under the short name xs.
from app.spc.charts_variables import x_bar_chart_with_s as xs
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Define a helper that builds an X-bar and S chart row.
def chart(size=5, **kw):
    # Set the chart type, the subgroup size and the baseline start.
    return chart_row(CHART_TYPE="XBAR_S", SUBGROUP_MODE="size", SUBGROUP_SIZE=size, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                     # Set the baseline end and any extra values.
                     BASELINE_TO=pd.Timestamp("2026-01-01 03:00"), **kw)


# Start the test for guardrail 37.1, which covers missing S values and unequal sizes.
def test_g37_1():
    # Expect an invalid-input error in the next block.
    with pytest.raises(InvalidInput):
        # Try to build the chart with missing S values.
        xs([1.0, 2.0], [None, None], [1, 1])
    # Build the chart with subgroup sizes 5, 5 and 6.
    r = xs([10.0, 11.0, 12.0], [1.0, 1.2, 0.9], [5, 5, 6])                         # sizes 5, 5, 6
    # Check that limits are per point, there is no single A3 and the method is the pooled variable one.
    assert r.per_point is True and r.n is None and r.a3 is None and r.sigma_method == "pooled_s_variable"   # never a single A3
    # Build the chart with equal sizes of five.
    eq = xs([10.0, 11.0, 12.0], [1.0, 1.2, 0.9], [5, 5, 5])
    # Check that one A3 value is used and it matches the table.
    assert eq.per_point is False and eq.a3 == constants.A3(5)


# Start the test for guardrail 37.2, which covers a standard deviation of zero.
def test_g37_2(monkeypatch):
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance) as e:
        # Try to build the chart where every S is zero.
        xs([4.0, 5.0], [0.0, 0.0], [5, 5])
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


# Start the test for guardrail 37.3, which covers a chart with no frozen limits.
def test_g37_3(monkeypatch):
    # Set up the fake database with 60 readings and a chart but no limits.
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 for i in range(60)], chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals.
        r = c.get("/api/v1/charts/10/signals", params=Q)
    # Check that it is a 409 error saying the limits are not frozen.
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"


# Start the test for guardrail 37.4, which covers a subgroup with one valid reading.
def test_g37_4(monkeypatch):
    # a subgroup left with one valid reading after the NaN removal: its S is undefined; it is not plotted as 0
    # Make readings where the middle subgroup has only one valid reading.
    vals = [10.0, 11.0, 12.0, 13.0, 14.0] + [11.0, float("nan"), float("nan"), float("nan"), float("nan")] + [12.0, 13.0, 14.0, 15.0, 16.0]
    # Build a frozen limit row that uses the S-bar method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.0) | {"SIGMA_METHOD": "sbar"}
    # Set up the fake database with the readings, the chart and the limit.
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the spread series.
        sp = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()
    # Take the points of the spread series.
    s_points = sp["data"]["points"]
    # Check that no point is plotted as zero for an undefined S.
    assert all(p["value"] != 0.0 for p in s_points)                                   # no zero plotted for the undefined S
    # Check that four bad readings were counted.
    assert sp["meta"]["n_null"] == 4
    # Find the points that have only one reading.
    one = [p for p in s_points if p.get("n") == 1]
    # Check that such points are missing or have no value.
    assert one == [] or all(p["value"] is None for p in one)


# Start the test for guardrail 37.5, which covers large subgroup sizes.
def test_g37_5():
    # Build the chart with subgroups of size 30.
    big = xs([10.0, 11.0], [1.0, 1.2], [30, 30])                                      # S-based limits need no tabulated d2: closed-form c4
    # Check that A3 matches the closed-form formula with c4.
    assert big.a3 == pytest.approx(3 / (constants.c4_exact(30) * np.sqrt(30)), rel=1e-12)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the constants of size 26, which is above the table.
        r = c.get("/api/v1/constants/26")                                              # the tabulated factors stop at 25: 400
    # Check that it is a 400 error that mentions the S-based sigma.
    assert r.status_code == 400 and "S-based sigma" in r.json()["detail"]
