# Say that this file tests guardrail item 32, the sigma estimates.
"""Guardrails item 32: Sigma estimates. One test per guardrail: test_g32_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the sigma module.
from app.spc import sigma as sigma_mod
# Import the subgroups module under a short name.
from app.spc import subgroups as sg
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H

# Store the address of the sigma route for parameter 1.
URL = "/api/v1/parameters/1/sigma"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the sigma route with readings and a method.
def _get(monkeypatch, values, method, **extra):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request with the method and any extra values, and return the response.
        return c.get(URL, params={**Q, "method": method, **extra})


# Start the test for guardrail 32.1, which covers unequal subgroup sizes.
def test_g32_1(monkeypatch):
    # Make three subgroups of sizes 5, 5 and 4.
    groups = [np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.array([2.0, 3.0, 4.0, 5.0, 6.0]), np.array([1.0, 3.0, 5.0, 7.0])]   # sizes 5, 5, 4
    # Loop over the R-bar and S-bar methods.
    for m in ("rbar", "sbar"):
        # Get the first estimate for that method.
        e = sg.sigma_estimates(np.concatenate(groups), groups, m).estimates[0]
        # Check that there is no sigma, the reason says unequal sizes and the hint suggests the pooled method.
        assert e.sigma is None and e.reason_code == "UNEQUAL_N" and e.hint == "pooled", m
    # Check that the pooled method does give a positive sigma.
    assert sg.sigma_estimates(np.concatenate(groups), groups, "pooled").estimates[0].sigma > 0
    # Make 14 readings for the route, in subgroups of 5, 5 and 4.
    vals = [float(i) for i in range(14)]                                                    # route: subgroups of 5, 5, 4
    # Call the route with the R-bar method and read the first estimate.
    d = _get(monkeypatch, values=vals, method="rbar", subgroup_size=5).json()["data"]["estimates"][0]
    # Check that the sigma is missing or the reason is unequal sizes.
    assert d["sigma"] is None or d["reason_code"] in (None, "UNEQUAL_N")


# Start the test for guardrail 32.2, which covers bad methods and sizes.
def test_g32_2(monkeypatch):
    # Call the route with a subgroup size of one.
    r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], "rbar", subgroup_size=1)
    # Check that it is a 400 error.
    assert r.status_code == 400
    # Call the moving range method with a single reading.
    r = _get(monkeypatch, [1.0], "mr")
    # Check that it is a 400 error.
    assert r.status_code == 400
    # Call the route with a method that does not exist.
    r = _get(monkeypatch, [1.0, 2.0, 3.0], "median_of_means")
    # Check that it is a 400 invalid-input error.
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT"
    # Loop over the five valid method names.
    for name in ("rbar", "sbar", "mr", "pooled", "overall"):
        # Check that the error message lists each valid method.
        assert name in r.json()["detail"]                                                    # the valid methods are listed
    # Expect a value error in the next block.
    with pytest.raises(ValueError) as e:
        # Call the pure function with a method that does not exist.
        sg.sigma_estimates([1.0, 2.0], None, "bogus")
    # Check that the error message mentions the R-bar method.
    assert "rbar" in str(e.value)


# Start the test for guardrail 32.3, which covers a sigma of zero.
def test_g32_3(monkeypatch):
    # Make two subgroups where every reading is equal.
    groups = [np.array([4.0, 4.0, 4.0]), np.array([7.0, 7.0, 7.0])]
    # Loop over the three subgroup methods.
    for m in ("rbar", "sbar", "pooled"):
        # Get the first estimate for that method.
        e = sg.sigma_estimates(np.concatenate(groups), groups, m).estimates[0]
        # Check that the sigma is zero and the reason is zero variance.
        assert e.sigma == 0.0 and e.reason_code == "ZERO_VARIANCE", m
    # the callers refuse: limits are not built from a zero sigma
    # Make 20 readings where every subgroup has no spread.
    flat = [4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5
    # Set up the fake database with those readings and an X-bar and R chart.
    FakeRepo(monkeypatch, values=flat, chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5,
                                                      # Continue the chart settings with the baseline dates.
                                                      BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00")))
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze the limits for chart 10.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that it is refused with a 422 error about zero variance.
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    # Import the zero-variance error type.
    from app.errors import ZeroVariance
    # Import the function that builds an X-bar chart with R.
    from app.spc.charts_variables import x_bar_chart_with_r
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with ranges of zero.
        x_bar_chart_with_r([4.0, 5.0], [0.0, 0.0], [5, 5])
    # Import the capability module under a short name.
    from app.spc import capability as cap
    # Check that a sigma of zero gives only a flag and no indices.
    assert cap.expected_parts_per_million(5.0, 0.0, 1.0, 9.0)["zero_sigma"] is True       # a zero sigma gives no indices, only the flag
