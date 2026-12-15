# Say that this file tests guardrail item 39, the R chart.
"""Guardrails item 39: R chart. One test per guardrail: test_g39_<n>."""
# Import numpy to work with arrays of numbers.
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
# Import the resolution limits and the R chart function.
from app.spc.charts_variables import RESOLUTION_MIN_DISTINCT, RESOLUTION_ZERO_SHARE, r_chart
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row


# Define a helper that builds an X-bar and R chart row.
def chart(**kw):
    # Set the chart type, the subgroup size and the baseline start.
    return chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                     # Set the baseline end and any extra values.
                     BASELINE_TO=pd.Timestamp("2026-01-01 03:00"), **kw)


# Start the test for guardrail 39.1, which covers bad input.
def test_g39_1():
    # Expect an invalid-input error in the next block.
    with pytest.raises(InvalidInput):
        # Try to build the chart with subgroups of size one.
        r_chart([0.0, 0.0], [1, 1])
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance) as e:
        # Try to build the chart with all ranges zero.
        r_chart([0.0, 0.0, 0.0], [5, 5, 5])
    # Check that the message mentions the gauge resolution.
    assert "gauge resolution" in e.value.detail


# Start the test for guardrail 39.2, which covers gauge resolution.
def test_g39_2(monkeypatch):
    # Check the two resolution limits, a zero share of 0.25 and four distinct values.
    assert RESOLUTION_ZERO_SHARE == 0.25 and RESOLUTION_MIN_DISTINCT == 4
    # three distinct range values over many subgroups: inadequate resolution
    # Start an empty list of readings.
    vals = []
    # Loop over three range values repeated four times.
    for r in [0.1, 0.2, 0.3] * 4:                                                      # 12 subgroups of 5, ranges 0.1 / 0.2 / 0.3
        # Add a subgroup of five readings with that range.
        vals += [10.0, 10.0 + r, 10.0 + r / 2, 10.0 + r / 3, 10.0 + r / 4]
    # Build a frozen limit row that uses the R-bar method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.1, sigma=0.1) | {"SIGMA_METHOD": "rbar"}
    # Set up the fake database with the readings, the chart and the limit.
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the spread series and read the data part.
        d = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()["data"]
    # Check that the inadequate resolution warning is present.
    assert "INADEQUATE_RESOLUTION" in d["warnings"]
    # Start a list of readings with many different ranges.
    varied = []
    # Loop over eight different ranges.
    for r in [0.1, 0.35, 0.22, 0.48, 0.3, 0.17, 0.41, 0.26]:                           # eight distinct ranges, none zero
        # Add a subgroup of five readings with that range.
        varied += [10.0, 10.0 + r, 10.0 + r / 2, 10.0 + r / 3, 10.0 + r / 4]
    # Set up the fake database with the varied readings.
    FakeRepo(monkeypatch, values=varied, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the spread series and read the data part.
        d = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()["data"]
    # Check that the warning is not present.
    assert "INADEQUATE_RESOLUTION" not in d["warnings"]


# Start the test for guardrail 39.3, which covers the lower limit floor.
def test_g39_3():
    # Build the R chart with one subgroup range of zero.
    r = r_chart(np.array([0.0, 4.0, 4.5]), np.array([5, 5, 5]), 0.8)
    # Check that every lower limit is clamped to zero.
    assert all(r.lcl_is_clamped) and all(l == 0.0 for l in r.lcl)                      # a floor of 0 never signals low


# Start the test for guardrail 39.4, which covers unequal subgroup sizes.
def test_g39_4():
    # Set the sigma to 0.9.
    sigma = 0.9
    # Build the R chart for subgroups of sizes 4, 5 and 6.
    r = r_chart(np.array([2.0, 2.5, 3.0]), np.array([4, 5, 6]), sigma)                 # unequal n: per-point limits, sigma fixed
    # Loop over the three sizes.
    for i, n in enumerate((4, 5, 6)):
        # Check that the centre line is d2 times sigma.
        assert r.cl[i] == pytest.approx(constants.d2(n) * sigma, rel=1e-12)
        # Check that the upper limit is D4 times d2 times sigma.
        assert r.ucl[i] == pytest.approx(constants.D4(n) * constants.d2(n) * sigma, rel=1e-12)
        # Check that the lower limit is D3 times d2 times sigma.
        assert r.lcl[i] == pytest.approx(constants.D3(n) * constants.d2(n) * sigma, rel=1e-12)


# Start the test for guardrail 39.5, which covers rules that do not apply.
def test_g39_5(monkeypatch):
    # Build a frozen limit row that uses the R-bar method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.1, sigma=0.1) | {"SIGMA_METHOD": "rbar"}
    # Set up the fake database with 50 readings, the chart and the limit.
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.1 for i in range(50)], chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Loop over five rule names that do not apply to the R chart.
        for rule in ("WE_2_OF_3", "WG_2_2S", "NELSON_1", "run_8", "zone_a"):
            # Ask for the spread series with that rule.
            r = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread", "rule_code": rule})
            # Check that it is refused with a rule-not-applicable error.
            assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", (rule, r.text)
        # Check that the beyond-limit rule is accepted.
        assert c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread", "rule_code": "beyond_limit"}).status_code == 200
        # Check that the main panel still works.
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 200            # the main panel is unaffected
