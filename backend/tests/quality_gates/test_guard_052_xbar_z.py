# Say that this file tests guardrail item 52, the standardized X-bar chart.
"""Guardrails item 52: Standardized X-bar chart. One test per guardrail: test_g52_<n>."""
# Import math for square roots.
import math

# Import numpy to check numbers.
import numpy as np
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the zero-variance error type.
from app.errors import ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the standardized chart function and the z-score function.
from app.spc.charts_variables import standardized_x_bar_chart as sx, standardized_z
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the shared test sample B.
from tests.fixtures import SAMPLE_B
# Import the query values.
from tests.test_charts_api import Q
# Import the chart helper and the frozen series helper from the standardized chart tests.
from tests.test_xbar_z import chart, frozen_series


# Start the test for guardrail 52.1, which covers a subgroup of one reading.
def test_g52_1():
    # Work out z-scores for subgroups of sizes 1 and 4.
    z = standardized_z([14.0, 14.0], [1, 4], 13.0, 2.0)
    # Check that for size 1 the sigma is used directly.
    assert z[0] == pytest.approx((14.0 - 13.0) / 2.0, rel=1e-12)                       # n = 1: sigma directly, no division by sqrt(1) surprises
    # Check that for size 4 the sigma is divided by the square root of 4.
    assert z[1] == pytest.approx((14.0 - 13.0) / (2.0 / math.sqrt(4)), rel=1e-12)


# Start the test for guardrail 52.2, which covers a bad sigma.
def test_g52_2(monkeypatch):
    # Loop over three bad sigma values.
    for sigma in (0.0, float("nan"), -1.0):
        # Expect a zero-variance error in the next block.
        with pytest.raises(ZeroVariance):
            # Try to work out a z-score with that sigma.
            standardized_z([14.0], [5], 13.0, sigma)
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart where every spread is zero.
        sx([13.0, 13.0, 13.0], [0.0, 0.0, 0.0], [5, 5, 5])


# Start the test for guardrail 52.3, which checks that limits must be frozen first.
def test_g52_3(monkeypatch):
    # Set up the fake database with sample B, extra readings and no limits.
    FakeRepo(monkeypatch, values=list(SAMPLE_B) + [14] * 5, chart=chart(), limits=[])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals.
        r = c.get("/api/v1/charts/10/signals", params=Q)
    # Check that it is a 409 error saying the limits are not frozen.
    assert r.status_code == 409 and r.json()["code"] == "LIMITS_NOT_FROZEN"
    # Build a frozen series and its reference values.
    resp, ref = frozen_series(monkeypatch, list(SAMPLE_B) + [14] * 5)
    # Take the first limit from the response.
    lim = resp.json()["data"]["limits"][0]
    # Check that the frozen mean and within sigma match the reference.
    assert lim["mu"] == pytest.approx(ref.mu, abs=1e-12) and lim["sigma_within"] == pytest.approx(ref.sigma_within, rel=1e-12)
    # Build the frozen series again with more subgroups added later.
    resp2, _ = frozen_series(monkeypatch, list(SAMPLE_B) + [14] * 5 + [30] * 5)
    # Check that the later subgroups never move the frozen mean.
    assert resp2.json()["data"]["limits"][0]["mu"] == lim["mu"]                          # later subgroups never move the frozen mu


# Start the test for guardrail 52.4, which covers bad subgroup sizes.
def test_g52_4():
    # Loop over four bad size values.
    for bad in (0, -1, [5, 0], [5, -3]):
        # Expect a value error in the next block.
        with pytest.raises(ValueError) as e:
            # Try to work out a z-score with that bad size.
            standardized_z([14.0, 14.0] if isinstance(bad, list) else [14.0], bad if isinstance(bad, list) else [bad], 13.0, 2.0)
        # Check that the error is a 400, so a size of zero is never divided by.
        assert getattr(e.value, "status_code", None) == 400                               # never sqrt(0) in a denominator
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Try to work out a z-score with a not-a-number size.
        standardized_z([14.0], [float("nan")], 13.0, 2.0)


# Start the test for guardrail 52.5, which covers bad numbers in the data.
def test_g52_5(monkeypatch):
    # Make readings that include not-a-number and infinite values.
    vals = list(SAMPLE_B) + [14.0, float("nan"), 14.0, 14.0, float("inf"), 14.0, 15.0, 14.0, 14.0, 14.0]
    # Build the frozen series.
    resp, _ = frozen_series(monkeypatch, vals)
    # Read the response.
    d = resp.json()
    # Check that two bad readings were counted and all z-scores are real numbers.
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["z"]) for p in d["data"]["points"] if p["z"] is not None)
