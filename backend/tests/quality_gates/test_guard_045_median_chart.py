# Say that this file tests guardrail item 45, the median chart.
"""Guardrails item 45: Median chart (X~-R). One test per guardrail: test_g45_<n>."""
# Import types to check for read-only mappings.
import types

# Import numpy to check numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the four error types the chart can raise.
from app.errors import BadArgument, InvalidInput, PreconditionFailed, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the constants module.
from app.spc import constants
# Import the median chart function under the short name med.
from app.spc.charts_variables import median_chart_x_r as med
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H

# Store the fingerprint that the median table must match.
PINNED_MEDIAN_TABLE = {"v1": "7e6e1e5108671f6fbf77b30d9721bcdad50904fed6963717abe680253f863b39"}


# Define a helper that builds a median chart row.
def chart(**kw):
    # Build the default chart settings and the baseline window.
    base = dict(CHART_TYPE="MEDIAN_XR", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    # Return the chart row with any changes the test asked for.
    return chart_row(**{**base, **kw})


# Start the test for guardrail 45.1, which covers subgroup sizes.
def test_g45_1():
    # Loop over three sizes outside the allowed range.
    for n in (1, 11, 25):
        # Expect an error in the next block.
        with pytest.raises((InvalidInput, ValueError)):
            # Try to build the chart with that size.
            med([10.0, 11.0], [1.0, 1.0], [n, n])
    # Expect a precondition error for mixed sizes.
    with pytest.raises(PreconditionFailed) as e:
        # Try to build the chart with sizes 5 and 4.
        med([10.0, 11.0], [1.0, 1.0], [5, 4])
    # Check that it is a 409 error about unequal subgroup sizes.
    assert e.value.status_code == 409 and e.value.code == "UNEQUAL_SUBGROUP_SIZE"
    # Check that size 10 works.
    assert med([10.0, 11.0], [1.0, 1.0], [10, 10]).n == 10


# Start the test for guardrail 45.2, which covers a range of zero.
def test_g45_2(monkeypatch):
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart where every range is zero.
        med([10.0, 11.0, 10.5], [0.0, 0.0, 0.0], [5, 5, 5])
    # Set up the fake database with readings that have no spread inside the subgroups.
    FakeRepo(monkeypatch, values=[4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that freezing the limits is refused with a 422 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


# Start the test for guardrail 45.3, which covers the A2 median constants.
def test_g45_3():
    # Loop over sizes 2 to 10.
    for n in range(2, 11):
        # Check that the lookup function matches the table.
        assert constants.A2_median(n) == constants.A2_MEDIAN[n]
        # Build the chart for that size.
        r = med([10.0, 11.0, 10.5], [1.0, 1.2, 0.9], [n, n, n])
        # Check that the chart uses the table value and the upper limit distance follows it.
        assert r.a2_median == constants.A2_MEDIAN[n] and r.ucl - r.cl == pytest.approx(constants.A2_MEDIAN[n] * r.rbar, rel=1e-12)
    # Loop over eight bad sizes.
    for bad in (1, 0, 11, 25, 5.0, "5", None, True):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument) as e:                                      # a missing n is a 400, never a default
            # Ask for the constant with that bad size.
            constants.A2_median(bad)
        # Check that it is a 400 error.
        assert e.value.status_code == 400


# Start the test for guardrail 45.4, which checks that the table is read-only and pinned.
def test_g45_4():
    # Check that the table is a read-only mapping.
    assert isinstance(constants.A2_MEDIAN, types.MappingProxyType)
    # Expect a type error in the next block.
    with pytest.raises(TypeError):
        # Try to change a value in the table.
        constants.A2_MEDIAN[5] = 0.5                                                 # read-only at run time
    # Check that the table fingerprint equals the pinned one for this version.
    assert constants.median_table_fingerprint() == PINNED_MEDIAN_TABLE[constants.CONSTANTS_VERSION]    # new values need a new CONSTANTS_VERSION and pin
    # Open a test client.
    with TestClient(app) as c:
        # Check that every change method on the constants route is refused with a 404 or 405 error.
        assert all(c.request(m, "/api/v1/constants/5", json={}).status_code in (404, 405) for m in ("PUT", "POST", "PATCH", "DELETE"))


# Start the test for guardrail 45.5, which covers bad numbers in the data.
def test_g45_5(monkeypatch):
    # Make 20 readings that include not-a-number and infinite values.
    vals = [10.0, 11.0, 12.0, 13.0, 14.0, float("nan"), 11.0, 12.5, 13.0, float("inf"), 10.0, 11.5, 12.0, 13.0, 14.0, 10.5, 11.0, 12.0, 13.5, 14.0]
    # Set up the fake database with the readings, the chart and one frozen limit.
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=12.0, sigma=1.0) | {"SIGMA_METHOD": "rbar"}])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series.
        d = c.get("/api/v1/charts/10/series", params=Q).json()
    # Check that two bad readings were counted and every point has a real value.
    assert d["meta"]["n_null"] == 2 and all(np.isfinite(p["value"]) for p in d["data"]["points"])


# Start the test for guardrail 45.6, which covers freezing and audit.
def test_g45_6(monkeypatch):
    # Set up the fake database with 100 readings and the chart.
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 + (i // 5) * 0.1 for i in range(100)], chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that a viewer is refused with a 403 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "viewer"}).status_code == 403
        # Freeze the limits as a quality engineer.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that a new limit was created with the current constants version.
    assert r.status_code == 201 and fake.inserted_limits[0]["constants_version"] == constants.CONSTANTS_VERSION
    # Check that the audit log names the user alice.
    assert [a["actor"] for a in fake.audit_log if a["action"] == "LIMITS_FREEZE"] == ["alice"]
