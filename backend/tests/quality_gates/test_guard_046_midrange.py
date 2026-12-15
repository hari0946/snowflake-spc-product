# Say that this file tests guardrail item 46, the midrange chart.
"""Guardrails item 46: Midrange chart. One test per guardrail: test_g46_<n>."""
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

# Import the two error types the chart can raise.
from app.errors import InvalidInput, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the constants module.
from app.spc import constants
# Import the midrange chart function.
from app.spc.charts_variables import midrange_chart
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Define a helper that builds a midrange chart row.
def chart(**kw):
    # Build the default chart settings and the baseline window.
    base = dict(CHART_TYPE="MIDRANGE", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    # Return the chart row with any changes the test asked for.
    return chart_row(**{**base, **kw})


# Start the test for guardrail 46.1, which covers subgroup sizes.
def test_g46_1():
    # Loop over three sizes outside the allowed range.
    for n in (1, 7, 12):
        # Expect an error in the next block.
        with pytest.raises((InvalidInput, ValueError)):
            # Try to build the chart with that size.
            midrange_chart([10.0, 11.0], [1.0, 1.0], [n, n])
    # Check that size 6 works.
    assert midrange_chart([10.0, 11.0, 10.5], [1.0, 1.2, 0.9], [6, 6, 6]).n == 6


# Start the test for guardrail 46.2, which covers a range of zero.
def test_g46_2(monkeypatch):
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart where every range is zero.
        midrange_chart([10.0, 11.0, 10.5], [0.0, 0.0, 0.0], [5, 5, 5])
    # Set up the fake database with readings that have no spread inside the subgroups.
    FakeRepo(monkeypatch, values=[4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that freezing the limits is refused with a 422 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


# Start the test for guardrail 46.3, which covers the two sigma methods.
def test_g46_3(monkeypatch):
    # Make 100 readings.
    vals = [10.0 + (i % 5) * 0.4 + (i // 5) * 0.05 for i in range(100)]
    # Loop over the within-subgroup and the between-subgroup methods.
    for method, basis in (("midrange_within", "within"), ("midrange_between", "scatter of midranges")):
        # Set up the fake database with the readings and the chart.
        fake = FakeRepo(monkeypatch, values=vals, chart=chart())
        # Open a test client.
        with TestClient(app) as c:
            # Freeze the limits with that method.
            fr = c.post(f"/api/v1/charts/10/limits/freeze?sigma_method={method}", headers=H)
            # Check that a new limit was created.
            assert fr.status_code == 201, fr.text
            # Take the stored limits.
            row = fake.limits or None
        # Build a frozen limit row that uses that method.
        row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.5) | {"SIGMA_METHOD": method}
        # Set up the fake database with the readings, the chart and the limit.
        FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
        # Open a test client.
        with TestClient(app) as c:
            # Ask for the series and read the data part.
            d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
        # Check that the response shows the method and its basis.
        assert d["limits"][0]["sigma_method"] == method and d["limits"][0]["sigma_basis"] == basis
    # Open a test client.
    with TestClient(app) as c:
        # Set up the fake database with a limit that uses another method.
        FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.5) | {"SIGMA_METHOD": "rbar"}])
    # Check that the chart function reports the within-subgroup method.
    assert midrange_chart([10.0, 11.0, 10.5, 10.2], [1.0, 1.2, 0.9, 1.1], [5] * 4, "midrange_within").sigma_method == "midrange_within"


# Start the test for guardrail 46.4, which covers a subgroup with a wild range.
def test_g46_4(monkeypatch):
    # Start an empty list of readings.
    vals = []
    # Loop over six subgroups.
    for g in range(6):
        # Add five readings, where the fourth subgroup has a wild range.
        vals += [10.0, 10.2, 10.1, 10.3, 10.0 + (9.0 if g == 3 else 0.2)]               # subgroup 4 has a wild range
    # Build a frozen limit row that uses the within-subgroup method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.1, sigma=0.3) | {"SIGMA_METHOD": "midrange_within"}
    # Set up the fake database with the readings, the chart and the limit.
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the data part.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Check that subgroup 4 is marked suspect and the warning is present.
    assert d["suspect_subgroups"] == [4] and "RANGE_OUTLIER_IN_SUBGROUP" in d["warnings"]
    # Set up the fake database with calm readings.
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.1 for i in range(30)], chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Check that no subgroup is marked suspect.
        assert c.get("/api/v1/charts/10/series", params=Q).json()["data"]["suspect_subgroups"] == []


# Start the test for guardrail 46.5, which covers the constants table.
def test_g46_5():
    # Check that the midrange table is a read-only mapping.
    assert isinstance(constants._TABLES["MIDRANGE_SD"], types.MappingProxyType)
    # Expect a type error in the next block.
    with pytest.raises(TypeError):
        # Try to change a value in the table.
        constants._TABLES["MIDRANGE_SD"][5] = 0.1
    # Loop over sizes 2 to 6.
    for n in range(2, 7):
        # Check that each value matches the table and is positive.
        assert constants.midrange_sd(n) == constants._TABLES["MIDRANGE_SD"][n] > 0
    # Check that the value for size 2 is one over the square root of 2.
    assert constants.midrange_sd(2) == pytest.approx(1 / np.sqrt(2), rel=1e-9)
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Ask for a value with a decimal size.
        constants.midrange_sd(5.0)
    # Check that the table fingerprint and the constants version exist.
    assert constants.table_fingerprint() and constants.CONSTANTS_VERSION                  # the table is inside the pinned, versioned fingerprint
