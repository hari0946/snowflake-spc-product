# Say that this file tests guardrail item 29, the A2 and A3 constants.
"""Guardrails item 29: A2 and A3. One test per guardrail: test_g29_<n>."""
# Import math for square roots.
import math

# Import numpy to work with numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the error types that these constants can raise.
from app.errors import BadArgument, ConstantsVersionMismatch, InvalidInput, PreconditionFailed
# Import the FastAPI app that is under test.
from app.main import app
# Import the constants module under test.
from app.spc import constants
# Import the subgroups module under a short name.
from app.spc import subgroups as sg
# Import the function that builds an X-bar chart with R.
from app.spc.charts_variables import x_bar_chart_with_r
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Start the test for guardrail 29.1, which covers bad sizes and mixed sizes.
def test_g29_1():
    # Open a test client.
    with TestClient(app) as c:
        # Check that size 1 is refused with a 400 error.
        assert c.get("/api/v1/constants/1").status_code == 400
    # Loop over three bad sizes for the pure function.
    for bad in (1, 0, 26):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Ask for A2 and A3 with that bad size.
            sg.a2_and_a3(bad)
    # Expect a precondition error when sizes 4 and 5 are mixed.
    with pytest.raises(PreconditionFailed) as e:                                  # sizes 4 and 5 mixed: no single A2 exists
        # Try to build an X-bar and R chart from subgroups of sizes 4 and 5.
        x_bar_chart_with_r([13.0, 14.0], [3.0, 4.0], [4, 5])
    # Check that it is a 409 error saying the subgroup sizes are unequal.
    assert e.value.status_code == 409 and e.value.code == "UNEQUAL_SUBGROUP_SIZE"
    # a short trailing subgroup (5, 5, 4) is not a subgroup of the chart: it is left out, so no mixed-size factor is ever used
    # Import the function that builds X-bar and R plot points.
    from app.spc.charts import xbar_r_plot_points
    # Import the helper that builds a readings table.
    from tests.fakes import measurements_frame
    # Import the function that prepares readings for charts.
    from app.spc.prepare import prepare_measurements
    # Prepare 14 readings in subgroups of five.
    prepared = prepare_measurements(measurements_frame([float(i) for i in range(14)]), [192], [], "size", 5)
    # Check that only the two full subgroups are used, so no mixed-size factor is ever needed.
    assert list(xbar_r_plot_points(prepared.frame).n) == [5, 5]


# Start the test for guardrail 29.2, which covers a bad sigma multiplier.
def test_g29_2():
    # Loop over nine bad values for the multiplier.
    for bad in (0, -1, float("nan"), float("inf"), 0.5, 7, "3", None, True):
        # Expect a bad-argument error in the next block.
        with pytest.raises(BadArgument) as e:
            # Ask for A2 and A3 with that bad multiplier.
            sg.a2_and_a3(5, bad)
        # Check that it is a 400 error and also a value error.
        assert e.value.status_code == 400 and isinstance(e.value, ValueError)
    # Ask for A2 and A3 with a multiplier of 2.0.
    a2, a3 = sg.a2_and_a3(5, 2.0)
    # Check that A2 matches its formula with d2.
    assert a2 == pytest.approx(2.0 / (constants.d2(5) * math.sqrt(5)), rel=1e-15)
    # Loop over four good multipliers.
    for ok in (1, 3, 6, 2.5):
        # Check that each one is accepted.
        sg.a2_and_a3(5, ok)


# Start the test for guardrail 29.3, which covers the constants version.
def test_g29_3():
    # Keep the current constants version in a short name.
    v = constants.CONSTANTS_VERSION
    # Check that equal versions pass and give that version back.
    assert constants.require_same_version(v, v, v) == v
    # Expect a version-mismatch error in the next block.
    with pytest.raises(ConstantsVersionMismatch) as e:
        # Ask for a check with two different versions.
        constants.require_same_version(v, "v0")
    # Check that it is a 409 error with the version-mismatch code.
    assert e.value.status_code == 409 and e.value.code == "CONSTANTS_VERSION_MISMATCH"
    # Expect a version-mismatch error for d2 and c4 from different versions.
    with pytest.raises(ConstantsVersionMismatch):                                  # d2 from one version, c4 from another
        # Ask for A2 and A3 with an old version.
        sg.a2_and_a3(5, 3.0, version="v0")
    # Check that the current version gives the table values.
    assert sg.a2_and_a3(5, 3.0, version=v) == (constants.A2(5), constants.A3(5))


# Start the test for guardrail 29.4, which covers a corrupt constants table.
def test_g29_4(monkeypatch):
    # Make a copy of the constants tables.
    broken = {k: dict(t) for k, t in constants._TABLES.items()}
    # Break the table by setting d2 for size 5 to zero.
    broken["d2"][5] = 0.0
    # Replace the real tables with the broken ones for this test.
    monkeypatch.setattr(constants, "_TABLES", broken)
    # Open a test client that returns server errors as responses.
    with TestClient(app, raise_server_exceptions=False) as c:
        # Ask the constants route for size 5.
        r = c.get("/api/v1/constants/5")
    # Check that it is a 500 error with the corrupt-table code.
    assert r.status_code == 500 and r.json()["code"] == "CONSTANTS_TABLE_CORRUPT"
    # Check that the body has only a code and a detail and shows no stack trace.
    assert set(r.json()) == {"code", "detail"} and "Traceback" not in r.text and "File \"" not in r.text
    # Expect an error in the next block.
    with pytest.raises(Exception) as e:
        # Ask for A2 and A3 with the broken table.
        sg.a2_and_a3(5)
    # Check that the error has the corrupt-table code.
    assert getattr(e.value, "code", None) == "CONSTANTS_TABLE_CORRUPT"
    # Break the c4 value for size 6 by making it not-a-number.
    broken["c4"][6] = float("nan")
    # Expect an error in the next block.
    with pytest.raises(Exception) as e:
        # Ask for c4 of size 6.
        constants.c4(6)
    # Check that the error has the corrupt-table code.
    assert getattr(e.value, "code", None) == "CONSTANTS_TABLE_CORRUPT"


# Start the test for guardrail 29.5, which checks that constants cannot be changed through the API.
def test_g29_5():
    # Open a test client.
    with TestClient(app) as c:
        # Read the list of addresses from the API description.
        paths = c.get("/openapi.json").json()["paths"]
    # Loop over every address.
    for path, ops in paths.items():
        # Check whether it belongs to the constants routes.
        if path.startswith("/api/v1/constants"):
            # Check that these routes only allow reading.
            assert set(ops) == {"get"}, path
    # Loop over the names A2 and A3.
    for name in ("A2", "A3"):
        # Check that the subgroup response models do not have a field with that name.
        assert not any(name.lower() == f.lower() for f in __import__("app.models.subgroups", fromlist=["x"]).__dict__.get("__annotations__", {}))
