# Say that this file tests guardrail item 30, the D3 and D4 constants.
"""Guardrails item 30: D3 and D4. One test per guardrail: test_g30_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient
# Import the base model class used by the response models.
from pydantic import BaseModel

# Import the version-mismatch error type.
from app.errors import ConstantsVersionMismatch
# Import the FastAPI app that is under test.
from app.main import app
# Import the chart response models.
from app.models import charts as charts_models
# Import the subgroup response models.
from app.models import subgroups as sub_models
# Import the constants module under test.
from app.spc import constants
# Import the subgroups module under a short name.
from app.spc import subgroups as sg
# Import the series limit type and the function that builds spread series.
from app.spc.series import SeriesLimit, assemble_spread_series


# Start the test for guardrail 30.1, which covers bad sizes.
def test_g30_1():
    # Open a test client.
    with TestClient(app) as c:
        # Loop over five bad sizes.
        for n in ("1", "0", "26", "2.5", "abc"):
            # Check that each is a 400 error.
            assert c.get(f"/api/v1/constants/{n}").status_code == 400, n
    # Loop over four bad sizes for the pure function.
    for bad in (1, 0, 26, 2.5):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Ask for D3 and D4 with that bad size.
            sg.d3_and_d4(bad)
    # Check that D4 for size 25 is greater than 1.
    assert sg.d3_and_d4(25)[1] > 1


# Start the test for guardrail 30.2, which checks the clamped limit flag.
def test_g30_2():
    # Say that every model with a D3 value also has the clamped flag.
    """Every response model that carries a D3 / a spread LCL also carries lcl_is_clamped."""
    # Start a counter of models checked.
    checked = 0
    # Loop over the two model modules.
    for mod in (sub_models, charts_models):
        # Loop over everything defined in that module.
        for obj in vars(mod).values():
            # Check whether it is a response model class.
            if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel:
                # Get the field names of that model.
                fields = set(obj.model_fields)
                # Check whether the model carries a D3 value.
                if "D3" in fields or "d3_factor" in fields:
                    # If so, check that it also has the clamped flag.
                    assert "lcl_is_clamped" in fields, obj.__name__
                    # Add one to the counter.
                    checked += 1
    # Check that at least one model was checked.
    assert checked >= 1
    # Take the spread limit model.
    spread = charts_models.SpreadLimitOut
    # Check that it has the clamped flag.
    assert "lcl_is_clamped" in spread.model_fields
    # Open a test client.
    with TestClient(app) as c:
        # Loop over five sizes.
        for n in (2, 5, 6, 7, 25):
            # Ask the constants route for that size and read the data part.
            d = c.get(f"/api/v1/constants/{n}").json()["data"]
            # Check that the flag is true only for sizes up to 6.
            assert "lcl_is_clamped" in d and d["lcl_is_clamped"] is (n <= 6)
            # Check that D3 equals zero exactly when the flag is true.
            assert (d["D3"] == 0.0) is d["lcl_is_clamped"]


# Start the test for guardrail 30.3, which covers a range of zero on a clamped limit.
def test_g30_3():
    # Make four times, one hour apart.
    t = pd.date_range("2026-01-01", periods=4, freq="h")
    # Create a series limit for a range chart.
    lim = SeriesLimit(7, 14.0, 17.0, 11.0, 0.7691, "rbar", False, None, None, None, False, False, None)
    # Make four subgroup ranges where the second is zero.
    ranges = np.array([4.0, 0.0, 4.0, 9.5])                                  # the second subgroup range is 0
    # Build the spread series points and rows for those ranges.
    pts, rows, in_control = assemble_spread_series(np.arange(4), np.arange(1, 5), t, ranges, np.array([5, 5, 5, 5]), [lim], "inclusive", "range")
    # Check that the first row says the lower limit was clamped and equals zero.
    assert rows[0]["lcl_is_clamped"] is True and rows[0]["lcl"] == 0.0
    # Check that the point with range zero has no signals.
    assert pts[1]["signals"] == []                                          # R = 0 on a clamped LCL: no lower-limit signal, even inclusive
    # Check that no point has a lower-side signal.
    assert not any(s["side"] == "LOWER" for p in pts for s in p["signals"])
    # Check that the upper side still raises a signal.
    assert any(s["side"] == "UPPER" for s in pts[3]["signals"])               # the upper side still works
    # n = 7: D3 > 0 is a real statistical limit, so a tiny range may signal low
    # Create a series limit for subgroups of size 7.
    lim7 = SeriesLimit(8, 14.0, 17.0, 11.0, 0.7, "rbar", False, None, None, None, False, False, None)
    # Build the spread series for subgroups of size 7, including a tiny range.
    pts7, rows7, _ = assemble_spread_series(np.arange(2), np.arange(1, 3), t[:2], np.array([0.0, 3.0]), np.array([7, 7]), [lim7], "strict", "range")
    # Check that the limit is not clamped and the tiny range gives a lower-side signal.
    assert rows7[0]["lcl_is_clamped"] is False and pts7[0]["signals"] and pts7[0]["signals"][0]["side"] == "LOWER"


# Start the test for guardrail 30.4, which covers negative factors.
def test_g30_4():
    # Read the schema of the constants response.
    schema = sub_models.ConstantsOut.model_json_schema()["properties"]
    # Check that D3 and B3 have a minimum of zero.
    assert schema["D3"]["minimum"] == 0 and schema["B3"]["minimum"] == 0
    # Check that the lower limit of the spread model has a minimum of zero.
    assert charts_models.SpreadLimitOut.model_json_schema()["properties"]["lcl"]["minimum"] == 0
    # Loop over sizes 2 to 25.
    for n in range(2, 26):
        # Check that D3 and B3 are never negative.
        assert constants.D3(n) >= 0.0 and constants.B3(n) >= 0.0               # a negative LCL factor cannot exist
        # Check that D3 is not a negative zero.
        assert not np.signbit(constants.D3(n))


# Start the test for guardrail 30.5, which covers the constants version.
def test_g30_5():
    # Keep the current constants version in a short name.
    v = constants.CONSTANTS_VERSION
    # Check that asking with the current version gives the same answer as without.
    assert sg.d3_and_d4(5, version=v) == sg.d3_and_d4(5)
    # Expect a version-mismatch error in the next block.
    with pytest.raises(ConstantsVersionMismatch):
        # Ask with an old version.
        sg.d3_and_d4(5, version="v0")
    # Open a test client.
    with TestClient(app) as c:
        # Check that an unknown version is refused with a 404 error.
        assert c.get("/api/v1/constants/5", params={"version": "v0"}).status_code == 404            # an unknown version is refused, not mixed
        # Ask for size 5 and read the response.
        d = c.get("/api/v1/constants/5").json()
        # Check that the version in the data and the meta match the current version.
        assert d["data"]["version"] == d["meta"]["constants_version"] == v
