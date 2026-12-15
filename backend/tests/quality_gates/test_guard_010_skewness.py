# Say that this file tests guardrail item 10, the skewness, one test per guardrail.
"""Guardrails item 10: Skewness. One test per guardrail: test_g10_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the shared test sample E.
from tests.fixtures import SAMPLE_E

# Store the address of the skewness route for parameter 1.
URL = "/api/v1/parameters/1/stats/skewness"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the skewness route with the given readings.
def _get(monkeypatch, values):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params=Q)


# Start the test for guardrail 10.1, which covers too few readings.
def test_g10_1(monkeypatch):
    # Loop over three lists that are too short.
    for vals in ([], [1.0], [1.0, 2.0]):
        # Call the route with that list.
        r = _get(monkeypatch, vals)
        # Check that it is a 422 error saying not enough data, with three readings needed.
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 3, vals
    # Check that exactly three readings are enough.
    assert _get(monkeypatch, [1.0, 2.0, 4.0]).status_code == 200


# Start the test for guardrail 10.2, which covers readings that are all the same.
def test_g10_2(monkeypatch):
    # Call the route with four equal readings.
    r = _get(monkeypatch, [5.0, 5.0, 5.0, 5.0])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that there is no skewness and the reason is zero variance.
    assert r.status_code == 200 and d["skewness"] is None and d["reason_code"] == "ZERO_VARIANCE"
    # Check that the response text contains no NaN or Infinity.
    assert "NaN" not in r.text and "Infinity" not in r.text


# Start the test for guardrail 10.3, which checks the biggest z-score.
def test_g10_3(monkeypatch):
    # Call the route with sample E and read the data part.
    d = _get(monkeypatch, SAMPLE_E).json()["data"]
    # Keep sample E in a short name.
    x = SAMPLE_E
    # Work out the absolute z-score of every reading.
    z = np.abs((x - x.mean()) / x.std(ddof=1))
    # Check that the reported largest z-score matches the calculation.
    assert d["max_abs_z"] == pytest.approx(float(z.max()), abs=1e-12)
    # Check that the skewness is above 1 because of the outlier of 20.
    assert d["skewness"] > 1.0                                                       # the outlier of 20 drives G1


# Start the test for guardrail 10.4, which covers bad numbers in the data.
def test_g10_4(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [2.0, 3.0, float("nan"), 4.0, 9.0, float("inf"), float("-inf")])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that four readings were used, three bad ones were counted and the skewness is a real number.
    assert r.status_code == 200 and d["n"] == 4 and m["n_null"] == 3 and np.isfinite(d["skewness"])


# Start the test for guardrail 10.5, which checks the formula itself.
def test_g10_5():
    # Keep sample E in a short name.
    x = SAMPLE_E
    # Count the readings.
    n = len(x)
    # Get the skewness from the pure function.
    g1 = basic_stats.skewness(x).skewness
    # Work out the expected skewness with the sample standard deviation.
    expected = n / ((n - 1) * (n - 2)) * np.sum(((x - x.mean()) / x.std(ddof=1)) ** 3)
    # Work out the wrong answer that uses the population standard deviation.
    swapped = n / ((n - 1) * (n - 2)) * np.sum(((x - x.mean()) / x.std(ddof=0)) ** 3)       # population s: must NOT match
    # Check that the function matches the expected value.
    assert g1 == pytest.approx(expected, rel=1e-12)
    # Check that it does not match the wrong value.
    assert abs(g1 - swapped) > 0.1 and g1 != pytest.approx(swapped, rel=1e-6)
