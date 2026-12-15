# Say that this file tests guardrail item 5, the sample variance, with one test per guardrail.
"""Guardrails item 5: Sample variance. One test per guardrail: test_g5_<n>."""
# Import inspect to read the source code of functions.
import inspect
# Import json to build the APP_CONFIG setting as text.
import json

# Import numpy to build arrays of numbers.
import numpy as np
# Import pytest to run the tests.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the variance route for parameter 1.
URL = "/api/v1/parameters/1/stats/variance"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the variance route with the given readings.
def _get(monkeypatch, values, params=None):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request, mixing the usual query with any extra values, and return the response.
        return c.get(URL, params={**Q, **(params or {})})


# Start the test for guardrail 5.1, which covers a single reading.
def test_g5_1(monkeypatch):
    # Call the route with one reading.
    r = _get(monkeypatch, [3.0])
    # Check that the response is a 422 error.
    assert r.status_code == 422
    # Read the response body.
    b = r.json()
    # Check that it says there is not enough data, one found and two needed.
    assert b["code"] == "INSUFFICIENT_DATA" and b["n_found"] == 1 and b["n_required"] == 2


# Start the test for guardrail 5.2, which covers readings that are all the same.
def test_g5_2(monkeypatch):
    # Loop over four lists where every reading is equal.
    for vals in ([4.2] * 7, [0.1] * 5, [1e9 + 0.3] * 4, [-2.5] * 3):
        # Call the route with those readings.
        r = _get(monkeypatch, vals)
        # Read the variance from the response.
        v = r.json()["data"]["variance"]
        # Check that it succeeded and the variance is exactly zero, not negative zero.
        assert r.status_code == 200 and v == 0.0 and np.signbit(v) == False          # noqa: E712  no -0.0 and no -1e-17
        # Check that the response text really contains the number 0.0.
        assert '"variance":0.0' in r.text.replace(" ", "")
    # Check that the pure function also gives exactly zero for equal readings.
    assert basic_stats.sample_variance([0.1, 0.1, 0.1]) == 0.0


# Start the test for guardrail 5.3, which covers a large offset with a small spread.
def test_g5_3():
    # centred float64: a huge offset with a small spread keeps its exact answer
    # Check that a huge offset with a small spread still gives the exact variance of 1.
    assert basic_stats.sample_variance([1e9 + 1, 1e9 + 2, 1e9 + 3]) == pytest.approx(1.0, abs=1e-9)
    # Check the same for an even bigger offset, with a variance of 0.01.
    assert basic_stats.sample_variance([1e12 + 0.1, 1e12 + 0.2, 1e12 + 0.3]) == pytest.approx(0.01, rel=1e-6)
    # a one-pass sum-of-squares formula would fail the line above; float32 or the naive formula must not appear
    # Read the source code of the two variance functions.
    src = inspect.getsource(basic_stats._variance) + inspect.getsource(basic_stats.sample_variance)
    # Check that the code does not use float32 or the risky one-pass formula.
    assert "float32" not in src and "sum(x**2" not in src.replace(" ", "") and "x*x" not in src.replace(" ", "")
    # Build the same data as 32-bit floats to show the problem.
    x32 = np.array([1e9 + 1, 1e9 + 2, 1e9 + 3], dtype="float32")
    # Work out the variance with the risky formula.
    naive = (np.sum(x32 ** 2) - len(x32) * np.mean(x32) ** 2) / 2
    # Check that the risky formula gives a wrong answer, which shows why the guard exists.
    assert abs(naive - 1.0) > 1e-3                                                        # shows why the guard exists


# Start the test for guardrail 5.4, which covers bad numbers in the data.
def test_g5_4(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf"), float("-inf")])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that three readings were used, the variance is 4.0 and three bad ones were counted.
    assert r.status_code == 200 and d["n"] == 3 and d["variance"] == 4.0 and m["n_null"] == 3
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Call the pure function with a not-a-number value, which must refuse it.
        basic_stats.sample_variance([1.0, float("nan"), 2.0])


# Start the test for guardrail 5.5, which covers numbers that are too big.
def test_g5_5(monkeypatch):
    # Call the route with extremely large readings.
    r = _get(monkeypatch, [1e155, -1e155, 3e155])
    # Check that the request succeeded and show the response if it did not.
    assert r.status_code == 200, r.text
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that there is no variance and the reason is overflow.
    assert d["variance"] is None and d["reason_code"] == "OVERFLOW"
    # Call the route with normal readings.
    d = _get(monkeypatch, [1.0, 2.0, 3.0]).json()["data"]
    # Check that the variance is 1.0 and no reason is given.
    assert d["variance"] == 1.0 and d["reason_code"] is None


# Start the test for guardrail 5.6, which covers limits and bad input.
def test_g5_6(monkeypatch):
    # Set up the fake database with five readings.
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5])
    # Allow only three rows in the app settings.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    # Open a test client.
    with TestClient(app) as c:
        # Call the route with the usual query.
        r = c.get(URL, params=Q)
    # Check that the response is a 422 error saying the window is too large.
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"
    # Put the app settings back to the normal ones.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    # Loop over two bad time ranges, one reversed and one invalid.
    for bad in ({"from": Q["to"], "to": Q["from"]}, {"from": "nope"}):
        # Check that each bad time range gives a 400 error.
        assert _get(monkeypatch, [1, 2, 3], bad).status_code == 400
