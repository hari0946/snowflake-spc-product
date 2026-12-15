# Say that this file tests guardrail item 2, the median, with one test per guardrail.
"""Guardrails item 2: Median. One test per guardrail: test_g2_<n>."""
# Import asyncio to check whether code runs on the main event loop.
import asyncio
# Import json to build the APP_CONFIG setting as text.
import json
# Import time to measure how long a request takes.
import time

# Import numpy to build arrays of numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without starting a real server.
from fastapi.testclient import TestClient

# Import the two error types that the median code can raise.
from app.errors import InsufficientData, InvalidInput
# Import the FastAPI app that is under test.
from app.main import app
# Import the service module for the basic statistics routes.
from app.services import basic_stats as svc
# Import the pure median functions that do the maths.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the median route for parameter 1.
URL = "/api/v1/parameters/1/stats/median"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the median route with the given readings.
def _get(monkeypatch, values, params=None):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client that talks to the app.
    with TestClient(app) as c:
        # Send the request, mixing the usual query with any extra values, and return the response.
        return c.get(URL, params={**Q, **(params or {})})


# Start the test for guardrail 2.1, which covers no data and one reading.
def test_g2_1(monkeypatch):
    # Call the route with no readings at all.
    r = _get(monkeypatch, [])
    # Check that the response is a 422 error saying there is not enough data, with zero readings found.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_found"] == 0
    # Call the route with a single reading.
    r = _get(monkeypatch, [4.5])
    # Check that it succeeds, the median is that reading and the count is one.
    assert r.status_code == 200 and r.json()["data"]["median"] == 4.5 and r.json()["data"]["n"] == 1


# Start the test for guardrail 2.2, which covers bad numbers in the data.
def test_g2_2(monkeypatch):
    # NaN injected: numpy would sort it last and shift the median; it must be dropped and counted instead
    # Call the route with readings that include a not-a-number and an infinite value.
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 3.0, float("inf"), 10.0])
    # Read the data part and the meta part of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that the bad values were dropped, the median of the four good ones is 2.5 and two were counted as missing.
    assert r.status_code == 200 and d["median"] == 2.5 and d["n"] == 4 and m["n_null"] == 2
    # and the pure function refuses to take it silently
    # Expect an error to be raised inside the next block.
    with pytest.raises(ValueError):
        # Call the pure function with a not-a-number value, which must refuse it.
        basic_stats.median([1.0, float("nan"), 3.0])


# Start the test for guardrail 2.3, which checks the input is never changed.
def test_g2_3():
    # Create a list of six readings.
    data = [5.0, 1.0, 4.0, 2.0, 3.0, 9.0]
    # Make a copy of the list to compare with later.
    before = list(data)
    # Make a numpy array from the same readings.
    arr = np.array(data)
    # Run the median on the list.
    basic_stats.median(data)
    # Run the median on the array.
    basic_stats.median(arr)
    # Check that neither the list nor the array was changed by the function.
    assert data == before and arr.tolist() == before


# Start the test for guardrail 2.4, which covers precision and the interpolated flag.
def test_g2_4(monkeypatch):
    # Call the route with four evenly spaced readings.
    r = _get(monkeypatch, [0.1, 0.2, 0.3, 0.4])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the median is the exact middle of the two centre readings and is marked as interpolated.
    assert d["is_interpolated"] is True and d["median"] == (0.2 + 0.3) / 2          # 0.25, never snapped to a gauge step
    # Call the route with two readings that differ in the last digits.
    r = _get(monkeypatch, [0.1234567891, 0.1234567893])
    # Check that the median keeps full precision with no rounding.
    assert r.json()["data"]["median"] == pytest.approx(0.1234567892, abs=1e-15)      # full precision, no rounding
    # Check that equal middle values give a measured median that is not interpolated.
    assert _get(monkeypatch, [1.0, 2.0, 2.0, 3.0]).json()["data"]["is_interpolated"] is False   # middle values equal: measured
    # Check that an odd number of readings also gives a measured, not interpolated, median.
    assert _get(monkeypatch, [1.0, 2.0, 3.0]).json()["data"]["is_interpolated"] is False         # odd n: a measured reading


# Start the test for guardrail 2.5, which covers invalid input and limits.
def test_g2_5(monkeypatch):
    # Expect an invalid-input error in the next block.
    with pytest.raises(InvalidInput) as e:
        # Call the pure function with text values in the list.
        basic_stats.median([1.0, 2.0, "abc", 4.0, "x"])
    # Check that the error is a 400 and points to the first bad item at position 2.
    assert e.value.status_code == 400 and e.value.extra["index"] == 2 and "2" in e.value.detail
    # Expect another invalid-input error.
    with pytest.raises(InvalidInput) as e:
        # Call the function with a missing value in the list.
        basic_stats.median([1.0, None, 3.0])
    # Check that the error points to position 1.
    assert e.value.extra["index"] == 1
    # Set up the fake database with five readings.
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5])
    # Set the app settings so that at most three rows are allowed.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    # Open a test client.
    with TestClient(app) as c:
        # Call the route with the usual query.
        r = c.get(URL, params=Q)
    # Check that the response is a 422 error saying the window is too large.
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"


# Start the test for guardrail 2.6, which covers large data on a worker thread.
def test_g2_6(monkeypatch):
    # Set the number of readings to 200,000.
    n = 200_000
    # Make 200,000 random readings that repeat because of the fixed seed.
    values = np.random.default_rng(7).normal(10, 1, n)
    # Create a dictionary to record what the spy sees.
    seen = {}
    # Keep the real median function so the spy can call it.
    real = basic_stats.median

    # Define a spy function that replaces the median function.
    def spy(v):
        # Try the next line, which fails when there is no running event loop.
        try:
            # Ask for the running event loop, which only exists on the main thread.
            asyncio.get_running_loop()
            # If it exists, record that the code ran on the main loop.
            seen["on_loop"] = True
        # If there was no running loop, handle that case here.
        except RuntimeError:
            # Record that the code ran in a worker thread, which is what we want.
            seen["on_loop"] = False                                                 # ran in a worker thread
        # Call the real median function and return its result.
        return real(v)

    # Replace the real median function with the spy for this test.
    monkeypatch.setattr(basic_stats, "median", spy)
    # Set up the fake database with the 200,000 readings.
    FakeRepo(monkeypatch, values=values)
    # Allow up to 200,000 rows in the app settings.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 200_000}))
    # Note the start time.
    t0 = time.perf_counter()
    # Open a test client.
    with TestClient(app) as c:
        # Call the route with a time range long enough to cover all readings.
        r = c.get(URL, params={**Q, "to": "2027-12-31T00:00:00Z"})                 # 200,000 one-minute readings span 139 days
    # Check that the request succeeded and show the response if it did not.
    assert r.status_code == 200, r.text
    # Check that all 200,000 readings were used.
    assert r.json()["data"]["n"] == n
    # Check that it took under 30 seconds and did not run on the main loop.
    assert time.perf_counter() - t0 < 30 and seen["on_loop"] is False
    # Check that the answer matches the numpy median.
    assert r.json()["data"]["median"] == pytest.approx(float(np.median(values)), abs=1e-12)
