# Say that this file tests guardrail item 3, the mode, with one test per guardrail.
"""Guardrails item 3: Mode. One test per guardrail: test_g3_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json
# Import time to measure how long a request takes.
import time

# Import numpy to build arrays of numbers.
import numpy as np
# Import pytest to run the tests.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types that the mode code can raise.
from app.errors import InsufficientData, InvalidInput
# Import the FastAPI app that is under test.
from app.main import app
# Import the pure mode function.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the mode route for parameter 1.
URL = "/api/v1/parameters/1/stats/mode"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
# Store the hint text shown when the data is continuous.
HINT = "continuous data, mode not meaningful"


# Define a helper that calls the mode route and lets the test override parameter fields.
def _get(monkeypatch, values, params=None, **overrides):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Apply the parameter overrides, such as the resolution.
    fake.parameter_overrides = overrides
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params={**Q, **(params or {})})


# Run the next test three times, with a missing, zero and negative resolution.
@pytest.mark.parametrize("res", [None, 0, -0.5])
# Start the test for guardrail 3.1, which covers a resolution that is not usable.
def test_g3_1(monkeypatch, res):
    # Call the route with four readings and the given resolution.
    r = _get(monkeypatch, [1.0, 1.0, 2.0, 3.0], RESOLUTION=res)
    # Check that the request succeeded.
    assert r.status_code == 200, r.text
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the hint is shown, the mode is 1.0 and it occurs twice.
    assert d["hint"] == HINT and d["modes"] == [1.0] and d["mode_count"] == 2
    # the pure function never divides by it either
    # Loop over four bad resolution values.
    for bad in (None, 0.0, -1.0, float("nan")):
        # Check that the pure function never divides by a bad resolution and still finds the mode 1.0.
        assert basic_stats.mode([1.0, 1.0, 2.0], bad).modes == [1.0]
    # Call the route again with a valid resolution of 0.5.
    r = _get(monkeypatch, [1.0, 1.0, 2.0, 3.0], RESOLUTION=0.5)
    # Check that the hint is no longer shown.
    assert r.json()["data"]["hint"] is None


# Start the test for guardrail 3.2, which covers floating point grouping.
def test_g3_2():
    # 0.1 + 0.2 is 0.30000000000000004: with a resolution it must group with 0.3, no float-key split
    # Check that 0.1 plus 0.2 is not exactly 0.3 in computer arithmetic.
    assert 0.1 + 0.2 != 0.3
    # Find the mode with a resolution of 0.1.
    res = basic_stats.mode([0.1 + 0.2, 0.3, 0.3, 0.5], 0.1)
    # Check that the near-equal values group together as 0.3, three times, among two distinct values.
    assert res.modes == [0.3] and res.mode_count == 3 and res.n_distinct == 2
    # Find the mode again with a resolution of 0.01.
    res = basic_stats.mode([0.1 + 0.2, 0.3, 0.1 + 0.2, 0.3], 0.01)
    # Check that all four near-equal values group together as 0.3.
    assert res.modes == [0.3] and res.mode_count == 4


# Start the test for guardrail 3.3, which covers continuous data and ties.
def test_g3_3(monkeypatch):
    # Call the route with 1000 different readings and no resolution.
    r = _get(monkeypatch, [float(i) for i in range(1000)], RESOLUTION=None)
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that there is no mode and ties were not cut.
    assert d["modes"] == [] and d["mode_count"] == 0 and d["ties_truncated"] is False
    # Make 120 values that each appear twice.
    vals = [float(i) for i in range(120)] * 2                                     # 120 values tie at count 2
    # Call the route with those values.
    d = _get(monkeypatch, vals).json()["data"]
    # Check that only 50 modes are shown, the list was cut and the data is marked multimodal.
    assert len(d["modes"]) == 50 and d["ties_truncated"] is True and d["is_multimodal"] is True
    # Check that the first 50 modes are listed and the display mode is 0.0.
    assert d["modes"] == [float(i) for i in range(50)] and d["display_mode"] == 0.0
    # Call the route with ten values that each appear twice.
    d = _get(monkeypatch, [float(i) for i in range(10)] * 2).json()["data"]
    # Check that all ten modes are shown and nothing was cut.
    assert len(d["modes"]) == 10 and d["ties_truncated"] is False
    # Find the mode of 200,000 different numbers.
    big = basic_stats.mode(np.arange(200_000, dtype=float))
    # Check that there is no mode and the number of distinct values is 200,000.
    assert big.modes == [] and big.n_distinct == 200_000


# Start the test for guardrail 3.4, which covers bad numbers in the data.
def test_g3_4(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [2.0, 2.0, float("nan"), 3.0, float("inf"), float("-inf")])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that three good readings were used, the mode is 2.0 and three bad ones were counted.
    assert r.status_code == 200 and d["n"] == 3 and d["modes"] == [2.0] and m["n_null"] == 3
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Call the pure function with a not-a-number value, which must refuse it.
        basic_stats.mode([1.0, float("nan")])


# Start the test for guardrail 3.5, which covers empty and invalid input.
def test_g3_5(monkeypatch):
    # Call the route with no readings.
    r = _get(monkeypatch, [])
    # Check that the response is a 422 error saying there is not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Expect an invalid-input error.
    with pytest.raises(InvalidInput) as e:
        # Call the pure function with text in the list.
        basic_stats.mode([1.0, "abc", 2.0])
    # Check that the error is a 400 pointing to position 1.
    assert e.value.status_code == 400 and e.value.extra["index"] == 1


# Start the test for guardrail 3.6, which covers large data and speed.
def test_g3_6(monkeypatch):
    # Set the number of readings to 200,000.
    n = 200_000
    # Make 200,000 random whole-number readings between 0 and 499.
    values = np.random.default_rng(3).integers(0, 500, n).astype(float)
    # Set up the fake database with those readings.
    FakeRepo(monkeypatch, values=values)
    # Allow up to 200,000 rows in the app settings.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": n}))
    # Note the start time.
    t0 = time.perf_counter()
    # Open a test client.
    with TestClient(app) as c:
        # Call the route with a time range long enough to cover all readings.
        r = c.get(URL, params={**Q, "to": "2027-12-31T00:00:00Z"})
    # Check that the request succeeded and show the response if it did not.
    assert r.status_code == 200, r.text
    # Check that all readings were used and that it took under 30 seconds.
    assert r.json()["data"]["n"] == n and time.perf_counter() - t0 < 30
    # Count how often each distinct value appears.
    vals, cnt = np.unique(values, return_counts=True)
    # Check that the mode count in the response equals the highest count.
    assert r.json()["data"]["mode_count"] == int(cnt.max())
