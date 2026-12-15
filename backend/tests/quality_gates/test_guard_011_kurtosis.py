# Say that this file tests guardrail item 11, the excess kurtosis, one test per guardrail.
"""Guardrails item 11: Excess kurtosis. One test per guardrail: test_g11_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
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

# Store the address of the kurtosis route for parameter 1.
URL = "/api/v1/parameters/1/stats/kurtosis"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the kurtosis route with the given readings.
def _get(monkeypatch, values):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params=Q)


# Start the test for guardrail 11.1, which covers too few readings.
def test_g11_1(monkeypatch):
    # Call the route with three readings.
    r = _get(monkeypatch, [1.0, 2.0, 4.0])                                            # n = 3
    # Check that it is a 422 error saying not enough data, with four readings needed.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 4
    # Check that exactly four readings are enough.
    assert _get(monkeypatch, [1.0, 2.0, 4.0, 8.0]).status_code == 200


# Start the test for guardrail 11.2, which covers readings that are all the same.
def test_g11_2(monkeypatch):
    # Call the route with five equal readings.
    r = _get(monkeypatch, [7.0, 7.0, 7.0, 7.0, 7.0])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that there is no kurtosis and the reason is zero variance.
    assert r.status_code == 200 and d["excess_kurtosis"] is None and d["reason_code"] == "ZERO_VARIANCE"
    # Check that the response text contains no NaN or Infinity.
    assert "NaN" not in r.text and "Infinity" not in r.text


# Start the test for guardrail 11.3, which checks the biggest z-score.
def test_g11_3(monkeypatch):
    # Call the route with sample E and read the data part.
    d = _get(monkeypatch, SAMPLE_E).json()["data"]
    # Check that the biggest z-score is present and has a value.
    assert "max_abs_z" in d and d["max_abs_z"] is not None
    # Work out the absolute z-score of every reading.
    z = np.abs((SAMPLE_E - SAMPLE_E.mean()) / SAMPLE_E.std(ddof=1))
    # Check that the reported biggest z-score matches the calculation.
    assert abs(d["max_abs_z"] - float(z.max())) < 1e-12


# Start the test for guardrail 11.4, which covers overflow and bad numbers.
def test_g11_4(monkeypatch):
    # Call the route with huge numbers whose powers are too big to store.
    r = _get(monkeypatch, [1e200, -1e200, 3e200, 2e200, -4e200])                      # squares / fourth powers overflow
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that there is no kurtosis and the reason is overflow.
    assert r.status_code == 200 and d["excess_kurtosis"] is None and d["reason_code"] == "OVERFLOW"
    # Check that the response text contains no NaN or Infinity.
    assert "NaN" not in r.text and "Infinity" not in r.text
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [2.0, 3.0, float("nan"), 4.0, 9.0, float("inf"), 5.0])
    # Check that five readings were used, two bad ones were counted and a kurtosis is given.
    assert r.json()["data"]["n"] == 5 and r.json()["meta"]["n_null"] == 2 and r.json()["data"]["excess_kurtosis"] is not None


# Start the test for guardrail 11.5, which covers judging the shape with few readings.
def test_g11_5(monkeypatch):
    # Create a random number generator with a fixed seed.
    rng = np.random.default_rng(4)
    # Call the route with 29 random readings.
    d29 = _get(monkeypatch, rng.normal(size=29)).json()["data"]
    # Call the route with 30 random readings.
    d30 = _get(monkeypatch, rng.normal(size=30)).json()["data"]
    # Check that with 29 readings there is no shape class and the hint says there are too few readings.
    assert d29["classification"] is None and d29["hint"] == "too few readings to judge shape"
    # Check that the kurtosis value is still given for 29 readings.
    assert d29["excess_kurtosis"] is not None
    # Check that with 30 readings a shape class is given and there is no hint.
    assert d30["classification"] in ("light", "normal", "heavy") and d30["hint"] is None
    # Check that both minimum counts for judging shape are 30.
    assert basic_stats.KURT_MIN_N_FOR_JUDGEMENT == basic_stats.SKEW_MIN_N_FOR_JUDGEMENT == 30
