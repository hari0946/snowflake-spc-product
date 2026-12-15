# Say that this file tests guardrail item 20, the confidence interval for the standard deviation.
"""Guardrails item 20: Confidence interval for the standard deviation. One test per guardrail: test_g20_<n>."""
# Import numpy to build arrays of numbers.
import numpy as np
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient
# Import scipy statistics so a test can replace one of its functions.
from scipy import stats

# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the shared test sample E.
from tests.fixtures import SAMPLE_E

# Store the address of the sigma confidence interval route for parameter 1.
URL = "/api/v1/parameters/1/stats/sigma-ci"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route with the given readings and extra query values.
def _get(monkeypatch, values, params=None):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params={**Q, **(params or {})})


# Start the test for guardrail 20.1, which covers one reading and zero spread.
def test_g20_1(monkeypatch):
    # Call the route with a single reading.
    r = _get(monkeypatch, [2.0])
    # Check that it is a 422 error saying not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Call the route with four equal readings.
    r = _get(monkeypatch, [3.0, 3.0, 3.0, 3.0])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that both ends of the interval are zero and the reason is zero variance.
    assert r.status_code == 200 and d["lower"] == 0.0 and d["upper"] == 0.0 and d["reason_code"] == "ZERO_VARIANCE"
    # Check that the note mentions zero variance and the text has no Infinity or NaN.
    assert "zero variance" in d["note"] and "Infinity" not in r.text and "NaN" not in r.text


# Start the test for guardrail 20.2, which covers bad confidence values.
def test_g20_2(monkeypatch):
    # Loop over six bad confidence values.
    for bad in ("0", "1", "-1", "nan", "abc", "95"):
        # Call the route with that confidence.
        r = _get(monkeypatch, [1.0, 2.0, 4.0, 8.0], {"confidence": bad})
        # Check that it is a 400 invalid-input error, and show the value if not.
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad
    # Check that a confidence of 0.9 works.
    assert _get(monkeypatch, [1.0, 2.0, 4.0, 8.0], {"confidence": "0.9"}).status_code == 200


# Start the test for guardrail 20.3, which covers the normality warning.
def test_g20_3(monkeypatch):
    # Call the route with sample E and read the data part.
    d = _get(monkeypatch, SAMPLE_E).json()["data"]
    # Check that the warning is on, because the outlier makes the sample skewed.
    assert d["normality_warning"] is True                                            # the outlier of 20 makes Sample E skewed
    # Call the route with 40 readings that look normal.
    d = _get(monkeypatch, np.random.default_rng(3).normal(10, 1, 40)).json()["data"]
    # Check that the warning is off.
    assert d["normality_warning"] is False


# Start the test for guardrail 20.4, which covers extreme cases of the maths.
def test_g20_4(monkeypatch):
    # Ask for a confidence just below 1 with two readings, where the numbers get extreme.
    r = basic_stats.confidence_interval_for_the_standard_deviation([1.0, 2.0], confidence=1 - 1e-16)       # df = 1, alpha tiny
    # Check that the upper limit is either missing or a real number.
    assert r.upper is None or np.isfinite(r.upper)
    # Replace the chi-square function with one that returns zero for low quantiles.
    monkeypatch.setattr(stats.chi2, "ppf", lambda q, df: 0.0 if q < 0.5 else 3.0)                          # underflow to 0
    # Ask for the interval again with two readings.
    r = basic_stats.confidence_interval_for_the_standard_deviation([1.0, 2.0])
    # Check that there is no upper limit, the reason says the quantile is undefined and there is no ratio.
    assert r.upper is None and r.reason_code == "QUANTILE_UNDEFINED" and r.upper_over_lower is None
    # Call the route with two readings.
    resp = _get(monkeypatch, [1.0, 2.0])
    # Check that it succeeded, has no Infinity and the upper limit is empty.
    assert resp.status_code == 200 and "Infinity" not in resp.text and resp.json()["data"]["upper"] is None


# Start the test for guardrail 20.5, which covers bad numbers in the data.
def test_g20_5(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf"), 9.0])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that four readings were used, two bad ones were counted and the lower limit is a real number.
    assert r.status_code == 200 and d["n"] == 4 and m["n_null"] == 2 and np.isfinite(d["lower"])
