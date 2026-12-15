# Say that this file tests guardrail item 19, the confidence interval for the mean, one test per guardrail.
"""Guardrails item 19: Confidence interval for the mean. One test per guardrail: test_g19_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json

# Import numpy to build arrays of numbers.
import numpy as np
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the mean confidence interval route for parameter 1.
URL = "/api/v1/parameters/1/stats/mean-ci"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route and lets the test change parameters and settings.
def _get(monkeypatch, values, params=None, cfg=None, **overrides):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Apply the parameter overrides, such as the target.
    fake.parameter_overrides = overrides
    # Check whether extra app settings were given.
    if cfg is not None:
        # If so, set them together with the good quality codes.
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], **cfg}))
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params={**Q, **(params or {})})


# Start the test for guardrail 19.1, which covers bad confidence values.
def test_g19_1(monkeypatch):
    # Loop over seven bad confidence values.
    for bad in ("0", "1", "-0.5", "nan", "abc", "1.5", "inf"):
        # Call the route with that confidence.
        r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], {"confidence": bad})
        # Check that it is a 400 invalid-input error, and show the details if not.
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", (bad, r.status_code, r.text)
    # Call the route with a confidence of 95, written as a percentage.
    r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], {"confidence": "95"})
    # Check that the error tells the user to use 0.95 instead of a percentage.
    assert r.status_code == 400 and "0.95" in r.json()["detail"] and "percentage" in r.json()["detail"]
    # Check that a confidence of 0.99 works.
    assert _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], {"confidence": "0.99"}).status_code == 200


# Start the test for guardrail 19.2, which covers one reading and zero spread.
def test_g19_2(monkeypatch):
    # Call the route with a single reading.
    r = _get(monkeypatch, [3.0])
    # Check that it is a 422 error saying not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Call the route with four equal readings and read the data part.
    d = _get(monkeypatch, [5.0, 5.0, 5.0, 5.0]).json()["data"]
    # Check that the lower, upper and mean are all 5.0 and the width is zero.
    assert d["lower"] == d["upper"] == d["mean"] == 5.0 and d["half_width"] == 0.0
    # Check that the note explains that zero spread gives zero width.
    assert d["note"] == "zero spread: the interval has zero width"


# Start the test for guardrail 19.3, which checks that related readings do not widen the interval.
def test_g19_3(monkeypatch):
    # Create a random number generator with a fixed seed.
    rng = np.random.default_rng(5)
    # Start with 60 zeros.
    x = np.zeros(60)
    # Loop over each position after the first.
    for i in range(1, 60):
        # Make each value depend on the previous one plus a random number.
        x[i] = 0.8 * x[i - 1] + rng.normal()
    # Call the route with a low warning limit of 0.5.
    a = _get(monkeypatch, x, cfg={"AUTOCORR_R1_LIMIT": 0.5}).json()["data"]
    # Call the route with a very high warning limit of 0.99.
    b = _get(monkeypatch, x, cfg={"AUTOCORR_R1_LIMIT": 0.99}).json()["data"]
    # Check that the first warns and the second does not.
    assert a["independence_warning"] is True and b["independence_warning"] is False
    # Check that the interval is exactly the same in both, so it is never widened.
    assert (a["lower"], a["upper"], a["half_width"]) == (b["lower"], b["upper"], b["half_width"])   # never widened


# Start the test for guardrail 19.4, which covers the target.
def test_g19_4(monkeypatch):
    # Call the route with no target.
    d = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], TARGET=None).json()["data"]
    # Check that no target is given and no inside flag is given.
    assert d["target"] is None and d["target_inside"] is None
    # Call the route with a target of 2.5.
    d = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], TARGET=2.5).json()["data"]
    # Check that the target is reported as inside the interval.
    assert d["target_inside"] is True


# Start the test for guardrail 19.5, which covers a quantile that cannot be worked out.
def test_g19_5(monkeypatch):
    # Import scipy's statistics module here.
    from scipy import stats
    # Replace the t quantile function with one that returns not-a-number.
    monkeypatch.setattr(stats.t, "ppf", lambda *a, **k: float("nan"))
    # Call the pure function with three readings.
    r = basic_stats.confidence_interval_for_the_mean([1.0, 2.0, 4.0])
    # Check that there is no interval and the reason says the quantile is undefined.
    assert r.lower is None and r.upper is None and r.t_crit is None and r.reason_code == "QUANTILE_UNDEFINED"
    # Call the route with the same readings.
    resp = _get(monkeypatch, [1.0, 2.0, 4.0])
    # Check that it still succeeded and the text has no NaN or Infinity.
    assert resp.status_code == 200 and "NaN" not in resp.text and "Infinity" not in resp.text
    # Check that the route also reports the undefined quantile reason and no lower limit.
    assert resp.json()["data"]["reason_code"] == "QUANTILE_UNDEFINED" and resp.json()["data"]["lower"] is None
