# Say that this file tests guardrail item 22, the prediction interval.
"""Guardrails item 22: Prediction interval. One test per guardrail: test_g22_<n>."""
# Import numpy to build arrays of numbers.
import numpy as np
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient
# Import scipy statistics so a test can replace one of its functions.
from scipy import stats

# Import the FastAPI app that is under test.
from app.main import app
# Import the response model for the prediction interval.
from app.models.basic_stats import PredOut
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the shared test sample E.
from tests.fixtures import SAMPLE_E
# Import the chart client helper from another test file.
from tests.test_logic_routes import client as chart_client

# Store the address of the prediction interval route for parameter 1.
URL = "/api/v1/parameters/1/stats/prediction-interval"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route and lets the test override parameter fields.
def _get(monkeypatch, values, params=None, **overrides):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Apply the parameter overrides.
    fake.parameter_overrides = overrides
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params={**Q, **(params or {})})


# Start the test for guardrail 22.1, which covers one reading and zero spread.
def test_g22_1(monkeypatch):
    # Call the route with a single reading.
    r = _get(monkeypatch, [4.0])
    # Check that it is a 422 error saying not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Call the route with four equal readings and read the data part.
    d = _get(monkeypatch, [6.0, 6.0, 6.0, 6.0]).json()["data"]
    # Check that both ends equal the reading and the width is zero.
    assert d["lower"] == d["upper"] == 6.0 and d["half_width"] == 0.0


# Start the test for guardrail 22.2, which covers bad confidence values.
def test_g22_2(monkeypatch):
    # Loop over seven bad confidence values.
    for bad in ("0", "1", "-0.2", "1.5", "nan", "abc", "95"):
        # Call the route with that confidence.
        r = _get(monkeypatch, [1.0, 2.0, 3.0], {"confidence": bad})
        # Check that it is a 400 invalid-input error, and show the value if not.
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", bad
    # Check that a confidence of 0.9 works.
    assert _get(monkeypatch, [1.0, 2.0, 3.0], {"confidence": "0.9"}).status_code == 200


# Start the test for guardrail 22.3, which covers the normality warning.
def test_g22_3(monkeypatch):
    # Check that sample E turns the warning on.
    assert _get(monkeypatch, SAMPLE_E).json()["data"]["normality_warning"] is True
    # Check that 30 normal-looking readings keep the warning off.
    assert _get(monkeypatch, np.random.default_rng(2).normal(10, 1, 30)).json()["data"]["normality_warning"] is False


# Start the test for guardrail 22.4, which checks the label and the fields.
def test_g22_4(monkeypatch):
    # Call the route and read the data part.
    d = _get(monkeypatch, [1.0, 2.0, 4.0, 3.0]).json()["data"]
    # Check that the label says single future observation.
    assert d["label"] == "single future observation"
    # Collect the field names of the response model.
    names = set(PredOut.model_fields)
    # List field names that belong to a tolerance interval, not a prediction interval.
    forbidden = {"coverage", "proportion", "proportion_covered", "k", "k_howe", "k_exact", "k_method", "percent", "percentage",
                 # Continue the list of forbidden field names.
                 "population", "share", "tolerance", "tolerance_interval", "p", "gamma"}
    # Check that none of those names are in the response model.
    assert names.isdisjoint(forbidden), names & forbidden
    # Check that no field mentions tolerance, coverage or proportion and the response has exactly the model's fields.
    assert not any("toler" in n or "coverage" in n or "proportion" in n for n in names) and set(d) == names


# Start the test for guardrail 22.5, which covers the stability check.
def test_g22_5(monkeypatch):
    # no chart covering the window: the band is not shown as a forecast
    # Call the route with no chart and read the data part.
    d = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0]).json()["data"]
    # Check that stability is not confirmed and the gate says unknown.
    assert d["stability_result"]["stability_ok"] is False and d["stability_gate"] == "unknown"
    # a trending series on a chart with frozen limits: unstable, and the result says so
    # Import the query values for the chart tests.
    from tests.test_logic_routes import QE
    # Make 25 readings that go steadily upward.
    trending = [10.0 + 0.5 * i for i in range(25)]
    # Build a client with a chart and the trending readings.
    fake, c = chart_client(monkeypatch, trending)
    # Clear any parameter overrides.
    fake.parameter_overrides = {}
    # Open the client.
    with c:
        # Call the route over a wide time range.
        r = c.get(URL, params={**Q, "to": "2027-12-31T00:00:00Z"})
    # Check that the request succeeded.
    assert r.status_code == 200, r.text
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the stability result is unstable or unknown.
    assert d["stability_result"]["stability"] in ("unstable", "unknown")
    # Check that stability is not ok and the capability flag says not predictive.
    assert d["stability_result"]["stability_ok"] is False and d["stability_result"]["capability_flag"] == "not_predictive"
    # Check that the gate matches the stability result.
    assert d["stability_gate"] == d["stability_result"]["stability"]


# Start the test for guardrail 22.6, which covers a quantile that cannot be worked out.
def test_g22_6(monkeypatch):
    # Replace the t quantile function with one that returns infinity.
    monkeypatch.setattr(stats.t, "ppf", lambda *a, **k: float("inf"))
    # Call the pure function with three readings.
    r = basic_stats.prediction_interval([1.0, 2.0, 4.0])
    # Check that no interval is given and the reason says the quantile is undefined.
    assert r.lower is None and r.upper is None and r.half_width is None and r.reason_code == "QUANTILE_UNDEFINED"
    # Call the route with the same readings.
    resp = _get(monkeypatch, [1.0, 2.0, 4.0])
    # Check that it succeeded and the text has no Infinity or NaN.
    assert resp.status_code == 200 and "Infinity" not in resp.text and "NaN" not in resp.text
    # Check that the route also gives the undefined quantile reason.
    assert resp.json()["data"]["reason_code"] == "QUANTILE_UNDEFINED"
