# Say that this file tests guardrail item 9, the coefficient of variation, one test per guardrail.
"""Guardrails item 9: Coefficient of variation. One test per guardrail: test_g9_<n>."""
# Import numpy to compare decimal numbers safely.
import numpy as np
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the coefficient of variation route for parameter 1.
URL = "/api/v1/parameters/1/stats/cv"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route and lets the test override parameter fields.
def _get(monkeypatch, values, **overrides):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Apply the parameter overrides, such as the unit of measure.
    fake.parameter_overrides = overrides
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params=Q)


# Start the test for guardrail 9.1, which covers a mean that is almost zero.
def test_g9_1(monkeypatch):
    # Loop over two tiny mean values.
    for mean in (1e-12, 1e-15):
        # Build three readings centred on that tiny mean.
        vals = [mean - 1e-3 * mean, mean, mean + 1e-3 * mean]
        # Call the route and read the data part of the response.
        d = _get(monkeypatch, vals).json()["data"]
        # Check that no coefficient is given and the reason is that the mean is near zero.
        assert d["cv"] is None and d["cv_pct"] is None and d["reason_code"] == "MEAN_NEAR_ZERO", mean
    # Call the pure function with readings close to zero.
    r = basic_stats.coefficient_of_variation([0.9e-12, 1e-12, 0.95e-12])
    # Check that it also gives no coefficient and the same reason.
    assert r.cv is None and r.reason_code == "MEAN_NEAR_ZERO"


# Start the test for guardrail 9.2, which covers units that have no true zero, such as temperature.
def test_g9_2(monkeypatch):
    # interval-scale units: blocked with a reason, never a number (the contract names the code NOT_RATIO_SCALE)
    # Loop over several temperature unit names.
    for uom in ("degC", "°C", "degF", "°F", "celsius"):
        # Call the route with that unit and read the data part of the response.
        d = _get(monkeypatch, [20.0, 21.0, 22.0], UOM=uom).json()["data"]
        # Check that no coefficient is given and the reason says it is not a ratio scale.
        assert d["cv"] is None and d["cv_pct"] is None and d["reason_code"] == "NOT_RATIO_SCALE", uom


# Start the test for guardrail 9.3, which covers data that is not positive.
def test_g9_3(monkeypatch):
    # Call the route with all negative readings in millimetres.
    d = _get(monkeypatch, [-5.0, -4.0, -6.0, -5.5], UOM="mm").json()["data"]       # deviation from nominal: negative by design
    # Check that no coefficient is given and the reason says the data is not positive.
    assert d["cv"] is None and d["reason_code"] == "NON_POSITIVE_DATA"
    # Call the route with some negative readings.
    d = _get(monkeypatch, [-1.0, 4.0, 6.0, 9.0], UOM="mm").json()["data"]
    # Check that the reason is again that the data is not positive.
    assert d["reason_code"] == "NON_POSITIVE_DATA"


# Start the test for guardrail 9.4, which covers one reading and zero spread.
def test_g9_4(monkeypatch):
    # Call the route with a single reading.
    r = _get(monkeypatch, [3.0])
    # Check that it is a 422 error saying there is not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Call the route with three equal readings.
    d = _get(monkeypatch, [4.0, 4.0, 4.0], UOM="mm").json()["data"]
    # Check that the coefficient is zero and there is no reason.
    assert d["cv"] == 0.0 and d["cv_pct"] == 0.0 and d["reason_code"] is None


# Start the test for guardrail 9.5, which covers an unknown unit.
def test_g9_5(monkeypatch):
    # Loop over a missing unit and an empty unit.
    for uom in (None, ""):
        # Call the route with that unit.
        r = _get(monkeypatch, [4.0, 5.0, 6.0], UOM=uom)
        # Read the data part of the response.
        d = r.json()["data"]
        # Check that it succeeded, the hint says the scale type is unknown and a coefficient is still given.
        assert r.status_code == 200 and d["hint"] == "scale type unknown" and d["cv"] is not None
    # Check that a known unit of millimetres gives no hint.
    assert _get(monkeypatch, [4.0, 5.0, 6.0], UOM="mm").json()["data"]["hint"] is None


# Start the test for guardrail 9.6, which covers bad numbers in the data.
def test_g9_6(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [4.0, float("nan"), 5.0, float("inf"), 6.0], UOM="mm")
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that three readings were used and two bad ones were counted.
    assert r.status_code == 200 and d["n"] == 3 and m["n_null"] == 2
    # Check that the coefficient is 1 over 5.
    assert np.isclose(d["cv"], 1.0 / 5.0)
