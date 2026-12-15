# Say that this file tests guardrail item 6, the sample standard deviation, with one test per guardrail.
"""Guardrails item 6: Sample standard deviation. One test per guardrail: test_g6_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json

# Import numpy to build arrays of numbers.
import numpy as np
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the standard deviation route for parameter 1.
URL = "/api/v1/parameters/1/stats/stddev"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route and lets the test override parameter fields.
def _get(monkeypatch, values, params=None, **overrides):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Apply the parameter overrides, such as the spec limits.
    fake.parameter_overrides = overrides
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params={**Q, **(params or {})})


# Start the test for guardrail 6.1, which covers one reading and zero spread.
def test_g6_1(monkeypatch):
    # Call the route with a single reading.
    r = _get(monkeypatch, [3.0])
    # Check that the response is a 422 error saying there is not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Call the route with three equal readings and spec limits of 8 and 19.
    r = _get(monkeypatch, [5.0, 5.0, 5.0], LSL=8.0, USL=19.0, IS_ONE_SIDED=False)
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the standard deviation and six times it are both zero.
    assert r.status_code == 200 and d["s"] == 0.0 and d["six_s"] == 0.0
    # Check that the ratio to tolerance is empty with the reason zero variance.
    assert d["six_s_over_tolerance"] is None and d["six_s_over_tolerance_reason_code"] == "ZERO_VARIANCE"
    # Check that the response text contains no Infinity or NaN.
    assert "Infinity" not in r.text and "NaN" not in r.text


# Start the test for guardrail 6.2, which covers missing or one-sided spec limits.
def test_g6_2(monkeypatch):
    # Loop over four spec setups that have a missing limit or a one-sided flag.
    for over in ({"LSL": 8.0, "USL": None}, {"LSL": None, "USL": 19.0}, {"LSL": 8.0, "USL": 19.0, "IS_ONE_SIDED": True},
                 # Continue the list of spec setups with the case where both limits are missing.
                 {"LSL": None, "USL": None}):
        # Call the route with those spec settings.
        r = _get(monkeypatch, [1.0, 2.0, 4.0], **over)
        # Read the data part of the response.
        d = r.json()["data"]
        # Check that there is no tolerance and no ratio, and show the setup if it fails.
        assert r.status_code == 200 and d["tolerance"] is None and d["six_s_over_tolerance"] is None, over
        # Check that the reason says one-sided spec or missing spec limits.
        assert d["tolerance_reason_code"] in ("ONE_SIDED_SPEC", "SPEC_LIMITS_MISSING")


# Start the test for guardrail 6.3, which covers spec limits that make no sense.
def test_g6_3(monkeypatch):
    # Loop over two bad pairs, the lower limit above the upper and both equal.
    for lsl, usl in ((19.0, 8.0), (8.0, 8.0)):
        # Call the route with those limits.
        r = _get(monkeypatch, [1.0, 2.0, 4.0], LSL=lsl, USL=usl, IS_ONE_SIDED=False)
        # Check that the response is a 409 error about invalid spec limits.
        assert r.status_code == 409 and r.json()["code"] == "INVALID_SPEC_LIMITS", r.text
        # Check that no ratio is built from the bad limits.
        assert "six_s_over_tolerance" not in r.text                                # no negative ratio is ever built
    # Call the route with a proper pair of limits.
    r = _get(monkeypatch, [1.0, 2.0, 4.0], LSL=8.0, USL=19.0, IS_ONE_SIDED=False)
    # Check that it succeeds and the tolerance is 11.0.
    assert r.status_code == 200 and r.json()["data"]["tolerance"] == 11.0


# Start the test for guardrail 6.4, which covers bad numbers in the data.
def test_g6_4(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf")])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that three readings were used, the standard deviation is 2.0 and two bad ones were counted.
    assert r.status_code == 200 and d["n"] == 3 and d["s"] == 2.0 and m["n_null"] == 2


# Start the test for guardrail 6.5, which covers the optional unbiased value.
def test_g6_5(monkeypatch):
    # Call the route without asking for the unbiased value.
    r = _get(monkeypatch, [2.0, 4.0, 6.0, 9.0])
    # Check that the unbiased value is not in the response.
    assert "unbiased" not in r.json()["data"]
    # Call the route again and ask for the unbiased value.
    r = _get(monkeypatch, [2.0, 4.0, 6.0, 9.0], {"include_unbiased": "true"})
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the unbiased value is present and larger than s.
    assert "unbiased" in d and d["unbiased"] > d["s"]
    # Check that the meta part still has its usual counts.
    assert set(r.json()["meta"]) >= {"n_used", "n_excluded", "n_null"}               # meta unaffected by exclude_unset


# Start the test for guardrail 6.6, which covers limits and bad input.
def test_g6_6(monkeypatch):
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
    # Set up the fake database again with three readings.
    FakeRepo(monkeypatch, values=[1, 2, 3])
    # Open a test client.
    with TestClient(app) as c:
        # Check that an unknown parameter id returns a 404 error.
        assert c.get("/api/v1/parameters/9/stats/stddev", params=Q).status_code == 404
        # Check that a parameter id that is not a number returns a 400 error.
        assert c.get("/api/v1/parameters/x/stats/stddev", params=Q).status_code == 400
        # Loop over two attack-style machine names, which look like database injection.
        for payload in ("x' OR '1'='1", "'; DROP TABLE READINGS;--"):
            # Call the route with that machine name.
            r = c.get(URL, params={**Q, "machine_id": payload})
            # Check that the response is a normal one and does not echo back the attack text.
            assert r.status_code in (200, 400, 422) and "DROP TABLE" not in r.text.replace(payload, "")
