# Say that this file tests guardrail item 8, the standard error of the mean, with one test per guardrail.
"""Guardrails item 8: Standard error of the mean. One test per guardrail: test_g8_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json
# Import logging to check log messages.
import logging

# Import numpy to build arrays of numbers.
import numpy as np
# Import pytest to run the tests.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the error that a bad configuration value raises.
from app.appconfig import AppConfigError
# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the standard error route for parameter 1.
URL = "/api/v1/parameters/1/stats/sem"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route and can change the app settings.
def _get(monkeypatch, values, cfg=None):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Check whether extra app settings were given.
    if cfg is not None:
        # If so, set them together with the good quality codes.
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], **cfg}))
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params=Q)


# Define a helper that makes readings where each value depends on the one before.
def _ar1(n=60, phi=0.8, seed=5):
    # Create a random number generator with a fixed seed so results repeat.
    rng = np.random.default_rng(seed)
    # Start with an array of zeros.
    x = np.zeros(n)
    # Loop over each position after the first.
    for i in range(1, n):
        # Make each value from the previous value times phi plus a random number.
        x[i] = phi * x[i - 1] + rng.normal()
    # Return the finished readings.
    return x


# Start the test for guardrail 8.1, which covers one reading and zero spread.
def test_g8_1(monkeypatch):
    # Call the route with a single reading.
    r = _get(monkeypatch, [2.0])
    # Check that it is a 422 error, with one found and two needed.
    assert r.status_code == 422 and r.json()["n_found"] == 1 and r.json()["n_required"] == 2
    # Call the route with four equal readings.
    r = _get(monkeypatch, [4.0, 4.0, 4.0, 4.0])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the standard error is zero and the hint says zero spread.
    assert r.status_code == 200 and d["sem"] == 0.0 and d["hint"] == "zero spread"


# Start the test for guardrail 8.2, which covers the warning about related readings.
def test_g8_2(monkeypatch):
    # Make 60 readings that depend on each other.
    x = _ar1()
    # Call the route with a low warning limit of 0.5.
    warned = _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": 0.5}).json()["data"]
    # Call the route with a very high warning limit of 0.99.
    quiet = _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": 0.99}).json()["data"]
    # Check that the first gives a warning and the second does not.
    assert warned["independence_warning"] is True and quiet["independence_warning"] is False
    # Check that both give the same standard error, equal to the standard deviation over the square root of n.
    assert warned["sem"] == quiet["sem"] == basic_stats.sample_standard_deviation(x) / np.sqrt(len(x))   # no silent inflation
    # Check that the standard deviation is the same in both.
    assert warned["s"] == quiet["s"]


# Start the test for guardrail 8.3, which covers where the warning limit comes from.
def test_g8_3(monkeypatch, caplog):
    # Make another set of dependent readings with a different seed.
    x = _ar1(seed=11)
    # Work out the lag-1 correlation of these readings.
    r1 = basic_stats.standard_error_of_the_mean(x).r1
    # Set the limit just below that correlation and read whether a warning shows.
    tight = _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": round(r1 - 0.05, 2)}).json()["data"]["independence_warning"]
    # Set the limit just above that correlation and read whether a warning shows.
    loose = _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": min(0.99, round(r1 + 0.05, 2))}).json()["data"]["independence_warning"]
    # Check that the low limit warns and the high limit does not.
    assert tight is True and loose is False                                          # the threshold comes from APP_CONFIG
    # Capture log messages at the info level for the app settings.
    with caplog.at_level(logging.INFO, logger="app.appconfig"):
        # Call the route with no limit set.
        r = _get(monkeypatch, x, {})
    # Check that it succeeded and the log says the limit was not set and the default of 0.5 was used.
    assert r.status_code == 200 and "AUTOCORR_R1_LIMIT not set" in caplog.text and "0.5" in caplog.text
    # Check that the warning matches the default limit of 0.5.
    assert r.json()["data"]["independence_warning"] is (abs(r1) > 0.5)               # documented default 0.5
    # Expect a configuration error in the next block.
    with pytest.raises(AppConfigError):                                              # a bad value is a configuration error
        # Call the route with a limit that is text, not a number.
        _get(monkeypatch, x, {"AUTOCORR_R1_LIMIT": "high"})


# Start the test for guardrail 8.4, which covers too few readings for a correlation.
def test_g8_4(monkeypatch):
    # Call the route with two readings.
    r = _get(monkeypatch, [3.0, 5.0])
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that it succeeded and the correlation is empty with the reason not assessed.
    assert r.status_code == 200 and d["r1"] is None and d["r1_reason_code"] == "AUTOCORR_NOT_ASSESSED"
    # Check that no warning is given and the standard error is 1.0.
    assert d["independence_warning"] is False and d["sem"] == 1.0
    # Check that three readings give the reason that the number of readings is too small.
    assert basic_stats.standard_error_of_the_mean([1.0, 2.0, 4.0]).r1_reason_code == "N_TOO_SMALL"


# Start the test for guardrail 8.5, which covers bad numbers in the data.
def test_g8_5(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [2.0, 4.0, float("nan"), 6.0, float("inf")])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that three readings were used, s is 2.0 and two bad ones were counted.
    assert r.status_code == 200 and d["n"] == 3 and d["s"] == 2.0 and m["n_null"] == 2
