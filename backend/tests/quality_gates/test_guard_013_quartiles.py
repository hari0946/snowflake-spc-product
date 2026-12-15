# Say that this file tests guardrail item 13, the quartiles and IQR, one test per guardrail.
"""Guardrails item 13: Quartiles and IQR. One test per guardrail: test_g13_<n>."""
# Import numpy to check numbers.
import numpy as np
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions and the distribution checks.
from app.spc import basic_stats, distribution_checks as dc
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the quartiles route for parameter 1.
URL = "/api/v1/parameters/1/stats/quartiles"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
# Store a sample where the middle half of the readings are all the same, so the IQR is zero.
ZERO_IQR = [7.0, 7.0, 7.0, 7.0, 7.0, 7.0, 1.0, 9.0]


# Define a helper that calls the quartiles route with the given readings.
def _get(monkeypatch, values):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params=Q)


# Start the test for guardrail 13.1, which covers too few readings.
def test_g13_1(monkeypatch):
    # Loop over three lists that are too short.
    for vals in ([], [1.0], [1.0, 2.0, 3.0]):
        # Call the route with that list.
        r = _get(monkeypatch, vals)
        # Check that it is a 422 error saying not enough data, with four readings needed.
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 4, vals
    # Check that exactly four readings are enough.
    assert _get(monkeypatch, [1.0, 2.0, 3.0, 4.0]).status_code == 200


# Start the test for guardrail 13.2, which covers an IQR of zero.
def test_g13_2(monkeypatch):
    # Call the route with the zero-IQR sample and read the data part.
    d = _get(monkeypatch, ZERO_IQR).json()["data"]
    # Check that the IQR is zero and flagged as zero.
    assert d["iqr"] == 0.0 and d["iqr_zero"] is True
    # Check that a normal sample is not flagged.
    assert _get(monkeypatch, [1.0, 2.0, 3.0, 4.0]).json()["data"]["iqr_zero"] is False
    # the box-plot fence and the bin-width function fall back instead of dividing by the IQR
    # Work out the box-plot fences for the zero-IQR sample.
    fences = dc.box_plot_fences(ZERO_IQR)
    # Check that the spread is marked too small, no fence is given and there are no outliers.
    assert fences["spread_too_small"] is True and fences["lower_fence"] is None and fences["outliers"] == []
    # Work out the histogram bins for the same sample.
    h = dc.histogram_bins(ZERO_IQR, bins="auto")
    # Check that the histogram still works and gives real numbers.
    assert h is not None and np.isfinite(sum(h["counts"])) if "counts" in h else h is not None


# Start the test for guardrail 13.3, which covers the robust sigma.
def test_g13_3(monkeypatch):
    # Call the route with the zero-IQR sample and read the data part.
    d = _get(monkeypatch, ZERO_IQR).json()["data"]
    # Check that there is no robust sigma and the reason is that the IQR is zero.
    assert d["robust_sigma_iqr"] is None and d["robust_sigma_reason_code"] == "IQR_ZERO"
    # Call the route with six normal readings.
    d = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).json()["data"]
    # Check that there is no reason and the robust sigma equals the IQR divided by 1.349.
    assert d["robust_sigma_reason_code"] is None and abs(d["robust_sigma_iqr"] - d["iqr"] / 1.349) < 1e-12
    # Check that the pure function also gives no robust sigma for equal readings.
    assert basic_stats.quartiles_and_iqr([5, 5, 5, 5]).robust_sigma_iqr is None


# Start the test for guardrail 13.4, which covers bad numbers in the data.
def test_g13_4(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 3.0, float("inf"), 4.0, 5.0])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that five readings were used, the median is 3.0 and two bad ones were counted.
    assert r.status_code == 200 and d["n"] == 5 and d["median"] == 3.0 and m["n_null"] == 2
