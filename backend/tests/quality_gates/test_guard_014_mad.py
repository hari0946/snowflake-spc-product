# Say that this file tests guardrail item 14, the median absolute deviation, one test per guardrail.
"""Guardrails item 14: Median absolute deviation. One test per guardrail: test_g14_<n>."""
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

# Store the address of the MAD route for parameter 1.
URL = "/api/v1/parameters/1/stats/mad"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
# Store a sample where more than half of the readings equal the median, so the MAD is zero.
MAD0 = [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 12.0]       # more than half equal the median


# Define a helper that calls the MAD route with the given readings.
def _get(monkeypatch, values):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params=Q)


# Start the test for guardrail 14.1, which covers too few readings.
def test_g14_1(monkeypatch):
    # Loop over an empty list and a list of three readings.
    for vals in ([], [1.0, 2.0, 3.0]):
        # Call the route with that list.
        r = _get(monkeypatch, vals)
        # Check that it is a 422 error saying not enough data, with four readings needed.
        assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA" and r.json()["n_required"] == 4
    # Check that four readings are enough.
    assert _get(monkeypatch, [1.0, 2.0, 3.0, 9.0]).status_code == 200


# Start the test for guardrail 14.2, which covers a MAD of zero.
def test_g14_2(monkeypatch):
    # Call the route with the zero-MAD sample and read the data part.
    d = _get(monkeypatch, MAD0).json()["data"]
    # Check that the MAD and the robust sigma are both zero.
    assert d["mad"] == 0.0 and d["robust_sigma"] == 0.0
    # Check that no ratio is given and the reason says the MAD is zero.
    assert d["ratio_s_to_robust"] is None and d["reason_code"] == "MAD_ZERO"
    # the modified z-score switches to the mean-absolute-deviation form: no division by zero, no NaN
    # Run the modified z-score on the same sample.
    r = dc.modified_z_score(MAD0, 3.5)
    # Check that it switched to the mean absolute deviation instead of dividing by zero.
    assert r["mad"] == 0.0 and r["scale_used"] == "mean_ad"
    # Check that all scores are real numbers and one point is flagged.
    assert all(np.isfinite(p["m"]) for p in r["points"]) and r["n_flagged"] == 1
    # Check that the last point is the flagged one.
    assert [p["flagged"] for p in r["points"]][-1] is True
    # Run it on twelve equal values, where both scales are zero.
    r = dc.modified_z_score([5.0] * 12, 3.5)                                      # both scales zero: no scores at all, no crash
    # Check that no scores are given and no scale was used, without a crash.
    assert r["points"] == [] and r["scale_used"] is None


# Start the test for guardrail 14.3, which checks the maths with an even number of readings.
def test_g14_3():
    # Create four readings, so the medians are midpoints.
    x = [1.0, 2.0, 4.0, 10.0]                                                    # even n: medians are midpoints
    # Get the MAD from the pure function.
    r = basic_stats.median_absolute_deviation_mad(x)
    # Check that the median is 3.0.
    assert r.median == 3.0                                                       # (2 + 4) / 2
    # Check that the MAD is 1.5.
    assert r.mad == 1.5                                                          # |dev| = 2, 1, 1, 7 -> sorted 1, 1, 2, 7 -> (1 + 2) / 2
    # Check that the robust sigma is 1.5 times the standard conversion constant.
    assert abs(r.robust_sigma - 1.5 * basic_stats.MAD_TO_SIGMA) < 1e-12


# Start the test for guardrail 14.4, which covers bad numbers in the data.
def test_g14_4(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 4.0, 10.0, float("inf")])
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that four readings were used, the median is 3.0, the MAD is 1.5 and two bad ones were counted.
    assert r.status_code == 200 and d["n"] == 4 and d["median"] == 3.0 and d["mad"] == 1.5 and m["n_null"] == 2
