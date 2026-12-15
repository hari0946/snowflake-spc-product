# Say that this file tests guardrail item 53, the run chart.
"""Guardrails item 53: Run chart. One test per guardrail: test_g53_<n>."""
# Import numpy to work with numbers.
import numpy as np
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the insufficient-data error type.
from app.errors import InsufficientData
# Import the FastAPI app that is under test.
from app.main import app
# Import the exact-test limit and the run chart function.
from app.spc.charts_variables import RUN_EXACT_MAX_N, run_chart
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the run chart route for parameter 1.
URL = "/api/v1/parameters/1/run-chart"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the run chart route with the given readings.
def _get(monkeypatch, values):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request and return the response.
        return c.get(URL, params=Q)


# Start the test for guardrail 53.1, which covers all readings equal.
def test_g53_1(monkeypatch):
    # Build the run chart for 25 equal readings.
    r = run_chart([5.0] * 25)
    # Check that there are no runs, no verdict and the reason says all are equal.
    assert r.runs == 0 and r.verdict is None and r.verdict_reason_code == "ALL_EQUAL" and r.n_on_median == 25
    # Call the route with 25 equal readings.
    resp = _get(monkeypatch, [5.0] * 25)
    # Check that the route gives the same no-verdict result.
    assert resp.status_code == 200 and resp.json()["data"]["verdict"] is None and resp.json()["data"]["verdict_reason_code"] == "ALL_EQUAL"


# Start the test for guardrail 53.2, which covers readings all on one side.
def test_g53_2():
    # Build the run chart where every reading off the median is above it.
    r = run_chart([5.0] * 12 + [6.0] * 12 + [5.0] * 4 + [5.0, 5.0])          # median 5: every off-median reading is above it
    # Check that nothing is below, no verdict is given and the reason says one-sided.
    assert r.n_below == 0 and r.n_above > 1 and r.verdict is None and r.verdict_reason_code == "ONE_SIDED" and r.p_value is None


# Start the test for guardrail 53.3, which covers too few readings.
def test_g53_3():
    # Make 19 readings.
    x = [10.0 + (i % 5) * 0.3 for i in range(19)]
    # Build the run chart.
    r = run_chart(x)
    # Check that there is no verdict because of too few readings, but the statistics are shown.
    assert r.verdict is None and r.verdict_reason_code == "TOO_FEW_READINGS" and r.runs > 0 and r.expected_runs > 0 and r.p_value is not None   # statistics are shown
    # Check that 20 readings give a verdict.
    assert run_chart(x + [10.5]).verdict_reason_code is None


# Start the test for guardrail 53.4, which covers the exact and approximate tests.
def test_g53_4():
    # Check that the exact test is used up to 20 readings on each side.
    assert RUN_EXACT_MAX_N == 20
    # Build the run chart with 20 above and 20 below.
    exact = run_chart(([1.0, 2.0] * 20))                                           # n1 = n2 = 20: exact
    # Check that the counts are right and the exact method was used.
    assert exact.n_above == exact.n_below == 20 and exact.p_method == "exact"
    # Build the run chart with 21 above and 21 below.
    big = run_chart([1.0, 2.0] * 20 + [1.0, 2.0])                                  # n1 = n2 = 21: the normal approximation takes over
    # Check that the normal approximation was used.
    assert big.n_above == big.n_below == 21 and big.p_method == "normal"
    # Build the run chart with 61 random readings.
    rnd = run_chart(list(np.random.default_rng(2).normal(size=61)))                # 30 above, 30 below the median, one on it
    # Check that 30 are above, 30 below and the normal approximation was used.
    assert rnd.n_above == rnd.n_below == 30 and rnd.p_method == "normal"
    # Check that the p-value is a probability between 0 and 1.
    assert exact.p_value == pytest.approx(exact.p_value) and 0.0 <= exact.p_value <= 1.0


# Start the test for guardrail 53.5, which covers too few readings off the median.
def test_g53_5(monkeypatch):
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Try to build the chart where only one reading is off the median.
        run_chart([5.0, 5.0, 5.0, 6.0, 5.0])                                       # exactly one reading off the median
    # Check that it is a 422 error.
    assert e.value.status_code == 422
    # Call the route with the same kind of data.
    r = _get(monkeypatch, [5.0] * 4 + [6.0])
    # Check that the route gives a 422 error saying not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Check that a small mixed set gives a result or a too-few-readings reason.
    assert run_chart([5.0, 5.0, 6.0, 4.0, 5.0]).verdict_reason_code in ("TOO_FEW_READINGS", None)


# Start the test for guardrail 53.6, which covers bad numbers in the data.
def test_g53_6(monkeypatch):
    # Make readings that include not-a-number and infinite values.
    vals = [10.0, 11.0, float("nan"), 12.0, float("inf")] + [10.0 + (i % 3) for i in range(30)]
    # Call the route with those readings.
    r = _get(monkeypatch, vals)
    # Read the response.
    d = r.json()
    # Check that two bad readings were counted and the z value is a real number.
    assert r.status_code == 200 and d["meta"]["n_null"] == 2 and d["data"]["z"] is not None and np.isfinite(d["data"]["z"])
