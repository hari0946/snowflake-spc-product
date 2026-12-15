# Say that this file tests guardrail item 17, the pooled standard deviation, one test per guardrail.
"""Guardrails item 17: Pooled standard deviation. One test per guardrail: test_g17_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient
# Import the log-gamma function from scipy to compute exact constants.
from scipy.special import gammaln

# Import the error raised when there is not enough data.
from app.errors import InsufficientData
# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the function that estimates sigma in different ways.
from app.spc.sigma import estimate_sigma
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the pooled sigma route for parameter 1.
URL = "/api/v1/parameters/1/sigma/pooled"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the route with readings and a subgroup size.
def _get(monkeypatch, values, size):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Send the request with the subgroup size and return the response.
        return c.get(URL, params={**Q, "subgroup_size": size})


# Start the test for guardrail 17.1, which covers subgroups of size one.
def test_g17_1():
    # Create four subgroups where two have only one reading.
    groups = [[1.0, 2.0, 3.0], [5.0], [4.0, 6.0], [9.0]]                            # sizes 3, 1, 2, 1
    # Get the pooled standard deviation from the pure function.
    r = basic_stats.pooled_standard_deviation(groups)
    # Check that two groups were used, two were skipped and there are three degrees of freedom.
    assert r.k == 2 and r.n_subgroups_skipped == 2 and r.df == 3
    # Work out the expected value by hand from the two usable variances.
    expected = np.sqrt((2 * 1.0 + 1 * 2.0) / 3)                                     # s1^2 = 1, s3^2 = 2
    # Check that the result matches the expected value.
    assert r.s_pooled == pytest.approx(expected, rel=1e-12)


# Start the test for guardrail 17.2, which covers too little data.
def test_g17_2(monkeypatch):
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Call the function where every subgroup has one reading.
        basic_stats.pooled_standard_deviation([[1.0], [2.0], [3.0]])
    # Check that one reading was found and two were needed.
    assert e.value.extra["n_found"] == 1 and e.value.extra["n_required"] == 2
    # Call the route with subgroups of size one.
    r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0], 1)
    # Check that it is a 422 error saying not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"


# Start the test for guardrail 17.3, which covers equal readings in each subgroup.
def test_g17_3(monkeypatch):
    # Call the function with subgroups where every reading is equal.
    r = basic_stats.pooled_standard_deviation([[4.0, 4.0, 4.0], [7.0, 7.0], [9.0, 9.0, 9.0, 9.0]])
    # Check that the pooled value and sigma are zero and the reason is zero variance.
    assert r.s_pooled == 0.0 and r.sigma_unbiased == 0.0 and r.reason_code == "ZERO_VARIANCE"
    # Call the route with the same kind of data and read the data part.
    d = _get(monkeypatch, [4.0, 4.0, 4.0, 7.0, 7.0, 7.0], 3).json()["data"]
    # Check that the route also gives zero and the same reason.
    assert d["s_pooled"] == 0.0 and d["sigma_unbiased"] == 0.0 and d["reason_code"] == "ZERO_VARIANCE"
    # Check that the sigma estimator gives zero and does not divide by zero.
    assert estimate_sigma([[4.0, 4.0, 4.0], [7.0, 7.0, 7.0]], "pooled") == 0.0       # the dependent estimator: 0.0, no division error
    # Check that normal data gives no reason.
    assert basic_stats.pooled_standard_deviation([[1.0, 2.0], [2.0, 4.0]]).reason_code is None


# Start the test for guardrail 17.4, which covers many degrees of freedom.
def test_g17_4():
    # Create a random number generator with a fixed seed.
    rng = np.random.default_rng(8)
    # Create 5000 subgroups of two readings.
    groups = [rng.normal(size=2) for _ in range(5000)]                              # nu = 5,000
    # Get the pooled standard deviation.
    r = basic_stats.pooled_standard_deviation(groups)
    # Check that there are 5000 degrees of freedom.
    assert r.df == 5000
    # Set the number of readings used for the exact constant.
    n = 5001
    # Work out the exact c4 constant using the log-gamma function.
    exact = np.sqrt(2.0 / (n - 1)) * np.exp(gammaln(n / 2) - gammaln((n - 1) / 2))
    # Check that the function's c4 matches the exact value and is just below 1.
    assert r.c4 == pytest.approx(float(exact), abs=1e-10) and 0.9999 < r.c4 < 1.0
    # Check that the unbiased sigma equals the pooled value divided by c4.
    assert r.sigma_unbiased == pytest.approx(r.s_pooled / r.c4, rel=1e-12)
    # Create 40,000 subgroups of three readings, which gives 80,000 degrees of freedom.
    big = [rng.normal(size=3) for _ in range(40000)]                                # nu = 80,000: still no KeyError
    # Check that the constant is still found without an error and is just below 1.
    assert 0.99999 < basic_stats.pooled_standard_deviation(big).c4 < 1.0


# Start the test for guardrail 17.5, which covers bad numbers in the data.
def test_g17_5(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values, in groups of two.
    r = _get(monkeypatch, [1.0, 3.0, float("nan"), 5.0, 9.0, float("inf"), 4.0, 6.0], 2)
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that two bad ones were counted, the pooled value is real and three groups were used.
    assert r.status_code == 200 and m["n_null"] == 2 and np.isfinite(d["s_pooled"]) and d["k"] == 3
