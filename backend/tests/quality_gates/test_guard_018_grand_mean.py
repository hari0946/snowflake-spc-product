# Say that this file tests guardrail item 18, the weighted grand mean, one test per guardrail.
"""Guardrails item 18: Weighted grand mean. One test per guardrail: test_g18_<n>."""
# Import numpy to check numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types that the grand mean code can raise.
from app.errors import InsufficientData, InvalidInput
# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import sample B and the helper that builds a frozen chart series from another test file.
from tests.test_xbar_r import SAMPLE_B, frozen_series

# Store the address of the grand mean route for parameter 1.
URL = "/api/v1/parameters/1/stats/grand-mean"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Start the test for guardrail 18.1, which covers no data.
def test_g18_1(monkeypatch):
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Call the function with an empty list.
        basic_stats.weighted_grand_mean([])
    # Check that zero readings were found.
    assert e.value.extra["n_found"] == 0
    # Expect another insufficient-data error.
    with pytest.raises(InsufficientData):
        # Call the summary function with empty lists.
        basic_stats.weighted_grand_mean_of_summaries([], [])
    # Set up the fake database with no readings.
    FakeRepo(monkeypatch, values=[])
    # Open a test client.
    with TestClient(app) as c:
        # Call the route with a subgroup size of three.
        r = c.get(URL, params={**Q, "subgroup_size": 3})
    # Check that it is a 422 error saying not enough data.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"


# Start the test for guardrail 18.2, which covers bad subgroup sizes.
def test_g18_2():
    # Loop over six bad sizes, including zero, negative, decimal, none, text and not-a-number.
    for bad in (0, -3, 2.5, None, "4", float("nan")):
        # Expect an invalid-input error in the next block.
        with pytest.raises(InvalidInput) as e:
            # Call the function with a good subgroup and the bad size.
            basic_stats.weighted_grand_mean_of_summaries([10.0, 12.0], [5, bad])
        # Check that it is a 400 error pointing to the second item.
        assert e.value.status_code == 400 and e.value.extra["index"] == 1, bad
    # Call the function with good sizes.
    ok = basic_stats.weighted_grand_mean_of_summaries([10.0, 12.0], [1, 3])
    # Check that the grand mean is the weighted average and the total count is four.
    assert ok.grand_mean == (10.0 * 1 + 12.0 * 3) / 4 and ok.n_total == 4


# Start the test for guardrail 18.3, which covers bad numbers in subgroup means.
def test_g18_3():
    # Call the function with two bad means in four subgroups.
    r = basic_stats.weighted_grand_mean_of_summaries([10.0, float("nan"), 14.0, float("inf")], [2, 50, 2, 9])
    # Check that two subgroups were dropped and only four readings remain in total.
    assert r.n_subgroups_dropped == 2 and r.k == 2 and r.n_total == 4           # the NaN subgroup's 50 readings leave with it
    # Check that the grand mean is 12.0 and is a real number.
    assert r.grand_mean == 12.0 and np.isfinite(r.grand_mean)
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData):
        # Call the function where the only subgroup is bad.
        basic_stats.weighted_grand_mean_of_summaries([float("nan")], [5])


# Start the test for guardrail 18.4, which checks that frozen limits do not move.
def test_g18_4(monkeypatch):
    # Build a frozen chart series from sample B.
    base = frozen_series(monkeypatch, SAMPLE_B)
    # Build the same series with more subgroups added later.
    later = frozen_series(monkeypatch, list(SAMPLE_B) + [17, 18, 16, 17, 18, 12, 11, 12, 13, 11])   # Phase II subgroups added
    # Check that the centre line is the same in both and equals 13.5.
    assert later["limits"][0]["cl"] == base["limits"][0]["cl"] == 13.5            # the frozen centre line does not move
    # Check that the upper and lower limits are also the same in both.
    assert later["limits"][0]["ucl"] == base["limits"][0]["ucl"] and later["limits"][0]["lcl"] == base["limits"][0]["lcl"]
    # Check that the later series has two more points.
    assert len(later["points"]) == len(base["points"]) + 2
