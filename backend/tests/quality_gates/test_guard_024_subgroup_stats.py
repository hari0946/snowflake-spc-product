# Say that this file tests guardrail item 24, the subgroup mean, range and standard deviation.
"""Guardrails item 24: Subgroup mean, range and standard deviation. One test per guardrail: test_g24_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pandas to build dates.
import pandas as pd
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the FastAPI app that is under test.
from app.main import app
# Import the subgroups module under a short name.
from app.spc import subgroups as sg
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo

# Store the address of the subgroup statistics route for parameter 1.
URL = "/api/v1/parameters/1/subgroup-stats"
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


# Start the test for guardrail 24.1, which covers a last subgroup of one reading.
def test_g24_1(monkeypatch):
    # Make eleven readings, where the last subgroup has only one.
    vals = [10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 7.0]       # last subgroup holds the single reading 7
    # Call the route with a subgroup size of five and read the data part.
    d = _get(monkeypatch, vals, 5).json()["data"]
    # Take the last point.
    last = d["points"][-1]
    # Check that it has one reading, a mean of 7.0 and no range or standard deviation.
    assert last["n"] == 1 and last["xbar"] == 7.0 and last["r"] is None and last["s"] is None
    # Check that the last point is hollow and the first is not.
    assert last["hollow"] is True and d["points"][0]["hollow"] is False


# Start the test for guardrail 24.2, which covers unequal subgroup sizes.
def test_g24_2(monkeypatch):
    # Make 19 times, one minute apart.
    t = pd.date_range("2026-01-01", periods=19, freq="min")
    # Make the subgroup keys, where the third group has only four readings.
    keys = [1] * 5 + [2] * 5 + [3] * 4 + [4] * 5
    # Work out the subgroup statistics for 19 readings.
    r = sg.subgroup_mean_range_and_standard_deviation(np.arange(19, dtype=float), keys, t)
    # Check that the sizes are 5, 5, 4 and 5 and the sizes are marked unequal.
    assert [p.n for p in r.points] == [5, 5, 4, 5] and r.has_unequal_n is True
    # Check that only the short subgroup is hollow.
    assert [p.hollow for p in r.points] == [False, False, True, False]
    # Work out the statistics for ten readings in two equal groups.
    same = sg.subgroup_mean_range_and_standard_deviation(np.arange(10, dtype=float), [1] * 5 + [2] * 5, t[:10])
    # Check that equal groups are not marked unequal.
    assert same.has_unequal_n is False


# Start the test for guardrail 24.3, which covers bad numbers and missing keys.
def test_g24_3(monkeypatch):
    # NaN readings are dropped, the subgroup size is recomputed, and the drops are counted
    # Make ten readings that include not-a-number and infinite values.
    vals = [1.0, 2.0, float("nan"), 4.0, 5.0, 6.0, float("inf"), 8.0, 9.0, 10.0]
    # Call the route with a subgroup size of four.
    r = _get(monkeypatch, vals, 4)
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that two bad ones were counted and eight were used.
    assert r.status_code == 200 and m["n_null"] == 2 and m["n_used"] == 8
    # Check that both subgroups have four readings and real numbers for the mean and range.
    assert [p["n"] for p in d["points"]] == [4, 4] and all(np.isfinite(p["xbar"]) and np.isfinite(p["r"]) for p in d["points"])
    # an all-NaN window gives no empty subgroup and no zero division
    # Call the route with readings that are all not-a-number.
    r = _get(monkeypatch, [float("nan")] * 4, 4)
    # Check that it is a 422 error saying not enough data, not a crash.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Make three times, one minute apart.
    t = pd.date_range("2026-01-01", periods=3, freq="min")
    # Work out the statistics for readings where one has no subgroup key.
    out = sg.subgroup_mean_range_and_standard_deviation([1.0, 2.0, 3.0], ["a", "a", None], t)
    # Check that only the two keyed readings form a subgroup.
    assert [p.n for p in out.points] == [2]                                      # the unkeyed reading forms no subgroup


# Start the test for guardrail 24.4, which covers a subgroup of one reading.
def test_g24_4(monkeypatch):
    # Make three times, one minute apart.
    t = pd.date_range("2026-01-01", periods=3, freq="min")
    # Work out the statistics for two subgroups, the second with one reading.
    out = sg.subgroup_mean_range_and_standard_deviation([5.0, 6.0, 8.0], ["a", "a", "b"], t)
    # Check that the single reading has no standard deviation, not zero.
    assert out.points[1].n == 1 and out.points[1].s is None and out.points[1].s != 0     # null, never 0 (divisor n - 1 = 0)
    # Check that the first subgroup's standard deviation matches numpy's sample value.
    assert out.points[0].s == np.std([5.0, 6.0], ddof=1)
    # Call the route with three readings and a size of two.
    r = _get(monkeypatch, [5.0, 6.0, 8.0], 2).json()["data"]
    # Check that the one-reading subgroup has no standard deviation and no range.
    assert r["points"][1]["s"] is None and r["points"][1]["r"] is None


# Start the test for guardrail 24.5, which covers large subgroups.
def test_g24_5(monkeypatch):
    # Call the route with two subgroups, one of size eleven and one of size twelve.
    d = _get(monkeypatch, [float(i) for i in range(11)] + [float(i) for i in range(12)], 11).json()["data"]
    # Check that the first point has eleven readings and the range is not recommended.
    assert d["points"][0]["n"] == 11 and d["points"][0]["range_not_recommended"] is True
    # Check that the range is still worked out and equals 10.0.
    assert d["points"][0]["r"] == 10.0                                           # still computed
    # Call the route with a subgroup of exactly ten readings.
    d = _get(monkeypatch, [float(i) for i in range(10)], 10).json()["data"]
    # Check that the range is recommended for ten readings.
    assert d["points"][0]["range_not_recommended"] is False
