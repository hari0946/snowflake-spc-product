# Say that this file tests guardrail item 4, the range, with one test per guardrail.
"""Guardrails item 4: Range. One test per guardrail: test_g4_<n>."""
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

# Store the address of the range route for parameter 1.
URL = "/api/v1/parameters/1/stats/range"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}


# Define a helper that calls the range route, with options for a custom address or raw query text.
def _get(monkeypatch, values, params=None, url=URL, query=None):
    # Set up the fake database with the readings.
    FakeRepo(monkeypatch, values=values)
    # Open a test client.
    with TestClient(app) as c:
        # Check whether raw query text was given.
        if query is not None:
            # If so, call the address with that query text and return the response.
            return c.get(url + "?" + query)
        # Otherwise call the route with the usual query plus any extra values and return the response.
        return c.get(url, params={**Q, **(params or {})})


# Start the test for guardrail 4.1, which covers subgroups that are too small.
def test_g4_1(monkeypatch):
    # Call the route with seven readings split into groups of three.
    r = _get(monkeypatch, [1, 5, 2, 8, 3, 9, 4], {"by": "subgroup", "subgroup_size": 3})        # groups 3, 3, 1
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that two groups were found and one leftover group was skipped.
    assert r.status_code == 200 and len(d["groups"]) == 2 and d["n_skipped"] == 1
    # Call the route with subgroups of size one.
    r = _get(monkeypatch, [1, 2, 3], {"by": "subgroup", "subgroup_size": 1})                    # every subgroup is size 1
    # Check that it fails with a 422 error because one reading has no range.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"
    # Call the route with a single reading as one group.
    r = _get(monkeypatch, [4.0], {"by": "all"})
    # Check that it also fails with a 422 error.
    assert r.status_code == 422 and r.json()["code"] == "INSUFFICIENT_DATA"


# Start the test for guardrail 4.2, which covers large subgroups.
def test_g4_2(monkeypatch):
    # Loop over two large group sizes, 11 and 25.
    for n in (11, 25):
        # Make that many evenly spaced readings.
        vals = list(np.arange(n, dtype=float) * 0.5)
        # Call the route with one subgroup of that size.
        r = _get(monkeypatch, vals, {"by": "subgroup", "subgroup_size": n})
        # Read the data part of the response.
        d = r.json()["data"]
        # Check that the request succeeded.
        assert r.status_code == 200, r.text
        # Check that the group size and the range are correct, which is the biggest minus the smallest.
        assert d["groups"][0]["n"] == n and d["groups"][0]["range"] == (n - 1) * 0.5       # still computed, same statistic
        # Check that both the group and the whole result say the range is not recommended.
        assert d["groups"][0]["range_not_recommended"] is True and d["range_not_recommended"] is True
        # Check that the recommended statistic is S instead.
        assert d["recommended_statistic"] == "S"
    # Call the route with a subgroup of exactly ten readings.
    d = _get(monkeypatch, list(range(10)), {"by": "subgroup", "subgroup_size": 10}).json()["data"]
    # Check that the range is not flagged and no other statistic is recommended.
    assert d["range_not_recommended"] is False and d["recommended_statistic"] is None
    # Check that the group itself is not flagged.
    assert d["groups"][0]["range_not_recommended"] is False


# Start the test for guardrail 4.3, which covers bad numbers in the data.
def test_g4_3(monkeypatch):
    # Call the route with readings that include not-a-number and infinite values.
    r = _get(monkeypatch, [1.0, 2.0, float("nan"), 4.0, 5.0, float("inf"), 7.0, 9.0],
             # Use subgroups of three readings.
             {"by": "subgroup", "subgroup_size": 3})
    # Read the data and meta parts of the response.
    d, m = r.json()["data"], r.json()["meta"]
    # Check that the request succeeded and two bad values were counted.
    assert r.status_code == 200 and m["n_null"] == 2
    # Check that both groups have three readings and finite ranges.
    assert [g["n"] for g in d["groups"]] == [3, 3] and all(np.isfinite(g["range"]) for g in d["groups"])
    # Check that the ranges are 3.0 and 4.0, worked out after removing the bad values.
    assert [g["range"] for g in d["groups"]] == [3.0, 4.0]                                # n recomputed from the clean data
    # Call the route with one bad value among three readings, using all readings as one group.
    r = _get(monkeypatch, [1.0, float("nan"), 3.0], {"by": "all"})
    # Check that two readings were used and the range is 2.0.
    assert r.json()["data"]["groups"][0]["n"] == 2 and r.json()["data"]["groups"][0]["range"] == 2.0


# Start the test for guardrail 4.4, which covers mixing different measurements.
def test_g4_4(monkeypatch):
    # Write a raw query text with the usual values.
    base = "from=2026-01-01T00:00:00Z&to=2026-01-02T00:00:00Z&machine_id=M1&product_id=P1&by=all"
    # Loop over four extra query parts that try to add a second parameter, machine or product.
    for extra in ("&param_id=2", "&parameter_ids=2", "&machine_id=M2", "&product_id=P2"):
        # Call the route with the extra part added to the raw query.
        r = _get(monkeypatch, [1, 2, 3], query=base + extra)
        # Check that it is rejected as a 400 error about mixed units, and show the response if not.
        assert r.status_code == 400 and r.json()["code"] == "MIXED_UNITS", (extra, r.text)
        # Check that the error body contains only a code and a detail.
        assert set(r.json()) == {"code", "detail"}


# Start the test for guardrail 4.5, which covers limits and bad input.
def test_g4_5(monkeypatch):
    # Set up the fake database with five readings.
    FakeRepo(monkeypatch, values=[1, 2, 3, 4, 5])
    # Allow only three rows in the app settings.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 3}))
    # Open a test client.
    with TestClient(app) as c:
        # Call the route with all readings as one group.
        r = c.get(URL, params={**Q, "by": "all"})
    # Check that the response is a 422 error saying the window is too large.
    assert r.status_code == 422 and r.json()["code"] == "WINDOW_TOO_LARGE"
    # Put the app settings back to the normal ones.
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192]}))
    # Loop over two bad time ranges, one reversed and one invalid.
    for bad in ({"from": Q["to"], "to": Q["from"]}, {"from": "nope"}):
        # Call the route with that bad time range.
        r = _get(monkeypatch, [1, 2, 3], {"by": "all", **bad})
        # Check that the response is a 400 error.
        assert r.status_code == 400
