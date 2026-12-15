# Say that this file tests guardrail item 35, the limits for variable subgroup sizes.
"""Guardrails item 35: Limits for variable subgroup sizes. One test per guardrail: test_g35_<n>."""
# Import math for square roots.
import math

# Import numpy to work with arrays of numbers.
import numpy as np
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types these limits can raise.
from app.errors import InsufficientData, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the subgroups module under a short name.
from app.spc import subgroups as sg
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the chart helper for variable subgroups.
from tests.test_variable_subgroups import chart
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Start the test for guardrail 35.1, which covers a subgroup of one reading.
def test_g35_1(monkeypatch):
    # Work out the limits for three subgroups, one of size one.
    r = sg.limits_for_variable_subgroup_sizes([5, 1, 4], [10.0, 12.0, 11.0], [1.0, None, 2.0])
    # Check that the sizes are kept and only the size-one subgroup is hollow.
    assert r.n == [5, 1, 4] and r.hollow == [False, True, False]
    # Check that the upper limit distance is three sigma for the size-one subgroup.
    assert r.ucl[1] - r.cl == pytest.approx(3 * r.sigma, rel=1e-12)                   # the widest limits
    # Check that the size-one subgroup has the widest limits.
    assert r.ucl[1] - r.cl > r.ucl[0] - r.cl > 0
    # Work out the limits again without the size-one subgroup.
    same = sg.limits_for_variable_subgroup_sizes([5, 4], [10.0, 11.0], [1.0, 2.0])
    # Check that the pooled standard deviation is the same, so the single reading adds nothing.
    assert r.s_p == pytest.approx(math.sqrt((4 * 1.0 + 3 * 4.0) / 7), rel=1e-12) == same.s_p            # the one-reading subgroup adds nothing
    # Build a frozen limit row that uses the variable method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=1.0) | {"SIGMA_METHOD": "pooled_s_variable"}
    # Set up the fake database with readings and that limit.
    FakeRepo(monkeypatch, values=[0.0] * 5 + [2.5], chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series points.
        pts = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["points"]
    # Check that only the second point is hollow.
    assert [p["hollow"] for p in pts] == [False, True]


# Start the test for guardrail 35.2, which covers a standard deviation of zero.
def test_g35_2(monkeypatch):
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Work out limits where both subgroups have no spread.
        sg.limits_for_variable_subgroup_sizes([5, 3], [10.0, 11.0], [0.0, 0.0])
    # Set up the fake database with equal readings and the chart.
    FakeRepo(monkeypatch, values=[5.0] * 10, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that freezing the limits is refused with a 422 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


# Start the test for guardrail 35.3, which covers very different subgroup sizes.
def test_g35_3():
    # Work out limits for sizes 2 and 9.
    r = sg.limits_for_variable_subgroup_sizes([2, 9], [10.0, 11.0], [1.0, 1.2])
    # Check that the size ratio is 4.5 and the hint suggests standardised values.
    assert r.size_ratio == 4.5 and r.suggest_standardised is True and "standardised" in r.hint
    # Work out limits for sizes 4 and 8.
    ok = sg.limits_for_variable_subgroup_sizes([4, 8], [10.0, 11.0], [1.0, 1.2])
    # Check that the size ratio is 2, no standardised suggestion and no hint.
    assert ok.size_ratio == 2.0 and ok.suggest_standardised is False and ok.hint is None


# Start the test for guardrail 35.4, which covers too little data.
def test_g35_4():
    # Loop over two lists where every subgroup has one reading.
    for sizes in ([1], [1, 1, 1]):
        # Expect an insufficient-data error in the next block.
        with pytest.raises(InsufficientData):                                         # d = sum(n_i - 1) + 1 would be 1
            # Work out the limits with only single readings.
            sg.limits_for_variable_subgroup_sizes(sizes, [1.0] * len(sizes), [None] * len(sizes))
    # Work out the limits for one subgroup of two readings.
    r = sg.limits_for_variable_subgroup_sizes([2], [10.0], [1.0])
    # Check that the degrees of freedom are 2 and c4 matches the table value.
    assert r.d == 2 and r.c4 == sg.c4_n(2)


# Start the test for guardrail 35.5, which covers bad sizes.
def test_g35_5():
    # Loop over two lists that include a zero or a negative size.
    for bad in ([5, 0, 4], [5, -2, 4]):
        # Expect a value error in the next block.
        with pytest.raises(ValueError) as e:
            # Work out the limits with that bad size.
            sg.limits_for_variable_subgroup_sizes(bad, [1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
        # Check that the error is a 400 error.
        assert getattr(e.value, "status_code", None) == 400
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Work out the limits with a not-a-number subgroup mean.
        sg.limits_for_variable_subgroup_sizes([5, 4], [1.0, float("nan")], [1.0, 1.0])


# Start the test for guardrail 35.6, which covers frozen limits with later subgroups.
def test_g35_6(monkeypatch):
    # Make ten readings in two groups with different levels.
    values = [10, 12, 11, 13, 9, 20, 22, 21, 23, 19]
    # Set up the fake database with the readings and the chart.
    fake = FakeRepo(monkeypatch, values=values, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Freeze the limits and read the data part.
        d = c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["data"]
    # Keep the centre line and the sigma that were frozen.
    cl, sigma = d["cl"], d["sigma"]
    # later subgroups of other sizes: the frozen sigma and CL are used, per-point limits are cl +/- 3 sigma / sqrt(n_i), and nothing is rewritten
    # Add later readings that make subgroups of other sizes.
    more = values + [15.0, 15.5, 14.5, 16.0, 15.0, 15.2, 40.0, 41.0]
    # Set up the fake database with all readings and the frozen limit.
    FakeRepo(monkeypatch, values=more, chart=chart(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=cl, sigma=sigma) | {"SIGMA_METHOD": "pooled_s_variable"}])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series.
        series = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
        # Ask for the series again.
        again = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Loop over every point.
    for p in series["points"]:
        # Check that the centre line is frozen and the limit distance follows sigma over the square root of the size.
        assert p["cl"] == pytest.approx(cl, abs=1e-12) and p["ucl"] - p["cl"] == pytest.approx(3 * sigma / math.sqrt(p["n"]), rel=1e-9)
    # Check that both calls give the same points and only one limit was ever saved.
    assert series["points"] == again["points"] and len(fake.inserted_limits) == 1
