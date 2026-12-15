# Say that this file tests guardrail item 38, the X-bar chart with between-subgroup limits.
"""Guardrails item 38: X-bar chart with between-subgroup limits. One test per guardrail: test_g38_<n>."""
# Import numpy to work with numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types the chart can raise.
from app.errors import InsufficientData, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the function that builds X-bar and R plot points.
from app.spc.charts import xbar_r_plot_points
# Import the between-subgroup chart function under the short name between.
from app.spc.charts_variables import x_bar_chart_with_between_subgroup_limits as between
# Import the function that prepares readings for charts.
from app.spc.prepare import prepare_measurements
# Import the fake database, the chart row helper and the readings table helper.
from tests.fakes import FakeRepo, chart_row, measurements_frame
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Define a helper that builds a between-subgroup chart row.
def chart(**kw):
    # Set the chart type, the subgroup size and the baseline start.
    return chart_row(CHART_TYPE="XBAR_BETWEEN", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                     # Set the baseline end and any extra values.
                     BASELINE_TO=pd.Timestamp("2026-01-01 03:00"), **kw)


# Start the test for guardrail 38.1, which covers too few subgroups.
def test_g38_1():
    # Loop over zero, one and two subgroups.
    for k in (0, 1, 2):
        # Expect an insufficient-data error in the next block.
        with pytest.raises(InsufficientData) as e:
            # Try to build the chart with that few subgroups.
            between([10.0 + i for i in range(k)], [1.0] * k, [5] * k)
        # Check that three subgroups are needed.
        assert e.value.extra["n_required"] == 3
    # Check that three subgroups are accepted as a trial.
    assert between([10.0, 11.0, 10.5], [1.0, 1.0, 1.0], [5, 5, 5]).is_trial is True
    # Make 20 subgroup means.
    xs = [10.0 + 0.3 * (i % 4) for i in range(20)]
    # Check that 20 subgroups are not a trial but 19 are.
    assert between(xs, [1.0] * 20, [5] * 20).is_trial is False and between(xs[:19], [1.0] * 19, [5] * 19).is_trial is True


# Start the test for guardrail 38.2, which covers means that do not vary.
def test_g38_2(monkeypatch):
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart where all means are equal.
        between([10.0, 10.0, 10.0, 10.0], [1.0] * 4, [5] * 4)
    # Set up the fake database with readings where every subgroup mean is 10.0.
    FakeRepo(monkeypatch, values=[10.0, 10.1, 9.9, 10.0, 10.0] * 6, chart=chart())            # every subgroup mean is 10.0
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that it is refused with a 422 error about zero variance.
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


# Start the test for guardrail 38.3, which covers bad sigma methods.
def test_g38_3(monkeypatch):
    # Loop over three bad method names.
    for bad in ("median", "", "MR_OF_MEANS"):
        # Expect a value error in the next block.
        with pytest.raises(ValueError) as e:
            # Try to build the chart with that method.
            between([10.0, 11.0, 10.5, 10.2], [1.0] * 4, [5] * 4, bad)
        # Check that it is a 400 error that names the right method.
        assert e.value.status_code == 400 and "mr_of_means" in e.value.detail
    # Set up the fake database with 100 readings and the chart.
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.2 + (i // 5) * 0.3 for i in range(100)], chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series with a method that does not exist.
        r = c.get("/api/v1/charts/10/series", params={**Q, "sigma_method": "nonsense"})
    # Check that it is a 400 error.
    assert r.status_code == 400


# Start the test for guardrail 38.4, which covers the between-to-within ratio.
def test_g38_4():
    # Build the chart with unequal subgroup sizes.
    sizes_unequal = between([10.0, 11.0, 10.5, 10.8], [1.0, 1.2, 0.9, 1.1], [5, 5, 4, 5])
    # Check that there is no ratio and the reason says unequal sizes.
    assert sizes_unequal.ratio_between_to_within is None and sizes_unequal.ratio_reason_code == "UNEQUAL_N"
    # Check that the limits are still returned.
    assert sizes_unequal.ucl > sizes_unequal.cl > sizes_unequal.lcl                           # the limits are still returned
    # Build the chart where every range is zero.
    zero_range = between([10.0, 11.0, 10.5, 10.8], [0.0] * 4, [5] * 4, r=[0.0] * 4)
    # Check that there is no ratio, the reason is zero variance and the limits still exist.
    assert zero_range.ratio_between_to_within is None and zero_range.ratio_reason_code == "ZERO_VARIANCE" and zero_range.ucl > zero_range.lcl
    # Build the chart with equal sizes.
    ok = between([10.0, 11.0, 10.5, 10.8], [1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    # Check that a ratio is given and there is no reason.
    assert ok.ratio_between_to_within is not None and ok.ratio_reason_code is None


# Start the test for guardrail 38.5, which covers the order of the rows.
def test_g38_5():
    # Make 25 readings in five subgroups.
    vals = [10.0 + (i // 5) * 0.5 + (i % 5) * 0.01 for i in range(25)]
    # Build the readings table.
    frame = measurements_frame(vals)
    # Shuffle the rows to simulate random arrival.
    shuffled = frame.sample(frac=1.0, random_state=3).reset_index(drop=True)                   # rows arrive in a random order
    # Build plot points from the ordered table.
    a = xbar_r_plot_points(prepare_measurements(frame, [192], [], "size", 5).frame)
    # Build plot points from the shuffled table.
    b = xbar_r_plot_points(prepare_measurements(shuffled, [192], [], "size", 5).frame)
    # Check that both give the same values and point ids.
    assert list(a.values) == list(b.values) and list(a.point_ids) == list(b.point_ids)
    # Build the chart from the first set of points.
    ra = between(a.values, a.s, a.n, "mr_of_means", a.r)
    # Build the chart from the second set of points.
    rb = between(b.values, b.s, b.n, "mr_of_means", b.r)
    # Check that both give the same sigma, based on the moving range of the means.
    assert ra.sigma_mr == rb.sigma_mr == pytest.approx(0.5 / 1.128379167, rel=1e-6)           # MR of the means in time order


# Start the test for guardrail 38.6, which covers freezing and audit.
def test_g38_6(monkeypatch):
    # Set up the fake database with 100 readings and the chart.
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.2 + (i // 5) * 0.3 for i in range(100)], chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that an operator is refused with a 403 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        # Freeze the limits as a quality engineer.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that a new limit was created and exactly one was saved.
    assert r.status_code == 201 and len(fake.inserted_limits) == 1
    # Check that the saved limit uses the right method and has a constants version.
    assert fake.inserted_limits[0]["sigma_method"] == "mr_of_means" and fake.inserted_limits[0]["constants_version"]
    # Find the audit entries for freezing limits.
    a = [x for x in fake.audit_log if x["action"] == "LIMITS_FREEZE"]
    # Check that the entry names the user and lists the new limit.
    assert a and a[0]["actor"] == "alice" and a[0]["details"]["new_limits"]["limit_id"]
