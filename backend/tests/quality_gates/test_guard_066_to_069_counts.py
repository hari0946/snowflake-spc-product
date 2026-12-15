# Say that this file tests guardrail items 66 to 69, the P, NP, C and U charts.
"""Guardrails items 66-69: P, NP, C and U charts. Test functions are named test_g<item>_<guardrail>."""
# Import numpy to work with numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types the charts can raise.
from app.errors import PreconditionFailed, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the invalid counts error and the four attribute chart functions.
from app.spc.charts_attribute import InvalidCounts, c_chart, np_chart, p_chart, u_chart
# Import the rules module.
from app.spc import rules
# Import the fake database, the chart row helper and the inspections table helper.
from tests.fakes import FakeRepo, chart_row, inspections_frame
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row


# Define a helper that builds an attribute chart row of a given type.
def attr_chart(code, **kw):
    # Set the chart type, the subgroup mode, the rule set and the baseline start.
    base = dict(CHART_TYPE=code, SUBGROUP_MODE="column", RULE_SET="WE", BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:30"))
    # Return the chart row with any changes the test asked for.
    return chart_row(**{**base, **kw})


# Define a helper that gets the series for an attribute chart through the route.
def route(monkeypatch, code, d, n, defects=None, limits=None):
    # Set up the fake database with a chart and the limits.
    fake = FakeRepo(monkeypatch, values=[], chart=attr_chart(code), limits=limits or [])
    # Give the fake database a table of inspections.
    fake.inspections = inspections_frame(d, n, defects=defects)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and return the response.
        return c.get("/api/v1/charts/10/series", params=Q)


# ---- 66 P chart
# Start the test for guardrail 66.1, which covers bad counts in the P chart.
def test_g66_1(monkeypatch):
    # Loop over four pairs of defectives and sample sizes that make no sense.
    for d, n in (([3, 5], [100, 0]), ([3, 105], [100, 100]), ([3, -1], [100, 100]), ([3, 2.5], [100, 100])):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts) as e:
            # Try to build the P chart with those counts.
            p_chart(d, n)
        # Check that the error points to the second row.
        assert e.value.rows == [1]
    # Ask the route for a series with bad rows.
    r = route(monkeypatch, "P_CHART", [3, 12, 2], [100, 10, 0])
    # Check that it is a 400 error that names the bad inspection ids.
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INSPECTION" and r.json()["inspection_ids"] == [5001, 5002]


# Start the test for guardrail 66.2, which covers all-or-nothing counts.
def test_g66_2():
    # Loop over counts that are all zero and counts that are all defective.
    for d in ([0, 0, 0], [100, 100, 100]):
        # Expect a zero-variance error in the next block.
        with pytest.raises(ZeroVariance):
            # Try to build the P chart with those counts.
            p_chart(d, [100, 100, 100])


# Start the test for guardrail 66.3, which covers small counts.
def test_g66_3():
    # Build the P chart with an expected count of one per sample.
    r = p_chart([1, 0, 2, 1, 0], [50, 50, 50, 50, 50])                                  # n p_bar = 1.0: below 5
    # Check that the small count warning is on.
    assert r.small_count_warning is True
    # Check that larger counts do not give the warning.
    assert p_chart([4, 6, 3, 5, 7], [100] * 5).small_count_warning is False


# Start the test for guardrail 66.4, which covers the lower limit floor.
def test_g66_4(monkeypatch):
    # Build the P chart with few defectives.
    r = p_chart([0, 1, 0, 1, 0, 2], [100] * 6)
    # Check that every lower limit is clamped to zero.
    assert all(r.lcl_is_clamped) and r.lcl == [0.0] * 6                                  # LCL clamped at 0: a count of 0 is never a low signal
    # Build a frozen limit row that uses the P chart method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.01, sigma=0.0) | {"SIGMA_METHOD": "p_chart"}
    # Get the series where every sample has no defectives and read the data part.
    d = route(monkeypatch, "P_CHART", [0, 0, 0, 0, 0, 0], [100] * 6, limits=[row]).json()["data"]
    # Check that a count of zero never gives a lower-side limit signal.
    assert not any(s["side"] == "low" and s["rule_code"] == "beyond_limit" for p in d["points"] for s in p["signals"])


# Start the test for guardrail 66.5, which covers z-scores for the rules.
def test_g66_5(monkeypatch):
    # Build a frozen limit row that uses the P chart method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.05, sigma=0.0) | {"SIGMA_METHOD": "p_chart"}
    # Get the series for ten equal samples and read the data part.
    d = route(monkeypatch, "P_CHART", [5, 5, 5, 5, 5, 5, 5, 5, 5, 5], [100, 100, 100, 100, 100, 100, 100, 100, 100, 100], limits=[row]).json()["data"]
    # Check that every point has a z-score, because the rules use z and not raw proportions.
    assert all(p["z"] is not None for p in d["points"])                                  # the rules see z_i, not raw p_i
    # Check that the first z-scores are zero and the proportions are 0.05.
    assert [round(p["z"], 6) for p in d["points"]][:2] == [0.0, 0.0] and all(p["value"] == pytest.approx(0.05) for p in d["points"])


# Start the test for guardrail 66.6, which covers huge or invalid numbers.
def test_g66_6():
    # Loop over five pairs of counts that are too big, not-a-number or infinite.
    for d, n in (([1e30], [1e30]), ([5], [2 ** 31 + 1]), ([2 ** 33], [2 ** 34]), ([float("nan")], [100]), ([5], [float("inf")])):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the P chart with those counts.
            p_chart(d, n)
    # Check that a large but allowed sample size still works.
    assert p_chart([5], [2 ** 31]).pbar > 0


# ---- 67 NP chart
# Start the test for guardrail 67.1, which covers unequal sample sizes in the NP chart.
def test_g67_1(monkeypatch):
    # Expect a precondition error in the next block.
    with pytest.raises(PreconditionFailed) as e:
        # Try to build the NP chart with unequal sample sizes.
        np_chart([4, 6, 3], [100, 100, 150])
    # Check that it is a 409 error about unequal sample sizes.
    assert e.value.status_code == 409 and e.value.code == "UNEQUAL_SAMPLE_SIZE"
    # Ask the route for the same data.
    r = route(monkeypatch, "NP_CHART", [4, 6, 3, 5], [100, 100, 150, 100])
    # Check that the route also gives a 409 error.
    assert r.status_code == 409


# Start the test for guardrail 67.2, which covers counts of zero.
def test_g67_2():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the NP chart with no defectives.
        np_chart([0, 0, 0], [100, 100, 100])


# Start the test for guardrail 67.3, which covers the lower limit floor.
def test_g67_3():
    # Build the NP chart with few defectives.
    r = np_chart([0, 1, 0, 1, 0], [100] * 5)
    # Check that the lower limit is zero and clamped and the centre line is 0.4.
    assert r.lcl == 0.0 and r.lcl_is_clamped is True and r.cl == pytest.approx(0.4)


# Start the test for guardrail 67.4, which covers small counts.
def test_g67_4():
    # Check that an expected count of 0.4 gives the small count warning.
    assert np_chart([0, 1, 0, 1, 0], [100] * 5).small_count_warning is True            # n p_bar = 0.4: exact limits recommended
    # Check that larger counts do not give the warning.
    assert np_chart([4, 6, 3, 5, 7], [100] * 5).small_count_warning is False


# Start the test for guardrail 67.5, which covers bad counts.
def test_g67_5():
    # Loop over three pairs of counts that make no sense.
    for d, n in (([4, 120], [100, 100]), ([4, 2.5], [100, 100]), ([4, -1], [100, 100])):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the NP chart with those counts.
            np_chart(d, n)


# ---- 68 C chart
# Start the test for guardrail 68.1, which covers counts of zero in the C chart.
def test_g68_1():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the C chart with no defects.
        c_chart([0, 0, 0, 0])


# Start the test for guardrail 68.2, which covers bad counts.
def test_g68_2(monkeypatch):
    # Loop over two lists with a negative or a decimal count.
    for bad in ([3, -1, 2], [3, 2.5, 2]):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the C chart with those counts.
            c_chart(bad)
    # Ask the route for a series with a negative defect count.
    r = route(monkeypatch, "C_CHART", [0] * 3, [1] * 3, defects=[3, -1, 2])
    # Check that it is a 400 error.
    assert r.status_code == 400


# Start the test for guardrail 68.3, which covers unequal inspection units.
def test_g68_3():
    # Expect a precondition error in the next block.
    with pytest.raises(PreconditionFailed) as e:
        # Try to build the C chart with unequal units.
        c_chart([3, 5, 4], units=[2, 3, 2])
    # Check that the error says to use the U chart.
    assert e.value.code == "UNEQUAL_UNITS" and "U chart" in e.value.detail


# Start the test for guardrail 68.4, which covers clustered defects.
def test_g68_4():
    # Make counts where defects come in clusters.
    clustered = [0, 12, 0, 1, 0, 15, 0, 0, 1, 14, 0, 2]
    # Check that the dispersion ratio is above 2.
    assert c_chart(clustered).dispersion_ratio > 2
    # Check that ordinary counts have a ratio between 0.3 and 1.5.
    assert 0.3 < c_chart([3, 5, 4, 6, 2, 4, 5, 3]).dispersion_ratio < 1.5


# Start the test for guardrail 68.5, which covers the limits.
def test_g68_5():
    # Build the C chart for five counts.
    r = c_chart([3, 5, 4, 6, 2])
    # Check that the lower limit is zero and clamped, the centre is 4.0 and the upper limit is 10.0.
    assert r.lcl == 0.0 and r.lcl_is_clamped is True and r.cbar == 4.0 and r.ucl == pytest.approx(10.0)


# Start the test for guardrail 68.6, which covers huge or invalid numbers.
def test_g68_6():
    # Loop over four bad counts.
    for bad in ([1e30], [float("nan")], [float("inf")], [2 ** 31 + 1]):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the C chart with that bad count.
            c_chart(bad + [3])


# ---- 69 U chart
# Start the test for guardrail 69.1, which covers bad units in the U chart.
def test_g69_1(monkeypatch):
    # Loop over four lists with zero, negative, not-a-number or infinite units.
    for units in ([2, 0, 3], [2, -1, 3], [2, float("nan"), 3], [2, float("inf"), 3]):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the U chart with those units.
            u_chart([6, 9, 4], units)
    # Ask the route for a series with zero units in one sample.
    r = route(monkeypatch, "U_CHART", [0] * 3, [2, 0, 3], defects=[6, 9, 4])
    # Check that it is a 400 error.
    assert r.status_code == 400


# Start the test for guardrail 69.2, which covers counts of zero.
def test_g69_2():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the U chart with no defects.
        u_chart([0, 0, 0], [2, 3, 2])


# Start the test for guardrail 69.3, which covers the lower limit floor.
def test_g69_3():
    # Build the U chart with few defects.
    r = u_chart([1, 0, 1, 0, 1], [2, 3, 2, 3, 2])
    # Check that every lower limit is clamped to zero.
    assert all(r.lcl_is_clamped) and all(v == 0.0 for v in r.lcl)


# Start the test for guardrail 69.4, which covers clustered defects.
def test_g69_4():
    # Build the U chart with defects in clusters.
    clustered = u_chart([0, 30, 0, 2, 0, 28, 1, 0, 25, 0, 0, 1, 27, 0, 0, 1, 0, 30, 0, 1], [2] * 20)
    # Check that the verdict is overdispersed and the ratio is large, which suggests the Laney U-prime chart.
    assert clustered.dispersion.verdict == "overdispersed" and clustered.dispersion.sigma_z > 1.5       # suggests Laney U'
    # Build the U chart with ordinary counts.
    ok = u_chart([6, 9, 4, 10, 5, 7, 8, 6], [2, 3, 2, 3, 2, 3, 2, 3])
    # Check that the verdict is one of the allowed values.
    assert ok.dispersion.verdict in ("poisson_ok", "underdispersed", "overdispersed")


# Start the test for guardrail 69.5, which covers bad counts.
def test_g69_5():
    # Loop over two lists with a negative or a decimal count.
    for bad in ([6, -1, 4], [6, 2.5, 4]):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the U chart with those counts.
            u_chart(bad, [2, 3, 2])
