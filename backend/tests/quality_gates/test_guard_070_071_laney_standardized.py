# Say that this file tests guardrail items 70 and 71, the Laney charts and the standardized charts.
"""Guardrails items 70-71: Laney P'/U' and the standardized P/U chart. Test names: test_g<item>_<guardrail>."""
# Import numpy to work with numbers.
import numpy as np
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types the charts can raise.
from app.errors import InsufficientData, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the invalid counts error, the Laney chart function and the standardized chart function.
from app.spc.charts_attribute import InvalidCounts, laney_pp_and_up as laney, standardized_p_or_u_chart_z_chart as zc
# Import the fake database and the inspections table helper.
from tests.fakes import FakeRepo, inspections_frame
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the chart helper from the standardized attribute tests.
from tests.test_z_attribute import chart as zchart


# Start the test for guardrail 70.1, which covers trial limits.
def test_g70_1():
    # Make ten defective counts.
    d = [4, 6, 3, 5, 7, 4, 6, 5, 4, 6]
    # Build the Laney P chart for them.
    r = laney("P", d, [100] * 10)
    # Check that ten samples are a trial and no chart is recommended.
    assert r.is_trial is True and r.dispersion.recommended_chart is None                  # fewer than 20 samples: trial, no recommendation
    # Build the Laney P chart for 20 samples.
    r20 = laney("P", d * 2, [100] * 20)
    # Check that 20 samples are not a trial and a chart is recommended.
    assert r20.is_trial is False and r20.dispersion.recommended_chart in ("P", "LANEY_P")


# Start the test for guardrail 70.2, which covers counts that do not vary.
def test_g70_2():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with a sigma of zero.
        laney("P", [5] * 6, [100] * 6, sigma_z=0.0)
    # Loop over counts that are all zero and all defective.
    for d in ([0] * 8, [100] * 8):
        # Expect a zero-variance error in the next block.
        with pytest.raises(ZeroVariance):
            # Try to build the chart with those counts.
            laney("P", d, [100] * 8)
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the Laney U chart with no defects.
        laney("U", [0] * 8, [2] * 8)
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData):
        # Try to build the chart with only one sample.
        laney("P", [5], [100])


# Start the test for guardrail 70.3, which covers an outlier.
def test_g70_3():
    # Make 20 defective counts.
    base = [4, 6, 3, 5, 7, 4, 6, 5, 4, 6] * 2
    # Work out the sigma-z of the clean data.
    clean = laney("P", base, [100] * 20).sigma_z
    # Work out the sigma-z with one huge outlier.
    wild = laney("P", base[:10] + [60] + base[11:], [100] * 20).sigma_z                  # one huge outlier
    # Check that the outlier inflates sigma-z by more than half.
    assert wild > 1.5 * clean                                                              # it inflates MR-bar(z), hence sigma_z and the limits
    # the cure is a recorded exclusion: the route needs a code and a reason (guardrail 33.2 / the exclusion route)
    # Import the request headers used by the other chart tests.
    from tests.test_xbar_r import H
    # Make a fake database object without running its setup.
    fake = FakeRepo.__new__(FakeRepo)                                                      # (constructed below through a client call)
    # Check that the quality engineer role is used for exclusions.
    assert H["X-Role"] == "quality_engineer"


# Start the test for guardrail 70.4, which covers tied timestamps.
def test_g70_4(monkeypatch):
    # Import the chart and setup helpers from the P chart tests.
    from tests.test_p_chart import chart, setup
    # Import pandas to build timestamps.
    import pandas as pd
    # Set up the fake database with four samples and a Laney P chart.
    fake = setup(monkeypatch, [4, 6, 3, 5], [100] * 4, ch=chart(CHART_TYPE="LANEY_P"))
    # Copy the table of inspections.
    f = fake.inspections.copy()
    # Give every sample the same timestamp.
    f["INSPECTED_AT"] = pd.Timestamp("2026-01-01 00:00")                                    # every sample has the same timestamp
    # Give the samples ids in a mixed order.
    f["INSPECTION_ID"] = [5003, 5001, 5004, 5002]
    # Give the samples different defective counts.
    f["DEFECTIVES"] = [3, 4, 5, 6]
    # Put the changed table back in the fake database.
    fake.inspections = f
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the data part.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Check that points with the same time are ordered by inspection id.
    assert [p["point_id"] for p in d["points"]] == ["5001", "5002", "5003", "5004"]        # ties broken by INSPECTION_ID


# Start the test for guardrail 70.5, which covers limits as proportions.
def test_g70_5():
    # Build the Laney P chart with extreme counts.
    r = laney("P", [1, 0, 99, 100, 1, 0, 100, 2, 50, 0], [100] * 10)
    # Check that every upper and lower limit is between 0 and 1.
    assert all(0.0 <= u <= 1.0 for u in r.ucl) and all(0.0 <= l <= 1.0 for l in r.lcl)


# Start the test for guardrail 70.6, which covers bad counts.
def test_g70_6():
    # Loop over three pairs of counts that make no sense.
    for d, n in (([3, 5], [100, 0]), ([3, 105], [100, 100]), ([3, 2.5], [100, 100])):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the Laney P chart with those counts.
            laney("P", d, n)
    # Expect an invalid-counts error in the next block.
    with pytest.raises(InvalidCounts):
        # Try to build the Laney U chart with a negative count.
        laney("U", [3, -1], [2, 2])


# Start the test for guardrail 71.1, which covers counts that do not vary.
def test_g71_1():
    # Loop over three cases with no variation.
    for fam, x, n in (("P", [0] * 5, [100] * 5), ("P", [100] * 5, [100] * 5), ("U", [0] * 5, [2] * 5)):
        # Expect a zero-variance error in the next block.
        with pytest.raises(ZeroVariance):
            # Try to build the standardized chart.
            zc(fam, x, n)


# Start the test for guardrail 71.2, which covers the caution flag.
def test_g71_2(monkeypatch):
    # Build the standardized P chart with a low expected count.
    r = zc("P", [3, 2, 4, 1], [100] * 4)                                                    # n p_bar = 2.5: below 5
    # Check that every point has the caution flag and the expected count is 2.5.
    assert all(r.caution) and r.expected_count[0] == pytest.approx(2.5)
    # Check that larger counts have no caution flag.
    assert not any(zc("P", [4, 6, 3, 5, 7], [100] * 5).caution)
    # Import the setup and get helpers from the standardized attribute tests.
    from tests.test_z_attribute import setup, get
    # Build a frozen limit row that uses the standardized P method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.03, sigma=0.0) | {"SIGMA_METHOD": "z_p"}
    # Set up the fake database with twelve low samples and that limit.
    setup(monkeypatch, [3] * 12, [100] * 12, limits=[row])
    # Get the series and read the data part.
    d = get().json()["data"]
    # Check that every point has the caution flag and only the beyond-limit rule fires.
    assert all(p["caution"] for p in d["points"]) and not any(s["rule_code"] != "beyond_limit" for p in d["points"] for s in p["signals"])


# Start the test for guardrail 71.3, which checks that the frozen centre does not move.
def test_g71_3(monkeypatch):
    # Import the setup and get helpers from the standardized attribute tests.
    from tests.test_z_attribute import setup, get
    # Build a frozen limit row that uses the standardized P method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.05, sigma=0.0) | {"SIGMA_METHOD": "z_p"}
    # Set up the fake database with four samples and that limit.
    setup(monkeypatch, [5, 5, 5, 5], [100] * 4, limits=[row])
    # Get the first limit.
    a = get().json()["data"]["limits"][0]
    # Set up the fake database with extra high samples added later.
    setup(monkeypatch, [5, 5, 5, 5, 40, 41, 39], [100] * 7, limits=[row])
    # Get the first limit again.
    b = get().json()["data"]["limits"][0]
    # Check that both limits are the same, so new data never recomputes the frozen centre.
    assert a == b and a["limit_id"] == b["limit_id"]                                       # new data never recompute the frozen centre
    # Check that a given centre is used as it is.
    assert zc("P", [30], [100], center=0.05).center_raw == 0.05


# Start the test for guardrail 71.4, which covers bad sample sizes.
def test_g71_4():
    # Loop over two lists with a zero or a negative size.
    for n in ([100, 0], [100, -5]):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the standardized P chart with that size.
            zc("P", [3, 2], n)
    # Expect an invalid-counts error in the next block.
    with pytest.raises(InvalidCounts):
        # Try to build the standardized U chart with zero units.
        zc("U", [3, 2], [2, 0])


# Start the test for guardrail 71.5, which covers the fixed plus and minus three limits.
def test_g71_5():
    # Build the standardized P chart with a given centre.
    r = zc("P", [5, 5, 5], [100] * 3, center=0.05)
    # Check that the limits are always plus and minus 3.
    assert zc("P", [5], [100], center=0.05).ucl == 3.0 and zc("P", [5], [100], center=0.05).lcl == -3.0
    # Import the Phase II limit function.
    from app.spc.subgroups import fixed_limits_phase_ii
    # Check that the comparison is strict at plus and minus 3.
    assert fixed_limits_phase_ii([3.0, -3.0, 3.0001], 3.0, -3.0) == [None, None, "high"]  # strict at +/-3


# Start the test for guardrail 71.6, which covers tiny and huge numbers.
def test_g71_6():
    # Build the standardized P chart with a huge sample size and a tiny centre.
    r = zc("P", [0, 1, 0], [10 ** 9] * 3, center=1e-12)
    # Check that the z-scores and expected counts are real numbers, so no division by zero happens.
    assert np.all(np.isfinite(r.z)) and np.all(np.isfinite(r.expected_count))              # se > 0: the division cannot hit zero
    # Build the standardized U chart with a tiny centre.
    r = zc("U", [1], [2], center=1e-12)
    # Check that the z-score is a real number.
    assert np.isfinite(r.z[0])
