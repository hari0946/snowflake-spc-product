# Say that this file tests guardrail item 56, the modified limits chart, also called the acceptance control chart.
"""Guardrails item 56: Modified limits (acceptance control chart). One test per guardrail: test_g56_<n>."""
# Import numpy to work with numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest

# Import the two error types the chart can raise.
from app.errors import InvalidInput, PreconditionFailed
# Import the modified limits function under the short name ml.
from app.spc.charts_variables import modified_limits_acceptance_control_chart as ml


# Start the test for guardrail 56.1, which covers bad delta and alpha values.
def test_g56_1():
    # Loop over five bad values.
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        # Expect an invalid-input error in the next block.
        with pytest.raises(InvalidInput):
            # Try to build the limits with that bad delta.
            ml(19.0, 8.0, 1.5811, 5, delta=bad)
        # Expect an invalid-input error in the next block.
        with pytest.raises(InvalidInput):
            # Try to build the limits with that bad alpha.
            ml(19.0, 8.0, 1.5811, 5, alpha=bad)
    # Check that good delta and alpha values give feasible limits.
    assert ml(19.0, 8.0, 1.5811, 5, delta=0.01, alpha=0.00135).feasible is True


# Start the test for guardrail 56.2, which covers limits that cross.
def test_g56_2():
    # Loop over two large sigma values.
    for sigma in (6.0, 8.0):
        # Expect a precondition error in the next block.
        with pytest.raises(PreconditionFailed) as e:
            # Try to build the limits with that sigma.
            ml(19.0, 8.0, sigma, 5, delta=0.01)
        # Check that it is a 409 error saying no feasible limits, and the limits would have crossed.
        assert e.value.status_code == 409 and e.value.code == "NO_FEASIBLE_LIMITS" and e.value.extra["ucl"] <= e.value.extra["lcl"]
    # Build the limits with a smaller sigma.
    ok = ml(19.0, 8.0, 4.0, 5, delta=0.01)
    # Check that the upper limit is above the lower limit, so crossed limits are never returned.
    assert ok.ucl > ok.lcl                                                              # crossed limits are never returned


# Start the test for guardrail 56.3, which covers one-sided and reversed specs.
def test_g56_3():
    # Loop over two bad spec pairs, reversed and equal.
    for usl, lsl in ((8.0, 19.0), (10.0, 10.0)):
        # Expect an invalid-input error in the next block.
        with pytest.raises(InvalidInput):
            # Try to build the limits with that spec.
            ml(usl, lsl, 1.0, 5)
    # Build the limits with only an upper spec.
    up = ml(19.0, None, 1.5811, 5, delta=0.01)
    # Check that only the upper limit and the upper mean are given.
    assert up.ucl is not None and up.lcl is None and up.mu_upper is not None and up.mu_lower is None and up.cp is None
    # Build the limits with only a lower spec.
    lo = ml(None, 8.0, 1.5811, 5, delta=0.01)
    # Check that only the lower limit and the lower mean are given.
    assert lo.lcl is not None and lo.ucl is None and lo.mu_lower is not None and lo.mu_upper is None


# Define a helper that sets up the fake database for a modified limits chart.
def _modified(monkeypatch, usl=19.0, lsl=8.0, values=None, limits=None):
    # Import pandas to build timestamps.
    import pandas as pd
    # Import the fake database and the chart row helper.
    from tests.fakes import FakeRepo, chart_row
    # Create a random number generator with a fixed seed.
    rng = np.random.default_rng(4)
    # Use the readings given or make 60 random ones.
    vals = values if values is not None else list(rng.normal(13.5, 0.4, 60))
    # Set up the fake database with the readings and a modified limits chart.
    f = FakeRepo(monkeypatch, values=vals, chart=chart_row(CHART_TYPE="MODIFIED", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                                                          # Continue the chart settings and the limits.
                                                          BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 01:00")), limits=limits)
    # Set the spec limits and the target on the parameter.
    f.parameter_overrides = {"LSL": lsl, "USL": usl, "TARGET": 13.5}
    # Return the fake database.
    return f


# Start the test for guardrails 56.4 and 56.5, which cover the chart and its feasibility.
def test_g56_4_and_5(monkeypatch):
    # Import the list of chart types.
    from app.spc.charts import CHART_TYPES
    # Check that the modified chart type exists.
    assert "MODIFIED" in CHART_TYPES
    # Import the test client.
    from fastapi.testclient import TestClient
    # Import the FastAPI app that is under test.
    from app.main import app
    # Store the time range to use.
    W = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
    # Set up the fake database with the normal specs.
    _modified(monkeypatch)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series.
        r = c.get("/api/v1/charts/10/series", params=W)
        # Check that the request succeeded.
        assert r.status_code == 200, r.text
        # Read the first limit.
        lim = r.json()["data"]["limits"][0]
        # Store the quantile for a delta of 0.01.
        z = 2.3263           # Z_delta (delta 0.01); the limits follow USL - (Z_delta - 3 / sqrt(5)) sigma
        # Check that the limits follow the formula based on the upper spec limit.
        assert lim["ucl"] > lim["lcl"] and abs(lim["ucl"] - (19.0 - (z - 3 / 5 ** 0.5) * lim["sigma"] * 5 ** 0.5)) < 0.05
    # Set up the fake database with a very tight spec.
    _modified(monkeypatch, usl=13.6, lsl=13.4)                  # a specification this tight: the limits would cross
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze the limits as a quality engineer.
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    # Check that it is a 409 error saying no feasible limits.
    assert r.status_code == 409 and r.json()["code"] == "NO_FEASIBLE_LIMITS"
    # Set up the fake database with no spec limits.
    _modified(monkeypatch, usl=None, lsl=None)
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze the limits as a quality engineer.
        r = c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "alice", "X-Role": "quality_engineer"})
    # Check that it is a 409 error saying a spec is required.
    assert r.status_code == 409 and r.json()["code"] == "SPEC_REQUIRED"


# Start the test for guardrail 56.5, which covers the rules.
def test_g56_5_rules(monkeypatch):
    # Import the test client.
    from fastapi.testclient import TestClient
    # Import the FastAPI app that is under test.
    from app.main import app
    # Set up the fake database with the normal specs.
    _modified(monkeypatch)
    # Open a test client.
    with TestClient(app) as c:
        # Try to set a rule that does not apply to this chart.
        r = c.put("/api/v1/charts/10/rules", json={"rule_set": "CUSTOM", "rules": [{"rule_code": "R4_RUN_8", "enabled": True}]}, headers={"X-User": "alice", "X-Role": "quality_engineer"})
    # Check that it is a 400 error saying the rule does not apply.
    assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE"


# Start the test for guardrail 56.6, which covers a quantile that cannot be worked out.
def test_g56_6():
    # Build the limits with a tiny delta so the quantile is infinite.
    r = ml(19.0, 8.0, 1.5811, 5, delta=1e-20)                                           # 1 - delta rounds to 1.0: the quantile is infinite
    # Check that the reason says the quantile is undefined and no limits are given.
    assert r.reason_code == "QUANTILE_UNDEFINED" and r.ucl is None and r.lcl is None and r.z_delta is None and r.feasible is False
    # Build the limits with a normal delta.
    ok = ml(19.0, 8.0, 1.5811, 5, delta=0.01)
    # Check that there is no reason and both quantiles are real numbers.
    assert ok.reason_code is None and np.isfinite(ok.z_delta) and np.isfinite(ok.z_alpha)


# Start the test that checks delta and alpha are request parameters.
def test_g56_delta_alpha_are_request_parameters(monkeypatch):
    # Import the test client.
    from fastapi.testclient import TestClient
    # Import the FastAPI app that is under test.
    from app.main import app
    # Store the time range to use.
    W = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z"}
    # Set up the fake database with the normal specs.
    _modified(monkeypatch)
    # Open a test client.
    with TestClient(app) as c:
        # Loop over four bad values.
        for bad in ("0", "1", "-0.1", "1.5"):
            # Check that a bad delta is a 400 error.
            assert c.get("/api/v1/charts/10/series", params={**W, "delta": bad}).status_code == 400, bad
            # Check that a bad alpha is a 400 error.
            assert c.get("/api/v1/charts/10/series", params={**W, "alpha": bad}).status_code == 400, bad
        # Ask for the series with the default delta and read the first limit.
        a = c.get("/api/v1/charts/10/series", params=W).json()["data"]["limits"][0]
        # Ask for the series with a larger delta and read the first limit.
        b = c.get("/api/v1/charts/10/series", params={**W, "delta": 0.05}).json()["data"]["limits"][0]
    # Check that a larger allowed fraction moves the upper limit up.
    assert b["ucl"] > a["ucl"]                                   # a larger acceptable fraction nonconforming moves the upper limit up (the mean may sit closer to USL)
