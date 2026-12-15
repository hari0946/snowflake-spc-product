# Say that this file tests guardrail item 21, the tolerance interval.
"""Guardrails item 21: Tolerance interval. One test per guardrail: test_g21_<n>."""
# Import numpy to build arrays of numbers.
import numpy as np
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient
# Import scipy statistics for the exact reference values.
from scipy import stats

# Import the error raised when there is not enough data.
from app.errors import InsufficientData
# Import the FastAPI app that is under test.
from app.main import app
# Import the pure statistics functions.
from app.spc import basic_stats
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the shared test sample A.
from tests.fixtures import SAMPLE_A

# Store the address of the tolerance interval route for parameter 1.
URL = "/api/v1/parameters/1/stats/tolerance-interval"
# Store the usual query values, a time range, a machine and a product.
Q = {"from": "2026-01-01T00:00:00Z", "to": "2026-01-02T00:00:00Z", "machine_id": "M1", "product_id": "P1"}
# Make 600 skewed random readings with a fixed seed.
SKEWED = np.random.default_rng(2).lognormal(0.0, 1.0, 600)


# Define a helper that calls the route and lets the test override parameter fields.
def _get(monkeypatch, values, params=None, **overrides):
    # Set up the fake database with the readings.
    fake = FakeRepo(monkeypatch, values=values)
    # Apply the parameter overrides, such as the spec limits.
    fake.parameter_overrides = overrides
    # Allow up to 200,000 rows in the app settings.
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "MAX_ROWS": 200000}')
    # Open a test client.
    with TestClient(app) as c:
        # Send the request over a wide time range and return the response.
        return c.get(URL, params={**Q, **(params or {}), "to": "2027-12-31T00:00:00Z"})


# Start the test for guardrail 21.1, which covers too few readings and bad inputs.
def test_g21_1(monkeypatch):
    # Call the route with four readings.
    r = _get(monkeypatch, [1.0, 2.0, 3.0, 4.0])
    # Check that it is a 422 error, with four found and five needed.
    assert r.status_code == 422 and r.json()["n_found"] == 4 and r.json()["n_required"] == 5
    # Loop over six bad coverage or confidence settings.
    for params in ({"coverage": "0"}, {"coverage": "1"}, {"confidence": "-1"}, {"coverage": "99"}, {"confidence": "95"}, {"coverage": "nan"}):
        # Call the route with that bad setting.
        r = _get(monkeypatch, SAMPLE_A, params)
        # Check that it is a 400 invalid-input error.
        assert r.status_code == 400 and r.json()["code"] == "INVALID_INPUT", params
    # Call the route with a coverage written as a percentage.
    r = _get(monkeypatch, SAMPLE_A, {"coverage": "99"})
    # Check that the error tells the user to use 0.99 instead of a percentage.
    assert "percentage" in r.json()["detail"] and "0.99" in r.json()["detail"]


# Start the test for guardrail 21.2, which covers skewed data and the distribution-free method.
def test_g21_2(monkeypatch):
    # Call the route with 100 skewed readings and read the data part.
    d = _get(monkeypatch, SKEWED[:100]).json()["data"]
    # Check that the normality warning is on and the distribution-free method needs 473 readings.
    assert d["normality_warning"] is True and d["distribution_free_available"] is False and d["distribution_free_min_n"] == 473
    # Ask for the distribution-free method with only 100 readings.
    r = _get(monkeypatch, SKEWED[:100], {"method": "distribution_free"})
    # Check that it is a 422 error that names the 473 readings needed.
    assert r.status_code == 422 and r.json()["n_found"] == 100 and r.json()["n_required"] == 473     # the required n is named
    # Ask for the distribution-free method with 500 readings.
    r = _get(monkeypatch, SKEWED[:500], {"method": "distribution_free"})
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that it succeeded and uses the distribution-free method with no k factor.
    assert r.status_code == 200 and d["k_method"] == "distribution_free" and d["k"] is None
    # Check that the interval runs from the smallest to the largest reading.
    assert d["lower"] == float(SKEWED[:500].min()) and d["upper"] == float(SKEWED[:500].max()) and d["distribution_free_available"] is True
    # Check that the function also says 473 readings are needed.
    assert basic_stats.distribution_free_min_n(0.99, 0.95) == 473


# Start the test for guardrail 21.3, which covers one-sided and two-sided factors.
def test_g21_3(monkeypatch):
    # Make an array from sample A.
    x = np.array(SAMPLE_A)
    # Work out a one-sided interval with only a lower spec limit.
    r = basic_stats.tolerance_interval(x, 0.99, 0.95, "auto", lsl=8.0, usl=None, is_one_sided=True)
    # Work out the expected one-sided factor with the noncentral t distribution.
    k1 = float(stats.nct.ppf(0.95, 9, stats.norm.ppf(0.99) * np.sqrt(10)) / np.sqrt(10))
    # Check that the method is the one-sided one and the factor matches.
    assert r.k_method == "one_sided_noncentral_t" and r.k == pytest.approx(k1, rel=1e-9)
    # Check that the lower limit is the mean minus the factor times the standard deviation and there is no upper limit.
    assert r.lower == pytest.approx(x.mean() - k1 * x.std(ddof=1), rel=1e-9) and r.upper is None
    # Work out a two-sided interval with both spec limits.
    two = basic_stats.tolerance_interval(x, 0.99, 0.95, "auto", lsl=8.0, usl=19.0, is_one_sided=False)
    # Check that the factor is different and uses the exact two-sided method.
    assert two.k != r.k and two.k_method == "exact_iso16269_6" and two.upper is not None          # the two-sided factor is not reused
    # Work out a one-sided interval with only an upper spec limit.
    u = basic_stats.tolerance_interval(x, 0.99, 0.95, "auto", lsl=None, usl=19.0, is_one_sided=True)
    # Check that there is no lower limit and the upper limit is the mean plus the factor times the standard deviation.
    assert u.lower is None and u.upper == pytest.approx(x.mean() + k1 * x.std(ddof=1), rel=1e-9)
    # Call the route with a one-sided spec and read the data part.
    d = _get(monkeypatch, SAMPLE_A, LSL=8.0, USL=None, IS_ONE_SIDED=True).json()["data"]
    # Check that the route uses the one-sided method and gives only a lower limit.
    assert d["k_method"] == "one_sided_noncentral_t" and d["upper"] is None and d["lower"] is not None


# Start the test for guardrail 21.4, which covers missing and invalid spec limits.
def test_g21_4(monkeypatch):
    # Call the route with no spec limits and read the data part.
    d = _get(monkeypatch, SAMPLE_A, LSL=None, USL=None, IS_ONE_SIDED=False).json()["data"]
    # Check that no inside-spec result is given and the reason says the spec limits are missing.
    assert d["inside_spec"] is None and d["reason_code"] == "SPEC_LIMITS_MISSING"
    # Loop over two bad spec pairs, reversed and equal.
    for lsl, usl in ((19.0, 8.0), (8.0, 8.0)):
        # Call the route with those spec limits.
        r = _get(monkeypatch, SAMPLE_A, LSL=lsl, USL=usl, IS_ONE_SIDED=False)
        # Check that it is a 409 error about invalid spec limits.
        assert r.status_code == 409 and r.json()["code"] == "INVALID_SPEC_LIMITS"


# Start the test for guardrail 21.5, which covers fallback when the exact method fails.
def test_g21_5(monkeypatch):
    # Make an array from sample A.
    x = np.array(SAMPLE_A)
    # Work out the interval with the exact method.
    ok = basic_stats.tolerance_interval(x, 0.99, 0.95, "exact")
    # Check that no fallback was used and the exact method was applied.
    assert ok.method_fallback is False and ok.k_method == "exact_iso16269_6"
    # a failing integration: Howe's value is used and the response says so
    # Replace the exact factor function with one that raises an error.
    monkeypatch.setattr(basic_stats, "tolerance_factor_exact", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no convergence")))
    # Work out the interval again with the exact method.
    r = basic_stats.tolerance_interval(x, 0.99, 0.95, "exact")
    # Check that it fell back to the Howe method and says so.
    assert r.method_fallback is True and r.k_method == "howe" and r.k == r.k_howe and r.k_exact is None
    # a time budget stops the integration
    # Undo all patches so the real function is back.
    monkeypatch.undo()
    # Expect a timeout error in the next block.
    with pytest.raises(TimeoutError):
        # Ask for the exact factor with a time budget of zero.
        basic_stats.tolerance_factor_exact(10, 0.99, 0.95, budget_seconds=0.0)
    # Work out the interval with a zero time budget.
    r = basic_stats.tolerance_interval(x, 0.99, 0.95, "exact", budget_seconds=0.0)
    # Check that it fell back to the Howe method.
    assert r.method_fallback is True and r.k_method == "howe"
    # not a fallback when Howe was the requested method anyway
    # Check that asking for Howe directly is not counted as a fallback.
    assert basic_stats.tolerance_interval(x, 0.99, 0.95, "howe", budget_seconds=0.0).method_fallback is False


# Start the test for guardrail 21.6, which checks where the heavy work runs.
def test_g21_6(monkeypatch):
    # Import the executor module that runs heavy jobs.
    from app import executor
    # Create a dictionary to record what the spy sees.
    seen = {}
    # Keep the real heavy-job function so the spy can call it.
    real = executor.run_heavy

    # Define a spy function that records the job name and then runs the real one.
    async def spy(fn, *args):
        # Record the name of the job that was sent to the heavy executor.
        seen["heavy"] = fn.__name__
        # Run the real function and return its result.
        return await real(fn, *args)

    # Replace the real heavy-job function with the spy.
    monkeypatch.setattr(executor, "run_heavy", spy)
    # Call the route with the exact method.
    d = _get(monkeypatch, SAMPLE_A, {"method": "exact"})
    # Check that it succeeded and the exact calculation went to the process pool.
    assert d.status_code == 200 and seen.get("heavy") == "tolerance_interval"                    # the exact integration runs in the process pool
    # Clear the record.
    seen.clear()
    # Call the route with the cheap Howe method.
    d = _get(monkeypatch, SKEWED[:100], {"method": "howe"})
    # Check that it succeeded and no heavy job was used.
    assert d.status_code == 200 and "heavy" not in seen                                          # cheap path stays on the threadpool
