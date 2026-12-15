# Say that this file tests guardrail item 59, the EWMA steady-state limits.
"""Guardrails item 59: EWMA steady-state limits. One test per guardrail: test_g59_<n>."""
# Import numpy to check numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the zero-variance error type.
from app.errors import ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the EWMA chart function, the steady-state function and the design checker.
from app.spc.charts_time_weighted import ewma_chart, ewma_steady_state_limits as ss, validate_design
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the chart helper and the frozen series helper from the EWMA tests.
from tests.test_ewma import chart, frozen_series


# Start the test for guardrail 59.1, which covers bad lambda values.
def test_g59_1(monkeypatch):
    # Loop over five bad lambda values.
    for lam in (0.0, 0.009, -0.1, 1.2, float("nan")):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Ask for the steady-state limits with that lambda.
            ss(13.0, 1.5, lam, 3.0)
    # Check that the smallest allowed lambda works.
    ss(13.0, 1.5, 0.01, 3.0)
    # Set up the fake database with five readings and a chart.
    FakeRepo(monkeypatch, values=[10.0] * 5, chart=chart(LAMBDA=None, EWMA_L=None))
    # Open a test client.
    with TestClient(app) as c:
        # Loop over four bad lambda values.
        for lam in (0.005, 1.2, 0, -1):
            # Check that setting that lambda is refused with a 400 error.
            assert c.put("/api/v1/charts/10/config", json={"lambda": lam}, headers={"X-User": "a", "X-Role": "quality_engineer"}).status_code == 400, lam


# Start the test for guardrail 59.2, which covers a sigma of zero.
def test_g59_2():
    # Loop over the sigma values to check.
    for sigma in (0.0,):
        # Expect a zero-variance error in the next block.
        with pytest.raises(ZeroVariance):
            # Ask for the limits with a sigma of zero.
            ss(13.0, sigma, 0.2, 3.0)
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Ask for the limits with a sigma that is not-a-number.
        ss(13.0, float("nan"), 0.2, 3.0)
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Build the chart with a sigma of zero and the steady-state limit form.
        ewma_chart([13.0, 13.2], pd.date_range("2026-01-01", periods=2, freq="min"), 13.0, 0.0, 0.2, 3.0, limit_form="steady_state")


# Start the test for guardrail 59.3, which covers the switch to steady state.
def test_g59_3(monkeypatch):
    # Make 20 readings.
    vals = [13.0 + (i % 3) * 0.1 for i in range(20)]
    # Make 20 times, one minute apart.
    t = pd.date_range("2026-01-01", periods=20, freq="min")
    # Build the chart with the steady-state limit form.
    r = ewma_chart(vals, t, 13.0, 1.5, 0.2, 3.0, limit_form="steady_state")
    # Build the chart with the exact limit form.
    ex = ewma_chart(vals, t, 13.0, 1.5, 0.2, 3.0)
    # Work out the index where the limits converge.
    conv = ss(13.0, 1.5, 0.2, 3.0).converged_at_i                                       # 9
    # Check that it is 9.
    assert conv == 9
    # Check that before that index the steady-state chart uses the exact limits.
    assert r.ucl[:conv - 1] == ex.ucl[:conv - 1]                                        # before converged_at_i: the route switches to the exact limits
    # Check that from that index on the limits are constant.
    assert all(abs(u - 14.5) < 1e-12 for u in r.ucl[conv - 1:])                         # from converged_at_i on: the constant steady-state limits
    # Build a frozen limit row that uses the EWMA method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5) | {"SIGMA_METHOD": "ewma_mr"}
    # Set up the fake database with the readings, the chart and the limit.
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series with the steady-state limit form.
        d = c.get("/api/v1/charts/10/series", params={**Q, "limit_form": "steady_state", "to": "2026-01-02T00:00:00Z"}).json()["data"]
    # Check that the first point has a different limit and the converged point has the constant one.
    assert d["points"][0]["ucl"] != 14.5 and d["points"][conv - 1]["ucl"] == pytest.approx(14.5) and d["design"]["converged_at_i"] == conv


# Start the test for guardrail 59.4, which covers bad L values.
def test_g59_4():
    # Loop over four bad L values.
    for L in (0.0, -1.0, float("nan"), float("inf")):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Ask for the steady-state limits with that L.
            ss(13.0, 1.5, 0.2, L)
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Check the design with that L.
            validate_design(0.2, L)
    # Check that a normal L gives an upper limit above the centre line.
    assert ss(13.0, 1.5, 0.2, 2.962).ucl > 13.0


# Start the test for guardrail 59.5, which checks that the function is pure.
def test_g59_5():
    # Work out the limits once.
    a = ss(13.0, 1.5, 0.2, 3.0)
    # Work out the limits again.
    b = ss(13.0, 1.5, 0.2, 3.0)
    # Check that both are equal and match the formula.
    assert a == b and a.ucl == pytest.approx(13.0 + 3.0 * 1.5 * np.sqrt(0.2 / 1.8))        # pure: same input, same output, nothing stored
    # Import inspect to read source code.
    import inspect
    # Import the time-weighted charts module.
    from app.spc import charts_time_weighted as m
    # Read the source code of the steady-state function.
    src = inspect.getsource(m.ewma_steady_state_limits)
    # Check that it uses no global variable and does not touch the repo.
    assert "global " not in src and "repo" not in src
