# Say that this file tests guardrail item 64, the EWMA prediction chart.
"""Guardrails item 64: EWMA prediction chart. One test per guardrail: test_g64_<n>."""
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
# Import the constants module.
from app.spc import constants
# Import the lambda bounds, the prediction chart and the lambda fitting function.
from app.spc.charts_time_weighted import PRED_LAMBDA_BOUNDS, ewma_prediction_chart, fit_ewma_lambda
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values.
from tests.test_charts_api import Q
# Import the chart helper and the series values helper from the prediction tests.
from tests.test_ewma_prediction import chart, series_values
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Start the test for guardrail 64.1, which covers too little data.
def test_g64_1(monkeypatch):
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Try to build the chart with 29 readings.
        ewma_prediction_chart(series_values(29), 0.3)
    # Check that 30 readings are needed and the error is a 422.
    assert e.value.extra["n_required"] == 30 and e.value.status_code == 422
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData):
        # Try to fit lambda with 29 readings.
        fit_ewma_lambda(series_values(29))
    # Set up the fake database with 29 readings and a chart.
    FakeRepo(monkeypatch, values=series_values(29), chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:29")))
    # Open a test client.
    with TestClient(app) as c:
        # Check that fitting the model is refused with a 422 error.
        assert c.post("/api/v1/charts/10/model/fit", headers=H).status_code == 422


# Start the test for guardrail 64.2, which covers the lambda bounds.
def test_g64_2(monkeypatch):
    # Check that the lambda bounds are 0.05 and 0.95.
    assert PRED_LAMBDA_BOUNDS == (0.05, 0.95)
    # Set up the fake database with the readings and a chart.
    FakeRepo(monkeypatch, values=series_values(), chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Loop over five lambda values outside the bounds.
        for lam in (0.04, 0.96, 1.0, 0.0, -0.1):
            # Try to set that lambda.
            r = c.put("/api/v1/charts/10/config", json={"lambda": lam}, headers=H)
            # Check that it is refused with a 400 error.
            assert r.status_code == 400, lam
        # Loop over three lambda values inside the bounds.
        for lam in (0.05, 0.5, 0.95):
            # Check that each is accepted.
            assert c.put("/api/v1/charts/10/config", json={"lambda": lam}, headers=H).status_code == 200, lam
    # Fit lambda to the series.
    fit = fit_ewma_lambda(series_values())
    # Check that the fitted value is within the bounds.
    assert PRED_LAMBDA_BOUNDS[0] <= fit.lam <= PRED_LAMBDA_BOUNDS[1]


# Start the test for guardrail 64.3, which covers a random walk.
def test_g64_3(monkeypatch):
    # Make a random walk of 400 readings.
    rw = list(50 + np.cumsum(np.random.default_rng(3).normal(0, 1, 400)))                 # a random walk: the fit runs to the upper bound
    # Fit lambda to the random walk.
    fit = fit_ewma_lambda(rw)
    # Check that the fit ran to the upper bound.
    assert fit.at_bound and fit.bound == "upper"
    # Set up the fake database with the random walk and a chart.
    FakeRepo(monkeypatch, values=rw, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 07:00")))
    # Open a test client.
    with TestClient(app) as c:
        # Fit the model through the route.
        r = c.post("/api/v1/charts/10/model/fit", headers=H)
    # Check that it succeeded and warns about a random walk.
    assert r.status_code == 200 and r.json()["data"]["warnings"] == ["RANDOM_WALK"]
    # Set up the fake database with the random walk and a chart with lambda 0.95.
    FakeRepo(monkeypatch, values=rw, chart=chart(LAMBDA=0.95, BASELINE_TO=pd.Timestamp("2026-01-01 07:00")), limits=[])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series over a wide time range and read the data part.
        d = c.get("/api/v1/charts/10/series", params={**Q, "to": "2027-01-01T00:00:00Z"}).json()["data"]
    # Check that the random walk warning is present.
    assert "RANDOM_WALK" in d["warnings"]
    # Set up the fake database with a normal series and a chart with lambda 0.3.
    FakeRepo(monkeypatch, values=series_values(), chart=chart(LAMBDA=0.3), limits=[])
    # Open a test client.
    with TestClient(app) as c:
        # Check that the random walk warning is not present.
        assert "RANDOM_WALK" not in c.get("/api/v1/charts/10/series", params=Q).json()["data"]["warnings"]


# Start the test for guardrail 64.4, which covers the sigma estimate.
def test_g64_4():
    # Make 60 readings.
    x = np.array(series_values(60))
    # Build the prediction chart with lambda 0.3.
    base = ewma_prediction_chart(x, 0.3)
    # Get the prediction errors.
    e = np.asarray(base.error)
    # Check that sigma-e equals the moving range of the errors over d2.
    assert base.sigma_e == pytest.approx(float(np.mean(np.abs(np.diff(e))) / constants.d2(2)), rel=1e-12)       # MR-bar of the errors / d2(2)
    # Copy the readings.
    old = x.copy()
    # Add one big outlier.
    old[30] += 15.0                                                                    # one outlier
    # Build the chart for the outlier readings.
    out = ewma_prediction_chart(old, 0.3)
    # Get the prediction errors of that chart.
    e2 = np.asarray(out.error)
    # Define the root mean square estimator, which must not be used.
    rms = lambda v: float(np.sqrt(np.sum(v * v) / len(v)))                              # noqa: E731  sqrt(SSE / n): the estimator that must NOT be used
    # Check that the outlier inflates sigma-e less than the root mean square estimate.
    assert out.sigma_e / base.sigma_e < rms(e2) / rms(e)                               # the outlier inflates sigma_e less than sqrt(SSE / n)
    # Check that sigma-e is not close to the root mean square value.
    assert out.sigma_e != pytest.approx(rms(e2), rel=0.05)


# Start the test for guardrail 64.5, which covers equal readings.
def test_g64_5():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with 40 equal readings.
        ewma_prediction_chart([10.0] * 40, 0.3)
    # Make 35 readings that are all the same.
    flat = [5.0 + 0.0 * i for i in range(35)]
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with those readings.
        fit_ewma_lambda(flat) if False else ewma_prediction_chart(flat, 0.5, z0=5.0)


# Start the test for guardrail 64.6, which covers a fit that fails.
def test_g64_6(monkeypatch):
    # Import the optimiser error type.
    from app.errors import OptimiserFailed
    # Import the time-weighted charts module under a short name.
    from app.spc import charts_time_weighted as tw
    # Expect an optimiser error in the next block.
    with pytest.raises(OptimiserFailed) as e:
        # Try to fit lambda with no time allowed.
        fit_ewma_lambda(series_values(), max_seconds=0.0)
    # Check that it is a 422 error with a timeout reason.
    assert e.value.status_code == 422 and e.value.code == "OPTIMISER_FAILED" and e.value.extra["reason_code"] == "TIMEOUT"
    # Check that the iteration limit is 40 and the time limit is positive.
    assert tw.FIT_MAX_ITERATIONS == 40 and tw.FIT_MAX_SECONDS > 0
    # Replace the error function with one that gives not-a-number values.
    monkeypatch.setattr(tw, "_prediction_errors", lambda x, l, z0: ([0.0] * len(x), [float("nan")] * len(x), [0.0] * len(x)))
    # Expect an optimiser error in the next block.
    with pytest.raises(OptimiserFailed) as e:
        # Try to fit lambda.
        fit_ewma_lambda(series_values())
    # Check that the reason is that the values are not finite.
    assert e.value.extra["reason_code"] == "NON_FINITE"
    # Undo all patches so the real function is back.
    monkeypatch.undo()
    # Set up the fake database with the series and a chart.
    FakeRepo(monkeypatch, values=series_values(), chart=chart())
    # Set the time limit to zero.
    monkeypatch.setattr(tw, "FIT_MAX_SECONDS", 0.0)
    # Set the default time limit of the fit function to zero.
    monkeypatch.setattr(tw.fit_ewma_lambda, "__defaults__", (None, tw.PRED_MIN_N, 0.0))
    # Open a test client.
    with TestClient(app) as c:
        # Fit the model through the route.
        r = c.post("/api/v1/charts/10/model/fit", headers=H)
    # Check that it is a 422 error with the optimiser-failed code and a timeout reason.
    assert r.status_code == 422 and r.json()["code"] == "OPTIMISER_FAILED" and r.json()["reason_code"] == "TIMEOUT"
