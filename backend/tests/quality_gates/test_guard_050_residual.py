# Say that this file tests guardrail item 50, the residual chart for slow-moving data.
"""Guardrails item 50: Residual chart for slow-moving data. One test per guardrail: test_g50_<n>."""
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
# Import the residual chart function under the short name res.
from app.spc.charts_variables import residual_chart_for_slow_moving_data as res
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values.
from tests.test_charts_api import Q
# Import the headers and helpers from the residual chart tests.
from tests.test_residual_chart import H, ar1, chart, freeze, series


# Start the test for guardrail 50.1, which covers data the model does not suit.
def test_g50_1(monkeypatch):
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Try to build the chart with 29 readings.
        res(ar1(n=29))
    # Check that 30 readings are needed and the error is a 422.
    assert e.value.extra["n_required"] == 30 and e.value.status_code == 422
    # Try to freeze limits with 29 readings.
    r = freeze(monkeypatch, ar1(n=29))
    # Check that it is a 422 error.
    assert r.status_code == 422
    # Make a random walk, which wanders and does not stay near a level.
    rw = 50 + np.cumsum(np.random.default_rng(3).normal(0, 1, 40))                      # a random walk: phi near 1 and a wandering level
    # Try to freeze limits for the random walk.
    r = freeze(monkeypatch, rw)
    # Check that it is a 409 error saying the model is not suitable.
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_SUITABLE"
    # Make readings with a steady upward trend.
    trend = [50 + 0.3 * i + np.random.default_rng(1).normal(0, 0.2) for i in range(40)]
    # Try to freeze limits for the trending readings.
    r = freeze(monkeypatch, trend)
    # Check that it is also a 409 error saying the model is not suitable.
    assert r.status_code == 409 and r.json()["code"] == "MODEL_NOT_SUITABLE"
    # Check that a good slow-moving series passes the model check.
    assert res(ar1(seed=1)).phi_ok is True


# Start the test for guardrail 50.2, which covers a sigma of zero.
def test_g50_2(monkeypatch):
    # Make readings that alternate between two values.
    x = 50 + np.tile([0.0, 1.0], 20)                                                      # residuals can be reproduced exactly: sigma_e = 0
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart where the residuals are all zero.
        res(50 + 0.5 * np.arange(40) * 0)
    # Try to freeze limits with equal readings.
    r = freeze(monkeypatch, [7.0] * 40)
    # Check that it is a 422 error about zero variance.
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


# Start the test for guardrail 50.3, which covers uneven sampling.
def test_g50_3(monkeypatch):
    # Make a standard slow-moving series.
    base = ar1()
    # Set up the fake database with the series and a chart.
    fake = FakeRepo(monkeypatch, values=base, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-02")), limits=[])
    # Keep the real fetch function.
    orig = fake._fetch_measurements

    # Define a replacement fetch function that spaces readings unevenly.
    async def uneven(*a, **k):
        # Get the real result.
        r = await orig(*a, **k)
        # Copy its table of readings.
        df = r.frame.copy()
        # Change the times so the gaps become much longer after the first 20 readings.
        df["MEASURED_AT"] = [pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=i if i < 20 else 19 + (i - 19) * 30) for i in range(len(df))]
        # Return a result of the same type with the changed table.
        return type(r)(df, r.query_id)

    # Replace the fetch function with the replacement.
    monkeypatch.setattr("app.db.repo.fetch_measurements", uneven)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series over a wide time range and read the data part.
        d = c.get("/api/v1/charts/10/series", params={"from": "2026-01-01T00:00:00Z", "to": "2026-01-03T00:00:00Z"}).json()["data"]
    # Check that the irregular sampling warning is present.
    assert "IRREGULAR_SAMPLING" in d["warnings"]
    # Get the series for normal spacing and read the data part.
    d = series(monkeypatch, ar1()).json()["data"]
    # Check that the warning is not present.
    assert "IRREGULAR_SAMPLING" not in d["warnings"]


# Start the test for guardrail 50.4, which covers equal readings.
def test_g50_4(monkeypatch):
    # Loop over equal readings and nearly equal readings.
    for vals in ([5.0] * 40, [5.0] * 39 + [5.0000000001]):
        # Try to freeze limits with those readings.
        r = freeze(monkeypatch, vals)
        # Check that it is a 422 or 409 error with a code and a detail.
        assert r.status_code in (422, 409) and set(r.json()) >= {"code", "detail"}, r.text
        # Check that the message does not show a stack trace or a maths library error.
        assert "LinAlg" not in r.text and "Traceback" not in r.text
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with 35 equal readings.
        res([3.0] * 35)


# Start the test for guardrail 50.5, which covers freezing and a fixed model.
def test_g50_5(monkeypatch):
    # Set up the fake database with a series and a chart.
    fake = FakeRepo(monkeypatch, values=ar1(), chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that a limit was created with a constants version and the autoregressive residual method.
    assert r.status_code == 201 and fake.inserted_limits[0]["constants_version"] and fake.inserted_limits[0]["sigma_method"] == "ar1_residual"
    # Get the fitted model for the series.
    a = series(monkeypatch, ar1()).json()["data"]["model"]
    # Get the fitted model after more readings are added.
    b = series(monkeypatch, list(ar1()) + [60.0, 61.0, 70.0]).json()["data"]["model"]
    # Check that both are the same and contain phi, c and sigma-e.
    assert a == b and set(a) >= {"phi", "c", "sigma_e"}                                  # more readings later: the fitted model is unchanged


# Start the test for guardrail 50.6, which covers who may freeze limits.
def test_g50_6(monkeypatch):
    # Set up the fake database with a series and a chart.
    fake = FakeRepo(monkeypatch, values=ar1(), chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that a viewer is refused with a 403 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "viewer"}).status_code == 403
        # Check that a bad sigma method is refused with a 400 or 409 error.
        assert c.get("/api/v1/charts/10/series", params={**Q, "sigma_method": "x"}).status_code in (400, 409)
        # Check that a quality engineer can freeze the limits.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 201
    # Check that the audit log names the user alice.
    assert [a["actor"] for a in fake.audit_log if a["action"] == "LIMITS_FREEZE"] == ["alice"]
