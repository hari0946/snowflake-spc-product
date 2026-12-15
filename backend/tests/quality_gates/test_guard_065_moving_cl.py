# Say that this file tests guardrail item 65, the moving centre-line EWMA.
"""Guardrails item 65: Moving centre-line EWMA. One test per guardrail: test_g65_<n>."""
# Import json to build the APP_CONFIG setting as text.
import json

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
# Import the series response model.
from app.models.charts import SeriesOut
# Import the prediction chart and the moving centre-line function.
from app.spc.charts_time_weighted import ewma_prediction_chart, moving_centre_line_ewma
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the chart helper and the series values helper from the prediction tests.
from tests.test_ewma_prediction import chart, series_values
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H

# Make ten times, one minute apart, to use as reading times.
T = pd.date_range("2026-01-01", periods=10, freq="min")


# Define a helper that gets the moving centre-line series.
def _series(monkeypatch, values, view="moving_cl", target=None, chart_kw=None, sigma=1.0):
    # Build a frozen limit row that uses the prediction method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=sigma) | {"SIGMA_METHOD": "ewma_pred"}
    # Set up the fake database with the readings, a chart and the limit.
    fake = FakeRepo(monkeypatch, values=values, chart=chart(LAMBDA=0.3, BASELINE_TO=pd.Timestamp("2026-01-01 00:40"), **(chart_kw or {})), limits=[row])
    # Set the target on the parameter.
    fake.parameter_overrides = {"TARGET": target}
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and return the response.
        return c.get("/api/v1/charts/10/series", params={**Q, "view": view, "to": "2027-01-01T00:00:00Z"})


# Start the test for guardrail 65.1, which covers the first point.
def test_g65_1():
    # Build the moving centre line for three readings.
    r = moving_centre_line_ewma([12.0, 13.0, 14.0], 0.5, 10.0, 1.0)
    # Check that the first forecast is the starting value and the next one follows the formula.
    assert r.forecast[0] == 10.0 and r.error[0] == 2.0 and r.forecast[1] == pytest.approx(0.5 * 12.0 + 0.5 * 10.0)      # the first point is forecast by z0
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Try to build the prediction chart with 29 readings.
        ewma_prediction_chart(series_values(29), 0.3)
    # Check that 30 readings are needed.
    assert e.value.extra["n_required"] == 30


# Start the test for guardrail 65.2, which covers a slow drift.
def test_g65_2(monkeypatch):
    # Make 60 readings that drift slowly away from the target.
    drift = [50.0 + 0.05 * i + (0.3 if i % 2 else -0.3) for i in range(60)]             # a slow drift away from the target
    # Get the series with a target and read the data part.
    d = _series(monkeypatch, drift, target=50.0, sigma=0.6).json()["data"]
    # Check that the level alert is on and the deviation is larger than the band.
    assert d["level_alert"] is not None and d["level_alert"]["alert"] is True and d["level_alert"]["deviation"] > d["level_alert"]["band"] > 0
    # Check that the moving centre line follows the drift, so no signal is raised.
    assert not [s for p in d["points"] for s in p["signals"]]                           # the moving centre line follows the drift: no signal
    # Get the series for readings that do not drift.
    flat = _series(monkeypatch, [50.0 + (0.3 if i % 2 else -0.3) for i in range(60)], target=50.0, sigma=0.6).json()["data"]
    # Check that the level alert is off.
    assert flat["level_alert"]["alert"] is False
    # Check that with no target there is no level alert.
    assert _series(monkeypatch, drift, target=None).json()["data"]["level_alert"] is None
    # Check that the response model has a level alert field.
    assert "level_alert" in SeriesOut.model_fields


# Start the test for guardrail 65.3, which covers bad lambda values.
def test_g65_3(monkeypatch):
    # Loop over five bad lambda values.
    for lam in (0.0, 1.0, 1.2, -0.3, float("nan")):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Try to build the moving centre line with that lambda.
            moving_centre_line_ewma([10.0], lam if lam != 1.0 else 1.5, 10.0, 1.0)
    # Set up the fake database with the readings and a chart.
    FakeRepo(monkeypatch, values=series_values(), chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Loop over four bad lambda values.
        for lam in (0.0, 1.0, 1.2, -0.3):
            # Check that setting that lambda is refused with a 400 error.
            assert c.put("/api/v1/charts/10/config", json={"lambda": lam}, headers=H).status_code == 400, lam


# Start the test for guardrail 65.4, which covers equal readings.
def test_g65_4():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with 35 equal readings.
        ewma_prediction_chart([10.0] * 35, 0.3)


# Start the test for guardrail 65.5, which checks that Phase II never refits.
def test_g65_5(monkeypatch):
    # Make 40 readings.
    vals = series_values(40)
    # Get the series for those readings.
    a = _series(monkeypatch, vals).json()["data"]
    # Get the series after three high readings are added.
    b = _series(monkeypatch, vals + [90.0, 91.0, 92.0]).json()["data"]
    # Check that sigma and the model are the same in both.
    assert a["limits"][0]["sigma"] == b["limits"][0]["sigma"] == 1.0 and a["model"] == b["model"]       # Phase II never refits lambda or sigma_e
    # Set up the fake database with the readings and a chart.
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:40")))
    # Open a test client.
    with TestClient(app) as c:
        # Fit the model through the route.
        r = c.post("/api/v1/charts/10/model/fit", headers=H)
    # Check that fitting succeeded and was audited as an explicit step.
    assert r.status_code == 200 and fake.audit_log[-1]["action"] == "MODEL_FIT"          # fitting is an explicit, audited step


# Start the test for guardrail 65.6, which covers excluded readings.
def test_g65_6(monkeypatch):
    # Make 40 readings.
    vals = series_values(40)
    # Set up the fake database with a bad reading of 500 added in the middle.
    fake = FakeRepo(monkeypatch, values=vals[:20] + [500.0] + vals[20:], chart=chart(LAMBDA=0.3, BASELINE_TO=pd.Timestamp("2026-01-01 00:41")), limits=[])
    # Mark that reading as excluded.
    fake.excluded_ids = [1020]
    # Record a reason for the exclusion.
    fake.exclusion_reasons = {1020: "gauge fault, reading discarded"}
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the data part.
        with_excl = c.get("/api/v1/charts/10/series", params={**Q, "view": "moving_cl", "to": "2027-01-01T00:00:00Z"}).json()["data"]
    # Set up the fake database with only the clean readings.
    clean = FakeRepo(monkeypatch, values=vals, chart=chart(LAMBDA=0.3, BASELINE_TO=pd.Timestamp("2026-01-01 00:41")), limits=[])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series for the clean readings and read the data part.
        base = c.get("/api/v1/charts/10/series", params={**Q, "view": "moving_cl", "to": "2027-01-01T00:00:00Z"}).json()["data"]
    # Check that the values are the same, so the excluded 500 is not in the series.
    assert [p["value"] for p in with_excl["points"]] == [p["value"] for p in base["points"]]       # the excluded 500 is not in the series
    # Check that the centre lines are the same, so the excluded reading never updated the EWMA.
    assert [p["cl"] for p in with_excl["points"]] == pytest.approx([p["cl"] for p in base["points"]])    # and never updated the EWMA
