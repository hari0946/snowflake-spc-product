# Say that this file tests guardrail item 42, the individuals chart.
"""Guardrails item 42: I chart (individuals). One test per guardrail: test_g42_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the two error types the chart can raise.
from app.errors import InsufficientData, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the individuals chart function under the short name ic.
from app.spc.charts_variables import i_chart_individuals as ic
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the shared test sample E.
from tests.fixtures import SAMPLE_E
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the headers and the series helper from the individuals chart tests.
from tests.test_i_chart import H, series


# Start the test for guardrail 42.1, which covers too little data and zero spread.
def test_g42_1(monkeypatch):
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Try to build the chart with one reading.
        ic([5.0])
    # Check that it is a 422 error.
    assert e.value.status_code == 422
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with six equal readings.
        ic([5.0] * 6)
    # Set up the fake database with one reading and a chart.
    FakeRepo(monkeypatch, values=[5.0], chart=chart_row())
    # Open a test client.
    with TestClient(app) as c:
        # Check that freezing the limits is refused with a 422 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


# Start the test for guardrail 42.2, which covers the autocorrelation warning.
def test_g42_2(monkeypatch):
    # Create a random number generator with a fixed seed.
    rng = np.random.default_rng(5)
    # Start with 60 zeros.
    ar = np.zeros(60)
    # Loop over each position after the first.
    for i in range(1, 60):
        # Make each value depend on the previous one plus a random number.
        ar[i] = 0.8 * ar[i - 1] + rng.normal()
    # Make 60 independent random readings.
    noise = rng.normal(size=60)
    # Import pandas to build timestamps.
    import pandas as pd
    # Define a helper that builds a chart whose baseline holds all 60 readings.
    wide = lambda: chart_row(BASELINE_TO=pd.Timestamp("2026-01-01 02:00"))      # noqa: E731  the baseline holds all 60 readings
    # Get the autocorrelation result for the dependent readings.
    a = series(monkeypatch, 10 + ar, chart=wide()).json()["data"]["autocorrelation"]
    # Get the autocorrelation result for the independent readings.
    b = series(monkeypatch, 10 + noise, chart=wide()).json()["data"]["autocorrelation"]
    # Check that the first warns with a large lag-1 value and the second does not.
    assert a["warning"] is True and abs(a["r1"]) > 0.5 and b["warning"] is False


# Start the test for guardrail 42.3, which covers the normality warning.
def test_g42_3(monkeypatch):
    # Make 60 skewed readings.
    skewed = list(np.random.default_rng(4).lognormal(0, 1.0, 60))
    # Get the series for flat, regular readings.
    flat = series(monkeypatch, [10 + (i % 7) * 0.3 for i in range(60)]).json()["data"]
    # Get the series for the skewed readings.
    sk = series(monkeypatch, skewed).json()["data"]
    # Check that the normality warning is on for the skewed readings.
    assert sk["normality_warning"] is True
    # Check that the warning does not change the limits.
    assert sk["limits"][0]["ucl"] == flat["limits"][0]["ucl"] and sk["limits"][0]["cl"] == flat["limits"][0]["cl"]     # limits unchanged by the warning


# Start the test for guardrail 42.4, which covers mixed streams.
def test_g42_4(monkeypatch):
    # Set up the fake database with ten readings and a chart.
    fake = FakeRepo(monkeypatch, values=[10.0 + i * 0.1 for i in range(10)], chart=chart_row(), limits=[])
    # Keep the real fetch function.
    orig = fake._fetch_measurements

    # Define a replacement fetch function.
    async def two(*a, **k):
        # Get the real result.
        res = await orig(*a, **k)
        # Copy its table of readings.
        df = res.frame.copy()
        # Change the product of the first three readings to another product.
        df.loc[df.index[:3], "PRODUCT_ID"] = "OTHER"
        # Return a result of the same type with the changed table.
        return type(res)(df, res.query_id)

    # Replace the fetch function with the replacement.
    monkeypatch.setattr("app.db.repo.fetch_measurements", two)
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series.
        r = c.get("/api/v1/charts/10/series", params=Q)
    # Check that it is a 400 error saying the streams are mixed.
    assert r.status_code == 400 and r.json()["code"] == "MIXED_STREAMS"


# Start the test for guardrail 42.5, which covers bad sigma methods.
def test_g42_5(monkeypatch):
    # Loop over four bad method names.
    for bad in ("sloppy", "MR", "overall", ""):
        # Set up the fake database with 30 readings and a chart.
        FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 for i in range(30)], chart=chart_row())
        # Open a test client.
        with TestClient(app) as c:
            # Try to freeze the limits with that method.
            r = c.post(f"/api/v1/charts/10/limits/freeze?sigma_method={bad}", headers=H)
        # Check that it is a 400 error.
        assert r.status_code == 400, (bad, r.status_code, r.text)
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Try to build the chart with a method that does not exist.
        ic([1.0, 2.0, 4.0], "sloppy")


# Start the test for guardrail 42.6, which covers who may freeze limits.
def test_g42_6(monkeypatch):
    # Set up the fake database with 30 readings and a chart.
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 for i in range(30)], chart=chart_row())
    # Open a test client.
    with TestClient(app) as c:
        # Check that a viewer is refused with a 403 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "viewer"}).status_code == 403
        # Freeze the limits as a quality engineer.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that a new limit was created and exactly one was saved.
    assert r.status_code == 201 and len(fake.inserted_limits) == 1
    # Check that the audit log names the user alice.
    assert [a["actor"] for a in fake.audit_log if a["action"] == "LIMITS_FREEZE"] == ["alice"]
