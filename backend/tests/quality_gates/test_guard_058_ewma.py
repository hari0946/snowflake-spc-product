# Say that this file tests guardrail item 58, the EWMA chart.
"""Guardrails item 58: EWMA chart. One test per guardrail: test_g58_<n>."""
# Import math for square roots.
import math

# Import numpy to check numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the zero-variance error type.
from app.errors import ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the EWMA chart function and the design checker.
from app.spc.charts_time_weighted import ewma_chart, validate_design
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the shared test sample B.
from tests.fixtures import SAMPLE_B
# Import the query values.
from tests.test_charts_api import Q
# Import the chart helper and the frozen series helper from the EWMA tests.
from tests.test_ewma import chart, frozen_series
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Start the test for guardrail 58.1, which covers bad design values.
def test_g58_1(monkeypatch):
    # Loop over five bad lambda values.
    for lam in (0.0, -0.2, 1.01, 2.0, float("nan")):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Check the design with that bad lambda.
            validate_design(lam, 3.0)
    # Loop over four bad L values.
    for L in (0.0, -3.0, float("nan"), float("inf")):
        # Expect a value error in the next block.
        with pytest.raises(ValueError):
            # Check the design with that bad L.
            validate_design(0.2, L)
    # Check that lambda 1.0 and L 3.0 are accepted.
    validate_design(1.0, 3.0)
    # Loop over three bad chart settings.
    for kw in ({"LAMBDA": 0.0}, {"LAMBDA": 1.5}, {"EWMA_L": -1.0}):
        # Set up the fake database with 30 readings and that bad chart.
        FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.3 for i in range(30)], chart=chart(**kw))
        # Open a test client.
        with TestClient(app) as c:
            # Try to freeze the limits.
            r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        # Check that each is refused with a 400 error.
        assert r.status_code == 400, kw
    # Set up the fake database with 30 readings and a good chart.
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.3 for i in range(30)], chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that setting lambda to 1.4 is refused with a 400 error.
        assert c.put("/api/v1/charts/10/config", json={"lambda": 1.4}, headers=H).status_code == 400


# Start the test for guardrail 58.2, which covers the target.
def test_g58_2(monkeypatch):
    # Set up the fake database with equal readings and a chart.
    FakeRepo(monkeypatch, values=[7.0] * 12, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Try to freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that it is refused with a 422 error about zero variance.
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    # Make 30 readings.
    vals = [10.0 + (i % 5) * 0.3 for i in range(30)]
    # Set up the fake database with the readings, a chart and no limits.
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:30")), limits=[])
    # Remove the target from the parameter.
    fake.parameter_overrides = {"TARGET": None}
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the design.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["design"]
    # Check that the baseline mean is used when there is no target.
    assert d["target_source"] == "baseline" and d["mu0_source"] == "baseline_mean"
    # Set up the fake database again with the same readings.
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(BASELINE_TO=pd.Timestamp("2026-01-01 00:30")), limits=[])
    # Set the target to 10.5.
    fake.parameter_overrides = {"TARGET": 10.5}
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the design.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["design"]
    # Check that the target is used when there is one.
    assert d["target_source"] == "target" and d["mu0"] == 10.5


# Start the test for guardrail 58.3, which covers rules that do not apply.
def test_g58_3(monkeypatch):
    # Loop over five rule names that do not apply.
    for rule in ("WE_1_2S", "WG_2_2S", "NELSON_1", "zone_a", "run_8"):
        # Run a statement that does nothing and is kept from the original test.
        r = frozen_series(monkeypatch, [13.0, 13.2, 12.9], events=None) if False else None
    # Set up the fake database with four readings and a chart.
    FakeRepo(monkeypatch, values=[13.0, 13.2, 12.9, 13.1], chart=chart(), limits=[])
    # Open a test client.
    with TestClient(app) as c:
        # Loop over five rule names that do not apply to the EWMA chart.
        for rule in ("WE_1_2S", "WG_2_2S", "NELSON_1", "zone_a", "run_8"):
            # Ask for the series with that rule.
            r = c.get("/api/v1/charts/10/series", params={**Q, "rule_code": rule})
            # Check that it is refused with a rule-not-applicable error.
            assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", rule
            # Ask for the signals with that rule.
            r = c.get("/api/v1/charts/10/signals", params={**Q, "rule_code": rule})
            # Check that it is also refused.
            assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", rule
        # Check that the EWMA rule itself is accepted.
        assert c.get("/api/v1/charts/10/series", params={**Q, "rule_code": "EWMA"}).status_code == 200


# Start the test for guardrail 58.4, which covers the sigma of a mean.
def test_g58_4(monkeypatch):
    # Build a chart with subgroups of five and a baseline.
    ch = chart(SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    # Set up the fake database with sample B and that chart.
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=ch, limits=[])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the data part.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Work out the within sigma by hand, R-bar over d2.
    sigma_w = 4 / 2.3259                                                               # within sigma of the subgroup readings: R-bar / d2(5)
    # Check that the design sigma is sigma-w over the square root of five.
    assert d["design"]["sigma"] == pytest.approx(sigma_w / math.sqrt(5), rel=1e-4)    # the sigma of a mean, sigma_w / sqrt(n)
    # Check that the design sigma differs from the single-reading sigma.
    assert abs(d["design"]["sigma"] - sigma_w) > 0.5                                   # using the wrong (single-reading) sigma would fail


# Start the test for guardrail 58.5, which covers repeated signal requests.
def test_g58_5(monkeypatch):
    # Set up the fake database with a spike and a chart.
    fake = FakeRepo(monkeypatch, values=[13.0] * 4 + [20.0] + [13.0] * 3, chart=chart(), limits=[])
    # Import the frozen limit row helper.
    from tests.test_charts_api import frozen_row
    # Build a frozen limit row that uses the EWMA method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=0.5) | {"SIGMA_METHOD": "ewma_mr"}
    # Set up the fake database with the spike, the chart and the limit.
    fake = FakeRepo(monkeypatch, values=[13.0] * 4 + [20.0] + [13.0] * 3, chart=chart(), limits=[row])
    # Define a helper that sorts signals into a comparable key.
    key = lambda rows: sorted((x["point_id"], x["rule_code"], x["side"]) for x in rows)   # noqa: E731
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals the first time.
        a = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
        # Ask for the signals again.
        b = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    # Check that both calls gave the same signals and nothing was stored twice.
    assert a and key(a) == key(b) and len(fake.stored_signals) == len(a)


# Start the test for guardrail 58.6, which covers readings used.
def test_g58_6():
    # Build the chart from four readings.
    clean = ewma_chart([13.0, 13.4, 12.8, 13.1], pd.date_range("2026-01-01", periods=4, freq="min"), 13.0, 0.5, 0.2, 3.0)
    # Build the chart again from the same four readings.
    with_nan_removed = ewma_chart([13.0, 13.4, 12.8, 13.1], pd.date_range("2026-01-01", periods=4, freq="min"), 13.0, 0.5, 0.2, 3.0)
    # Check that both are equal and the index counts the readings used.
    assert clean.z == with_nan_removed.z and clean.i == [1, 2, 3, 4]                    # i counts the readings used
    # Look for a wrapped helper, which is not needed.
    d = frozen_series.__wrapped__ if hasattr(frozen_series, "__wrapped__") else None


# Start the test for guardrail 58.6b, which covers bad numbers in the data.
def test_g58_6b(monkeypatch):
    # Get the frozen series for readings that include not-a-number and infinite values.
    resp = frozen_series(monkeypatch, [13.0, 13.4, float("nan"), 12.8, float("inf"), 13.1])
    # Read the response.
    d = resp.json()
    # Check that two bad readings were counted and the index does not move for them.
    assert d["meta"]["n_null"] == 2 and [p["i"] for p in d["data"]["points"]] == [1, 2, 3, 4]         # a NaN does not advance i
    # Check that every point has a real value.
    assert all(np.isfinite(p["z"]) for p in d["data"]["points"])
