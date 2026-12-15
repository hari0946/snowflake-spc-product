# Say that this file tests guardrail item 43, the individuals chart with overall limits.
"""Guardrails item 43: I chart with overall limits. One test per guardrail: test_g43_<n>."""
# Import numpy to work with arrays of numbers.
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
# Import the series response model.
from app.models.charts import SeriesOut
# Import the advisor module that suggests charts.
from app.spc import advisor
# Import the overall limits chart function under the short name io.
from app.spc.charts_variables import i_chart_with_overall_limits as io
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values.
from tests.test_charts_api import Q
# Import the headers, the chart helper and the series helper from the overall chart tests.
from tests.test_i_overall import H, ch, series


# Define a helper that builds a chart whose baseline holds many readings.
def wide(**kw):
    # Return the chart row with a baseline up to 2 am and any extras.
    return ch(BASELINE_TO=pd.Timestamp("2026-01-01 02:00"), **kw)


# Start the test for guardrail 43.1, which covers trial limits and zero spread.
def test_g43_1():
    # Make 60 readings.
    vals = [10.0 + (i % 5) * 0.3 for i in range(60)]
    # Check that 29 readings are a trial and 30 are not.
    assert io(vals[:29]).is_trial is True and io(vals[:30]).is_trial is False
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with 35 equal readings.
        io([4.0] * 35)


# Start the test for guardrail 43.2, which covers a step change in the baseline.
def test_g43_2(monkeypatch):
    # Make readings with a step from about 10 to about 14.
    step = [10.0 + (i % 3) * 0.1 for i in range(30)] + [14.0 + (i % 3) * 0.1 for i in range(30)]                # a step change in the baseline
    # Get the series and read the data part.
    d = series(monkeypatch, step, chart=wide()).json()["data"]
    # Check that the baseline runs test failed warning is present.
    assert "BASELINE_RUNS_TEST_FAILED" in d["warnings"]
    # Check that the trend check says the runs test failed, sigma is inflated and a note is given.
    assert d["trend_check"]["runs_test_failed"] is True and d["trend_check"]["s_inflated"] is True and d["trend_check"]["note"]
    # Make 60 normal readings.
    rng = np.random.default_rng(1).normal(10, 1, 60)
    # Get the series and read the data part.
    d = series(monkeypatch, rng, chart=wide()).json()["data"]
    # Check that there is no warning and sigma is not inflated.
    assert "BASELINE_RUNS_TEST_FAILED" not in d["warnings"] and d["trend_check"]["s_inflated"] is False


# Start the test for guardrail 43.3, which covers the trend check field.
def test_g43_3(monkeypatch):
    # Check that the response model has a trend check field.
    assert "trend_check" in SeriesOut.model_fields                                      # the response model carries it
    # Get the series for 40 readings and read the data part.
    d = series(monkeypatch, [10.0 + (i % 7) * 0.2 for i in range(40)], chart=wide()).json()["data"]
    # Check that the trend check is present and has the four expected fields.
    assert d["trend_check"] is not None and set(d["trend_check"]) == {"runs_test_failed", "z", "s_inflated", "note"}
    # Get the series for an ordinary individuals chart.
    imr = series(monkeypatch, [10.0 + (i % 7) * 0.2 for i in range(40)], chart=chart_row(BASELINE_TO=pd.Timestamp("2026-01-01 02:00"))).json()["data"]
    # Check that an ordinary chart has no trend check.
    assert imr["trend_check"] is None                                                   # only the overall-limits chart needs it


# Start the test for guardrail 43.4, which covers advice for independent data.
def test_g43_4():
    # Make a table of 60 independent readings.
    noise = pd.DataFrame({"VALUE": np.random.default_rng(3).normal(10, 1, 60), "MEASURED_AT": pd.date_range("2026-01-01", periods=60, freq="min"),
                          # Continue the table with times, no subgroup key, machine and product.
                          "SUBGROUP_KEY": [None] * 60, "MACHINE_ID": "M1", "PRODUCT_ID": "P1"})
    # Build the data profile for the advisor.
    profile = advisor.build_data_profile(noise)
    # Loop over every advice rule.
    for rule in advisor.ADVICE_RULES:
        # Check whether the rule suggests the overall chart.
        if "I_OVERALL" in getattr(rule, "chart_types", ()):
            # If so, check that the rule does not apply to independent data.
            assert not rule.predicate(profile), rule.rule_id                           # never offered for independent data
    # Check that the advisor does not recommend the overall chart for this data.
    assert advisor.advise(profile)["recommendations"] == [] or all("I_OVERALL" not in str(r) for r in advisor.advise(profile)["recommendations"])


# Start the test for guardrail 43.5, which covers freezing and repeated signals.
def test_g43_5(monkeypatch):
    # Set up the fake database with 60 readings and a chart.
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 for i in range(60)], chart=wide())
    # Open a test client.
    with TestClient(app) as c:
        # Freeze the limits.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that a limit was created with the overall method.
    assert r.status_code == 201 and r.json()["data"]["sigma_method"] == "overall"
    # Import the frozen limit row helper.
    from tests.test_charts_api import frozen_row
    # Build a frozen limit row that uses the overall method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.8, sigma=1.4) | {"SIGMA_METHOD": "overall"}
    # Set up the fake database with a far-out reading and that limit.
    fake = FakeRepo(monkeypatch, values=[10.0] * 5 + [30.0] + [10.0] * 5, chart=wide(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the signals the first time.
        a = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
        # Ask for the signals again.
        b = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    # Define a helper that sorts signals into a comparable key.
    key = lambda rows: sorted((x["point_id"], x["rule_code"], x["side"]) for x in rows)   # noqa: E731
    # Check that both calls gave the same signals and nothing was stored twice.
    assert a and key(a) == key(b) and len(fake.stored_signals) == len(a)               # a retry stores nothing twice


# Start the test for guardrail 43.6, which covers bad numbers in the data.
def test_g43_6(monkeypatch):
    # Make readings that include not-a-number and infinite values.
    vals = [10.0, 11.0, float("nan"), 12.0, float("inf"), 10.5, 11.5] * 5
    # Get the series and read the response.
    d = series(monkeypatch, vals, chart=wide()).json()
    # Check that ten bad readings were counted and every point has a real value.
    assert d["meta"]["n_null"] == 10 and all(np.isfinite(p["value"]) for p in d["data"]["points"])
