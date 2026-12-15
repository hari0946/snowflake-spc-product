# Say that this file tests guardrail item 41, the S2 variance chart.
"""Guardrails item 41: S2 (variance) chart. One test per guardrail: test_g41_<n>."""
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
# Import scipy statistics so a test can replace one of its functions.
from scipy import stats

# Import the app settings module.
from app import appconfig
# Import the three error types the chart can raise.
from app.errors import InvalidInput, LimitsInconsistent, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the S2 variance chart function.
from app.spc.charts_variables import s2_variance_chart
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the shared test sample E.
from tests.fixtures import SAMPLE_E
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row


# Define a helper that builds an S2 chart row.
def chart(**kw):
    # Build the default chart settings and the baseline window.
    base = dict(CHART_TYPE="S2", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    # Return the chart row with any changes the test asked for.
    return chart_row(**{**base, **kw})


# Start the test for guardrail 41.1, which covers bad input.
def test_g41_1():
    # Expect an invalid-input error in the next block.
    with pytest.raises(InvalidInput):
        # Try to build the chart with not-a-number variances.
        s2_variance_chart([float("nan")] * 3, [1, 1, 1])
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart where every variance is zero.
        s2_variance_chart([0.0, 0.0, 0.0], [5, 5, 5])


# Start the test for guardrail 41.2, which covers the normality warning.
def test_g41_2(monkeypatch):
    # Build a skewed list from sample E, which is not used again.
    skew = list(SAMPLE_E) + list(SAMPLE_E) + list(SAMPLE_E)[:1]                      # 19 readings, subgroups of 5 share the outlier pattern
    # Make readings with an outlier in the middle block of subgroups.
    vals = [10.0, 10.5, 9.8, 10.2, 10.1] * 3 + [10.0, 10.1, 9.9, 10.0, 31.0] * 3 + [10.0, 10.2, 9.9, 10.1, 10.0] * 3
    # Build a frozen limit row that uses the chi-square method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.1, sigma=0.3) | {"SIGMA_METHOD": "s2_chi2"}
    # Set up the fake database with the readings, the chart and the limit.
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the data part.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    # Check that the normality warning is on.
    assert d["normality_warning"] is True
    # Make 100 normal-looking readings.
    rng = np.random.default_rng(2).normal(10, 1, 100)
    # Set up the fake database with those readings.
    FakeRepo(monkeypatch, values=rng, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Check that the normality warning is off for normal data.
        assert c.get("/api/v1/charts/10/series", params={**Q, "to": "2027-12-31T00:00:00Z"}).json()["data"]["normality_warning"] is False


# Start the test for guardrail 41.3, which covers a quantile that cannot be worked out.
def test_g41_3(monkeypatch):
    # Replace the chi-square function with one that returns not-a-number.
    monkeypatch.setattr(stats.chi2, "ppf", lambda q, df: np.full(np.shape(df), np.nan) if np.ndim(df) else float("nan"))
    # Build the chart.
    r = s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    # Check that there are no limits and the reason says the quantile is undefined.
    assert r.ucl is None and r.lcl is None and r.reason_code == "QUANTILE_UNDEFINED" and r.point_ucl == [None] * 4
    # Undo the patch so the real function is back.
    monkeypatch.undo()
    # Build the chart again.
    ok = s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    # Check that there is no reason and the limits are in the right order.
    assert ok.reason_code is None and ok.ucl > ok.cl > ok.lcl > 0


# Start the test for guardrail 41.4, which covers limits that must be in order.
def test_g41_4(monkeypatch):
    # Loop over three lists of variances.
    for v in ([0.5, 1.0, 1.5], [1.0, 1.2, 0.9, 1.1], [0.01, 0.02, 0.03, 0.02]):
        # Loop over three subgroup sizes.
        for n in (2, 5, 12):
            # Build the chart with that size.
            r = s2_variance_chart(v, [n] * len(v))
            # Check that the lower limit is not negative and below the centre line, which is below the upper limit.
            assert 0.0 <= r.lcl < r.cl < r.ucl
    # Replace the chi-square function with one that returns equal quantiles.
    monkeypatch.setattr(stats.chi2, "ppf", lambda q, df: np.ones(np.shape(df)) * 5.0 if np.ndim(df) else 5.0)   # equal quantiles: UCL == LCL
    # Expect a limits-inconsistent error in the next block.
    with pytest.raises(LimitsInconsistent) as e:
        # Try to build the chart with equal quantiles.
        s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    # Check that it is a 500 error with the right code and only a code and a detail.
    assert e.value.status_code == 500 and e.value.code == "LIMITS_INCONSISTENT" and set(e.value.body()) == {"code", "detail"}


# Start the test for guardrail 41.5, which covers the alpha setting.
def test_g41_5(monkeypatch):
    # Build the base app settings.
    base = {"GOOD_QUALITY_CODES": [192]}
    # Set the app settings without alpha.
    monkeypatch.setenv("APP_CONFIG", json.dumps(base))
    # Check that the default alpha is 0.0027.
    assert appconfig.get_s2_alpha() == 0.0027
    # Loop over seven bad alpha values.
    for bad in (0, 1, -0.1, 1.5, "x", None, True):
        # Set the app settings with that bad alpha.
        monkeypatch.setenv("APP_CONFIG", json.dumps({**base, "S2_ALPHA": bad}))
        # Expect a configuration error in the next block.
        with pytest.raises(appconfig.AppConfigError):
            # Ask for the alpha setting.
            appconfig.get_s2_alpha()
    # Set the app settings with an alpha of 0.05.
    monkeypatch.setenv("APP_CONFIG", json.dumps({**base, "S2_ALPHA": 0.05}))
    # Build the chart with that alpha.
    wide = s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    # Set the app settings back to the default.
    monkeypatch.setenv("APP_CONFIG", json.dumps(base))
    # Build the chart with the default alpha.
    tight = s2_variance_chart([1.0, 1.2, 0.9, 1.1], [5, 5, 5, 5])
    # Check that the limits follow the alpha, so the wider alpha gives a lower upper limit.
    assert wide.alpha == 0.05 and tight.alpha == 0.0027 and wide.ucl < tight.ucl                         # the limits follow the configured alpha
