# Say that this file tests guardrail item 48, the three-way chart.
"""Guardrails item 48: Three-way chart (between and within). One test per guardrail: test_g48_<n>."""
# Import numpy to work with numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the three error types the chart can raise.
from app.errors import InsufficientData, InvalidInput, ZeroVariance
# Import the FastAPI app that is under test.
from app.main import app
# Import the three-way chart function under the short name tw.
from app.spc.charts_variables import three_way_chart_between_and_within as tw
# Import the fake database and the standard chart row helper.
from tests.fakes import FakeRepo, chart_row
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H


# Define a helper that builds a three-way chart row.
def chart(**kw):
    # Build the default chart settings and the baseline window.
    base = dict(CHART_TYPE="THREE_WAY", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    # Return the chart row with any changes the test asked for.
    return chart_row(**{**base, **kw})


# Start the test for guardrail 48.1, which covers bad input and unequal sizes.
def test_g48_1():
    # Expect an invalid-input error in the next block.
    with pytest.raises(InvalidInput):
        # Try to build the chart with missing spread values.
        tw([1.0, 2.0, 3.0], [np.nan] * 3, [np.nan] * 3, [1, 1, 1])
    # Build the chart with subgroup sizes 5, 5, 4 and 5.
    r = tw([10.0, 11.0, 10.5, 10.8], [1.0, 1.2, 0.9, 1.1], [0.4, 0.5, 0.4, 0.4], [5, 5, 4, 5])                  # unequal sizes
    # Check that the chart is approximate, uses the pooled method and uses the harmonic mean of the sizes.
    assert r.approximate is True and r.within_method == "pooled" and r.n == pytest.approx(4 / (3 / 5 + 1 / 4), rel=1e-12)    # harmonic mean of the sizes
    # Check that equal sizes are not approximate.
    assert tw([10.0, 11.0, 10.5], [1.0, 1.2, 0.9], [0.4, 0.5, 0.4], [5, 5, 5]).approximate is False


# Start the test for guardrail 48.2, which covers too few subgroups.
def test_g48_2(monkeypatch):
    # Loop over zero, one and two subgroups.
    for k in (0, 1, 2):
        # Expect an insufficient-data error in the next block.
        with pytest.raises(InsufficientData) as e:
            # Try to build the chart with that few subgroups.
            tw([10.0 + i for i in range(k)], [1.0] * k, [0.4] * k, [5] * k)
        # Check that three subgroups are needed.
        assert e.value.extra["n_required"] == 3
    # Set up the fake database with only two subgroups of five.
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.3 for i in range(10)], chart=chart())                     # two subgroups of five
    # Open a test client.
    with TestClient(app) as c:
        # Check that freezing the limits is refused with a 422 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


# Start the test for guardrail 48.3, which covers a between sigma that goes below zero.
def test_g48_3():
    # Build the chart where all subgroup means are equal.
    r = tw([10.0, 10.0, 10.0, 10.0], [1.0, 1.2, 0.9, 1.1], [0.4, 0.5, 0.4, 0.4], [5, 5, 5, 5])                    # identical subgroup means
    # Check that the between part is clamped to zero and the combined sigma is a real number.
    assert r.between_clamped is True and r.sigma_between == 0.0 and np.isfinite(r.sigma_bw)
    # Build the chart where the means vary less than the within noise allows.
    low = tw([10.0, 10.01, 10.0, 10.02], [3.0, 3.2, 2.9, 3.1], [1.2, 1.3, 1.2, 1.2], [5, 5, 5, 5])                # sigma_xbar below sigma_w / sqrt(n): negative excess
    # Check that the between part is clamped to zero and the percentage is a real number.
    assert low.between_clamped is True and low.sigma_between == 0.0 and not np.isnan(low.pct_between)


# Start the test for guardrail 48.4, which covers a within sigma that is unavailable.
def test_g48_4(monkeypatch):
    # all-zero spread: the baseline cannot give sigma_w; the within panel says so instead of returning NaN / an error
    # Make readings where every subgroup has no spread.
    flat = [4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5
    # Build a frozen limit row that uses the three-way method.
    row = frozen_row("2026-01-01 00:00", None, 1, cl=4.4, sigma=0.3) | {"SIGMA_METHOD": "three_way"}
    # Set up the fake database with the readings, the chart and the limit.
    FakeRepo(monkeypatch, values=flat, chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the within panel.
        r = c.get("/api/v1/charts/10/series", params={**Q, "panel": "within"})
    # Check that the request succeeded.
    assert r.status_code == 200, r.text
    # Read the data part of the response.
    d = r.json()["data"]
    # Check that the reason says sigma-w is unavailable, there is no NaN and no limits are given.
    assert d["reason_code"] == "SIGMA_W_UNAVAILABLE" and "NaN" not in r.text and all(p["ucl"] is None for p in d["points"])
    # Set up the fake database with readings that do vary.
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 + (i // 5) * 0.05 for i in range(20)], chart=chart(), limits=[row])
    # Open a test client.
    with TestClient(app) as c:
        # Check that the within panel has no reason when the data varies.
        assert c.get("/api/v1/charts/10/series", params={**Q, "panel": "within"}).json()["data"]["reason_code"] is None


# Start the test for guardrail 48.5, which covers freezing and audit.
def test_g48_5(monkeypatch):
    # Set up the fake database with 100 readings and the chart.
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.4 + (i // 5) * 0.2 for i in range(100)], chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that an operator is refused with a 403 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        # Freeze the limits as a quality engineer.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
        # Ask for a panel that does not exist.
        bad = c.get("/api/v1/charts/10/series", params={**Q, "panel": "nonsense"})
    # Check that a limit was created, exactly one was saved and the bad panel is a 400 error.
    assert r.status_code == 201 and len(fake.inserted_limits) == 1 and bad.status_code == 400
    # Check that the audit log names the user alice.
    assert [a["actor"] for a in fake.audit_log if a["action"] == "LIMITS_FREEZE"] == ["alice"]
