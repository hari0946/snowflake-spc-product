# Say that this file tests guardrail item 25, the grand mean and average spread.
"""Guardrails item 25: Grand mean and average spread. One test per guardrail: test_g25_<n>."""
# Import numpy to work with arrays of numbers.
import numpy as np
# Import pytest to run the tests and compare numbers.
import pytest
# Import the test client that calls the API without a real server.
from fastapi.testclient import TestClient

# Import the error raised when there is not enough data.
from app.errors import InsufficientData
# Import the FastAPI app that is under test.
from app.main import app
# Import the subgroups module under a short name.
from app.spc import subgroups as sg
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import pandas to build timestamps.
import pandas as pd

# Import the standard chart row helper.
from tests.fakes import chart_row
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H

# Store the address of the centre lines route for chart 10.
CL = "/api/v1/charts/10/centre-lines"


# Define a helper that builds an X-bar and R chart row with a baseline window.
def chart(size=5, **kw):
    # Build the chart row with the subgroup size and a baseline start.
    return chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=size, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                     # Continue with the baseline end and any extra settings.
                     BASELINE_TO=pd.Timestamp("2026-01-01 03:00"), **kw)


# Define a helper that fetches the centre lines for given readings.
def _centre(monkeypatch, values, chart_kw=None, excluded=()):
    # Set up the fake database with the readings and the chart.
    fake = FakeRepo(monkeypatch, values=values, chart=chart(**(chart_kw or {})))
    # Give the fake database the excluded measurement ids.
    fake.excluded_ids = list(excluded)
    # Open a test client.
    with TestClient(app) as c:
        # Call the route and return the response and the fake database.
        return c.get(CL), fake


# Start the test for guardrail 25.1, which covers too few subgroups.
def test_g25_1(monkeypatch):
    # Expect an insufficient-data error in the next block.
    with pytest.raises(InsufficientData) as e:
        # Call the function with only one subgroup.
        sg.grand_mean_and_average_spread([[1.0, 2.0, 3.0]])
    # Check that one subgroup was found and two are needed.
    assert e.value.extra["n_found"] == 1 and e.value.extra["n_required"] == 2
    # Call the route with five readings, which make one subgroup.
    r, _ = _centre(monkeypatch, [1.0, 2.0, 3.0, 4.0, 5.0])                             # one subgroup of five
    # Check that it is a 422 error saying two subgroups are needed.
    assert r.status_code == 422 and r.json()["n_required"] == 2
    # Work out the grand mean and spread for two subgroups.
    d = sg.grand_mean_and_average_spread([[1.0, 2.0], [3.0, 5.0]])
    # Check that the result is a trial, because fewer than 20 subgroups were used.
    assert d.is_trial is True                                                          # fewer than 20 subgroups: recommended minimum is 20
    # Check that 20 subgroups are no longer a trial.
    assert sg.grand_mean_and_average_spread([[1.0, 2.0]] * 20).is_trial is False


# Start the test for guardrail 25.2, which covers a range of zero.
def test_g25_2(monkeypatch):
    # Make readings where every subgroup has the same range pattern and no spread.
    flat = [4.0] * 5 + [5.0] * 5 + [4.5] * 5 + [4.0] * 5                              # every subgroup range is 0
    # Call the route for the centre lines.
    r, _ = _centre(monkeypatch, flat)
    # Check that it succeeded and the average range is zero.
    assert r.status_code == 200 and r.json()["data"]["rbar"] == 0.0
    # Open a test client.
    with TestClient(app) as c:
        # Set up the fake database with the same readings and the chart.
        FakeRepo(monkeypatch, values=flat, chart=chart())
        # Try to freeze the limits for chart 10.
        f = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that it is refused with a 422 error about zero variance.
    assert f.status_code == 422 and f.json()["code"] == "ZERO_VARIANCE", f.text            # the chart refuses to build limits
    # Check that the message mentions the gauge resolution as a hint.
    assert "gauge resolution" in f.json()["detail"].lower()                                # the hint


# Start the test for guardrail 25.3, which covers unequal subgroup sizes.
def test_g25_3(monkeypatch):
    # Work out the grand mean and spread for three subgroups of different sizes.
    d = sg.grand_mean_and_average_spread([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0], [1.0, 5.0, 3.0, 2.0]])
    # Check that the sizes are marked unequal, there is no average range and the reason says unequal sizes.
    assert d.equal_n is False and d.rbar is None and d.rbar_reason_code == "UNEQUAL_N"
    # Check that the grand mean equals the mean of all readings.
    assert d.xbarbar == pytest.approx(np.mean(np.concatenate([[1, 2, 3, 4], [2, 4, 6], [1, 5, 3, 2]])), abs=1e-12)
    # Work out the same for two equal subgroups.
    eq = sg.grand_mean_and_average_spread([[1.0, 2.0], [3.0, 5.0]])
    # Check that the average range is 1.5 and there is no reason.
    assert eq.rbar == 1.5 and eq.rbar_reason_code is None
    # Call the route with 14 readings in subgroups of five, five and four.
    r, _ = _centre(monkeypatch, [float(i) for i in range(14)], {"size": 5})   # sizes 5, 5, 4
    # Check that the route also gives no average range and the unequal-size reason.
    assert r.json()["data"]["rbar"] is None and r.json()["data"]["rbar_reason_code"] == "UNEQUAL_N"


# Start the test for guardrail 25.4, which covers excluded subgroups.
def test_g25_4(monkeypatch):
    # Make 30 readings in six subgroups of five.
    vals = [float(i % 5) + 10 * (i // 5) for i in range(30)]                           # six subgroups of five
    # Call the route for the centre lines.
    r, _ = _centre(monkeypatch, vals)
    # Check that six subgroups were counted.
    assert r.json()["data"]["k"] == 6
    # Call the route with the first subgroup excluded.
    r, _ = _centre(monkeypatch, vals, excluded=[1000 + i for i in range(5)])           # the whole first subgroup is excluded
    # Check that only five subgroups are counted.
    assert r.json()["data"]["k"] == 5                                                  # excluded subgroups do not count in k
    # Set up the fake database again with the chart.
    FakeRepo(monkeypatch, values=vals, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Loop over three bad exclusion requests, with no reason, an empty reason and a short reason.
        for body in ({"is_excluded": True}, {"is_excluded": True, "reason": ""}, {"is_excluded": True, "reason": "short"}):
            # Send the exclusion request for one reading.
            resp = c.patch("/api/v1/measurements/1000/exclusion", json=body, headers=H)
            # Check that each one is refused with a 400 error.
            assert resp.status_code == 400, (body, resp.status_code, resp.text)


# Start the test for guardrail 25.5, which covers bad numbers in the data.
def test_g25_5(monkeypatch):
    # Make 15 readings that include not-a-number and infinite values.
    vals = [1.0, 2.0, float("nan"), 4.0, 5.0] + [6.0, 7.0, 8.0, float("inf"), 10.0] + [3.0, 4.0, 5.0, 6.0, 7.0]
    # Call the route with a subgroup size of four.
    r, _ = _centre(monkeypatch, vals, {"size": 4})
    # Check that it succeeded, the grand mean is a real number and two bad ones were counted.
    assert r.status_code == 200 and np.isfinite(r.json()["data"]["xbarbar"]) and r.json()["meta"]["n_null"] == 2


# Start the test for guardrail 25.6, which covers freezing the limits and audit.
def test_g25_6(monkeypatch):
    # Set up the fake database with 100 well-behaved readings and the chart.
    fake = FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.5 + (i // 5) * 0.1 for i in range(100)], chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Freeze the limits for chart 10.
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    # Check that a new limit was created and show the response if not.
    assert r.status_code == 201, r.text
    # Check that exactly one limit was saved.
    assert len(fake.inserted_limits) == 1
    # Find the audit entries about the chart or limits.
    entries = [a for a in fake.audit_log if a["entity_type"] == "CHART" or "LIMIT" in str(a["action"]).upper()]
    # Check that the latest entry names the user and the quality engineer role.
    assert entries and entries[-1]["actor"] == "alice" and entries[-1]["role"] == "quality_engineer"
    # Import inspect to read source code.
    import inspect
    # Import the repo module.
    from app.db import repo
    # Read the source code of the function that saves limits.
    src = inspect.getsource(repo._insert_limits) if hasattr(repo, "_insert_limits") else inspect.getsource(repo.insert_limits)
    # Check that the SQL uses bound parameters and is not built from text.
    assert "%(" in src or "%s" in src and "f\"" not in src                                # bound parameters, no string-built SQL
