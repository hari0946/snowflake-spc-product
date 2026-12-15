# Say that this file tests guardrail item 60, the tabular CUSUM chart.
"""Guardrails item 60: Tabular CUSUM. One test per guardrail: test_g60_<n>."""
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
# Import the tabular CUSUM function.
from app.spc.charts_time_weighted import tabular_cusum
# Import the fake database that replaces Snowflake in tests.
from tests.fakes import FakeRepo
# Import the query values and the frozen limit row helper.
from tests.test_charts_api import Q, frozen_row
# Import the chart helper and the frozen series helper from the CUSUM tests.
from tests.test_cusum import chart, frozen_series
# Import the request headers used by the other chart tests.
from tests.test_xbar_r import H

# Make twelve times, one minute apart, to use as reading times.
T = pd.date_range("2026-01-01", periods=12, freq="min")


# Start the test for guardrail 60.1, which covers bad design values.
def test_g60_1(monkeypatch):
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with a sigma of zero.
        tabular_cusum([1.0, 2.0], T[:2], 13.0, 0.0, 0.5, 5.0)
    # Loop over six bad pairs of k and h.
    for k, h in ((0.0, 5.0), (-0.5, 5.0), (0.5, 0.0), (0.5, -2.0), (float("nan"), 5.0), (0.5, float("inf"))):
        # Expect a value error in the next block.
        with pytest.raises(ValueError) as e:
            # Try to build the chart with that pair.
            tabular_cusum([13.0], T[:1], 13.0, 1.5, k, h)
        # Check that the error is a 400.
        assert getattr(e.value, "status_code", None) == 400
    # Set up the fake database with 30 readings and a chart with k set to zero.
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.3 for i in range(30)], chart=chart(CUSUM_K=0.0))
    # Open a test client.
    with TestClient(app) as c:
        # Check that freezing the limits is refused with a 400 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400
    # Set up the fake database with equal readings and a chart.
    FakeRepo(monkeypatch, values=[7.0] * 12, chart=chart())
    # Open a test client.
    with TestClient(app) as c:
        # Check that freezing the limits is refused with a 422 error.
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


# Start the test for guardrail 60.2, which covers the target.
def test_g60_2(monkeypatch):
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
    # Set the target to 10.5.
    fake.parameter_overrides = {"TARGET": 10.5}
    # Open a test client.
    with TestClient(app) as c:
        # Ask for the series and read the design.
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["design"]
    # Check that the target is used when there is one.
    assert d["target_source"] == "target" and d["mu0"] == 10.5


# Start the test for guardrail 60.3, which covers a signal that is never reset silently.
def test_g60_3():
    # Make readings with a sustained shift and a return to target.
    x = [13.0] * 3 + [20.0] * 6 + [13.0] * 3                                            # a sustained shift, then back to target
    # Build the CUSUM chart.
    r = tabular_cusum(x, T, 13.0, 1.0, 0.5, 5.0)
    # Find the first point that signals.
    first = next(i for i, s in enumerate(r.signal) if s)
    # Check that it keeps signalling after that, with no silent reset.
    assert first < 8 and all(r.signal[first:9])                                         # it keeps signalling, no silent auto-reset
    # Check that the total keeps growing after the signal.
    assert r.c_plus[first + 1] > r.c_plus[first] > 5.0                                  # the totals keep growing after the signal
    # Check that the total is still larger later and nothing restarted.
    assert r.c_plus[8] > r.c_plus[first] and not any(r.restarted)
    # Build the chart again with an explicit reset time after the first signal.
    reset = tabular_cusum(x, T, 13.0, 1.0, 0.5, 5.0, reset_times=[T[first] + pd.Timedelta(seconds=30)])
    # Check that it restarted and the total is smaller than before.
    assert any(reset.restarted) and reset.c_plus[first + 1] < r.c_plus[first + 1]       # only an explicit reset event restarts it


# Start the test for guardrail 60.4, which covers rules that do not apply.
def test_g60_4(monkeypatch):
    # Set up the fake database with four readings and a chart.
    FakeRepo(monkeypatch, values=[13.0, 13.2, 12.9, 13.1], chart=chart(), limits=[])
    # Open a test client.
    with TestClient(app) as c:
        # Loop over five rule names that do not apply to the CUSUM chart.
        for rule in ("WE_1_2S", "WG_2_2S", "NELSON_1", "zone_a", "run_8"):
            # Loop over the series and the signals routes.
            for url in ("/api/v1/charts/10/series", "/api/v1/charts/10/signals"):
                # Ask for that route with the rule.
                r = c.get(url, params={**Q, "rule_code": rule})
                # Check that it is refused with a rule-not-applicable error.
                assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", (url, rule)


# Start the test for guardrail 60.5, which covers recording a corrective action.
def test_g60_5(monkeypatch):
    # Set up the fake database with one reading and a chart.
    fake = FakeRepo(monkeypatch, values=[10.0], chart=chart())
    # Build a request body for a corrective action event with a reason.
    body = {"machine_id": "M1", "event_type": "CORRECTIVE_ACTION", "started_at": "2026-01-01T06:00:00Z", "reason": "nozzle replaced after the signal"}
    # Open a test client.
    with TestClient(app) as c:
        # Check that posting without an identity is refused with a 401 error.
        assert c.post("/api/v1/events", json=body).status_code == 401
        # Check that an operator is refused with a 403 error.
        assert c.post("/api/v1/events", json=body, headers={"X-User": "bob", "X-Role": "operator"}).status_code == 403
        # Loop over four bad changes to the body.
        for bad in ({"reason": ""}, {"reason": "short"}, {"reason": "line\nbreak is not allowed here"}, {"event_type": ""}):
            # Send the bad request as a quality engineer.
            r = c.post("/api/v1/events", json={**body, **bad}, headers=H)
            # Check that it is refused with a 400 or 422 error.
            assert r.status_code in (400, 422), (bad, r.status_code)
        # Send the good request as a quality engineer.
        r = c.post("/api/v1/events", json=body, headers=H)
    # Check that the event was created.
    assert r.status_code == 201, r.text
    # Find the audit entries for recorded events.
    a = [x for x in fake.audit_log if x["action"] == "EVENT_RECORDED"]
    # Check that there is one entry with the user, the reason and the event type.
    assert len(a) == 1 and a[0]["actor"] == "alice" and a[0]["details"]["reason"] == "nozzle replaced after the signal" and a[0]["details"]["event_type"] == "CORRECTIVE_ACTION"
    # Check that the stored event has the right type and note.
    assert fake.events[-1][2] == "CORRECTIVE_ACTION" and fake.events[-1][5] == "nozzle replaced after the signal"


# Start the test for guardrail 60.6, which covers bad numbers in the data.
def test_g60_6():
    # Make readings that include a not-a-number value.
    x = [13.0, 14.5, float("nan"), 14.0]
    # Make the same readings without it.
    ok = [13.0, 14.5, 14.0]
    # Expect a value error in the next block.
    with pytest.raises(ValueError):
        # Try to build the chart with the not-a-number value.
        tabular_cusum(x, T[:4], 13.0, 1.0, 0.5, 5.0)                                    # the pure function refuses a NaN; the route drops it first
    # Build the chart from the clean readings.
    r = tabular_cusum(ok, T[:3], 13.0, 1.0, 0.5, 5.0)
    # Check that the totals are as expected.
    assert r.c_plus == [0.0, 1.0, 1.5]


# Start the test for guardrail 60.6b, which covers bad numbers in the route.
def test_g60_6b(monkeypatch):
    # Get the frozen series for readings that include not-a-number and infinite values.
    resp = frozen_series(monkeypatch, [13.0, 14.5, float("nan"), 14.0, float("inf")])
    # Read the response.
    d = resp.json()
    # Check that two bad readings were counted and three points remain.
    assert d["meta"]["n_null"] == 2 and len(d["data"]["points"]) == 3
