# Say that this file tests guardrail item 61, the CUSUM with fast initial response.
"""Guardrails item 61: CUSUM with fast initial response. One test per guardrail: test_g61_<n>."""
# Import numpy to check numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest

# Import the zero-variance error type.
from app.errors import ZeroVariance
# Import the start-up point limit and the fast initial response function.
from app.spc.charts_time_weighted import START_UP_POINTS, cusum_with_fast_initial_response as fir

# Make 20 times, one minute apart, to use as reading times.
T = pd.date_range("2026-01-01", periods=20, freq="min")


# Start the test for guardrail 61.1, which covers bad head start values.
def test_g61_1():
    # Loop over eight bad head start values.
    for f in (1.0, 1.5, -0.1, float("nan"), float("inf"), "0.5", None, True):
        # Expect a value error in the next block.
        with pytest.raises(ValueError) as e:
            # Try to build the chart with that head start.
            fir([13.0] * 5, T[:5], 13.0, 1.0, 0.5, 5.0, f)
        # Check that the error is a 400.
        assert getattr(e.value, "status_code", None) == 400, f
    # Check that a head start of zero is the ordinary CUSUM.
    assert fir([13.0] * 5, T[:5], 13.0, 1.0, 0.5, 5.0, 0.0).c0 == 0.0                    # f = 0 is the ordinary CUSUM
    # Check that a head start of 0.99 gives the expected starting value.
    assert fir([13.0] * 5, T[:5], 13.0, 1.0, 0.5, 5.0, 0.99).c0 == pytest.approx(4.95)


# Start the test for guardrail 61.2, which covers start-up signals.
def test_g61_2():
    # Make readings with an early jump and a late jump.
    x = [13.0, 18.5, 18.5, 13.0, 13.0, 13.0, 13.0, 13.0, 21.0, 21.0, 21.0]
    # Build the chart with a head start of 0.5.
    r = fir(x, T[:11], 13.0, 1.0, 0.5, 5.0, 0.5)
    # Find the points that signal.
    early = [i for i, s in enumerate(r.cusum.signal) if s]
    # Check that the first signal is labelled as a start-up signal.
    assert early and r.start_up_signal[early[0]] is True and r.index_in_segment[early[0]] <= START_UP_POINTS      # labelled 'start-up signal'
    # Build the chart where the jump comes late.
    late = fir([13.0] * 8 + [21.0, 21.0, 21.0], T[:11], 13.0, 1.0, 0.5, 5.0, 0.5)
    # Find the first signal.
    first = next(i for i, s in enumerate(late.cusum.signal) if s)
    # Check that a late signal is an ordinary one.
    assert first >= 8 and late.start_up_signal[first] is False                            # a later signal is an ordinary one
    # after a recorded reset the first points are start-up points again
    # Remember the position of the early signal.
    sig_at = early[0]
    # Build the chart with a recorded reset after the signal.
    again = fir(x, T[:11], 13.0, 1.0, 0.5, 5.0, 0.5, reset_times=[T[sig_at] + pd.Timedelta(seconds=30)])     # a recorded reset after the signal
    # Check that the start-up count restarts after the reset.
    assert again.index_in_segment[sig_at + 1] == 1 and again.index_in_segment[sig_at + 2] == 2


# Start the test for guardrail 61.3, which covers a sigma of zero.
def test_g61_3():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the chart with a sigma of zero.
        fir([13.0, 14.0], T[:2], 13.0, 0.0, 0.5, 5.0, 0.5)


# Start the test for guardrail 61.4, which covers the head start in control.
def test_g61_4():
    # Make ten readings that are exactly on target.
    x = [13.0] * 10
    # Build the chart with a head start.
    r = fir(x, T[:10], 13.0, 1.0, 0.5, 5.0, 0.5)
    # Build the ordinary chart without a head start.
    plain = fir(x, T[:10], 13.0, 1.0, 0.5, 5.0, 0.0)
    # Check that the head start gives the right starting value and first total.
    assert r.c0 == 2.5 and r.cusum.c_plus[0] == pytest.approx(2.0)                      # 2.5 + (13 - 13.5) at the first point
    # Check that the total decays towards zero and is not topped up each point.
    assert r.cusum.c_plus[-1] < r.cusum.c_plus[0]                                       # in control: it decays towards 0, it is not topped up each point
    # Check that the ordinary chart stays at zero.
    assert plain.cusum.c_plus == [0.0] * 10
    # Build the chart with no recorded reset.
    reset = fir(x, T[:10], 13.0, 1.0, 0.5, 5.0, 0.5, reset_times=[])                      # no recorded reset: the head start is given once
    # Check that the points are numbered one to ten.
    assert reset.index_in_segment == list(range(1, 11))
    # Check that the head start is given only once.
    assert sum(1 for i in r.index_in_segment if i == 1) == 1


# Start the test for guardrail 61.5, which covers a recorded reset.
def test_g61_5(monkeypatch):
    # Import the test client.
    from fastapi.testclient import TestClient

    # Import the FastAPI app that is under test.
    from app.main import app
    # Import the fake database that replaces Snowflake in tests.
    from tests.fakes import FakeRepo
    # Import the request headers used by the other chart tests.
    from tests.test_xbar_r import H
    # Set up the fake database with one reading.
    fake = FakeRepo(monkeypatch, values=[10.0])
    # Open a test client.
    with TestClient(app) as c:
        # Post a corrective action event with a reason to restart the CUSUM.
        r = c.post("/api/v1/events", json={"machine_id": "M1", "event_type": "CORRECTIVE_ACTION", "started_at": "2026-01-01T06:00:00Z",
                                           # Continue the request body with the reason.
                                           "reason": "restart the CUSUM after the fix"}, headers=H)
    # Check that the event was created.
    assert r.status_code == 201
    # Find the audit entries for recorded events.
    a = [x for x in fake.audit_log if x["action"] == "EVENT_RECORDED"]
    # Check that the reset is audited with the user and the reason.
    assert a and a[0]["actor"] == "alice" and "restart" in a[0]["details"]["reason"]       # the reset is audited with user and reason
