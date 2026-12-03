"""Guardrails item 61: CUSUM with fast initial response. One test per guardrail: test_g61_<n>."""
import numpy as np
import pandas as pd
import pytest

from app.errors import ZeroVariance
from app.spc.charts_time_weighted import START_UP_POINTS, cusum_with_fast_initial_response as fir

T = pd.date_range("2026-01-01", periods=20, freq="min")


def test_g61_1():
    for f in (1.0, 1.5, -0.1, float("nan"), float("inf"), "0.5", None, True):
        with pytest.raises(ValueError) as e:
            fir([13.0] * 5, T[:5], 13.0, 1.0, 0.5, 5.0, f)
        assert getattr(e.value, "status_code", None) == 400, f
    assert fir([13.0] * 5, T[:5], 13.0, 1.0, 0.5, 5.0, 0.0).c0 == 0.0                    # f = 0 is the ordinary CUSUM
    assert fir([13.0] * 5, T[:5], 13.0, 1.0, 0.5, 5.0, 0.99).c0 == pytest.approx(4.95)


def test_g61_2():
    x = [13.0, 18.5, 18.5, 13.0, 13.0, 13.0, 13.0, 13.0, 21.0, 21.0, 21.0]
    r = fir(x, T[:11], 13.0, 1.0, 0.5, 5.0, 0.5)
    early = [i for i, s in enumerate(r.cusum.signal) if s]
    assert early and r.start_up_signal[early[0]] is True and r.index_in_segment[early[0]] <= START_UP_POINTS      # labelled 'start-up signal'
    late = fir([13.0] * 8 + [21.0, 21.0, 21.0], T[:11], 13.0, 1.0, 0.5, 5.0, 0.5)
    first = next(i for i, s in enumerate(late.cusum.signal) if s)
    assert first >= 8 and late.start_up_signal[first] is False                            # a later signal is an ordinary one
    # after a recorded reset the first points are start-up points again
    sig_at = early[0]
    again = fir(x, T[:11], 13.0, 1.0, 0.5, 5.0, 0.5, reset_times=[T[sig_at] + pd.Timedelta(seconds=30)])     # a recorded reset after the signal
    assert again.index_in_segment[sig_at + 1] == 1 and again.index_in_segment[sig_at + 2] == 2


def test_g61_3():
    with pytest.raises(ZeroVariance):
        fir([13.0, 14.0], T[:2], 13.0, 0.0, 0.5, 5.0, 0.5)


def test_g61_4():
    x = [13.0] * 10
    r = fir(x, T[:10], 13.0, 1.0, 0.5, 5.0, 0.5)
    plain = fir(x, T[:10], 13.0, 1.0, 0.5, 5.0, 0.0)
    assert r.c0 == 2.5 and r.cusum.c_plus[0] == pytest.approx(2.0)                      # 2.5 + (13 - 13.5) at the first point
    assert r.cusum.c_plus[-1] < r.cusum.c_plus[0]                                       # in control: it decays towards 0, it is not topped up each point
    assert plain.cusum.c_plus == [0.0] * 10
    reset = fir(x, T[:10], 13.0, 1.0, 0.5, 5.0, 0.5, reset_times=[])                      # no recorded reset: the head start is given once
    assert reset.index_in_segment == list(range(1, 11))
    assert sum(1 for i in r.index_in_segment if i == 1) == 1


def test_g61_5(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from tests.fakes import FakeRepo
    from tests.test_xbar_r import H
    fake = FakeRepo(monkeypatch, values=[10.0])
    with TestClient(app) as c:
        r = c.post("/api/v1/events", json={"machine_id": "M1", "event_type": "CORRECTIVE_ACTION", "started_at": "2026-01-01T06:00:00Z",
                                           "reason": "restart the CUSUM after the fix"}, headers=H)
    assert r.status_code == 201
    a = [x for x in fake.audit_log if x["action"] == "EVENT_RECORDED"]
    assert a and a[0]["actor"] == "alice" and "restart" in a[0]["details"]["reason"]       # the reset is audited with user and reason
