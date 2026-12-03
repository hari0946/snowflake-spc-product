"""Guardrails items 72-73: G chart and T chart. Test names: test_g<item>_<guardrail>."""
import json

import numpy as np
import pandas as pd
import pytest

from app.errors import BadArgument, InsufficientData, ZeroVariance
from app.spc.charts_attribute import InvalidCounts, exponential_fit_warning, g_chart, g_limits, t_back_transform, t_chart, t_transform
from tests.test_charts_api import Q
from tests.test_g_chart import get as g_get, setup as g_setup
from tests.test_t_chart import cum, get as t_get, setup as t_setup


def test_g72_1():
    with pytest.raises(ZeroVariance):
        g_chart([0, 0, 0, 0])
    with pytest.raises(ZeroVariance):
        g_limits(0.0)


def test_g72_2():
    assert g_chart([3, 5, 2, 8, 4] * 3).is_trial is True and g_chart([3, 5, 2, 8, 4] * 4).is_trial is False


def test_g72_3(monkeypatch):
    g_setup(monkeypatch, [0, 3, 6, 9, 12, 15, 18, 21, 24, 27])
    prob = g_get().json()["data"]
    three = g_get({**Q, "limit_form": "three_sigma"}).json()["data"]
    assert "THREE_SIGMA_FALSE_ALARM_ABOUT_1_8_PCT" in three["warnings"] and "THREE_SIGMA_FALSE_ALARM_ABOUT_1_8_PCT" not in prob["warnings"]
    ucl3 = g_limits(20.0, "three_sigma")[0]
    p_signal = (1 - 1 / 21.0) ** (np.floor(ucl3) + 1)                                      # P(g > UCL) for the geometric model, p_hat = 1/21
    assert 0.015 < p_signal < 0.021                                                        # about 1.8 % per point, not the nominal 0.27 %


def test_g72_4(monkeypatch):
    g_setup(monkeypatch, [0, 3, 3, 6, 9])
    from tests.test_g_chart import chart
    from tests.fakes import FakeRepo
    fake = g_setup(monkeypatch, [0, 3, 3, 6, 9]) or None
    from app.services import charts as ch
    import asyncio
    from app.db import repo
    ev, gaps, _ = asyncio.run(ch._g_events(chart(), pd.Timestamp("2026-01-01").to_pydatetime(), pd.Timestamp("2026-02-01").to_pydatetime()))
    assert list(ev["EVENT_ID"]) == sorted(ev["EVENT_ID"]) and gaps == [None, 3, 0, 3, 3]   # tied timestamps ordered by EVENT_ID, gap 0 between them


def test_g72_5():
    for bad in ([3, -1, 2], [3, 2.5, 2], [3, float("nan")], [3, float("inf")]):
        with pytest.raises(InvalidCounts):
            g_chart(bad)


def test_g72_6():
    for gb in (0.0, -1.0):
        with pytest.raises(ZeroVariance):
            g_limits(gb)
    import math
    for gb in (1e-9, 0.5, 20.0, 1e9):
        ucl, lcl, med, p_hat, p5, ts, clamped = g_limits(gb)
        assert all(math.isfinite(v) for v in (ucl, lcl, med, p5, ts)) and 0 < p_hat < 1       # ln(0) is never reached


def test_g73_1(monkeypatch):
    with pytest.raises(BadArgument):
        t_transform([3.0, -1.0])
    assert t_transform([0.0])[0] == 0.0
    t_setup(monkeypatch, cum([5, 6, 0, 7, 8, 5, 6]))                                          # a zero interval: two events at the same instant
    d = t_get().json()["data"]
    assert "POSSIBLE_DUPLICATE_EVENT" in d["warnings"]


def test_g73_2():
    assert t_chart([5.0 + (i % 4) for i in range(19)]).is_trial is True and t_chart([5.0 + (i % 4) for i in range(20)]).is_trial is False


def test_g73_3():
    r = t_chart([2.0, 30.0, 1.0, 25.0, 3.0, 40.0, 2.0, 35.0])
    assert r.lcl_y <= 0 and r.lcl_is_clamped is True and r.lcl_time == 0.0               # no low-side signal; the response says so


def test_g73_4(monkeypatch):
    rng = np.random.default_rng(3)
    expo = rng.exponential(10.0, 60)
    unif = rng.uniform(9.0, 11.0, 60)
    assert exponential_fit_warning(expo) is False and exponential_fit_warning(unif) is True
    assert exponential_fit_warning([1.0, 2.0]) is None
    t_setup(monkeypatch, cum(list(np.round(unif[:12], 3))))
    assert "NOT_EXPONENTIAL" in t_get().json()["data"]["warnings"]


def test_g73_5(monkeypatch):
    t_setup(monkeypatch, [0, 5, 5, 11, 20])                                                   # two events share the timestamp of hour 5
    d = t_get().json()["data"]
    assert [p["event_id"] for p in d["points"]] == sorted(p["event_id"] for p in d["points"])


def test_g73_6():
    assert np.isnan(t_back_transform(1e300)[()]) or np.isnan(t_back_transform(np.array([1e300]))[0])
    r = t_chart([1e100, 2e100, 1.5e100, 1.2e100, 1.8e100])
    assert np.isnan(r.ucl_time) or r.ucl_time is None or np.isfinite(r.ucl_time)
    assert np.isfinite(t_back_transform(np.array([5.0]))[0])
