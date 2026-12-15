# Say that this file tests guardrail items 72 and 73, the G chart and the T chart.
"""Guardrails items 72-73: G chart and T chart. Test names: test_g<item>_<guardrail>."""
# Import json to build settings as text.
import json

# Import numpy to work with numbers.
import numpy as np
# Import pandas to build timestamps.
import pandas as pd
# Import pytest to run the tests and check for expected errors.
import pytest

# Import the three error types the charts can raise.
from app.errors import BadArgument, InsufficientData, ZeroVariance
# Import the attribute chart functions for G and T charts.
from app.spc.charts_attribute import InvalidCounts, exponential_fit_warning, g_chart, g_limits, t_back_transform, t_chart, t_transform
# Import the query values.
from tests.test_charts_api import Q
# Import the G chart helpers from the G chart tests.
from tests.test_g_chart import get as g_get, setup as g_setup
# Import the T chart helpers from the T chart tests.
from tests.test_t_chart import cum, get as t_get, setup as t_setup


# Start the test for guardrail 72.1, which covers counts of zero.
def test_g72_1():
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to build the G chart where every gap is zero.
        g_chart([0, 0, 0, 0])
    # Expect a zero-variance error in the next block.
    with pytest.raises(ZeroVariance):
        # Try to work out limits with a mean of zero.
        g_limits(0.0)


# Start the test for guardrail 72.2, which covers trial limits.
def test_g72_2():
    # Check that 15 gaps are a trial and 20 gaps are not.
    assert g_chart([3, 5, 2, 8, 4] * 3).is_trial is True and g_chart([3, 5, 2, 8, 4] * 4).is_trial is False


# Start the test for guardrail 72.3, which covers the three-sigma form.
def test_g72_3(monkeypatch):
    # Set up the fake database with ten events.
    g_setup(monkeypatch, [0, 3, 6, 9, 12, 15, 18, 21, 24, 27])
    # Get the series with the probability limits and read the data part.
    prob = g_get().json()["data"]
    # Get the series with the three-sigma limits and read the data part.
    three = g_get({**Q, "limit_form": "three_sigma"}).json()["data"]
    # Check that the three-sigma form shows the false alarm warning and the probability form does not.
    assert "THREE_SIGMA_FALSE_ALARM_ABOUT_1_8_PCT" in three["warnings"] and "THREE_SIGMA_FALSE_ALARM_ABOUT_1_8_PCT" not in prob["warnings"]
    # Work out the three-sigma upper limit for a mean gap of 20.
    ucl3 = g_limits(20.0, "three_sigma")[0]
    # Work out the chance of passing that limit for a geometric model.
    p_signal = (1 - 1 / 21.0) ** (np.floor(ucl3) + 1)                                      # P(g > UCL) for the geometric model, p_hat = 1/21
    # Check that the chance is about 1.8 percent and not the nominal 0.27 percent.
    assert 0.015 < p_signal < 0.021                                                        # about 1.8 % per point, not the nominal 0.27 %


# Start the test for guardrail 72.4, which covers events with the same time.
def test_g72_4(monkeypatch):
    # Set up the fake database with five events, two on the same time.
    g_setup(monkeypatch, [0, 3, 3, 6, 9])
    # Import the chart helper.
    from tests.test_g_chart import chart
    # Import the fake database class.
    from tests.fakes import FakeRepo
    # Set up the fake database again.
    fake = g_setup(monkeypatch, [0, 3, 3, 6, 9]) or None
    # Import the charts service under a short name.
    from app.services import charts as ch
    # Import asyncio to run an async function.
    import asyncio
    # Import the repo module.
    from app.db import repo
    # Get the events and the gaps from the service.
    ev, gaps, _ = asyncio.run(ch._g_events(chart(), pd.Timestamp("2026-01-01").to_pydatetime(), pd.Timestamp("2026-02-01").to_pydatetime()))
    # Check that events with equal times are ordered by event id and the gap between them is zero.
    assert list(ev["EVENT_ID"]) == sorted(ev["EVENT_ID"]) and gaps == [None, 3, 0, 3, 3]   # tied timestamps ordered by EVENT_ID, gap 0 between them


# Start the test for guardrail 72.5, which covers bad counts.
def test_g72_5():
    # Loop over four lists with a negative, decimal, not-a-number or infinite count.
    for bad in ([3, -1, 2], [3, 2.5, 2], [3, float("nan")], [3, float("inf")]):
        # Expect an invalid-counts error in the next block.
        with pytest.raises(InvalidCounts):
            # Try to build the G chart with that list.
            g_chart(bad)


# Start the test for guardrail 72.6, which covers extreme gap values.
def test_g72_6():
    # Loop over a zero and a negative mean.
    for gb in (0.0, -1.0):
        # Expect a zero-variance error in the next block.
        with pytest.raises(ZeroVariance):
            # Try to work out limits with that mean.
            g_limits(gb)
    # Import math to check numbers.
    import math
    # Loop over four mean gaps from tiny to huge.
    for gb in (1e-9, 0.5, 20.0, 1e9):
        # Work out the limits and the helper values.
        ucl, lcl, med, p_hat, p5, ts, clamped = g_limits(gb)
        # Check that every value is finite and the probability is between 0 and 1.
        assert all(math.isfinite(v) for v in (ucl, lcl, med, p5, ts)) and 0 < p_hat < 1       # ln(0) is never reached


# Start the test for guardrail 73.1, which covers a gap of zero.
def test_g73_1(monkeypatch):
    # Expect a bad-argument error in the next block.
    with pytest.raises(BadArgument):
        # Try to transform a negative interval.
        t_transform([3.0, -1.0])
    # Check that an interval of zero stays zero.
    assert t_transform([0.0])[0] == 0.0
    # Set up the fake database with two events at the same instant.
    t_setup(monkeypatch, cum([5, 6, 0, 7, 8, 5, 6]))                                          # a zero interval: two events at the same instant
    # Get the series and read the data part.
    d = t_get().json()["data"]
    # Check that the possible duplicate event warning is present.
    assert "POSSIBLE_DUPLICATE_EVENT" in d["warnings"]


# Start the test for guardrail 73.2, which covers trial limits.
def test_g73_2():
    # Check that 19 intervals are a trial and 20 are not.
    assert t_chart([5.0 + (i % 4) for i in range(19)]).is_trial is True and t_chart([5.0 + (i % 4) for i in range(20)]).is_trial is False


# Start the test for guardrail 73.3, which covers the lower limit.
def test_g73_3():
    # Build the T chart with intervals that alternate between short and long.
    r = t_chart([2.0, 30.0, 1.0, 25.0, 3.0, 40.0, 2.0, 35.0])
    # Check that the lower limit is clamped to zero and so there is no low-side signal.
    assert r.lcl_y <= 0 and r.lcl_is_clamped is True and r.lcl_time == 0.0               # no low-side signal; the response says so


# Start the test for guardrail 73.4, which covers the exponential fit.
def test_g73_4(monkeypatch):
    # Create a random number generator with a fixed seed.
    rng = np.random.default_rng(3)
    # Make 60 exponential intervals.
    expo = rng.exponential(10.0, 60)
    # Make 60 uniform intervals.
    unif = rng.uniform(9.0, 11.0, 60)
    # Check that the exponential data fits and the uniform data gives the warning.
    assert exponential_fit_warning(expo) is False and exponential_fit_warning(unif) is True
    # Check that too little data gives no answer.
    assert exponential_fit_warning([1.0, 2.0]) is None
    # Set up the fake database with uniform intervals.
    t_setup(monkeypatch, cum(list(np.round(unif[:12], 3))))
    # Check that the not-exponential warning is present.
    assert "NOT_EXPONENTIAL" in t_get().json()["data"]["warnings"]


# Start the test for guardrail 73.5, which covers events with the same time.
def test_g73_5(monkeypatch):
    # Set up the fake database with two events at the same hour.
    t_setup(monkeypatch, [0, 5, 5, 11, 20])                                                   # two events share the timestamp of hour 5
    # Get the series and read the data part.
    d = t_get().json()["data"]
    # Check that points with the same time are ordered by event id.
    assert [p["event_id"] for p in d["points"]] == sorted(p["event_id"] for p in d["points"])


# Start the test for guardrail 73.6, which covers huge numbers.
def test_g73_6():
    # Check that the back transform of a huge number gives not-a-number.
    assert np.isnan(t_back_transform(1e300)[()]) or np.isnan(t_back_transform(np.array([1e300]))[0])
    # Build the T chart with huge intervals.
    r = t_chart([1e100, 2e100, 1.5e100, 1.2e100, 1.8e100])
    # Check that the upper limit is a real number, missing or not-a-number but not a crash.
    assert np.isnan(r.ucl_time) or r.ucl_time is None or np.isfinite(r.ucl_time)
    # Check that a normal number transforms back correctly.
    assert np.isfinite(t_back_transform(np.array([5.0]))[0])
