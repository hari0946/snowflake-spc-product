"""Guardrails item 35: Limits for variable subgroup sizes. One test per guardrail: test_g35_<n>."""
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc import subgroups as sg
from tests.fakes import FakeRepo
from tests.test_charts_api import Q, frozen_row
from tests.test_variable_subgroups import chart
from tests.test_xbar_r import H


def test_g35_1(monkeypatch):
    r = sg.limits_for_variable_subgroup_sizes([5, 1, 4], [10.0, 12.0, 11.0], [1.0, None, 2.0])
    assert r.n == [5, 1, 4] and r.hollow == [False, True, False]
    assert r.ucl[1] - r.cl == pytest.approx(3 * r.sigma, rel=1e-12)                   # the widest limits
    assert r.ucl[1] - r.cl > r.ucl[0] - r.cl > 0
    same = sg.limits_for_variable_subgroup_sizes([5, 4], [10.0, 11.0], [1.0, 2.0])
    assert r.s_p == pytest.approx(math.sqrt((4 * 1.0 + 3 * 4.0) / 7), rel=1e-12) == same.s_p            # the one-reading subgroup adds nothing
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.0, sigma=1.0) | {"SIGMA_METHOD": "pooled_s_variable"}
    FakeRepo(monkeypatch, values=[0.0] * 5 + [2.5], chart=chart(), limits=[row])
    with TestClient(app) as c:
        pts = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["points"]
    assert [p["hollow"] for p in pts] == [False, True]


def test_g35_2(monkeypatch):
    with pytest.raises(ZeroVariance):
        sg.limits_for_variable_subgroup_sizes([5, 3], [10.0, 11.0], [0.0, 0.0])
    FakeRepo(monkeypatch, values=[5.0] * 10, chart=chart())
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 422


def test_g35_3():
    r = sg.limits_for_variable_subgroup_sizes([2, 9], [10.0, 11.0], [1.0, 1.2])
    assert r.size_ratio == 4.5 and r.suggest_standardised is True and "standardised" in r.hint
    ok = sg.limits_for_variable_subgroup_sizes([4, 8], [10.0, 11.0], [1.0, 1.2])
    assert ok.size_ratio == 2.0 and ok.suggest_standardised is False and ok.hint is None


def test_g35_4():
    for sizes in ([1], [1, 1, 1]):
        with pytest.raises(InsufficientData):                                         # d = sum(n_i - 1) + 1 would be 1
            sg.limits_for_variable_subgroup_sizes(sizes, [1.0] * len(sizes), [None] * len(sizes))
    r = sg.limits_for_variable_subgroup_sizes([2], [10.0], [1.0])
    assert r.d == 2 and r.c4 == sg.c4_n(2)


def test_g35_5():
    for bad in ([5, 0, 4], [5, -2, 4]):
        with pytest.raises(ValueError) as e:
            sg.limits_for_variable_subgroup_sizes(bad, [1.0, 2.0, 3.0], [1.0, 1.0, 1.0])
        assert getattr(e.value, "status_code", None) == 400
    with pytest.raises(ValueError):
        sg.limits_for_variable_subgroup_sizes([5, 4], [1.0, float("nan")], [1.0, 1.0])


def test_g35_6(monkeypatch):
    values = [10, 12, 11, 13, 9, 20, 22, 21, 23, 19]
    fake = FakeRepo(monkeypatch, values=values, chart=chart())
    with TestClient(app) as c:
        d = c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["data"]
    cl, sigma = d["cl"], d["sigma"]
    # later subgroups of other sizes: the frozen sigma and CL are used, per-point limits are cl +/- 3 sigma / sqrt(n_i), and nothing is rewritten
    more = values + [15.0, 15.5, 14.5, 16.0, 15.0, 15.2, 40.0, 41.0]
    FakeRepo(monkeypatch, values=more, chart=chart(), limits=[frozen_row("2026-01-01 00:00", None, 1, cl=cl, sigma=sigma) | {"SIGMA_METHOD": "pooled_s_variable"}])
    with TestClient(app) as c:
        series = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
        again = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    for p in series["points"]:
        assert p["cl"] == pytest.approx(cl, abs=1e-12) and p["ucl"] - p["cl"] == pytest.approx(3 * sigma / math.sqrt(p["n"]), rel=1e-9)
    assert series["points"] == again["points"] and len(fake.inserted_limits) == 1
