"""Guardrails items 66-69: P, NP, C and U charts. Test functions are named test_g<item>_<guardrail>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import PreconditionFailed, ZeroVariance
from app.main import app
from app.spc.charts_attribute import InvalidCounts, c_chart, np_chart, p_chart, u_chart
from app.spc import rules
from tests.fakes import FakeRepo, chart_row, inspections_frame
from tests.test_charts_api import Q, frozen_row


def attr_chart(code, **kw):
    base = dict(CHART_TYPE=code, SUBGROUP_MODE="column", RULE_SET="WE", BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:30"))
    return chart_row(**{**base, **kw})


def route(monkeypatch, code, d, n, defects=None, limits=None):
    fake = FakeRepo(monkeypatch, values=[], chart=attr_chart(code), limits=limits or [])
    fake.inspections = inspections_frame(d, n, defects=defects)
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


# ---- 66 P chart
def test_g66_1(monkeypatch):
    for d, n in (([3, 5], [100, 0]), ([3, 105], [100, 100]), ([3, -1], [100, 100]), ([3, 2.5], [100, 100])):
        with pytest.raises(InvalidCounts) as e:
            p_chart(d, n)
        assert e.value.rows == [1]
    r = route(monkeypatch, "P_CHART", [3, 12, 2], [100, 10, 0])
    assert r.status_code == 400 and r.json()["code"] == "INVALID_INSPECTION" and r.json()["inspection_ids"] == [5001, 5002]


def test_g66_2():
    for d in ([0, 0, 0], [100, 100, 100]):
        with pytest.raises(ZeroVariance):
            p_chart(d, [100, 100, 100])


def test_g66_3():
    r = p_chart([1, 0, 2, 1, 0], [50, 50, 50, 50, 50])                                  # n p_bar = 1.0: below 5
    assert r.small_count_warning is True
    assert p_chart([4, 6, 3, 5, 7], [100] * 5).small_count_warning is False


def test_g66_4(monkeypatch):
    r = p_chart([0, 1, 0, 1, 0, 2], [100] * 6)
    assert all(r.lcl_is_clamped) and r.lcl == [0.0] * 6                                  # LCL clamped at 0: a count of 0 is never a low signal
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.01, sigma=0.0) | {"SIGMA_METHOD": "p_chart"}
    d = route(monkeypatch, "P_CHART", [0, 0, 0, 0, 0, 0], [100] * 6, limits=[row]).json()["data"]
    assert not any(s["side"] == "low" and s["rule_code"] == "beyond_limit" for p in d["points"] for s in p["signals"])


def test_g66_5(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=0.05, sigma=0.0) | {"SIGMA_METHOD": "p_chart"}
    d = route(monkeypatch, "P_CHART", [5, 5, 5, 5, 5, 5, 5, 5, 5, 5], [100, 100, 100, 100, 100, 100, 100, 100, 100, 100], limits=[row]).json()["data"]
    assert all(p["z"] is not None for p in d["points"])                                  # the rules see z_i, not raw p_i
    assert [round(p["z"], 6) for p in d["points"]][:2] == [0.0, 0.0] and all(p["value"] == pytest.approx(0.05) for p in d["points"])


def test_g66_6():
    for d, n in (([1e30], [1e30]), ([5], [2 ** 31 + 1]), ([2 ** 33], [2 ** 34]), ([float("nan")], [100]), ([5], [float("inf")])):
        with pytest.raises(InvalidCounts):
            p_chart(d, n)
    assert p_chart([5], [2 ** 31]).pbar > 0


# ---- 67 NP chart
def test_g67_1(monkeypatch):
    with pytest.raises(PreconditionFailed) as e:
        np_chart([4, 6, 3], [100, 100, 150])
    assert e.value.status_code == 409 and e.value.code == "UNEQUAL_SAMPLE_SIZE"
    r = route(monkeypatch, "NP_CHART", [4, 6, 3, 5], [100, 100, 150, 100])
    assert r.status_code == 409


def test_g67_2():
    with pytest.raises(ZeroVariance):
        np_chart([0, 0, 0], [100, 100, 100])


def test_g67_3():
    r = np_chart([0, 1, 0, 1, 0], [100] * 5)
    assert r.lcl == 0.0 and r.lcl_is_clamped is True and r.cl == pytest.approx(0.4)


def test_g67_4():
    assert np_chart([0, 1, 0, 1, 0], [100] * 5).small_count_warning is True            # n p_bar = 0.4: exact limits recommended
    assert np_chart([4, 6, 3, 5, 7], [100] * 5).small_count_warning is False


def test_g67_5():
    for d, n in (([4, 120], [100, 100]), ([4, 2.5], [100, 100]), ([4, -1], [100, 100])):
        with pytest.raises(InvalidCounts):
            np_chart(d, n)


# ---- 68 C chart
def test_g68_1():
    with pytest.raises(ZeroVariance):
        c_chart([0, 0, 0, 0])


def test_g68_2(monkeypatch):
    for bad in ([3, -1, 2], [3, 2.5, 2]):
        with pytest.raises(InvalidCounts):
            c_chart(bad)
    r = route(monkeypatch, "C_CHART", [0] * 3, [1] * 3, defects=[3, -1, 2])
    assert r.status_code == 400


def test_g68_3():
    with pytest.raises(PreconditionFailed) as e:
        c_chart([3, 5, 4], units=[2, 3, 2])
    assert e.value.code == "UNEQUAL_UNITS" and "U chart" in e.value.detail


def test_g68_4():
    clustered = [0, 12, 0, 1, 0, 15, 0, 0, 1, 14, 0, 2]
    assert c_chart(clustered).dispersion_ratio > 2
    assert 0.3 < c_chart([3, 5, 4, 6, 2, 4, 5, 3]).dispersion_ratio < 1.5


def test_g68_5():
    r = c_chart([3, 5, 4, 6, 2])
    assert r.lcl == 0.0 and r.lcl_is_clamped is True and r.cbar == 4.0 and r.ucl == pytest.approx(10.0)


def test_g68_6():
    for bad in ([1e30], [float("nan")], [float("inf")], [2 ** 31 + 1]):
        with pytest.raises(InvalidCounts):
            c_chart(bad + [3])


# ---- 69 U chart
def test_g69_1(monkeypatch):
    for units in ([2, 0, 3], [2, -1, 3], [2, float("nan"), 3], [2, float("inf"), 3]):
        with pytest.raises(InvalidCounts):
            u_chart([6, 9, 4], units)
    r = route(monkeypatch, "U_CHART", [0] * 3, [2, 0, 3], defects=[6, 9, 4])
    assert r.status_code == 400


def test_g69_2():
    with pytest.raises(ZeroVariance):
        u_chart([0, 0, 0], [2, 3, 2])


def test_g69_3():
    r = u_chart([1, 0, 1, 0, 1], [2, 3, 2, 3, 2])
    assert all(r.lcl_is_clamped) and all(v == 0.0 for v in r.lcl)


def test_g69_4():
    clustered = u_chart([0, 30, 0, 2, 0, 28, 1, 0, 25, 0, 0, 1, 27, 0, 0, 1, 0, 30, 0, 1], [2] * 20)
    assert clustered.dispersion.verdict == "overdispersed" and clustered.dispersion.sigma_z > 1.5       # suggests Laney U'
    ok = u_chart([6, 9, 4, 10, 5, 7, 8, 6], [2, 3, 2, 3, 2, 3, 2, 3])
    assert ok.dispersion.verdict in ("poisson_ok", "underdispersed", "overdispersed")


def test_g69_5():
    for bad in ([6, -1, 4], [6, 2.5, 4]):
        with pytest.raises(InvalidCounts):
            u_chart(bad, [2, 3, 2])
