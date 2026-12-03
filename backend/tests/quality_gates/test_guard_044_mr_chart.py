"""Guardrails item 44: Moving range (MR) chart. One test per guardrail: test_g44_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import moving_range_mr_chart
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row

SP = {**Q, "panel": "spread"}


def wide(**kw):
    return chart_row(BASELINE_TO=pd.Timestamp("2026-01-01 02:00"), **kw)


def get_spread(monkeypatch, values, events=(), limits=(), params=None, chart=None):
    fake = FakeRepo(monkeypatch, values=values, chart=chart or wide(), limits=list(limits))
    fake.events = list(events)
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params={**SP, **(params or {})})


def test_g44_1(monkeypatch):
    with pytest.raises((InsufficientData, ValueError)):
        moving_range_mr_chart([5.0])
    with pytest.raises(ZeroVariance):
        moving_range_mr_chart([5.0, 5.0, 5.0])
    r = get_spread(monkeypatch, [5.0])
    assert r.status_code == 200 and r.json()["data"]["points"] == []                 # one reading: no moving range to plot


def test_g44_2(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.5) | {"SIGMA_METHOD": "mr"}
    for rule in ("WE_1_2S", "WG_2_2S", "run_8", "zone_c", "NELSON_2"):
        r = get_spread(monkeypatch, [10.0 + (i % 4) * 0.3 for i in range(20)], limits=[row], params={"rule_code": rule})
        assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", rule
    assert get_spread(monkeypatch, [10.0 + (i % 4) * 0.3 for i in range(20)], limits=[row], params={"rule_code": "beyond_limit"}).status_code == 200


def test_g44_3(monkeypatch):
    ev = [(1, "M1", "CHANGEOVER", "2026-01-01 00:04:30", None, None)]
    vals = [10.0, 10.2, 9.9, 10.1, 10.0, 25.0, 25.2, 24.9, 25.1]                       # the jump 10.0 -> 25.0 straddles the changeover
    d = get_spread(monkeypatch, vals, events=ev).json()["data"]
    assert len(d["points"]) == 7 and max(p["value"] for p in d["points"]) < 1.0       # the 15.0 range is never formed
    d = get_spread(monkeypatch, vals).json()["data"]
    assert len(d["points"]) == 8 and max(p["value"] for p in d["points"]) == pytest.approx(15.0)


def test_g44_4(monkeypatch):
    r = get_spread(monkeypatch, [10.0, 11.0, float("nan"), 12.5, float("inf"), 11.5])
    d = r.json()
    assert r.status_code == 200 and d["meta"]["n_null"] == 2
    assert [round(p["value"], 6) for p in d["data"]["points"]] == [1.0, 1.5, 1.0] and all(np.isfinite(p["value"]) for p in d["data"]["points"])


def test_g44_5(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=0.5) | {"SIGMA_METHOD": "mr"}
    vals = [10.0 + (i % 4) * 0.3 for i in range(20)]
    a = get_spread(monkeypatch, vals, limits=[row]).json()["data"]["limits"]
    b = get_spread(monkeypatch, vals + [30.0, 31.0], limits=[row]).json()["data"]["limits"]
    assert a == b                                                                     # Phase II reads the frozen row: more data moves nothing
    assert a[0]["cl"] == pytest.approx(0.5 * constants.d2(2), rel=1e-12)


def test_g44_6():
    # the sheet prints 3.267; the product returns the full-precision constant D4(2) = 3.26653...
    r = moving_range_mr_chart([10.0, 11.0, 10.5, 11.5], 1.0)
    assert r.ucl == pytest.approx(constants.D4(2), rel=1e-12) and abs(r.ucl - 3.267) < 1e-3 and r.ucl != 3.267
    assert constants.D4(2) == pytest.approx(1 + 3 * constants.d3(2) / constants.d2(2), rel=1e-12)
