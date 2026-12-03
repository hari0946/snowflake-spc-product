"""Guardrails item 40: S chart. One test per guardrail: test_g40_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InsufficientData, InvalidInput, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import s_chart
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row


def chart(**kw):
    base = dict(CHART_TYPE="XBAR_S", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 03:00"))
    return chart_row(**{**base, **kw})


def test_g40_1():
    with pytest.raises(InvalidInput):
        s_chart([None, None], [1, 1]) if False else s_chart([float("nan"), float("nan")], [1, 1])
    with pytest.raises(ZeroVariance):
        s_chart([0.0, 0.0, 0.0], [5, 5, 5])


def test_g40_2():
    r = s_chart(np.array([0.0, 1.0, 0.9]), np.array([5, 5, 5]), 1.0)
    assert all(r.lcl_is_clamped) and all(v == 0.0 for v in r.lcl)                       # B3 = 0 for n = 5: a floor, never a low signal
    from app.spc.series import SeriesLimit, assemble_spread_series
    t = pd.date_range("2026-01-01", periods=3, freq="h")
    lim = SeriesLimit(9, 14.0, 17.0, 11.0, 0.8, "sbar", False, None, None, None, False, False, None)
    pts, _, _ = assemble_spread_series(np.arange(3), np.arange(1, 4), t, np.array([0.9, 0.0, 1.0]), np.array([5, 5, 5]), [lim], "inclusive", "s")
    assert not any(s["side"] == "LOWER" for p in pts for s in p["signals"])


def test_g40_3():
    with pytest.raises(ZeroVariance):                                                    # unequal n, pooled sigma 0: no limits
        s_chart([0.0, 0.0, 0.0], [5, 4, 6])


def test_g40_4(monkeypatch):
    from tests.fakes import measurements_frame
    vals = [10.0, 11.0, 12.0, 13.0, 14.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    f = measurements_frame(vals)
    f["SUBGROUP_ID"] = [1] * 5 + [2] + [3] * 5                                       # the middle subgroup has a single valid reading
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.0) | {"SIGMA_METHOD": "sbar"}
    fake = FakeRepo(monkeypatch, values=vals, chart=chart(SUBGROUP_MODE="column", SUBGROUP_SIZE=None), limits=[row])
    fake.frame_override = f
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"})
    assert d.status_code in (200, 409), d.text
    if d.status_code == 200:
        d = d.json()["data"]
        assert d["n_skipped"] == 1                                                   # the one-reading subgroup has no S: counted
        assert all(p["value"] != 0.0 for p in d["points"])                           # and never plotted as 0
    sk = s_chart(np.array([1.0, float("nan"), 1.2]), np.array([5, 1, 5]), 1.0)
    assert np.isnan(sk.cl[1])


def test_g40_5(monkeypatch):
    # Phase II reads the frozen row: more data later does not move CL / S-bar
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.0) | {"SIGMA_METHOD": "sbar"}
    base = [10.0 + (i % 5) for i in range(50)]
    FakeRepo(monkeypatch, values=base, chart=chart(), limits=[row])
    with TestClient(app) as c:
        a = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()["data"]["limits"]
    FakeRepo(monkeypatch, values=base + [30.0, 31.0, 32.0, 33.0, 34.0] * 3, chart=chart(), limits=[row])
    with TestClient(app) as c:
        b = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()["data"]["limits"]
    assert a == b and a[0]["cl"] == pytest.approx(constants.c4(5) * 1.0 * np.sqrt(5), rel=1e-9)   # the row stores sigma_xbar: sigma hat = sigma_xbar sqrt(n)
