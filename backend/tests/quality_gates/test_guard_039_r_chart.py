"""Guardrails item 39: R chart. One test per guardrail: test_g39_<n>."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import InvalidInput, ZeroVariance
from app.main import app
from app.spc import constants
from app.spc.charts_variables import RESOLUTION_MIN_DISTINCT, RESOLUTION_ZERO_SHARE, r_chart
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import Q, frozen_row


def chart(**kw):
    return chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"),
                     BASELINE_TO=pd.Timestamp("2026-01-01 03:00"), **kw)


def test_g39_1():
    with pytest.raises(InvalidInput):
        r_chart([0.0, 0.0], [1, 1])
    with pytest.raises(ZeroVariance) as e:
        r_chart([0.0, 0.0, 0.0], [5, 5, 5])
    assert "gauge resolution" in e.value.detail


def test_g39_2(monkeypatch):
    assert RESOLUTION_ZERO_SHARE == 0.25 and RESOLUTION_MIN_DISTINCT == 4
    # three distinct range values over many subgroups: inadequate resolution
    vals = []
    for r in [0.1, 0.2, 0.3] * 4:                                                      # 12 subgroups of 5, ranges 0.1 / 0.2 / 0.3
        vals += [10.0, 10.0 + r, 10.0 + r / 2, 10.0 + r / 3, 10.0 + r / 4]
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.1, sigma=0.1) | {"SIGMA_METHOD": "rbar"}
    FakeRepo(monkeypatch, values=vals, chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()["data"]
    assert "INADEQUATE_RESOLUTION" in d["warnings"]
    varied = []
    for r in [0.1, 0.35, 0.22, 0.48, 0.3, 0.17, 0.41, 0.26]:                           # eight distinct ranges, none zero
        varied += [10.0, 10.0 + r, 10.0 + r / 2, 10.0 + r / 3, 10.0 + r / 4]
    FakeRepo(monkeypatch, values=varied, chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread"}).json()["data"]
    assert "INADEQUATE_RESOLUTION" not in d["warnings"]


def test_g39_3():
    r = r_chart(np.array([0.0, 4.0, 4.5]), np.array([5, 5, 5]), 0.8)
    assert all(r.lcl_is_clamped) and all(l == 0.0 for l in r.lcl)                      # a floor of 0 never signals low


def test_g39_4():
    sigma = 0.9
    r = r_chart(np.array([2.0, 2.5, 3.0]), np.array([4, 5, 6]), sigma)                 # unequal n: per-point limits, sigma fixed
    for i, n in enumerate((4, 5, 6)):
        assert r.cl[i] == pytest.approx(constants.d2(n) * sigma, rel=1e-12)
        assert r.ucl[i] == pytest.approx(constants.D4(n) * constants.d2(n) * sigma, rel=1e-12)
        assert r.lcl[i] == pytest.approx(constants.D3(n) * constants.d2(n) * sigma, rel=1e-12)


def test_g39_5(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.1, sigma=0.1) | {"SIGMA_METHOD": "rbar"}
    FakeRepo(monkeypatch, values=[10.0 + (i % 5) * 0.1 for i in range(50)], chart=chart(), limits=[row])
    with TestClient(app) as c:
        for rule in ("WE_2_OF_3", "WG_2_2S", "NELSON_1", "run_8", "zone_a"):
            r = c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread", "rule_code": rule})
            assert r.status_code == 400 and r.json()["code"] == "RULE_NOT_APPLICABLE", (rule, r.text)
        assert c.get("/api/v1/charts/10/series", params={**Q, "panel": "spread", "rule_code": "beyond_limit"}).status_code == 200
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 200            # the main panel is unaffected
