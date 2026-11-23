import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, InvalidInput, PreconditionFailed, ZeroVariance
from app.main import app
from app.models.charts import SpreadSeriesOut
from app.spc import constants
from app.spc.charts_variables import inadequate_resolution, r_chart, x_bar_chart_with_r
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
SPREAD = {**Q, "panel": "spread"}


def test_sample_b_n5():
    r = r_chart([4.0] * 4, [5] * 4)
    assert_close(r.rbar, 4.0)
    assert_close(r.ucl[0], 8.4580)
    assert r.lcl[0] == 0.0 and r.lcl_is_clamped[0] is True
    assert_close(constants.D4(5), 2.1145)
    assert_close(r.cl[0], 4.0)
    assert_close(r.sigma, 4 / constants.d2(5), 1e-9)
    assert r.is_trial is True and r.n == 5


def test_zone_lines():
    r = r_chart([4.0] * 4, [5] * 4)
    step = constants.d3(5) / constants.d2(5) * 4.0
    assert_close(r.zone_upper[0][0], 4.0 + step, 1e-9)
    assert_close(r.zone_upper[1][0], 4.0 + 2 * step, 1e-9)
    assert_close(r.zone_lower[0][0], 4.0 - step, 1e-9)


def test_lcl_positive_from_n7():
    r = r_chart([4.0] * 4, [7] * 4)
    assert r.lcl_is_clamped[0] is False and r.lcl[0] > 0
    assert_close(r.lcl[0] / r.cl[0], constants.D3(7), 1e-9)


def test_unequal_sizes_get_per_point_limits_with_sigma_fixed():
    sigma = 1.7
    r = r_chart([3.0, 4.0, 5.0], [3, 5, 8], sigma)
    for i, n in enumerate([3, 5, 8]):
        assert_close(r.cl[i], constants.d2(n) * sigma, 1e-9)
        assert_close(r.ucl[i], constants.D4(n) * r.cl[i], 1e-9)
        assert_close(r.lcl[i], constants.D3(n) * r.cl[i], 1e-9)
    assert r.sigma == sigma and r.n is None and r.rbar is None
    one = r_chart([np.nan, 4.0], [1, 5], sigma)                    # a one-reading subgroup has no range
    assert one.valid == [False, True] and math.isnan(one.cl[0])


def test_edges():
    with pytest.raises(InvalidInput):
        r_chart([float("nan")] * 3, [1, 1, 1])
    with pytest.raises(ZeroVariance):
        r_chart([0.0, 0.0], [5, 5])
    with pytest.raises(PreconditionFailed):
        r_chart([1.0, 2.0], [5, 4])
    with pytest.raises(InsufficientData):
        r_chart([], [])
    with pytest.raises(ValueError):
        r_chart([1.0], [5], -1.0)


def test_resolution_notice():
    assert inadequate_resolution([4, 4, 4, 4]) is True                  # one distinct value
    assert inadequate_resolution([1, 2, 3, 4, 5]) is False
    assert inadequate_resolution([0, 1, 2, 3]) is False                 # 25 % zeros is not more than 25 %
    assert inadequate_resolution([0, 0, 1, 2, 3, 4]) is True            # 33 % zeros
    assert inadequate_resolution([1, 2, 3]) is True                     # 3 distinct
    assert inadequate_resolution([]) is False


# ---- route ----

def chart(**kw):
    base = dict(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE",
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    return chart_row(**{**base, **kw})


def spread(monkeypatch, values, rows="frozen", params=None, ch=None):
    lim = x_bar_chart_with_r([13, 14, 12, 15], [4.0] * 4, [5] * 4)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=lim.cl, sigma=lim.sigma_xbar)
    row.update(UCL=lim.ucl, LCL=lim.lcl, N_POINTS=4, SIGMA_METHOD="rbar")
    FakeRepo(monkeypatch, values=values, chart=ch or chart(), limits=[row] if rows == "frozen" else [])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or SPREAD)


def subgroup(rng):                       # five readings with the given range
    return [10.0, 10.0 + rng / 2, 10.0 + rng, 10.0 + rng / 4, 10.0 + rng / 3]


def test_all_ranges_4_in_control(monkeypatch):
    r = spread(monkeypatch, SAMPLE_B)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SpreadSeriesOut.model_json_schema()).validate(d)
    assert d["panel"] == "spread" and d["chart_type"] == "XBAR_R" and d["in_control"] is True
    assert [p["value"] for p in d["points"]] == [4.0] * 4 and [p["subgroup_id"] for p in d["points"]] == [1, 2, 3, 4]
    lim = d["limits"][0]
    assert_close(lim["cl"], 4.0)
    assert_close(lim["ucl"], 8.4580)
    assert lim["lcl"] == 0.0 and lim["lcl_is_clamped"] is True and lim["is_trial"] is True and lim["limit_id"] == 1
    assert_close(lim["sigma"], 4 / constants.d2(5), 1e-9)
    assert d["warnings"] == ["INADEQUATE_RESOLUTION"]                  # all four baseline ranges equal: 1 distinct value


def test_range_9_signals_range_0_does_not(monkeypatch):
    d = spread(monkeypatch, list(SAMPLE_B) + subgroup(9.0)).json()["data"]
    p = d["points"][4]
    assert p["value"] == 9.0 and [(s["rule_code"], s["side"]) for s in p["signals"]] == [("beyond_limit", "high")]
    assert d["in_control"] is False and all(q["signals"] == [] for q in d["points"][:4])
    d = spread(monkeypatch, list(SAMPLE_B) + [10.0] * 5).json()["data"]
    assert d["points"][4]["value"] == 0.0 and d["points"][4]["signals"] == [] and d["in_control"] is True


def test_clamped_lcl_never_signals_even_inclusive(monkeypatch):
    import json
    import os
    r = spread(monkeypatch, list(SAMPLE_B) + [10.0] * 5, rows="frozen")
    monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "LIMIT_COMPARISON": "inclusive"}))
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=SPREAD).json()["data"]
    assert d["points"][4]["signals"] == []                                # range 0 is on the floor, not below a limit


def test_exactly_on_ucl_is_not_flagged_when_strict(monkeypatch):
    ucl = spread(monkeypatch, SAMPLE_B).json()["data"]["limits"][0]["ucl"]
    d = spread(monkeypatch, list(SAMPLE_B) + [0.0, ucl, 1.0, 2.0, 3.0]).json()["data"]       # range = ucl - 0 = ucl exactly
    assert d["points"][4]["value"] == ucl and d["points"][4]["signals"] == []


def test_trial_without_frozen_row(monkeypatch):
    d = spread(monkeypatch, SAMPLE_B, rows="none").json()["data"]
    assert d["limits"][0]["is_trial"] is True and d["limits"][0]["limit_id"] is None
    assert all(p["signals"] == [] for p in d["points"]) and d["in_control"] is True


def test_zero_variance_and_edges(monkeypatch):
    d = spread(monkeypatch, [5.0] * 20, rows="none").json()["data"]
    assert d["limits"] == [] and d["points"][0]["cl"] is None             # R_bar = 0: no limits (422 is on freeze)
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_SIZE=1))
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=SPREAD).status_code == 400
    r = spread(monkeypatch, SAMPLE_B, ch=chart_row(CHART_TYPE="XBAR_BETWEEN"))
    assert r.status_code == 400 and "XBAR_R" in r.json()["detail"]
    assert spread(monkeypatch, SAMPLE_B, params={**Q, "panel": "x"}).status_code == 400


def test_main_panel_is_unchanged_and_carries_the_resolution_warning(monkeypatch):
    r = spread(monkeypatch, SAMPLE_B, params=Q)
    d = r.json()["data"]
    assert d["chart_type"] == "XBAR_R" and "points" in d and "panel" not in d
    assert "INADEQUATE_RESOLUTION" in d["warnings"]
