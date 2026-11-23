import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_variables import validate_zone_config, zone_chart, zone_chart_arl
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}


def run(zs, **kw):
    return zone_chart(zs, 0.0, 1.0, **kw)


def test_the_row_example():
    r = run([0.5, 1.4, 1.8, 2.4])
    assert [p.weight for p in r] == [1, 2, 2, 4]
    assert [p.score for p in r] == [1, 3, 5, 9]
    assert [p.signal for p in r] == [False, False, False, True]
    assert [p.zone for p in r] == ["C", "B", "B", "A"] and {p.side for p in r} == {"above"}


def test_side_change_restarts_the_score():
    r = run([0.5, 1.4, -0.2, 2.4])
    assert [p.score for p in r] == [1, 3, 1, 4] and not any(p.signal for p in r)
    assert [p.side for p in r] == ["above", "above", "below", "above"]


def test_boundaries_belong_to_the_outer_zone():
    r = run([1.0, 2.0, 3.0, 0.0, -1.0, -2.0, -3.0])
    assert [p.zone for p in r] == ["B", "A", "OUT", "C", "B", "A", "OUT"]
    assert [p.weight for p in r] == [2, 4, 8, 1, 2, 4, 8]


def test_reset_after_a_signal_and_point_on_cl():
    r = run([3.5, 0.5, 0.5, 2.5, 2.5])                                   # 8 signals at once; then 1, 2 (same side), 6, 10 -> signal
    assert [p.score for p in r] == [8, 1, 2, 6, 10] and [p.signal for p in r] == [True, False, False, False, True]
    r = run([0.0])
    assert r[0].side == "above" and r[0].weight == 1 and r[0].score == 1                  # first point on CL: 'above', zone C
    r = run([-0.5, 0.0, 1.5])
    assert [p.side for p in r] == ["below", "below", "above"]                              # CL keeps the previous side
    assert [p.score for p in r] == [1, 2, 2]                                              # the third point restarts at its own weight


def test_custom_weights_and_threshold():
    r = run([0.5, 0.5, 0.5], weights=(3, 4, 5, 6), threshold=9)
    assert [p.score for p in r] == [3, 6, 9] and r[2].signal
    with pytest.raises(ValueError):
        validate_zone_config([1, 2, 4], 8)
    with pytest.raises(ValueError):
        validate_zone_config([1, 2, 0, 8], 8)
    with pytest.raises(ValueError):
        validate_zone_config([1, 2, 4, 8], 0)


def test_sigma_zero():
    with pytest.raises(ZeroVariance):
        zone_chart([1.0], 0.0, 0.0)


def test_arl_markov_chain_matches_simulation_and_a_closed_form():
    assert zone_chart_arl((1, 1, 1, 1), 3) == pytest.approx(7.0)                          # 3 in a row on one side: 2^3 - 1
    exact = zone_chart_arl()
    rng = np.random.default_rng(1)
    lengths = []
    for _ in range(500):
        r = zone_chart(rng.normal(size=1500), 0.0, 1.0)
        lengths.append(next(i for i, p in enumerate(r) if p.signal) + 1)
    assert abs(np.mean(lengths) - exact) < 4 * np.std(lengths) / np.sqrt(len(lengths))


# ---- routes ----

def chart(**kw):
    return chart_row(**{"CHART_TYPE": "ZONE", **kw})


def series(monkeypatch, values, sigma=2.0, rules=None, rows=True, params=None):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=sigma)
    row.update(UCL=10 + 3 * sigma, LCL=10 - 3 * sigma, N_POINTS=10, SIGMA_METHOD="mr")
    fake = FakeRepo(monkeypatch, values=values, chart=chart(), limits=[row] if rows else [])
    if rules is not None:
        fake.rules = rules
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=params or Q)


def test_series_scores_and_config(monkeypatch):
    # cl 10, sigma 2: 11 (z .5), 12.8 (1.4), 13.6 (1.8), 14.8 (2.4)
    r = series(monkeypatch, [11.0, 12.8, 13.6, 14.8])
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert [x["weight"] for x in p] == [1, 2, 2, 4] and [x["score"] for x in p] == [1, 3, 5, 9]
    assert [x["signal"] for x in p] == [False, False, False, True] and [x["zone"] for x in p] == ["C", "B", "B", "A"]
    assert p[0]["id"] == p[0]["point_id"] == "1000" and {x["side"] for x in p} == {"above"}
    assert_close(p[3]["z"], 2.4, 1e-9)
    s = p[3]["signals"]
    assert [(x["rule_code"], x["side"], x["pattern_point_ids"]) for x in s] == [("ZONE_SCORE", "high", ["1000", "1001", "1002", "1003"])]
    assert d["config"]["weights"] == [1, 2, 4, 8] and d["config"]["threshold"] == 8
    assert_close(d["config"]["arl_in_control"], zone_chart_arl(), 1e-9)
    assert (d["limits"][0]["cl"], d["limits"][0]["sigma"]) == (10.0, 2.0)


def test_per_chart_params_from_the_zone_score_rule_row(monkeypatch):
    rules = [["ZONE_SCORE", True, json.dumps({"weights": [1, 1, 1, 1], "threshold": 3})]]
    d = series(monkeypatch, [11.0, 11.0, 11.0, 11.0], rules=rules).json()["data"]
    assert d["config"]["weights"] == [1, 1, 1, 1] and d["config"]["threshold"] == 3
    assert [x["score"] for x in d["points"]] == [1, 2, 3, 1] and [x["signal"] for x in d["points"]] == [False, False, True, False]
    assert_close(d["config"]["arl_in_control"], 7.0, 1e-9)
    bad = [["ZONE_SCORE", True, json.dumps({"weights": [1, 2], "threshold": 3})]]
    assert series(monkeypatch, [11.0], rules=bad).status_code == 400


def test_no_params_or_other_rule_rows_use_the_defaults(monkeypatch):
    d = series(monkeypatch, [11.0], rules=[["BEYOND", True, None]]).json()["data"]
    assert d["config"]["weights"] == [1, 2, 4, 8]


def test_points_before_the_first_frozen_row_have_no_zone(monkeypatch):
    row = frozen_row("2026-01-01 00:02", None, 1, cl=10.0, sigma=2.0)
    FakeRepo(monkeypatch, values=[11.0, 11.0, 11.0, 11.0], chart=chart(), limits=[row])
    with TestClient(app) as c:
        p = c.get("/api/v1/charts/10/series", params=Q).json()["data"]["points"]
    assert p[0]["zone"] is None and p[1]["zone"] is None and [x["score"] for x in p[2:]] == [1, 2]


def test_trial_without_frozen_row_has_no_signal_entries(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_A), rows=False).json()["data"]
    assert d["limits"][0]["is_trial"] is True and all(x["signals"] == [] for x in d["points"])
    assert all(x["zone"] is not None for x in d["points"])


def test_sigma_zero_is_422(monkeypatch):
    r = series(monkeypatch, [11.0, 12.0], sigma=0.0)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_freeze_is_the_i_mr_freeze_and_signals_route(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart())
    with TestClient(app) as c:
        d = c.post("/api/v1/charts/10/limits/freeze", headers=H).json()["data"]
    assert d["sigma_method"] == "mr"
    assert_close(d["sigma"], 2.2648)
    row = frozen_row("2026-01-01 00:00", None, 1, cl=10.0, sigma=2.0)
    row.update(UCL=16.0, LCL=4.0, N_POINTS=10, SIGMA_METHOD="mr")
    FakeRepo(monkeypatch, values=[11.0, 12.8, 13.6, 14.8], chart=chart(), limits=[row])
    with TestClient(app) as c:
        sg = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    assert [(int(s["point_id"]), s["rule_code"], s["side"]) for s in sg] == [(1003, "ZONE_SCORE", "high")]
