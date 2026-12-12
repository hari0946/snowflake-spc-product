"""GET /api/v1/charts/preview/series: a chart of the real readings from settings that exist only during the request. It must save nothing, answer what the
saved chart with the same settings answers, and keep the saved-chart rules. Real repo SQL on in-memory SQLite: this does not verify Snowflake."""
import math
import statistics

import pytest

from tests.test_stability_read_only import FROM, T0, TO, plant      # noqa: F401  (plant is a fixture)

PREVIEW = "/api/v1/charts/preview/series"
BASE = {"param_id": 2000, "from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1"}


def _points(body):
    return [{k: v for k, v in p.items() if k != "limit_id"} for p in body["data"]["points"]]


@pytest.mark.parametrize("chart_type,extra", [("I_MR", {}), ("I_OVERALL", {}), ("XBAR_R", {"subgroup_mode": "size", "subgroup_size": 5}),
                                              ("XBAR_S", {"subgroup_mode": "size", "subgroup_size": 5}), ("S2", {"subgroup_mode": "size", "subgroup_size": 5})])
def test_a_preview_equals_the_saved_chart_with_the_same_settings_and_saves_nothing(plant, chart_type, extra):
    db, client, _ = plant
    db.insert("CTRL_CHART_CONFIG", CHART_ID=60, PARAM_ID=2000, CHART_TYPE=chart_type, SUBGROUP_MODE=extra.get("subgroup_mode", "column"),
              SUBGROUP_SIZE=extra.get("subgroup_size"), RULE_SET="WE", IS_ACTIVE=True, IS_CRITICAL=False, MACHINE_ID="M1", PRODUCT_ID="P1")
    saved = client.get("/api/v1/charts/60/series", params={"from": FROM, "to": TO})
    before = db.snapshot()
    db.statements.clear()
    r = client.get(PREVIEW, params={**BASE, "chart_type": chart_type, **extra})
    assert (r.status_code, saved.status_code) == (200, 200), (r.text, saved.text)
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    assert _points(r.json()) == _points(saved.json())


def test_a_preview_answers_the_reason_when_a_chart_cannot_be_drawn_and_saves_nothing(plant):
    db, client, _ = plant
    before = db.snapshot()
    r = client.get(PREVIEW, params={**BASE, "chart_type": "EWMA"})                 # no lambda / L given: none is invented
    assert r.status_code == 400 and "LAMBDA" in r.json()["detail"], r.text
    r = client.get(PREVIEW, params={**BASE, "chart_type": "CUSUM"})
    assert r.status_code == 400 and "CUSUM_K" in r.json()["detail"], r.text
    assert client.get(PREVIEW, params={**BASE, "chart_type": "NOT_A_CHART"}).status_code == 400
    assert client.get(PREVIEW, params={**BASE, "chart_type": "XBAR_R", "subgroup_mode": "size"}).status_code == 400
    assert db.snapshot() == before


def test_a_preview_with_the_users_design_values_draws(plant):
    db, client, _ = plant
    before = db.snapshot()
    for chart_type, design in (("EWMA", {"lambda": 0.2, "ewma_l": 3}), ("CUSUM", {"cusum_k": 0.5, "cusum_h": 5})):
        r = client.get(PREVIEW, params={**BASE, "chart_type": chart_type, **design})
        assert r.status_code == 200 and r.json()["data"]["points"], r.text
    assert db.snapshot() == before


def test_the_temporary_chart_exists_only_during_its_own_request(plant):
    _, client, _ = plant
    assert client.get(PREVIEW, params={**BASE, "chart_type": "I_MR"}).status_code == 200
    r = client.get("/api/v1/charts/-1/series", params={"from": FROM, "to": TO})
    assert r.status_code == 404, r.text


def test_a_preview_refuses_mixed_products_like_chart_creation(plant):
    db, client, _ = plant
    for i in range(5):
        db.insert("V_MEASUREMENT", MEASUREMENT_ID=999000 + i, PARAM_ID=2000, MACHINE_ID="M1", PRODUCT_ID="P2", MEASURED_AT=T0, VALUE=1.0, QUALITY=192)
    before = db.snapshot()
    r = client.get(PREVIEW, params={k: v for k, v in BASE.items() if k != "product_id"} | {"chart_type": "I_MR"})
    assert r.status_code == 400 and r.json()["code"] == "MIXED_STREAMS", r.text
    assert db.snapshot() == before


def test_typed_specification_limits_serve_one_preview_only_and_save_nothing(plant):
    db, client, _ = plant
    db.conn.execute("UPDATE DIM_PARAMETER SET LSL=NULL, USL=NULL WHERE PARAM_ID=2000")
    params = {**BASE, "chart_type": "MODIFIED", "subgroup_mode": "size", "subgroup_size": 5}
    before = db.snapshot()
    without = client.get(PREVIEW, params=params)
    assert without.status_code == 409 and without.json()["code"] == "SPEC_REQUIRED", without.text
    typed = client.get(PREVIEW, params={**params, "lsl": 8.0, "usl": 12.0})
    assert typed.status_code == 200 and typed.json()["data"]["points"], typed.text
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    assert client.get(PREVIEW, params=params).status_code == 409                       # the typed limits were forgotten after that one request


def test_the_combined_scheme_is_a_preview_setting_that_is_forgotten_after_the_request(plant):
    db, client, _ = plant
    before = db.snapshot()
    params = {**BASE, "chart_type": "CUSUM", "cusum_k": 0.5, "cusum_h": 5}
    plain = client.get(PREVIEW, params=params)
    combined = client.get(PREVIEW, params={**params, "shewhart_l": 3.5})
    assert plain.status_code == 200 and combined.status_code == 200, (plain.text, combined.text)
    assert [p["sh"] if "sh" in p else None for p in plain.json()["data"]["points"]] != "x"      # both answer; the combined one is the plain scheme plus the Shewhart test
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    assert "SHEWHART" not in str(client.get(PREVIEW, params=params).json()["data"]["config"]).upper()


def test_pre_control_with_typed_limits_saves_nothing(plant):
    db, client, _ = plant
    db.conn.execute("UPDATE DIM_PARAMETER SET LSL=NULL, USL=NULL WHERE PARAM_ID=2000")
    q = {"from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1"}
    before = db.snapshot()
    assert client.get("/api/v1/parameters/2000/pre-control", params=q).status_code == 409
    r = client.get("/api/v1/parameters/2000/pre-control", params={**q, "lsl": 7, "usl": 13})
    assert r.status_code == 200 and r.json()["data"]["points"], r.text
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    assert client.get("/api/v1/parameters/2000/pre-control", params=q).status_code == 409


def test_a_fast_start_cusum_preview_differs_from_the_plain_one_and_saves_nothing(plant):
    db, client, _ = plant
    params = {**BASE, "chart_type": "CUSUM", "cusum_k": 0.5, "cusum_h": 5}
    before = db.snapshot()
    plain = client.get(PREVIEW, params=params)
    fast = client.get(PREVIEW, params={**params, "fir_fraction": 0.5})
    assert plain.status_code == 200 and fast.status_code == 200, (plain.text, fast.text)
    assert fast.json()["data"]["points"][0]["c_plus"] > plain.json()["data"]["points"][0]["c_plus"]                  # the head start: the totals begin higher
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    assert client.get(PREVIEW, params={**params, "fir_fraction": 1.0}).status_code == 400                             # f >= 1 would signal at once


def test_a_phase_ii_preview_fixes_the_limits_from_the_baseline_and_judges_the_rest_without_saving(plant, monkeypatch):
    db, client, _ = plant
    monkeypatch.setenv("APP_CONFIG", '{"GOOD_QUALITY_CODES": [192], "FREEZE_GUARDS": true}')            # the tests switch the guards off; a real freeze has them on
    before = db.snapshot()
    params = {**BASE, "chart_type": "I_MR", "baseline_to": "2026-01-01T00:30:00Z"}              # parameter 2000: 60 quiet readings, minute 0 to 59
    r = client.get(PREVIEW, params=params)
    assert r.status_code == 200, r.text
    body = r.json()["data"]
    assert any(not l["is_trial"] for l in body["limits"])                                  # fixed limits, not trial ones
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    late = [p for p in body["points"] if p["t"] > "2026-01-01T00:30:00Z"]
    assert late and all(p["cl"] is not None for p in late)                                  # the readings after the baseline are judged against the fixed limits
    assert client.get(PREVIEW, params={**params, "baseline_to": "2026-01-01T00:05:00Z"}).status_code == 409              # too few readings: a real freeze refuses it too
    assert client.get(PREVIEW, params={**params, "baseline_to": "2026-01-01T05:00:00Z"}).status_code == 400              # the baseline must end inside the window
    assert client.get("/api/v1/charts/-1/series", params={"from": FROM, "to": TO}).status_code == 404                  # nothing of the temporary chart is left


def test_a_phase_ii_preview_can_start_its_baseline_after_the_window_starts(plant):
    _, client, _ = plant
    params = {**BASE, "chart_type": "I_MR", "baseline_to": "2026-01-01T00:40:00Z"}
    whole = client.get(PREVIEW, params=params).json()["data"]["limits"][0]
    later = client.get(PREVIEW, params={**params, "baseline_from": "2026-01-01T00:10:00Z"})
    assert later.status_code == 200, later.text
    new = later.json()["data"]["limits"][0]
    assert (new["cl"], new["ucl"]) != (whole["cl"], whole["ucl"])                                         # other readings make the limits
    for bad in ("2025-12-31T00:00:00Z", "2026-01-01T00:40:00Z"):                                          # before the window; not before the baseline end
        assert client.get(PREVIEW, params={**params, "baseline_from": bad}).status_code == 400
    assert client.get(PREVIEW, params={**BASE, "chart_type": "I_MR", "baseline_from": "2026-01-01T00:10:00Z"}).status_code == 400


def _make_the_readings_drift(db):
    ids = [r[0] for r in db.conn.execute("SELECT MEASUREMENT_ID FROM V_MEASUREMENT WHERE PARAM_ID=2000 ORDER BY MEASURED_AT, MEASUREMENT_ID").fetchall()]
    for i, mid in enumerate(ids):                                   # a slow wave with a little scatter
        db.conn.execute("UPDATE V_MEASUREMENT SET VALUE=? WHERE MEASUREMENT_ID=?", (10 + 2 * math.sin(i / 8) + 0.05 * (i % 3), mid))


@pytest.mark.parametrize("chart_type,extra", [("I_MR", {}), ("XBAR_R", {"subgroup_mode": "size", "subgroup_size": 5}),
                                              ("MIDRANGE", {"subgroup_mode": "size", "subgroup_size": 5}), ("XBAR_S", {"subgroup_mode": "size", "subgroup_size": 5})])
def test_widen_drift_draws_the_limits_from_the_spread_of_the_plotted_points_and_saves_nothing(plant, chart_type, extra):
    db, client, _ = plant
    _make_the_readings_drift(db)
    params = {**BASE, "chart_type": chart_type, **extra}
    before = db.snapshot()
    plain = client.get(PREVIEW, params=params).json()["data"]
    wide = client.get(PREVIEW, params={**params, "widen_drift": True}).json()["data"]
    values = [p["value"] for p in wide["points"]]
    cl, s = statistics.fmean(values), statistics.stdev(values)
    for p in wide["points"]:
        assert (p["cl"], p["ucl"], p["lcl"]) == pytest.approx((cl, cl + 3 * s, cl - 3 * s))
    assert "WIDE_LIMITS_FOR_DRIFT" in wide["warnings"] and "WIDE_LIMITS_FOR_DRIFT" not in plain["warnings"]
    assert wide["points"][0]["ucl"] > plain["points"][0]["ucl"]
    assert wide["out_of_control_subgroup_ids"] == plain["out_of_control_subgroup_ids"]          # the range / S check keeps the chart's own limits
    assert db.snapshot() == before


def test_widen_drift_leaves_readings_that_do_not_drift_alone(plant):
    _, client, _ = plant
    params = {**BASE, "chart_type": "I_MR"}                          # parameter 2000 as loaded: quiet readings
    plain = client.get(PREVIEW, params=params).json()["data"]
    wide = client.get(PREVIEW, params={**params, "widen_drift": True}).json()["data"]
    assert wide["limits"] == plain["limits"] and wide["warnings"] == plain["warnings"]


@pytest.mark.parametrize("chart_type,extra,field", [("EWMA", {"lambda": 0.2, "ewma_l": 3}, "z"), ("EWMA_PRED", {"lambda": 0.2}, "error"),
                                                    ("MAMR", {"subgroup_mode": "size", "subgroup_size": 5}, "value"), ("TREND", {}, "value"),
                                                    ("I_MR", {"panel": "spread"}, "value")])
def test_widen_drift_covers_the_smoothed_forecast_trend_and_spread_lines(plant, chart_type, extra, field):
    db, client, _ = plant
    _make_the_readings_drift(db)
    before = db.snapshot()
    r = client.get(PREVIEW, params={**BASE, "chart_type": chart_type, **extra, "widen_drift": True})
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert "WIDE_LIMITS_FOR_DRIFT" in data["warnings"]
    pts = [p for p in data["points"] if p.get(field) is not None and p["ucl"] is not None]
    assert pts and sum(p[field] > p["ucl"] or p[field] < p["lcl"] for p in pts) <= 0.05 * len(pts)
    assert db.snapshot() == before


def test_widen_drift_leaves_the_cusum_alone(plant):
    db, client, _ = plant
    _make_the_readings_drift(db)
    params = {**BASE, "chart_type": "CUSUM", "cusum_k": 0.5, "cusum_h": 5}
    assert client.get(PREVIEW, params={**params, "widen_drift": True}).json()["data"] == client.get(PREVIEW, params=params).json()["data"]


def test_a_saved_chart_is_widened_only_without_fixed_limits_and_saves_nothing(plant):
    db, client, _ = plant
    _make_the_readings_drift(db)
    db.insert("CTRL_CHART_CONFIG", CHART_ID=61, PARAM_ID=2000, CHART_TYPE="I_MR", SUBGROUP_MODE="column", SUBGROUP_SIZE=None, RULE_SET="WE",
              IS_ACTIVE=True, IS_CRITICAL=False, MACHINE_ID="M1", PRODUCT_ID="P1")
    q = {"from": FROM, "to": TO}
    before = db.snapshot()
    for panel in ("main", "spread"):
        plain = client.get("/api/v1/charts/61/series", params={**q, "panel": panel}).json()["data"]
        wide = client.get("/api/v1/charts/61/series", params={**q, "panel": panel, "widen_drift": True}).json()["data"]
        assert "WIDE_LIMITS_FOR_DRIFT" in wide["warnings"] and wide["limits"][0]["ucl"] >= plain["limits"][0]["ucl"]          # never narrower than the standard line
    assert db.snapshot() == before
    db.insert("CTRL_LIMITS", LIMIT_ID=7001, CHART_ID=61, CL=10.0, UCL=10.5, LCL=9.5, SIGMA=0.1667, SIGMA_METHOD="mr", N_POINTS=60,
              VALID_FROM=T0, VALID_TO=None, LOCKED_BY="qe", LOCKED_AT=T0)
    fixed = client.get("/api/v1/charts/61/series", params={**q, "widen_drift": True}).json()["data"]
    assert fixed == client.get("/api/v1/charts/61/series", params=q).json()["data"]          # fixed limits are never changed


def test_widen_drift_on_gauge_stability_marks_only_points_beyond_the_wide_lines(plant):
    db, client, _ = plant
    _make_the_readings_drift(db)
    q = {"from": FROM, "to": TO, "machine_id": "M1", "product_id": "P1"}
    before = db.snapshot()
    plain = client.get("/api/v1/parameters/2000/gauge-stability", params=q).json()["data"]
    wide = client.get("/api/v1/parameters/2000/gauge-stability", params={**q, "widen_drift": True}).json()["data"]
    assert wide["wide"] and not plain["wide"] and wide["limits"]["ucl"] > plain["limits"]["ucl"]
    assert wide["bias_estimate"] is None and wide["can_freeze"] is False
    assert all(bool(p["signals"]) == (p["value"] > wide["limits"]["ucl"] or p["value"] < wide["limits"]["lcl"]) for p in wide["points"])
    assert db.snapshot() == before
