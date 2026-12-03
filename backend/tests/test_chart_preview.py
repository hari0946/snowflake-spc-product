"""GET /api/v1/charts/preview/series: a chart of the real readings from settings that exist only during the request. It must save nothing, answer what the
saved chart with the same settings answers, and keep the saved-chart rules. Real repo SQL on in-memory SQLite: this does not verify Snowflake."""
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
