"""GET /api/v1/charts (the chart list of the Charts page) and the chart drawing route it leads to: both must save nothing. Real repo SQL on in-memory
SQLite (frozen limits, stored signals with acknowledgements and notes): this does not verify Snowflake."""
import pytest

from app.services.chart_list import source_of
from tests.test_stability_read_only import CHARTS, FROM, TO, T0, plant      # noqa: F401  (plant is a fixture)


def test_lists_each_chart_with_its_parameter_limits_and_time_range_and_saves_nothing(plant):
    db, client, _ = plant
    db.insert("CTRL_CHART_CONFIG", CHART_ID=40, PARAM_ID=2000, CHART_TYPE="I_MR", SUBGROUP_MODE="column", RULE_SET="WE", IS_ACTIVE=True, IS_CRITICAL=False, MACHINE_ID="M1", PRODUCT_ID="P1")
    db.insert("CTRL_LIMITS", LIMIT_ID=40, CHART_ID=40, CL=1.0, UCL=2.0, LCL=0.0, SIGMA=0.3, SIGMA_METHOD="mr", N_POINTS=25, VALID_FROM=T0)          # a trial row: not frozen
    before = db.snapshot()
    db.statements.clear()
    r = client.get("/api/v1/charts")
    assert r.status_code == 200, r.text
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
    items = {x["chart_id"]: x for x in r.json()["data"]}
    assert set(items) == {*CHARTS, 40}
    one = items[1]
    assert (one["param_id"], one["tag"], one["machine_id"], one["chart_type"], one["source"], one["has_frozen_limits"]) == (1001, "T1001", "M1", "I_MR", "measurements", True)
    assert one["first_at"].startswith("2026-01-01T00:00:00") and one["last_at"].startswith("2026-01-01T02:29:00") and one["n_rows"] == 150
    assert (items[40]["has_frozen_limits"], items[40]["chart_product_id"], items[40]["n_rows"]) == (False, "P1", 60)


def test_a_chart_without_rows_of_its_source_has_no_time_range(plant):
    db, client, _ = plant
    db.insert("CTRL_CHART_CONFIG", CHART_ID=41, PARAM_ID=1001, CHART_TYPE="P_CHART", SUBGROUP_MODE="column", RULE_SET="WE", IS_ACTIVE=True)
    db.insert("CTRL_CHART_CONFIG", CHART_ID=42, PARAM_ID=1001, CHART_TYPE="SOMETHING_NEW", SUBGROUP_MODE="column", RULE_SET="WE", IS_ACTIVE=True)
    items = {x["chart_id"]: x for x in client.get("/api/v1/charts").json()["data"]}
    assert (items[41]["source"], items[41]["first_at"], items[41]["n_rows"]) == ("inspections", None, 0)
    assert (items[42]["source"], items[42]["first_at"], items[42]["n_rows"]) == (None, None, 0)


def test_where_each_kind_of_chart_is_drawn_from():
    assert [source_of(c) for c in ("I_MR", "XBAR_R", "CUSUM", "EWMA", "P_CHART", "U_CHART", "LANEY_P", "D_CHART", "G_CHART", "T_CHART", "CCC_CHART")] == \
        ["measurements"] * 4 + ["inspections"] * 4 + ["events"] * 3


@pytest.mark.parametrize("chart_id", sorted(CHARTS))
@pytest.mark.parametrize("extra", [{}, {"panel": "spread"}])
def test_drawing_a_chart_saves_nothing(plant, chart_id, extra):
    db, client, _ = plant
    before = db.snapshot()
    db.statements.clear()
    r = client.get(f"/api/v1/charts/{chart_id}/series", params={"from": FROM, "to": TO, **extra})
    assert r.status_code < 500, r.text
    assert db.snapshot() == before and all(s.upper().startswith("SELECT ") for s in db.statements)
