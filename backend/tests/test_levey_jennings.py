import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InsufficientData, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc import rules
from app.spc.charts_variables import levey_jennings_chart as lj
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}


def test_lines_of_sample_a():
    r = lj(SAMPLE_A)
    assert_close(r.mean, 13.5) and r.n == 10
    assert_close(r.s, 1.5811)
    L = r.lines
    assert_close(L["minus1"], 11.9189)
    assert_close(L["plus1"], 15.0811)
    assert_close(L["minus2"], 10.3377)
    assert_close(L["plus2"], 16.6623)
    assert_close(L["minus3"], 8.7566)
    assert_close(L["plus3"], 18.2434)
    assert r.provisional is True                                  # fewer than 20 baseline results
    assert lj(list(SAMPLE_A) * 2).provisional is False


def test_edges():
    with pytest.raises(ZeroVariance):
        lj([5.0] * 20)
    with pytest.raises(InsufficientData):
        lj([5.0])


def evaluate(values, comparison="strict"):
    plan = [{"rule_code": "1_3s", "enabled": True, "params": None}, {"rule_code": "1_2s_warning", "enabled": True, "params": None}]
    return rules.evaluate(values, 13.5, 1.5811388300841898, rules.CUSTOM, 13.5 + 3 * 1.5811388300841898,
                          13.5 - 3 * 1.5811388300841898, custom_rules=plan, limit_comparison=comparison)


def test_rules_boundary_16_67_is_warning_only_and_18_25_rejects():
    s = evaluate([16.67])
    assert [(x["rule_code"], x["side"], x["severity"]) for x in s] == [("1_2s_warning", "UPPER", "medium")]
    s = evaluate([18.25])
    assert [(x["rule_code"], x["side"], x["severity"]) for x in s] == [("1_3s", "UPPER", "high")]           # a reject, not also a warning
    assert evaluate([16.66, 11.0, 10.4]) == []
    assert [x["rule_code"] for x in evaluate([8.0])] == ["1_3s"]
    assert [(x["rule_code"], x["side"]) for x in evaluate([10.3])] == [("1_2s_warning", "LOWER")]


def test_exactly_on_the_lines():
    plan = [{"rule_code": "1_3s", "enabled": True, "params": None}, {"rule_code": "1_2s_warning", "enabled": True, "params": None}]
    kw = dict(rule_set=rules.CUSTOM, ucl=3.0, lcl=-3.0, custom_rules=plan)
    assert rules.evaluate([2.0, -2.0], 0.0, 1.0, **kw) == []                                    # strict: on the 2s line is not beyond it
    s = rules.evaluate([3.0, -3.0], 0.0, 1.0, **kw)                                              # on the 3s line: beyond 2s, not beyond 3s
    assert [x["rule_code"] for x in s] == ["1_2s_warning", "1_2s_warning"]
    inc = rules.evaluate([2.0, 3.0], 0.0, 1.0, limit_comparison="inclusive", **kw)
    assert [x["rule_code"] for x in inc] == ["1_2s_warning", "1_3s"]


# ---- routes ----

def chart(**kw):
    return chart_row(**{"CHART_TYPE": "LEVEY_JENNINGS", **kw})


def freeze(monkeypatch, values):
    FakeRepo(monkeypatch, values=values, chart=chart())
    with TestClient(app) as c:
        return c.post("/api/v1/charts/10/limits/freeze", headers=H)


def series(monkeypatch, values, rows=True, lots=None):
    r = lj(SAMPLE_A)
    row = frozen_row("2026-01-01 00:10", None, 7, cl=r.mean, sigma=r.s)
    row.update(UCL=r.lines["plus3"], LCL=r.lines["minus3"], N_POINTS=10, SIGMA_METHOD="overall")
    FakeRepo(monkeypatch, values=values, chart=chart(), limits=(lots or [row]) if rows else [])
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_freeze_stores_mean_and_overall_s(monkeypatch):
    r = freeze(monkeypatch, SAMPLE_A)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    assert_close(d["cl"], 13.5)
    assert_close(d["sigma"], 1.5811)
    assert_close(d["ucl"], 18.2434)
    assert_close(d["lcl"], 8.7566)
    assert (d["sigma_method"], d["n_points"]) == ("overall", 10)
    assert freeze(monkeypatch, [5.0] * 20).status_code == 422
    assert freeze(monkeypatch, [5.0]).status_code == 422


def test_series_lines_lot_and_decisions(monkeypatch):
    r = series(monkeypatch, list(SAMPLE_A) + [16.67, 18.25])
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    L = d["lines"]
    assert_close(L["mean"], 13.5)
    assert_close(L["s"], 1.5811)
    assert_close(L["plus2"], 16.6623)
    assert_close(L["minus3"], 8.7566)
    assert d["lot"]["control_lot_id"] == "7" and d["lot"]["valid_from"].startswith("2026-01-01T00:10")
    assert d["provisional"] is True
    p = d["points"]
    assert p[10]["signals"][0]["rule_code"] == "1_2s_warning" and p[10]["signals"][0]["decision"] == "warning" and len(p[10]["signals"]) == 1
    assert p[11]["signals"][0]["rule_code"] == "1_3s" and p[11]["signals"][0]["decision"] == "reject" and len(p[11]["signals"]) == 1
    assert_close(p[11]["z"], (18.25 - 13.5) / 1.5811, 1e-3)
    assert p[0]["run_id"] is None and p[0]["level"] is None and p[0]["measurement_id"] == "1000"


def test_no_frozen_lot_gives_provisional_lines_and_no_signals(monkeypatch):
    d = series(monkeypatch, list(SAMPLE_A) + [30.0], rows=False).json()["data"]
    assert d["provisional"] is True and d["lot"]["control_lot_id"] is None
    assert all(x["signals"] == [] for x in d["points"])


def test_a_lot_change_is_a_new_period_and_nothing_carries_across(monkeypatch):
    # two lots; the second has other lines. 12.2 is beyond +2s of lot 2 (mean 10, s 1) but inside lot 1.
    lot1 = frozen_row("2026-01-01 00:00", "2026-01-01 00:05", 1, cl=13.5, sigma=1.5811388300841898)
    lot2 = frozen_row("2026-01-01 00:05", None, 2, cl=10.0, sigma=1.0)
    for row, ucl in ((lot1, 18.2434), (lot2, 13.0)):
        row.update(UCL=ucl, LCL=0.0, N_POINTS=25, SIGMA_METHOD="overall")
    d = series(monkeypatch, [13.5, 13.5, 13.5, 13.5, 13.5, 12.2, 10.0, 6.9], lots=[lot1, lot2]).json()["data"]
    p = d["points"]
    assert [x["limit_id"] for x in p] == [1] * 5 + [2] * 3
    assert p[4]["signals"] == []
    assert [s["rule_code"] for s in p[5]["signals"]] == ["1_2s_warning"]                       # lot 2: 12.2 is 2.2s above 10
    assert [s["rule_code"] for s in p[7]["signals"]] == ["1_3s"] and p[6]["signals"] == []                  # 6.9 is 3.1s below 10
    assert d["lot"]["control_lot_id"] == "2" and d["provisional"] is False                      # 25 baseline results: not provisional


def test_levels_are_one_per_chart(monkeypatch):
    fake = FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart(), limits=[])
    orig = fake._fetch_measurements

    async def levels(*a, **k):
        res = await orig(*a, **k)
        df = res.frame.copy()
        df["PRODUCT_ID"] = ["L1"] * 5 + ["L2"] * 5
        return type(res)(df, res.query_id)

    monkeypatch.setattr("app.db.repo.fetch_measurements", levels)
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 400 and r.json()["code"] == "MIXED_STREAMS"


def test_signals_route_stores_rejects_and_warnings(monkeypatch):
    r = lj(SAMPLE_A)
    row = frozen_row("2026-01-01 00:10", None, 7, cl=r.mean, sigma=r.s)
    row.update(UCL=r.lines["plus3"], LCL=r.lines["minus3"], N_POINTS=25, SIGMA_METHOD="overall")
    FakeRepo(monkeypatch, values=list(SAMPLE_A) + [16.67, 18.25], chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    assert [(int(s["point_id"]), s["rule_code"], s["severity"]) for s in d] == [(1010, "1_2s_warning", "medium"), (1011, "1_3s", "high")]
