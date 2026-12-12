import numpy as np
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.errors import InvalidInput
from app.main import app
from app.models import rules as M
from app.spc import rules as R
from tests.fakes import FakeRepo, chart_row


def run(code, values, cl=0.0, sigma=1.0, params=None, ucl=None, lcl=None, chart_type=None, comparison="strict"):
    """Indices (and sides) at which the rule signals."""
    out = R.evaluate(values, cl, sigma, R.CUSTOM, ucl, lcl, chart_type=chart_type, custom_rules=[{"rule_code": code, "enabled": True, "params": params}],
                     limit_comparison=comparison)
    return [(s["point_index"], s["side"]) for s in out]


def test_110_rule_1():
    assert run("R1_BEYOND_3S", [3.13]) == [(0, "UPPER")]
    assert run("R1_BEYOND_3S", [3.0]) == [] and run("R1_BEYOND_3S", [-3.01]) == [(0, "LOWER")]
    assert run("R1_BEYOND_3S", [3.0], comparison="inclusive") == [(0, "UPPER")]
    # clamped LCL: an R chart with n = 5 cannot go below 0, so a range of 0 never signals (the LCL is the floor itself)
    assert run("R1_BEYOND_3S", [0.0], cl=2.326, sigma=0.8, ucl=[4.9], lcl=[0.0]) == []


def test_111_rule_2():
    assert run("R2_2OF3_2S", [2.3, 0.4, 2.6]) == [(2, "UPPER")]
    assert run("R2_2OF3_2S", [2.3, 0.4, -2.6]) == []
    assert run("R2_2OF3_2S", [2.3, 2.6, 0.4]) == [(1, "UPPER")]
    assert run("R2_2OF3_2S", [2.0, 2.0, 2.0]) == []
    assert run("R2_2OF3_2S", [-2.5, 0.0, -2.2]) == [(2, "LOWER")]
    assert run("R2_2OF3_2S", [2.5, 2.5]) == [(1, "UPPER")]                      # a start window holds the points so far (eval NEL-20, replaces guardrail 176.2)
    assert run("R2_2OF3_2S", [2.5, 2.5, 0.0]) == [(1, "UPPER")]


def test_112_rule_3():
    assert run("R3_4OF5_1S", [1.2, 1.5, 0.3, 1.1, 1.8]) == [(4, "UPPER")]
    assert run("R3_4OF5_1S", [1.2, 1.5, 0.3, 1.1, -1.8]) == []
    assert run("R3_4OF5_1S", [0.2, -1.2, -1.5, -1.1, -1.8]) == [(4, "LOWER")]
    assert run("R3_4OF5_1S", [1.0, 1.0, 1.0, 1.0, 1.0]) == []


def test_113_to_115_runs():
    assert run("R4_RUN_8", [14, 15, 14, 16, 15, 14, 17, 14], cl=13.5) == [(7, "UPPER")]
    assert run("R4_RUN_8", [14, 15, 14, 16, 15, 14, 17, 13], cl=13.5) == []
    assert run("R4_RUN_8", [14, 15, 14, 16, 15, 14, 17, 13.5, 14], cl=13.5) == []
    assert run("R4_RUN_8", [14] * 9, cl=13.5) == [(7, "UPPER"), (8, "UPPER")]
    assert run("R5_RUN_9", [13, 12, 13, 11, 12, 13, 12, 13, 12], cl=13.5) == [(8, "LOWER")]
    assert run("R5_RUN_9", [13, 12, 13, 11, 12, 13, 12, 13], cl=13.5) == []
    assert run("R5_RUN_9", [13, 12, 13, 11, 12, 13, 12, 13, 14], cl=13.5) == []
    assert run("AIAG_RUN_7", [14, 15, 14, 16, 15, 14, 17], cl=13.5) == [(6, "UPPER")]
    assert run("AIAG_RUN_7", [14, 15, 14, 16, 15, 14], cl=13.5) == []
    assert run("AIAG_RUN_7", [14, 15, 14, 13.5, 15, 14, 17], cl=13.5) == []


def test_115_116_trends():
    assert run("R6_TREND_6", [12.1, 12.8, 13.4, 14.0, 14.9, 15.6]) == [(5, "UPPER")]
    assert run("R6_TREND_6", [12.1, 12.8, 13.4, 13.4, 14.9, 15.6]) == []
    assert run("R6_TREND_6", [12.1, 12.8, 13.4, 14.0, 14.9]) == []
    assert run("R6_TREND_6", [15.6, 14.9, 14.0, 13.4, 12.8, 12.1]) == [(5, "LOWER")]
    assert run("AIAG_TREND_7", [12.1, 12.6, 13.0, 13.5, 14.2, 14.8, 15.5]) == [(6, "UPPER")]
    assert run("AIAG_TREND_7", [12.1, 12.6, 13.0, 13.5, 14.2, 14.8]) == []
    tie = [12.1, 12.6, 13.0, 13.0, 14.2, 14.8, 15.5]
    assert run("AIAG_TREND_7", tie) == [] and run("AIAG_TREND_7", tie, params={"allow_equal": True}) == [(6, "UPPER")]
    assert run("AIAG_TREND_7", [5.0] * 7, params={"allow_equal": True}) == []
    zig = [1, 2] * 7
    assert run("R7_ALTERNATING_14", zig) == [(13, None)]
    assert run("R7_ALTERNATING_14", zig[:13]) == []
    z2 = list(zig)
    z2[7] = z2[6]
    assert run("R7_ALTERNATING_14", z2) == []


def test_117_118_zones():
    st = [0.2, -0.5, 0.9, -0.3, 0.1, 0.4, -0.8, 0.6, -0.2, 0.3, 0.0, -0.6, 0.7, -0.1, 0.5]
    assert run("R8_STRATIFICATION_15", st) == [(14, None)]
    # CONFLICT resolved for the eval (NEL-29): a point exactly on 1 sigma counts as within; one beyond it still breaks the run
    assert run("R8_STRATIFICATION_15", st[:7] + [1.0] + st[8:]) == [(14, None)]
    assert run("R8_STRATIFICATION_15", st[:7] + [1.01] + st[8:]) == []
    assert run("R8_STRATIFICATION_15", st[:14]) == []
    mix = [1.4, -1.6, 1.2, -1.3, 1.5, -1.1, 1.7, -1.4]
    assert run("R9_MIXTURE_8", mix) == [(7, None)]
    assert run("R9_MIXTURE_8", mix[:5] + [-0.9] + mix[6:]) == []
    one = [1.4, 1.6, 1.2, 1.3, 1.5, 1.1, 1.7, 1.4]
    assert run("R9_MIXTURE_8", one) == [] and run("R9_MIXTURE_8", one, params={"require_both_sides": False}) == [(7, None)]
    assert run("R9_MIXTURE_8", [1.0] + mix[1:]) == []


def test_121_to_125_westgard():
    kw = dict(cl=100.0, sigma=2.0, ucl=106.0, lcl=94.0, chart_type="LEVEY_JENNINGS")
    assert run("WG_1_3S", [107], **kw) == [(0, "UPPER")] and run("WG_1_3S", [106.0], **kw) == [] and run("WG_1_3S", [93.9], **kw) == [(0, "LOWER")]
    assert run("WG_2_2S", [104.5, 104.8], **kw) == [(1, "UPPER")]
    assert run("WG_2_2S", [104.5, 95.0], **kw) == [] and run("WG_2_2S", [104.5, 104.0], **kw) == []
    ac = {"across_runs": True}
    assert run("WG_R_4S", [105, 95], params=ac, **kw) == [(1, None)] and run("WG_R_4S", [95, 105], params=ac, **kw) == [(1, None)]
    assert run("WG_R_4S", [107, 98.4], params=ac, **kw) == [] and run("WG_R_4S", [104, 96], params=ac, **kw) == []
    assert run("WG_R_4S", [105, 100, 95], params=ac, **kw) == []                                       # not adjacent: the across-run form pairs neighbours only
    with pytest.raises(Exception) as bad:                                                               # within one run by default: a run id is required
        run("WG_R_4S", [105, 95], **kw)
    assert bad.value.status_code == 400
    assert run("WG_R_4S", [105, 100, 95], params={"run_ids": [1, 2, 1]}, **kw) == [(2, None)]
    assert run("WG_R_4S", [105, 95, 100], params={"run_ids": [1, 2, 2]}, **kw) == []
    assert run("WG_4_1S", [103, 102.5, 103.4, 102.2], **kw) == [(3, "UPPER")]
    assert run("WG_4_1S", [103, 102.5, 103.4, 102.0], **kw) == [] and run("WG_4_1S", [103, 102.5, 97, 102.2], **kw) == []
    out = R.evaluate([103, 102.5, 103.4, 102.2], 100, 2, R.CUSTOM, chart_type="LEVEY_JENNINGS", custom_rules=[{"rule_code": "WG_4_1S", "params": {"policy": "warning"}}])
    assert out[0]["severity"] == "medium"
    ten = [100.4, 101.2, 100.1, 102.0, 100.9, 100.3, 101.5, 100.2, 100.8, 101.1]
    assert run("WG_10_X", ten, cl=100.0, chart_type="LEVEY_JENNINGS") == [(9, "UPPER")]
    assert run("WG_10_X", ten[:9], cl=100.0, chart_type="LEVEY_JENNINGS") == []
    assert run("WG_10_X", ten[:9] + [100.0], cl=100.0, chart_type="LEVEY_JENNINGS") == []
    with pytest.raises(InvalidInput) as e:
        run("WG_1_3S", [107], cl=100.0, sigma=2.0, chart_type="XBAR_R")
    assert e.value.code == "RULE_NOT_ALLOWED_FOR_CHART_TYPE"


def test_126_runs_about_the_median():
    A = [12, 15, 11, 14, 13, 16, 12, 14, 15, 13]
    r = R.runs_about_the_median_runs_test(A)
    assert r["runs"] == 9 and r["expected_runs"] == 6 and r["z"] == pytest.approx(2.0125, abs=1e-4) and r["p_normal"] == pytest.approx(0.0442, abs=1e-4)
    assert r["p_value"] == pytest.approx(20 / 252, abs=1e-4) and r["direction"] == "too_many" and r["verdict"] is None          # fewer than 20 readings: no verdict
    inc = R.runs_about_the_median_runs_test(list(range(1, 11)))
    assert inc["runs"] == 2 and inc["p_one_sided"] == pytest.approx(2 / 252, abs=1e-4)
    zig = R.runs_about_the_median_runs_test([1, 5] * 12)
    assert zig["verdict"] == "reject" and zig["direction"] == "too_many"
    assert len(run("RUNS_MEDIAN", [1.0, 5.0] * 12, cl=3.0)) == 1 and run("RUNS_MEDIAN", [1.0, 5.0] * 5, cl=3.0) == []
    with pytest.raises(Exception):
        R.runs_about_the_median_runs_test([1, 2, 3])


def test_127_cusum_signal():
    r = R.cusum_signal_cusum_chart([12, 15, 15.9, 16.25, 16.05], 13, 1.5, 0.5, 5.0)
    assert r["K"] == 0.75 and r["H"] == 7.5
    assert r["c_plus"] == pytest.approx([0, 1.25, 3.40, 5.90, 8.20], abs=1e-9) and r["signal"] == [None, None, None, None, "UPPER"]
    assert r["n_plus"][-1] == 4 and r["shift_estimate"][-1] == pytest.approx(13.75 + 8.2 / 4, abs=1e-9)
    exact = R.cusum_signal_cusum_chart([12, 15, 15.9, 16.25, 15.85], 13, 1.5, 0.5, 5.0)
    assert exact["c_plus"][-1] == pytest.approx(8.0) and exact["signal"][-1] == "UPPER"
    assert R.cusum_signal_cusum_chart([20.0], 13, 1.5, 0.5, 5.0)["c_plus"][0] == pytest.approx(6.25)
    eq = R.cusum_signal_cusum_chart([13 + 0.75 + 7.5], 13, 1.5, 0.5, 5.0)
    assert eq["c_plus"][0] == pytest.approx(7.5) and eq["signal"] == [None]
    lo = R.cusum_signal_cusum_chart([4.0], 13, 1.5, 0.5, 5.0)
    assert lo["signal"] == ["LOWER"]
    rs = R.cusum_signal_cusum_chart([15.9] * 4, 13, 1.5, 0.5, 5.0, restarts=[2])
    assert rs["c_plus"][2] == pytest.approx(rs["c_plus"][0])
    with pytest.raises(ValueError):
        R.cusum_signal_cusum_chart([1], 0, 0.0, 0.5, 5)
    sig = R.evaluate([12, 15, 15.9, 16.25, 16.05], 13, 1.5, R.CUSTOM, chart_type="CUSUM", custom_rules=[{"rule_code": "CUSUM_SIGNAL", "params": {"k": 0.5, "h": 5.0}}])
    assert [s["point_index"] for s in sig] == [4]
    with pytest.raises(InvalidInput):
        R.evaluate([1.0], 0, 1, R.CUSTOM, chart_type="XBAR_R", custom_rules=[{"rule_code": "CUSUM_SIGNAL"}])


def test_128_ewma_signal():
    lam, L, mu, sd = 0.2, 3.0, 13.0, 1.5
    half5 = L * sd * np.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** 10))
    assert half5 == pytest.approx(1.4172, abs=1e-4)
    # drive the EWMA to a chosen z_5 by choosing x_5: z5 = lam x5 + (1 - lam) z4 with x1..x4 = mu
    def z5_signal(target):
        z4 = mu
        x5 = (target - (1 - lam) * z4) / lam
        return R.ewma_signal_ewma_chart([mu] * 4 + [x5], mu, sd, lam, L)
    hi = z5_signal(14.6)
    assert hi["z"][4] == pytest.approx(14.6) and hi["signal"][4] == "UPPER" and hi["half_width"][4] == pytest.approx(half5)
    assert z5_signal(mu + half5)["signal"][4] is None and z5_signal(11.5)["signal"][4] == "LOWER"
    rs = R.ewma_signal_ewma_chart([20, 20, 20, 20], mu, sd, lam, L, restarts=[2])
    assert rs["z"][2] == pytest.approx(0.2 * 20 + 0.8 * mu) and rs["half_width"][2] == pytest.approx(rs["half_width"][0])
    for bad in (dict(sigma=0.0), dict(lam=0.0), dict(lam=1.5)):
        with pytest.raises(ValueError):
            R.ewma_signal_ewma_chart([1], mu, bad.get("sigma", sd), bad.get("lam", lam), L)
    out = R.evaluate([mu] * 4 + [(14.6 - 0.8 * mu) / 0.2], mu, sd, R.CUSTOM, chart_type="EWMA", custom_rules=[{"rule_code": "EWMA_SIGNAL", "params": {"lambda": 0.2, "L": 3.0}}])
    assert [s["point_index"] for s in out] == [4]


def test_rule_sets_and_conflicts():
    assert R.RULE_SETS["WE"] == ("beyond_limit", "R2_2OF3_2S", "R3_4OF5_1S", "R4_RUN_8")
    assert "R9_MIXTURE_8" in R.RULE_SETS["NELSON"] and "AIAG_TREND_7" in R.RULE_SETS["AIAG"] and "WG_10_X" in R.RULE_SETS["WESTGARD"]
    for c in R.RULES:
        assert c in R.RULE_NAMES
    for pair in (["R4_RUN_8", "R5_RUN_9"], ["AIAG_RUN_7", "R4_RUN_8"], ["R6_TREND_6", "AIAG_TREND_7"]):
        with pytest.raises(InvalidInput) as e:
            R.evaluate([0.0], 0, 1, R.CUSTOM, custom_rules=[{"rule_code": c} for c in pair])
        assert e.value.code == "RULE_CONFLICT" and e.value.status_code == 409
    with pytest.raises(InvalidInput) as e:
        R.evaluate([0.0] * 9, 0, 1, R.CUSTOM, chart_type="EWMA", custom_rules=[{"rule_code": "R5_RUN_9"}])
    assert e.value.code == "RULE_NOT_APPLICABLE"
    assert R.evaluate([3.5] + [0.1] * 12, 0, 1, "WE", chart_type="EWMA")[0]["rule_code"] == "beyond_limit"           # named sets skip rules that do not fit
    assert {s["rule_code"] for s in R.evaluate([0.5] * 9 + [3.5], 0, 1, "WE", chart_type="XBAR_R")} == {"R4_RUN_8", "beyond_limit"}
    ev = R.evaluate([2.5, 2.4, 2.6], 0, 1, "WE")
    assert [(s["rule_code"], s["point_index"]) for s in ev] == [("R2_2OF3_2S", 1), ("R2_2OF3_2S", 2)] and ev[1]["pattern_indices"] == [0, 1, 2]


# ---- routes ----

def put(body, chart_id=10):
    with TestClient(app) as c:
        return c.put(f"/api/v1/charts/{chart_id}/rules", json=body)


def check(r, model):
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(model.model_json_schema()).validate(d)
    return d


def test_catalogue_and_put_rules(monkeypatch):
    with TestClient(app) as c:
        cat = check(c.get("/api/v1/rules"), M.RuleCatalogueOut)
    codes = {r["rule_code"]: r for r in cat["rules"]}
    assert codes["R4_RUN_8"]["window_false_alarm_probability"] == 0.0078125 and codes["R2_2OF3_2S"]["arl_key"] == "WE2" and "NELSON" in cat["rule_sets"]
    f = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="XBAR_R", SUBGROUP_MODE="size", SUBGROUP_SIZE=5))
    r = put({"rule_set": "WE"})
    assert r.status_code == 409 and r.json()["code"] == "CONFIRM_FALSE_ALARM_RATE"                       # WE1-4 ARL0 91.75 < 100
    d = check(put({"rule_set": "WE", "acknowledge_false_alarm_rate": True}), M.ChartRulesOut)
    assert d["arl0"] == pytest.approx(91.75, abs=0.01) and d["arl0_exact"] is True and d["acknowledged"] is True and f.chart["RULE_SET"] == "WE"
    d = check(put({"rule_set": "AIAG", "acknowledge_false_alarm_rate": True}), M.ChartRulesOut)
    assert d["arl0_exact"] is False and "AIAG_TREND_7" in d["unsupported_rules"] and d["arl0"] is not None and f.chart["RULE_SET"] == "AIAG"
    c1 = check(put({"rule_set": "CUSTOM", "rules": [{"rule_code": "R1_BEYOND_3S"}, {"rule_code": "R6_TREND_6", "params": {"length": 6}}, {"rule_code": "R2_2OF3_2S", "enabled": False}]}), M.ChartRulesOut)
    assert [x["rule_code"] for x in c1["rules"]] == ["R1_BEYOND_3S", "R6_TREND_6"] and f.rules[1][2] == {"length": 6} and f.chart["RULE_SET"] == "CUSTOM"
    assert put({"rule_set": "CUSTOM", "rules": [{"rule_code": "WG_1_3S"}]}).json()["code"] == "RULE_NOT_ALLOWED_FOR_CHART_TYPE"
    assert put({"rule_set": "CUSTOM", "rules": [{"rule_code": "R4_RUN_8"}, {"rule_code": "R5_RUN_9"}]}).json()["code"] == "RULE_CONFLICT"
    assert put({"rule_set": "CUSTOM"}).status_code == 400 and put({"rule_set": "CUSTOM", "rules": [{"rule_code": "NOPE"}]}).status_code == 400
    assert put({"rule_set": "WE", "rules": [{"rule_code": "R1_BEYOND_3S"}]}).status_code == 400
    assert put({"rule_set": "WESTGARD"}).status_code == 400
    assert put({"rule_set": "WE"}, chart_id=99).status_code == 404


def test_westgard_on_levey_jennings(monkeypatch):
    f = FakeRepo(monkeypatch, values=[], chart=chart_row(CHART_TYPE="LEVEY_JENNINGS"))
    d = check(put({"rule_set": "WESTGARD", "acknowledge_false_alarm_rate": True}), M.ChartRulesOut)
    assert {x["rule_code"] for x in d["rules"]} == {"WG_1_3S", "WG_2_2S", "WG_R_4S", "WG_4_1S", "WG_10_X"} and "WG_R_4S" in d["unsupported_rules"] and f.chart["RULE_SET"] == "WESTGARD"
