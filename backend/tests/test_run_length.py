from app.errors import InvalidInterval
import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app.main import app
from app.models import run_length as M
from app.spc import run_length as rl
from tests.fakes import FakeRepo, chart_row
from tests.helpers import assert_close
from tests.test_charts_api import frozen_row


def test_93_arl0():
    r = rl.average_run_length_in_control(3)
    assert_close(r["arl"], 370.40, 1e-2)
    assert_close(rl.average_run_length_in_control(alpha=0.0027)["arl"], 370.37, 1e-2)
    assert_close(rl.average_run_length_in_control(alpha=0.0027)["sdrl"], 369.87, 1e-2)
    assert_close(rl.average_run_length_in_control(alpha=0.0027)["median_run_length"], 256.4, 1e-1)
    assert_close(rl.average_run_length_in_control(2)["arl"], 21.98, 1e-2)
    assert_close(rl.average_run_length_in_control(2)["false_alarm_prob_per_point"], 0.0455, 1e-4)
    for bad in (0, -1):
        with pytest.raises(ValueError):
            rl.average_run_length_in_control(bad)
    with pytest.raises(ValueError):
        rl.average_run_length_in_control(alpha=1.0)


def test_94_95_power():
    a = rl.average_run_length_after_a_shift(1.0)
    assert_close(a["detect_prob_per_point"], 0.022782, 1e-5)
    assert_close(a["arl"], 43.89, 1e-2)
    assert_close(rl.average_run_length_after_a_shift(2.0)["arl"], 6.30, 1e-2)
    assert_close(rl.average_run_length_after_a_shift(0.0)["arl"], 370.40, 1e-2)
    assert a["sdrl"] == pytest.approx(math.sqrt(1 - a["detect_prob_per_point"]) / a["detect_prob_per_point"])
    assert a["detect_within"][5] == pytest.approx(1 - (1 - a["detect_prob_per_point"]) ** 5)
    assert rl.average_run_length_after_a_shift(8.0, 25)["arl"] == pytest.approx(1.0, abs=1e-6)
    assert_close(rl.xbar_power(1, 5), 0.2225, 1e-4)
    assert_close(1 / rl.xbar_power(1, 5), 4.495, 1e-3)
    assert_close(rl.xbar_power(1.5, 4), 0.5, 1e-4)
    assert_close(1 / rl.xbar_power(1.5, 4), 2.0, 1e-3)
    assert_close(rl.xbar_power(0, 3), 0.0027, 1e-4) and rl.xbar_power(-1, 5) == rl.xbar_power(1, 5)
    c = rl.chance_an_x_bar_chart_detects_a_shift(5, -1.0)
    assert c["delta"] == 1.0 and len(c["curve"]) == 31 and c["curve"][0]["power"] == pytest.approx(0.0027, abs=1e-4)
    for bad in (dict(n=0, delta=1), dict(n=2.5, delta=1), dict(n=2, delta=1, L=0)):
        with pytest.raises(ValueError):
            rl.xbar_power(bad["delta"], bad["n"], bad.get("L", 3.0))


def test_96_ats():
    a = rl.average_time_to_signal(370, 3600)
    assert a["ats_seconds"] == 370 * 3600 and a["ats_human"] == "15.4 days"
    b = rl.average_time_to_signal(2, 3600, 600)
    assert b["ats_seconds"] == 7200 and b["ats_mid_interval_seconds"] == 5400 and b["units_at_risk"] == 1200
    assert rl.average_time_to_signal(2, 3600, 600, 0.05)["nonconforming_at_risk"] == pytest.approx(60)
    with pytest.raises(InvalidInterval):
        rl.average_time_to_signal(2, 0)
    assert rl.human_duration(30) == "30 s" and rl.human_duration(600) == "10.0 min"


def test_97_sample_size():
    assert rl.sample_size_to_detect_a_shift(1, 0.5)["n_required"] == 9
    assert_close(rl.sample_size_to_detect_a_shift(1, 0.5)["achieved_power"], 0.5, 1e-6)
    r = rl.sample_size_to_detect_a_shift(1, 0.9)
    assert r["n_required"] == 19 and r["achieved_power"] >= 0.9 and r["table"][0]["n"] == 16
    assert rl.sample_size_to_detect_a_shift(3, 0.5)["n_required"] == 1
    m = rl.sample_size_to_detect_a_shift(0.5, 0.9, within_m=3)
    assert m["achieved_power_within_m"] >= 0.9 and m["n_required"] < rl.sample_size_to_detect_a_shift(0.5, 0.9)["n_required"]
    assert rl.sample_size_to_detect_a_shift(0.2, 0.9)["advice"] is not None
    for bad in (dict(delta=0), dict(delta=1, power=0.001), dict(delta=1, power=1.0), dict(delta=1, within_m=0)):
        with pytest.raises(ValueError):
            rl.sample_size_to_detect_a_shift(**bad)


def test_98_combined_rules():
    for rules, arl in ((["WE1"], 370.4), (["WE1", "WE2"], 225.4), (["WE1", "WE2", "WE3"], 132.9), (["WE1", "WE2", "WE3", "WE4"], 91.75)):
        assert_close(rl.combined_false_alarm_rate_of_several_rules(rules)["arl"], arl, 0.06)
    c = rl.combined_false_alarm_rate_of_several_rules(["WE1", "WE2", "WE3", "WE4"])
    assert_close(c["vs_rule1_only"], 4.04, 0.01)
    assert_close(c["false_alarms_per_1000_points"], 10.9, 0.05) and c["method"] == "markov" and c["arl0"] == c["arl"]
    assert 1 / 0.0191 > 52 and c["arl"] > 1 / 0.0191 + 30                                 # the naive sum 1.91 % would suggest ~52
    s = rl.simulate_arl(["WE1", "WE2", "WE3", "WE4"], n_runs=200000, seed=12345)
    assert abs(s["arl"] - 91.75) < 1.0 and s["censored"] == 0
    assert rl.simulate_arl(["WE1", "WE2", "WE3", "WE4"], n_runs=20000, seed=1) == rl.simulate_arl(["WE1", "WE2", "WE3", "WE4"], n_runs=20000, seed=1)
    sh = rl.combined_false_alarm_rate_of_several_rules(["WE1", "WE2", "WE3", "WE4"], 1.0)
    assert sh["arl0"] is None and sh["arl"] < rl.combined_false_alarm_rate_of_several_rules(["WE1"], 1.0)["arl"]
    assert rl.combined_false_alarm_rate_of_several_rules(["WE1", "WE1"])["rules"] == ["WE1"]
    n = rl.combined_false_alarm_rate_of_several_rules(["N2"])
    assert n["arl"] > 100
    for bad in ([], ["XYZ"]):
        with pytest.raises(ValueError):
            rl.combined_false_alarm_rate_of_several_rules(bad)


def test_ewma_cusum_arl():
    from app.spc.charts_time_weighted import cusum_arl0, ewma_arl0
    assert rl.ewma_arl(0.2, 3.0, 0.0) == pytest.approx(ewma_arl0(0.2, 3.0))
    assert rl.cusum_arl(0.5, 5.0, 0.0) == pytest.approx(cusum_arl0(0.5, 5.0))
    assert rl.ewma_arl(0.2, 3.0, 1.0) < 15 and rl.cusum_arl(0.5, 5.0, 1.0) < 15 and rl.cusum_arl(0.5, 5.0, 1.0) == pytest.approx(rl.cusum_arl(0.5, 5.0, -1.0))
    assert rl.cusum_arl(0.5, 5.0, 1.0) == pytest.approx(10.38, abs=0.1)                # known tabular CUSUM value for k = .5, h = 5, shift 1


# ---- routes ----

Q = {}


def post(path, body):
    with TestClient(app) as c:
        return c.post("/api/v1/calculators" + path, json=body)


def check(r, model):
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(model.model_json_schema()).validate(d)
    return d


def test_calculators():
    a = check(post("/arl", {"chart_family": "xbar", "n": 5, "shift": 1.0}), M.ArlCalcOut)
    assert a["arl"] == pytest.approx(4.495, abs=1e-3) and a["method"] == "closed_form"
    assert check(post("/arl", {"chart_family": "ewma", "lambda": 0.2, "L": 3, "shift": 1.0}), M.ArlCalcOut)["method"] == "markov"
    assert check(post("/arl", {"chart_family": "cusum", "k": 0.5, "h": 5, "shift": 1}), M.ArlCalcOut)["arl"] == pytest.approx(10.38, abs=0.1)
    assert check(post("/arl", {"rules": ["WE1", "WE2"], "shift": 0}), M.ArlCalcOut)["arl"] == pytest.approx(225.44, abs=0.05)
    assert post("/arl", {"chart_family": "ewma", "shift": 1}).status_code == 400
    x = check(post("/xbar-power", {"n": 5, "shift_sigma": 1}), M.XbarPowerOut)
    assert x["power"] == pytest.approx(0.2225, abs=1e-4) and x["arl1"] == pytest.approx(4.495, abs=1e-3)
    u = check(post("/xbar-power", {"n": 5, "shift_units": 2.0, "sigma": 2.0}), M.XbarPowerOut)
    assert u["delta"] == 1.0
    for bad in ({"n": 5}, {"n": 5, "shift_units": 1.0}, {"n": 5, "shift_sigma": 1, "shift_units": 1}, {"n": 0, "shift_sigma": 1}):
        assert post("/xbar-power", bad).status_code in (400, 422)
    t = check(post("/ats", {"arl": 2, "interval": 3600, "rate": 600}), M.AtsOut)
    assert t["units_at_risk"] == 1200 and post("/ats", {"arl": 2, "interval": 0}).status_code in (400, 422)
    s = check(post("/subgroup-size", {"shift_sigma": 1, "power": 0.9}), M.SubgroupSizeOut)
    assert s["n_required"] == 19
    assert post("/subgroup-size", {"shift_sigma": 0}).status_code == 400
    assert post("/subgroup-size", {"shift_sigma": 1, "power": 1.0}).status_code == 400


def chart(monkeypatch, ctype="XBAR_R", limits=True, **kw):
    base = dict(CHART_TYPE=ctype, SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE", BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-01 06:00"))
    f = FakeRepo(monkeypatch, values=[10 + (i % 7) * 0.1 for i in range(300)], chart=chart_row(**{**base, **kw}), step_minutes=1) if False else \
        FakeRepo(monkeypatch, values=[10 + (i % 7) * 0.1 for i in range(300)], chart=chart_row(**{**base, **kw}),
                 limits=[frozen_row("2026-01-01", None, 1, cl=10.3, sigma=0.2)] if limits else [])
    return f


def get(path, params=None):
    with TestClient(app) as c:
        return c.get("/api/v1" + path, params=params)


def test_chart_arl(monkeypatch):
    chart(monkeypatch)
    d = check(get("/charts/10/arl", {"shift": 1.0, "interval_seconds": 3600, "rate_per_hour": 600}), M.ArlOut)
    assert d["design"]["n"] == 5 and d["arl"] == pytest.approx(4.495, abs=1e-3) and d["arl0"] == pytest.approx(370.4, abs=0.05)
    assert d["interval_source"] == "configured" and d["ats_seconds"] == pytest.approx(d["arl"] * 3600) and d["points_per_day"] == 24
    assert d["expected_false_alarms_per_month"] == pytest.approx(24 * 30 / d["arl0"]) and "TRIAL_LIMITS_REALISED_ARL0_VARIES" not in d["caveats"]
    o = check(get("/charts/10/arl"), M.ArlOut)
    assert o["interval_source"] == "observed" and o["interval_seconds"] == 300 and o["interval_varies"] is False
    r = check(get("/charts/10/arl", {"shift": 1.0, "rules": "WE1,WE2,WE3,WE4"}), M.ArlOut)
    assert r["method"] == "markov" and r["design"]["rules"] == ["WE1", "WE2", "WE3", "WE4"] and r["arl0"] == pytest.approx(91.75, abs=0.05)
    assert get("/charts/10/arl", {"rules": "BOGUS"}).status_code == 400
    chart(monkeypatch, limits=False)
    assert "TRIAL_LIMITS_REALISED_ARL0_VARIES" in check(get("/charts/10/arl"), M.ArlOut)["caveats"]
    chart(monkeypatch, "EWMA", LAMBDA=0.2, EWMA_L=3.0, SUBGROUP_MODE="column", SUBGROUP_SIZE=None)
    e = check(get("/charts/10/arl", {"shift": 1.0}), M.ArlOut)
    assert e["design"]["family"] == "ewma" and e["arl0"] == pytest.approx(559.6, abs=0.1) and e["arl"] < 15 and e["sdrl"] is None
    chart(monkeypatch, "CUSUM", CUSUM_K=0.5, CUSUM_H=5.0, SUBGROUP_MODE="column", SUBGROUP_SIZE=None)
    assert check(get("/charts/10/arl"), M.ArlOut)["arl"] == pytest.approx(465.4, abs=0.5)
    assert get("/charts/99/arl").status_code == 404


def test_rule_set_arl():
    d = check(get("/rule-sets/arl", {"rules": "WE1,WE2,WE3,WE4"}), M.RuleArlOut)
    assert d["arl"] == pytest.approx(91.75, abs=0.01) and d["vs_rule1_only"] == pytest.approx(4.04, abs=0.01) and "WE4" in d["supported_rules"]
    assert get("/rule-sets/arl", {"rules": "WE1,NOPE"}).status_code == 400
    assert get("/rule-sets/arl", {"rules": ""}).status_code in (400, 422)
