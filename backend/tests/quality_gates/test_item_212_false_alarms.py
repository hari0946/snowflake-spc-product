"""Quality gates for item [212] Logic: False alarms against detection speed."""
import json

import numpy as np
from scipy import stats

from app.spc.logic import false_alarms_against_detection_speed as fa
from app.spc.run_length import simulate_arl
from tests.fixtures import SAMPLE_A
from tests.test_logic_routes import QE, client
from tests.fakes import chart_row

R1 = ["R1_BEYOND_3S"]
FOUR = ["R1_BEYOND_3S", "R2_2OF3_2S", "R3_4OF5_1S", "R4_RUN_8"]


def _put(c, rules, **kw):
    return c.put("/api/v1/charts/10/rules", json={"rules": rules, **kw}, headers=QE)


def test_212_1(monkeypatch):
    a = fa(["WE1"], interval_s=3600)
    b = fa(["WE1", "WE2", "WE3", "WE4"], interval_s=3600)
    assert abs(a["arl0"] - 370.4) <= 0.1 and abs(b["arl0"] - 91.75) <= 0.01 and abs(a["arl0"] / b["arl0"] - 4.04) <= 0.01
    assert abs(simulate_arl(["WE1", "WE2", "WE3", "WE4"])["arl"] - 91.75) <= 1.0
    assert abs(a["hours_between_false_alarms"] - 370.4) <= 0.1 and abs(b["hours_between_false_alarms"] - 91.75) <= 0.01
    fake, c = client(monkeypatch, SAMPLE_A, chart=chart_row(CHART_TYPE="I_MR"), limits=[])
    with c:
        blocked = _put(c, FOUR)
        ok = _put(c, FOUR, acknowledge_false_alarm_rate=True)
    assert blocked.status_code == 409 and blocked.json()["code"] == "CONFIRM_FALSE_ALARM_RATE" and ok.status_code == 200


def test_212_2():
    assert abs(fa(["WE1", "WE2"])["arl0"] - 225.4) <= 0.1 and abs(fa(["WE1", "WE2", "WE3"])["arl0"] - 132.9) <= 0.1
    for rules in (["WE1", "WE2"], ["WE1", "WE2", "WE3"]):
        assert abs(simulate_arl(rules, n_runs=100000)["arl"] - fa(rules)["arl0"]) / fa(rules)["arl0"] < 0.02


def test_212_3():
    r = fa(["WE1"], shifts=(0.5, 1.0, 1.5, 2.0))
    for d, arl in r["arl1_by_shift"].items():
        p = stats.norm.sf(3 - d) + stats.norm.cdf(-3 - d)
        assert abs(arl - 1 / p) <= 1e-9


def test_212_4(monkeypatch):
    fake, c = client(monkeypatch, SAMPLE_A, chart=chart_row(CHART_TYPE="I_MR"), limits=[])
    with c:
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "FALSE_ALARM_ARL0_MIN": 91.8}))
        below = _put(c, FOUR)                                      # ARL0 91.75 < 91.8: blocked until acknowledged
        monkeypatch.setenv("APP_CONFIG", json.dumps({"GOOD_QUALITY_CODES": [192], "FALSE_ALARM_ARL0_MIN": 91.7}))
        above = _put(c, FOUR)                                      # 91.75 > 91.7: not blocked
    assert below.status_code == 409 and above.status_code == 200
    assert fa(["WE1", "WE2", "WE3", "WE4"], threshold=100.0)["needs_confirmation"] is True and fa(["WE1", "WE2"], threshold=100.0)["needs_confirmation"] is False


def test_212_5():
    from app.spc.run_length import average_run_length_in_control as arl0
    for L in (2.0, 2.5, 3.0, 3.5):
        assert abs(arl0(L)["arl"] - 1 / (2 * stats.norm.cdf(-L))) <= 1e-9
    assert abs(fa(["WE1"])["arl0"] - 1 / (2 * stats.norm.cdf(-3.0))) <= 0.01
