"""Guardrails items 158-163: ARL0, ARL1, X-bar power, ATS, sample size to detect a shift, combined rules. Names: test_g<item>_<k>."""
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.errors import BadArgument, InvalidInterval
from app.main import app
from app.spc import run_length as rl
from tests.fakes import FakeRepo, chart_row
from tests.test_charts_api import frozen_row

RNG = np.random.default_rng(158)


def calc(path, body=None, raw=None):
    with TestClient(app) as c:
        if raw is not None:
            return c.post("/api/v1/calculators" + path, content=raw, headers={"content-type": "application/json"})
        return c.post("/api/v1/calculators" + path, json=body)


def chart(monkeypatch, values=None, ctype="XBAR_R", limits=True, step=None, **kw):
    base = dict(CHART_TYPE=ctype, SUBGROUP_MODE="size", SUBGROUP_SIZE=5, RULE_SET="WE", BASELINE_FROM=pd.Timestamp("2026-01-01"),
                BASELINE_TO=pd.Timestamp("2026-01-01 06:00"))
    vals = values if values is not None else [10 + (i % 7) * 0.1 for i in range(300)]
    return FakeRepo(monkeypatch, values=vals, chart=chart_row(**{**base, **kw}), limits=[frozen_row("2026-01-01", None, 1, cl=10.3, sigma=0.2)] if limits else [])


def chart_arl(**params):
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/arl", params=params)


# ---------------------------------------------------------------- 158 ARL0
def test_g158_1():
    for L in (0, -3, float("nan"), float("inf")):
        with pytest.raises(BadArgument):
            rl.average_run_length_in_control(L)
    assert calc("/arl", {"L": 0}).status_code == 400
    assert calc("/arl", raw='{"L": NaN}').status_code == 400
    assert calc("/arl", raw='{"L": Infinity}').status_code == 400


def test_g158_2(monkeypatch):
    chart(monkeypatch, limits=False)
    assert "TRIAL_LIMITS_REALISED_ARL0_VARIES" in chart_arl().json()["data"]["caveats"]
    chart(monkeypatch, limits=True)
    assert "TRIAL_LIMITS_REALISED_ARL0_VARIES" not in chart_arl().json()["data"]["caveats"]


def test_g158_3(monkeypatch):
    ar = [0.0]
    for _ in range(299):
        ar.append(0.9 * ar[-1] + RNG.normal(0, 0.1))
    chart(monkeypatch, values=[10 + v for v in ar])
    assert "NOT_APPLICABLE_AUTOCORRELATED_OR_NON_NORMAL_DATA" in chart_arl().json()["data"]["caveats"]
    chart(monkeypatch, values=list(10 + RNG.lognormal(0, 1.2, 300)))
    assert "NOT_APPLICABLE_AUTOCORRELATED_OR_NON_NORMAL_DATA" in chart_arl().json()["data"]["caveats"]
    chart(monkeypatch, values=list(10 + RNG.normal(0, 0.2, 300)))
    assert "NOT_APPLICABLE_AUTOCORRELATED_OR_NON_NORMAL_DATA" not in chart_arl().json()["data"]["caveats"]


def test_g158_4():
    r = rl.average_run_length_in_control(alpha=0.0)
    assert r["arl"] is None and r["reason_code"] == "ALPHA_ZERO_ARL_INFINITE" and r["sdrl"] is None
    assert rl.average_run_length_in_control(L=50.0)["arl"] is None                       # alpha underflows to 0
    r1 = rl.average_run_length_in_control(alpha=0.0027)
    assert r1["arl"] == pytest.approx(370.37, abs=0.01) and r1["reason_code"] is None


# ---------------------------------------------------------------- 159 ARL1
def test_g159_1():
    a = rl.average_run_length_after_a_shift(0.0, 5)
    assert a["arl"] == pytest.approx(370.4, abs=0.1)
    big = rl.average_run_length_after_a_shift(50.0, 25)
    assert big["arl"] == pytest.approx(1.0) and math.isfinite(big["sdrl"]) and big["median_run_length"] == 1.0
    assert calc("/arl", {"chart_family": "xbar", "n": 25, "shift": 50}).json()["data"]["arl"] == pytest.approx(1.0)


def test_g159_2(monkeypatch):
    r = calc("/xbar-power", {"n": 5, "shift_units": 1.0, "sigma": 0})
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    assert calc("/subgroup-size", {"shift_units": 1.0, "sigma": 0}).status_code == 422
    chart(monkeypatch)
    f = FakeRepo(monkeypatch, values=[1.0] * 10, chart=chart_row(), limits=[frozen_row("2026-01-01", None, 1, cl=10.3, sigma=0.0)])
    assert calc("/xbar-power", {"n": 5, "shift_units": 1.0, "chart_id": 10}).status_code == 422


def test_g159_3():
    for n in (0, -1, 1.5, "x"):
        assert calc("/arl", {"chart_family": "xbar", "n": n, "shift": 1}).status_code == 400
        assert calc("/xbar-power", {"n": n, "shift_sigma": 1}).status_code == 400
    with pytest.raises(BadArgument):
        rl.xbar_power(1.0, 2.5)


def test_g159_4():
    for tok in ("NaN", "Infinity", "-Infinity"):
        assert calc("/arl", raw='{"chart_family": "xbar", "n": 5, "shift": %s}' % tok).status_code == 400
        assert calc("/xbar-power", raw='{"n": 5, "shift_sigma": %s}' % tok).status_code == 400
    with pytest.raises(BadArgument):
        rl.average_run_length_after_a_shift(float("nan"))
    with pytest.raises(BadArgument):
        rl.average_run_length_after_a_shift(1.0, 5, float("inf"))


# ---------------------------------------------------------------- 160 X-bar power
def test_g160_1():
    assert calc("/xbar-power", {"n": 0, "shift_sigma": 1}).status_code == 400
    r = calc("/xbar-power", {"n": 5, "shift_units": 1.0})
    assert r.status_code == 400 and "sigma" in r.json()["detail"]


def test_g160_2():
    pos, neg = rl.chance_an_x_bar_chart_detects_a_shift(5, 1.0), rl.chance_an_x_bar_chart_detects_a_shift(5, -1.0)
    assert pos["power"] == neg["power"] and neg["delta"] == 1.0
    assert calc("/xbar-power", {"n": 5, "shift_sigma": -1.0}).json()["data"]["delta"] == 1.0


def test_g160_3():
    z = rl.chance_an_x_bar_chart_detects_a_shift(5, 0.0)
    assert z["power"] == pytest.approx(0.0027, abs=1e-5) and z["power"] > 0 and z["arl1"] == pytest.approx(370.4, abs=0.1)
    assert calc("/xbar-power", {"n": 5, "shift_sigma": 0}).json()["data"]["power"] == pytest.approx(0.0027, abs=1e-5)


def test_g160_4():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = rl.chance_an_x_bar_chart_detects_a_shift(100, 40.0, curve_max=50.0)
    assert r["power"] == 1.0 and r["arl1"] == 1.0


# ---------------------------------------------------------------- 161 ATS
def test_g161_1():
    for interval in (0, -60):
        r = calc("/ats", {"arl": 5, "interval": interval})
        assert r.status_code == 422 and r.json()["code"] == "INVALID_INTERVAL"
    r = calc("/ats", {"arl": 5})
    assert r.status_code == 422 and r.json()["code"] == "INVALID_INTERVAL"
    with pytest.raises(InvalidInterval):
        rl.average_time_to_signal(5, None)
    with pytest.raises(InvalidInterval):
        rl.average_time_to_signal(5, 0)


def test_g161_2(monkeypatch):
    f = chart(monkeypatch)
    d = chart_arl().json()["data"]
    assert d["interval_varies"] is False and d["interval_cv"] is not None and d["interval_cv"] < 0.5
    base = pd.Timestamp("2026-01-01")
    gaps = np.where(np.arange(300) % 10 == 0, 3600, 30)
    times = base + pd.to_timedelta(np.cumsum(gaps), unit="s")
    fr = pd.DataFrame({"MEASUREMENT_ID": range(1000, 1300), "PARAM_ID": 1, "MACHINE_ID": "M1", "PRODUCT_ID": None, "MEASURED_AT": times,
                       "SUBGROUP_ID": None, "SEQ_IN_SUBGROUP": None, "VALUE": [10 + (i % 7) * 0.1 for i in range(300)], "QUALITY": 192})
    f.frame_override = fr
    from app.spc import constants  # noqa: F401
    ch = chart_row(CHART_TYPE="I_MR", SUBGROUP_MODE="column", SUBGROUP_SIZE=None, BASELINE_FROM=pd.Timestamp("2026-01-01"), BASELINE_TO=pd.Timestamp("2026-01-03"))
    f.chart = ch
    r = chart_arl()
    d = r.json()["data"]
    assert r.status_code == 200 and d["interval_varies"] is True and "INTERVAL_VARIES" in d["caveats"] and d["interval_cv"] > 0.5
    assert d["interval_seconds"] == 30 and "varies" in d["interval_note"]


def test_g161_3():
    r = calc("/ats", {"arl": 5, "interval": 3600}).json()["data"]
    assert r["units_at_risk"] is None and r["nonconforming_at_risk"] is None
    r2 = calc("/ats", {"arl": 5, "interval": 3600, "rate": 0}).json()["data"]
    assert r2["units_at_risk"] == 0
    assert calc("/ats", {"arl": 5, "interval": 3600, "rate": 600}).json()["data"]["units_at_risk"] == pytest.approx(3000)


def test_g161_4():
    for body in ({"interval": 3600}, {"arl": None, "interval": 3600}):
        r = calc("/ats", body)
        d = r.json()["data"]
        assert r.status_code == 200 and d["ats_seconds"] is None and d["reason_code"] == "ARL_UNDEFINED_OR_INFINITE" and d["ats_human"] is None
    d = calc("/ats", raw='{"arl": Infinity, "interval": 3600}').json()["data"]
    assert d["ats_seconds"] is None and d["reason_code"] == "ARL_UNDEFINED_OR_INFINITE"
    ok = calc("/ats", {"arl": 370.4, "interval": 3600}).json()["data"]
    assert ok["reason_code"] is None and ok["ats_seconds"] == pytest.approx(370.4 * 3600)


def test_g161_5():
    d = calc("/ats", {"arl": 5, "interval": 3600}).json()["data"]
    assert d["time_basis"] == "clock" and d["calendar_flag"] == "DIM_SHIFT_CALENDAR_MISSING_CLOCK_TIME_USED"
    op = rl.average_time_to_signal(5, 3600, operating_fraction=0.5)
    assert op["calendar_flag"] is None and op["time_basis"] == "operating" and op["ats_clock_seconds"] == pytest.approx(2 * op["ats_seconds"])


# ---------------------------------------------------------------- 162 sample size
def test_g162_1():
    assert calc("/subgroup-size", {"shift_sigma": 0}).status_code == 400
    with pytest.raises(BadArgument):
        rl.sample_size_to_detect_a_shift(0.0)


def test_g162_2():
    for p in (0.002, 0.0, -0.1, 1.0, 1.5):
        assert calc("/subgroup-size", {"shift_sigma": 1, "power": p}).status_code == 400, p
    assert calc("/subgroup-size", {"shift_sigma": 1, "power": 0.0027}).status_code == 200


def test_g162_3():
    for L in (0, -3):
        assert calc("/subgroup-size", {"shift_sigma": 1, "L": L}).status_code == 400
        with pytest.raises(BadArgument):
            rl.sample_size_to_detect_a_shift(1.0, 0.5, L)


def test_g162_4():
    r = calc("/subgroup-size", {"shift_sigma": 0.3, "power": 0.9})
    assert r.status_code == 200 and r.json()["data"]["n_required"] > 25 and r.json()["data"]["advice"]
    assert calc("/subgroup-size", {"shift_sigma": 2.0, "power": 0.5}).json()["data"]["advice"] is None


def test_g162_5():
    for tok in ("NaN", "Infinity"):
        assert calc("/subgroup-size", raw='{"shift_sigma": %s}' % tok).status_code == 400
        assert calc("/subgroup-size", raw='{"shift_sigma": 1, "power": %s}' % tok).status_code == 400
        assert calc("/subgroup-size", raw='{"shift_sigma": 1, "L": %s}' % tok).status_code == 400
    for bad in (float("nan"), float("inf")):
        with pytest.raises(BadArgument):
            rl.sample_size_to_detect_a_shift(bad)
    assert rl.sample_size_to_detect_a_shift(1.0, 0.5) == rl.sample_size_to_detect_a_shift(1.0, 0.5)       # pure: same input, same output


# ---------------------------------------------------------------- 163 combined rules
def test_g163_1(monkeypatch):
    chart(monkeypatch, limits=False)
    d = chart_arl(rules="WE1,WE2,WE3,WE4").json()["data"]
    assert "ESTIMATED_LIMITS_REALISED_ARL0_LOWER" in d["caveats"] and "TRIAL_LIMITS_REALISED_ARL0_VARIES" in d["caveats"]
    chart(monkeypatch, limits=True)
    assert "ESTIMATED_LIMITS_REALISED_ARL0_LOWER" not in chart_arl(rules="WE1,WE2").json()["data"]["caveats"]


def test_g163_2(monkeypatch):
    ar = [0.0]
    for _ in range(299):
        ar.append(0.9 * ar[-1] + RNG.normal(0, 0.1))
    chart(monkeypatch, values=[10 + v for v in ar])
    assert "NOT_APPLICABLE_AUTOCORRELATED_OR_NON_NORMAL_DATA" in chart_arl(rules="WE1,WE2").json()["data"]["caveats"]


@pytest.mark.xfail(strict=True, reason="no background job queue: an unknown rule combination is computed inline (exact Markov chain), not as a 202 job")
def test_g163_3():
    with TestClient(app) as c:
        r = c.get("/api/v1/rule-sets/arl", params={"rules": "WE1,WE2,WE3,WE4,N5,N6", "shift": 0.5})
    assert r.status_code == 202 and "job_id" in r.json()["data"]


def test_g163_4():
    with TestClient(app) as c:
        a = c.get("/api/v1/rule-sets/arl", params={"rules": "WE1,WE2", "method": "simulation", "n_runs": 20000})
        b = c.get("/api/v1/rule-sets/arl", params={"rules": "WE1,WE2", "method": "simulation", "n_runs": 20000})
        assert a.status_code == 200 and a.json()["meta"]["seed"] == 12345 and a.json()["data"]["n_runs"] == 20000
        assert a.json()["data"]["arl"] == b.json()["data"]["arl"]                                  # fixed seed: reproducible
        assert c.get("/api/v1/rule-sets/arl", params={"rules": "WE1", "method": "simulation", "n_runs": 1_000_001}).status_code == 400
        assert c.get("/api/v1/rule-sets/arl", params={"rules": "WE1", "method": "simulation", "n_runs": 10 ** 12}).status_code == 400
    with pytest.raises(BadArgument):
        rl.simulate_arl(["WE1"], n_runs=2_000_000)


def test_g163_5():
    with TestClient(app) as c:
        for rules in ("BOGUS", "WE1,ZZ9", ","):
            assert c.get("/api/v1/rule-sets/arl", params={"rules": rules}).status_code == 400
    with pytest.raises(BadArgument):
        rl.combined_false_alarm_rate_of_several_rules(["NOPE"])


def test_g163_6(monkeypatch):
    rl._combined_cached.cache_clear()
    rl.combined_false_alarm_rate_of_several_rules(["WE1", "WE2"])
    rl.combined_false_alarm_rate_of_several_rules(["WE1", "WE2"])
    assert rl._combined_cached.cache_info().hits >= 1 and rl._combined_cached.cache_info().misses == 2        # one result (+ the rule-1 baseline), then served from cache
    from app.spc import constants
    monkeypatch.setattr(constants, "CONSTANTS_VERSION", "v2")
    before = rl._combined_cached.cache_info().misses
    rl.combined_false_alarm_rate_of_several_rules(["WE1", "WE2"])
    assert rl._combined_cached.cache_info().misses > before                                                  # a new constants version never reuses an old entry
