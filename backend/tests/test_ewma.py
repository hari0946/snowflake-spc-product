import json
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app import appconfig
from app.errors import InsufficientData, PreconditionFailed, ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_time_weighted import (ewma_arl0, ewma_baseline_individuals, ewma_baseline_subgroups, ewma_chart,
                                          ewma_half_width)
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A, SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
X = [12.0, 15.0, 11.0, 14.0, 13.0]
T5 = pd.date_range("2026-01-01 08:00", periods=5, freq="min")


def test_the_row_example():
    r = ewma_chart(X, T5, 13.0, 1.5, 0.2, 3.0)
    for got, want in zip(r.z, [12.8000, 13.2400, 12.7920, 13.0336, 13.0269]):
        assert_close(got, want)
    assert_close(r.ucl[0] - 13, 0.9000)
    assert_close(13 - r.lcl[0], 0.9000)
    assert_close(r.lcl[0], 12.1000)
    assert_close(r.ucl[0], 13.9000)
    assert_close(r.ucl[4] - 13, 1.4172)
    assert_close(r.lcl[4], 11.5828)
    assert_close(r.ucl[4], 14.4172)
    assert r.signal == [None] * 5 and r.i == [1, 2, 3, 4, 5]


def test_lambda_one_is_shewhart():
    r = ewma_chart(X, T5, 13.0, 1.5, 1.0, 3.0)
    assert r.z == X and all(abs(u - 13 - 4.5) < 1e-12 for u in r.ucl) and all(abs(13 - l - 4.5) < 1e-12 for l in r.lcl)
    r = ewma_chart([20.0], T5[:1], 13.0, 1.5, 1.0, 3.0)
    assert r.signal == ["high"]


def test_limits_widen_towards_the_steady_state():
    hw = [ewma_half_width(i, 1.5, 0.2, 3.0) for i in range(1, 60)]
    assert all(b > a for a, b in zip(hw, hw[1:]))
    assert_close(hw[-1], 4.5 * math.sqrt(0.2 / 1.8), 1e-6)


def test_signals_strict_and_inclusive():
    x = [13 + ewma_half_width(1, 1.5, 0.2, 3.0) / 0.2]                      # z_1 on the UCL (to rounding)
    st = ewma_chart(x, T5[:1], 13.0, 1.5, 0.2, 3.0)
    inc = ewma_chart(x, T5[:1], 13.0, 1.5, 0.2, 3.0, comparison="inclusive")
    assert st.signal == (["high"] if st.z[0] > st.ucl[0] else [None])
    assert inc.signal == (["high"] if inc.z[0] >= inc.ucl[0] else [None])
    assert ewma_chart([0.0], T5[:1], 13.0, 1.5, 0.2, 3.0).signal == ["low"]
    assert ewma_chart([13.9], T5[:1], 13.0, 1.5, 1.0, 3.0).signal == [None]            # lambda = 1: z = x, half width 4.5


def test_restart_after_a_corrective_action_following_a_signal():
    x = [20.0, 13.0, 13.0, 13.0, 13.0, 13.0]
    t = pd.date_range("2026-01-01 08:00", periods=6, freq="min")
    r = ewma_chart(x, t, 13.0, 1.5, 0.2, 3.0, reset_times=[t[2] + pd.Timedelta(seconds=30)])
    assert r.signal[0] == "high"
    assert r.i == [1, 2, 3, 1, 2, 3] and r.restarted == [False, False, False, True, False, False]
    assert_close(r.z[3], 13.0)                                        # restarted at mu0 = 13
    # an event BEFORE the signal does not restart; nor does a signal without any event
    r = ewma_chart(x, t, 13.0, 1.5, 0.2, 3.0, reset_times=[t[0] - pd.Timedelta(minutes=5)])
    assert r.i == [1, 2, 3, 4, 5, 6]
    assert ewma_chart(x, t, 13.0, 1.5, 0.2, 3.0).i == [1, 2, 3, 4, 5, 6]


def test_edges():
    with pytest.raises(ZeroVariance):
        ewma_chart(X, T5, 13.0, 0.0, 0.2, 3.0)
    for lam, L in ((0.0, 3.0), (1.01, 3.0), (-0.1, 3.0), (0.2, 0.0), (0.2, -1.0), (float("nan"), 3.0)):
        with pytest.raises(ValueError):
            ewma_chart(X, T5, 13.0, 1.5, lam, L)


def test_arl0_matches_the_published_designs():
    assert ewma_arl0(0.2, 3.0) == pytest.approx(560, abs=3)
    assert ewma_arl0(0.2, 2.962) == pytest.approx(500, abs=3)
    assert ewma_arl0(0.1, 2.814) == pytest.approx(500, abs=3)
    assert ewma_arl0(1.0, 3.0) == pytest.approx(370.4, abs=0.2)                              # Shewhart


def test_baselines():
    b = ewma_baseline_individuals(SAMPLE_A)
    assert_close(b.mean, 13.5)
    assert_close(b.sigma, 2.2648)
    assert b.sigma_method == "ewma_mr" and b.n == 10
    r = [4.0] * 4
    b = ewma_baseline_subgroups([13, 14, 12, 15], r, [1.58] * 4, [5] * 4)
    assert_close(b.sigma, 4 / 2.3259 / math.sqrt(5), 1e-4)
    assert b.sigma_method == "ewma_rbar"
    b = ewma_baseline_subgroups([13, 14, 12], [6.0] * 3, [2.0] * 3, [9] * 3)
    assert b.sigma_method == "ewma_sbar"
    assert_close(b.sigma, 2.0 / 0.9693 / 3, 1e-3)
    with pytest.raises(PreconditionFailed):
        ewma_baseline_subgroups([1.0, 2.0], [1.0, 1.0], [1.0, 1.0], [5, 4])
    with pytest.raises(InsufficientData):
        ewma_baseline_individuals([5.0])
    with pytest.raises(ZeroVariance):
        ewma_baseline_individuals([5.0, 5.0, 5.0])


def test_reset_event_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_ewma_reset_event_types() == ["CORRECTIVE_ACTION"]
    monkeypatch.setenv("APP_CONFIG", json.dumps({"EWMA_RESET_EVENT_TYPES": ["FIX", "Tool change"]}))
    assert appconfig.get_ewma_reset_event_types() == ["FIX", "Tool change"]
    monkeypatch.setenv("APP_CONFIG", json.dumps({"EWMA_RESET_EVENT_TYPES": []}))
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_ewma_reset_event_types()


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="EWMA", SUBGROUP_MODE="column", RULE_SET="WE", LAMBDA=0.2, EWMA_L=3.0,
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:10"))
    return chart_row(**{**base, **kw})


def test_put_config(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart(LAMBDA=None, EWMA_L=None))
    with TestClient(app) as c:
        r = c.put("/api/v1/charts/10/config", json={"lambda": 0.1, "L": 2.814})
        assert r.status_code == 200 and r.json()["data"] == {"chart_id": 10, "lambda": 0.1, "L": 2.814}
        r = c.put("/api/v1/charts/10/config", json={"L": 3.0})
        assert r.json()["data"]["lambda"] == 0.1 and r.json()["data"]["L"] == 3.0                    # only L changed
        for bad in ({}, {"lambda": 0}, {"lambda": 1.5}, {"lambda": -0.2}, {"L": 0}, {"L": -1}, {"lambda": "x"}):
            assert c.put("/api/v1/charts/10/config", json=bad).status_code == 400, bad
        assert c.put("/api/v1/charts/10/config", json={"lambda": 1}).status_code == 200            # lambda = 1 is allowed
        assert c.put("/api/v1/charts/99/config", json={"lambda": 0.2}).status_code == 404


def test_freeze_stores_mu0_sigma_and_steady_state_limits(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    assert_close(d["cl"], 13.5)
    assert_close(d["sigma"], 2.2648)
    assert_close(d["ucl"] - d["cl"], 3 * 2.2648 * math.sqrt(0.2 / 1.8), 1e-3)
    assert d["sigma_method"] == "ewma_mr"


def test_freeze_needs_lambda_and_L(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart(LAMBDA=None))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart(EWMA_L=-1.0))
    with TestClient(app) as c:
        assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400


def frozen_series(monkeypatch, values, events=None, **fake_kw):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=14.5, LCL=11.5, N_POINTS=10, SIGMA_METHOD="ewma_mr")
    fake = FakeRepo(monkeypatch, values=values, chart=fake_kw.get("chart") or chart(), limits=[row])
    if events:
        fake.events = events
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_series_row_example(monkeypatch):
    r = frozen_series(monkeypatch, X)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    for got, want in zip([x["z"] for x in p], [12.8000, 13.2400, 12.7920, 13.0336, 13.0269]):
        assert_close(got, want)
    assert_close(p[0]["ucl"], 13.9)
    assert_close(p[4]["lcl"], 11.5828)
    assert [x["i"] for x in p] == [1, 2, 3, 4, 5] and all(x["signals"] == [] for x in p)
    des = d["design"]
    assert (des["lambda"], des["L"], des["mu0"], des["sigma"]) == (0.2, 3.0, 13.0, 1.5)
    assert des["arl0"] == pytest.approx(560, abs=3) and des["mu0_source"] == "baseline_mean"


def test_series_signal_and_restart_on_the_corrective_action_event(monkeypatch):
    values = [20.0, 13.0, 13.0, 13.0, 13.0]
    ev = [[1, "M1", "CORRECTIVE_ACTION", "2026-01-01 00:02:30", None, None]]
    d = frozen_series(monkeypatch, values, ev).json()["data"]
    p = d["points"]
    assert [s["rule_code"] for s in p[0]["signals"]] == ["EWMA"] and p[0]["signals"][0]["side"] == "high"
    assert [x["i"] for x in p] == [1, 2, 3, 1, 2]
    assert_close(p[3]["z"], 13.0)
    d = frozen_series(monkeypatch, values, [[1, "M1", "OTHER", "2026-01-01 00:02:30", None, None]]).json()["data"]
    assert [x["i"] for x in d["points"]] == [1, 2, 3, 4, 5]                                      # not a configured type


def test_mu0_from_target_is_reported(monkeypatch):
    fake = FakeRepo(monkeypatch, values=X, chart=chart(), limits=[
        {**frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5), "UCL": 14.5, "LCL": 11.5, "N_POINTS": 10, "SIGMA_METHOD": "ewma_mr"}])
    fake.parameter_overrides = {"TARGET": 13.0}
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).json()["data"]["design"]["mu0_source"] == "target"


def test_no_frozen_row_is_trial_without_signals(monkeypatch):
    FakeRepo(monkeypatch, values=list(SAMPLE_A) + [60.0], chart=chart(), limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert d["limits"][0]["is_trial"] is True and all(x["signals"] == [] for x in d["points"])
    assert d["design"]["mu0_source"] == "baseline_mean" and d["design"]["sigma"] > 0


def test_subgroup_means(monkeypatch):
    ch = chart(SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=ch, limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert [p["value"] for p in d["points"]] == [13.0, 14.0, 12.0, 15.0] and [p["n"] for p in d["points"]] == [5] * 4
    assert_close(d["design"]["mu0"], 13.5)
    assert_close(d["design"]["sigma"], 4 / 2.3259 / math.sqrt(5), 1e-4)
    assert_close(d["points"][0]["z"], 0.2 * 13 + 0.8 * 13.5)
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_MODE="time", SUBGROUP_SECONDS=420), limits=[])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params=Q)
    assert r.status_code == 409 and r.json()["code"] == "UNEQUAL_SUBGROUP_SIZE"


def test_zero_variance_and_signals_route(monkeypatch):
    FakeRepo(monkeypatch, values=[5.0] * 8, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=14.5, LCL=11.5, N_POINTS=10, SIGMA_METHOD="ewma_mr")
    FakeRepo(monkeypatch, values=[20.0, 13.0], chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    assert [(int(s["point_id"]), s["rule_code"], s["side"]) for s in d] == [(1000, "EWMA", "high")]


# ---- row 2: steady-state limits ----

from app.spc.charts_time_weighted import ewma_steady_state_limits as ss


def test_steady_state_row_example():
    r = ss(13.0, 1.5, 0.2, 3.0)
    assert_close(math.sqrt(0.2 / 1.8), 0.3333)
    assert_close(r.half_width, 1.5000)
    assert_close(r.lcl, 11.5000)
    assert_close(r.ucl, 14.5000)
    assert r.converged_at_i == 9 == math.ceil(math.log(0.02) / (2 * math.log(0.8)))
    assert ss(13.0, 1.5, 0.1, 3.0).converged_at_i == 19


def test_steady_state_lambda_one_and_the_one_percent_claim():
    r = ss(13.0, 1.5, 1.0, 3.0)
    assert_close(r.half_width, 4.5000) and r.converged_at_i == 1
    assert_close(r.ucl, 17.5)
    for lam in (0.2, 0.1, 0.05):
        k = ss(0.0, 1.0, lam, 3.0).converged_at_i
        assert ewma_half_width(k, 1.0, lam, 3.0) >= 0.99 * ss(0.0, 1.0, lam, 3.0).half_width       # within 1 % from k on
        assert ewma_half_width(k - 1, 1.0, lam, 3.0) < 0.99 * ss(0.0, 1.0, lam, 3.0).half_width


def test_steady_state_rejects_small_lambda_and_zero_sigma():
    for lam in (0.009, 0.0, -0.1, 1.1):
        with pytest.raises(ValueError):
            ss(0.0, 1.0, lam, 3.0)
    assert ss(0.0, 1.0, 0.01, 3.0).converged_at_i > 190                                          # lambda = 0.01 is allowed
    with pytest.raises(ZeroVariance):
        ss(0.0, 0.0, 0.2, 3.0)


def test_chart_with_steady_state_form_uses_constant_limits():
    r = ewma_chart(X, T5, 13.0, 1.5, 0.2, 3.0, limit_form="steady_state")
    ex = ewma_chart(X, T5, 13.0, 1.5, 0.2, 3.0)
    k = ss(13.0, 1.5, 0.2, 3.0).converged_at_i - 1                                  # index of the first point that may use the steady-state limits
    assert all(abs(u - ex_u) < 1e-12 for u, ex_u in zip(r.ucl[:k], ex.ucl[:k]))     # before convergence: exact limits (guardrail 59.3)
    assert all(abs(u - 14.5) < 1e-12 for u in r.ucl[k:]) and all(abs(l - 11.5) < 1e-12 for l in r.lcl[k:])
    with pytest.raises(ValueError):
        ewma_chart(X, T5, 13.0, 1.5, 0.2, 3.0, limit_form="other")


def test_series_design_block_and_limit_form(monkeypatch):
    d = frozen_series(monkeypatch, X).json()["data"]
    des = d["design"]
    assert_close(des["steady_state_ucl"], 14.5)
    assert_close(des["steady_state_lcl"], 11.5)
    assert des["converged_at_i"] == 9 and des["limit_form"] == "exact"
    assert_close(d["points"][0]["ucl"], 13.9)
    r = frozen_series(monkeypatch, X, ).json()["data"]
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=14.5, LCL=11.5, N_POINTS=10, SIGMA_METHOD="ewma_mr")
    FakeRepo(monkeypatch, values=[19.0, 13.0], chart=chart(), limits=[row])
    with TestClient(app) as c:
        exact = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
        steady = c.get("/api/v1/charts/10/series", params={**Q, "limit_form": "steady_state"}).json()["data"]
        assert c.get("/api/v1/charts/10/series", params={**Q, "limit_form": "other"}).status_code == 400
    assert exact["design"]["limit_form"] == "exact" and steady["design"]["limit_form"] == "steady_state"
    assert_close(exact["points"][0]["ucl"], 13.9)
    assert_close(steady["points"][0]["ucl"], 13.9)                                  # before converged_at_i (9) the exact limits are kept
    assert exact["points"][0]["signals"] != [] and steady["points"][0]["signals"] != []


def test_limit_form_only_for_ewma_charts_and_lambda_floor(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(), limits=[])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params={**Q, "limit_form": "steady_state"}).status_code == 400
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 200
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart(LAMBDA=None, EWMA_L=None))
    with TestClient(app) as c:
        assert c.put("/api/v1/charts/10/config", json={"lambda": 0.005}).status_code == 400
        assert c.put("/api/v1/charts/10/config", json={"lambda": 0.01}).status_code == 200
