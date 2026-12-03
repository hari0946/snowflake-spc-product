import json
import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from app import appconfig
from app.errors import ZeroVariance
from app.main import app
from app.models.charts import SeriesOut
from app.spc.charts_time_weighted import cusum_arl0, tabular_cusum
from tests.fakes import FakeRepo, chart_row
from tests.fixtures import SAMPLE_A, SAMPLE_B
from tests.helpers import assert_close
from tests.test_charts_api import Q, frozen_row

H = {"X-User": "alice", "X-Role": "quality_engineer"}
T5 = pd.date_range("2026-01-01 08:00", periods=5, freq="min")
TIGHT = 1e-9


def run(x, **kw):
    return tabular_cusum(x, T5[:len(x)], 13.0, 1.5, 0.5, 5.0, **kw)


def test_the_row_example():
    r = run([12, 15, 11, 14, 13])
    for got, want in zip(r.c_plus, [0, 1.25, 0, 0.25, 0]):
        assert_close(got, want, TIGHT)
    for got, want in zip(r.c_minus, [0.25, 0, 1.25, 0, 0]):
        assert_close(got, want, TIGHT)
    assert r.signal == [None] * 5 and r.shift_estimate is None and r.n_plus == [0, 1, 0, 1, 0] and r.n_minus == [1, 0, 1, 0, 0]


def test_signal_and_shift_estimate():
    r = run([12, 15, 15.9, 16.25, 16.05])
    for got, want in zip(r.c_plus, [0, 1.25, 3.40, 5.90, 8.20]):
        assert_close(got, want, TIGHT)
    assert r.signal == [None, None, None, None, "high"] and r.n_plus[4] == 4
    assert_close(r.shift_estimate, 13.75 + 8.2 / 4, TIGHT)
    assert_close(r.shift_estimate, 15.80, TIGHT)


def test_strict_comparison_and_the_low_side():
    assert run([13 + 0.75 + 7.5]).signal == [None]                                    # C+ = 7.5 = H exactly: not a signal
    assert run([13 + 0.75 + 7.5 + 0.01]).signal == ["high"]
    r = run([13 - 0.75 - 8.0])
    assert r.signal == ["low"]
    assert_close(r.shift_estimate, 13 - 0.75 - 8.0 / 1, TIGHT)                        # mu0 - K - C-/N-, N- = 1


def test_totals_keep_growing_until_a_reset_event_after_the_signal():
    t = pd.date_range("2026-01-01 08:00", periods=6, freq="min")
    x = [20.0, 20.0, 13.0, 13.0, 13.0, 13.0]
    r = tabular_cusum(x, t, 13.0, 1.5, 0.5, 5.0)
    assert r.signal[:3] == [None, "high", "high"] and r.restarted == [False] * 6               # nothing resets silently
    assert r.c_plus[1] == pytest.approx(2 * 6.25) and r.c_plus[5] > 0                        # totals keep growing (12.5, 11.75, ...)
    r = tabular_cusum(x, t, 13.0, 1.5, 0.5, 5.0, reset_times=[t[2] + pd.Timedelta(seconds=30)])
    assert r.restarted == [False, False, False, True, False, False]
    assert r.c_plus[3] == 0.0 and r.n_plus[3] == 0                                          # restart at C = 0 (x = mu0 adds nothing)
    r = tabular_cusum(x, t, 13.0, 1.5, 0.5, 5.0, reset_times=[t[0] - pd.Timedelta(minutes=1)])   # event before the signal: ignored
    assert not any(r.restarted)
    assert_close(tabular_cusum(x, t, 13.0, 1.5, 0.5, 5.0).shift_estimate, 13.75 + 12.5 / 2, TIGHT)   # at the FIRST signal point (N+ = 2)


def test_edges():
    with pytest.raises(ZeroVariance):
        tabular_cusum([1.0], T5[:1], 13.0, 0.0, 0.5, 5.0)
    for k, h in ((-0.1, 5.0), (0.0, 5.0), (0.5, 0.0), (0.5, -1.0), (float("nan"), 5.0)):
        with pytest.raises(ValueError):
            tabular_cusum([1.0], T5[:1], 13.0, 1.5, k, h)
    assert tabular_cusum([13.0], T5[:1], 13.0, 1.5, 0.01, 5.0).c_plus == [0.0]              # guardrail 60.1: k must be above 0


def test_arl0_matches_the_published_values():
    assert cusum_arl0(0.5, 4.0) == pytest.approx(168, abs=1.0)
    assert cusum_arl0(0.5, 5.0) == pytest.approx(465, abs=1.0)


def test_action_reset_event_config(monkeypatch):
    monkeypatch.delenv("APP_CONFIG", raising=False)
    assert appconfig.get_action_reset_event_types() == ["CORRECTIVE_ACTION"]
    monkeypatch.setenv("APP_CONFIG", json.dumps({"EWMA_RESET_EVENT_TYPES": ["OLD"]}))
    assert appconfig.get_action_reset_event_types() == ["OLD"]                               # the earlier key still works
    monkeypatch.setenv("APP_CONFIG", json.dumps({"EWMA_RESET_EVENT_TYPES": ["OLD"], "ACTION_RESET_EVENT_TYPES": ["FIX"]}))
    assert appconfig.get_action_reset_event_types() == ["FIX"] and appconfig.get_ewma_reset_event_types() == ["FIX"]
    monkeypatch.setenv("APP_CONFIG", json.dumps({"ACTION_RESET_EVENT_TYPES": []}))
    with pytest.raises(appconfig.AppConfigError):
        appconfig.get_action_reset_event_types()


# ---- routes ----

def chart(**kw):
    base = dict(CHART_TYPE="CUSUM", SUBGROUP_MODE="column", RULE_SET="WE", CUSUM_K=0.5, CUSUM_H=5.0,
                BASELINE_FROM=pd.Timestamp("2026-01-01 00:00"), BASELINE_TO=pd.Timestamp("2026-01-01 00:10"))
    return chart_row(**{**base, **kw})


def frozen_series(monkeypatch, values, events=None, target=None):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=20.5, LCL=5.5, N_POINTS=10, SIGMA_METHOD="cusum_mr")
    fake = FakeRepo(monkeypatch, values=values, chart=chart(), limits=[row])
    if events:
        fake.events = events
    if target is not None:
        fake.parameter_overrides = {"TARGET": target}
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_series_row_example_and_design(monkeypatch):
    r = frozen_series(monkeypatch, [12, 15, 15.9, 16.25, 16.05])
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    for got, want in zip([x["c_plus"] for x in p], [0, 1.25, 3.40, 5.90, 8.20]):
        assert_close(got, want, TIGHT)
    assert [x["n_plus"] for x in p] == [0, 1, 2, 3, 4] and p[4]["n_minus"] == 0
    assert [s["rule_code"] for s in p[4]["signals"]] == ["CUSUM"] and p[4]["signals"][0]["side"] == "high"
    assert all(x["signals"] == [] for x in p[:4])
    des = d["design"]
    assert (des["mu0"], des["sigma"], des["k"], des["h"], des["K"], des["H"]) == (13.0, 1.5, 0.5, 5.0, 0.75, 7.5)
    assert des["arl0"] == pytest.approx(465, abs=1.0) and des["mu0_source"] == "baseline_mean"
    assert_close(d["shift_estimate"], 15.80, TIGHT)


def test_series_no_signal_has_no_shift(monkeypatch):
    d = frozen_series(monkeypatch, [12, 15, 11, 14, 13]).json()["data"]
    assert d["shift_estimate"] is None and all(x["signals"] == [] for x in d["points"])
    assert [x["c_minus"] for x in d["points"]] == [0.25, 0.0, 1.25, 0.0, 0.0]


def test_series_restart_on_a_configured_event(monkeypatch):
    ev = [[1, "M1", "CORRECTIVE_ACTION", "2026-01-01 00:02:30", None, None]]
    d = frozen_series(monkeypatch, [20.0, 20.0, 13.0, 13.0, 13.0], ev).json()["data"]
    p = d["points"]
    assert p[0]["signals"] == [] and p[1]["signals"] and p[2]["signals"] and p[3]["c_plus"] == 0.0 and p[3]["signals"] == []
    d = frozen_series(monkeypatch, [20.0, 20.0, 13.0, 13.0, 13.0], [[1, "M1", "NOTHING", "2026-01-01 00:02:30", None, None]]).json()["data"]
    assert d["points"][3]["c_plus"] > 0


def test_mu0_from_target(monkeypatch):
    assert frozen_series(monkeypatch, [12.0], target=13.0).json()["data"]["design"]["mu0_source"] == "target"


def test_freeze_and_trial(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    d = r.json()["data"]
    assert r.status_code == 201, r.text
    assert_close(d["cl"], 13.5, 1e-9)
    assert_close(d["sigma"], 2.2648)
    assert_close(d["ucl"] - d["cl"], 5.0 * 2.2648, 1e-3)
    assert d["sigma_method"] == "cusum_mr"
    FakeRepo(monkeypatch, values=list(SAMPLE_A) + [40.0], chart=chart(), limits=[])
    with TestClient(app) as c:
        t = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert t["limits"][0]["is_trial"] is True and all(x["signals"] == [] for x in t["points"]) and t["shift_estimate"] is None


def test_subgroup_means_and_design_errors(monkeypatch):
    ch = chart(SUBGROUP_MODE="size", SUBGROUP_SIZE=5, BASELINE_TO=pd.Timestamp("2026-01-01 00:20"))
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=ch, limits=[])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
    assert [p["value"] for p in d["points"]] == [13.0, 14.0, 12.0, 15.0]
    assert_close(d["design"]["sigma"], 4 / 2.3259 / math.sqrt(5), 1e-4)
    FakeRepo(monkeypatch, values=SAMPLE_B, chart=chart(SUBGROUP_MODE="time", SUBGROUP_SECONDS=420), limits=[])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 409
    for kw in ({"CUSUM_K": None}, {"CUSUM_H": None}, {"CUSUM_H": 0.0}, {"CUSUM_K": -1.0}):
        FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart(**kw))
        with TestClient(app) as c:
            assert c.post("/api/v1/charts/10/limits/freeze", headers=H).status_code == 400, kw
    FakeRepo(monkeypatch, values=[5.0] * 8, chart=chart())
    with TestClient(app) as c:
        r = c.post("/api/v1/charts/10/limits/freeze", headers=H)
    assert r.status_code == 422 and r.json()["code"] == "ZERO_VARIANCE"


def test_signals_route(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=20.5, LCL=5.5, N_POINTS=10, SIGMA_METHOD="cusum_mr")
    FakeRepo(monkeypatch, values=[12, 15, 15.9, 16.25, 16.05], chart=chart(), limits=[row])
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    assert [(int(s["point_id"]), s["rule_code"], s["side"]) for s in d] == [(1004, "CUSUM", "high")]


# ---- row 5: V-mask ----

import numpy as np
from app.spc.charts_time_weighted import v_mask_cusum, v_mask_signals_by_definition


def test_v_mask_row_example():
    r = v_mask_cusum([12, 15, 15.9, 16.25, 16.05], T5, 13.0, 1.5, 0.5, 5.0)
    for got, want in zip(r.s, [-1, 1, 3.9, 7.15, 10.2]):
        assert_close(got, want, TIGHT)
    for got, want in zip(r.c_plus, [0, 1.25, 3.40, 5.90, 8.20]):
        assert_close(got, want, TIGHT)
    assert r.signal == [None, None, None, None, "high"] and r.i == [1, 2, 3, 4, 5]
    assert_close(r.s[4] - r.s[0] - 0.75 * 4, 8.2, TIGHT)                          # i = 5, j = 1: outside the lower arm
    assert 8.2 > 7.5
    m = r.mask
    assert (m["anchor_i"], m["lead_d"], m["slope_K"]) == (5, 10.0, 0.75)
    assert_close(m["anchor_s"], 10.2, TIGHT)
    assert [j for j, _ in m["upper_arm"]] == [5, 4, 3, 2, 1]
    assert_close(m["upper_arm"][0][1], 10.2 + 7.5, TIGHT)
    assert_close(m["upper_arm"][4][1], 10.2 + 7.5 + 0.75 * 4, TIGHT)
    assert_close(m["lower_arm"][0][1], 10.2 - 7.5, TIGHT)
    assert_close(m["lower_arm"][4][1], 10.2 - 7.5 - 0.75 * 4, TIGHT)
    assert abs(m["lead_d"] * m["slope_K"] - 7.5) < 1e-12                          # d = H / K


def test_v_mask_no_signal_example():
    r = v_mask_cusum([12, 15, 11, 14, 13], T5, 13.0, 1.5, 0.5, 5.0)
    assert r.s == [-1.0, 1.0, -1.0, 0.0, 0.0] and r.signal == [None] * 5


def test_v_mask_reproduces_the_tabular_cusum_exactly():
    for seed in range(5):
        x = 13 + np.random.default_rng(seed).normal(0.4, 1.5, 60)
        t = pd.date_range("2026-01-01", periods=60, freq="min")
        a = v_mask_cusum(x, t, 13.0, 1.5, 0.5, 4.0)
        b = tabular_cusum(x, t, 13.0, 1.5, 0.5, 4.0)
        assert a.signal == b.signal
        for u, v in zip(a.c_plus + a.c_minus, b.c_plus + b.c_minus):
            assert u == pytest.approx(v, abs=1e-9)
        # and the explicit j-test of the row agrees (no restarts here, so S is one segment)
        assert v_mask_signals_by_definition(a.s, 0.75, 6.0) == a.signal                # the j-test of the row, signal by signal
    x = 13 + np.random.default_rng(1).normal(1.0, 1.5, 40)
    r = v_mask_cusum(x, pd.date_range("2026-01-01", periods=40, freq="min"), 13.0, 1.5, 0.5, 4.0)
    first = next(i for i, s_ in enumerate(r.signal) if s_)
    by_def = v_mask_signals_by_definition(r.s[:first + 1], 0.75, 6.0)
    assert by_def[first] == r.signal[first] and by_def[:first] == [None] * first          # the first signal is the same point


def test_v_mask_restart_resets_s_and_i():
    t = pd.date_range("2026-01-01 08:00", periods=6, freq="min")
    r = v_mask_cusum([20.0, 20.0, 13.0, 13.0, 14.0, 14.0], t, 13.0, 1.5, 0.5, 5.0, reset_times=[t[2] + pd.Timedelta(seconds=30)])
    assert r.restarted == [False, False, False, True, False, False]
    assert r.i == [1, 2, 3, 1, 2, 3] and r.s[3] == 0.0 and r.s[4] == 1.0 and r.s[5] == 2.0
    assert r.mask["anchor_i"] == 3 and r.mask["anchor_s"] == 2.0


def test_v_mask_edges():
    with pytest.raises(ValueError):
        v_mask_cusum([1.0], T5[:1], 13.0, 1.5, 0.0, 5.0)                          # k = 0: no mask
    with pytest.raises(ZeroVariance):
        v_mask_cusum([1.0], T5[:1], 13.0, 0.0, 0.5, 5.0)
    assert v_mask_cusum([], [], 13.0, 1.5, 0.5, 5.0).mask is None
    long = v_mask_cusum([13.0] * 800, pd.date_range("2026-01-01", periods=800, freq="min"), 13.0, 1.5, 0.5, 5.0)
    assert len(long.mask["upper_arm"]) == 500                                      # arms are capped at 500 samples


def test_series_view_vmask(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=20.5, LCL=5.5, N_POINTS=10, SIGMA_METHOD="cusum_mr")
    FakeRepo(monkeypatch, values=[12, 15, 15.9, 16.25, 16.05], chart=chart(), limits=[row])
    with TestClient(app) as c:
        r = c.get("/api/v1/charts/10/series", params={**Q, "view": "vmask"})
        std = c.get("/api/v1/charts/10/series", params=Q).json()["data"]
        bad = c.get("/api/v1/charts/10/series", params={**Q, "view": "other"})
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    for got, want in zip([x["cusum"] for x in p], [-1, 1, 3.9, 7.15, 10.2]):
        assert_close(got, want, TIGHT)
    assert [x["i"] for x in p] == [1, 2, 3, 4, 5]
    for got, want in zip([x["c_plus"] for x in p], [0, 1.25, 3.40, 5.90, 8.20]):
        assert_close(got, want, TIGHT)
    assert [s["rule_code"] for s in p[4]["signals"]] == ["CUSUM"] and all(x["signals"] == [] for x in p[:4])
    assert d["mask"]["anchor_i"] == 5 and d["mask"]["lead_d"] == 10.0 and d["mask"]["slope_K"] == 0.75
    assert d["mask"]["upper_arm"][0][0] == 5 and d["mask"]["upper_arm"][0][1] == pytest.approx(17.7)
    assert std["mask"] is None and std["points"][0]["cusum"] is None                # the standard view is unchanged
    assert [x["signals"] != [] for x in p] == [x["signals"] != [] for x in std["points"]]       # same signals in both views
    assert bad.status_code == 400


def test_view_vmask_only_for_cusum_charts_and_k_zero(monkeypatch):
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart_row(), limits=[])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params={**Q, "view": "vmask"}).status_code == 400
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=20.5, LCL=5.5, N_POINTS=10, SIGMA_METHOD="cusum_mr")
    FakeRepo(monkeypatch, values=SAMPLE_A, chart=chart(CUSUM_K=0.0), limits=[row])
    with TestClient(app) as c:
        assert c.get("/api/v1/charts/10/series", params={**Q, "view": "vmask"}).status_code == 400
        assert c.get("/api/v1/charts/10/series", params=Q).status_code == 400            # guardrail 60.1: k <= 0 is refused for the tabular view too


# ---- row 6: combined Shewhart-CUSUM ----

from app.spc.charts_time_weighted import combined_arl0, combined_shewhart_and_cusum as combined, shewhart_code


def test_combined_row_example():
    r = combined([14.95, 18.55], T5[:2], 13.0, 1.5, 0.5, 5.0, 3.5)
    assert_close(r.cusum.c_plus[1], 6.0, 1e-9) and r.cusum.signal == [None, None]            # CUSUM no: 6.0 <= 7.5
    assert_close(r.z[1], 3.7, 1e-9)
    assert r.shewhart == [None, "high"] and r.signal == [False, True]                          # Shewhart yes: 3.7 > 3.5
    assert shewhart_code(3.5) == "SHEWHART_3_5" and 13 + 3.7 * 1.5 == pytest.approx(18.55) and 13 + 3.5 * 1.5 == 18.25


def test_combined_boundary_z_exactly_3_5_is_no_signal():
    r = combined([13 + 3.5 * 1.5], T5[:1], 13.0, 1.5, 0.5, 5.0, 3.5)
    assert r.z == [3.5] and r.shewhart == [None] and r.signal == [False]
    assert combined([13 - 3.5 * 1.5], T5[:1], 13.0, 1.5, 0.5, 5.0, 3.5).shewhart == [None]
    assert combined([13 - 3.5 * 1.5 - 0.01], T5[:1], 13.0, 1.5, 0.5, 5.0, 3.5).shewhart == ["low"]


def test_a_shewhart_signal_does_not_touch_the_cusum_totals():
    x = [18.55, 13.0, 13.0]
    c = combined(x, T5[:3], 13.0, 1.5, 0.5, 5.0, 3.5)
    plain = tabular_cusum(x, T5[:3], 13.0, 1.5, 0.5, 5.0)
    assert c.cusum.c_plus == plain.c_plus and c.cusum.c_minus == plain.c_minus and c.cusum.restarted == [False] * 3
    assert c.shewhart == ["high", None, None]
    both = combined([13 + 8.0], T5[:1], 13.0, 1.5, 0.5, 5.0, 3.5)                              # 8.0 beyond 3.5 sigma AND C+ = 7.25...
    assert both.signal == [True]


def test_combined_edges():
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            combined([1.0], T5[:1], 13.0, 1.5, 0.5, 5.0, bad)
    with pytest.raises(ZeroVariance):
        combined([1.0], T5[:1], 13.0, 0.0, 0.5, 5.0, 3.5)
    assert shewhart_code(3.0) == "SHEWHART_3" and shewhart_code(4.25) == "SHEWHART_4_25"


def test_combined_arl0():
    plain, comb = cusum_arl0(0.5, 5.0), combined_arl0(0.5, 5.0, 3.5)
    assert plain == pytest.approx(465, abs=1.0)
    assert 380 < comb < 400 and comb < plain                                    # the Shewhart test lowers ARL0 slightly (sheet: about 391)
    assert combined_arl0(0.5, 5.2, 3.5) > comb                                  # a larger h restores it
    assert combined_arl0(0.5, 5.0, 1e6) == pytest.approx(plain, abs=0.01)       # no Shewhart effect for a huge L_s
    assert combined_arl0(0.5, 5.0, 3.0) < comb                                  # a tighter L_s: more false alarms


def with_shewhart(monkeypatch, values, rules, **kw):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=20.5, LCL=5.5, N_POINTS=10, SIGMA_METHOD="cusum_mr")
    fake = FakeRepo(monkeypatch, values=values, chart=chart(), limits=[row])
    fake.rules = rules
    with TestClient(app) as c:
        return c.get("/api/v1/charts/10/series", params=Q)


def test_series_combined(monkeypatch):
    rules = [["SHEWHART_CUSUM", True, None]]                                    # no PARAMS: L_s = 3.5
    r = with_shewhart(monkeypatch, [14.95, 18.55], rules)
    assert r.status_code == 200, r.text
    d = r.json()["data"]
    Draft202012Validator(SeriesOut.model_json_schema()).validate(d)
    p = d["points"]
    assert_close(p[1]["z"], 3.7, 1e-9)
    assert_close(p[1]["c_plus"], 6.0, 1e-9)
    assert [(s["rule_code"], s["side"]) for s in p[1]["signals"]] == [("SHEWHART_3_5", "high")] and p[0]["signals"] == []
    assert d["design"]["shewhart_L"] == 3.5 and 380 < d["design"]["arl0_combined"] < 400 and d["warnings"] == []
    both = with_shewhart(monkeypatch, [20.0, 24.0], rules).json()["data"]["points"]
    assert [s["rule_code"] for s in both[1]["signals"]] == ["CUSUM_HIGH", "SHEWHART_3_5"]       # either or both codes (fixed strings, guardrail 63.4)


def test_series_without_the_rule_is_plain_cusum(monkeypatch):
    for rules in ([], [["SHEWHART_CUSUM", False, None]], [["BEYOND", True, None]]):
        d = with_shewhart(monkeypatch, [14.95, 18.55], rules).json()["data"]
        assert d["design"]["shewhart_L"] is None and d["design"]["arl0_combined"] is None
        assert d["points"][1]["signals"] == []
        assert_close(d["points"][1]["z"], 3.7, 1e-9)                                       # z is on every CUSUM point


def test_series_custom_L_and_warning(monkeypatch):
    d = with_shewhart(monkeypatch, [14.95, 18.55], [["SHEWHART_CUSUM", True, json.dumps({"L": 4.0})]]).json()["data"]
    assert d["design"]["shewhart_L"] == 4.0 and d["points"][1]["signals"] == []               # 3.7 < 4
    d = with_shewhart(monkeypatch, [14.95, 18.55], [["SHEWHART_CUSUM", True, json.dumps({"L": 2.5})]]).json()["data"]
    assert [s["rule_code"] for s in d["points"][1]["signals"]] == ["SHEWHART_2_5"] and "SHEWHART_L_BELOW_3" in d["warnings"]
    for bad in (0, -1, "x"):
        r = with_shewhart(monkeypatch, [14.95], [["SHEWHART_CUSUM", True, json.dumps({"L": bad})]])
        assert r.status_code == 400


def test_signals_route_stores_the_shewhart_signal(monkeypatch):
    row = frozen_row("2026-01-01 00:00", None, 1, cl=13.0, sigma=1.5)
    row.update(UCL=20.5, LCL=5.5, N_POINTS=10, SIGMA_METHOD="cusum_mr")
    fake = FakeRepo(monkeypatch, values=[14.95, 18.55], chart=chart(), limits=[row])
    fake.rules = [["SHEWHART_CUSUM", True, None]]
    with TestClient(app) as c:
        d = c.get("/api/v1/charts/10/signals", params=Q).json()["data"]["signals"]
    assert [(int(s["point_id"]), s["rule_code"]) for s in d] == [(1001, "SHEWHART_3_5")]
